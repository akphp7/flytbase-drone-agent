"""SQLite schema and hybrid (SQL filters + FTS5 + cosine, fused by RRF) frame search."""

import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

EMBED_DIM = 768
RRF_K = 60
VECTOR_TOP_K = 10

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS runs(
  id TEXT PRIMARY KEY, scope TEXT NOT NULL,
  mode TEXT NOT NULL CHECK(mode IN('live','replay')),
  source TEXT NOT NULL, status TEXT NOT NULL, summary TEXT, started_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS telemetry(
  run_id TEXT NOT NULL REFERENCES runs(id), ts TEXT NOT NULL,
  lat REAL, lon REAL, alt_m REAL, heading REAL, battery REAL, zone TEXT NOT NULL,
  PRIMARY KEY(run_id,ts));
CREATE TABLE IF NOT EXISTS frames(
  id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
  idx INTEGER NOT NULL, ts TEXT NOT NULL, zone TEXT NOT NULL,
  caption TEXT NOT NULL, objects_text TEXT NOT NULL, status TEXT NOT NULL,
  image BLOB, embedding BLOB, embed_model TEXT, -- 768 float32, L2-normalized
  UNIQUE(run_id,idx));
CREATE INDEX IF NOT EXISTS frames_time ON frames(run_id,ts,zone);
CREATE TABLE IF NOT EXISTS entities(
  id INTEGER PRIMARY KEY, scope TEXT NOT NULL, type TEXT NOT NULL,
  label TEXT NOT NULL, signature TEXT NOT NULL, UNIQUE(scope,signature));
CREATE TABLE IF NOT EXISTS visits(
  id INTEGER PRIMARY KEY, entity_id INTEGER NOT NULL REFERENCES entities(id),
  zone TEXT NOT NULL, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL, dwell_s REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS detections(
  id INTEGER PRIMARY KEY, frame_id INTEGER NOT NULL REFERENCES frames(id),
  entity_id INTEGER NOT NULL REFERENCES entities(id), visit_id INTEGER REFERENCES visits(id),
  type TEXT NOT NULL, activity TEXT, confidence REAL, bbox TEXT);
CREATE INDEX IF NOT EXISTS detections_type ON detections(type,frame_id);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
  frame_id INTEGER NOT NULL REFERENCES frames(id), entity_id INTEGER REFERENCES entities(id),
  rule TEXT NOT NULL, severity TEXT NOT NULL, zone TEXT NOT NULL, ts TEXT NOT NULL,
  message TEXT NOT NULL, action TEXT NOT NULL, occurrences INTEGER DEFAULT 1,
  cooldown_until TEXT NOT NULL, acknowledged INTEGER DEFAULT 0);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
  caption, objects_text, zone, content='frames', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS frames_ai AFTER INSERT ON frames BEGIN
  INSERT INTO frames_fts(rowid,caption,objects_text,zone)
  VALUES(new.id,new.caption,new.objects_text,new.zone);
END; -- frames are append-only
"""


def db_path():
    return os.getenv("DRONE_DB", "drone.db")


@contextmanager
def connect():
    """One short-lived connection per unit of work; commits on success."""
    conn = sqlite3.connect(db_path(), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with connect() as conn:
        conn.executescript(SCHEMA)


def pack(vector):
    """float32 L2-normalized blob."""
    v = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    return (v / norm if norm else v).astype("<f4").tobytes()


def unpack(blob):
    return np.frombuffer(blob, dtype="<f4")


# ---------------------------------------------------------------- query parsing

VEHICLES = ("car", "truck", "van")

OBJECT_WORDS = {
    "truck": ("truck",), "trucks": ("truck",), "pickup": ("truck",), "pickups": ("truck",),
    "car": ("car",), "cars": ("car",), "sedan": ("car",), "suv": ("car",),
    "van": ("van",), "vans": ("van",),
    "vehicle": VEHICLES, "vehicles": VEHICLES,
    "person": ("person",), "persons": ("person",), "people": ("person",),
    "someone": ("person",), "somebody": ("person",), "anyone": ("person",),
    "man": ("person",), "woman": ("person",),
    "animal": ("animal",), "animals": ("animal",),
    "package": ("package",), "packages": ("package",), "parcel": ("package",), "parcels": ("package",),
}

# phrase -> zone; zones already in the database are added at query time
ZONE_ALIASES = {
    "main gate": "main gate", "gate": "main gate", "driveway": "driveway", "garage": "garage",
    "back yard": "back yard", "backyard": "back yard", "perimeter": "perimeter",
    "front porch": "front porch", "porch": "front porch",
}

# first match wins; bounds are inclusive "HH:MM"
PERIODS = [
    (r"after[- ]midnight", "00:00", "04:59"),
    (r"after[- ]hours|overnight|at night|tonight|last night|night ?time|night", "22:00", "04:59"),
    (r"midnight", "00:00", "00:59"),
    (r"noon|midday", "12:00", "12:59"),
    (r"morning", "05:00", "11:59"),
    (r"afternoon", "12:00", "16:59"),
    (r"evening", "17:00", "21:59"),
]

STOPWORDS = set("""a about all an and any anybody anything are around at be been before after between
by came camera can come comes could did do does drone event events find footage frame frames from get got had
happen happened has have here home house how i in is it list many me my near nobody of often on or our please
property recorded return returned returns saw see seen show something tell that the there time times to today
visit visited visits was were what when where which who with yesterday you""".split())


@dataclass
class Filters:
    types: list = field(default_factory=list)
    zone: str | None = None
    tod_from: str | None = None  # local time of day "HH:MM"
    tod_to: str | None = None
    ts_from: str | None = None  # full ISO 8601 bounds
    ts_to: str | None = None
    terms: list = field(default_factory=list)  # left over words, used for ranking only

    @property
    def active(self):
        return bool(self.types or self.zone or self.tod_from or self.tod_to or self.ts_from or self.ts_to)


def normalize_zone(zone):
    return " ".join(zone.lower().replace("_", " ").split())


def _hhmm(hour, minute, meridiem):
    hour, minute = int(hour), int(minute or 0)
    if meridiem:
        hour = hour % 12 + (12 if meridiem.startswith("p") else 0)
    if hour > 23 or minute > 59:
        return None
    return f"{hour:02d}:{minute:02d}"


# a time needs ":" or am/pm so that bare numbers ("2 trucks") are never read as times
_TIME = r"(\d{1,2})(?::(\d{2})\s*(am|pm)?|\s*(am|pm))"


def _time_groups(m, start):
    hour, minute, mer_a, mer_b = m.group(start, start + 1, start + 2, start + 3)
    return _hhmm(hour, minute, mer_a or mer_b)


def _minus_minute(hhmm):
    total = (int(hhmm[:2]) * 60 + int(hhmm[3:]) - 1) % 1440
    return f"{total // 60:02d}:{total % 60:02d}"


def parse_query(query, known_zones=()):
    """Split a natural-language query into SQL filters and ranking terms."""
    text = " " + (query or "").lower() + " "
    text = re.sub(r"\bf-(\d)", r"f\1", text)  # F-150 -> F150
    filters = Filters()

    def consume(pattern):
        nonlocal text
        m = re.search(pattern, text)
        if m:
            text = text[: m.start()] + " " + text[m.end():]
        return m

    if m := consume(rf"\bbetween\s+{_TIME}\s+and\s+{_TIME}"):
        filters.tod_from, filters.tod_to = _time_groups(m, 1), _time_groups(m, 5)
    else:
        if m := consume(rf"\b(?:after|since|from)\s+{_TIME}"):
            filters.tod_from = _time_groups(m, 1)
        if m := consume(rf"\b(?:before|until|to)\s+{_TIME}"):
            if end := _time_groups(m, 1):
                filters.tod_to = _minus_minute(end)
        if not (filters.tod_from or filters.tod_to) and (m := consume(rf"\bat\s+{_TIME}")):
            filters.tod_from = filters.tod_to = _time_groups(m, 1)
    if not (filters.tod_from or filters.tod_to):
        for pattern, start, end in PERIODS:
            if consume(rf"\b(?:{pattern})\b"):
                filters.tod_from, filters.tod_to = start, end
                break

    aliases = dict(ZONE_ALIASES)
    known = {normalize_zone(z) for z in known_zones}
    aliases.update({z: z for z in known})
    if "north perimeter" in known and "perimeter" not in known:  # the short name means the same fence
        aliases["perimeter"] = "north perimeter"
    for phrase in sorted(aliases, key=len, reverse=True):
        if consume(rf"\b{re.escape(phrase)}\b"):
            filters.zone = aliases[phrase]
            break

    types = []
    for word in re.findall(r"[a-z0-9]+", text):
        if word in OBJECT_WORDS:
            types += [t for t in OBJECT_WORDS[word] if t not in types]
        elif word not in STOPWORDS:
            filters.terms.append(word)
    filters.types = types
    return filters


# ---------------------------------------------------------------------- search

def _parse_bound(value):
    """Accept "HH:MM" (time of day) or an ISO 8601 date-time (naive = UTC)."""
    if re.fullmatch(r"\d{2}:\d{2}", value):
        return "tod", value
    parsed = datetime.fromisoformat(value.replace(" ", "+"))  # "+" decodes to " " in URLs
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return "ts", parsed.isoformat()


def run_clause(run_id, column="run_id"):
    """Without a run id only replay runs are listed, so uploads need their id."""
    if run_id:
        return f"{column} = ?", [run_id]
    return f"{column} IN (SELECT id FROM runs WHERE mode='replay')", []


def filter_frames(conn, run_id, filters):
    """Every frame that satisfies the hard filters, oldest first."""
    clause, params = run_clause(run_id, "f.run_id")
    where = [clause]
    if filters.types:
        marks = ",".join("?" * len(filters.types))
        where.append(f"EXISTS(SELECT 1 FROM detections d WHERE d.frame_id=f.id AND d.type IN ({marks}))")
        params += filters.types
    if filters.zone:
        where.append("lower(replace(f.zone,'_',' ')) = ?")
        params.append(normalize_zone(filters.zone))
    local = "substr(f.ts,12,5)"
    if filters.tod_from and filters.tod_to and filters.tod_from > filters.tod_to:  # wraps midnight
        where.append(f"({local} >= ? OR {local} <= ?)")
        params += [filters.tod_from, filters.tod_to]
    else:
        if filters.tod_from:
            where.append(f"{local} >= ?")
            params.append(filters.tod_from)
        if filters.tod_to:
            where.append(f"{local} <= ?")
            params.append(filters.tod_to)
    if filters.ts_from:
        where.append("julianday(f.ts) >= julianday(?)")
        params.append(filters.ts_from)
    if filters.ts_to:
        where.append("julianday(f.ts) <= julianday(?)")
        params.append(filters.ts_to)
    sql = ("SELECT f.id,f.run_id,f.idx,f.ts,f.zone,f.caption,f.status,f.embedding,f.embed_model "
           f"FROM frames f WHERE {' AND '.join(where)} ORDER BY julianday(f.ts), f.id")
    return conn.execute(sql, params).fetchall()


def _fts_rank(conn, ids, terms):
    if not terms:
        return []
    match = " OR ".join(f'"{t}"' for t in terms)  # terms are [a-z0-9]+ only
    rows = conn.execute(
        "SELECT rowid FROM frames_fts WHERE frames_fts MATCH ? ORDER BY bm25(frames_fts), rowid", (match,))
    return [r[0] for r in rows if r[0] in ids]


def _vector_rank(rows, query, embed_query):
    """Cosine ranking. Vectors are only compared within the same embedding model."""
    by_model = {}
    for row in rows:
        if row["embedding"] is not None and row["embed_model"]:
            by_model.setdefault(row["embed_model"], []).append(row)
    scored = []
    for model, group in by_model.items():
        vector, min_similarity = embed_query(model, query)
        if vector is None:
            continue
        matrix = np.stack([unpack(r["embedding"]) for r in group])
        for row, score in zip(group, matrix @ vector):
            if score > min_similarity:
                scored.append((float(score), row["id"]))
    return [frame_id for _, frame_id in sorted(scored, key=lambda s: (-s[0], s[1]))[:VECTOR_TOP_K]]


def search(conn, run_id, q=None, obj=None, zone=None, from_=None, to=None, embed_query=None):
    """Hybrid search. Raises ValueError for a malformed from/to bound.

    Hard filters (object, zone, time) return every match. Remaining words only rank.
    Without any filter, the result is the union of the FTS5 and vector hits.
    """
    clause, params = run_clause(run_id)
    zones = [r[0] for r in conn.execute(f"SELECT DISTINCT zone FROM frames WHERE {clause}", params)]
    filters = parse_query(q, zones)
    if obj:
        word = obj.lower()
        filters.types = list(OBJECT_WORDS.get(word, (word,)))
    if zone:
        filters.zone = zone
    for value, side in ((from_, "from"), (to, "to")):
        if value:
            kind, bound = _parse_bound(value)
            setattr(filters, f"{kind}_{side}", bound)

    rows = filter_frames(conn, run_id, filters)
    if not filters.terms:  # nothing left to rank, e.g. "show all truck events"
        return rows

    by_id = {r["id"]: r for r in rows}
    scores = {}
    rankings = [_fts_rank(conn, by_id.keys(), filters.terms)]
    if embed_query:
        rankings.append(_vector_rank(rows, q, embed_query))
    for ranking in rankings:
        for rank, frame_id in enumerate(ranking, start=1):
            scores[frame_id] = scores.get(frame_id, 0.0) + 1.0 / (RRF_K + rank)

    order = {r["id"]: i for i, r in enumerate(rows)}
    ranked = sorted(scores, key=lambda i: (-scores[i], order[i]))
    if filters.active:
        ranked += [r["id"] for r in rows if r["id"] not in scores]
    return [by_id[i] for i in ranked]
