"""SQLite schema and hybrid (SQL filters + FTS5 + cosine, fused by RRF) frame search."""

import json
import math
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

EMBED_DIM = 768
RETENTION_DAYS = 7
DATA_DIR = "/data"  # where hosts mount a persistent volume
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
CREATE TRIGGER IF NOT EXISTS frames_ad AFTER DELETE ON frames BEGIN
  INSERT INTO frames_fts(frames_fts,rowid,caption,objects_text,zone)
  VALUES('delete',old.id,old.caption,old.objects_text,old.zone);
END; -- only retention deletes frames
CREATE TABLE IF NOT EXISTS app_policies(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS alert_dispatches(
  alert_id INTEGER PRIMARY KEY REFERENCES alerts(id), operator TEXT NOT NULL, dispatched_at TEXT NOT NULL,
  action TEXT NOT NULL, zone TEXT NOT NULL, rule TEXT NOT NULL, severity TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS run_options(run_id TEXT PRIMARY KEY REFERENCES runs(id), pace_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS live_quota(day TEXT PRIMARY KEY, used INTEGER NOT NULL);
"""


def db_path():
    """`DB_PATH` (or the older `DRONE_DB`), else the persistent volume, else the working directory."""
    configured = os.getenv("DB_PATH") or os.getenv("DRONE_DB")
    if configured:
        return configured
    if os.path.isdir(DATA_DIR) and os.access(DATA_DIR, os.W_OK | os.X_OK):
        return os.path.join(DATA_DIR, "drone.db")
    return "drone.db"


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
    os.makedirs(os.path.dirname(os.path.abspath(db_path())), exist_ok=True)
    with connect() as conn:
        conn.executescript(SCHEMA)


def pack(vector):
    """float32 L2-normalized blob."""
    v = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    return (v / norm if norm else v).astype("<f4").tobytes()


def unpack(blob):
    return np.frombuffer(blob, dtype="<f4")


# ------------------------------------------------------------------- run history

def _cutoff(days):
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def list_runs(conn, days=RETENTION_DAYS):
    """Runs started within the last `days`, newest first, with their frame and alert counts."""
    rows = conn.execute(
        "SELECT r.id,r.mode,r.source,r.status,r.started_at, COALESCE(o.pace_ms,0) AS pace_ms, "
        "(SELECT COUNT(*) FROM frames f WHERE f.run_id=r.id) AS frame_count, "
        "(SELECT COUNT(*) FROM alerts a WHERE a.run_id=r.id) AS alert_count "
        "FROM runs r LEFT JOIN run_options o ON o.run_id=r.id "
        "WHERE julianday(r.started_at) >= julianday(?) ORDER BY julianday(r.started_at) DESC, r.rowid DESC",
        (_cutoff(days),))
    return [dict(row) for row in rows]


def purge_expired(conn, days=RETENTION_DAYS):
    """Delete runs started more than `days` ago with everything that hangs off them. Returns their ids.

    Unfinished runs are left alone. Visits and entities go once no detection refers to them, so memory
    shared with a newer upload of the same day stays.
    """
    expired = ("SELECT id FROM runs WHERE julianday(started_at) < julianday(?) "
               "AND status NOT IN('queued','processing')")
    cutoff = _cutoff(days)
    run_ids = [row[0] for row in conn.execute(expired, (cutoff,))]
    if not run_ids:
        return []
    frames = f"SELECT id FROM frames WHERE run_id IN ({expired})"
    # an escalation moves an alert's frame to a later run of the same scope, so match on both
    alerts = f"run_id IN ({expired}) OR frame_id IN ({frames})"
    conn.execute(f"DELETE FROM alert_dispatches WHERE alert_id IN (SELECT id FROM alerts WHERE {alerts})",
                 (cutoff, cutoff))
    conn.execute(f"DELETE FROM alerts WHERE {alerts}", (cutoff, cutoff))
    conn.execute(f"DELETE FROM detections WHERE frame_id IN ({frames})", (cutoff,))
    for table, column in (("frames", "run_id"), ("telemetry", "run_id"), ("run_options", "run_id"), ("runs", "id")):
        conn.execute(f"DELETE FROM {table} WHERE {column} IN ({expired})", (cutoff,))
    conn.execute("DELETE FROM visits WHERE id NOT IN "
                 "(SELECT visit_id FROM detections WHERE visit_id IS NOT NULL)")
    conn.execute("DELETE FROM entities WHERE id NOT IN (SELECT entity_id FROM detections) "
                 "AND id NOT IN (SELECT entity_id FROM visits) "
                 "AND id NOT IN (SELECT entity_id FROM alerts WHERE entity_id IS NOT NULL)")
    return run_ids


def run_telemetry(conn, run_id):
    """The drone's track for a run, oldest first. It outlives the event stream."""
    rows = conn.execute("SELECT ts,zone,lat,lon,alt_m,heading,battery FROM telemetry WHERE run_id=? "
                        "ORDER BY julianday(ts)", (run_id,))
    return [dict(row) for row in rows]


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


# ---------------------------------------------------------------- frame detail

DWELL_GAP_S = 90  # longest gap between sightings that still counts as dwell

# stand-in (y, width, height) by type, for detections that have no usable box
PLACEHOLDER_BOXES = {
    "person": (0.40, 0.10, 0.40), "car": (0.54, 0.22, 0.26), "truck": (0.54, 0.22, 0.26),
    "van": (0.52, 0.22, 0.30), "animal": (0.68, 0.12, 0.12), "package": (0.68, 0.09, 0.10),
}


def frame_json(conn, row):
    """A frame as the API lists it. `objects[].bbox` stays as stored: [x_min, y_min, x_max, y_max]."""
    objects = []
    for d in conn.execute(
            "SELECT d.type,e.label,d.entity_id,d.visit_id,d.activity,d.confidence,d.bbox FROM detections d "
            "JOIN entities e ON e.id=d.entity_id WHERE d.frame_id=? ORDER BY d.id", (row["id"],)):
        objects.append({**dict(d), "bbox": json.loads(d["bbox"]) if d["bbox"] else None})
    return {**{k: row[k] for k in ("id", "run_id", "ts", "zone", "caption", "status")},
            "image_url": f"/api/frames/{row['id']}/image", "objects": objects}


def _stored_box(box):
    """Stored [x_min, y_min, x_max, y_max] as [x, y, w, h] inside 0-1, or None if unusable."""
    if not (isinstance(box, list) and len(box) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) and -0.05 <= v <= 1.05 for v in box)):
        return None  # includes pixel or 0-1000 coordinates, which cannot be rescaled safely
    x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in box)
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(v, 4) for v in (x1, y1, x2 - x1, y2 - y1)]


def _placeholder_box(index, obj_type):
    """A repeatable [x, y, w, h] from the detection's position in the frame and its type.

    It is not a location: responses mark it `synthesized`.
    """
    y, w, h = PLACEHOLDER_BOXES.get(obj_type, (0.50, 0.15, 0.20))
    x = min(0.04 + (index % 4) * 0.24 + (index // 4) * 0.03, 1.0 - w)
    return [round(v, 4) for v in (x, y, w, h)]


def _appearances(conn, entity_id):
    """Where an entity was seen, oldest first: one entry per visit and zone, across its scope.

    `dwell_s` is the dwell gained at that entry's frames, so a visit's entries add up to its dwell.
    """
    rows = conn.execute(
        "SELECT d.visit_id,d.activity,f.id,f.run_id,f.idx,f.ts,f.zone FROM detections d "
        "JOIN frames f ON f.id=d.frame_id WHERE d.entity_id=? ORDER BY julianday(f.ts), f.id, d.id",
        (entity_id,))
    entries, visit, zone, previous = [], None, None, None
    for row in rows:
        moment = datetime.fromisoformat(row["ts"])
        same_visit = bool(entries) and row["visit_id"] == visit
        if not (same_visit and row["zone"] == zone):
            entries.append({"frame_id": row["id"], "run_id": row["run_id"], "idx": row["idx"], "ts": row["ts"],
                            "zone": row["zone"], "activity": row["activity"], "dwell_s": 0.0, "frame_ids": []})
        if same_visit:
            gap = (moment - previous).total_seconds()
            entries[-1]["dwell_s"] += gap if gap <= DWELL_GAP_S else 0
        if row["id"] not in entries[-1]["frame_ids"]:
            entries[-1]["frame_ids"].append(row["id"])
        visit, zone, previous = row["visit_id"], row["zone"], moment
    return entries


def frame_detail(conn, frame_id):
    """{frame, detections, entity_history} for one frame, or None if there is no such frame."""
    row = conn.execute("SELECT id,run_id,idx,ts,zone,caption,status FROM frames WHERE id=?", (frame_id,)).fetchone()
    if row is None:
        return None
    frame = {**frame_json(conn, row), "idx": row["idx"]}

    detections = []
    rows = conn.execute(
        "SELECT d.id,d.entity_id,e.label,d.type,d.activity,d.confidence,d.bbox FROM detections d "
        "JOIN entities e ON e.id=d.entity_id WHERE d.frame_id=? ORDER BY d.id", (frame_id,))
    for index, d in enumerate(rows):
        box = _stored_box(json.loads(d["bbox"])) if d["bbox"] else None
        detections.append({
            "id": d["id"], "entity_id": d["entity_id"], "entity_label": d["label"], "type": d["type"],
            "activity": d["activity"], "confidence": d["confidence"],
            "bbox": box or _placeholder_box(index, d["type"]),
            "bbox_source": "stored" if box else "synthesized"})

    history = []
    for entity_id in dict.fromkeys(d["entity_id"] for d in detections):
        entity = conn.execute("SELECT label,type FROM entities WHERE id=?", (entity_id,)).fetchone()
        visits, dwell = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(dwell_s),0) FROM visits WHERE entity_id=?", (entity_id,)).fetchone()
        history.append({"entity_id": entity_id, "entity_label": entity["label"], "type": entity["type"],
                        "visit_count": visits, "total_dwell_s": dwell,
                        "appearances": _appearances(conn, entity_id)})
    return {"frame": frame, "detections": detections, "entity_history": history}
