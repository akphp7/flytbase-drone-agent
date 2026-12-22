# Drone Security Analyst Agent: SPEC

**Value:** a property owner gets immediate alerts and searchable memory of what the docked drone saw.

**Core rule:** the vision model only perceives. Deterministic code counts visits, measures dwell and raises alerts.

## 1. Architecture

```mermaid
flowchart LR
  UI["Dark SPA: Alpine + Tailwind CDN"] -->|scenario or upload| API["FastAPI, one worker"]
  API --> SRC{Source}
  SRC -->|mp4, jpg, png| CV["OpenCV keyframes, max 24"]
  SRC -->|scenario| RP["Replay VLM: recorded outputs"]
  CV --> VLM["gemini-3.5-flash-lite, JSON output"]
  TEL["Simulated telemetry"] --> FUSE["Fuse by timestamp"]
  VLM --> FUSE
  RP --> FUSE
  FUSE --> MEM["Temporal memory"]
  MEM -->|known entities| VLM
  MEM --> RULES["Alert and action engine"]
  MEM --> DB[("SQLite: FTS5 + vectors")]
  RULES --> DB
  RULES -->|SSE| UI
  DB --> QA["Hybrid search, summary, Q&A"]
  QA --> UI
```

**Ingestion.** Sample at 1 fps; drop near-duplicates, but keep one frame every 10 s so dwell stays measurable. Send four frames per call with a digest of known entities. Limits: 50 MB, 60 s. Uploads take a start time and zone; their telemetry is simulated.

**Fallback.** Replay swaps only the VLM; memory, rules and indexing run live. Failed live calls retry once, then mark the frame `failed`. Replay never stands in for an upload. The UI badges each run `LIVE` or `REPLAY`.

**Memory.** Match on plate, else type + color + make/model. Lookalikes can merge, so show match confidence. A gap over 10 min starts a new visit. Dwell adds only gaps up to 90 s, since absence of footage proves nothing. Scope is one replay run, or one browser session per day for uploads.

| Rule                 | Trigger (default policy)                        | Severity | Drone action          |
| -------------------- | ----------------------------------------------- | -------- | --------------------- |
| After-hours presence | Person or vehicle in the curfew, 22:00–05:00    | medium   | Hover 25 m, track     |
| Loitering            | Dwell ≥ 60 s in the curfew, 300 s outside it    | high     | Hover 15 m, spotlight |
| Repeat vehicle       | Second visit that day, or later                 | low      | Capture plate         |

Deduplicate on entity + zone for the cooldown (default 10 min). Repeats increment `occurrences`; higher severity escalates the same alert. Actions are recommendations, never flight commands.

**Policy tuner.** Operators change these thresholds live; the rule engine reads the active policy once per frame. One policy serves the whole server. It is stored in `app_policies`, so it survives a restart, and the endpoint has no authentication. Raised alerts are not recomputed: re-run a scenario to see a change. Search phrases such as "after hours" keep their fixed times.

| Key                      | Default   | Accepted             |
| ------------------------ | --------- | -------------------- |
| `after_hours_start`      | `"22:00"` | 24-hour `HH:MM`      |
| `after_hours_end`        | `"05:00"` | 24-hour `HH:MM`      |
| `night_loiter_s`         | 60        | integer, 10–600      |
| `day_loiter_s`           | 300       | integer, 30–1800     |
| `repeat_visit_threshold` | 2         | integer, 2–10 visits |
| `cooldown_min`           | 10        | integer, 1–60        |

The curfew includes its start and excludes its end, wraps midnight when the start is later than the end, and the two must differ.

**Search.** Parse object, zone and time into SQL filters, returning every match. Rank remaining text by FTS5 and cosine (NumPy), merged with reciprocal rank fusion. Q&A receives retrieved rows only; the server rejects citations outside them. Without an API key, search uses FTS5 plus precomputed vectors for suggested queries, and answers use SQL templates.

## 2. Schemas

```sql
PRAGMA journal_mode=WAL;
CREATE TABLE runs(
  id TEXT PRIMARY KEY, scope TEXT NOT NULL,
  mode TEXT NOT NULL CHECK(mode IN('live','replay')),
  source TEXT NOT NULL, status TEXT NOT NULL, summary TEXT, started_at TEXT NOT NULL);
CREATE TABLE telemetry(
  run_id TEXT NOT NULL REFERENCES runs(id), ts TEXT NOT NULL,
  lat REAL, lon REAL, alt_m REAL, heading REAL, battery REAL, zone TEXT NOT NULL,
  PRIMARY KEY(run_id,ts));
CREATE TABLE frames(
  id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
  idx INTEGER NOT NULL, ts TEXT NOT NULL, zone TEXT NOT NULL,
  caption TEXT NOT NULL, objects_text TEXT NOT NULL, status TEXT NOT NULL,
  image BLOB, embedding BLOB, embed_model TEXT, -- 768 float32, L2-normalized
  UNIQUE(run_id,idx));
CREATE INDEX frames_time ON frames(run_id,ts,zone);
CREATE TABLE entities(
  id INTEGER PRIMARY KEY, scope TEXT NOT NULL, type TEXT NOT NULL,
  label TEXT NOT NULL, signature TEXT NOT NULL, UNIQUE(scope,signature));
CREATE TABLE visits(
  id INTEGER PRIMARY KEY, entity_id INTEGER NOT NULL REFERENCES entities(id),
  zone TEXT NOT NULL, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL, dwell_s REAL DEFAULT 0);
CREATE TABLE detections(
  id INTEGER PRIMARY KEY, frame_id INTEGER NOT NULL REFERENCES frames(id),
  entity_id INTEGER NOT NULL REFERENCES entities(id), visit_id INTEGER REFERENCES visits(id),
  type TEXT NOT NULL, activity TEXT, confidence REAL, bbox TEXT);
CREATE INDEX detections_type ON detections(type,frame_id);
CREATE TABLE alerts(
  id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
  frame_id INTEGER NOT NULL REFERENCES frames(id), entity_id INTEGER REFERENCES entities(id),
  rule TEXT NOT NULL, severity TEXT NOT NULL, zone TEXT NOT NULL, ts TEXT NOT NULL,
  message TEXT NOT NULL, action TEXT NOT NULL, occurrences INTEGER DEFAULT 1,
  cooldown_until TEXT NOT NULL, acknowledged INTEGER DEFAULT 0);
CREATE VIRTUAL TABLE frames_fts USING fts5(
  caption, objects_text, zone, content='frames', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER frames_ai AFTER INSERT ON frames BEGIN
  INSERT INTO frames_fts(rowid,caption,objects_text,zone)
  VALUES(new.id,new.caption,new.objects_text,new.zone);
END; -- frames are append-only
```

Persistence adds these, without changing a column above. Server state that must last lives in SQLite; only the SSE channel of a run being processed is held in memory.

```sql
CREATE TABLE app_policies(key TEXT PRIMARY KEY, value TEXT NOT NULL); -- value is JSON
CREATE TABLE alert_dispatches(
  alert_id INTEGER PRIMARY KEY REFERENCES alerts(id), operator TEXT NOT NULL, dispatched_at TEXT NOT NULL,
  action TEXT NOT NULL, zone TEXT NOT NULL, rule TEXT NOT NULL, severity TEXT NOT NULL);
CREATE TABLE run_options(run_id TEXT PRIMARY KEY REFERENCES runs(id), pace_ms INTEGER NOT NULL);
CREATE TABLE live_quota(day TEXT PRIMARY KEY, used INTEGER NOT NULL); -- daily live call cap
CREATE TRIGGER frames_ad AFTER DELETE ON frames BEGIN
  INSERT INTO frames_fts(frames_fts,rowid,caption,objects_text,zone)
  VALUES('delete',old.id,old.caption,old.objects_text,old.zone);
END; -- only retention deletes frames
```

All tables and triggers are created with `IF NOT EXISTS`, so an older database gains them on boot.

**Database path.** `DB_PATH` (the older `DRONE_DB` still works when it is unset). Without either: `/data/drone.db` if `/data` exists and is writable, else `./drone.db`.

**Crash recovery.** On boot, every `queued` or `processing` run becomes `interrupted`, with a summary of what it had stored. `interrupted` is final, like `done` and `failed`.

**Retention.** `retention_days` is 7, counted from `runs.started_at`. On boot and after each run finishes, older runs are deleted with their telemetry, frames (and FTS rows), detections, alerts, dispatches and options, then the visits and entities no detection refers to. Unfinished runs are never deleted.

**Cold start.** If no run is `done` on boot, the `shift_24h` scenario is replayed to completion before the server accepts requests, indexed with the precomputed vectors so that no live call is made. `AUTO_SEED=0` turns this off.

Embeddings: `gemini-embedding-001`, 768 dimensions, L2-normalized. SSE events follow this JSON Schema:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "required": ["event", "run_id", "ts", "zone", "frame_id", "data"],
  "properties": {
    "event": { "enum": ["frame", "alert"] },
    "run_id": { "type": "string" },
    "frame_id": { "type": "integer" },
    "ts": { "type": "string", "format": "date-time" },
    "zone": { "type": "string" },
    "data": {
      "oneOf": [{ "$ref": "#/$defs/frame" }, { "$ref": "#/$defs/alert" }]
    }
  },
  "$defs": {
    "frame": {
      "type": "object",
      "required": ["caption", "telemetry", "objects"],
      "properties": {
        "caption": { "type": "string" },
        "telemetry": {
          "type": "object",
          "required": ["lat", "lon", "alt_m", "battery"]
        },
        "objects": {
          "type": "array",
          "items": {
            "type": "object",
            "required": [
              "type",
              "label",
              "entity_id",
              "activity",
              "confidence",
              "visit_count",
              "dwell_s"
            ],
            "properties": {
              "type": {
                "enum": [
                  "person",
                  "car",
                  "truck",
                  "van",
                  "animal",
                  "package",
                  "other"
                ]
              },
              "label": { "type": "string" },
              "entity_id": { "type": "integer" },
              "activity": { "type": "string" },
              "confidence": { "type": "number", "minimum": 0, "maximum": 1 },
              "bbox": {
                "type": "array",
                "items": { "type": "number" },
                "minItems": 4,
                "maxItems": 4
              },
              "visit_count": { "type": "integer" },
              "dwell_s": { "type": "number" }
            }
          }
        }
      }
    },
    "alert": {
      "type": "object",
      "required": ["alert_id", "rule", "severity", "message", "action"],
      "properties": {
        "alert_id": { "type": "integer" },
        "rule": { "enum": ["after_hours", "loitering", "repeat_vehicle"] },
        "severity": { "enum": ["low", "medium", "high"] },
        "message": { "type": "string" },
        "action": {
          "type": "object",
          "required": ["command", "zone", "altitude_m", "spotlight"],
          "properties": {
            "command": { "enum": ["hover", "track", "capture_plate"] },
            "zone": { "type": "string" },
            "altitude_m": { "type": "number" },
            "spotlight": { "type": "boolean" }
          }
        }
      }
    }
  }
}
```

A simulated dispatch adds one more SSE event, named `dispatch`. It is a flat object outside the schema above:

```json
{"type": "dispatch", "alert_id": 7, "zone": "Main Gate",
 "action": {"command": "hover", "zone": "Main Gate", "altitude_m": 15, "spotlight": true},
 "dispatched_at": "2026-12-22T09:30:00.000+00:00"}
```

## 3. Files

```text
main.py              # routes, SSE, limits
agent.py             # VLM, memory, rules, Q&A
db.py                # schema, hybrid search
scenarios.json       # frames, telemetry, recorded outputs, vectors
static/index.html    # dashboard
tests/test_agent.py  # acceptance tests
requirements.txt
Dockerfile           # production image
render.yaml          # Render Blueprint
README.md            # local run and deployment
```

## 4. Endpoints

| Method | Path                        | Purpose                                                                                        |
| ------ | --------------------------- | ---------------------------------------------------------------------------------------------- |
| GET    | `/`                         | Dashboard                                                                                      |
| GET    | `/healthz`                  | Health, live-mode availability                                                                 |
| GET    | `/api/scenarios`            | Built-in scenarios                                                                             |
| POST   | `/api/runs`                 | Multipart: `scenario_id` + optional `pace_ms`, or `files[]` + `start_at` + `zone`; returns 202 |
| GET    | `/api/runs`                 | Runs of the last 7 days, newest first                                                          |
| GET    | `/api/runs/{id}`            | Status, summary, `pace_ms`, entities, telemetry                                                |
| GET    | `/api/runs/{id}/events`     | SSE stream                                                                                     |
| POST   | `/api/runs/{id}/finish`     | Stop pacing and process the remaining frames at once; returns 202                              |
| GET    | `/api/frames`               | `run_id`, `q`, `object`, `zone`, `from`, `to`                                                  |
| GET    | `/api/frames/{id}`          | Frame detail: `{frame, detections, entity_history}`                                            |
| GET    | `/api/frames/{id}/image`    | Keyframe                                                                                       |
| GET    | `/api/alerts`               | `run_id`, `severity`                                                                           |
| POST   | `/api/alerts/{id}/ack`      | Acknowledge                                                                                    |
| POST   | `/api/alerts/{id}/dispatch` | Simulated drone dispatch; optional `{operator}`                                                |
| POST   | `/api/ask`                  | `{run_id, question}` → `{answer, citations[]}`                                                 |
| GET    | `/api/policies`             | `{policy, defaults, bounds, custom}`                                                           |
| POST   | `/api/policies`             | Partial policy update, or `{"reset": true}`; same response as GET                              |

**Run history.** `GET /api/runs` returns `{"runs": [{id, mode, source, status, started_at, pace_ms, frame_count, alert_count}], "retention_days": 7}`. It lists uploads too, and there is no authentication: anyone who can reach the server can see them. `GET /api/runs/{id}` also returns `telemetry`, a list of `{ts, zone, lat, lon, alt_m, heading, battery}`, so a past run keeps its radar track after the event stream is gone.

**Frame detail.** `GET /api/frames/{id}` returns one frame for the inspector; an unknown id returns 404. It has no authentication, like the image endpoint. `GET /api/frames` is unchanged, and its `objects[].bbox` stays as stored, `[x_min, y_min, x_max, y_max]`.

- `frame`: the list's frame object plus `idx`.
- `detections`: `{id, entity_id, entity_label, type, activity, confidence, bbox, bbox_source}`. Here `bbox` is `[x, y, w, h]`, normalised to 0–1 and inside the image. `bbox_source` is `stored`, or `synthesized` when the stored box is missing or unusable: a repeatable placeholder from the detection's index and type, which does not locate the object.
- `entity_history`: for each entity in the frame, `{entity_id, entity_label, type, visit_count, total_dwell_s, appearances}`. Totals come from memory's visits. `appearances` is `[{frame_id, run_id, idx, ts, zone, activity, dwell_s, frame_ids}]`, oldest first, across the entity's scope (so it can span a day's uploads). There is one entry per visit and zone: `frame_id`, `ts` and `activity` are its first frame's, `dwell_s` is the dwell gained in it and `frame_ids` are all its frames.

**Simulated dispatch.** `POST /api/alerts/{id}/dispatch` takes an optional body `{"operator": "Autonomous Console"}` (1–80 characters; that name is the default). No flight command is sent. It records the alert's recommended action, acknowledges the alert and returns `{"ok": true, "dispatch": {alert_id, operator, dispatched_at, action, zone, rule, severity}}`, with `dispatched_at` in UTC ISO 8601. An unknown alert returns 404. An alert is dispatched once: a repeat returns the first record. If the alert escalates afterwards, it becomes unacknowledged again but keeps that record. The `dispatch` event is emitted only while the run's stream is active. Records are stored in `alert_dispatches`, so they survive a restart. Every alert in `GET /api/alerts` (and in the ack response) carries `dispatched`, `dispatched_at` (null until dispatched) and `dispatch` (the record, or null).

**Command center.** Each alert card has "Dispatch Drone", which becomes a "Dispatched ✓" badge. The radar card shows a banner for the latest dispatch and rings its zone; "Stand Down" clears the banner in that browser only and keeps the record. "Export Incident Report", enabled whenever a run is loaded, downloads `flytbase-incident-report-{run_id}.md`, built in the browser: run ID and mode, patrol summary, the policy active at export time, a timestamped alert table (severity, zone, dwell and visits, recommended action, dispatch and ack status) and the keyframe log.

**Paced playback.** `pace_ms` (default 0, clamped to 0–3000) applies to replay runs only: that many milliseconds pass between one frame's events and the next, replacing the default replay delay (`REPLAY_DELAY_S`, 0.3 s), which still applies at 0. It is stored in `run_options` and reads 0 for uploads.

`POST /api/policies` applies a valid body as a whole. An unknown key, a wrong type, an out-of-range value or equal curfew times returns 422 and changes nothing. With `reset`, the defaults are restored first and any other keys are then applied.

**Frame inspector.** An SVG overlay draws a corner-bracketed box and a label (`Blue Ford F150 • 96%`) per detection: rose for an entity with an alert in the run, else amber for a person and emerald for anything else. A synthesized box is dashed and labelled `est.`. "Boxes: ON/OFF" hides them. "Entity Cross-Frame Trail" lists each entity's visits and total dwell, with an `HH:MM • Zone` chip per appearance that opens that frame.

**Run history menu.** "History (7d)" in the top bar lists the runs of `GET /api/runs` with time, mode, status and alert count; choosing one reopens it. With no run in the URL, the dashboard opens the newest `done` run.

**Policy drawer.** A Policies button in the top bar, with an amber dot while the policy differs from the defaults, opens a slide-over with a control per key, "Reset Defaults" and "Save & Re-Run Current Scenario" ("Save Policy" when no scenario is loaded). The architecture drawer shows the active thresholds.

## 5. Acceptance and deployment

The first three cases assume the default policy.

- F150 at 08:12 and 17:40: two visits, one low alert.
- Person at main gate from 00:00: medium alert, escalating to high at 00:01.
- Normal patrol: zero alerts.
- "Show all truck events": every truck frame, nothing else.
- `repeat_visit_threshold` 3: the F150 scenario raises no alert.
- `night_loiter_s` 20: the main gate alert turns high at 00:00:20.

Docker: `python:3.11-slim`, one worker, `--port ${PORT:-8000}`, image default `PORT=7860`. `render.yaml` mounts a disk at `/data`; `README.md` covers Render and Hugging Face Spaces. Set `GEMINI_API_KEY` as a secret. Free instances sleep and lose SQLite; use an always-on instance with a persistent disk during review. Cap daily live calls. To scale past one site, move to Postgres with a vector index.
