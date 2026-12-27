# Drone Security Analyst Agent

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![SQLite FTS5 + Vector RRF](https://img.shields.io/badge/SQLite-FTS5_%2B_Vector_RRF-003B57?logo=sqlite&logoColor=white)
![Gemini 3.5 Flash Lite](https://img.shields.io/badge/Gemini-3.5_Flash_Lite-4285F4?logo=googlegemini&logoColor=white)
![58/58 Tests Passing](https://img.shields.io/badge/Tests-58%2F58_passing-15803D)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

Turns docked-drone footage into severity-ranked alerts, a searchable visual memory and cited answers, so a
property owner does not have to watch the video. A vision-language model describes what is visible, while
plain, tested code decides what it means and whether anyone should be alerted.

**Live demo:** <https://flytbase-drone-agent-dyh7.onrender.com/>

![Command center after a replayed 24-hour shift: zone radar on the left, searchable frames in the middle, ranked alerts and Q&A on the right](docs/images/command-center.png)

> Telemetry and flight actions are simulated. Drone actions are recommendations, never flight commands.

## Contents

- [Architecture](#architecture)
- [Key capabilities](#key-capabilities)
- [Evaluation scenarios](#evaluation-scenarios)
- [Quickstart](#quickstart)
- [Configuration and limits](#configuration-and-limits)
- [API reference](#api-reference)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Scaling to 500+ drones](#scaling-to-500-drones)

## Architecture

**The VLM perceives; deterministic code decides.**

A model is good at describing an open-world scene, and unreliable at counting visits, measuring elapsed time
or applying a threshold the same way twice. So the model only returns a fixed schema of what is in each
frame. Nothing in that schema can create an alert.

```mermaid
flowchart LR
  subgraph IN["Ingestion"]
    UP["Upload<br/>mp4, jpg, png"] --> CV["OpenCV<br/>keyframes"]
    SC["Built-in<br/>scenarios"] --> RP["Replay<br/>perception"]
  end
  CV --> VLM["Gemini perception<br/>gemini-3.5-flash-lite"]
  VLM --> FUSE["Telemetry<br/>fusion"]
  RP --> FUSE
  TEL["Simulated<br/>telemetry"] --> FUSE
  subgraph CORE["Deterministic core"]
    MEM["Temporal entity<br/>memory"] --> RULES["Alert<br/>escalation"]
  end
  FUSE --> MEM
  MEM -. "known-entity digest" .-> VLM
  MEM --> DB[("Hybrid SQLite index<br/>tables, FTS5, vectors")]
  RULES --> DB
  RULES -- "SSE frame and alert events" --> UI["Command<br/>center"]
  DB --> QA["Hybrid search and<br/>citation-locked Q&A"]
  QA --> UI
```

| Question | Who answers it |
|---|---|
| What is visible in this frame? | `gemini-3.5-flash-lite` (JSON schema output, temperature 0.1) |
| Is this the same person or vehicle? | Code: plate, else type + colour + make/model |
| Is this a new visit? How long has it stayed? | Code: a gap over 10 minutes starts a visit; only gaps of 90 s or less count as dwell |
| Should we alert, and how severely? | Code: a rule engine over the active policy |
| Are the cited frames real? | Server: citations outside the retrieved rows are dropped, and an answer with none left is rejected |

Embeddings use `gemini-embedding-001` (768 dimensions). Vectors are only compared with vectors from the same
model. [SPEC.md](SPEC.md) is the full contract: schemas, rules, endpoints and acceptance criteria.

Without an API key, or when a call fails, the app degrades instead of stopping: built-in scenarios use replay
perception, search uses FTS5 plus precomputed vectors, and answers come from SQL-backed templates. Replay
never stands in for an upload.

## Key capabilities

| Capability | What it does |
|---|---|
| **Paced real-time playback** | **Live Patrol (1.5s)** streams one frame every 1.5 s over Server-Sent Events, with **Skip to End**. **Instant** plays as fast as frames process (`REPLAY_DELAY_S`, 0.3 s by default) |
| **Tactical Zone Radar** | SVG map of the property with the drone's track, current zone and alerting zones |
| **Temporal entity memory** | Recognises returning vehicles and people, and tracks visits and dwell |
| **Severity escalation** | Repeats within the cooldown merge into one alert; a higher severity escalates it and marks it unacknowledged |
| **Guardrail Policy Tuner** | Six thresholds edited in the dashboard, with no code: curfew start and end, night and day loiter times, repeat-visit count, cooldown |
| **Simulated dispatch** | One dispatch record per alert; no flight command is sent |
| **Compliance export** | Downloads a Markdown (`.md`) incident report with the active policy, alert table and keyframe log |
| **SVG bounding-box overlays** | Labelled boxes on each keyframe; an unusable box becomes a dashed `est.` placeholder, never a false location |
| **Cross-visit entity trails** | Every visit and zone for an entity, with dwell totals and chips that jump to the frame |
| **Hybrid search** | SQL filters, then FTS5 and cosine rankings merged by Reciprocal Rank Fusion (k = 60) |
| **Restart-proof persistence** | Runs, alerts, dispatches, policy and the daily call count live in SQLite, kept for 7 days. Requires the database to be on a persistent disk |

### Default alert rules

| Rule | Trigger | Severity | Recommended action |
|---|---|---|---|
| After-hours presence | Person or vehicle between 22:00 and 05:00 | Medium | Hover at 25 m and track |
| Loitering | Dwell of 60 s or more in the curfew, 300 s outside it | High | Hover at 15 m with spotlight |
| Repeat vehicle | Second visit in the same day or later | Low | Capture the plate |

Animals and packages are recorded but never alert. Alerts are deduplicated per entity and zone for 10 minutes.

## Evaluation scenarios

Five built-in scenarios run without an API key. Their keyframes are drawn, and their perception outputs and
telemetry are authored; visits, dwell and alerts are computed by the code. They exercise memory, rules, search
and the interface, not vision accuracy.

| Scenario | ID | Frames | Time span | Expected alerts (default policy) |
|---|---|---|---|---|
| Repeat Ford F150 | `f150_repeat` | 10 | 07:55 to 17:50 | 1 low: the truck returns at 17:40 |
| Midnight Gate Loitering | `night_loiter` | 6 | 23:58 to 00:01 | 1 high, escalated from medium |
| Normal Daytime Patrol | `normal_patrol` | 6 | 14:00 to 14:02 | None |
| Full 24h Property Shift | `shift_24h` | 16 | 08:10 to 00:05 | 1 low, 1 medium, 1 high |
| Perimeter Breach & Multi-Entity | `perimeter_breach` | 14 | 23:15 to 23:25 | 7 high, 1 medium |

Questions to try: *"Where did the person in black go?"* on the 24h shift, or *"Which zones did the two people
move through?"* on the perimeter breach.

## Quickstart

You need Python 3.11 or newer, or Docker. A Gemini API key is optional.

### Local Python

Run these from the repository root (a virtual environment is recommended):

```bash
pip install -r requirements.txt
```

To enable live uploads, live embeddings and live Q&A, create a `.env` file containing your key. The app loads
it on startup, and it is git-ignored.

```dotenv
GEMINI_API_KEY=your-key-here
```

Start the server:

```bash
uvicorn main:app --reload --port 8000
```

Open <http://localhost:8000>. On an empty database the first start replays the 24h shift, so the console is
already populated. Interactive API docs are at <http://localhost:8000/docs>.

### Docker

```bash
docker build -t drone-agent .
```

```bash
docker run --rm -p 8000:7860 -v drone-data:/data drone-agent
```

To run it in live mode, pass your `.env` file instead:

```bash
docker run --rm -p 8000:7860 -v drone-data:/data --env-file .env drone-agent
```

### Deploying

[render.yaml](render.yaml) is a Render Blueprint for a Docker web service with a 1 GB persistent disk at
`/data`, which needs a paid instance. The live demo runs as a Render web service with SQLite in `/tmp`, so a
fresh container starts clean and re-seeds the demo run.

> **There is no authentication.** Anyone with the URL can list runs, including uploaded footage, change the
> policy, acknowledge and dispatch alerts, and spend the day's live calls. Keep a deployment with real footage
> private.

Run one instance with one worker: a second process would mark the first one's runs as interrupted.

## Configuration and limits

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | unset | Enables live uploads, embeddings and Q&A. Never commit it |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Vision and Q&A model |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Embedding model |
| `DB_PATH` | `/data/drone.db` if `/data` is writable, else `./drone.db` | SQLite file |
| `MAX_DAILY_LIVE_CALLS` | `200` | Cap on Gemini call attempts per UTC day |
| `REPLAY_DELAY_S` | `0.3` | Delay between frames of an unpaced replay |
| `AUTO_SEED` | `1` | `0` skips the demo run on an empty database |

### System bounds

| Limit | Value |
|---|---|
| Upload size / video length / keyframes | 50 MB / 60 s / 24 |
| Upload file types | `.mp4`, `.jpg`, `.jpeg`, `.png` |
| Frames per vision call | 4 |
| Gemini call timeout / retries | 60 s / 1 |
| Visit gap / dwell gap cap | 10 min / 90 s |
| Alert cooldown | 10 min (tunable from 1 to 60) |
| Playback pace (`pace_ms`) | 0 to 3000 |
| Question length | 500 characters |
| Run retention | 7 days |

## API reference

`GET /` serves the dashboard. The API has 16 endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | Health, live availability, live calls left today |
| GET | `/api/scenarios` | Built-in scenarios and suggested queries |
| POST | `/api/runs` | Start a scenario or an upload (202) |
| GET | `/api/runs` | Runs of the last 7 days |
| GET | `/api/runs/{run_id}` | Status, summary, entities, telemetry |
| GET | `/api/runs/{run_id}/events` | SSE stream, resumable with `Last-Event-ID` |
| POST | `/api/runs/{run_id}/finish` | Stop pacing and finish at once (202) |
| GET | `/api/frames` | Search with `run_id`, `q`, `object`, `zone`, `from`, `to` |
| GET | `/api/frames/{frame_id}` | Frame, detections and entity history |
| GET | `/api/frames/{frame_id}/image` | Keyframe image |
| GET | `/api/alerts` | Alerts, filtered by `run_id` and `severity` |
| POST | `/api/alerts/{alert_id}/ack` | Acknowledge an alert |
| POST | `/api/alerts/{alert_id}/dispatch` | Simulated drone dispatch |
| GET | `/api/policies` | Active policy, defaults and bounds |
| POST | `/api/policies` | Update or reset the policy |
| POST | `/api/ask` | `{run_id, question}` to `{answer, citations[]}` |

`POST /api/runs` takes multipart form data: either `scenario_id` (with an optional `pace_ms`), or `files[]`
with `start_at` (ISO 8601) and `zone`.

```bash
curl -X POST http://localhost:8000/api/runs -F scenario_id=night_loiter
```

## Repository layout

```text
.
├── main.py              # Routes, SSE, upload limits, boot recovery and demo seeding
├── agent.py             # Perception, entity memory, rules, summaries, Q&A
├── db.py                # Schema, query parsing, hybrid search, retention
├── scenarios.json       # The five built-in scenarios and suggested queries
├── static/
│   └── index.html       # Single-page command center (Alpine.js + Tailwind)
├── tests/
│   └── test_agent.py    # Acceptance, rules, live-mode and persistence tests
├── Dockerfile           # python:3.11-slim, one Uvicorn worker
├── render.yaml          # Render Blueprint
├── requirements.txt
├── SPEC.md              # The contract the code follows
└── README.md
```

## Testing

```bash
python -m pytest tests -q
```

**58 / 58 tests pass**, with no API key and no calls to Google. They cover the acceptance scenarios, search and
Q&A, the alert rules and dwell arithmetic, the guardrail policy, dispatch, paced playback, crash recovery and
retention. End-to-end tests start a real Uvicorn server; live-mode tests use a fake client or a local stub.

## Scaling to 500+ drones

This is a single-site prototype: one dock, one process, one SQLite file. The path to a fleet is **proposed,
not built**:

| Layer | Today | At 500+ drones |
|---|---|---|
| Ingestion | Keyframe filtering in the app | Keyframe filtering on each dock's edge node, with store-and-forward |
| Transport | In-process threads | Kafka topics partitioned by `site_id`; autoscaled VLM workers with backoff and rate limits |
| Memory and rules | One memory lock in one process | Stateful consumers with one owner per site; Redis for open visits and cooldowns |
| Live updates | In-memory SSE streams | Redis pub/sub fanning out to SSE gateways |
| Storage | SQLite, FTS5, NumPy | PostgreSQL + `pgvector` with row-level tenancy; keyframes in S3 |
| Control | Simulated dispatch | OAuth2 and RBAC, operator approval, and geofence, battery and airspace checks before any flight command |

The core rule carries over: perception may improve or be replaced, but what triggers an alert, and what moves
a drone, stays in code that can be read, tested and audited.
