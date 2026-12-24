# Drone Security Analyst Agent

**Engineering & Architecture Report**

<span class="badge ok">58 / 58 tests passing</span> <span class="badge">Commit 442a8c3</span> <span class="badge">22 December 2026</span> <span class="badge warn">Simulated telemetry and flight actions</span>

| | |
|---|---|
| **Live deployment** | [https://flytbase-drone-agent-dyh7.onrender.com/](https://flytbase-drone-agent-dyh7.onrender.com/) |
| **Deployment target** | Docker (`python:3.11-slim`), one Uvicorn worker, Render Web Service (SQLite at `/tmp/drone.db` with cold-start auto-seeding) |
| **System status** | Working single-site prototype. Real vision, embedding and Q&A calls when `GEMINI_API_KEY` is set; replay and keyword search without it. Checked on 22 December 2026: `/healthz` ok with live mode available |
| **Models** | `gemini-3.5-flash-lite` (vision, Q&A), `gemini-embedding-001` (768-d embeddings) |

## 1. Executive Summary

A property owner with a docked drone has hours of video and almost no time to watch it. The Drone Security Analyst Agent turns that feed into three things the owner can act on: **an immediate, severity-ranked alert** when someone is where they should not be, **a searchable visual memory** ("where did the person in black go?") whose answers cite the exact keyframes, and **an incident report** listing what was seen, when, what was recommended and who dispatched. The design rests on one rule: the vision-language model only describes what is visible, and ordinary, testable code decides what it means. An alert therefore traces back to a timestamp, a dwell figure and a named threshold, not to a model's opinion.

**Two evaluation paths, one pipeline.** The built-in replay scenarios pair drawn keyframes with authored perception outputs, giving deterministic, zero-model-latency evaluation of the memory, rules, hybrid search and interface layers. Live uploads execute full multimodal VLM inference with `gemini-3.5-flash-lite`, benchmarked in Section 6.4, and feed the same memory and rule engine.

## 2. Feature Specification and Operational Requirements

### 2.1 Problem framing

A motion detector fires on a stray dog and cannot say whether the same truck came yesterday. A language model watching video can describe a scene, but it is unreliable at counting visits, measuring elapsed time or applying a threshold the same way twice. The product needs both abilities, kept apart.

### 2.2 Personas

| Persona | Job to be done | What they use |
|---|---|---|
| **Property security operator** | Know within seconds that something needs attention, and respond | Alert feed, Dispatch Drone, radar, frame inspector |
| **FlytBase Dock fleet manager** | Set guardrails, review a shift, hand over evidence | Policy tuner, 7-day history, incident report export |
| **Property owner** | Ask a plain question about what happened | Cited Q&A, run summary |

### 2.3 Core functional requirements

| ID | Requirement | Implementation |
|---|---|---|
| FR1 | Ingest footage or a scenario | `POST /api/runs`: `scenario_id`, or `files[]` + `start_at` + `zone` |
| FR2 | Describe each keyframe | Objects with type, colour, make/model, plate, activity, confidence, bounding box |
| FR3 | Remember entities across frames | Signature match, visit segmentation, dwell accumulation |
| FR4 | Raise and escalate alerts | Three rules, three severities, cooldown deduplication |
| FR5 | Recommend a drone response | Command, zone, altitude, spotlight. Never a flight command |
| FR6 | Search the visual memory | SQL filters, FTS5 and cosine similarity fused by rank |
| FR7 | Answer questions with evidence | `POST /api/ask` returns `{answer, citations[]}` |
| FR8 | Keep state across restarts | SQLite (needs a persistent disk), 7-day retention, crash recovery |

### 2.4 Alert rules (default policy)

| Rule | Trigger | Severity | Recommended action |
|---|---|---|---|
| After-hours presence | Person or vehicle inside the curfew, 22:00 to 05:00 | Medium | Hover 25 m and track |
| Loitering | Dwell of 60 s or more in the curfew, 300 s outside it | High | Hover 15 m with spotlight |
| Repeat vehicle | Second visit that day, or later | Low | Capture plate |

Animals and packages are recorded but never alert. Alerts are deduplicated on **entity + zone** for a 10-minute cooldown: repeats increment `occurrences`, and a higher severity escalates the same alert row and marks it unacknowledged again.

### 2.5 Standout capabilities

| Capability | What it does |
|---|---|
| **Paced real-time playback** | `pace_ms` (0 to 3000; the UI uses 1500) streams a patrol frame by frame over SSE, with **Skip to End** (`POST /api/runs/{id}/finish`) |
| **Tunable guardrail policies** | Six thresholds edited live in a drawer, validated server-side, stored in `app_policies`, applied once per frame |
| **Simulated dispatch and compliance export** | One dispatch record per alert (first write wins); **Export Incident Report** downloads Markdown with the active policy, alert table and keyframe log |
| **SVG bounding-box overlays** | Corner-bracketed boxes with labels; an unusable stored box becomes a dashed placeholder labelled `est.`, never a false location |
| **Cross-visit entity trails** | Every visit and zone for each entity in a frame, with dwell totals and chips that jump to the frame |
| **7-day patrol history** | Past runs reopen with their radar track. On a persistent disk, restarts keep policy, dispatches, pacing and the daily live-call count; the live demo uses `/tmp`, so a redeploy or fresh container starts clean and re-seeds the demo run |

<div class="page-break"></div>

## 3. System Architecture: Neuro-Symbolic Design

### 3.1 Core architectural thesis

**The model perceives. Code decides.**

| Concern | Owner | Why |
|---|---|---|
| What is visible in this frame | `gemini-3.5-flash-lite`, JSON schema output, temperature 0.1 | Open-world vision is what a model is good at |
| Is this the same entity | Python: plate, else type + colour + make/model | Repeatable and inspectable; a confidence score is exposed |
| Is this a new visit | Python: gap of more than 10 minutes | A definition, not a judgement |
| How long has it stayed | Python: adds only gaps of 90 s or less | Absence of footage proves nothing |
| Should we alert, how severe | Python rule engine over the active policy | Testable, tunable, explainable |
| Has this been alerted | SQL: entity + zone + cooldown | No duplicate pages to the operator |
| Which frames answer a question | SQL, FTS5, NumPy | The model sees only retrieved rows |
| Are the citations real | Server-side allow-list | A model cannot cite a frame it was not shown |

The prompt tells the model not to count visits, judge intent or raise alerts, and to treat text inside an image as scene content, never as an instruction. The stronger protection is structural: the model's output is parsed into a fixed schema, and nothing in that schema can create an alert.

### 3.2 Diagram 1: end-to-end system and data pipeline

```mermaid
flowchart TB
  UP["Upload: mp4, jpg, png<br/>up to 50 MB, 60 s of video"] --> CV["OpenCV keyframes<br/>1 fps, near-duplicate drop<br/>10 s heartbeat, max 24"]
  SC["Built-in scenario<br/>drawn frames"] --> RP["Replay perception<br/>authored outputs"]
  CV --> VLM["VLM perception<br/>gemini-3.5-flash-lite<br/>4 frames per call, JSON"]
  TEL["Simulated telemetry<br/>lat, lon, alt, heading, battery"] --> FUSE
  VLM --> FUSE["Telemetry fusion<br/>by timestamp"]
  RP --> FUSE
  FUSE --> MEM["Deterministic: temporal memory<br/>signature, visits, dwell"]
  MEM -. "known-entity digest (5.7)" .-> VLM
  MEM --> RULES["Deterministic: rule and action engine<br/>policy, cooldown, escalation"]
  MEM --> DB[("Hybrid SQLite index<br/>tables, FTS5, vectors")]
  RULES --> DB
  DB --> QA["Hybrid search and<br/>cited Q&A"]
  RULES -- "SSE frame and alert events" --> UI["Command center<br/>Alpine + Tailwind"]
  QA --> UI
  classDef core fill:#fff8ec,stroke:#b45309
  class MEM,RULES,DB core
```

**Stage notes**

- **Keyframes.** Sample at 1 fps, drop frames whose mean grey-level difference from the last kept frame is below 3.0, but keep one every 10 s. Over 24 candidates, the heartbeat frames are kept first, then the largest changes. Frames are resized to at most 960 px wide, JPEG quality 80.
- **Perception.** Four frames per call with a digest of up to 30 known entities. Failed calls retry once; then the frames are stored with status `failed`.
- **Embeddings.** Captions plus object attributes are embedded at 768 dimensions and L2-normalised. Vectors are only compared with vectors from the same `embed_model`.
- **Delivery.** Each frame's writes commit in one SQLite transaction before its events are emitted.

<div class="page-break"></div>

### 3.3 Diagram 2: database schema

```mermaid
%%{init: {"er":{"nodeSpacing":20,"rankSpacing":30,"entityPadding":6,"minEntityWidth":40,"minEntityHeight":16,"diagramPadding":4}}}%%
erDiagram
  frames ||--o{ detections : has
  runs ||--o| run_options : paces
  runs ||--o{ telemetry : records
  entities ||--o{ visits : makes
  entities ||--o{ detections : appears_in
  entities ||--o{ alerts : subject_of
  frames ||--o{ alerts : evidences
  runs ||--o{ frames : contains
  frames ||--o| frames_fts : indexes
  runs ||--o{ alerts : raises
  visits ||--o{ detections : groups
  alerts ||--o| alert_dispatches : dispatched_as

  runs {
    text id PK
    text scope
    text mode
    text source
    text status
    text summary
    text started_at
  }
  telemetry {
    text run_id PK,FK
    text ts PK
    real lat
    real lon
    real alt_m
    real heading
    real battery
    text zone
  }
  frames {
    int id PK
    text run_id FK
    int idx
    text ts
    text zone
    text caption
    text objects_text
    text status
    blob image
    blob embedding
    text embed_model
  }
  frames_fts {
    text caption
    text objects_text
    text zone
  }
  entities {
    int id PK
    text scope
    text type
    text label
    text signature
  }
  visits {
    int id PK
    int entity_id FK
    text zone
    text first_seen
    text last_seen
    real dwell_s
  }
  detections {
    int id PK
    int frame_id FK
    int entity_id FK
    int visit_id FK
    text type
    text activity
    real confidence
    text bbox
  }
  alerts {
    int id PK
    text run_id FK
    int frame_id FK
    int entity_id FK
    text rule
    text severity
    text zone
    text ts
    text message
    text action
    int occurrences
    text cooldown_until
    int acknowledged
  }
  alert_dispatches {
    int alert_id PK,FK
    text operator
    text dispatched_at
    text action
    text zone
    text rule
    text severity
  }
  run_options {
    text run_id PK,FK
    int pace_ms
  }
  app_policies {
    text key PK
    text value
  }
  live_quota {
    text day PK
    int used
  }
```

`frames_fts` is an FTS5 virtual table (`tokenize='porter unicode61'`, external content from `frames`) kept in step by two triggers: `frames_ai` on insert and `frames_ad` on delete. Indexes: `frames_time(run_id, ts, zone)` and `detections_type(type, frame_id)`. `app_policies` and `live_quota` are server-wide and have no foreign keys. The database runs in WAL mode. Column notes: `runs.mode` is `live` or `replay`; `frames.embedding` is 768 float32 values; `entities.signature` is `type|colour|make_model|plate`; `detections.bbox`, `alerts.action` and `app_policies.value` hold JSON.

### 3.4 Diagram 3: live escalation and dispatch

The **Night loitering** scenario with paced playback:

```mermaid
%%{init: {"sequence":{"actorMargin":10,"width":105,"messageMargin":24,"diagramMarginX":10,"noteMargin":6}}}%%
sequenceDiagram
  autonumber
  actor Op as Operator
  participant UI as Dashboard
  participant API as FastAPI
  participant P as Pipeline
  participant DB as SQLite
  Op->>UI: Start Night loitering
  UI->>API: POST /api/runs<br/>pace_ms 1500
  API->>DB: insert run
  API->>P: start thread
  API-->>UI: 202, run_id
  UI->>API: GET .../events (SSE)
  P->>DB: 00:00:00 new entity,<br/>visit 1, dwell 0 s
  P->>DB: insert MEDIUM<br/>after_hours alert
  P-->>UI: alert: track, 25 m
  P->>DB: 00:00:20, 00:00:40<br/>occurrences + 1
  P->>DB: 00:01:00, dwell 60 s<br/>same row now HIGH
  P-->>UI: alert: hover 15 m,<br/>spotlight
  Op->>UI: Dispatch Drone
  UI->>API: POST .../dispatch
  API->>DB: acknowledge,<br/>INSERT OR IGNORE
  API-->>UI: dispatch record
  opt Run still streaming
    API-->>UI: SSE dispatch event
  end
  Note over API,DB: Simulated: no flight command
```

The dispatch record is **write-once**: a repeat request returns the first record, and a later escalation re-opens the alert but keeps what was actually sent. It is an application-level guarantee, not a tamper-proof log, and it expires with its run after 7 days. The alert row itself is updated in place on escalation, so the earlier MEDIUM state survives only in the SSE stream.

<div class="page-break"></div>

### 3.5 Diagram 4: scaling to 500+ docked drones (proposed, not built)

```mermaid
flowchart TB
  subgraph EDGE["Per site: dock edge node"]
    direction LR
    D["Docked drone<br/>video, telemetry"] --> F["Keyframe filter<br/>change, heartbeat"] --> B["Store-and-<br/>forward buffer"]
  end
  EDGE -- "frame refs, telemetry" --> K["Kafka raw topic<br/>partitioned by site_id"]
  EDGE -- "keyframe images" --> S3[("S3 object store")]
  K --> W["Autoscaled VLM workers<br/>stateless, backoff, rate limits"]
  S3 --> W
  W --> KP["Kafka perceptions topic<br/>partitioned by site_id"]
  KP --> C["Stateful consumers, one owner per site<br/>memory, visits, dwell, rules"]
  C <--> R[("Redis<br/>open visits, cooldowns")]
  C --> PG[("PostgreSQL + pgvector<br/>row-level tenancy")]
  C --> PS["Redis pub/sub"]
  PS --> API["API and SSE gateways<br/>OAuth2 and RBAC"]
  PG --> API
  API --> OP["Operator console"]
  OP -- "approves" --> G["Human-in-the-loop<br/>safety gate"]
  G --> FC["MAVLink or dock API<br/>geofence, battery,<br/>airspace checks"]
```

**Why this shape.** Perception is stateless and slow, so it scales horizontally. Memory and rules are stateful and fast, so each site has a single owner and needs no distributed locks. Partitioning by `site_id` preserves a site's order into the workers; consumers must still re-order by timestamp, because parallel workers can finish out of order.

**Capacity estimate** (assumptions: all 500 drones airborne at once, 4 frames per call, about 4 s per call, the measured median batch time):

| Scene | Keyframes per drone | Fleet calls per second | Calls in flight |
|---|---|---|---|
| Static (heartbeat only) | 6 / min | 12.5 | about 50 |
| Constant motion (1 fps) | 60 / min | 125 | about 500 |

Real docked drones fly patrols rather than continuously, so load falls in proportion to duty cycle. Two consequences: provider rate limits, not CPU, are the first ceiling; and waiting to fill a 4-frame batch adds up to 30 s of alert latency on a static live stream, so a streaming design needs a batch timeout of a few seconds.

### 3.6 API surface

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/healthz` | Health, live availability, live calls left |
| GET | `/api/scenarios` | Built-in scenarios and suggested queries |
| POST | `/api/runs` | Start a replay or an upload (202) |
| GET | `/api/runs` | Runs of the last 7 days |
| GET | `/api/runs/{id}` | Status, summary, entities, telemetry |
| GET | `/api/runs/{id}/events` | SSE stream, resumable with `Last-Event-ID` |
| POST | `/api/runs/{id}/finish` | End pacing and finish at once (202) |
| GET | `/api/frames` | Search: `run_id`, `q`, `object`, `zone`, `from`, `to` |
| GET | `/api/frames/{id}` | Frame, detections and entity history |
| GET | `/api/frames/{id}/image` | Keyframe |
| GET | `/api/alerts` | Alerts by `run_id`, `severity` |
| POST | `/api/alerts/{id}/ack` | Acknowledge |
| POST | `/api/alerts/{id}/dispatch` | Simulated dispatch |
| POST | `/api/ask` | Question to answer and citations |
| GET, POST | `/api/policies` | Read or change the guardrail policy |

### 3.7 Code map and operating limits

| File | Lines | Responsibility |
|---|---|---|
| `main.py` | 422 | Routes, SSE, upload limits, boot recovery and seeding |
| `agent.py` | 924 | Perception, memory, rules, summary, Q&A |
| `db.py` | 512 | Schema, query parsing, hybrid search, retention |
| `static/index.html` | 1,910 | Single-page command center |
| `tests/test_agent.py` | 1,120 | Acceptance, rules, live-mode and persistence tests |

| Limit | Value |
|---|---|
| Upload size / video length / keyframes | 50 MB / 60 s / 24 |
| Frames per vision call | 4 |
| Gemini call timeout / retries | 60 s / 1 |
| Daily live-call cap (`MAX_DAILY_LIVE_CALLS`) | 200 attempts per UTC day |
| Visit gap / dwell gap cap / alert cooldown | 10 min / 90 s / 10 min |
| RRF constant / vector top-K / Q&A rows | 60 / 10 / 60 |
| In-memory SSE streams / run retention | 100 / 7 days |

## 4. Assumptions and Engineering Trade-Offs

### 4.1 Assumptions

| Area | Assumption | Consequence |
|---|---|---|
| Telemetry | Simulated for scenarios and uploads; uploads take a user-supplied start time and zone | Positions are illustrative, not measured |
| Sampling | 1 fps with near-duplicate suppression and a 10 s heartbeat | A still scene still yields evidence that someone stayed |
| Still images | Consecutive images are 10 s apart | Dwell from image sets is an estimate |
| Identity | Plate first; else type + colour + make/model, with confidence 0.98 (plate), 0.75 (make/model), 0.5 (colour only) | Lookalikes can merge, so confidence is shown |
| Dwell | Only gaps of 90 s or less count | Under-counts rather than inventing presence |
| Dwell scope | Dwell belongs to the entity's visit, not to a zone | A moving intruder can raise "loitering" on entering a new zone (see 6.3) |
| Time | Curfew compares the wall-clock time recorded in the timestamp | The uploader's UTC offset defines local time |
| Memory scope | One replay run, or one browser session per day for uploads | No cross-site or cross-week identity |
| Tenancy | Single-tenant public demo, no authentication | Anyone with the URL can list runs and uploads, change policy, dispatch and spend live calls |
| Replay | Replaces only the vision model; never stands in for an upload | Uploads return 503 without a key; runs are badged `LIVE` or `REPLAY` |
| Keyless search | Scenario vectors are hand-built concept vectors, not model output | Semantic matching without a key works for the ten suggested queries only; other text uses FTS5 |

### 4.2 Architectural trade-off matrix

| Decision | Chosen | Alternative | Why chosen | What it costs | Revisit when |
|---|---|---|---|---|---|
| Live updates | **FastAPI + SSE** | WebSockets | Traffic is one-way; native `EventSource`, `Last-Event-ID` resume, plain HTTP | No client-to-server channel; stream buffer lives in one process | Operators need to steer a drone interactively |
| Retrieval | **SQLite FTS5 + NumPy + RRF** | External vector database | One file, no extra service, hard filters are SQL, exact cosine is fast at this size | Brute-force scan, single writer | Many sites or millions of frames: `pgvector` |
| Frontend | **One Alpine + Tailwind page** | React with a build and second container | No build step, one image to deploy | A 1,910-line file; CDN dependency; Tailwind CDN warns it is not for production | More than one developer on the UI |
| Alerting | **Neuro-symbolic rules** | Ask an LLM whether to alert | Deterministic, tunable, unit-testable, explainable | New behaviour needs a new rule | Add a model as a second opinion that can annotate, never suppress |
| Concurrency | **Threads, one worker** | Task queue and workers | No broker to run | One memory lock serialises ingestion; a second process would mark the first one's runs interrupted | Moving past one site |
| Perception batching | **4 frames per call** | 1 frame per call | A quarter of the calls, shared context | One failed call loses four frames (observed, 6.4) | Streaming input |

## 5. Experiments, Iterations and Real Bugs Caught

Each entry is something that failed or surprised during the build, how it was detected, and what changed.

### 5.1 Model retirement: the specification was out of date on day one

- **Embeddings.** The first draft named `text-embedding-004`. Checking Google's deprecation page during implementation, before any API key existed, showed it had been shut down in January 2026. The default moved to `gemini-embedding-001`.
- **Vision.** The first live smoke test called `gemini-2.5-flash` and received `404 NOT_FOUND`, "no longer available to new users", even though the key's model listing still included it. The default moved to `gemini-3.5-flash-lite`.
- **Lesson.** Model IDs live in one place (`agent.py`) with `GEMINI_MODEL` and `GEMINI_EMBED_MODEL` overrides. A model listing is not proof of availability; only a real call is.

### 5.2 SDK connection lifecycle

A `genai.Client` created per call was garbage-collected before its HTTP transport finished, so every call failed with `Cannot send a request, as the client has been closed`. A mocked SDK would have hidden this. It was caught by pointing the **real** SDK at a local stub server, before any key was available. The client is now cached per API key, and `test_real_sdk_against_local_stub` keeps it that way.

### 5.3 Citation hallucination guardrail

`/api/ask` gives the model only retrieved rows and asks for a structured `citations` list. The server drops every ID outside those rows; if none survive, the **whole answer is rejected** and a deterministic template answers instead. A test feeds the fake model ID `987654` and asserts it never reaches the client. Scope: the filter covers the citation list, not frame numbers written inside the answer's prose.

### 5.4 Interface and concurrency bugs

| Symptom | Root cause | Fix |
|---|---|---|
| Every Acknowledge button rendered disabled | Alpine turns an `undefined` binding into `disabled=""` | Coerce with `!!acking[a.id]` |
| Page errors (`reading 'id'` of null) when closing the frame inspector after new data arrived | A header binding re-ran during modal teardown; all 161 assertions still passed, only the page-error listener showed it | Null-safe modal bindings |
| Error when reopening the policy drawer | The form was nulled while hidden fields stayed bound | Never null a filled form |
| Alert pulse competing with the card's entrance animation | One element can run only one `animation` declaration from competing classes | Move the pulse to a `::after` overlay |

### 5.5 Packaging: Python 3.11 and NumPy 2.5.5

The Docker build failed with `No matching distribution found for numpy==2.5.5`: that release needs Python 3.12 and the image is `python:3.11-slim`. `requirements.txt` now pins NumPy by Python version (2.4.6 below 3.12). Development on Python 3.14 alone would never have shown it.

### 5.6 Transient provider errors

`503 UNAVAILABLE` ("high demand") appeared during the live check after the model switch, a later scenario run and the evaluation in 6.4. A single immediate retry usually succeeds. In the evaluation one batch failed twice and four frames went unanalysed, which makes exponential backoff and re-processing the first reliability fix on the roadmap.

### 5.7 Experiment: the memory digest changes what the model "sees"

To keep wording stable across frames, the prompt lists known entities and asks the model to reuse their colour and plate wording. In the live evaluation, a courier in brown at 10:45 and a trespasser drawn in **black** at 00:02 were reported as the same "Person in brown". We isolated the cause by re-running the trespasser's four frames three times each way:

| Digest sent with the frames | Clothing colour reported |
|---|---|
| Empty | black, 12 of 12 |
| One entry: person, brown | **brown, 12 of 12** |

**Conclusion.** Feeding memory back into perception contaminates it: the model adopted the remembered attribute over the pixels, and the deterministic matcher then merged two people exactly as designed. The boundary in 3.1 has to hold in **both** directions. **Proposed fix (not yet applied):** remove person attributes from the digest, keeping at most plate-bearing vehicles, and do all matching in code. The sample is small and uses drawn frames, but the effect was total.

## 6. Verification Suite and Scenario Results

### 6.1 Automated tests: 58 passing

`python -m pytest tests -q` passed **58 of 58** at commit `442a8c3` while this report was written (26.8 s, no API key). End-to-end tests start a real Uvicorn server; live-mode tests use a fake client or a local stub, so no test calls Google. SSE events are validated against the JSON Schema in `SPEC.md`.

| Area | Tests |
|---|---|
| Dashboard, configuration, acceptance scenarios, search, Q&A | 13 |
| Multi-incident scenarios and multi-hop questions | 10 |
| Persistence, crash recovery, retention, seeding | 9 |
| Guardrail policy | 7 |
| Frame detail and entity history | 6 |
| Live mode: citations, retries, quota, real SDK against a stub | 5 |
| Rules, visit and dwell arithmetic, keyframes | 3 |
| Dispatch | 3 |
| Paced playback | 2 |
| **Total** | **58** |

### 6.2 Browser and container checks

The browser and container checks below were ad-hoc Playwright and Docker integration verification runs during development; none of them is part of the repository's test suite.

| Check | Result |
|---|---|
| Frame inspector, 1440 px and 390 px | 161 assertions passed |
| Policy tuner, 320 px to 1920 px | 198 assertions passed |
| Header and mission menu, 320 px to 1920 px | No horizontal overflow |
| Dispatch and report export at 1440, 1024, 390, 320 px | Passed, no console errors |
| Python 3.11 Docker image | Tests passed; data survived a hard kill |
| Deployed Render instance (read-only check, 22 December 2026) | Healthy, live mode available, five scenarios, default policy; served dashboard identical to commit `442a8c3`; a stored F150 run shows one LOW alert at 17:40 |

### 6.3 Scenario results (replay, default policy)

Captured by running all five scenarios while writing this report. Frame descriptions, detections and telemetry are authored fixtures; dwell, visits, alerts and actions are computed by the code.

| Scenario | Frames | Time span | Alerts | Processing time* |
|---|---|---|---|---|
| Repeat Ford F150 | 10 | 07:55 to 17:50 | 1 low | 70 ms |
| Midnight gate loitering | 6 | 23:58 to 00:01 | 1 high (from medium) | 42 ms |
| Normal daytime patrol | 6 | 14:00 to 14:02 | none | 43 ms |
| Full 24h property shift | 16 | 08:10 to 00:05 | 1 low, 1 medium, 1 high | 111 ms |
| Perimeter breach, multi-entity | 14 | 23:15 to 23:25 | 7 high, 1 medium | 83 ms |

\*Without pacing or model calls, in process, on a 2-vCPU Codespace (Python 3.14). Median search latency was 4.5 to 6.0 ms and template answers took 5 to 7 ms.

#### Repeat Ford F150

| Time | Frame description | Computed state | Alert and action |
|---|---|---|---|
| 08:12:00 to 08:12:40 | "A blue Ford F150 pickup pulls up to the main gate", stops, reverses away | Visit 1, dwell 0, 20, 40 s | None: daytime, first visit |
| 12:30:00 | "A courier in a yellow jacket leaves a brown package on the front porch" | New person and package | None |
| 17:40:00 | "A blue Ford F150 pickup approaches the main gate again" | **Visit 2**, dwell 0 s | **LOW** repeat_vehicle: capture plate |
| 17:40:20 to 17:40:40 | Waits with plate 7XKR921 visible, drives away | Dwell 20, 40 s | Same alert, 3 occurrences |

#### Midnight gate loitering

| Time | Frame description | Dwell | Alert and action |
|---|---|---|---|
| 23:58:00 | "The driveway is dark and quiet" | | None |
| 00:00:00 | "A person in a black hoodie stands at the main gate in the dark" | 0 s | **MEDIUM** after_hours: track at 25 m |
| 00:00:20, 00:00:40 | Paces, peers through the bars | 20, 40 s | Merged |
| 00:01:00 | "The same person is still lingering at the main gate" | 60 s | **HIGH** loitering: hover 15 m, spotlight |
| 00:01:20 | Reaches for the latch | 80 s | Same alert, 5 occurrences in total |

With `night_loiter_s` set to 20, the escalation moves to 00:00:20. With `repeat_visit_threshold` set to 3, the F150 scenario raises nothing. Both are covered by tests.

#### Normal daytime patrol

| Time | Observed | Alert |
|---|---|---|
| 14:00:00 to 14:02:30 | Intact fence, black cat in the back yard, parked silver Honda Civic, package by the door, gardener crossing the driveway, closed gate | **None.** "Any suspicious activity?" answers "No alerts match that question." |

#### Full 24h property shift

| Time and zone | Frame description | Computed state | Alert and action |
|---|---|---|---|
| 08:32, Main Gate | Blue Ford F150 arrives and stops | Visit 1, dwell 30 s | None |
| 10:45 to 10:46, Gate, Loading Bay, Porch | White van; courier in brown delivers a parcel | 1 visit, dwell 50 s | None |
| 17:40, Main Gate | F150 returns | Visit 2 | **LOW**: capture plate |
| 22:35, Garden | Stray brown dog | Animal | None, although after hours |
| 00:02:00, North Perimeter | Person in black climbs the fence | Dwell 0 s | **MEDIUM**: track at 25 m |
| 00:02:30, Main Gate | Walks to the gate | Dwell 30 s | **MEDIUM** (new zone, new alert) |
| 00:03:10, Main Gate | Lingers | Dwell 70 s | Escalates to **HIGH**: hover 15 m, spotlight |
| 00:04 to 00:05, Main Gate | Still waiting | Dwell 120, 180 s | Merged |

"Where did the person in black go?" returns `North Perimeter (00:02) -> Main Gate (00:02-00:05)` with two citations.

#### Perimeter breach, multiple entities

| Entity | North Perimeter | Loading Bay | Garage |
|---|---|---|---|
| Black sedan | MEDIUM 23:15:50, **HIGH** 23:17:10 | **HIGH** 23:19:30 | |
| Person in grey | MEDIUM 23:16:30, **HIGH** 23:17:55 | **HIGH** 23:18:40 | **HIGH** 23:21:10 |
| Person in red | MEDIUM 23:17:10 (stays medium) | **HIGH** 23:18:40 | **HIGH** 23:21:10 |

Every HIGH means hover at 15 m with spotlight. Total dwell reaches 170 s (sedan), 430 s (grey) and 390 s (red). "Which zones did the two people move through?" returns each path: North Perimeter, Loading Bay, Garage, Loading Bay.

**Observed limitation.** Dwell follows the visit across zones, so later zones alert at HIGH on arrival, and one intrusion produces eight alert cards. Grouping them into a single incident and reporting dwell per zone is a roadmap item.

### 6.4 Live Gemini results

**Smoke test (22 December 2026).** One synthetic night image of a red truck, uploaded through the real pipeline:

| Step | Result |
|---|---|
| Vision | "A red truck is parked on a driveway at night near a garage with its headlights on." Type `truck`, confidence 0.95 |
| Bounding box | Returned `[0.395, 0.485, 0.805, 0.885]`; IoU of about 0.98 with the drawn shape |
| Embedding | `gemini-embedding-001`, 768-d, L2 norm 1.000000 |
| Rule engine (23:30) | MEDIUM after_hours, hover 25 m and track |
| Q&A | Correct colour, vehicle and concern, with one valid citation |
| Calls | All four returned HTTP 200 |

**Evaluation over the scenario frames.** The real model processed all 52 drawn keyframes, then the real memory and rule engine ran on its output. It is a single run on cartoon images: a pipeline probe, not an accuracy benchmark.

| Scenario | Frames analysed | Object types correct | Colour matched | Plates read | Usable boxes | Final alerts compared with replay |
|---|---|---|---|---|---|---|
| F150 | 10 / 10 | 8 / 8 | 8 / 8 | 3 / 3 | 2 / 8 | Same |
| Loitering | 6 / 6 | 5 / 5 | 0 / 5 ("dark" for black) | | 2 / 5 | Same |
| Normal patrol | 6 / 6 | 4 / 4 | 4 / 4 | | 0 / 4 | Same (none) |
| 24h shift | 16 / 16 | 16 / 16 | 11 / 16 | 4 / 4 | 12 / 16 | Same rules and times; two people merged (5.7) |
| Perimeter breach | 10 / 14 | 16 / 16 | 16 / 16 | | 8 / 16 | Degraded: after a lost batch, Loading Bay alerts came at 23:23:40 and Garage alerts 40 to 100 s late |
| **Total** | **48 / 52** | **49 / 49** | **39 / 49** | **7 / 7** | **24 / 49** | |

Object counts cover analysed frames only, with no extra detections. Four-frame batches took 1.8 to 10.9 s (median about 4 s, retries included).

**What this shows.**

1. **Type and plate perception held up** on these frames: no missed or invented objects, every plate correct.
2. **Attribute wording is unstable** ("dark" or "black"), and attribute-based identity depends on it.
3. **Box format is inconsistent.** Despite the prompt asking for `[x_min, y_min, x_max, y_max]` in 0 to 1, 23 of 49 boxes came back on a 0 to 1000 scale and 4 had reversed corners (2 of them in both groups). The guard rejected all 25 bad boxes, so none was drawn in the wrong place; they appear as dashed `est.` placeholders. All 24 accepted boxes had IoU of at least 0.5. Rescaling and re-ordering would raise usable, accurate boxes from 24 to 34.
4. **Partial failure is visible but costly:** failed frames are stored and counted, yet alerts that depend on them arrive late.

<div class="page-break"></div>

## 7. AI Tool Usage and Development Workflow

The system was architected and built iteratively inside GitHub Codespaces, using AI coding and reasoning tools selectively to accelerate boilerplate scaffolding, test expansion, and specification sanity-checking while I owned the system design, core logic, and verification.

### 7.1 Workflow and tooling

* **Architecture & Spec Sanity-Check:** I defined the neuro-symbolic boundary, SQLite schemas, deterministic alert rules, and acceptance criteria in `SPEC.md`, using an LLM assistant to sanity-check edge cases and API contracts before writing code.
* **Core Implementation & UI:** I structured the FastAPI backend, hybrid FTS5/vector retrieval, and Alpine/Tailwind command center around strict module boundaries, using an AI coding assistant in the IDE to accelerate repetitive boilerplate, CSS styling, and synthetic test fixtures.
* **Verification & Audits:** I designed the multi-scenario test matrix and drove automated `pytest` suites (expanding from 19 to 58 tests) alongside Playwright browser checks and Docker container validation.

### 7.2 Method

1. **Spec first.** `SPEC.md` locks down architecture, schemas, file layout, endpoints, rules, and acceptance cases before implementation begins.
2. **Repository guardrails.** A project rulebook enforces the neuro-symbolic split (perception-only VLM, deterministic code decisions), keeps secrets out of version control, and requires passing `pytest` runs after every change.
3. **Incremental milestones.** Each feature was built and verified one step at a time against existing regression tests so the test suite grew steadily from 19 to 58 without breaking prior functionality.
4. **End-to-end verification.** Beyond unit tests, every release was checked against a live Uvicorn server, a local SDK stub, headless Chromium across mobile and desktop viewports, a live Gemini smoke test, and a Python 3.11 Docker container.
5. **Continuous spec alignment.** `SPEC.md` was updated after each milestone to match the implemented API and persistence behavior.

### 7.3 Key engineering interventions

* **Deprecated model migration:** When Google's deprecation page showed `text-embedding-004` had been shut down, and a live smoke test showed `gemini-2.5-flash` was unavailable to new API keys, I updated the configuration layer to `gemini-embedding-001` and `gemini-3.5-flash-lite` with environment-variable overrides.
* **Zero in-memory state persistence:** Early iterations kept pacing, policies, and dispatches in memory; I refactored persistence to store all operational state in SQLite (`app_policies`, `alert_dispatches`, `run_options`, `live_quota`) with crash recovery and 7-day retention without altering core schema columns.
* **SSE modal teardown race:** Headless browser audits uncovered page errors when closing the Frame Inspector after live data refreshed; I added null-safe modal bindings to eliminate the race condition.
* **Public demo accessibility:** To keep evaluation friction-free without login walls, the live deployment runs as a single-tenant public demo with rate-limited API quotas (`MAX_DAILY_LIVE_CALLS`) and documented single-tenant caveats in Section 4.1.

**Takeaway.** AI tools accelerated routine scaffolding and test generation, while every architectural boundary, rule threshold, bug diagnosis, and deployment trade-off remained under my direct engineering control.

## 8. New Tools Learned and Production Roadmap

### 8.1 New to this build

| Technology | What I learned |
|---|---|
| **SQLite FTS5** (`porter unicode61`) | External-content virtual tables need triggers for both insert and delete, or retention silently corrupts the index; a test runs FTS5's `integrity-check` |
| **Reciprocal Rank Fusion** | `score = sum of 1 / (60 + rank)` merges BM25 and cosine rankings without calibrating their scales |
| **Server-Sent Events** | Event IDs give free resume; returning 204 stops `EventSource` reconnecting; keep-alive comments every 15 s |
| **Playwright headless audits** | Assert on page errors and layout geometry, not only on the DOM; then look at screenshots |

### 8.2 Four-phase roadmap: from one container to 500+ drones

| Phase | Scope | Exit criteria |
|---|---|---|
| **1. Trustworthy single site** | Normalise model boxes; remove person attributes from the digest; exponential backoff and re-processing of failed frames; OAuth2 login; incident grouping and per-zone dwell; a labelled set of real drone footage | Measured precision and recall on real footage; no silently lost frames |
| **2. Edge ingestion** | Dock-side keyframe filtering with store-and-forward; images to S3; Kafka partitioned by site; autoscaled VLM workers with rate limiting | A site survives a network outage without data loss; alert latency target met at 20 sites |
| **3. Multi-tenant state** | Stateful consumers per site; Redis for open visits, cooldowns and SSE fan-out; PostgreSQL + `pgvector`; OAuth2 and RBAC with tenant isolation; append-only audit log | 500-drone load test; tenant isolation tests; failover without duplicate alerts |
| **4. Closed loop with humans in charge** | Operator approval before any MAVLink or dock command; geofence, battery and airspace checks; two-person rule for high-risk actions; kill switch | Simulator trials, then supervised flights; every command traceable to an approver |

The core decision carries through all four phases: **perception may get better or be replaced, but what triggers an alert, and what moves a drone, stays in code that can be read, tested and audited.**
