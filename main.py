"""HTTP routes, SSE streaming and upload limits. Run with a single worker."""

import asyncio
import json
import logging
import os
import re
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Path, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# Before `agent` is imported: it reads the model IDs at import time. Real environment variables win.
load_dotenv(os.getenv("DRONE_ENV_FILE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")))

import agent  # noqa: E402
import db  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MULTIPART_OVERHEAD = 64 * 1024
MAX_STREAMS = 100
MAX_PACE_MS = 3000
SEED_SCENARIO = "shift_24h"
STATIC_INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")

class Stream:
    """The live event channel of a run being processed. Everything that must last is in SQLite."""

    def __init__(self):
        self.events = []
        self.done = False
        self.skip = threading.Event()  # set to stop pacing and finish at once


streams: OrderedDict[str, Stream] = OrderedDict()


def recover_interrupted():
    """Close runs cut off by a crash or restart: they will never finish, and nothing streams them."""
    with db.connect() as conn:
        orphans = [r["id"] for r in conn.execute("SELECT id FROM runs WHERE status IN('queued','processing')")]
        for run_id in orphans:
            summary = f"Interrupted by a server restart; results are partial. {agent.build_summary(conn, run_id)}"
            conn.execute("UPDATE runs SET status='interrupted', summary=? WHERE id=?", (summary, run_id))
    if orphans:
        log.warning("marked %d unfinished run(s) as interrupted", len(orphans))


def apply_retention():
    """Never raises: a failed clean-up must not fail a boot or a finished run."""
    try:
        expired = agent.purge_expired()
    except Exception:
        log.exception("retention clean-up failed")
        return
    for run_id in expired:
        streams.pop(run_id, None)
    if expired:
        log.info("deleted %d run(s) older than %d days", len(expired), db.RETENTION_DAYS)


def seed_demo_run():
    """With no completed run to show, replay the 24h shift, so a first visit finds a populated console.

    It is indexed with the precomputed vectors: booting never waits for, or pays for, a live call.
    `AUTO_SEED=0` turns it off.
    """
    if os.getenv("AUTO_SEED", "1") == "0":
        return
    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM runs WHERE status='done' LIMIT 1").fetchone():
            return
    scenario = next((s for s in agent.load_scenarios()["scenarios"] if s["id"] == SEED_SCENARIO), None)
    if scenario is None:
        return
    run_id = uuid.uuid4().hex
    _insert_run(run_id, run_id, "replay", SEED_SCENARIO, 0)
    try:
        agent.process_run(run_id, run_id, agent.scenario_frames(scenario), agent.replay_perceive,
                          lambda _event: None, live_embed=False)
        log.info("seeded the %s demo run", SEED_SCENARIO)
    except Exception:
        log.exception("could not seed the demo run")
        _set_failed(run_id)


@asynccontextmanager
async def lifespan(_app):
    db.init_db()
    log.info("database: %s", os.path.abspath(db.db_path()))
    recover_interrupted()
    apply_retention()
    seed_demo_run()
    yield


app = FastAPI(title="Drone Security Analyst", lifespan=lifespan)


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/api/runs":
        length = request.headers.get("content-length")
        if length is None or not length.isdigit():
            return JSONResponse({"detail": "Content-Length required"}, status_code=411)
        if int(length) > MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD:
            return JSONResponse({"detail": "upload larger than 50 MB"}, status_code=413)
    return await call_next(request)


def _session_id(request, response):
    session = request.cookies.get("session", "")
    if not re.fullmatch(r"[0-9a-f]{32}", session):
        session = uuid.uuid4().hex
        response.set_cookie("session", session, httponly=True, samesite="lax", max_age=86400)
    return session


def _get_run(conn, run_id):
    run = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if run is None:
        raise HTTPException(404, "unknown run")
    return run


@app.get("/", include_in_schema=False)
def index(request: Request):
    response = FileResponse(STATIC_INDEX, media_type="text/html", headers={"Cache-Control": "no-cache"})
    _session_id(request, response)
    return response


@app.get("/healthz")
def healthz():
    with db.connect() as conn:
        conn.execute("SELECT 1")
    return {"status": "ok", "live_available": agent.live_available(), "live_calls_left": agent.quota_left()}


def _policy_json(policy):
    return {"policy": policy, "defaults": agent.POLICY_DEFAULTS, "bounds": agent.POLICY_BOUNDS,
            "custom": policy != agent.POLICY_DEFAULTS}


@app.get("/api/policies")
def get_policies():
    return _policy_json(agent.get_policy())


@app.post("/api/policies")
def set_policies(update: agent.PolicyUpdate):
    try:
        policy = agent.update_policy(update)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    log.info("alert policy is now %s", policy)
    return _policy_json(policy)


@app.get("/api/scenarios")
def scenarios():
    data = agent.load_scenarios()
    return {
        "scenarios": [{"id": s["id"], "name": s["name"], "description": s["description"],
                       "frame_count": len(s["frames"])} for s in data["scenarios"]],
        "suggested_queries": [q["text"] for q in data["suggested_queries"]],
    }


def _execute(run_id, scope, frames, perceive, delay):
    stream = streams[run_id]
    try:
        with db.connect() as conn:
            conn.execute("UPDATE runs SET status='processing' WHERE id=?", (run_id,))
        agent.process_run(run_id, scope, frames, perceive, stream.events.append, delay, stream.skip)
    except Exception:
        log.exception("run %s failed", run_id)
        _set_failed(run_id)
    finally:
        stream.done = True
        apply_retention()


def _set_failed(run_id):
    with db.connect() as conn:
        conn.execute("UPDATE runs SET status='failed' WHERE id=?", (run_id,))


def _insert_run(run_id, scope, mode, source, pace_ms):
    with db.connect() as conn:
        conn.execute("INSERT INTO runs(id,scope,mode,source,status,started_at) VALUES(?,?,?,?,?,?)",
                     (run_id, scope, mode, source, "queued", datetime.now(timezone.utc).isoformat()))
        conn.execute("INSERT INTO run_options(run_id,pace_ms) VALUES(?,?)", (run_id, pace_ms))


def _start_run(run_id, scope, mode, source, frames, perceive, delay=0.0, pace_ms=0):
    _insert_run(run_id, scope, mode, source, pace_ms)
    streams[run_id] = Stream()
    while len(streams) > MAX_STREAMS:
        streams.popitem(last=False)
    threading.Thread(target=_execute, args=(run_id, scope, frames, perceive, delay), daemon=True).start()
    return {"run_id": run_id, "mode": mode, "status": "queued"}


@app.post("/api/runs", status_code=202)
def create_run(
    request: Request,
    response: Response,
    scenario_id: str | None = Form(None),
    files: list[UploadFile] = File(default=[]),
    bracket_files: list[UploadFile] = File(default=[], alias="files[]"),
    start_at: str | None = Form(None),
    zone: str | None = Form(None),
    pace_ms: int = Form(0),
):
    uploads = files + bracket_files
    if bool(scenario_id) == bool(uploads):
        raise HTTPException(400, "send either scenario_id or files[]")
    session = _session_id(request, response)
    run_id = uuid.uuid4().hex

    if scenario_id:
        scenario = next((s for s in agent.load_scenarios()["scenarios"] if s["id"] == scenario_id), None)
        if scenario is None:
            raise HTTPException(404, "unknown scenario")
        pace_ms = min(max(pace_ms, 0), MAX_PACE_MS)
        delay = pace_ms / 1000.0 if pace_ms else float(os.getenv("REPLAY_DELAY_S", "0.3"))
        return _start_run(run_id, run_id, "replay", scenario_id, agent.scenario_frames(scenario),
                          agent.replay_perceive, delay, pace_ms)

    if not agent.live_available():  # replay never stands in for an upload
        raise HTTPException(503, "live analysis of uploads needs GEMINI_API_KEY")
    if not agent.quota_left():
        raise HTTPException(429, "daily live call limit reached")
    zone = " ".join((zone or "").replace("_", " ").split()).title()
    if not zone or len(zone) > 40:
        raise HTTPException(400, "zone is required (at most 40 characters)")
    try:
        start = datetime.fromisoformat((start_at or "").replace(" ", "+"))
    except ValueError:
        raise HTTPException(400, "start_at must be an ISO 8601 date-time") from None
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)

    payload, total = [], 0
    for upload in uploads:
        data = upload.file.read(MAX_UPLOAD_BYTES - total + 1)
        total += len(data)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "upload larger than 50 MB")
        payload.append((upload.filename, data))
    try:
        keyframes = agent.extract_keyframes(payload)
    except agent.MediaError as error:
        raise HTTPException(error.status, str(error)) from None

    return _start_run(run_id, f"upload:{session}:{start.date()}", "live",
                      ", ".join(name or "file" for name, _ in payload)[:200],
                      agent.upload_frames(keyframes, start, zone), agent.gemini_perceive)


@app.get("/api/runs")
def list_runs():
    with db.connect() as conn:
        return {"runs": db.list_runs(conn), "retention_days": db.RETENTION_DAYS}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    with db.connect() as conn:
        run = _get_run(conn, run_id)
        options = conn.execute("SELECT pace_ms FROM run_options WHERE run_id=?", (run_id,)).fetchone()
        return {**{k: run[k] for k in ("id", "mode", "source", "status", "summary", "started_at")},
                "pace_ms": options["pace_ms"] if options else 0, "entities": agent.run_entities(conn, run_id),
                "telemetry": db.run_telemetry(conn, run_id)}


@app.post("/api/runs/{run_id}/finish", status_code=202)
def finish_run(run_id: str):
    """Stop pacing a replay: the remaining frames are processed without waiting."""
    with db.connect() as conn:
        run = _get_run(conn, run_id)
    stream = streams.get(run_id)
    if stream:
        stream.skip.set()
    return {"run_id": run_id, "status": run["status"]}


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str, request: Request):
    """Replays the run's events, then follows. `Last-Event-ID` resumes; 204 stops EventSource."""
    with db.connect() as conn:
        _get_run(conn, run_id)
    stream = streams.get(run_id)
    last = request.headers.get("last-event-id", "")
    position = int(last) if last.isdigit() else 0
    if stream is None or (stream.done and position >= len(stream.events)):
        return Response(status_code=204)

    async def generate(sent):
        idle = 0.0
        while True:
            finished = stream.done  # read before draining so no late event is lost
            while sent < len(stream.events):
                event = stream.events[sent]
                sent += 1
                idle = 0.0
                name = event.get("event") or event["type"]  # dispatch events are flat and carry `type`
                yield f"id: {sent}\nevent: {name}\ndata: {json.dumps(event)}\n\n"
            if finished or await request.is_disconnected():
                return
            await asyncio.sleep(0.1)
            idle += 0.1
            if idle >= 15:
                idle = 0.0
                yield ": keep-alive\n\n"

    return StreamingResponse(generate(position), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/frames")
def get_frames(
    run_id: str | None = None,
    q: str | None = Query(None, max_length=500),
    object_type: str | None = Query(None, alias="object"),
    zone: str | None = None,
    from_: str | None = Query(None, alias="from"),
    to: str | None = None,
):
    with db.connect() as conn:
        try:
            rows = db.search(conn, run_id, q, object_type, zone, from_, to, agent.embed_query)
        except ValueError:
            raise HTTPException(400, "from/to must be HH:MM or ISO 8601") from None
        return {"frames": [db.frame_json(conn, row) for row in rows]}


@app.get("/api/frames/{frame_id}")
def get_frame(frame_id: int = Path(ge=0, le=2**63 - 1)):  # larger ids overflow SQLite
    with db.connect() as conn:
        detail = db.frame_detail(conn, frame_id)
    if detail is None:
        raise HTTPException(404, "unknown frame")
    return detail


@app.get("/api/frames/{frame_id}/image")
def get_image(frame_id: int):
    with db.connect() as conn:
        row = conn.execute("SELECT image FROM frames WHERE id=?", (frame_id,)).fetchone()
    if row is None or row["image"] is None:
        raise HTTPException(404, "no image")
    media = "image/png" if row["image"].startswith(b"\x89PNG") else "image/jpeg"
    return Response(row["image"], media_type=media, headers={"Cache-Control": "private, max-age=3600"})


def _alert_json(conn, row):
    dispatch = agent.get_dispatch(conn, row["id"])
    return {**dict(row), "action": json.loads(row["action"]), "acknowledged": bool(row["acknowledged"]),
            "dispatched": dispatch is not None, "dispatched_at": dispatch and dispatch["dispatched_at"],
            "dispatch": dispatch, "image_url": f"/api/frames/{row['frame_id']}/image"}


@app.get("/api/alerts")
def get_alerts(run_id: str | None = None, severity: str | None = None):
    clause, params = db.run_clause(run_id)
    if severity:
        clause += " AND severity = ?"
        params.append(severity)
    with db.connect() as conn:
        rows = conn.execute(f"SELECT * FROM alerts WHERE {clause} ORDER BY julianday(ts) DESC, id DESC", params)
        return {"alerts": [_alert_json(conn, r) for r in rows.fetchall()]}


@app.post("/api/alerts/{alert_id}/ack")
def ack_alert(alert_id: int):
    with db.connect() as conn:
        conn.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,))
        row = conn.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown alert")
        return _alert_json(conn, row)


class DispatchOrder(BaseModel):
    operator: str = Field("Autonomous Console", min_length=1, max_length=80)


@app.post("/api/alerts/{alert_id}/dispatch")
def dispatch_alert(alert_id: int, order: DispatchOrder | None = None):
    """Simulated: records the response and acknowledges the alert. No flight command is sent."""
    result = agent.dispatch_alert(alert_id, (order or DispatchOrder()).operator)
    if result is None:
        raise HTTPException(404, "unknown alert")
    run_id, record, is_new = result
    stream = streams.get(run_id)
    if is_new and stream and not stream.done:
        stream.events.append({"type": "dispatch", **{k: record[k] for k in
                              ("alert_id", "zone", "action", "dispatched_at")}})
    return {"ok": True, "dispatch": record}


class Question(BaseModel):
    run_id: str
    question: str = Field(min_length=1, max_length=500)


@app.post("/api/ask")
def ask(body: Question):
    with db.connect() as conn:
        _get_run(conn, body.run_id)
    return agent.ask(body.run_id, body.question)
