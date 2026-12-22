"""Acceptance tests (SPEC section 5). No API key or network needed.

The end-to-end tests run a real uvicorn server. The live-mode tests run in process with a fake
google-genai client, so no real Gemini call is ever made.
"""

import base64
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import jsonschema
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DRONE_ENV_FILE"] = os.devnull  # tests never read a developer's .env, nor do their subprocesses
os.environ.pop("DB_PATH", None)  # nor touch a developer's database
os.environ["AUTO_SEED"] = "0"  # tests start from an empty database unless they ask for the demo run

import agent  # noqa: E402
import db  # noqa: E402
import main  # noqa: E402

EVENT_SCHEMA = json.loads(re.search(r"```json\n(.*?)\n```", (ROOT / "SPEC.md").read_text(), re.S).group(1))


def read_events(client, run_id):
    response = client.get(f"/api/runs/{run_id}/events")
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    for event in events:
        jsonschema.validate(event, EVENT_SCHEMA)
    return events


def wait_done(client, run_id):
    for _ in range(200):
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("done", "failed"):
            return run
        time.sleep(0.05)
    raise AssertionError("run did not finish")


# ------------------------------------------------------------------ end to end

@contextmanager
def serve(db_path, **extra_env):
    """A real uvicorn server on `db_path`, yielded as (client, process). Kill the process to crash it."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    env.update(DB_PATH=str(db_path), REPLAY_DELAY_S="0.02", **extra_env)
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            for _ in range(100):
                try:
                    if client.get("/healthz").status_code == 200:
                        break
                except httpx.TransportError:
                    time.sleep(0.1)
            yield client, process
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with serve(tmp_path_factory.mktemp("e2e") / "e2e.db") as (client, _):
        yield client


@pytest.fixture(scope="module")
def runs(server):
    """Run all three scenarios once, collecting their SSE events."""
    out = {}
    for scenario in ("f150_repeat", "night_loiter", "normal_patrol"):
        response = server.post("/api/runs", data={"scenario_id": scenario})
        assert response.status_code == 202, response.text
        assert response.json()["mode"] == "replay"
        run_id = response.json()["run_id"]
        events = read_events(server, run_id)
        out[scenario] = SimpleNamespace(id=run_id, events=events, run=wait_done(server, run_id))
    return out


def frames_of(client, **params):
    response = client.get("/api/frames", params=params)
    assert response.status_code == 200, response.text
    return response.json()["frames"]


def alerts_of(client, run_id):
    return client.get("/api/alerts", params={"run_id": run_id}).json()["alerts"]


def ask(client, run_id, question):
    response = client.post("/api/ask", json={"run_id": run_id, "question": question})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"answer", "citations"}
    assert set(body["citations"]) <= {f["id"] for f in frames_of(client, run_id=run_id)}
    return body


def test_health_dashboard_and_scenarios(server):
    health = server.get("/healthz").json()
    assert health["status"] == "ok" and health["live_available"] is False
    assert "Drone Security Analyst" in server.get("/").text
    listed = server.get("/api/scenarios").json()
    assert [s["id"] for s in listed["scenarios"]] == [
        "f150_repeat", "night_loiter", "normal_patrol", "shift_24h", "perimeter_breach"]


def test_dashboard_is_served_and_matches_the_api(server):
    response = server.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-cache"
    assert re.fullmatch(r"[0-9a-f]{32}", server.cookies["session"])
    page = response.text
    assert page == (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    for used in ("/healthz", "/api/scenarios", "/api/runs", "/events", "/api/frames", "/api/alerts", "/ack",
                 "/api/ask", "/api/policies", "addEventListener('frame'", "addEventListener('alert'"):
        assert used in page, used
    for scenario in agent.load_scenarios()["scenarios"]:
        assert scenario["id"] in page
        for frame in scenario["frames"]:
            assert f"name: '{frame['zone']}'" in page  # every patrol zone is on the radar


def test_env_file_is_loaded_without_overriding(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-file\nGEMINI_MODEL=model-from-file\n")
    env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GEMINI_MODEL")}
    env["DRONE_ENV_FILE"] = str(env_file)

    def loaded(**shell):
        code = "import os, main, agent; print(os.environ['GEMINI_API_KEY'], agent.VISION_MODEL)"
        return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**env, **shell},
                              capture_output=True, text=True, check=True).stdout.split()

    assert loaded() == ["from-file", "model-from-file"]
    assert loaded(GEMINI_API_KEY="from-shell") == ["from-shell", "model-from-file"]


def test_precomputed_vectors_are_768d_and_normalized():
    data = agent.load_scenarios()
    items = data["suggested_queries"] + [f for s in data["scenarios"] for f in s["frames"]]
    for item in items:
        vector = np.frombuffer(base64.b64decode(item["embedding"]), dtype="<f4")
        assert vector.shape == (768,)
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_f150_two_visits_one_low_alert(server, runs):
    run = runs["f150_repeat"]
    assert run.run["status"] == "done" and run.run["mode"] == "replay"
    trucks = [e for e in run.run["entities"] if e["type"] == "truck"]
    assert len(trucks) == 1 and trucks[0]["label"] == "Blue Ford F150"
    assert [v["first_seen"][11:16] for v in trucks[0]["visits"]] == ["08:12", "17:40"]
    assert [v["dwell_s"] for v in trucks[0]["visits"]] == [40, 40]
    [alert] = alerts_of(server, run.id)
    assert (alert["rule"], alert["severity"], alert["occurrences"]) == ("repeat_vehicle", "low", 3)
    assert alert["action"]["command"] == "capture_plate"
    assert "Blue Ford F150 (2 visits: 08:12, 17:40)" in run.run["summary"]


def test_loitering_escalates_the_same_alert(server, runs):
    run = runs["night_loiter"]
    raised = [e for e in run.events if e["event"] == "alert"]
    assert [(e["ts"][11:16], e["data"]["severity"]) for e in raised] == [("00:00", "medium"), ("00:01", "high")]
    assert raised[0]["data"]["alert_id"] == raised[1]["data"]["alert_id"]
    assert raised[1]["data"]["action"] == {"command": "hover", "zone": "Main Gate",
                                           "altitude_m": 15, "spotlight": True}
    [alert] = alerts_of(server, run.id)
    assert (alert["rule"], alert["severity"], alert["occurrences"]) == ("loitering", "high", 5)


def test_normal_patrol_raises_nothing(server, runs):
    run = runs["normal_patrol"]
    assert run.run["status"] == "done"
    assert not [e for e in run.events if e["event"] == "alert"]
    assert alerts_of(server, run.id) == []
    assert "No alerts." in run.run["summary"]


def test_thumbnails_are_real_images(server, runs):
    for run in runs.values():
        for frame in frames_of(server, run_id=run.id):
            response = server.get(frame["image_url"])
            assert response.headers["content-type"] == "image/jpeg"
            image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
            assert image.shape == (360, 640, 3)


def test_show_all_truck_events(server, runs):
    run = runs["f150_repeat"]
    everything = frames_of(server, run_id=run.id)
    expected = {f["id"] for f in everything if any(o["type"] == "truck" for o in f["objects"])}
    found = frames_of(server, run_id=run.id, q="Show all truck events")
    assert len(expected) == 6 and len(everything) == 10
    assert {f["id"] for f in found} == expected
    assert {f["id"] for f in frames_of(server, run_id=run.id, object="truck")} == expected
    assert frames_of(server, run_id=runs["normal_patrol"].id, q="Show all truck events") == []


def test_time_and_zone_filters(server, runs):
    run_id = runs["f150_repeat"].id
    evening = frames_of(server, run_id=run_id, q="truck events after 17:00")
    assert [f["ts"][11:19] for f in evening] == ["17:40:00", "17:40:20", "17:40:40"]
    porch = frames_of(server, run_id=run_id, zone="front_porch")
    assert [f["zone"] for f in porch] == ["Front Porch"]
    bounded = frames_of(server, run_id=run_id, **{"from": "2026-12-21T08:00:00+00:00", "to": "08:12"})
    assert [f["ts"][11:19] for f in bounded] == ["08:12:00", "08:12:20", "08:12:40"]
    assert server.get("/api/frames", params={"run_id": run_id, "from": "yesterday"}).status_code == 400


def test_suggested_query_uses_vectors_without_a_key(server, runs):
    run_id = runs["night_loiter"].id
    found = frames_of(server, run_id=run_id, q="intruder lurking near the entrance")
    assert found and all(f["zone"] == "Main Gate" for f in found)
    assert frames_of(server, run_id=run_id, q="giraffe") == []


def test_ask(server, runs):
    f150 = runs["f150_repeat"].id
    visits = ask(server, f150, "How many times did the F150 visit?")
    assert "Blue Ford F150: 2 visits (08:12 at Main Gate, 17:40 at Main Gate)" in visits["answer"]
    assert len(visits["citations"]) == 2
    assert "17:40 at Main Gate" in ask(server, f150, "When did the blue truck come?")["answer"]
    assert ask(server, f150, "Was there a red truck?")["citations"] == []
    assert ask(server, f150, "What happened today?")["citations"]

    night = ask(server, runs["night_loiter"].id, "Any alerts at the main gate?")
    assert "[high]" in night["answer"] and len(night["citations"]) == 1
    assert ask(server, runs["normal_patrol"].id, "Any suspicious activity?") == {
        "answer": "No alerts match that question.", "citations": []}
    assert server.post("/api/ask", json={"run_id": "nope", "question": "hi"}).status_code == 404


def test_ack_resume_and_errors(server, runs):
    [alert] = alerts_of(server, runs["f150_repeat"].id)
    assert server.post(f"/api/alerts/{alert['id']}/ack").json()["acknowledged"] is True
    assert server.post("/api/alerts/999999/ack").status_code == 404
    url = f"/api/runs/{runs['f150_repeat'].id}/events"
    total = len(runs["f150_repeat"].events)
    assert server.get(url, headers={"Last-Event-ID": str(total)}).status_code == 204
    assert server.get(url, headers={"Last-Event-ID": str(total - 1)}).text.count("data: ") == 1
    assert server.post("/api/runs", data={"scenario_id": "nope"}).status_code == 404
    assert server.post("/api/runs", data={}).status_code == 400
    upload = server.post("/api/runs", data={"start_at": "2026-12-22T01:00:00Z", "zone": "Main Gate"},
                         files={"files[]": ("a.jpg", b"x", "image/jpeg")})
    assert upload.status_code == 503  # replay never stands in for an upload


def test_paced_replay_streams_everything(server, runs):
    started = time.monotonic()
    response = server.post("/api/runs", data={"scenario_id": "night_loiter", "pace_ms": "50"})
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    events = read_events(server, run_id)  # returns once the server ends the stream
    elapsed = time.monotonic() - started
    run = wait_done(server, run_id)
    assert run["status"] == "done" and run["pace_ms"] == 50
    frames = [e for e in events if e["event"] == "frame"]
    assert len(frames) == 6 and elapsed >= 5 * 0.05  # five gaps between six frames
    assert [e["data"]["severity"] for e in events if e["event"] == "alert"] == ["medium", "high"]
    assert [e["event"] for e in events] == [e["event"] for e in runs["night_loiter"].events]
    assert runs["night_loiter"].run["pace_ms"] == 0


def test_pace_is_clamped_and_can_be_skipped(server):
    def start(pace_ms):
        response = server.post("/api/runs", data={"scenario_id": "night_loiter", "pace_ms": pace_ms})
        assert response.status_code == 202, response.text
        return response.json()["run_id"]

    assert wait_done(server, start("-500"))["pace_ms"] == 0
    slow = start("999999")
    run = server.get(f"/api/runs/{slow}").json()
    assert run["pace_ms"] == 3000 and run["status"] in ("queued", "processing")
    assert server.post(f"/api/runs/{slow}/finish").status_code == 202
    assert wait_done(server, slow)["status"] == "done"  # within 10 s; five 3 s gaps would take 15 s
    assert len([e for e in read_events(server, slow) if e["event"] == "frame"]) == 6
    assert server.post("/api/runs/nope/finish").status_code == 404


# ----------------------------------------------------------------- alert policy

DEFAULT_POLICY = {"after_hours_start": "22:00", "after_hours_end": "05:00", "night_loiter_s": 60,
                  "day_loiter_s": 300, "repeat_visit_threshold": 2, "cooldown_min": 10}


@pytest.fixture
def policy(server):
    """Post policy changes to the shared server; the defaults come back afterwards."""
    def post(**changes):
        response = server.post("/api/policies", json=changes)
        assert response.status_code == 200, response.text
        return response.json()

    try:
        yield post
    finally:
        post(reset=True)


def test_policy_defaults_update_and_reset(server, policy):
    body = server.get("/api/policies").json()
    assert body["policy"] == body["defaults"] == DEFAULT_POLICY and body["custom"] is False
    assert body["bounds"] == {"night_loiter_s": [10, 600], "day_loiter_s": [30, 1800],
                              "repeat_visit_threshold": [2, 10], "cooldown_min": [1, 60]}

    changed = policy(night_loiter_s=20)
    assert changed["policy"] == {**DEFAULT_POLICY, "night_loiter_s": 20} and changed["custom"] is True
    changed = policy(after_hours_start="23:30")  # partial: earlier changes stay
    assert changed["policy"]["night_loiter_s"] == 20 and changed["policy"]["after_hours_start"] == "23:30"
    assert server.get("/api/policies").json() == changed

    restored = policy(reset=True)
    assert restored["policy"] == DEFAULT_POLICY and restored["custom"] is False
    assert server.get("/api/policies").json()["policy"] == DEFAULT_POLICY


def test_policy_bounds_are_enforced(server, policy):
    for name, (low, high) in agent.POLICY_BOUNDS.items():
        assert policy(**{name: low})["policy"][name] == low
        assert policy(**{name: high})["policy"][name] == high
    before = policy(reset=True)
    bad = [{name: value} for name, (low, high) in agent.POLICY_BOUNDS.items() for value in (low - 1, high + 1)]
    bad += [{"night_loiter_s": "30"}, {"night_loiter_s": 30.5}, {"cooldown_min": True},
            {"after_hours_start": "24:00"}, {"after_hours_end": "5:00"}, {"after_hours_end": "05:60"},
            {"after_hours_start": "05:00"},  # equal to the end
            {"night_loiter": 30},  # unknown key
            {"night_loiter_s": 30, "cooldown_min": 0}]  # one bad value rejects the whole update
    for body in bad:
        assert server.post("/api/policies", json=body).status_code == 422, body
    assert server.get("/api/policies").json() == before


def test_repeat_threshold_suppresses_the_f150_alert(server, policy):
    policy(repeat_visit_threshold=3)
    run = play(server, "f150_repeat")
    assert alerts_of(server, run.id) == [] and "No alerts." in run.run["summary"]
    assert [e["visit_count"] for e in run.run["entities"] if e["type"] == "truck"] == [2]  # still counted
    policy(reset=True)
    [alert] = alerts_of(server, play(server, "f150_repeat").id)
    assert (alert["rule"], alert["severity"]) == ("repeat_vehicle", "low")


def test_night_loiter_threshold_changes_when_the_alert_escalates(server, policy):
    def raised():
        run = play(server, "night_loiter")
        return [(e["ts"][11:19], e["data"]["severity"]) for e in run.events if e["event"] == "alert"]

    policy(night_loiter_s=20)
    assert raised() == [("00:00:00", "medium"), ("00:00:20", "high")]
    policy(night_loiter_s=600)
    assert raised() == [("00:00:00", "medium")]
    policy(reset=True)
    assert raised() == [("00:00:00", "medium"), ("00:01:00", "high")]


def test_day_loiter_threshold(server, policy):
    policy(day_loiter_s=30)  # the F150 stays 40 s per visit
    rows = alert_rows(server, play(server, "f150_repeat"))
    assert [(label, rule, severity) for label, _, rule, severity, _ in rows] == [
        ("Blue Ford F150", "loitering", "high"), ("Blue Ford F150", "loitering", "high")]


def test_curfew_window(server, policy):
    policy(after_hours_start="08:00", after_hours_end="09:00")  # does not wrap midnight
    [alert, *_] = sorted(alerts_of(server, play(server, "f150_repeat").id), key=lambda a: a["id"])
    assert (alert["rule"], alert["severity"], alert["ts"][11:16]) == ("after_hours", "medium", "08:12")
    assert "after-hours presence (08:00-09:00)" in alert["message"]

    window = {**DEFAULT_POLICY, "after_hours_start": "23:30", "after_hours_end": "00:30"}
    for hour, minute, inside in ((23, 29, False), (23, 30, True), (0, 29, True), (0, 30, False), (12, 0, False)):
        assert agent.is_night(datetime(2026, 1, 1, hour, minute), window) is inside, (hour, minute)


def test_cooldown_controls_alert_merging(server, policy):
    def rows():
        return [(a["severity"], a["occurrences"])
                for a in sorted(alerts_of(server, play(server, "night_loiter").id), key=lambda a: a["id"])]

    policy(night_loiter_s=600, cooldown_min=1)  # five sightings, 20 s apart, all medium
    assert rows() == [("medium", 3), ("medium", 2)]
    policy(cooldown_min=10)
    assert rows() == [("medium", 5)]


# ---------------------------------------------------------- multi-incident scenarios

SUGGESTIONS = json.loads(re.search(
    r'<script type="application/json" id="suggestions">(.*?)</script>',
    (ROOT / "static" / "index.html").read_text(encoding="utf-8"), re.S).group(1))


def play(server, scenario):
    response = server.post("/api/runs", data={"scenario_id": scenario})
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    events = read_events(server, run_id)
    return SimpleNamespace(id=run_id, events=events, run=wait_done(server, run_id))


@pytest.fixture(scope="module")
def shift(server):
    return play(server, "shift_24h")


@pytest.fixture(scope="module")
def breach(server):
    return play(server, "perimeter_breach")


def alert_rows(server, run):
    """(entity label, zone, rule, severity, occurrences), oldest alert first."""
    labels = {e["id"]: e["label"] for e in run.run["entities"]}
    return [(labels[a["entity_id"]], a["zone"], a["rule"], a["severity"], a["occurrences"])
            for a in sorted(alerts_of(server, run.id), key=lambda a: a["id"])]


def numbers(server, run, found):
    """1-based frame numbers, as the scenario lists them."""
    order = [f["id"] for f in sorted(frames_of(server, run_id=run.id), key=lambda f: f["ts"])]
    return [order.index(i) + 1 for i in found]


def test_shift_raises_only_the_repeat_vehicle_and_trespasser_alerts(server, shift):
    assert shift.run["status"] == "done" and shift.run["mode"] == "replay"
    frames = frames_of(server, run_id=shift.id)
    assert len(frames) == 16 and (frames[0]["ts"][11:16], frames[-1]["ts"][11:16]) == ("08:10", "00:05")
    assert {f["zone"] for f in frames} == {
        "Main Gate", "Driveway", "Front Porch", "Loading Bay", "Garden", "North Perimeter"}

    assert alert_rows(server, shift) == [
        ("Blue Ford F150", "Main Gate", "repeat_vehicle", "low", 2),
        ("Person in black", "North Perimeter", "after_hours", "medium", 1),
        ("Person in black", "Main Gate", "loitering", "high", 4),  # four frames, one alert
    ]
    raised = [e for e in shift.events if e["event"] == "alert"]
    assert [(e["ts"][11:19], e["zone"], e["data"]["severity"]) for e in raised] == [
        ("17:40:00", "Main Gate", "low"), ("00:02:00", "North Perimeter", "medium"),
        ("00:02:30", "Main Gate", "medium"), ("00:03:10", "Main Gate", "high")]
    assert raised[2]["data"]["alert_id"] == raised[3]["data"]["alert_id"]  # escalated, not duplicated

    entities = {e["label"]: e for e in shift.run["entities"]}
    assert [v["first_seen"][11:16] for v in entities["Blue Ford F150"]["visits"]] == ["08:32", "17:40"]
    assert entities["White Ford Transit"]["visit_count"] == 1  # the delivery is logged, without an alert
    assert entities["Brown dog"]["type"] == "animal"  # at 22:35, and no after-hours alert
    assert entities["Person in black"]["dwell_s"] == 180


def test_breach_tracks_each_entity_across_zones(server, breach):
    assert breach.run["status"] == "done"
    frames = frames_of(server, run_id=breach.id)
    assert len(frames) == 14
    assert all("23:15" <= f["ts"][11:16] <= "23:25" for f in frames)
    assert max(sum(o["type"] in ("person", "car") for o in f["objects"]) for f in frames) == 3
    assert sorted((e["type"], e["label"]) for e in breach.run["entities"]) == [
        ("car", "Black sedan"), ("package", "Brown package"),
        ("person", "Person in grey"), ("person", "Person in red")]

    assert alert_rows(server, breach) == [
        ("Black sedan", "North Perimeter", "loitering", "high", 4),
        ("Person in grey", "North Perimeter", "loitering", "high", 3),
        ("Person in red", "North Perimeter", "after_hours", "medium", 2),
        ("Person in grey", "Loading Bay", "loitering", "high", 4),
        ("Person in red", "Loading Bay", "loitering", "high", 4),
        ("Black sedan", "Loading Bay", "loitering", "high", 3),
        ("Person in grey", "Garage", "loitering", "high", 3),
        ("Person in red", "Garage", "loitering", "high", 3),
    ]
    near = frames_of(server, run_id=breach.id, q="activity at the perimeter")  # short for North Perimeter
    assert near and {f["zone"] for f in near} == {"North Perimeter"}


def test_shift_questions(server, shift):
    def answer(question):
        body = ask(server, shift.id, question)
        return body["answer"], numbers(server, shift, body["citations"])

    text, cited = answer("How many times did the F150 visit?")
    assert "2 visits (08:32 at Main Gate, 17:40 at Main Gate)" in text and cited == [2, 9]
    assert answer("Was a package delivered?")[1] == [5, 6]
    text, cited = answer("Any alerts after midnight?")
    assert text.startswith("2 alerts.") and "F150" not in text and cited == [12, 14]
    assert answer("Where did the person in black go?") == (
        "Person in black: North Perimeter (00:02) -> Main Gate (00:02-00:05).", [12, 13])
    text, cited = answer("Any animals in the garden?")
    assert "Brown dog" in text and cited == [11]


def test_breach_multi_hop_questions(server, breach):
    def answer(question):
        body = ask(server, breach.id, question)
        return body["answer"], numbers(server, breach, body["citations"])

    path = "North Perimeter ({}) -> Loading Bay (23:18-23:20) -> Garage (23:21-23:22) -> Loading Bay (23:23)."
    text, _ = answer("Which zones did the two people move through?")
    assert text == f"Person in grey: {path.format('23:16-23:17')} Person in red: {path.format('23:17')}"
    assert answer("Where did the black sedan go?") == (
        "Black sedan: North Perimeter (23:15-23:17) -> Loading Bay (23:19-23:23) -> North Perimeter (23:24).",
        [2, 7, 13])
    # a zone named in a path question does not cut the path short
    assert "Garage" in answer("Where did the person in red go after the loading bay?")[0]
    assert "Sedan" not in answer("Trace the person in grey")[0].title()
    text, _ = answer("Any alerts at the loading bay?")
    assert text.startswith("3 alerts.") and "Garage" not in text
    assert answer("Who was at the garage after 23:22?")[1] == [10, 11]
    assert ask(server, breach.id, "Where did the white truck go?")["citations"] == []


@pytest.mark.parametrize("scenario", [s["id"] for s in agent.load_scenarios()["scenarios"]])
def test_every_suggestion_finds_something(server, scenario):
    run = play(server, scenario)
    for query in SUGGESTIONS[scenario]["searches"]:
        assert frames_of(server, run_id=run.id, q=query), query
    for question in SUGGESTIONS[scenario]["questions"]:
        cited = ask(server, run.id, question)["citations"]
        quiet = (scenario, question) == ("normal_patrol", "Any suspicious activity?")
        assert bool(cited) != quiet, question


def test_new_keyframes_are_png_and_match_their_telemetry(server, shift, breach):
    for run in (shift, breach):
        for frame in frames_of(server, run_id=run.id):
            response = server.get(frame["image_url"])
            assert response.headers["content-type"] == "image/png"
            image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
            assert image.shape == (360, 640, 3)


# ------------------------------------------------------- rules and ingestion

def test_rule_thresholds():
    day, night = datetime(2026, 1, 1, 12), datetime(2026, 1, 1, 23)
    assert agent.evaluate("person", day, 299, 1) is None
    assert agent.evaluate("person", day, 300, 1) == ("loitering", "high")
    assert agent.evaluate("person", night, 59, 1) == ("after_hours", "medium")
    assert agent.evaluate("car", night, 60, 1) == ("loitering", "high")
    assert agent.evaluate("car", day, 0, 2) == ("repeat_vehicle", "low")
    assert agent.evaluate("person", day, 0, 2) is None
    assert agent.evaluate("animal", night, 600, 1) is None
    assert agent.evaluate("person", datetime(2026, 1, 1, 5), 0, 1) is None


def test_visit_gap_and_dwell(tmp_path, monkeypatch):
    monkeypatch.setenv("DRONE_DB", str(tmp_path / "v.db"))
    db.init_db()
    with db.connect() as conn:
        entity = conn.execute("INSERT INTO entities(scope,type,label,signature) "
                              "VALUES('s','car','Car','car|||')").lastrowid
        seen = [agent.update_visit(conn, entity, "Gate", f"2026-01-01T{t}+00:00")[1:]
                for t in ("10:00:00", "10:01:30", "10:05:00", "10:15:00", "10:25:01")]
    # 90 s counts; 210 s and 600 s keep the visit but add no dwell; over 10 min is a new visit
    assert seen == [(1, 0), (1, 90), (1, 90), (1, 90), (2, 0)]


def _video(path, seconds, moving, fps=5):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    rng = np.random.default_rng(0)
    still = np.full((90, 160, 3), 80, np.uint8)
    for i in range(int(seconds * fps)):
        if moving and i % fps == 0:
            still = cv2.resize(rng.integers(0, 255, (9, 16, 3), np.uint8), (160, 90),
                               interpolation=cv2.INTER_NEAREST)
        writer.write(still)
    writer.release()
    return path.read_bytes()


def test_keyframes(tmp_path):
    still = agent.extract_keyframes([("still.mp4", _video(tmp_path / "s.mp4", 25, False))])
    assert [t for t, _ in still] == [0.0, 10.0, 20.0]  # duplicates dropped, heartbeat kept
    busy = agent.extract_keyframes([("busy.mp4", _video(tmp_path / "b.mp4", 40, True))])
    assert len(busy) == agent.MAX_KEYFRAMES
    times = [t for t, _ in busy]
    assert times == sorted(times) and all(b - a <= agent.HEARTBEAT_S for a, b in zip(times, times[1:]))
    for files, status in (([("long.mp4", _video(tmp_path / "l.mp4", 62, False))], 413),
                          ([("x.txt", b"hello")], 415), ([("x.png", b"not an image")], 415)):
        with pytest.raises(agent.MediaError) as error:
            agent.extract_keyframes(files)
        assert error.value.status == status


# ------------------------------------------------- live mode with a fake client

class FakeGemini:
    def __init__(self):
        self.vision_calls = 0
        self.vision_fails = False
        self.citations = []
        self.models = self

    def generate_content(self, model, contents, config):
        assert model == "gemini-3.5-flash-lite"
        if config.response_schema is agent.QAAnswer:
            return SimpleNamespace(text=json.dumps({"answer": "model answer", "citations": self.citations}))
        self.vision_calls += 1
        if self.vision_fails:
            raise TimeoutError("boom")
        count = sum(isinstance(c, str) and c.startswith("Frame index") for c in contents)
        van = {"type": "van", "color": "white", "make_model": "Ford Transit", "plate": "",
               "activity": "parked", "confidence": 0.9, "bbox": [0.1, 0.1, 0.5, 0.5]}
        return SimpleNamespace(text=json.dumps(
            {"frames": [{"index": i, "caption": "A white van is parked.", "objects": [van]} for i in range(count)]}))

    def embed_content(self, model, contents, config):
        assert model == "gemini-embedding-001" and config.output_dimensionality == 768
        raise RuntimeError("404 model not found")  # what a retired model does


@pytest.fixture
def live(tmp_path, monkeypatch):
    fake = FakeGemini()
    monkeypatch.setenv("DRONE_DB", str(tmp_path / "live.db"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(agent, "_client", lambda: fake)
    with TestClient(main.app) as client:
        yield client, fake


def _upload(client, images=2, start="2026-12-22T14:00:00+05:30"):
    ok, png = cv2.imencode(".png", np.full((90, 160, 3), 100, np.uint8))
    files = [("files[]", (f"{i}.png", png.tobytes(), "image/png")) for i in range(images)]
    response = client.post("/api/runs", data={"start_at": start, "zone": "main_gate"}, files=files)
    assert response.status_code == 202, response.text
    assert response.json()["mode"] == "live"
    return response.json()["run_id"]


def test_live_upload_and_citation_checks(live):
    client, fake = live
    run_id = _upload(client)
    events = read_events(client, run_id)
    assert wait_done(client, run_id)["status"] == "done"
    assert [e["zone"] for e in events] == ["Main Gate", "Main Gate"]
    frames = frames_of(client, run_id=run_id, q="white van parked")  # embeddings down: FTS5 still works
    assert len(frames) == 2
    assert client.get("/api/frames").json()["frames"] == []  # uploads are listed only by run id

    fake.citations = [frames[0]["id"], 987654]
    assert ask(client, run_id, "What did you see?") == {"answer": "model answer", "citations": [frames[0]["id"]]}
    fake.citations = [987654]  # nothing verifiable: the model answer is rejected
    assert ask(client, run_id, "What did you see?")["answer"] != "model answer"


def test_uploads_share_memory_for_the_day(live):
    client, _ = live
    first = _upload(client, start="2026-12-22T09:00:00+05:30")
    wait_done(client, first)
    second = _upload(client, start="2026-12-22T15:00:00+05:30")
    [van] = wait_done(client, second)["entities"]
    assert van["visit_count"] == 2
    [alert] = alerts_of(client, second)
    assert (alert["rule"], alert["severity"]) == ("repeat_vehicle", "low")


def test_failed_live_frames_retry_once(live):
    client, fake = live
    fake.vision_fails = True
    run_id = _upload(client)
    assert wait_done(client, run_id)["status"] == "failed"
    assert fake.vision_calls == 2
    assert [f["status"] for f in frames_of(client, run_id=run_id)] == ["failed", "failed"]


def test_real_sdk_against_local_stub(tmp_path, monkeypatch):
    """The real google-genai client, pointed at localhost: checks what we send and parse."""
    paths, embed_requests = [], []
    van = {"type": "van", "color": "white", "make_model": "", "plate": "", "activity": "parked",
           "confidence": 0.9, "bbox": [0, 0, 1, 1]}

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            paths.append(self.path)
            if "generateContent" in self.path:
                assert body["generationConfig"]["responseMimeType"] == "application/json"
                text = json.dumps({"frames": [{"index": 0, "caption": "A van.", "objects": [van]}]})
                reply = {"candidates": [{"content": {"parts": [{"text": text}], "role": "model"}}]}
            else:
                embed_requests.extend(body["requests"])
                reply = {"embeddings": [{"values": [2.0] * 768} for _ in body["requests"]]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    stub = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{stub.server_port}")
    monkeypatch.setenv("DRONE_DB", str(tmp_path / "stub.db"))  # live calls are counted in the database
    db.init_db()
    agent._make_client.cache_clear()
    try:
        frame = {"zone": "Gate", "ts": "2026-12-22T00:00:00+00:00", "image": b"\xff\xd8\xff"}
        [seen] = agent.gemini_perceive([frame], [])
        assert seen.objects[0].type == "van"
        vectors = agent.embed_texts(["a", "b"])
        assert len(vectors) == 2 and np.linalg.norm(vectors[0]) == pytest.approx(1.0, abs=1e-5)
        assert len(paths) == 2  # no retries were needed
        assert [(r["model"], r["outputDimensionality"], r["taskType"]) for r in embed_requests] == [
            ("models/gemini-embedding-001", 768, "RETRIEVAL_DOCUMENT")] * 2
    finally:
        agent._make_client.cache_clear()
        stub.shutdown()


def test_daily_cap_and_size_limit(live, monkeypatch):
    client, _ = live
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1000)
    monkeypatch.setattr(main, "MULTIPART_OVERHEAD", 1000)
    big = client.post("/api/runs", data={"start_at": "2026-12-22T14:00:00", "zone": "gate"},
                      files={"files[]": ("big.png", b"0" * 5000, "image/png")})
    assert big.status_code == 413
    monkeypatch.setenv("MAX_DAILY_LIVE_CALLS", "0")
    capped = client.post("/api/runs", data={"start_at": "2026-12-22T14:00:00", "zone": "gate"},
                         files={"files[]": ("a.png", b"x", "image/png")})
    assert capped.status_code == 429


# ---------------------------------------------------------- simulated dispatch

def dispatch_events(client, run_id):
    text = client.get(f"/api/runs/{run_id}/events").text
    return [json.loads(block.split("data: ", 1)[1]) for block in text.split("\n\n") if "event: dispatch\n" in block]


def test_dispatch_marks_and_acknowledges_the_alert(server):
    run = play(server, "perimeter_breach")
    first, second = alerts_of(server, run.id)[:2]
    assert (first["dispatched"], first["dispatched_at"], first["dispatch"]) == (False, None, None)

    response = server.post(f"/api/alerts/{first['id']}/dispatch")  # the body is optional
    assert response.status_code == 200, response.text
    body = response.json()
    record = body["dispatch"]
    assert body["ok"] is True
    assert record == {"alert_id": first["id"], "operator": "Autonomous Console",
                      "dispatched_at": record["dispatched_at"], "action": first["action"],
                      "zone": first["zone"], "rule": first["rule"], "severity": first["severity"]}
    assert datetime.fromisoformat(record["dispatched_at"]).utcoffset().total_seconds() == 0

    listed = {a["id"]: a for a in alerts_of(server, run.id)}
    assert listed[first["id"]]["dispatched"] is True and listed[first["id"]]["acknowledged"] is True
    assert listed[first["id"]]["dispatched_at"] == record["dispatched_at"]
    assert listed[second["id"]]["dispatched"] is False and listed[second["id"]]["acknowledged"] is False

    again = server.post(f"/api/alerts/{first['id']}/dispatch", json={"operator": "Someone else"})
    assert again.json()["dispatch"] == record  # the first dispatch stays on record
    other = server.post(f"/api/alerts/{second['id']}/dispatch", json={"operator": "Night desk"})
    assert other.json()["dispatch"]["operator"] == "Night desk"
    assert dispatch_events(server, run.id) == []  # the run had finished, so its channel was not active


def test_dispatch_errors(server):
    assert server.post("/api/alerts/999999/dispatch").status_code == 404
    assert server.post("/api/alerts/999999/dispatch", json={"operator": "x"}).status_code == 404
    for operator in ("", "x" * 81, 5):
        assert server.post("/api/alerts/1/dispatch", json={"operator": operator}).status_code == 422, operator


def test_dispatch_streams_on_the_active_run_and_survives_escalation(server):
    response = server.post("/api/runs", data={"scenario_id": "night_loiter", "pace_ms": "3000"})
    run_id = response.json()["run_id"]
    for _ in range(100):
        if found := alerts_of(server, run_id):
            break
        time.sleep(0.05)
    [alert] = found
    assert alert["severity"] == "medium"  # dispatched before the loitering escalation
    record = server.post(f"/api/alerts/{alert['id']}/dispatch").json()["dispatch"]
    server.post(f"/api/alerts/{alert['id']}/dispatch")  # a repeat emits nothing
    assert server.post(f"/api/runs/{run_id}/finish").status_code == 202
    assert wait_done(server, run_id)["status"] == "done"

    assert dispatch_events(server, run_id) == [{
        "type": "dispatch", "alert_id": alert["id"], "zone": "Main Gate",
        "action": alert["action"], "dispatched_at": record["dispatched_at"]}]
    [escalated] = alerts_of(server, run_id)
    assert (escalated["severity"], escalated["acknowledged"], escalated["dispatched"]) == ("high", False, True)
    assert escalated["action"]["altitude_m"] == 15
    assert escalated["dispatch"] == record and record["action"]["altitude_m"] == 25  # what was actually sent


# ------------------------------------------------------------------ frame detail

def detail_of(client, frame_id):
    response = client.get(f"/api/frames/{frame_id}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"frame", "detections", "entity_history"}
    return body


def assert_normalized(box):
    x, y, w, h = box
    assert 0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0
    assert x + w <= 1.0001 and y + h <= 1.0001


def test_frame_detail_boxes_are_normalized_xywh(server, runs):
    frames = frames_of(server, run_id=runs["f150_repeat"].id)
    for listed in frames:
        body = detail_of(server, listed["id"])
        assert {k: v for k, v in body["frame"].items() if k != "idx"} == listed  # same shape as the list
        assert len(body["detections"]) == len(listed["objects"])
        for detection, stored in zip(body["detections"], listed["objects"]):
            assert set(detection) == {"id", "entity_id", "entity_label", "type", "activity", "confidence",
                                      "bbox", "bbox_source"}
            assert_normalized(detection["bbox"])
            x1, y1, x2, y2 = stored["bbox"]
            assert detection["bbox"] == pytest.approx([x1, y1, x2 - x1, y2 - y1], abs=1e-4)
            assert detection["bbox_source"] == "stored"

    [truck] = detail_of(server, frames[1]["id"])["detections"]
    assert truck["entity_label"] == "Blue Ford F150" and truck["type"] == "truck"
    assert truck["bbox"] == pytest.approx([0.22, 0.52, 0.34, 0.28])


def test_frame_detail_history_has_both_f150_visits(server, runs):
    run_id = runs["f150_repeat"].id
    frames = frames_of(server, run_id=run_id)
    [history] = detail_of(server, frames[8]["id"])["entity_history"]  # asked from the second visit
    assert history["entity_label"] == "Blue Ford F150"
    assert (history["visit_count"], history["total_dwell_s"]) == (2, 80)
    first, second = history["appearances"]
    for appearance, at, idx in ((first, "08:12:00", 1), (second, "17:40:00", 6)):
        assert appearance["frame_id"] == frames[idx]["id"] and appearance["idx"] == idx
        assert appearance["run_id"] == run_id and appearance["zone"] == "Main Gate"
        assert appearance["ts"][11:19] == at and appearance["activity"]
        assert appearance["dwell_s"] == 40
        assert appearance["frame_ids"] == [f["id"] for f in frames[idx:idx + 3]]
    assert detail_of(server, frames[1]["id"])["entity_history"] == [history]

    empty = detail_of(server, frames[0]["id"])
    assert empty["detections"] == [] and empty["entity_history"] == []


def test_frame_detail_history_follows_zone_changes(server, breach):
    frames = frames_of(server, run_id=breach.id)
    history = {h["entity_label"]: h for h in detail_of(server, frames[9]["id"])["entity_history"]}
    assert len(history) == 2  # the two people at the garage
    for entity in history.values():
        zones = [a["zone"] for a in entity["appearances"]]
        assert zones == ["North Perimeter", "Loading Bay", "Garage", "Loading Bay"]
        assert entity["visit_count"] == 1
        assert sum(a["dwell_s"] for a in entity["appearances"]) == entity["total_dwell_s"]


def test_frame_detail_unknown_frame(server, runs):
    for missing in (987654, 0):
        response = server.get(f"/api/frames/{missing}")
        assert response.status_code == 404 and response.json()["detail"] == "unknown frame"
    assert server.get("/api/frames/99999999999999999999").status_code == 422  # not a 500 from SQLite
    assert server.get("/api/frames/abc").status_code == 422


def test_frame_detail_synthesizes_boxes_only_when_needed(tmp_path, monkeypatch):
    monkeypatch.setenv("DRONE_DB", str(tmp_path / "boxes.db"))
    boxes = [None, [0.5, 0.5, 0.5, 0.9], [220, 520, 560, 800], [0.1, 0.2, 0.3], [-0.02, 0.2, 1.03, 0.6]]
    types = ["person", "truck", "package", "person", "car"]
    with TestClient(main.app) as client:
        with db.connect() as conn:
            conn.execute("INSERT INTO runs(id,scope,mode,source,status,started_at) "
                         "VALUES('r','r','replay','test','done','2026-12-22T00:00:00+00:00')")
            frame_id = conn.execute(
                "INSERT INTO frames(run_id,idx,ts,zone,caption,objects_text,status) "
                "VALUES('r',0,'2026-12-22T10:00:00+00:00','Main Gate','','','ok')").lastrowid
            for i, (kind, box) in enumerate(zip(types, boxes)):
                entity = conn.execute("INSERT INTO entities(scope,type,label,signature) VALUES('r',?,?,?)",
                                      (kind, f"thing {i}", f"sig{i}")).lastrowid
                conn.execute("INSERT INTO detections(frame_id,entity_id,type,confidence,bbox) VALUES(?,?,?,1,?)",
                             (frame_id, entity, kind, None if box is None else json.dumps(box)))
        found = detail_of(client, frame_id)["detections"]
        assert [d["bbox_source"] for d in found] == ["synthesized"] * 4 + ["stored"]
        for detection in found:
            assert_normalized(detection["bbox"])
        assert len({tuple(d["bbox"]) for d in found}) == 5  # each object gets its own box
        assert found[-1]["bbox"] == pytest.approx([0.0, 0.2, 1.0, 0.4])  # slight overshoot is clipped
        assert detail_of(client, frame_id)["detections"] == found  # deterministic


def test_frame_detail_history_spans_a_days_uploads(live):
    client, _ = live
    first = _upload(client, start="2026-12-22T09:00:00+05:30")
    wait_done(client, first)
    second = _upload(client, start="2026-12-22T15:00:00+05:30")
    wait_done(client, second)
    frame_id = frames_of(client, run_id=second)[0]["id"]
    [van] = detail_of(client, frame_id)["entity_history"]
    assert van["visit_count"] == 2
    assert [(a["run_id"], a["ts"][11:16]) for a in van["appearances"]] == [(first, "09:00"), (second, "15:00")]


# ------------------------------------------------------ persistence and restarts

def age(run_id, days):
    started = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE runs SET started_at=? WHERE id=?", (started, run_id))


def count(table, where="1", *params):
    with db.connect() as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]


def history(client):
    response = client.get("/api/runs")
    assert response.status_code == 200, response.text
    assert response.json()["retention_days"] == 7
    return response.json()["runs"]


@pytest.fixture
def local(tmp_path, monkeypatch):
    """A database of its own, for tests that boot the app in process."""
    monkeypatch.setenv("DRONE_DB", str(tmp_path / "local.db"))
    monkeypatch.setenv("REPLAY_DELAY_S", "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_db_path_prefers_the_env_then_a_persistent_volume(tmp_path, monkeypatch):
    monkeypatch.delenv("DRONE_DB", raising=False)
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.setattr(db, "DATA_DIR", str(tmp_path / "missing"))
    assert db.db_path() == "drone.db"
    monkeypatch.setattr(db, "DATA_DIR", str(tmp_path))
    assert db.db_path() == str(tmp_path / "drone.db")
    monkeypatch.setattr(db.os, "access", lambda *_: False)  # a read-only volume
    assert db.db_path() == "drone.db"
    monkeypatch.setenv("DRONE_DB", "older.db")
    assert db.db_path() == "older.db"
    monkeypatch.setenv("DB_PATH", str(tmp_path / "new" / "set.db"))
    assert db.db_path() == str(tmp_path / "new" / "set.db")
    db.init_db()  # creates the directory
    assert Path(db.db_path()).is_file()


def test_policy_dispatches_and_pace_survive_a_killed_server(tmp_path):
    path = tmp_path / "keep.db"
    with serve(path) as (client, process):
        assert client.post("/api/policies", json={"night_loiter_s": 20}).status_code == 200
        response = client.post("/api/runs", data={"scenario_id": "night_loiter", "pace_ms": "50"})
        run_id = response.json()["run_id"]
        wait_done(client, run_id)
        [alert] = alerts_of(client, run_id)
        record = client.post(f"/api/alerts/{alert['id']}/dispatch", json={"operator": "Night desk"}).json()["dispatch"]
        policy = client.get("/api/policies").json()
        process.kill()  # no shutdown hooks run

    with serve(path) as (client, _):
        assert client.get("/api/policies").json() == policy and policy["custom"] is True
        [after] = alerts_of(client, run_id)
        assert after["dispatch"] == record and record["operator"] == "Night desk"
        assert (after["dispatched"], after["acknowledged"]) == (True, True)
        again = client.post(f"/api/alerts/{alert['id']}/dispatch").json()["dispatch"]
        assert again == record  # still the first dispatch
        run = client.get(f"/api/runs/{run_id}").json()
        assert (run["status"], run["pace_ms"]) == ("done", 50)
        [night] = [s for s in agent.load_scenarios()["scenarios"] if s["id"] == "night_loiter"]
        assert [t["zone"] for t in run["telemetry"]] == [f["zone"] for f in night["frames"]]
        assert client.get(f"/api/runs/{run_id}/events").status_code == 204
        client.post("/api/policies", json={"reset": True})


def test_boot_marks_runs_cut_off_by_a_crash_as_interrupted(tmp_path, monkeypatch):
    path = tmp_path / "crash.db"
    with serve(path) as (client, process):
        finished = play(client, "f150_repeat").id
        response = client.post("/api/runs", data={"scenario_id": "night_loiter", "pace_ms": "3000"})
        cut_off = response.json()["run_id"]
        for _ in range(100):
            if frames_of(client, run_id=cut_off):
                break
            time.sleep(0.05)
        assert client.get(f"/api/runs/{cut_off}").json()["status"] == "processing"
        process.kill()

    monkeypatch.setenv("DRONE_DB", str(path))
    with db.connect() as conn:  # a crash between accepting a run and starting it
        conn.execute("INSERT INTO runs(id,scope,mode,source,status,started_at) VALUES('q','q','replay','x',"
                     "'queued',?)", (datetime.now(timezone.utc).isoformat(),))

    with serve(path) as (client, _):
        run = client.get(f"/api/runs/{cut_off}").json()
        assert run["status"] == "interrupted"
        assert run["summary"].startswith("Interrupted by a server restart") and "1 frames" in run["summary"]
        assert client.get("/api/runs/q").json()["status"] == "interrupted"
        assert client.get(f"/api/runs/{finished}").json()["status"] == "done"
        assert client.get(f"/api/runs/{cut_off}/events").status_code == 204  # nothing to wait for
        assert len(frames_of(client, run_id=cut_off)) == 1  # what was stored is kept


def test_retention_deletes_old_runs_and_everything_under_them(local):
    with TestClient(main.app) as client:
        old, kept = play(client, "night_loiter").id, play(client, "f150_repeat").id
        [alert] = alerts_of(client, old)
        client.post(f"/api/alerts/{alert['id']}/dispatch")
        age(old, 8)
        age(kept, 6.9)
        assert [r["id"] for r in history(client)] == [kept]  # hidden before it is even deleted
        kept_entities = count("entities", "scope=?", kept)

    with TestClient(main.app) as client:  # a restart applies the window
        assert client.get(f"/api/runs/{old}").status_code == 404
        for table in ("telemetry", "frames", "alerts", "run_options"):
            assert count(table, "run_id=?", old) == 0 and count(table, "run_id=?", kept) > 0, table
        assert count("alert_dispatches") == 0
        assert count("entities", "scope=?", old) == 0 and count("entities", "scope=?", kept) == kept_entities
        assert count("visits", "entity_id NOT IN (SELECT id FROM entities)") == 0
        assert count("detections", "frame_id NOT IN (SELECT id FROM frames)") == 0
        with db.connect() as conn:  # the search index must agree with the frames left
            conn.execute("INSERT INTO frames_fts(frames_fts,rank) VALUES('integrity-check',1)")
        assert len(frames_of(client, q="truck")) == 6 and frames_of(client, q="loitering") == []
        again = play(client, "night_loiter")  # freed row ids are reused without trouble
        assert alerts_of(client, again.id)[0]["dispatched"] is False


def test_retention_also_runs_after_a_run_completes(local):
    with TestClient(main.app) as client:
        old = play(client, "night_loiter").id
        age(old, 8)
        new = play(client, "normal_patrol").id
        for _ in range(100):
            if client.get(f"/api/runs/{old}").status_code == 404:
                break
            time.sleep(0.05)
        assert client.get(f"/api/runs/{old}").status_code == 404
        assert client.get(f"/api/runs/{old}/events").status_code == 404
        assert [r["id"] for r in history(client)] == [new]


def test_retention_keeps_memory_that_a_newer_upload_shares(live):
    client, _ = live
    first = _upload(client, start="2026-12-22T09:00:00+05:30")
    wait_done(client, first)
    second = _upload(client, start="2026-12-22T15:00:00+05:30")
    wait_done(client, second)
    age(first, 8)
    assert agent.purge_expired() == [first]
    [van] = client.get(f"/api/runs/{second}").json()["entities"]
    assert van["visit_count"] == 1  # the expired visit is gone, the van is still known
    assert count("visits") == 1 and len(alerts_of(client, second)) == 1


def test_run_history_lists_the_last_week_newest_first(local):
    with TestClient(main.app) as client:
        assert history(client) == []
        first, second = play(client, "f150_repeat").id, play(client, "normal_patrol").id
        listed = history(client)
        assert [r["id"] for r in listed] == [second, first]
        assert listed[1] == {"id": first, "mode": "replay", "source": "f150_repeat", "status": "done",
                             "started_at": listed[1]["started_at"], "pace_ms": 0, "frame_count": 10,
                             "alert_count": 1}
        assert listed[0]["alert_count"] == 0


def test_empty_database_is_seeded_with_the_24h_shift(local, monkeypatch):
    monkeypatch.setenv("AUTO_SEED", "1")

    def no_live_calls():
        raise AssertionError("booting must not call Gemini")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(agent, "_client", no_live_calls)
    with TestClient(main.app) as client:
        [seeded] = history(client)  # already complete when the first request arrives
        assert (seeded["source"], seeded["status"], seeded["mode"]) == ("shift_24h", "done", "replay")
        assert (seeded["frame_count"], seeded["alert_count"]) == (16, 3)
        assert "Blue Ford F150" in client.get(f"/api/runs/{seeded['id']}").json()["summary"]
        assert agent.quota_left() == 200
    with TestClient(main.app) as client:  # a restart does not seed twice
        assert [r["id"] for r in history(client)] == [seeded["id"]]
    age(seeded["id"], 8)
    with TestClient(main.app) as client:  # once it has expired there is nothing to show, so seed again
        [fresh] = history(client)
        assert fresh["id"] != seeded["id"] and fresh["status"] == "done"


def test_daily_live_call_count_survives_a_restart(live, monkeypatch):
    client, _ = live
    monkeypatch.setenv("MAX_DAILY_LIVE_CALLS", "50")
    wait_done(client, _upload(client))
    left = client.get("/healthz").json()["live_calls_left"]
    assert left < 50
    with TestClient(main.app) as restarted:
        assert restarted.get("/healthz").json()["live_calls_left"] == left
