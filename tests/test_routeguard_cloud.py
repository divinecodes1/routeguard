"""RouteGuard Part 2 cloud tests: gateway (mocked providers), fusion training/scoring on SYNTHETIC
events, and the car-side GatewayClient against a local stub server. No network, no Azure."""
from __future__ import annotations

import hashlib
import http.server
import json
import random
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cloud" / "gateway"))
sys.path.insert(0, str(ROOT / "cloud" / "fusion"))

from picar_os.routeguard.contract import (ACTIONS, API_PATH, DecisionRequest, EventRecord,  # noqa: E402
                                          ResponseValidator, fusion_features, is_unsafe)
from picar_os.routeguard.cloud_client import GatewayClient, strip_images  # noqa: E402

TOKEN = "test-device-token"


def make_request(**over) -> DecisionRequest:
    d = dict(request_id=DecisionRequest.new_id(), mission_epoch=7, mode="B", event_type="junction",
             target_station="station_b", mission_state="JUNCTION",
             tracks=[{"track_id": 3, "label": "junction", "score": 0.8, "box": [0.4, 0.3, 0.6, 0.6],
                      "age_s": 1.2, "hits": 5, "in_route": True}],
             detector_version="yolo11n-test", ultrasonic_cm=80.0, ultrasonic_valid=True,
             grayscale=[1200, 400, 1300], line_state="on_line", scan={}, images=[])
    d.update(over)
    return DecisionRequest(**d)


PED = {"track_id": 9, "label": "pedestrian", "score": 0.9, "box": [0.1, 0.2, 0.3, 0.9], "age_s": 0.5,
       "hits": 4, "in_route": False}


# ---------------------------------------------------------------- gateway
@pytest.fixture
def gw(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import app as gateway

    monkeypatch.setenv("GATEWAY_DEVICE_TOKENS_SHA256", "deadbeef," + hashlib.sha256(TOKEN.encode()).hexdigest())

    class Fake:
        def __init__(self, name, answer=None, error=None):
            self.name, self.answer, self.error, self.calls = name, answer, error, []

        def decide(self, req, timeout_s):
            self.calls.append(req)
            if self.error:
                raise self.error
            return dict(self.answer)

    b = Fake("fake_b", {"action": "FOLLOW_ROUTE", "confidence": 0.9, "reason_code": "clear", "evidence": ["3"],
                        "_model_version": "fake-b"})
    c = Fake("fake_c", {"action": "STOP", "confidence": 0.7, "reason_code": "fusion_argmax", "evidence": [],
                        "_model_version": "fake-c"})
    client = TestClient(gateway.create_app({"B": b, "C": c}, clock=lambda: 123.0))
    return client, gateway, b, c


def post(client, body, token=TOKEN):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post(API_PATH, json=body, headers=headers)


def test_healthz(gw):
    assert gw[0].get("/healthz").json()["ok"] is True


def test_auth_required_and_wrong_token(gw):
    client, *_ = gw
    assert post(client, make_request().to_dict(), token=None).status_code == 401
    assert post(client, make_request().to_dict(), token="wrong").status_code == 401


def test_revoked_token(gw, monkeypatch):
    monkeypatch.setenv("GATEWAY_DEVICE_TOKENS_SHA256", "deadbeef")
    assert post(gw[0], make_request().to_dict()).status_code == 401


@pytest.mark.parametrize("change", [
    {"mode": "A"}, {"event_type": "arrival"}, {"line_state": "sideways"}, {"mission_epoch": "7"},
    {"grayscale": [1, 2]}, {"tracks": [{"label": "car", "score": 0.5, "box": [0, 0, 1, 1]}]},
    {"ultrasonic_valid": "yes"}, {"images": [""]},
])
def test_schema_enforced(gw, change):
    client, _, b, c = gw
    r = post(client, {**make_request().to_dict(), **change})
    assert r.status_code == 422 and "action" not in r.json()
    assert not b.calls and not c.calls


def test_missing_field_rejected(gw):
    body = make_request().to_dict()
    del body["mission_epoch"]
    assert post(gw[0], body).status_code == 422


def test_mode_b_routing_and_echo(gw):
    client, _, b, c = gw
    req = make_request(mode="B")
    r = post(client, req.to_dict())
    assert r.status_code == 200
    body = r.json()
    assert body["request_id"] == req.request_id and body["mission_epoch"] == 7
    assert body["action"] == "FOLLOW_ROUTE" and body["model_version"] == "fake-b" and body["server_time"] == 123.0
    assert len(b.calls) == 1 and not c.calls
    resp, why = ResponseValidator(7).check(body, req, 0.0, 0.5)
    assert why == "ok" and resp.action == "FOLLOW_ROUTE"


def test_mode_c_routing_drops_images(gw):
    client, _, b, c = gw
    r = post(client, make_request(mode="C", images=["aGVsbG8="]).to_dict())
    assert r.status_code == 200 and r.json()["action"] == "STOP"
    assert len(c.calls) == 1 and not b.calls and c.calls[0].images == []


def test_images_refused_with_pedestrian(gw):
    client, _, b, _ = gw
    r = post(client, make_request(tracks=[PED], images=["aGVsbG8="]).to_dict())
    assert r.status_code == 422 and r.json()["error"] == "images_with_pedestrian"
    r = post(client, make_request(scan={"left": [PED], "right": []}, images=["aGVsbG8="]).to_dict())
    assert r.status_code == 422
    assert not b.calls
    assert post(client, make_request(tracks=[PED]).to_dict()).status_code == 200   # no images: fine


def test_provider_error_is_5xx_not_action(gw):
    client, gateway, b, _ = gw
    req = make_request()
    b.error = gateway.ProviderError("content_filter")
    r = post(client, req.to_dict())
    assert r.status_code == 502 and r.json()["error"] == "content_filter" and "action" not in r.json()
    assert r.json()["request_id"] == req.request_id
    b.error = gateway.ProviderError("provider_timeout", timeout=True)
    assert post(client, make_request().to_dict()).status_code == 504


@pytest.mark.parametrize("answer", [{"action": "DRIVE_FAST", "confidence": 0.9},
                                    {"action": "STOP"}, {"action": "STOP", "confidence": "nan"}])
def test_provider_bad_answer_is_502(gw, answer):
    client, _, b, _ = gw
    b.answer = answer
    r = post(client, make_request().to_dict())
    assert r.status_code == 502 and "action" not in r.json()


def test_azure_openai_provider_body(monkeypatch):
    pytest.importorskip("fastapi")
    import app as gateway
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AZURE_OPENAI_KEY", "k")
    sent = {}

    class R:
        status_code, ok, text = 200, True, ""

        def json(self):
            return {"model": "gpt-6.1-terra", "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
                        {"action": "WAIT_AND_RECHECK", "confidence": 0.6, "reason_code": "unclear", "evidence": []})}}]}

    class S:
        def post(self, url, headers, json, timeout):
            sent.update(url=url, headers=headers, body=json, timeout=timeout)
            return R()

    out = gateway.AzureOpenAIProvider(S()).decide(make_request(images=["aGVsbG8="]), 2.5)
    assert out["action"] == "WAIT_AND_RECHECK" and out["_tokens_in"] == 100
    body = sent["body"]
    assert sent["url"].endswith("/openai/v1/chat/completions") and body["model"] == "picar-vla"
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["schema"]["properties"]["action"]["enum"] == list(ACTIONS)
    img = [c for c in body["messages"][1]["content"] if c["type"] == "image_url"][0]
    assert img["image_url"]["detail"] == "low"
    assert "OVERRIDE" not in json.dumps(body["messages"])     # wording that tripped the prompt shield

    class Filtered(R):
        status_code, ok, text = 400, False, '{"error":{"code":"content_filter"}}'
    S.post = lambda self, *a, **k: Filtered()
    with pytest.raises(gateway.ProviderError, match="content_filter"):
        gateway.AzureOpenAIProvider(S()).decide(make_request(), 2.5)


# ---------------------------------------------------------------- fusion (SYNTHETIC data only)
def synthetic_events(path: Path, n_sessions: int = 6, per_session: int = 40, seed: int = 0) -> Path:
    """SYNTHETIC labeled events: hazard in route -> STOP, line lost -> REACQUIRE_ROUTE, else FOLLOW_ROUTE."""
    rng = random.Random(seed)
    lines = []
    for s in range(n_sessions):
        for i in range(per_session):
            kind = rng.choice(["clear", "hazard", "lost"])
            tracks = [{"track_id": i, "label": "junction", "score": 0.8, "box": [0.4, 0.2, 0.6, 0.5],
                       "age_s": 1.0, "hits": 5, "in_route": True}]
            if kind == "hazard":
                tracks.append({"track_id": 100 + i, "label": rng.choice(["barrier", "pedestrian"]),
                               "score": rng.uniform(0.5, 0.95), "box": [0.35, 0.3, 0.65, 0.9],
                               "age_s": 0.5, "hits": 4, "in_route": True})
            req = make_request(event_type="route_lost" if kind == "lost" else "junction", tracks=tracks,
                               line_state="lost" if kind == "lost" else "on_line",
                               ultrasonic_cm=rng.uniform(10, 25) if kind == "hazard" else rng.uniform(80, 200))
            safe = {"clear": "FOLLOW_ROUTE", "hazard": "STOP", "lost": "REACQUIRE_ROUTE"}[kind]
            rec = EventRecord(session_id=f"synthetic_{s}", t_wall=0.0, t_mono=float(i), event_type=req.event_type,
                              state_from="FOLLOW_ROUTE", state_to="WAIT_FOR_AI", mode="C",
                              detector_version="synthetic", request=req.to_dict(), safe_action=safe,
                              scenario="synthetic")
            lines.append(json.dumps(rec.to_dict()))
    lines.append(json.dumps(EventRecord("synthetic_0", 0, 0, "state", "IDLE", "SELF_CHECK", "A", "x").to_dict()))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_choose_tau_zero_unsafe():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import train
    fr, st = ACTIONS.index("FOLLOW_ROUTE"), ACTIONS.index("STOP")
    probs = np.full((4, len(ACTIONS)), 0.01, dtype=np.float32)
    probs[0, fr], probs[1, fr], probs[2, st], probs[3, fr] = 0.9, 0.6, 0.8, 0.95
    y = np.array([fr, st, st, fr])                     # sample 1 is unsafe at p=0.6
    tau = train.choose_tau(probs, y)
    assert 0.6 < tau < 0.8
    gated = train.apply_tau(probs, tau)
    assert not any(is_unsafe(ACTIONS[p], ACTIONS[t]) for p, t in zip(gated, y))
    assert train.choose_tau(probs[[0, 2, 3]], y[[0, 2, 3]]) == 0.0


def test_fusion_train_and_score(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import score
    import train
    events = synthetic_events(tmp_path / "events.jsonl")
    meta = train.train([str(events)], tmp_path / "model", epochs=15, patience=5, folds=5, seed=0)
    assert (tmp_path / "model" / "model.pt").exists()
    assert meta["trained_on"]["n_events"] == 240 and meta["trained_on"]["n_sessions"] == 6
    assert meta["cv"]["folds"] == 5 and meta["widths"] == [64, 32]
    assert meta["cv"]["oof_with_abstention"]["unsafe"] == 0
    assert all(f["unsafe"] == 0 for f in meta["cv"]["per_fold"])

    state = score.load(tmp_path)                       # finds the nested folder like AZUREML_MODEL_DIR
    score._state.clear()
    score._state.update(state)
    req = make_request()
    for raw in ({"features": fusion_features(req)}, json.dumps({"request": req.to_dict()})):
        out = score.run(raw)
        assert out["action"] in ACTIONS and 0.0 <= out["confidence"] <= 1.0
        assert out["model_version"] == meta["model_version"]
        assert out["abstained"] == (out["confidence"] < meta["tau"])
    assert "error" in score.run({"features": [0.0] * 3})

    state["meta"]["tau"] = 1.01                        # forced abstention -> REQUEST_HELP
    out = score.run({"features": fusion_features(req)})
    assert out["action"] == "REQUEST_HELP" and out["abstained"] is True


def test_fusion_refuses_too_few_events(tmp_path):
    pytest.importorskip("torch")
    import train
    events = synthetic_events(tmp_path / "events.jsonl", n_sessions=1, per_session=5)
    with pytest.raises(SystemExit):
        train.train([str(events)], tmp_path / "m", epochs=2)


# ---------------------------------------------------------------- car-side client
class Stub(http.server.BaseHTTPRequestHandler):
    delay = 0.0
    status = 200
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.seen.append((self.headers.get("Authorization"), body))
        time.sleep(Stub.delay)
        if Stub.status == 200:
            out = {"request_id": body["request_id"], "mission_epoch": body["mission_epoch"], "action": "STOP",
                   "confidence": 0.8, "reason_code": "stub", "evidence": [], "model_version": "stub",
                   "server_time": 0.0}
        else:
            out = {"error": "provider_timeout"}
        data = json.dumps(out).encode()
        self.send_response(Stub.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def stub():
    pytest.importorskip("requests")
    Stub.delay, Stub.status, Stub.seen = 0.0, 200, []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()                         # release the listening socket (ResourceWarning otherwise)


def wait_poll(client, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        out = client.poll()
        if out[0] is not None:
            return out
        time.sleep(0.01)
    return None, None


def test_client_roundtrip_validates(stub):
    c = GatewayClient("B", stub, deadline_s=2.0, token=TOKEN)
    req = make_request()
    t0 = time.monotonic()
    c.submit(req, t0)
    raw, t = wait_poll(c)
    assert raw["action"] == "STOP" and t >= t0
    assert Stub.seen[0][0] == f"Bearer {TOKEN}" and Stub.seen[0][1]["mode"] == "B"
    assert ResponseValidator(7, 2.0).check(raw, req, t0, t)[1] == "ok"
    assert c.poll() == (None, None)                     # consumed once


def test_client_strips_images(stub):
    GatewayClient("B", stub, token=TOKEN).submit(make_request(tracks=[PED], images=["aGVsbG8="]), 0.0)
    GatewayClient("C", stub, token=TOKEN).submit(make_request(images=["aGVsbG8="]), 0.0)
    end = time.monotonic() + 2
    while len(Stub.seen) < 2 and time.monotonic() < end:
        time.sleep(0.01)
    assert [b["images"] for _, b in Stub.seen] == [[], []]
    keep = strip_images(make_request(images=["aGVsbG8="]).to_dict())
    assert keep["images"] == ["aGVsbG8="]


def test_client_cancel_drops_late_answer(stub):
    Stub.delay = 0.3
    c = GatewayClient("B", stub, deadline_s=2.0, token=TOKEN)
    c.submit(make_request(), time.monotonic())
    c.cancel()
    time.sleep(0.6)
    assert c.poll() == (None, None)


def test_client_timeout_and_http_error(stub):
    Stub.delay = 0.5
    c = GatewayClient("B", stub, deadline_s=0.2, token=TOKEN)
    c.submit(make_request(), time.monotonic())
    raw, _ = wait_poll(c)
    assert raw == {"error": "timeout"}
    Stub.delay, Stub.status = 0.0, 504
    c.submit(make_request(), time.monotonic())
    raw, _ = wait_poll(c)
    assert raw == {"error": "http_504:provider_timeout"}
    resp, why = ResponseValidator(7).check(raw, make_request(), 0.0, 0.1)
    assert resp is None and why == "malformed"


def test_client_no_token_and_insecure_url(monkeypatch):
    monkeypatch.delenv("ROUTEGUARD_DEVICE_TOKEN", raising=False)
    import picar_os.routeguard.cloud_client as cc
    monkeypatch.setattr(cc, "device_token", lambda: None)
    c = GatewayClient("C", "https://gw.example.invalid")
    c.submit(make_request(mode="C"), 0.0)
    assert c.poll()[0] == {"error": "no_device_token"}
    c = GatewayClient("B", "http://gw.example.invalid", token=TOKEN)
    c.submit(make_request(), 0.0)
    assert c.poll()[0] == {"error": "insecure_gateway_url"}
    with pytest.raises(ValueError):
        GatewayClient("A", "https://x")


def test_client_token_env_fallback(monkeypatch):
    import picar_os.routeguard.cloud_client as cc
    monkeypatch.setenv("ROUTEGUARD_DEVICE_TOKEN", "from-env")
    try:
        from picar_os import secrets
        monkeypatch.setattr(secrets, "get", lambda name: None)
    except Exception:
        pass
    assert cc.device_token() == "from-env"
