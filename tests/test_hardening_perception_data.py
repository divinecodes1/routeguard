"""Hardening tests for perception/data: camera reconnect + staleness, perception races, GPS
parsing, recorders on disk-full / power-loss, black-box robustness, training/eval tooling.
Hardware-free."""
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from picar_os import camera as camera_mod          # noqa: E402
from picar_os import teleop_recorder as tr_mod     # noqa: E402
from picar_os.camera import Camera                 # noqa: E402
from picar_os.gps import GpsService, Places, parse_nmea   # noqa: E402
from picar_os.perception import Perception         # noqa: E402
from picar_os.settings import Settings             # noqa: E402
from picar_os.teleop_recorder import TeleopRecorder  # noqa: E402
from picar_os.vision import Target                 # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bb = _load("blackbox_hardening", "tools/blackbox.py")


# ============================================================== GPS
def nmea(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def test_nmea_good_sentence_still_parses():
    d = parse_nmea(nmea("GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W"))
    assert d["valid"] and abs(d["lat"] - 48.1173) < 1e-4 and abs(d["lon"] - 11.5167) < 1e-4


@pytest.mark.parametrize("body", [
    "GPRMC,123519,A,4807.038,X,01131.000,E,022.4,084.4,230394,003.1,W",   # bad hemisphere
    "GPRMC,123519,A,4875.038,N,01131.000,E,022.4,084.4,230394,003.1,W",   # 75 minutes
    "GPRMC,123519,A,9507.038,N,01131.000,E,022.4,084.4,230394,003.1,W",   # latitude 95
    "GPRMC,123519,A,4807.038,N,,E,022.4,084.4,230394,003.1,W",            # lat without lon
    "GPRMC,123519,A,4807.038,N,01131.000,E,nan,084.4,230394,003.1,W",     # NaN speed
    "GPGGA,123519,4807.038,N,01131.000,E,1,08,inf,545.4,M,46.9,M,,",      # inf HDOP
    "GPRMC,123519,A,48.038,N,01131.000,E,022.4,084.4,230394,003.1,W",     # too short
])
def test_nmea_garbage_with_valid_checksum_is_rejected(body):
    assert parse_nmea(nmea(body)) is None


def test_compass_ignores_nan_and_garbage():
    gps = GpsService(SimpleNamespace(s=Settings()))
    assert gps.update_compass(float("nan")) is False
    assert gps.update_compass("north") is False
    assert gps.compass is None
    assert gps.update_compass(370.0) is True
    assert 0 <= gps.compass[0] < 360


def test_places_survive_corrupt_and_invalid_files(tmp_path):
    p = tmp_path / "places.json"
    p.write_text('{"home": {"name": "home", "lat": 1.0, "lon": 2.0}, "bad": {"lat": "x"}, "nan": '
                 '{"name": "nan", "lat": NaN, "lon": 0}}')
    places = Places(p)
    assert set(places.items) == {"home"}
    p.write_text("[1, 2, 3]")                      # valid JSON, wrong shape
    assert Places(p).items == {}
    p.write_bytes(b'{"home": ')                    # torn by a power cut
    assert Places(p).items == {}
    p.write_bytes(b"\xff\xfe\x00garbage")          # undecodable
    assert Places(p).items == {}


def test_places_save_is_atomic(tmp_path):
    p = tmp_path / "places.json"
    places = Places(p)
    places.add("Garage", 1.0, 2.0)
    assert json.loads(p.read_text())["garage"]["lat"] == 1.0
    assert not (tmp_path / "places.json.tmp").exists()


# ============================================================== camera
class FlakyPicam:
    """Fake Picamera2 whose captures can be made to fail."""

    def __init__(self):
        self.started = False
        self.fail = False
        self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True

    def set_controls(self, c):
        pass

    def capture_array(self, _name):
        time.sleep(0.005)
        if self.fail:
            raise RuntimeError("camera frontend timeout")
        return np.full((48, 64, 3), 100, np.uint8)


class FlakyCamera(Camera):
    opens = 0
    open_fails = 0

    def _open(self):
        type(self).opens += 1
        if type(self).open_fails > 0:
            type(self).open_fails -= 1
            raise RuntimeError("no imx500 camera connected")
        self._picam = FlakyPicam()
        if not self.on_demand:
            self._start_stream()


def _wait(cond, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def fast_camera():
    with mock.patch.object(camera_mod, "REOPEN_S", 0.05), mock.patch.object(camera_mod, "MAX_CAPTURE_FAILS", 3), \
            mock.patch.object(camera_mod, "FRAME_STALE_S", 0.2):
        FlakyCamera.opens, FlakyCamera.open_fails = 0, 0
        yield FlakyCamera


def test_camera_missing_at_boot_is_retried(fast_camera):
    fast_camera.open_fails = 2
    cam = fast_camera(width=64, height=48)
    cam.start()
    try:
        assert _wait(lambda: cam.available and cam.snapshot() is not None)
        assert fast_camera.opens == 3
        assert cam.error is None
    finally:
        cam.stop()


def test_lost_camera_is_closed_reopened_and_stale_frame_not_served(fast_camera):
    cam = fast_camera(width=64, height=48)
    cam.start()
    try:
        assert _wait(lambda: cam.snapshot() is not None)
        first = cam._picam
        first.fail = True
        assert _wait(lambda: first.closed), "camera was not closed after repeated capture failures"
        # the old frame is never handed to the AI as the current view while the camera is down
        assert cam.snapshot() is None or cam._picam is not first
        assert _wait(lambda: cam.available and cam._picam is not first and cam.snapshot() is not None)
    finally:
        cam.stop()


def test_stale_frame_is_not_returned(fast_camera):
    cam = fast_camera(width=64, height=48)
    cam.start()
    try:
        assert _wait(lambda: cam.snapshot() is not None)
        cam._picam.fail = True
        assert _wait(lambda: cam.snapshot() is None, timeout=1.0)
        assert cam.status()["stale"] is True
        assert cam.jpeg_for_ai() is None
    finally:
        cam.stop()


def test_frame_set_directly_still_served_in_simulation():
    cam = Camera(simulate=True)
    cam._frame = np.zeros((48, 64, 3), np.uint8)
    assert cam.snapshot() is not None
    assert cam.status()["stale"] is False


# ============================================================== perception
def test_perception_snapshot_survives_target_cleared_mid_read():
    tgt = Target("color", 0.1, 0.0, 0.2, (10, 10, 20, 20))
    reads = {"n": 0}

    class Racy(Perception):
        @property
        def target(self):
            reads["n"] += 1
            return tgt if reads["n"] == 1 else None     # perception thread clears it after the check

        @target.setter
        def target(self, v):
            pass

    import collections
    p = object.__new__(Racy)                       # no __init__: cv2 cascades are not needed here
    p.camera, p.store = Camera(simulate=True), SimpleNamespace(s=Settings())
    p.detector, p.paused, p.thermal, p.cpu_temp, p.hz = None, False, "ok", None, 0.0
    p.objects, p.objects_t, p.lane = [], 0.0, None
    p.motion = collections.deque(maxlen=40)
    snap = p.snapshot()
    assert snap["target"]["kind"] == "color"


def test_lane_detector_tiny_frame_returns_none():
    from picar_os.perception import LaneDetector
    assert LaneDetector().detect(np.zeros((4, 4, 3), np.uint8)) is None


# ============================================================== teleop recorder
class FakeCam:
    def __init__(self):
        self.seq, self.on_demand = 0, False
        self.frame = np.zeros((120, 160, 3), np.uint8)

    def new_frame(self):
        self.seq += 1

    def frame_with_seq(self):
        return self.seq, self.frame


class FakeBrain:
    def __init__(self):
        self.lock = threading.Lock()
        self.manual_speed, self.manual_steer = 0.5, 0.0
        self.telemetry = {"mode": "manual", "speed": 20, "steer": 0.0}


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def rig(tmp_path):
    clock, front = Clock(), FakeCam()
    rec = TeleopRecorder(FakeBrain(), front, None, base_dir=tmp_path, clock=clock, wall=lambda: 1_765_000_000.0)
    rec._run = lambda: None
    yield rec, front, clock
    if rec.recording:                          # close steps.jsonl (ResourceWarning otherwise)
        rec.stop("failure")


def test_same_task_same_second_gets_its_own_folder(rig):
    rec, front, _ = rig
    a = rec.start("drive")
    front.new_frame(); rec.record_step()
    rec.stop("success")
    b = rec.start("drive")
    assert b.episode_id != a.episode_id
    front.new_frame(); rec.record_step()
    rec.stop("success")
    for ep in (a, b):
        lines = (rec.base_dir / ep.episode_id / "steps.jsonl").read_text().splitlines()
        assert len(lines) == 1                       # episodes never share a step log


def test_concurrent_start_only_one_wins(rig):
    rec, _, _ = rig
    results = []

    def go():
        try:
            rec.start("race")
            results.append("ok")
        except RuntimeError:
            results.append("busy")

    ts = [threading.Thread(target=go) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert results.count("ok") == 1
    rec.stop("discard")


def test_erase_last_tolerates_torn_line_and_keeps_file_open(rig):
    rec, front, clock = rig
    rec.start("erase")
    for _ in range(5):
        front.new_frame(); rec.record_step(); clock.t += 1.0
    rec._steps_f.write('{"step": 99, "t": 4.')    # torn line, as after a full disk
    rec._steps_f.flush()
    assert rec.erase_last(2.5) == 2
    front.new_frame(); assert rec.record_step()   # still recording into an open file
    lines = (rec.dir / "steps.jsonl").read_text().splitlines()
    assert all(json.loads(x) for x in lines) and len(lines) == 4
    assert not (rec.dir / "steps.jsonl.tmp").exists()
    rec.stop("success")


def test_disk_full_pauses_recording(rig):
    rec, front, clock = rig
    rec.start("disk")
    with mock.patch.object(tr_mod.shutil, "disk_usage", return_value=SimpleNamespace(free=10 * 2**20)):
        front.new_frame()
        assert rec.record_step() is False
        assert "disk almost full" in rec.status()["error"]
    clock.t += tr_mod.DISK_CHECK_S + 0.1
    front.new_frame()
    assert rec.record_step() is True                # space is back: recording resumes
    assert rec.status()["error"] is None
    rec.stop("success")


def test_failed_jpeg_write_leaves_no_tmp(rig, tmp_path):
    rec, front, _ = rig
    rec.start("jpeg")
    front.new_frame()
    with mock.patch.object(Path, "write_bytes", side_effect=OSError(28, "No space left on device")), \
            pytest.raises(OSError):
        rec._save_frame(front, "front", 0, 160, rec.dir)
    assert not list((rec.dir / "front").glob("*.tmp"))
    rec.stop("discard")


def test_start_rejects_nan_rate(rig):
    rec, _, _ = rig
    with pytest.raises(ValueError):
        rec.start("x", rate_hz=float("nan"))
    assert not rec.recording


# ============================================================== black box
def _sample(t, **kw):
    r = {"t": t, "boot": "b1", "kind": "s", "app_ok": True, "svc": None, "svc_pid": None}
    r.update(kw)
    return r


def test_blackbox_app_down_without_systemctl_does_not_crash():
    recs = [_sample(100 + i) for i in range(6)] + [_sample(106 + i, app_ok=False) for i in range(3)]
    res = bb.analyze(recs)
    assert res["failure"] == "app_down"
    assert "stopped" in res["verdict"]


def test_blackbox_load_skips_non_record_lines(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"t": 1, "kind": "s", "boot": "a"}\n5\n"str"\n{"kind": "s"}\n{"t": 2, "kind": "s", "boot": "a"}\n{"t": 3,')
    recs = bb.load([f])
    assert [r["t"] for r in recs] == [1, 2]
    assert bb.analyze(recs)["verdict"] == "not enough data"


def test_blackbox_prune_keeps_newest(tmp_path):
    for i in range(5):
        (tmp_path / f"2026120{i}-000000-bootx.jsonl").write_text("")
    bb.prune(tmp_path, 2)
    assert sorted(p.name for p in tmp_path.glob("*.jsonl")) == ["20261203-000000-bootx.jsonl",
                                                              "20261204-000000-bootx.jsonl"]


def test_blackbox_write_survives_disk_full(tmp_path):
    rec = bb.Recorder(tmp_path, 1, True)
    with mock.patch.object(bb.os, "fsync", side_effect=OSError(28, "No space left on device")):
        rec.write({"t": 1})                           # must not raise and kill the recorder
    assert rec.write_errors == 1
    rec.f.close()


# ============================================================== training / evaluation
def test_label_parser_rejects_nan_and_negative_ids(tmp_path):
    from training.common import parse_label_line, read_labels
    with pytest.raises(ValueError):
        parse_label_line("0 nan 0.5 0.1 0.1")
    with pytest.raises(ValueError):
        parse_label_line("0 0.5 0.5 inf 0.1")
    lbl = tmp_path / "a.txt"
    lbl.write_text("-1 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError):
        read_labels(lbl)


def test_dataset_qa_flags_nan_label():
    from training.dataset_tools import check_label_text
    rows, problems = check_label_text("0 nan nan nan nan\n")
    assert rows == [] and problems


def test_read_predictions_skips_torn_line_and_nan(tmp_path):
    from training.common import read_predictions
    f = tmp_path / "detections.jsonl"
    f.write_text(json.dumps({"image": "s/a", "detections": [
        {"label": "pedestrian", "score": 0.9, "box": [0.1, 0.1, 0.2, 0.2]},
        {"label": "pedestrian", "score": float("nan"), "box": [0.1, 0.1, 0.2, 0.2]}]}) + "\n" + '{"image": "s/b", "det')
    preds = read_predictions(f)
    assert list(preds) == ["s/a"] and len(preds["s/a"]) == 1


def test_convert_tolerates_torn_steps_and_nan(tmp_path):
    conv = _load("convert_hardening", "training/vla/convert_to_lerobot.py")
    d = tmp_path / "ep"
    d.mkdir()
    (d / "episode.json").write_text(json.dumps({"task": "t", "result": "success"}))
    (d / "steps.jsonl").write_text('{"step": 0, "t": 0.0, "front": "front/000000.jpg"}\n{"step": 1, "t": 0.')
    meta, steps = conv.load_episode(d)
    assert len(steps) == 1
    sv = conv.state_vector({"ultrasonic_cm": float("nan"), "closing_speed": float("inf"), "pan": "x"})
    av = conv.action_vector({"speed": float("nan"), "steer": None})
    assert all(np.isfinite(sv)) and all(np.isfinite(av))
    assert sv[1] == 0.0                                   # NaN distance counts as invalid
    # an image missing on disk is not used
    assert conv.usable_steps(steps, "front", False, d) == []


def test_temporal_filter_skips_torn_frame_line(tmp_path):
    from evaluation.temporal_filter import load_recording
    (tmp_path / "frames.jsonl").write_text('{"t_mono": 1.0, "detections": []}\n{"t_mono": 2.0, "detections": []}\n{"t_mo')
    (tmp_path / "ground_truth.json").write_text(json.dumps({"session_id": "s", "events": []}))
    rec = load_recording(tmp_path)
    assert len(rec.frames) == 2


def test_record_on_car_uses_own_intrinsics_when_rpk_has_none(tmp_path):
    roc = _load("record_on_car_hardening", "training/record_on_car.py")
    r = object.__new__(roc.Recorder)
    r.a = SimpleNamespace(session="s", det_threshold=0.01)
    r.size, r.labels, r._inf_t, r.n = (640, 480), ["pedestrian"], [], 0
    r.intr = SimpleNamespace(bbox_normalization=True, bbox_order="xy")
    r.cam = None

    class Imx:
        network_intrinsics = None           # read-only on the real IMX500 and None for a bare .rpk

        def get_outputs(self, md, add_batch=True):
            return [np.array([[[64, 32, 128, 96]]], float), np.array([[0.9]]), np.array([[0]])]

        def get_input_size(self):
            return (640, 640)

        def convert_inference_coords(self, box, md, cam):
            return (0, 0, 64, 48)

    r.imx = Imx()
    r.det_log = open(tmp_path / "d.jsonl", "w")
    r._log_detections({}, tmp_path / "x.jpg", 0.5)
    r.det_log.close()
    row = json.loads((tmp_path / "d.jsonl").read_text())
    assert row["inference"] and row["detections"][0]["label"] == "pedestrian"
