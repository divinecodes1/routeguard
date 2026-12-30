"""v1.0.0 release checks for cameras, teleop data, training/evaluation tools and the black box.

Hardware-free: the camera tests use a fake Picamera2 that can be made to block forever, the way the
front IMX500 froze on the car (frame_with_seq() kept returning the same seq, no error at all).
"""
import importlib.util
import json
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from picar_os import camera as camera_mod
from picar_os.camera import Camera
from picar_os.teleop_recorder import TeleopRecorder

ROOT = Path(__file__).resolve().parents[1]


# ============================================================== fake camera
class HangingPicam:
    """Fake Picamera2. After `good` frames every capture blocks until `unblock` is set (never, unless
    the test sets it); stop()/close() can be made to block forever too."""

    def __init__(self, good=10**9, hang_release=False):
        self.good, self.hang_release = good, hang_release
        self.unblock = threading.Event()
        self.started = self.closed = False
        self.captures = 0
        self.waits = []

    def start(self):
        self.started = True

    def stop(self):
        if self.hang_release:
            threading.Event().wait()            # stuck in the driver
        self.started = False

    def close(self):
        if self.hang_release:
            threading.Event().wait()
        self.closed = True

    def set_controls(self, c):
        pass

    def capture_array(self, _name, **kw):
        self.waits.append(kw.get("wait"))
        self.captures += 1
        if self.captures > self.good:
            self.unblock.wait()                 # blocked inside picamera2, no error
            return np.full((48, 64, 3), 7, np.uint8)   # a late frame from the abandoned thread
        time.sleep(0.005)
        return np.full((48, 64, 3), 100, np.uint8)


class FakeCam(Camera):
    """Camera whose _open builds the next fake from `plan` (like the real _open: on_demand handling)."""

    def __init__(self, plan, **kw):
        super().__init__(width=64, height=48, **kw)
        self.plan, self.picams = list(plan), []

    reopen_gate: threading.Event | None = None

    def _open(self):
        if self.reopen_gate is not None and self.picams:
            # hold a reopen so the test sees the stalled state: a fake reopens in ~1 ms, and how fast
            # depends on the machine (OpenCV build), which made the assertions below a race
            self.reopen_gate.wait(2.0)
        self._picam = self.plan.pop(0) if self.plan else HangingPicam()
        self.picams.append(self._picam)
        self._wait_kw = {"wait": camera_mod.CAPTURE_WAIT_S}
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
def fast():
    with mock.patch.multiple(camera_mod, STALL_S=0.3, WATCH_S=0.05, CLOSE_WAIT_S=0.2, REOPEN_S=0.05,
                             FRAME_STALE_S=0.2, IDLE_STOP_S=0.3):
        yield


def test_stalled_capture_is_detected_flagged_and_recovered(fast):
    stuck = HangingPicam(good=5)
    cam = FakeCam([stuck])
    cam.reopen_gate = threading.Event()
    cam.start()
    try:
        assert _wait(lambda: cam._frame_seq >= 5)
        assert _wait(lambda: cam.stalled, timeout=2.0), "watchdog did not notice the frozen capture"
        st = cam.status()
        assert st["stalled"] is True and st["stalls"] == 1 and "stalled" in (st["error"] or "")
        assert st["frame_age"] is not None and st["frame_age"] > 0.3
        assert cam.snapshot() is None            # the frozen frame is never handed out as "now"
        cam.reopen_gate.set()
        # recovery: the stuck camera was released (without waiting on it) and a new one opened
        assert _wait(lambda: len(cam.picams) == 2 and cam.available and not cam.stalled)
        assert stuck.closed
        seq = cam._frame_seq
        assert _wait(lambda: cam._frame_seq > seq + 3)
        assert cam.error is None and cam.status()["stalls"] == 1
        # the abandoned thread finally returns from the driver: its late frame is discarded
        stuck.unblock.set()
        time.sleep(0.2)
        assert int(cam._frame[0, 0, 0]) == 100
        assert cam.picams[1].waits[0] == camera_mod.CAPTURE_WAIT_S   # bounded wait reaches picamera2
    finally:
        stuck.unblock.set()
        cam.stop()


def test_stop_returns_promptly_with_capture_and_close_stuck_in_driver(fast):
    stuck = HangingPicam(good=3, hang_release=True)
    cam = FakeCam([stuck])
    with mock.patch.object(camera_mod, "STALL_S", 60.0):      # no recovery: stop() meets the stuck thread
        cam.start()
        assert _wait(lambda: stuck.captures > 3)
        t0 = time.monotonic()
        cam.stop()
        assert time.monotonic() - t0 < 2.5
    assert cam._picam is None and not cam._watcher.is_alive()


def test_recovery_with_stuck_release_does_not_hang_the_watchdog(fast):
    stuck = HangingPicam(good=3, hang_release=True)
    cam = FakeCam([stuck])
    cam.start()
    try:
        assert _wait(lambda: len(cam.picams) == 2 and cam.available, timeout=3.0)
        assert cam._watcher.is_alive()
    finally:
        cam.stop()


def test_stop_while_the_watchdog_starts_the_replacement_thread(fast):
    """stop() used to join the replacement thread before it was started: RuntimeError, camera not released."""
    starting = threading.Event()

    class SlowStart(threading.Thread):
        def start(self):
            if self.name == "camera" and threading.current_thread().name.endswith("camera-watchdog"):
                starting.set()
                time.sleep(0.3)                    # stop() arrives in this gap
            super().start()

    stuck = HangingPicam(good=3)
    cam = FakeCam([stuck])
    with mock.patch.object(camera_mod.threading, "Thread", SlowStart):
        cam.start()
        try:
            assert starting.wait(3.0), "the watchdog did not restart the capture"
            cam.stop()
        finally:
            stuck.unblock.set()
    assert stuck.closed and cam._picam is None
    assert not cam._thread.is_alive() and not cam._watcher.is_alive()


class JobQueuePicam(HangingPicam):
    """Fake that behaves like the real picamera2 when the sensor stops sending frames (seen on the
    car, Dec 2026): a capture that times out leaves its job queued, stop() queues behind it and waits
    forever, and only cancel_all_and_flush() clears the queue."""

    def __init__(self, good):
        super().__init__(good=good)
        self.jobs = 0
        self.lock = threading.Lock()
        self.flushed = threading.Event()
        self.cancels = 0

    def capture_array(self, _name, **kw):
        if self.captures >= self.good:
            self.captures += 1
            with self.lock:
                self.jobs += 1                     # the job stays queued after the timeout
            time.sleep(0.02)
            if self.flushed.is_set():
                raise RuntimeError("cancelled")    # stands in for concurrent.futures.CancelledError
            raise TimeoutError
        return super().capture_array(_name, **kw)

    def cancel_all_and_flush(self):
        with self.lock:
            self.jobs = 0
        self.cancels += 1
        self.flushed.set()

    def stop(self):
        while True:                                # stop_ only runs once no capture job is ahead of it
            with self.lock:
                if self.jobs == 0:
                    break
            time.sleep(0.01)
        self.started = False


def test_stall_release_flushes_queued_capture_jobs_so_the_camera_closes(fast):
    """Regression: with dead capture jobs queued, stop() never returned, the release was abandoned and
    every reopen found the device busy until a restart."""
    dead = JobQueuePicam(good=3)
    cam = FakeCam([dead])
    cam.start()
    try:
        assert _wait(lambda: dead.jobs > 0)
        assert _wait(lambda: len(cam.picams) == 2 and cam.available, timeout=3.0)
        assert dead.cancels >= 1
        assert dead.closed and not dead.started   # really released, not abandoned
        seq = cam._frame_seq
        assert _wait(lambda: cam._frame_seq > seq + 3)
    finally:
        cam.stop()


def test_timeouts_are_left_to_the_watchdog_not_counted_as_failures(fast):
    class Timeouts(HangingPicam):
        def capture_array(self, _name, **kw):
            time.sleep(0.02)
            raise TimeoutError

    p = Timeouts()
    cam = FakeCam([p])
    with mock.patch.object(camera_mod, "MAX_CAPTURE_FAILS", 2), mock.patch.object(camera_mod, "STALL_S", 60.0):
        cam.start()
        try:
            time.sleep(0.4)
            assert cam.available and not p.closed and cam.error is None
        finally:
            cam.stop()


def test_idle_on_demand_rear_camera_is_not_a_stall(fast):
    cam = FakeCam([HangingPicam()], name="rear", on_demand=True)
    cam.start()
    try:
        assert _wait(lambda: cam.available)
        assert cam.snapshot() is not None        # woken on demand, then left idle
        time.sleep(1.2)                          # > IDLE_STOP_S + STALL_S
        assert not cam._streaming
        st = cam.status()
        assert st["stalls"] == 0 and st["stalled"] is False and st["stale"] is False
        assert cam.snapshot() is not None        # wakes again, still no stall
        assert cam.status()["stalls"] == 0
    finally:
        cam.stop()


def test_woken_rear_camera_that_freezes_is_recovered(fast):
    stuck = HangingPicam(good=8)
    cam = FakeCam([stuck], name="rear", on_demand=True)
    cam.start()
    try:
        assert _wait(lambda: cam.available)
        cam._demand_t = time.monotonic() + 3600  # kept wanted (a viewer)
        assert _wait(lambda: cam.stalls == 1, timeout=2.0)
        assert _wait(lambda: len(cam.picams) == 2 and cam.available)
    finally:
        stuck.unblock.set()
        cam.stop()


def test_imx500_path_uses_leak_free_capture_and_long_first_frame_grace(fast):
    class AiPicam(HangingPicam):
        def capture_arrays(self, names, **kw):
            return [self.capture_array(names[0], **kw)], {}

    class FakeImx:
        def get_outputs(self, metadata, add_batch=False):
            return None

    p = AiPicam(good=0)                          # never delivers a first frame (network uploading)
    cam = FakeCam([p])
    cam.imx500 = FakeImx()
    with mock.patch.object(camera_mod, "FIRST_FRAME_S", 0.8):
        cam.start()
        try:
            time.sleep(0.5)                      # > STALL_S but < FIRST_FRAME_S: no stall yet
            assert cam.stalls == 0
            assert _wait(lambda: cam.stalls == 1, timeout=2.0)
        finally:
            p.unblock.set()
            cam.stop()
    ok = AiPicam()
    cam = FakeCam([ok])
    cam.imx500 = FakeImx()
    cam.start()
    try:
        assert _wait(lambda: cam._frame_seq > 3) and ok.captures > 3
    finally:
        cam.stop()


def test_simulated_camera_has_no_watchdog():
    cam = Camera(simulate=True)
    cam.start()
    try:
        assert cam._watcher is None
        assert cam.status()["stalled"] is False
    finally:
        cam.stop()


# ============================================================== teleop recorder
class _Brain:
    def __init__(self):
        self.lock = threading.Lock()
        self.manual_speed = self.manual_steer = 0.0
        self.telemetry = {"mode": "manual", "speed": 0}


def test_recorder_meta_writers_never_collide(tmp_path):
    rec = TeleopRecorder(_Brain(), None, None, base_dir=tmp_path)
    rec._run = lambda: None
    rec.start("drive to the hall")
    errors = []

    def hammer():
        try:
            for _ in range(150):
                rec._write_meta()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=hammer) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ep = rec.stop("failure")
    assert not errors
    meta = json.loads((tmp_path / ep.episode_id / "episode.json").read_text())
    assert meta["result"] == "failure"
    rec._write_meta(None, None)                  # a late periodic write after stop: no episode, no write
    assert json.loads((tmp_path / ep.episode_id / "episode.json").read_text())["result"] == "failure"


def test_late_recorder_loop_is_not_revived_by_next_episode(tmp_path):
    rec = TeleopRecorder(_Brain(), None, None, base_dir=tmp_path)
    rec._run = lambda: None
    rec.start("one")
    first = rec._stop
    rec.stop("success")
    rec.start("two")
    assert first.is_set() and not rec._stop.is_set() and rec._stop is not first
    rec.stop("success")


# ============================================================== converter / training tools
def _conv():
    spec = importlib.util.spec_from_file_location("conv_rc", ROOT / "training" / "vla" / "convert_to_lerobot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_converter_ignores_orphan_tmp_images_and_odd_meta(tmp_path):
    conv = _conv()
    d = tmp_path / "20261203-023829-drive-to-hall"
    (d / "front").mkdir(parents=True)
    import cv2
    steps = []
    for i in range(12):
        cv2.imwrite(str(d / "front" / f"{i:06d}.jpg"), np.full((24, 32, 3), i * 10, np.uint8))
        steps.append({"step": i, "t": i * 0.1, "front": f"front/{i:06d}.jpg", "speed": 20})
    (d / "front" / "000012.jpg.tmp").write_bytes(b"\xff\xd8 torn")     # power cut mid-write
    (d / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    (d / "episode.json").write_text(json.dumps({"task": "drive to the hall", "result": "success",
                                                "duration_s": "garbage", "rate_hz": 10}))
    rep = conv.qa(tmp_path)
    assert rep["episodes"] == 1 and rep["broken_images"] == {}
    assert rep["convertible_success_episodes"]["front"] == 1
    assert len(conv.usable_rows(steps, ["front"], False, d)) == 12


def test_read_predictions_skips_malformed_detection(tmp_path):
    from training.common import read_predictions
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps({"image": "s/a", "detections": [{"label": "barrier", "score": 0.9,
                                                             "box": [0, 0, 1, 1]},
                                                            {"label": "barrier"}, "junk"]}) + "\n")
    preds = read_predictions(f)
    assert len(preds["s/a"]) == 1


# ============================================================== black box
def _bb():
    spec = importlib.util.spec_from_file_location("blackbox_rc", ROOT / "tools" / "blackbox.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_blackbox_rotates_by_size_and_keeps_bounded_file_count(tmp_path):
    bb = _bb()
    rec = bb.Recorder(tmp_path, port=1, quiet=True, keep=3, max_bytes=400)
    for i in range(60):
        rec.write({"t": float(i), "boot": "x", "kind": "s", "pad": "y" * 40})
    files = sorted(tmp_path.glob("*.jsonl"))
    assert len(files) <= 3
    assert all(f.stat().st_size <= 400 + 200 for f in files)
    assert len(bb.load(files)) > 0
    rec.f.close()


def test_blackbox_journal_lines_do_not_fsync(tmp_path):
    bb = _bb()
    rec = bb.Recorder(tmp_path, port=1, quiet=True)
    with mock.patch.object(bb.os, "fsync") as fsync:
        for _ in range(20):
            rec.write({"t": 1.0, "boot": "x", "kind": "app", "line": "WARNING x"}, sync=False)
        rec.write({"t": 2.0, "boot": "x", "kind": "s"})
    assert fsync.call_count == 1
    assert len(bb.load([rec.path])) == 21
    rec.f.close()
