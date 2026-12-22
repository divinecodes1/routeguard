"""Release 1.0.0 cross-area regressions: shutdown stops the car first (and a hung shutdown still stops
it), camera health in /api/state and the app, one shared frozen-camera rule for perception, brain and
RouteGuard, stall events, the .fritz.box host name, the version marker and --simulate keeping off the
serial ports.

Hardware-free: simulated hardware, stub cameras and the Flask test client.
"""
import inspect
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import picar_os                                                # noqa: E402
from picar_os import server as server_mod                     # noqa: E402
from picar_os.brain import CAMERA_STALE, NO_DETECTOR_CAP, Brain  # noqa: E402
from picar_os.camera import Camera, camera_blind, camera_frozen  # noqa: E402
from picar_os.gps import GpsService, Mission                  # noqa: E402
from picar_os.modes import Sensors                            # noqa: E402
from picar_os.perception import Lane, Perception              # noqa: E402
from picar_os.routeguard.contract import CLASSES              # noqa: E402
from picar_os.routeguard.mode import CameraDetections, RouteGuard  # noqa: E402
from picar_os.server import create_app, force_exit, host_allowed, stop_car  # noqa: E402
from picar_os.settings import SettingsStore                   # noqa: E402
from picar_os.vision import Target                            # noqa: E402

from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin  # noqa: E402

WEB = Path(__file__).resolve().parent.parent / "web"


class StubCam:
    """Front camera whose health the test controls (simulate=True keeps Perception off the CPU detector)."""

    def __init__(self, age=None, stalled=False, available=True, simulate=True, stalls=0):
        self.age, self.stalled, self.available, self.simulate, self.stalls = age, stalled, available, simulate, stalls
        self.size, self.ai_t, self.ai_detections, self.error = (640, 480), 0.0, [], None

    def frame_age(self):
        return self.age

    def frame_with_seq(self):
        return 1, None                       # no new frame: what a frozen camera looks like


# ================================================================== shutdown
class ShutdownTests(unittest.TestCase):
    def test_stop_car_stops_the_brain_loop_and_motors(self):
        brain = mock.Mock()
        stop_car(brain)
        brain.stop.assert_called_once_with()

    def test_stop_car_falls_back_to_the_motors(self):
        brain = mock.Mock()
        brain.stop.side_effect = RuntimeError("loop wedged")
        stop_car(brain)
        brain.hw.stop.assert_called_once_with()

    def test_main_stops_the_car_before_anything_slow(self):
        src = inspect.getsource(server_mod.main)
        tail = src[src.index("finally:"):]
        timer, car, vla = (tail.index("force_exit"), tail.index("stop_car(brain)"), tail.index("vla.stop("))
        self.assertLess(timer, car)          # the exit timer covers a stop that hangs
        self.assertLess(car, vla)
        self.assertLess(car, tail.index("for part in"))

    def test_hung_shutdown_still_resets_the_motor_controller(self):
        hw = FakeHardware()
        hw.simulated = False                 # as on the car (the HAT itself is mocked below)
        held, release = threading.Event(), threading.Event()

        def wedge():                         # a thread stuck in I2C while holding the hardware lock
            with hw.lock:
                held.set()
                release.wait(5)
        threading.Thread(target=wedge, daemon=True).start()
        held.wait(1)
        try:
            with mock.patch.object(server_mod, "reset_motor_controller") as reset, \
                    mock.patch.object(server_mod.os, "_exit") as exit_:
                t0 = time.monotonic()
                force_exit(hw)
                self.assertLess(time.monotonic() - t0, 2.0)   # never waits on the stuck lock
            reset.assert_called_once_with()
            exit_.assert_called_once_with(0)
        finally:
            release.set()

    def test_simulated_exit_stops_without_touching_the_hat(self):
        hw = FakeHardware()
        hw._cmd_speed = 50.0
        with mock.patch.object(server_mod, "reset_motor_controller") as reset, \
                mock.patch.object(server_mod.os, "_exit") as exit_:
            force_exit(hw, 3)
        reset.assert_not_called()
        exit_.assert_called_once_with(3)
        self.assertFalse(hw.moving)


# ================================================================== /api/state + app
class StateTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store(gps_source="phone")
        self.cam = Camera(simulate=True)
        self.rear = Camera(simulate=True, name="rear", on_demand=True)
        self.brain = Brain(FakeHardware(), self.cam, self.store, FakePerception(), GpsService(self.store),
                           Mission(), mock.Mock())
        self.brain.tick(time.monotonic())
        self.client = create_app(self.brain, rear=self.rear).test_client()

    def test_camera_health_fields_version_and_restart_marker(self):
        self.cam.stalled, self.cam.stalls = True, 2
        st = self.client.get("/api/state").get_json()
        for key in ("available", "fps", "error", "frame_age", "stale", "stalled", "stalls", "ai"):
            self.assertIn(key, st["camera"])
        self.assertIs(st["camera"]["stalled"], True)
        self.assertEqual(st["camera"]["stalls"], 2)
        for key in ("stalled", "stalls", "frame_age", "stale"):
            self.assertIn(key, st["rear_camera"])
        self.assertEqual(st["version"], picar_os.__version__)
        self.assertIn("app_started", st)

    def test_version_is_1_0_0(self):
        self.assertEqual(picar_os.__version__, "1.0.0")

    def test_app_shows_stalled_badge_without_layout_shift(self):
        html, js = (WEB / "index.html").read_text(), (WEB / "app.js").read_text()
        self.assertIn('id="cam-badge" class="rear-badge cam-badge hidden"', html)
        self.assertIn("Front camera stalled - reconnecting", html)
        # inside the absolutely positioned HUD, toggled from the state's stalled flag
        self.assertLess(html.index('class="hud hud-top"'), html.index('id="cam-badge"'))
        self.assertIn('$("#cam-badge").classList.toggle("hidden", !st.camera?.stalled)', js)


# ================================================================== host allowlist
class FritzBoxHostTests(unittest.TestCase):
    def test_fritz_box_names_are_local(self):
        for host in ("raspberrypi.fritz.box", "RaspberryPi.Fritz.Box:8443", "picar.fritz.box."):
            with self.subTest(host=host):
                self.assertTrue(host_allowed(host))

    def test_lookalikes_stay_refused(self):
        for host in ("fritz.box.evil.example", "evilfritz.box", "myfritz.net", "car.example.myfritz.net"):
            with self.subTest(host=host):
                self.assertFalse(host_allowed(host))


# ================================================================== one frozen-camera rule
class CameraRuleTests(unittest.TestCase):
    def test_rule(self):
        self.assertFalse(camera_frozen(StubCam(age=None)))                 # nothing captured yet
        self.assertFalse(camera_frozen(StubCam(age=0.1)))
        self.assertTrue(camera_frozen(StubCam(age=2.5)))
        self.assertTrue(camera_frozen(StubCam(age=0.1, stalled=True)))
        self.assertTrue(camera_frozen(StubCam(age=1.2), 1.0))
        # blind: also a real camera that is not open; a simulated one never is
        self.assertTrue(camera_blind(StubCam(available=False, simulate=False)))
        self.assertFalse(camera_blind(StubCam(available=False, simulate=True)))
        self.assertFalse(camera_blind(mock.Mock()))                        # fakes without the fields
        self.assertFalse(camera_blind(None))

    def test_perception_drops_results_no_later_than_the_brain_caps(self):
        self.assertLessEqual(Perception.CAMERA_STALE, CAMERA_STALE)


class PerceptionStaleTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store(object_detection=True)
        self.cam = StubCam(age=0.05)
        self.perc = Perception(self.cam, self.store)
        now = time.monotonic()
        self.perc.target, self.perc.target_t = Target("face", 0.0, 0.0, 0.05, (0, 0, 10, 10)), now
        self.perc.lane, self.perc.lane_t = Lane(0.0, 0.0, 1.0), now
        self.perc.objects, self.perc.objects_t = [mock.Mock(to_dict=lambda: {"label": "person"})], now

    def test_fresh_results_while_frames_flow(self):
        self.assertIsNotNone(self.perc.fresh_target())
        self.assertIsNotNone(self.perc.fresh_lane())
        self.assertTrue(self.perc.fresh_objects())
        self.assertIs(self.perc.snapshot()["camera_stale"], False)

    def test_frozen_or_stalled_camera_hides_everything(self):
        for age, stalled in ((Perception.CAMERA_STALE + 0.2, False), (0.05, True)):
            with self.subTest(age=age, stalled=stalled):
                self.cam.age, self.cam.stalled = age, stalled
                self.assertIsNone(self.perc.fresh_target())
                self.assertIsNone(self.perc.fresh_lane())
                self.assertEqual(self.perc.fresh_objects(), [])
                snap = self.perc.snapshot()
                self.assertIs(snap["camera_stale"], True)
                self.assertIsNone(snap["target"])
                self.assertIsNone(snap["lane"])
                self.assertEqual(snap["objects"], [])

    def test_thread_clears_results_when_no_frames_arrive(self):
        self.cam.age = 5.0
        t_obj = self.perc.objects_t
        self.perc.start()
        try:
            deadline = time.monotonic() + 2
            while (self.perc.target or self.perc.lane or self.perc.objects) and time.monotonic() < deadline:
                time.sleep(0.02)
        finally:
            self.perc.stop()
        self.assertEqual((self.perc.objects, self.perc.target, self.perc.lane), ([], None, None))
        self.assertEqual(self.perc.objects_t, t_obj)   # detector_healthy still sees no new detection


# ================================================================== brain
class BrainCameraTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store(auto_speed=50)
        self.hw = FakeHardware()

    def brain(self, cam):
        b = Brain(self.hw, cam, self.store, perception=FakePerception())
        b.set_mode("avoid")
        return b

    def test_real_camera_that_is_not_open_is_blind(self):
        b = self.brain(StubCam(age=None, available=False, simulate=False))
        b.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], NO_DETECTOR_CAP)
        self.assertFalse(b.telemetry["camera_ok"])

    def test_simulated_camera_is_not_blind(self):
        b = self.brain(Camera(simulate=True))
        b.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 50)
        self.assertTrue(b.telemetry["camera_ok"])

    def test_each_new_stall_raises_one_event(self):
        cam = StubCam(age=0.05)
        b = self.brain(cam)
        stalled = lambda: [e for e in b.events if "stalled" in e["text"]]   # noqa: E731
        b.tick(time.monotonic())
        self.assertEqual(stalled(), [])
        cam.stalls = 1
        b.tick(time.monotonic())
        b.tick(time.monotonic())
        self.assertEqual(len(stalled()), 1)
        self.assertEqual(stalled()[0]["level"], "warn")
        cam.stalls = 2
        b.tick(time.monotonic())
        self.assertEqual(len(stalled()), 2)


# ================================================================== RouteGuard SELF_CHECK
class _Brain:
    def __init__(self):
        self.lock = threading.RLock()
        self.modes = {"manual": SimpleNamespace(name="manual")}
        self.mode, self.estop = self.modes["manual"], False

    def set_mode(self, name, force=False):
        self.mode = self.modes[name]


def _rg_cam(**kw):
    base = dict(available=True, error=None, ai_ok=True, imx500=object(), ai_error=None, ai_hz=20.0,
                detector_version="v", ai_note=None, ai_source="routeguard", ai_raw=(0, 0.0, []),
                stalled=False, frame_age=lambda: 0.05)
    return SimpleNamespace(**{**base, **kw})


def test_camera_detections_status_fails_on_a_stalled_or_frozen_camera():
    assert CameraDetections(_rg_cam()).status()["camera"] is True
    assert CameraDetections(_rg_cam(stalled=True)).status()["camera"] is False     # reopened, no frame yet
    assert CameraDetections(_rg_cam(frame_age=lambda: 3.0)).status()["camera"] is False
    assert CameraDetections(_rg_cam(available=False)).status()["camera"] is None   # still opening: waits


def test_self_check_fails_while_the_front_camera_is_stalled(tmp_path):
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"detector_version": "v", "thresholds": {c: 0.5 for c in CLASSES}}))
    store = SettingsStore(tmp_path / "settings.json")
    cam = _rg_cam(stalled=True)
    rg = RouteGuard(store, CameraDetections(cam), base_dir=tmp_path / "rg", thresholds_path=th,
                    probe=lambda url: True)
    rg.attach(_Brain())
    clock = {"t": 100.0}
    rg.clock = lambda: clock["t"]
    rg.start("station_b", "A")
    for _ in range(6):
        clock["t"] += 0.05
        cam.ai_raw = (cam.ai_raw[0] + 1, clock["t"], [])
        rg.mode.step(Sensors(clock["t"], None, [1500, 300, 1500], [0, 1, 0], False), store.s)
    assert rg.mission.state.value == "FAULT"
    assert "self_check_failed:camera" in (rg.mission.reason or "")


# ================================================================== --simulate leaves serial ports alone
def test_simulated_auto_gps_never_opens_serial_ports(tmp_path):
    serial = pytest.importorskip("serial")
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"gps_source": "auto"})
    gps = GpsService(store, simulate=True)
    gps._running = True
    with mock.patch.object(serial, "Serial") as opened, \
            mock.patch.object(gps, "_candidate_ports", return_value=["/dev/ttyAMA0"]), \
            mock.patch("picar_os.gps.time.sleep", side_effect=lambda _s: setattr(gps, "_running", False)):
        gps._serial_loop()
    opened.assert_not_called()
    assert gps.source == "sim"
