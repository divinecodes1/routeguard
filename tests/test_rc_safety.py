"""Release-candidate safety regressions: frozen camera, stale vision, mode changes, bad sensor values,
signal handling. Simulated hardware only."""
import importlib
import math
import os
import signal
import sys
import time
import types
import unittest
from unittest import mock

sys.modules.setdefault("pwd", types.ModuleType("pwd"))  # hardware.py imports pwd (Linux only)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin  # noqa: E402

from picar_os.brain import CAMERA_STALE, NO_DETECTOR_CAP, Brain  # noqa: E402
from picar_os.camera import Camera  # noqa: E402
from picar_os.perception import Lane, Perception  # noqa: E402
from picar_os.vision import Target  # noqa: E402


class StubCamera:
    """Front camera whose newest-frame age and stall flag the test controls."""

    def __init__(self, age=None, stalled=False):
        self.age, self.stalled = age, stalled

    def frame_age(self):
        return self.age


class StaleVisionTests(TmpStoreMixin, unittest.TestCase):
    """The camera freezes (no frames, no error): perception's last target/lane must not be driven on."""

    def setUp(self):
        self.store = self.make_store(object_detection=False)
        self.cam = Camera(simulate=True)
        self.perc = Perception(self.cam, self.store)
        self.hw = FakeHardware()
        self.brain = Brain(self.hw, self.cam, self.store, perception=self.perc)

    def face(self, age):
        self.perc.target = Target("face", 0.0, 0.0, 0.05, (0, 0, 10, 10))
        self.perc.target_t = time.monotonic() - age

    def test_fresh_target_is_followed(self):
        self.brain.set_mode("follow_face")
        self.face(0.1)
        self.brain.tick(time.monotonic())
        self.assertGreater(self.hw.commands[-1][0], 0)

    def test_stale_target_after_camera_freeze_is_not_followed(self):
        self.brain.set_mode("follow_face")
        self.face(5.0)
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.assertIsNone(self.perc.fresh_target())

    def test_stale_lane_is_not_steered_on(self):
        self.brain.set_mode("lane")
        self.perc.lane, self.perc.lane_t = Lane(0.3, 5.0, 1.0), time.monotonic() - 5.0
        t = time.monotonic()
        self.brain.tick(t)
        speed, steer = self.hw.commands[-1]
        self.assertLessEqual(speed, self.store.s.lane_speed * 0.5)   # "lane lost" behaviour, not tracking
        self.assertEqual(steer, 0)
        self.brain.tick(t + 1.6)
        self.assertEqual(self.hw.commands[-1][0], 0)

    def test_fresh_lane_is_tracked(self):
        self.brain.set_mode("lane")
        self.perc.lane, self.perc.lane_t = Lane(0.0, 0.0, 1.0), time.monotonic()
        self.brain.tick(time.monotonic())
        self.assertGreater(self.hw.commands[-1][0], self.store.s.lane_speed * 0.5)


class FrozenCameraTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store(auto_speed=50)
        self.cam = StubCamera()
        self.hw = FakeHardware()
        self.brain = Brain(self.hw, self.cam, self.store, perception=FakePerception())

    def test_frozen_camera_caps_autopilot(self):
        self.brain.set_mode("avoid")
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 50)
        self.cam.age = CAMERA_STALE + 1
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], NO_DETECTOR_CAP)
        self.assertFalse(self.brain.telemetry["camera_ok"])
        self.assertEqual(self.brain.telemetry["intervention"]["layer"], "sensor")
        self.assertTrue(any("camera" in e["text"] and e["level"] == "warn" for e in self.brain.events))
        self.cam.age = 0.05                                    # frames flow again
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 50)
        self.assertTrue(self.brain.telemetry["camera_ok"])

    def test_camera_watchdog_stall_flag_caps_autopilot(self):
        self.brain.set_mode("avoid")
        self.cam.stalled = True
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], NO_DETECTOR_CAP)

    def test_frozen_camera_does_not_limit_manual(self):
        self.cam.age = CAMERA_STALE + 1
        self.brain.manual_drive(1.0, 0)
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], self.store.s.max_speed)

    def test_no_frame_yet_is_not_a_fault(self):
        self.cam.age = None                                    # simulation / camera still opening
        self.brain.set_mode("avoid")
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 50)


class ModeChangeTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store()
        self.hw = FakeHardware()
        self.perc = FakePerception()
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, perception=self.perc)

    def test_switching_to_manual_cancels_stuck_backout(self):
        self.brain.set_mode("avoid")
        self.perc.scene_static = lambda window: True
        t = time.monotonic()
        self.brain.tick(t)
        self.brain.tick(t + 2.1)
        self.assertLess(self.hw.commands[-1][0], 0)            # backing out blind
        self.brain.set_mode("manual")                          # user takes over to stop the car
        self.brain.tick(t + 2.2)
        self.assertEqual(self.hw.commands[-1][0], 0)


class BadDistanceTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store()
        self.hw = FakeHardware()
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, perception=FakePerception())

    def test_nan_distance_does_not_switch_collision_guard_off(self):
        self.brain.set_mode("agent")
        self.brain.agent_maneuver(40, 0, 2.0)
        t = time.monotonic()
        for i in range(3):
            self.hw.dist = 10.0
            self.brain.tick(t + i * 0.05)
        self.assertEqual(self.hw.commands[-1][0], 0)
        for i, bad in enumerate((float("nan"), float("inf"), float("nan"))):
            self.hw.dist = bad
            self.brain.tick(t + 0.2 + i * 0.05)
            self.assertEqual(self.hw.commands[-1][0], 0, bad)      # near obstacle is still held
            self.assertTrue(math.isfinite(self.brain.telemetry["closing_speed"]))
            d = self.brain.telemetry["distance"]
            self.assertTrue(d is None or math.isfinite(d))


class SighupTests(unittest.TestCase):
    def test_sighup_exits_through_clean_shutdown(self):
        if not hasattr(signal, "SIGHUP"):
            self.skipTest("no SIGHUP on this platform")
        old = signal.signal(signal.SIGHUP, signal.SIG_DFL)
        self.addCleanup(signal.signal, signal.SIGHUP, old)
        stub = types.ModuleType("picar_os.server")
        stub.main = lambda: None
        with mock.patch.dict(sys.modules, {"picar_os.server": stub}):
            sys.modules.pop("picar_os.__main__", None)
            importlib.import_module("picar_os.__main__")
            sys.modules.pop("picar_os.__main__", None)
        handler = signal.getsignal(signal.SIGHUP)
        self.assertTrue(callable(handler))
        with self.assertRaises(SystemExit):
            handler(signal.SIGHUP, None)


if __name__ == "__main__":
    unittest.main()
