"""Hardware-free tests. Run with:  python3 -m unittest discover tests"""
import functools
import math
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from picar_os import agent as agent_mod
from picar_os.agent import AgentHub, AgentTools, ClaudeAgent, Memory, OfflineAgent
from picar_os.battery import BatteryMonitor, slope_per_min, soc_from_voltage
from picar_os.brain import Brain, STOP_SIGN_WAIT
from picar_os.camera import Camera
from picar_os.gps import (Fix, GpsService, Mission, Places, bearing, destination, haversine,
                          parse_nmea, wrap180)
from picar_os.hardware import Hardware
from picar_os.modes import (FollowMode, LaneKeepMode, LineFollowMode, NavigateMode, ObstacleAvoidMode,
                            Sensors, stopping_distance)
from picar_os.perception import Detection, Lane, LaneDetector, Perception
from picar_os.server import create_app
from picar_os.settings import Settings, SettingsStore
from picar_os.speech import strip_wake_word
from picar_os.vision import Target


def sensors(now=0.0, distance=None, line=(0, 0, 0), cliff=False, target=None, **kw):
    return Sensors(now, distance, [1500] * 3, list(line), cliff, target, **kw)


class FakeHardware(Hardware):
    """Simulated hardware with scripted sensor values that records commands."""

    def __init__(self):
        super().__init__(simulate=True)
        self.dist, self.gray, self.cliff = None, [2000] * 3, False
        self.commands = []

    def distance(self):
        return self.dist

    def grayscale(self):
        return list(self.gray)

    def is_cliff(self, values):
        return self.cliff

    def drive(self, speed, steer):
        self.commands.append((round(speed), round(steer, 1)))


class FakePerception:
    def __init__(self):
        self.objects, self.target, self.lane = [], None, None
        self.target_mode, self.lane_enabled = None, False
        self.detector_ok, self.hz = True, 10.0

    def fresh_objects(self, max_age=0.8):
        return self.objects

    def describe(self):
        return ", ".join(d.label for d in self.objects) or "no objects detected"

    def snapshot(self):
        return {"objects": [d.to_dict() for d in self.objects], "target": None, "lane": None,
                "hz": self.hz, "detector": True}


class TmpStoreMixin:
    def make_store(self, **overrides):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        store = SettingsStore(Path(self.tmp.name) / "s.json")
        if overrides:
            store.update(overrides)
        return store


# ======================================================================= modes
class ModeTests(unittest.TestCase):
    cfg = Settings()

    def test_stopping_distance_grows_with_speed(self):
        self.assertLess(stopping_distance(self.cfg, 10), stopping_distance(self.cfg, 60))
        self.assertEqual(stopping_distance(self.cfg, 0), self.cfg.danger_distance)

    def test_avoid_cruises_when_clear(self):
        m = ObstacleAvoidMode()
        m.enter(0)
        c = m.step(sensors(distance=None), self.cfg)
        self.assertEqual((c.speed, c.steer), (self.cfg.auto_speed, 0))

    def test_avoid_reverses_inside_stopping_distance(self):
        m = ObstacleAvoidMode()
        m.enter(0)
        d = stopping_distance(self.cfg, self.cfg.auto_speed) - 1   # would deadlock if it only turned
        c = m.step(sensors(distance=d), self.cfg)
        self.assertLess(c.speed, 0)
        self.assertIsNotNone(c.event)
        self.assertLess(m.step(sensors(now=0.3), self.cfg).speed, 0)   # keeps reversing for a moment
        self.assertGreater(m.step(sensors(now=1.0), self.cfg).speed, 0)

    def test_avoid_turns_in_caution_zone(self):
        m = ObstacleAvoidMode()
        m.enter(0)
        c = m.step(sensors(distance=self.cfg.safe_distance - 2), self.cfg)
        self.assertGreater(c.speed, 0)
        self.assertEqual(abs(c.steer), 30)

    def test_line_follow_steers_towards_line(self):
        m = LineFollowMode()
        m.enter(0)
        self.assertEqual(m.step(sensors(line=(0, 1, 0)), self.cfg).steer, 0)
        self.assertLess(m.step(sensors(line=(1, 0, 0)), self.cfg).steer, 0)
        self.assertGreater(m.step(sensors(line=(0, 0, 1)), self.cfg).steer, 0)

    def test_line_lost_reverses_then_gives_up(self):
        m = LineFollowMode()
        m.enter(0)
        m.step(sensors(line=(1, 0, 0)), self.cfg)
        c = m.step(sensors(now=0.1), self.cfg)
        self.assertLess(c.speed, 0)
        self.assertGreater(c.steer, 0)
        self.assertEqual(m.step(sensors(now=5), self.cfg).speed, 0)

    def test_lane_keep_steers_towards_line_and_looks_down(self):
        m = LaneKeepMode()
        m.enter(0)
        c = m.step(sensors(lane=Lane(0.5, 0, 1.0)), self.cfg)
        self.assertGreater(c.steer, 0)
        self.assertLess(c.tilt, 0)
        m.enter(0)
        self.assertLess(m.step(sensors(now=0.1, lane=Lane(-0.5, -10, 1.0)), self.cfg).steer, 0)
        self.assertEqual(m.step(sensors(now=5.0), self.cfg).speed, self.cfg.lane_speed * 0.5)  # just lost
        self.assertEqual(m.step(sensors(now=7.0), self.cfg).speed, 0)                         # gave up

    def test_follow_pans_towards_target_and_drives(self):
        m = FollowMode()
        m.enter(0)
        c = m.step(sensors(target=Target("face", 0.6, 0.0, 0.1, (0, 0, 1, 1))), self.cfg)
        self.assertGreater(c.pan, 0)
        self.assertGreater(c.speed, 0)
        self.assertLess(m.step(sensors(target=Target("face", 0, 0, 0.8, (0, 0, 1, 1))), self.cfg).speed, 0)

    def test_navigate_steers_towards_waypoint_and_arrives(self):
        mission = Mission()
        lat, lon = 37.0, -122.0
        wlat, wlon = destination(lat, lon, 0, 30)        # 30 m due north
        mission.add(wlat, wlon, "North")
        m = NavigateMode(mission=mission)
        m.enter(0)
        fix = Fix(lat, lon, 3.0, t=time.monotonic())
        c = m.step(sensors(gps=fix, heading=90.0), self.cfg)   # facing east -> turn left
        self.assertLess(c.steer, 0)
        self.assertGreater(c.speed, 0)
        c = m.step(sensors(gps=fix, heading=0.0), self.cfg)    # facing north -> straight
        self.assertAlmostEqual(c.steer, 0, delta=1)
        there = Fix(wlat, wlon, 3.0, t=time.monotonic())
        c = m.step(sensors(gps=there, heading=0.0), self.cfg)
        self.assertEqual(c.speed, 0)
        self.assertIn("Arrived", c.event)
        self.assertTrue(mission.done)

    def test_navigate_refuses_bad_gps(self):
        mission = Mission()
        mission.add(37.001, -122.0)
        m = NavigateMode(mission=mission)
        self.assertEqual(m.step(sensors(gps=None), self.cfg).speed, 0)
        self.assertEqual(m.step(sensors(gps=Fix(37, -122, 60.0)), self.cfg).speed, 0)


# ======================================================================= brain
class BrainSafetyTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.hw = FakeHardware()
        self.store = self.make_store()
        self.perc = FakePerception()
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, perception=self.perc)

    def test_manual_drive_and_watchdog(self):
        self.brain.manual_drive(1.0, 0.5)
        now = time.monotonic()
        self.brain.tick(now)
        self.assertEqual(self.hw.commands[-1], (self.store.s.max_speed, 15))
        self.brain.tick(now + 1.0)
        self.assertEqual(self.hw.commands[-1][0], 0)

    def test_collision_guard_uses_speed_dependent_distance(self):
        self.hw.dist = stopping_distance(self.store.s, self.store.s.max_speed) - 2
        self.brain.manual_drive(1.0, 0)
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.assertEqual(self.brain.telemetry["intervention"]["layer"], "collision")
        self.brain.manual_drive(-1.0, 0)                 # reversing away is allowed
        self.brain.tick(time.monotonic())
        self.assertLess(self.hw.commands[-1][0], 0)

    def test_ttc_brake_on_fast_approach(self):
        self.store.update({"obstacle_brake": False})     # isolate the TTC layer
        self.brain.set_mode("avoid")
        t = time.monotonic()
        for i, d in enumerate([58, 50, 42, 34, 30]):     # ~160 cm/s closing at 20 Hz
            self.hw.dist = d
            self.brain.tick(t + i * 0.05)
        self.assertEqual(self.brain.telemetry["intervention"]["layer"], "collision")

    def test_cliff_guard_backs_off(self):
        self.hw.cliff = True
        self.brain.manual_drive(1.0, 0)
        t = time.monotonic()
        self.brain.tick(t)
        self.brain.tick(t + 0.05)
        self.assertLess(self.hw.commands[-1][0], 0)
        self.assertEqual(self.brain.telemetry["intervention"]["layer"], "edge")

    def test_single_dark_reading_is_not_an_edge(self):
        self.brain.manual_drive(1.0, 0)
        t = time.monotonic()
        for i, cliff in enumerate([True, False, True, False]):     # flicker over a dark patch
            self.hw.cliff = cliff
            self.brain.tick(t + i * 0.05)
            self.assertGreater(self.hw.commands[-1][0], 0)

    def test_lost_echo_near_obstacle_is_held(self):
        # a wall met at an angle: the echo disappears as the car gets close
        self.brain.set_mode("avoid")
        t = time.monotonic()
        for i, d in enumerate([70, 62, 54, 46]):
            self.hw.dist = d
            self.brain.tick(t + i * 0.1)
        self.hw.dist = None
        self.brain.tick(t + 0.5)
        self.assertIsNotNone(self.brain.distance)
        self.assertLess(self.brain.distance, 54)        # last median, extrapolated towards the wall
        self.brain.tick(t + 2.0)                         # long gone: really nothing there
        self.assertIsNone(self.brain.distance)

    def test_far_lost_echo_means_clear(self):
        self.hw.dist = 150
        t = time.monotonic()
        self.brain.tick(t)
        self.hw.dist = None
        self.brain.tick(t + 0.05)
        self.assertIsNone(self.brain.distance)

    def test_stuck_guard_backs_out_when_camera_frozen(self):
        self.brain.set_mode("avoid")
        self.perc.scene_static = lambda window: True
        t = time.monotonic()
        self.brain.tick(t)
        self.assertGreater(self.hw.commands[-1][0], 0)
        self.brain.tick(t + 2.1)
        self.assertLess(self.hw.commands[-1][0], 0)
        self.assertEqual(self.brain.telemetry["intervention"]["layer"], "stuck")
        self.brain.tick(t + 3.5)                          # backed out, drives on
        self.assertGreater(self.hw.commands[-1][0], 0)

    def test_stuck_guard_ignores_moving_scene_and_manual(self):
        self.perc.scene_static = lambda window: False
        self.brain.set_mode("avoid")
        t = time.monotonic()
        self.brain.tick(t)
        self.brain.tick(t + 3.0)
        self.assertGreater(self.hw.commands[-1][0], 0)
        self.perc.scene_static = lambda window: True
        self.brain.set_mode("manual")
        for dt in (3.1, 5.5):
            self.brain.manual_drive(0.5, 0)
            self.brain.manual_time = t + dt                  # keep the joystick watchdog happy
            self.brain.tick(t + dt)
        self.assertGreater(self.hw.commands[-1][0], 0)

    def test_stop_sign_full_stop_then_proceed(self):
        self.brain.set_mode("avoid")
        self.perc.objects = [Detection("stop sign", 0.9, (0.4, 0.3, 0.6, 0.5))]
        t = time.monotonic()
        self.brain.tick(t)
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.assertIn("stop sign", self.brain.telemetry["status"])
        self.brain.tick(t + 1.0)
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.brain.tick(t + STOP_SIGN_WAIT + 0.1)        # same sign still visible: proceed
        self.assertGreater(self.hw.commands[-1][0], 0)

    def test_yields_to_pedestrian_only_in_autopilot(self):
        self.perc.objects = [Detection("person", 0.8, (0.3, 0.1, 0.7, 0.9))]
        self.brain.set_mode("avoid")
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.assertEqual(self.brain.telemetry["intervention"]["layer"], "traffic")
        self.brain.set_mode("manual")
        self.brain.manual_drive(0.5, 0)
        self.brain.tick(time.monotonic())
        self.assertGreater(self.hw.commands[-1][0], 0)

    def test_estop_blocks_everything(self):
        self.brain.set_mode("avoid")
        self.brain.set_estop(True)
        self.assertEqual(self.brain.mode.name, "manual")
        self.brain.manual_drive(1.0, 0)
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 0)
        with self.assertRaises(RuntimeError):
            self.brain.agent_maneuver(30, 0, 1)

    def test_agent_maneuver_is_bounded_and_guarded(self):
        m = self.brain.agent_maneuver(500, 99, 60)
        self.assertLessEqual(m.speed, self.store.s.max_speed)
        self.assertEqual(m.steer, 30)
        self.assertLessEqual(m.until - time.monotonic(), 5.01)
        self.hw.dist = 5
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 0)     # collision guard applies to the AI too


# ======================================================================= GPS
class GpsTests(TmpStoreMixin, unittest.TestCase):
    def test_geodesy(self):
        self.assertAlmostEqual(haversine(0, 0, 0, 1), 111195, delta=50)
        self.assertAlmostEqual(bearing(0, 0, 1, 0), 0, delta=0.01)
        self.assertAlmostEqual(bearing(0, 0, 0, 1), 90, delta=0.01)
        lat, lon = destination(48.0, 11.0, 135, 250)
        self.assertAlmostEqual(haversine(48.0, 11.0, lat, lon), 250, delta=0.5)
        self.assertAlmostEqual(bearing(48.0, 11.0, lat, lon), 135, delta=0.1)
        self.assertEqual(wrap180(350 - 10), -20)

    @staticmethod
    def _sentence(body):
        cs = functools.reduce(lambda a, c: a ^ ord(c), body, 0)
        return f"${body}*{cs:02X}"

    def test_nmea(self):
        rmc = self._sentence("GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W")
        d = parse_nmea(rmc)
        self.assertAlmostEqual(d["lat"], 48.1173, places=4)
        self.assertAlmostEqual(d["lon"], 11.516667, places=5)
        self.assertAlmostEqual(d["course"], 84.4)
        gga = self._sentence("GNGGA,123519,4807.038,S,01131.000,W,1,08,0.9,545.4,M,46.9,M,,")
        d = parse_nmea(gga)
        self.assertLess(d["lat"], 0)
        self.assertLess(d["lon"], 0)
        self.assertEqual(d["sats"], 8)
        self.assertIsNone(parse_nmea(rmc[:-2] + "00"))                    # bad checksum
        self.assertEqual(parse_nmea(self._sentence("GPRMC,1,V,,,,,,,,,")), {"valid": False})

    def test_sim_gps_moves_with_commands(self):
        store = self.make_store(gps_source="sim")
        g = GpsService(store, simulate=True)
        for _ in range(40):
            g.sim_step(50, 0, 0.05)                      # 2 s at 50 %, heading north
        f = g.current()
        self.assertGreater(f.lat, store.s.sim_lat)
        self.assertAlmostEqual(haversine(store.s.sim_lat, store.s.sim_lon, f.lat, f.lon), 0.45, delta=0.05)
        self.assertEqual(g.heading()[1], "compass")

    def test_phone_fix_only_when_source_is_phone(self):
        store = self.make_store(gps_source="phone")
        g = GpsService(store)
        self.assertTrue(g.update_from_phone(52.5, 13.4, 5.0))
        self.assertEqual(g.status()["source"], "phone")
        store.update({"gps_source": "serial"})
        self.assertFalse(g.update_from_phone(52.5, 13.4, 5.0))
        with self.assertRaises(ValueError):
            store.update({"gps_source": "phone"})
            g.update_from_phone(123, 0)

    def test_places_and_mission(self):
        p = Places(Path(self.make_store() and self.tmp.name) / "places.json")
        p.add("Home", 1.0, 2.0)
        self.assertEqual(p.find("home")["name"], "Home")
        self.assertEqual(p.find("go home")["name"], "Home")
        self.assertIsNone(p.find("garage"))
        m = Mission()
        m.add(1, 1)
        m.add(2, 2)
        self.assertEqual(m.current()["name"], "Waypoint 1")
        m.advance()
        m.advance()
        self.assertTrue(m.done)
        self.assertIsNone(m.current())


# ======================================================================= perception & voice
class PerceptionTests(unittest.TestCase):
    def test_lane_detector_finds_offset(self):
        img = np.full((480, 640, 3), 200, np.uint8)
        cv2.rectangle(img, (440, 0), (480, 479), (20, 20, 20), -1)     # dark stripe right of centre
        lane = LaneDetector().detect(img)
        self.assertIsNotNone(lane)
        self.assertGreater(lane.offset, 0.2)
        self.assertLess(abs(lane.angle), 5)
        self.assertIsNone(LaneDetector().detect(np.full((480, 640, 3), 128, np.uint8)))

    def test_scene_static_detects_frozen_image(self):
        p = Perception(Camera(simulate=True), SimpleNamespace(s=Settings()))
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        for i in range(8):                                  # standing still: sensor noise only
            noisy = np.clip(base.astype(np.int16) + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8)
            p._track_motion(noisy, 10 + i * 0.25)
        self.assertTrue(p.scene_static(2.0, now=11.8))
        p._track_motion(np.roll(base, 40, axis=0), 12.0)   # the view shifts: moving
        self.assertFalse(p.scene_static(2.0, now=12.0))
        self.assertFalse(p.scene_static(2.0, now=30.0))     # no recent frames: never "static"

    def test_detection_geometry(self):
        d = Detection("person", 0.9, (0.6, 0.2, 1.0, 0.9))
        self.assertAlmostEqual(d.cx, 0.6)
        self.assertAlmostEqual(d.height, 0.7)

    def test_wake_word(self):
        self.assertEqual(strip_wake_word("hey car go forward"), (True, "go forward"))
        self.assertEqual(strip_wake_word("okay car, stop"), (True, "stop"))
        # Azure's spelling, found in the live voice test 2026-11-11
        self.assertEqual(strip_wake_word("OK car, take a photo."), (True, "take a photo"))
        self.assertEqual(strip_wake_word("Hey, car. What do you see?"), (True, "what do you see?"))
        self.assertEqual(strip_wake_word("Hello, PiCar. Take a photo."), (True, "take a photo"))
        self.assertEqual(strip_wake_word("hey car")[0], True)
        self.assertEqual(strip_wake_word("the cat sat")[0], False)


# ======================================================================= agent
class AgentTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store(gps_source="sim")
        self.hw = FakeHardware()
        self.perc = FakePerception()
        self.gps = GpsService(self.store, simulate=True)
        self.mission = Mission()
        self.places = Places(Path(self.tmp.name) / "places.json")
        self.speech = mock.Mock()
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, self.perc, self.gps, self.mission, self.speech)
        self.brain.tick(time.monotonic())
        self.tools = AgentTools(self.brain, self.brain.cam, self.perc, self.gps, self.places, self.mission,
                                self.speech, self.store, Memory(Path(self.tmp.name) / "mem.json"))
        self.calls = []
        self.offline = OfflineAgent(self.tools)

    def say(self, text):
        return self.offline.respond(text, lambda *a: self.calls.append(a[0]))

    def test_offline_intents(self):
        self.assertIn("Exploring", self.say("explore the room please"))
        self.assertEqual(self.brain.mode.name, "avoid")
        self.say("stop")
        self.assertEqual(self.brain.mode.name, "manual")
        self.say("follow the red ball")
        self.assertEqual((self.brain.mode.name, self.store.s.target_color), ("follow_color", "red"))
        self.say("follow me")
        self.assertEqual(self.brain.mode.name, "follow_face")
        self.assertIn("recognise", self.say("what do you see?"))
        self.say("look left")
        self.assertEqual(self.brain.manual_pan, -45)
        before = self.store.s.auto_speed
        self.say("please hurry")
        self.assertEqual(self.store.s.auto_speed, before + 10)

    def test_places_navigation_via_tools(self):
        self.gps.sim_step(0, 0, 0.05)                    # create a fix
        self.assertIn("Saved", self.say("save this spot as home"))
        content, err = self.tools.run("navigate_to", {"place": "home"})
        self.assertFalse(err)
        self.assertEqual(self.brain.mode.name, "navigate")
        content, err = self.tools.run("navigate_to", {"place": "mars"})
        self.assertTrue(err)

    def test_drive_tool_reports_interventions(self):
        import threading
        stop = threading.Event()

        def loop():
            while not stop.is_set():
                self.brain.tick(time.monotonic())
                time.sleep(0.02)
        th = threading.Thread(target=loop, daemon=True)
        th.start()
        try:
            self.hw.dist = 5
            content, err = self.tools.run("drive", {"speed": 40, "steer": 0, "seconds": 0.3})
        finally:
            stop.set()
            th.join()
        self.assertFalse(err)
        self.assertIn("collision", content)

    def test_claude_tool_loop_with_fake_client(self):
        def block(**kw):
            return SimpleNamespace(**kw)
        responses = [
            SimpleNamespace(stop_reason="tool_use", content=[
                block(type="text", text="Let me check."),
                block(type="tool_use", id="t1", name="get_status", input={}),
                block(type="tool_use", id="t2", name="set_autopilot", input={"mode": "explore"})]),
            SimpleNamespace(stop_reason="end_turn", content=[block(type="text", text="Exploring now.")]),
        ]
        sent = []

        class FakeMessages:
            def create(self, **kw):
                sent.append(kw)
                return responses[len(sent) - 1]
        agent = ClaudeAgent(self.tools, self.store, self.tools.memory)
        agent._client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
        agent._client_key = "k"
        texts, tools = [], []
        final = agent.respond("explore", "k", texts.append, lambda *a: tools.append(a[0]))
        self.assertEqual(final, "Exploring now.")
        self.assertEqual(tools, ["get_status", "set_autopilot"])
        self.assertEqual(self.brain.mode.name, "avoid")
        # second request carries both tool results, in one user message, matched by id
        history = sent[1]["messages"]          # same list object; the final reply was appended after
        results = next(m["content"] for m in reversed(history)
                       if m["role"] == "user" and isinstance(m["content"], list))
        self.assertEqual([r["tool_use_id"] for r in results], ["t1", "t2"])
        self.assertEqual(sent[0]["model"], "claude-opus-5-5")
        self.assertEqual(sent[0]["fallbacks"], "default")
        self.assertIn("cache_control", sent[0]["system"][0])

    def test_refusal_is_handled(self):
        class FakeMessages:
            def create(self, **kw):
                return SimpleNamespace(stop_reason="refusal", content=[])
        agent = ClaudeAgent(self.tools, self.store, self.tools.memory)
        agent._client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
        agent._client_key = "k"
        self.assertIn("can't", agent.respond("x", "k", lambda t: None, lambda *a: None))

    def test_api_key_validation_and_storage(self):
        secrets = Path(self.tmp.name) / "secrets.json"
        from picar_os import secrets as secrets_mod
        with mock.patch.object(secrets_mod, "SECRETS_PATH", secrets), mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("ANTHROPIC_API_KEY", None)
            hub = AgentHub(self.tools, self.speech, self.store)
            with self.assertRaises(ValueError):
                hub.set_api_key("not-a-key")
            hub.set_api_key("sk-ant-" + "x" * 40)
            self.assertEqual(secrets.stat().st_mode & 0o777, 0o600)
            self.assertTrue(hub.status()["online"])
            hub.set_api_key(None)
            self.assertFalse(hub.status()["online"])


# ======================================================================= API
class ApiTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store(gps_source="phone")
        self.hw = FakeHardware()
        self.gps = GpsService(self.store)
        self.mission = Mission()
        self.places = Places(Path(self.tmp.name) / "places.json")
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, FakePerception(), self.gps, self.mission)
        self.brain.tick(time.monotonic())
        self.client = create_app(self.brain, places=self.places).test_client()
        patcher = mock.patch("picar_os.server.GRAY_READ_GAP", 0)      # no 0.5 s wait per floor sample
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_index_and_state(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        r.close()                                  # send_from_directory keeps the file open until closed
        st = self.client.get("/api/state").get_json()
        for key in ("mode", "gps", "perception", "mission", "stopping_distance"):
            self.assertIn(key, st)
        names = [m["name"] for m in self.client.get("/api/info").get_json()["modes"]]
        self.assertIn("navigate", names)
        self.assertNotIn("calibrate", names)
        self.assertNotIn("agent", names)

    def test_mode_switch_and_estop(self):
        self.assertEqual(self.client.post("/api/mode", json={"mode": "line"}).status_code, 200)
        self.assertEqual(self.client.post("/api/mode", json={"mode": "agent"}).status_code, 400)
        self.assertEqual(self.client.post("/api/mode", json={"mode": "navigate"}).status_code, 409)
        self.client.post("/api/estop", json={"on": True})
        self.assertEqual(self.client.post("/api/mode", json={"mode": "avoid"}).status_code, 409)

    def test_settings_are_validated(self):
        r = self.client.post("/api/settings", json={"max_speed": 500, "target_color": "pink",
                                                   "gps_source": "satellite", "agent_effort": "high"}).get_json()
        self.assertEqual(r["max_speed"], 100)
        self.assertEqual(r["target_color"], "red")
        self.assertEqual(r["gps_source"], "phone")
        self.assertEqual(r["agent_effort"], "high")

    def test_gps_mission_and_places(self):
        r = self.client.post("/api/gps", json={"lat": 52.5, "lon": 13.4, "accuracy": 4}).get_json()
        self.assertTrue(r["accepted"])
        self.assertTrue(self.client.get("/api/state").get_json()["gps"]["fix"])
        self.assertEqual(self.client.post("/api/gps", json={"lat": 999, "lon": 0}).status_code, 400)
        self.client.post("/api/places", json={"name": "Home"})
        self.assertEqual(self.client.get("/api/places").get_json()["places"][0]["name"], "Home")
        self.client.post("/api/mission", json={"action": "add", "lat": 52.5001, "lon": 13.4})
        self.assertEqual(self.client.post("/api/mission", json={"action": "start"}).status_code, 200)
        self.assertEqual(self.brain.mode.name, "navigate")
        self.client.post("/api/mission", json={"action": "clear"})
        self.assertEqual(self.brain.mode.name, "manual")

    def test_pin_protection(self):
        client = create_app(self.brain, pin="1234").test_client()
        self.assertEqual(client.post("/api/drive", json={}).status_code, 401)
        self.assertEqual(client.post("/api/drive", json={}, headers={"X-Pin": "1234"}).status_code, 200)

    def test_grayscale_calibration_flow(self):
        self.hw.gray = [3000, 3000, 3000]
        self.client.post("/api/calibration/grayscale", json={"action": "sample_floor"})
        self.hw.gray = [400, 400, 400]
        self.client.post("/api/calibration/grayscale", json={"action": "sample_line"})
        self.hw.gray = [50, 50, 50]
        self.client.post("/api/calibration/grayscale", json={"action": "sample_air"})
        r = self.client.post("/api/calibration/grayscale", json={"action": "save"}).get_json()
        self.assertEqual(r["saved"], ["line", "cliff"])

    def test_dark_ground_sample_lowers_edge_threshold(self):
        for what, v in (("dark", 300), ("air", 60)):
            self.hw.gray = [v] * 3
            self.client.post("/api/calibration/grayscale", json={"action": "sample_" + what})
        r = self.client.post("/api/calibration/grayscale", json={"action": "save"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.hw.cliff_reference, [180, 180, 180])  # halfway: black road stays "ground"
        self.client.post("/api/calibration/grayscale", json={"action": "clear"})
        for what, v in (("dark", 90), ("air", 60)):
            self.hw.gray = [v] * 3
            self.client.post("/api/calibration/grayscale", json={"action": "sample_" + what})
        r = self.client.post("/api/calibration/grayscale", json={"action": "save"})
        self.assertEqual(r.status_code, 400)                       # indistinguishable from air


# ======================================================================= battery
class FakePower:
    """Stand-in BatteryMonitor with a fixed status."""

    def __init__(self, **status):
        self._s = {"state": "discharging", "charging": False, "soc": 60, "voltage": 7.8,
                   "low": False, "critical": False, **status}

    def status(self):
        return dict(self._s)

    @property
    def critical(self):
        return self._s["critical"]

    @property
    def soc(self):
        return self._s["soc"]

    @property
    def state(self):
        return self._s["state"]


class BatteryTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store()
        self.events = []
        self.mon = BatteryMonitor(None, self.store, on_event=lambda t, level="info", say=False: self.events.append(t))

    def feed(self, volts, start=0.0, speed=0.0, step=1.0):
        t = start
        for v in volts:
            self.mon.sample(t, v, speed)
            t += step
        return t

    def test_soc_curve(self):
        self.assertEqual(soc_from_voltage(8.4), 100)
        self.assertEqual(soc_from_voltage(6.5), 0)
        self.assertGreater(soc_from_voltage(7.9), soc_from_voltage(7.5))
        self.assertTrue(40 < soc_from_voltage(7.66) < 55)
        self.assertAlmostEqual(slope_per_min([(i * 60.0, 2.0 * i) for i in range(6)]), 2.0)

    def test_charger_plug_and_unplug_detected_from_voltage_step(self):
        t = self.feed([7.60] * 100)                       # past the start-up warm-up
        self.assertEqual(self.mon.state, "discharging")
        self.assertFalse(self.mon.charging)
        t = self.feed([7.76] * 8, start=t)                # charger plugged: IR jump
        self.assertTrue(self.mon.charging)
        self.assertIn("Charger connected", " ".join(self.events))
        # while charging the IR offset is removed, so % doesn't jump with the voltage
        self.assertLess(self.mon.soc, soc_from_voltage(7.76) - 3)
        t = self.feed([7.77] * 30, start=t)                  # keeps charging (1 Hz samples)
        self.assertTrue(self.mon.charging)
        self.feed([7.62] * 8, start=t)                       # unplugged
        self.assertFalse(self.mon.charging)
        self.assertIn("Charger disconnected", " ".join(self.events))

    def test_real_charging_trace_2026_11_11(self):
        """Measured on this car: 8.01 V at rest, +0.08 V jump on plug-in, +4 mV/min, 8.12 V after unplug."""
        t = self.feed([8.01] * 100)
        before = self.mon.soc
        plug = [8.094 + 0.004 * i / 60 for i in range(600)]          # 10 minutes of charging at 1 Hz
        t = self.feed(plug, start=t)
        self.assertTrue(self.mon.charging)
        self.assertAlmostEqual(self.mon.charge_offset, 0.081, delta=0.02)   # learned from the jump
        self.assertLess(abs(self.mon.soc - before), 6)                       # IR jump didn't inflate %
        self.assertNotIn("Battery at 80 percent.", self.events)              # it was already ~80 %
        # unplugged: the raw voltage loses the IR offset at once (the logged 8.118 V was the lagging EMA)
        self.feed([8.134 - 0.08] * 30, start=t)
        self.assertFalse(self.mon.charging)
        msg = next(e for e in self.events if e.startswith("Charger disconnected"))
        gained = int(msg.split("Gained about ")[1].split(" ")[0])
        self.assertTrue(2 <= gained <= 8, msg)

    def test_boot_load_recovery_is_not_a_charger(self):
        """2026-11-12: boot-time load sag recovered by >60 mV ~40 s after start -> false 'Charger connected'."""
        t = self.feed([7.66] * 30)                         # heavy load while services start
        t = self.feed([7.75] * 120, start=t)               # load drops: voltage recovers
        self.assertFalse(self.mon.charging)
        self.assertNotIn("Charger connected", " ".join(self.events))

    def test_false_charge_reverts_when_voltage_does_not_rise(self):
        t = self.feed([7.66] * 100)
        t = self.feed([7.75] * 10, start=t)                 # load change looks like a plug-in
        self.assertTrue(self.mon.charging)
        t = self.feed([7.75 - 0.0005 * i / 60 for i in range(420)], start=t)   # flat, no charger
        self.assertFalse(self.mon.charging)
        self.assertEqual(self.mon.state, "discharging")
        self.assertIn("False alarm", " ".join(self.events))
        self.feed([7.75] * 300, start=t)                    # and it doesn't flip back
        self.assertFalse(self.mon.charging)

    def test_weak_charger_is_not_reverted(self):
        t = self.feed([7.70] * 100)
        noise = [0.02, -0.03, 0.01, 0.03, -0.02, 0.0, -0.01]
        volts = [7.78 + 0.002 * i / 60 + noise[i % 7] for i in range(900)]   # +2 mV/min, noisy ADC
        self.feed(volts, start=t)
        self.assertTrue(self.mon.charging)

    def test_slow_rise_means_charging(self):
        volts = [7.50 + 0.008 * i / 60 for i in range(240)]   # +8 mV/min for 4 minutes
        self.feed(volts)
        self.assertTrue(self.mon.charging)

    def test_full_detected_on_plateau(self):
        t = self.feed([7.9] * 100)
        t = self.feed([8.33] * 400, start=t)                 # jump, then flat near 8.4 V
        self.assertEqual(self.mon.state, "full")
        self.assertEqual(round(self.mon.soc), 100)
        self.assertIn("Fully charged", " ".join(self.events))

    def test_load_sag_is_compensated(self):
        t = self.feed([7.70] * 20)
        before = self.mon.soc
        self.feed([7.50] * 30, start=t, speed=50)            # 0.2 V sag while driving at 50 %
        self.assertGreater(self.mon.sag_per_pct, 0.0039)
        self.assertGreater(self.mon.soc, before - 6)          # naive reading would lose ~15 %
        self.assertFalse(self.mon.charging)

    def test_switch_off_and_on(self):
        self.feed([7.7] * 5)
        self.feed([0.0] * 3, start=10)
        self.assertEqual(self.mon.state, "off")
        self.assertIsNone(self.mon.status()["soc"])
        self.feed([7.7] * 6, start=20)
        self.assertEqual(self.mon.state, "discharging")

    def test_estimates(self):
        self.feed([7.66] * 10)
        est = self.mon.estimates()
        self.assertGreater(est["to_empty_min"], 30)
        self.assertEqual(est["basis"], "estimated")

    def test_rising_estimate_on_battery_is_not_shown_as_a_rate(self):
        """After a CPU/motor burst the voltage recovers: that is not '+33 %/h' while on battery."""
        self.feed([7.70] * 10)
        with mock.patch.object(self.mon, "rate_pct_per_h", return_value=33.3):
            est = self.mon.estimates()
        self.assertIsNone(est["rate_pct_h"])
        self.assertEqual(est["basis"], "estimated")
        with mock.patch.object(self.mon, "rate_pct_per_h", return_value=-12.0):
            est = self.mon.estimates()
        self.assertEqual(est["rate_pct_h"], -12.0)
        self.assertEqual(est["basis"], "measured")

    def test_low_and_critical_warnings(self):
        self.store.update({"low_battery_pct": 20, "critical_battery_pct": 8})
        self.feed([7.42] * 40)          # ~13 %
        self.assertTrue(self.mon.low)
        self.assertIn("Battery low", " ".join(self.events))
        self.feed([7.0] * 80, start=100)
        self.assertTrue(self.mon.critical)
        self.assertIn("Battery critical", " ".join(self.events))


class BatteryBrainTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store()
        self.hw = FakeHardware()

    def brain(self, power):
        return Brain(self.hw, Camera(simulate=True), self.store, FakePerception(), power=power)

    def test_critical_blocks_autopilot_and_limits_speed(self):
        b = self.brain(FakePower(soc=5, critical=True, low=True))
        with self.assertRaises(RuntimeError):
            b.set_mode("avoid")
        b.manual_drive(1.0, 0)
        b.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 40)
        self.assertEqual(b.telemetry["intervention"]["layer"], "battery")

    def test_critical_stops_running_autopilot(self):
        p = FakePower()
        b = self.brain(p)
        b.set_mode("avoid")
        p._s.update(soc=5, critical=True)
        b.tick(time.monotonic())
        self.assertEqual(b.mode.name, "manual")

    def test_auto_charge_mode(self):
        p = FakePower(charging=True, state="charging", to_full_min=50)
        b = self.brain(p)
        b.tick(time.monotonic())
        self.assertEqual(b.mode.name, "charge")
        self.assertIn("charging", b.telemetry["status"])
        self.assertEqual(self.hw.commands[-1][0], 0)
        b.perception.paused = b.perception.paused  # set by set_mode
        p._s.update(charging=False, state="discharging")
        b.tick(time.monotonic())
        self.assertEqual(b.mode.name, "manual")

    def test_leaving_charge_mode_is_respected(self):
        p = FakePower(charging=True, state="charging")
        b = self.brain(p)
        b.tick(time.monotonic())
        b.set_mode("manual")                       # user exits while still charging
        b.tick(time.monotonic())
        self.assertEqual(b.mode.name, "manual")

    def test_return_home_needs_place_and_fix(self):
        store = self.store
        store.update({"gps_source": "phone"})
        gps = GpsService(store)
        places = Places(Path(self.tmp.name) / "p.json")
        b = Brain(self.hw, Camera(simulate=True), store, FakePerception(), gps, power=FakePower(), places=places)
        with self.assertRaises(RuntimeError):
            b.return_home()
        places.add("charger", 52.5001, 13.4)
        gps.update_from_phone(52.5, 13.4, 4.0)
        self.assertEqual(b.return_home(), "charger")
        self.assertEqual(b.mode.name, "navigate")


class BatteryApiTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store()
        self.hw = FakeHardware()
        self.mon = BatteryMonitor(self.hw, self.store)
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, FakePerception(), power=self.mon)
        self.mon.on_event = self.brain.battery_event
        for i in range(6):
            self.mon.sample(float(i), 7.7, 0)
        self.brain.tick(time.monotonic())
        self.client = create_app(self.brain).test_client()

    def test_battery_endpoints(self):
        r = self.client.get("/api/battery").get_json()
        self.assertIn("soc", r)
        self.assertEqual(r["pack"]["mah"], 2000)
        self.assertEqual(self.client.get("/api/state").get_json()["power"]["state"], "discharging")
        self.client.post("/api/battery/charge_mode", json={"on": True})
        self.assertEqual(self.brain.mode.name, "charge")
        self.client.post("/api/battery/charge_mode", json={"on": False})
        self.assertEqual(self.brain.mode.name, "manual")
        self.assertTrue(self.client.post("/api/battery/sim_charger", json={"on": True}).get_json()["sim_charger"])
        self.assertEqual(self.client.post("/api/battery/return_home", json={}).status_code, 409)

    def test_agent_battery_answer(self):
        hub_tools = AgentTools(self.brain, self.brain.cam, FakePerception(), GpsService(self.store), Places(
            Path(self.tmp.name) / "p.json"), Mission(), mock.Mock(), self.store, Memory(Path(self.tmp.name) / "m.json"))
        reply = OfflineAgent(hub_tools).respond("how's your battery?", lambda *a: None)
        self.assertIn("percent", reply)
        OfflineAgent(hub_tools).respond("start charging mode", lambda *a: None)
        self.assertEqual(self.brain.mode.name, "charge")


if __name__ == "__main__":
    unittest.main()
