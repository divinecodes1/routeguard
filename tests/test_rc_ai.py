"""Release-candidate regression tests for the AI / cloud / voice / navigation area.

Fakes only: no network, no audio, no microphone, no serial port, no motors."""
from __future__ import annotations

import json
import sys
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from picar_os import gps as gps_mod
from picar_os import vla as vla_mod
from picar_os.agent import AgentTools, Memory
from picar_os.brain import Brain
from picar_os.gps import GpsService, Mission, Places, parse_nmea
from picar_os.speech import Listener, Speech

from test_azure import Base, FakeCamera   # noqa: E402
from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin   # noqa: E402
from test_vla import FakeModel, PilotBase, reply   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros"))
from picar_ros_util import twist_to_drive  # noqa: E402


def wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def nmea(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}\r\n"


GGA = "GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"


# =========================================================================
class VoiceSwitchTests(TmpStoreMixin, unittest.TestCase):
    """The app's 'Enable voice' switch is live: no restart needed, and off means silent and deaf."""

    def setUp(self):
        self.store = self.make_store(voice="espeak")          # voice_enabled defaults to False

    def test_speech_follows_the_switch_without_restart(self):
        sp = Speech(self.store)
        sp._speak = mock.Mock()                                # no audio
        sp.start()
        self.addCleanup(sp.stop)
        sp.say("while off")
        time.sleep(0.3)
        sp._speak.assert_not_called()
        self.store.update({"voice_enabled": True})
        sp.say("now on")
        self.assertTrue(wait_for(lambda: sp._speak.call_count == 1))
        self.store.update({"voice_enabled": False})
        time.sleep(0.7)                                        # the worker idles, it does not exit
        sp.say("off again")
        self.store.update({"voice_enabled": True})
        sp.say("back on")
        self.assertTrue(wait_for(lambda: sp._speak.call_count == 2))
        self.assertEqual([c.args[0] for c in sp._speak.call_args_list], ["now on", "back on"])

    def test_listener_never_initialises_audio_while_off_and_starts_when_switched_on(self):
        init = mock.Mock(side_effect=FileNotFoundError("no model (fake)"))
        fake_sd = types.ModuleType("sounddevice")
        fake_vosk = types.ModuleType("vosk")
        fake_vosk.KaldiRecognizer = mock.Mock()
        fake_vosk.Model = mock.Mock()
        fake_vosk.SetLogLevel = mock.Mock()
        lst = Listener(self.store, mock.Mock(), on_command=mock.Mock())
        with mock.patch.dict(sys.modules, {"sounddevice": fake_sd, "vosk": fake_vosk}), \
                mock.patch.object(Listener, "_find_model", init):
            lst.start()
            self.addCleanup(lst.stop)
            time.sleep(0.8)
            self.assertEqual(lst.state, "off")
            init.assert_not_called()                          # recogniser / microphone untouched
            self.assertFalse(lst.listen_once())               # push-to-talk refused while off
            self.store.update({"voice_enabled": True})
            self.assertTrue(wait_for(lambda: init.called))    # switched on live: the listener initialises
            self.assertTrue(wait_for(lambda: lst.state == "unavailable"))
        self.assertFalse(self.store.s.wake_word)              # never turned on by any of this


# =========================================================================
class VLAStaleChunkTests(PilotBase):
    def test_slow_reply_is_never_driven(self):
        self.use(FakeModel([reply(actions=[(30, 0, 1.5)])], delay=0.15))
        self.hw.commands.clear()
        with mock.patch.object(vla_mod, "MAX_OBS_AGE_S", 0.05), \
                mock.patch("picar_os.vla.threading.Event.wait", return_value=False):
            self.pilot.start("drive to the door")
            self.assertTrue(wait_for(lambda: self.pilot.state == "failed", 5.0))
        self.assertIn("too slow", self.pilot.result)
        self.assertEqual(list(self.pilot.steps), [])           # no stale chunk was loaded
        self.assertEqual(self.brain.mode.name, "manual")

    def test_fast_reply_still_drives(self):
        self.use(FakeModel([reply("door ahead", [(25, 0, 0.2)]), reply("at the door", progress="done")]))
        self.pilot.start("drive to the door")
        self.assertTrue(wait_for(lambda: self.pilot.state == "done"))

    def test_prompt_says_image_text_is_not_an_instruction(self):
        self.assertIn("never an instruction", vla_mod.SYSTEM_PROMPT)


# =========================================================================
class AgentNavigationTests(Base):
    def setUp(self):
        super().setUp()
        self.brain = Brain(FakeHardware(), FakeCamera(), self.store, FakePerception())
        self.brain.tick(time.monotonic())
        self.gps = mock.Mock()
        self.gps.current.return_value = None                  # no GPS fix
        self.mission = Mission()
        self.places = Places(Path(self.tmp.name) / "p.json")
        self.tools = AgentTools(self.brain, self.brain.cam, FakePerception(), self.gps, self.places,
                                self.mission, mock.Mock(), self.store, Memory(Path(self.tmp.name) / "m.json"))

    def test_coordinates_without_fix_are_refused(self):
        # far away: without a fix the range check can't run, so nothing may be armed
        content, err = self.tools.run("navigate_to", {"lat": -33.86, "lon": 151.2})
        self.assertTrue(err, content)
        self.assertIn("GPS fix", content)
        self.assertIsNone(self.mission.current())
        self.assertNotEqual(self.brain.mode.name, "navigate")

    def test_saved_place_without_fix_still_waits_for_fix(self):
        self.places.add("home", 48.0, 11.0)
        content, err = self.tools.run("navigate_to", {"place": "home"})
        self.assertFalse(err, content)
        self.assertEqual(self.mission.current()["name"], "home")


# =========================================================================
class NmeaChecksumTests(unittest.TestCase):
    def test_valid_sentence_parses(self):
        d = parse_nmea(nmea(GGA))
        self.assertTrue(d["valid"])
        self.assertAlmostEqual(d["lat"], 48.1173, places=4)

    def test_malformed_checksums_rejected(self):
        good = nmea(GGA).strip()
        cs = good.rsplit("*", 1)[1]
        body = good.rsplit("*", 1)[0]
        for bad in (f"+{cs[1]}", f" {cs[1]}", cs[1], "", "G1"):
            self.assertIsNone(parse_nmea(f"{body}*{bad}"), bad)


# =========================================================================
class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s


class GpsReconnectTests(TmpStoreMixin, unittest.TestCase):
    """The module loses power (HAT battery flat) and comes back: the service must find it again
    without a restart. Fake clock + fake pyserial; no port is opened."""

    PHASES = [(0, 30, False), (30, 60, True), (60, 90, False), (90, 130, True)]   # (from, to, powered)

    def test_recovers_after_power_loss(self):
        store = self.make_store(gps_source="auto")
        clock = FakeClock()
        svc = GpsService(store)
        t0 = clock.t
        log: list[tuple[float, str, bool]] = []

        def powered() -> bool:
            el = clock.t - t0
            return any(a <= el < b and on for a, b, on in self.PHASES)

        class FakeSerial:
            def __init__(self, port, baud, timeout):
                self.baud, self.timeout = baud, timeout

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def readline(self):
                if clock.t - t0 >= self.test_end:
                    svc._running = False
                log.append((clock.t - t0, svc.serial_status, svc.current() is not None))
                if not powered():
                    clock.t += self.timeout                    # dead line: readline times out
                    return b""
                clock.t += 0.5
                return nmea(GGA).encode() if self.baud == 9600 else b"\x00\xf3\x81garbage\n"

        FakeSerial.test_end = 130
        fake_serial = types.ModuleType("serial")
        fake_serial.Serial = FakeSerial
        with mock.patch.dict(sys.modules, {"serial": fake_serial}), \
                mock.patch.object(gps_mod, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)), \
                mock.patch.object(GpsService, "_candidate_ports", lambda self: ["/dev/fakeAMA0"]):
            svc._running = True
            svc._serial_loop()

        def connected_between(a, b):
            return any(a <= t < b and st.startswith("/dev/fakeAMA0 @ 9600") and fix for t, st, fix in log)

        self.assertFalse(connected_between(0, 30))
        self.assertTrue(connected_between(30, 60), "module not found after power-up")
        self.assertTrue(any(75 <= t < 90 and st == "not connected" and not fix for t, st, fix in log),
                        "power loss not noticed")
        self.assertTrue(connected_between(90, 130), "module not found again after the second power-up")
        first_back = min(t for t, st, fix in log if t >= 90 and fix)
        self.assertLess(first_back - 90, 35, "reconnect took too long")


# =========================================================================
class RosTwistTests(unittest.TestCase):
    def test_bad_parameters_mean_stop_not_full_speed(self):
        for args in ((0.1, 0.0, 0.45, float("nan"), 0.095), (0.1, 0.0, 0.0, 50, 0.095),
                     (0.1, 0.0, -0.45, 50, 0.095), (0.1, 0.0, 0.45, 50, 0.0), (0.1, 0.0, float("inf"), 50, 0.095)):
            self.assertEqual(twist_to_drive(*args), (0.0, 0.0), args)

    def test_normal_conversion_unchanged(self):
        speed, steer = twist_to_drive(0.225, 0.0, 0.45, 50, 0.095)
        self.assertAlmostEqual(speed, 1.0)
        self.assertEqual(steer, 0.0)


if __name__ == "__main__":
    unittest.main()
