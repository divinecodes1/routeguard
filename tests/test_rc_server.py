"""Release-candidate regression tests for the server / web UI / security area: body size limit on
Werkzeug 2.2, DNS-rebinding host check, PIN brute-force lockout, PIN-free E-stop, compass without a
reading, boolean settings that must not switch safety layers off, the restart marker in /api/state
and the escaped Leaflet tooltips.

Hardware-free: simulated hardware + Flask test client.
"""
import io
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from picar_os import server as server_mod                   # noqa: E402
from picar_os.brain import Brain                              # noqa: E402
from picar_os.camera import Camera                            # noqa: E402
from picar_os.gps import GpsService, Mission                  # noqa: E402
from picar_os.server import create_app, host_allowed         # noqa: E402

from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin  # noqa: E402

JSON = "application/json"
WEB = Path(__file__).resolve().parent.parent / "web"


class Base(TmpStoreMixin, unittest.TestCase):
    pin = None

    def setUp(self):
        self.store = self.make_store(gps_source="phone")
        self.brain = Brain(FakeHardware(), Camera(simulate=True), self.store, FakePerception(),
                           GpsService(self.store), Mission(), mock.Mock())
        self.brain.tick(time.monotonic())
        self.app = create_app(self.brain, pin=self.pin)
        self.client = self.app.test_client()


class BodySizeTests(Base):
    def test_huge_body_with_length_is_413_and_does_not_drive(self):
        r = self.client.post("/api/drive", data='{"speed": 1, "x": "' + "a" * (2 << 20) + '"}', content_type=JSON)
        self.assertEqual(r.status_code, 413)
        self.assertEqual(self.brain.manual_speed, 0)

    def test_chunked_body_is_limited_too(self):
        big = io.BytesIO(b'{"speed": 1, "x": "' + b"a" * (2 << 20) + b'"}')
        r = self.client.post("/api/drive", input_stream=big, content_type=JSON,
                             environ_overrides={"wsgi.input_terminated": True})
        self.assertEqual(r.status_code, 413)
        self.assertEqual(self.brain.manual_speed, 0)

    def test_small_chunked_body_still_works(self):
        r = self.client.post("/api/drive", input_stream=io.BytesIO(b'{"speed": 0.5, "steer": 0}'), content_type=JSON,
                             environ_overrides={"wsgi.input_terminated": True})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertGreater(self.brain.manual_speed, 0)


class HostTests(Base):
    def test_rebinding_host_is_refused(self):
        for base in ("http://evil.example:8080", "https://raspberrypi.evil.example:8443", "http://evil.example."):
            with self.subTest(base=base):
                r = self.client.post("/api/drive", json={"speed": 0.5}, base_url=base,
                                     headers={"Origin": base.rstrip(".")})
                self.assertEqual(r.status_code, 403)
                self.assertIn("PICAR_OS_ALLOWED_HOSTS", r.get_json()["error"])
                self.assertEqual(self.client.get("/api/state", base_url=base).status_code, 403)
                self.assertEqual(self.client.get("/", base_url=base).status_code, 403)
        self.assertEqual(self.brain.manual_speed, 0)

    def test_local_names_and_addresses_work(self):
        for base in ("http://localhost", "http://192.168.1.5:8080", "https://picar.local:8443", "http://raspberrypi:8080",
                     "http://[::1]:8080", "http://car.home.arpa", "http://picar.lan", "http://127.0.0.1:8080"):
            with self.subTest(base=base):
                self.assertEqual(self.client.get("/api/info", base_url=base).status_code, 200)

    def test_extra_hosts(self):
        self.assertFalse(host_allowed("picar.example.org"))     # (*.fritz.box is local: test_rc_integration)
        self.assertTrue(host_allowed("PiCar.Example.Org:8443", ("picar.example.org",)))
        self.assertTrue(host_allowed("anything.example", ("*",)))
        with mock.patch.dict("os.environ", {"PICAR_OS_ALLOWED_HOSTS": " Car.Example.org. , other.net"}):
            self.assertEqual(server_mod.allowed_hosts_from_env(), ("car.example.org", "other.net"))
        client = create_app(self.brain, allowed_hosts=("car.example.org",)).test_client()
        self.assertEqual(client.get("/api/info", base_url="https://car.example.org").status_code, 200)


class PinTests(Base):
    pin = "246810"

    def post(self, pin=None, ip="192.168.1.50", path="/api/drive", body=None):
        headers = {"X-Pin": pin} if pin is not None else {}
        return self.client.post(path, json=body if body is not None else {}, headers=headers,
                                environ_base={"REMOTE_ADDR": ip})

    def test_five_different_wrong_pins_lock_out_that_client(self):
        for i in range(4):
            self.assertEqual(self.post(str(i)).status_code, 401)
        self.assertEqual(self.post("246810").status_code, 200)       # success resets the count
        for i in range(5):
            self.assertEqual(self.post(str(i)).status_code, 401)
        r = self.post("246810")
        self.assertEqual(r.status_code, 429)                           # even the right PIN waits
        self.assertIn("Retry-After", r.headers)
        self.assertEqual(self.post("246810", ip="192.168.1.51").status_code, 200)   # other clients unaffected
        self.assertTrue(any("wrong PINs" in e["text"] for e in self.brain.events))

    def test_lockout_expires(self):
        with mock.patch.object(server_mod, "PIN_LOCKOUT_S", 0.0):
            for i in range(5):
                self.post(str(i))
        self.assertEqual(self.post("246810").status_code, 200)

    def test_stale_or_missing_pin_is_not_a_guess(self):
        for _ in range(10):
            self.assertEqual(self.post("1111").status_code, 401)     # the same old PIN over and over
            self.assertEqual(self.post().status_code, 401)           # no PIN yet: the app prompts
        self.assertEqual(self.post("246810").status_code, 200)

    def test_estop_on_needs_no_pin_but_release_does(self):
        r = self.post(path="/api/estop", body={"on": True})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(self.brain.estop)
        self.assertEqual(self.post(path="/api/estop", body={"on": False}).status_code, 401)
        self.assertTrue(self.brain.estop)
        self.assertEqual(self.post("246810", path="/api/estop", body={"on": False}).status_code, 200)
        self.assertFalse(self.brain.estop)
        self.assertEqual(self.post(path="/api/estop", body={"on": "garbage"}).status_code, 200)   # reads as stop
        self.assertTrue(self.brain.estop)
        # CSRF rules still apply to the PIN-free stop
        r = self.client.post("/api/estop", data='{"on": true}', content_type="text/plain")
        self.assertEqual(r.status_code, 415)

    def test_other_endpoints_still_need_the_pin(self):
        self.assertEqual(self.post(path="/api/mode", body={"mode": "avoid"}).status_code, 401)
        self.assertEqual(self.brain.mode.name, "manual")


class EndpointTests(Base):
    def test_compass_without_heading_is_not_north(self):
        self.assertEqual(self.client.post("/api/compass", json={}).status_code, 200)
        self.assertIsNone(self.brain.gps.compass)
        self.assertEqual(self.client.post("/api/compass", json={"heading": 370}).status_code, 200)
        self.assertAlmostEqual(self.brain.gps.compass[0], 10.0)

    def test_state_carries_app_start_marker(self):
        self.assertEqual(self.client.get("/api/state").get_json()["app_started"], self.brain.started)


class BoolSettingTests(Base):
    def test_null_or_garbage_does_not_switch_safety_off(self):
        r = self.client.post("/api/settings", json={"obstacle_brake": None, "cliff_guard": "maybe",
                                                     "traffic_rules": [], "ttc_brake": {}})
        s = r.get_json()
        self.assertTrue(s["obstacle_brake"] and s["cliff_guard"] and s["traffic_rules"] and s["ttc_brake"])

    def test_recognised_values_still_work(self):
        self.store.update({"obstacle_brake": "false", "cliff_guard": 0, "ttc_brake": "OFF"})
        self.assertFalse(self.store.s.obstacle_brake or self.store.s.cliff_guard or self.store.s.ttc_brake)
        self.store.update({"obstacle_brake": "yes", "cliff_guard": 1, "ttc_brake": True, "rear_mirror": 0.0})
        self.assertTrue(self.store.s.obstacle_brake and self.store.s.cliff_guard and self.store.s.ttc_brake)
        self.assertFalse(self.store.s.rear_mirror)


class WebStaticTests(unittest.TestCase):
    def test_leaflet_tooltips_are_escaped_and_tiles_send_a_referer(self):
        js = (WEB / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("bindTooltip(w.name", js)
        self.assertNotIn("bindTooltip(p.name", js)
        self.assertIn('referrerPolicy: "strict-origin-when-cross-origin"', js)


if __name__ == "__main__":
    unittest.main()
