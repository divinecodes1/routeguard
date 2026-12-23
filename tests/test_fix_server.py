"""Server hardening tests (CSRF guard, E-stop, missing agent, input checks).

Hardware-free: simulated hardware + Flask test client. Run with
    python3 -m unittest discover tests
"""
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from picar_os import server as server_mod                       # noqa: E402
from picar_os.battery import BatteryMonitor                     # noqa: E402
from picar_os.brain import Brain                                # noqa: E402
from picar_os.camera import Camera                              # noqa: E402
from picar_os.gps import GpsService, Mission, Places            # noqa: E402
from picar_os.scout import Scout                                # noqa: E402
from picar_os.server import create_app                          # noqa: E402

from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin  # noqa: E402

JSON = "application/json"


class ServerFixBase(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store(gps_source="phone")
        self.store.update({"voice_enabled": True})
        self.hw = FakeHardware()
        self.gps = GpsService(self.store)
        self.mission = Mission()
        self.places = Places(Path(self.tmp.name) / "places.json")
        self.speech = mock.Mock()
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, FakePerception(), self.gps, self.mission,
                           self.speech)
        self.brain.tick(time.monotonic())
        self.scout = Scout(self.brain, self.brain.cam, self.brain.perception, None, self.speech, self.store, self.gps)
        self.addCleanup(self.scout.stop, "test over")
        self.listener = mock.Mock()
        self.listener.listen_once.return_value = True
        self.listener.status.return_value = {"state": "idle"}
        self.app = create_app(self.brain, places=self.places, listener=self.listener, scout=self.scout)
        self.client = self.app.test_client()


class CsrfTests(ServerFixBase):
    ENDPOINTS = ("/api/calibration/motor_test", "/api/scout", "/api/voice/listen", "/api/drive")

    def test_simple_cross_site_posts_are_rejected(self):
        with mock.patch.object(self.brain, "motor_test") as motor_test:
            for path in self.ENDPOINTS:
                for kwargs in ({"data": '{"seconds": 2}', "content_type": "text/plain"},
                               {"data": "seconds=2", "content_type": "application/x-www-form-urlencoded"},
                               {}):
                    with self.subTest(path=path, kwargs=kwargs):
                        r = self.client.post(path, **kwargs)
                        self.assertEqual(r.status_code, 415)
                        self.assertIn("JSON", r.get_json()["error"])
            motor_test.assert_not_called()
        self.assertEqual(self.brain.mode.name, "manual")
        self.assertEqual(self.scout.state, "idle")
        self.listener.listen_once.assert_not_called()

    def test_text_plain_with_foreign_origin_is_rejected(self):
        r = self.client.post("/api/scout", data="{}", content_type="text/plain",
                             headers={"Origin": "https://evil.example"})
        self.assertIn(r.status_code, (403, 415))
        self.assertEqual(self.scout.state, "idle")

    def test_bodyless_delete_is_rejected(self):
        self.client.post("/api/places", json={"name": "Home", "lat": 52.5, "lon": 13.4})
        self.assertEqual(self.client.delete("/api/places").status_code, 415)
        self.assertEqual(len(self.places.list()), 1)
        r = self.client.delete("/api/places", json={"name": "Home"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["places"], [])

    def test_json_with_foreign_origin_is_forbidden(self):
        for origin in ("https://evil.example", "http://localhost.evil.example", "null", "http://localhost:9999",
                       "garbage", "http://localhost:notaport"):
            with self.subTest(origin=origin):
                r = self.client.post("/api/mode", json={"mode": "avoid"}, headers={"Origin": origin})
                self.assertEqual(r.status_code, 403)
        self.assertEqual(self.brain.mode.name, "manual")

    def test_same_origin_json_works(self):
        r = self.client.post("/api/mode", json={"mode": "avoid"}, headers={"Origin": "http://localhost"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.brain.mode.name, "avoid")
        # phone on the LAN, http and https listeners, explicit default port, upper-case host
        for base, origin in (("http://192.168.1.5:8080", "http://192.168.1.5:8080"),
                             ("https://picar.local:8443", "https://PiCar.local:8443"),
                             ("https://picar.local", "https://picar.local:443")):
            with self.subTest(origin=origin):
                r = self.client.post("/api/drive", json={"speed": 0, "steer": 0}, base_url=base,
                                     headers={"Origin": origin})
                self.assertEqual(r.status_code, 200)
        r = self.client.post("/api/drive", json={}, base_url="http://192.168.1.5:8080",
                             headers={"Origin": "http://192.168.1.5:8443"})
        self.assertEqual(r.status_code, 403)

    def test_json_without_origin_works_like_the_ros_bridge(self):
        r = self.client.post("/api/mode", json={"mode": "line"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.brain.mode.name, "line")
        self.assertEqual(self.client.post("/api/voice/listen", json={}).status_code, 200)
        self.listener.listen_once.assert_called_once()

    def test_get_requests_are_not_affected(self):
        self.assertEqual(self.client.get("/api/state", headers={"Origin": "https://evil.example"}).status_code, 200)
        self.assertEqual(self.client.get("/api/scout").status_code, 200)

    def test_pin_still_enforced_with_constant_time_compare(self):
        client = create_app(self.brain, pin="1234").test_client()
        with mock.patch.object(server_mod.hmac, "compare_digest", wraps=server_mod.hmac.compare_digest) as cmp:
            self.assertEqual(client.post("/api/drive", json={}).status_code, 401)
            self.assertEqual(client.post("/api/drive", json={}, headers={"X-Pin": "12345"}).status_code, 401)
            self.assertEqual(client.post("/api/drive", json={}, headers={"X-Pin": "1234"}).status_code, 200)
            self.assertGreaterEqual(cmp.call_count, 3)
        # the JSON / origin checks apply even with the right PIN
        self.assertEqual(client.post("/api/drive", data="{}", content_type="text/plain",
                                     headers={"X-Pin": "1234"}).status_code, 415)
        self.assertEqual(client.post("/api/drive", json={}, headers={"X-Pin": "1234",
                                                                     "Origin": "https://evil.example"}).status_code, 403)
        self.assertTrue(client.get("/api/info").get_json()["pin_required"])


class EndpointFixTests(ServerFixBase):
    def test_scout_refuses_to_start_under_estop(self):
        self.brain.set_estop(True)
        r = self.client.post("/api/scout", json={"minutes": 1})
        self.assertEqual(r.status_code, 409)
        self.assertIn("emergency stop", r.get_json()["error"])
        self.assertEqual(self.scout.state, "idle")
        self.assertEqual(self.client.post("/api/scout", json={"action": "stop"}).status_code, 200)

    def test_agent_endpoints_without_hub(self):
        for method, path in (("post", "/api/agent/key"), ("post", "/api/agent/cancel"), ("post", "/api/agent/reset"),
                             ("delete", "/api/agent/memory"), ("post", "/api/agent/message")):
            with self.subTest(path=path):
                r = getattr(self.client, method)(path, json={"key": "x", "text": "hi"})
                self.assertEqual(r.status_code, 503)
                self.assertEqual(r.get_json()["error"], "agent not available")
        self.assertEqual(self.client.get("/api/agent/log").get_json()["entries"], [])

    def test_gps_input_validation(self):
        self.assertEqual(self.client.post("/api/gps", json={"lon": 13.4}).status_code, 400)
        self.assertEqual(self.client.post("/api/gps", json={"lat": 52.5}).status_code, 400)
        self.assertEqual(self.client.post("/api/gps", json={"lat": "north", "lon": 13.4}).status_code, 400)
        for raw in ('{"lat": NaN, "lon": 13.4}', '{"lat": 52.5, "lon": Infinity}',
                    '{"lat": 52.5, "lon": 13.4, "accuracy": NaN}', '{"lat": 52.5, "lon": 13.4, "accuracy": -Infinity}'):
            with self.subTest(raw=raw):
                self.assertEqual(self.client.post("/api/gps", data=raw, content_type=JSON).status_code, 400)
        self.assertIsNone(self.gps.current())
        r = self.client.post("/api/gps", json={"lat": 52.5, "lon": 13.4, "accuracy": None})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["accepted"])

    def test_mission_add_without_coordinates_is_a_bad_request(self):
        self.assertEqual(self.client.post("/api/mission", json={"action": "add"}).status_code, 400)
        self.assertEqual(self.client.post("/api/mission", data='{"action": "add", "lat": NaN, "lon": 1}',
                                          content_type=JSON).status_code, 400)

    def test_state_and_log_snapshot_the_deques(self):
        for i in range(5):
            self.brain.event(f"event {i}")
        events = self.client.get("/api/state?events_since=0").get_json()["events"]
        self.assertGreaterEqual(len(events), 5)
        last = events[-1]["id"]
        self.assertEqual(self.client.get(f"/api/state?events_since={last}").get_json()["events"], [])


class CloudSpeechTestTests(ServerFixBase):
    def test_speech_sample_uses_azure_voice_without_touching_the_setting(self):
        azure = mock.Mock()
        azure.tts.return_value = b"\0" * 4096
        self.store.update({"voice": "piper"})
        client = create_app(self.brain, azure=azure).test_client()
        with mock.patch.object(server_mod.threading, "Timer") as timer:
            r = client.post("/api/cloud/test", json={"service": "speech"})
        self.assertEqual(r.status_code, 200, r.get_json())
        timer.assert_not_called()
        self.assertEqual(self.store.s.voice, "piper")
        self.speech.say.assert_called_once()
        self.assertEqual(self.speech.say.call_args.kwargs.get("voice"), "azure")


class BatteryPointsTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store()
        self.hw = FakeHardware()
        self.mon = BatteryMonitor(self.hw, self.store)
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, FakePerception(), power=self.mon)
        for i in range(6):
            self.mon.sample(float(i), 7.7, 0)
        self.mon.history = [{"t": i, "v": 7.7, "soc": 80} for i in range(10)]
        self.client = create_app(self.brain).test_client()

    def test_points_are_clamped(self):
        for points, expected in (("-5", 1), ("0", 1), ("3", 3), ("99999", 10), ("junk", 10)):
            with self.subTest(points=points):
                r = self.client.get(f"/api/battery?points={points}")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(len(r.get_json()["history"]), expected)
        self.assertEqual(self.client.get("/api/battery?points=1").get_json()["history"][0]["t"], 9)


class GpsSearchTests(ServerFixBase):
    def test_search_endpoint_wakes_the_module_scan_and_returns_status(self):
        r = self.client.post("/api/gps/search", json={})
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual((d["ok"], d["setting"], d["fix"]), (True, "phone", False))
        self.assertTrue(self.gps._wake.is_set())

    def test_search_needs_json_like_every_post(self):
        self.assertEqual(self.client.post("/api/gps/search", data="x", content_type="text/plain").status_code, 415)


if __name__ == "__main__":
    unittest.main()
