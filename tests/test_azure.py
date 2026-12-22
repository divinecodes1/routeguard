"""Azure services, Scout and agent-team tests - all HTTP is mocked (no keys needed).

Sample payloads follow Microsoft's documented response formats for Image Analysis 4.0,
Search Geocoding 2025-01-01 and Route Directions 2025-01-01.
"""
import json
import os
import tempfile
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from picar_os import secrets
from picar_os.agent import AgentTools, Memory, OfflineAgent
from picar_os.azure import AzureError, AzureServices, resample_to_16k, route_waypoints, wav_bytes
from picar_os.brain import Brain
from picar_os.camera import Camera
from picar_os.gps import GpsService, Mission, Places, destination, haversine
from picar_os.scout import Scout
from picar_os.server import create_app
from picar_os.settings import SettingsStore
from picar_os.speech import Listener

from test_picar_os import FakeHardware, FakePerception   # noqa: E402

ANALYSIS = {
    "metadata": {"width": 640, "height": 480},
    "captionResult": {"text": "a person sitting on a couch next to a lamp", "confidence": 0.82},
    "denseCaptionsResult": {"values": [
        {"text": "a person sitting on a couch", "confidence": 0.8, "boundingBox": {"x": 0, "y": 0, "w": 640, "h": 480}},
        {"text": "a white lamp", "confidence": 0.75, "boundingBox": {"x": 10, "y": 10, "w": 50, "h": 120}},
        {"text": "a blurry thing", "confidence": 0.3, "boundingBox": {"x": 1, "y": 1, "w": 5, "h": 5}}]},
    "objectsResult": {"values": [{"boundingBox": {"x": 320, "y": 120, "w": 160, "h": 240},
                                  "tags": [{"name": "person", "confidence": 0.91}]}]},
    "readResult": {"blocks": [{"lines": [{"text": "STOP"}, {"text": "Exit"}]}]},
}
GEOCODE = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [13.4050, 52.5210]},
     "properties": {"type": "PointOfInterest", "confidence": "High",
                    "address": {"formattedAddress": "Far Park, Berlin"},
                    "geocodePoints": [{"geometry": {"type": "Point", "coordinates": [13.4051, 52.5211]},
                                       "usageTypes": ["Route"]}]}},
    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [13.4002, 52.5201]},
     "properties": {"type": "PointOfInterest", "confidence": "High",
                    "address": {"formattedAddress": "Near Park, Berlin"}, "geocodePoints": []}}]}


def route_payload(points_latlon):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "MultiPoint", "coordinates": []},
         "properties": {"type": "Waypoint"}},
        {"type": "Feature", "geometry": {"type": "MultiLineString",
                                         "coordinates": [[[lon, lat] for lat, lon in points_latlon]]},
         "properties": {"type": "RoutePath", "distanceInMeters": 120, "durationInSeconds": 95}}]}


class Resp:
    def __init__(self, status=200, payload=None, content=b"", text=""):
        self.status_code, self._payload, self.content = status, payload, content
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.ok = 200 <= status < 300

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.object(secrets, "SECRETS_PATH", Path(self.tmp.name) / "secrets.json")
        p.start()
        self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for v in secrets.ENV.values():
            os.environ.pop(v, None)
        self.store = SettingsStore(Path(self.tmp.name) / "s.json")
        self.store.update({"azure_region": "East US", "azure_vision_endpoint": "https://pi.cognitiveservices.azure.com/"})
        secrets.set_many({"azure_ai_key": "k" * 32, "azure_maps_key": "m" * 40})
        self.az = AzureServices(self.store)


# =========================================================================
class SecretsTests(Base):
    def test_merge_permissions_env(self):
        secrets.set_many({"anthropic_api_key": "sk-ant-" + "x" * 40})
        self.assertEqual(secrets.get("azure_maps_key"), "m" * 40)        # not clobbered
        self.assertEqual(secrets.SECRETS_PATH.stat().st_mode & 0o777, 0o600)
        secrets.set_many({"azure_maps_key": ""})
        self.assertIsNone(secrets.get("azure_maps_key"))
        os.environ["AZURE_MAPS_KEY"] = "envkey"
        self.assertEqual(secrets.get("azure_maps_key"), "envkey")
        self.assertEqual(secrets.source("azure_maps_key"), "env")
        self.assertTrue(secrets.status()["anthropic_api_key"])

    def test_settings_validation(self):
        self.assertEqual(self.store.s.azure_region, "eastus")
        self.store.update({"azure_vision_endpoint": "http://insecure"})
        self.assertTrue(self.store.s.azure_vision_endpoint.startswith("https://"))


class SpeechTests(Base):
    def test_tts_request_and_cache(self):
        with mock.patch.object(self.az.session, "post", return_value=Resp(content=b"RIFFdata")) as post:
            self.assertEqual(self.az.tts("Hello <there> & you"), b"RIFFdata")
            self.az.tts("Hello <there> & you")
        self.assertEqual(post.call_count, 1)                              # cached
        url, kw = post.call_args[0][0], post.call_args[1]
        self.assertEqual(url, "https://eastus.tts.speech.microsoft.com/cognitiveservices/v1")
        self.assertEqual(kw["headers"]["X-Microsoft-OutputFormat"], "riff-24khz-16bit-mono-pcm")
        self.assertIn(b"&lt;there&gt; &amp; you", kw["data"])
        self.assertIn(b"en-US-GuyNeural", kw["data"])

    def test_stt_resamples_and_parses(self):
        pcm = (np.sin(np.arange(44100) / 10) * 8000).astype(np.int16).tobytes()   # 1 s @ 44.1 kHz
        self.assertAlmostEqual(len(resample_to_16k(pcm, 44100)) / 2, 16000, delta=2)
        with wave.open(__import__("io").BytesIO(wav_bytes(resample_to_16k(pcm, 44100)))) as w:
            self.assertEqual((w.getframerate(), w.getnchannels()), (16000, 1))
        ok = Resp(payload={"RecognitionStatus": "Success", "DisplayText": "Hey car, go forward."})
        with mock.patch.object(self.az.session, "post", return_value=ok) as post:
            self.assertEqual(self.az.stt(pcm, 44100), "Hey car, go forward.")
        self.assertIn("samplerate=16000", post.call_args[1]["headers"]["Content-Type"])
        with mock.patch.object(self.az.session, "post", return_value=Resp(payload={"RecognitionStatus": "NoMatch"})):
            self.assertEqual(self.az.stt(pcm, 44100), "")

    def test_errors_are_friendly_and_tracked(self):
        with mock.patch.object(self.az.session, "post", return_value=Resp(401, {"error": {"message": "bad key"}})):
            with self.assertRaises(AzureError) as cm:
                self.az.tts("hi")
        self.assertIn("rejected", str(cm.exception))
        self.assertFalse(self.az.status()["speech"]["ok"])

    def test_not_configured(self):
        self.store.update({"azure_region": ""})
        with self.assertRaises(AzureError):
            self.az.tts("hi")


class VisionTests(Base):
    def test_analyze_parse_and_describe(self):
        with mock.patch.object(self.az.session, "post", return_value=Resp(payload=ANALYSIS)) as post:
            res = self.az.analyze(b"jpeg")
        self.assertIn("imageanalysis:analyze", post.call_args[0][0])
        self.assertEqual(post.call_args[1]["params"]["api-version"], "2024-02-01")
        self.assertEqual(res["caption"], "a person sitting on a couch next to a lamp")
        self.assertEqual(res["details"], ["a white lamp"])                  # first repeats; low-confidence dropped
        self.assertEqual(res["objects"][0]["label"], "person")
        self.assertEqual(res["objects"][0]["box"], [0.5, 0.25, 0.75, 0.75])
        self.assertEqual(res["text"], ["STOP", "Exit"])
        self.assertIn("I can read: STOP", AzureServices.describe(res))

    def test_region_without_captions_retries(self):
        calls = []

        def post(url, **kw):
            calls.append(kw["params"]["features"])
            if "caption" in kw["params"]["features"].lower():
                return Resp(400, text="The feature 'Caption' is not supported in this region")
            return Resp(payload={"metadata": {"width": 10, "height": 10},
                                 "tagsResult": {"values": [{"name": "indoor", "confidence": 0.9}]}})
        self.az._vision_t = -10
        with mock.patch.object(self.az.session, "post", side_effect=post):
            res = self.az.analyze(b"jpeg")
        self.assertEqual(len(calls), 2)
        self.assertEqual(res["tags"], ["indoor"])


class MapsTests(Base):
    def test_geocode_prefers_route_point_and_sorts_by_distance(self):
        with mock.patch.object(self.az.session, "get", return_value=Resp(payload=GEOCODE)) as get:
            res = self.az.geocode("park", near=(52.5200, 13.4000))
        self.assertEqual(get.call_args[1]["params"]["coordinates"], "13.4,52.52")     # lon,lat
        self.assertEqual(get.call_args[1]["headers"]["subscription-key"], "m" * 40)
        self.assertEqual(res[0]["name"], "Near Park")
        self.assertEqual((res[1]["lat"], res[1]["lon"]), (52.5211, 13.4051))        # Route point used

    def test_walking_route_request_and_parse(self):
        pts = [[52.5200 + i * 0.0001, 13.4] for i in range(12)]
        with mock.patch.object(self.az.session, "post", return_value=Resp(payload=route_payload(pts))) as post:
            r = self.az.walking_route((52.52, 13.4), (52.5211, 13.4))
        body = post.call_args[1]["json"]
        self.assertEqual(body["travelMode"], "walking")
        self.assertEqual(body["features"][0]["geometry"]["coordinates"], [13.4, 52.52])
        self.assertEqual(post.call_args[1]["params"]["api-version"], "2025-01-01")
        self.assertEqual(len(r["points"]), 12)
        self.assertEqual(r["distance_m"], 120)

    def test_route_waypoints_thinning(self):
        # 100 m straight north in 1 m steps, then a right turn east for 20 m
        north = [list(destination(52.5, 13.4, 0, d)) for d in range(0, 101)]
        east = [list(destination(*north[-1], 90, d)) for d in range(1, 21)]
        wps = route_waypoints(north + east, 8.0, "Cafe")
        self.assertEqual(wps[-1]["name"], "Cafe")
        self.assertTrue(10 <= len(wps) <= 18)
        gaps = [haversine(a["lat"], a["lon"], b["lat"], b["lon"]) for a, b in zip(wps, wps[1:])]
        self.assertLessEqual(max(gaps), 9.01)
        corner = north[-1]
        self.assertTrue(any(haversine(w["lat"], w["lon"], *corner) < 2.5 for w in wps))   # corner kept


# =========================================================================
class ListenerTests(Base):
    def make(self, stt_text):
        speech = SimpleNamespace(say=mock.Mock(), speaking=SimpleNamespace(is_set=lambda: False), last_spoken_end=0)
        got = []
        lst = Listener(self.store, speech, got.append, simulate=True)
        lst.azure = SimpleNamespace(speech_ready=lambda: True, stt=mock.Mock(return_value=stt_text))
        return lst, got

    def test_azure_transcribes_only_after_wake_word(self):
        lst, got = self.make("Hey car, take me to the park.")
        lst._handle_final("hey car take me to the bark", b"\x00" * 3200, 16000)
        self.assertEqual(got, ["take me to the park"])
        self.assertEqual(lst.engine, "azure")
        lst._handle_final("the cat sat on the mat", b"\x00" * 3200, 16000)    # no wake word: never uploaded
        self.assertEqual(lst.azure.stt.call_count, 1)

    def test_wake_word_spelled_differently_by_azure(self):
        lst, got = self.make("Hey Carl, explore the room.")
        lst._handle_final("hey car explore the room", b"\x00" * 3200, 16000)
        self.assertEqual(got, ["explore the room"])

    def test_misheard_wake_word_found_by_grammar(self):
        # live test 2026-11-11: Vosk's free model heard "a car how's your battery"
        lst, got = self.make("Hey car, how is your battery?")
        lst._handle_final("a car how's your battery", b"\x00" * 3200, 16000, wake_hint=True)
        self.assertEqual(got, ["how is your battery?"])

    def test_false_trigger_rejected_by_azure(self):
        lst, got = self.make("The car outside is red.")
        lst._handle_final("hey car outside is red", b"\x00" * 3200, 16000, wake_hint=True)
        self.assertEqual(got, [])

    def test_confident_local_wake_overrides_azure_mishearing(self):
        # live test 2026-11-11: Azure heard "Mummy, how is your battery?" and "Pay car."
        lst, got = self.make("Mummy, how is your battery?")
        lst._handle_final("a car how's your battery", b"\x00" * 3200, 16000, wake_hint=True, wake_conf=0.95)
        self.assertEqual(got, ["how is your battery?"])
        lst, got = self.make("Pay car.")
        lst._handle_final("hey car", b"\x00" * 3200, 16000, wake_hint=True, wake_conf=0.92)
        self.assertEqual(got, [])
        self.assertEqual(lst.state, "awake")                 # waits for the follow-up command
        lst.speech.say.assert_called_with("Yes?")

    def test_offline_loose_strip_without_azure(self):
        lst, got = self.make("")
        lst.azure = None
        lst._handle_final("a car what do you see", b"", 16000, wake_hint=True)
        self.assertEqual(got, ["what do you see"])

    def test_push_to_talk_is_the_default(self):
        # user feedback 2026-11-11: don't take input on its own - wait until I press Talk
        from picar_os.settings import Settings
        self.assertFalse(Settings().wake_word)
        lst, got = self.make("")
        lst._running = True
        self.assertFalse(lst.listen_once())          # voice master switch is off by default too
        self.store.update({"wake_word": False, "voice_enabled": True})
        self.assertTrue(lst.listen_once())
        self.assertTrue(lst._ptt.is_set())

    def test_falls_back_to_vosk_text(self):
        lst, got = self.make("")
        lst.azure.stt.side_effect = AzureError("speech: network error")
        lst._handle_final("hey car stop", b"\x00" * 3200, 16000)
        self.assertEqual(got, ["stop"])


# =========================================================================
class FakeCamera(Camera):
    def __init__(self):
        super().__init__(simulate=True)
        self._frame = np.zeros((480, 640, 3), np.uint8)

    def jpeg_for_ai(self, width=512, quality=75):
        return b"jpeg"


class FakeAzure:
    def __init__(self):
        self.captions = ["a chair in a room", "a chair in a room", "a dog on a rug"]
        self.geocode = mock.Mock(return_value=[{"name": "Near Park", "address": "Near Park, Berlin",
                                                "lat": 52.5205, "lon": 13.4, "distance_m": 55}])
        self.walking_route = mock.Mock(return_value={"points": [[52.52, 13.4], [52.5203, 13.4], [52.5205, 13.4]],
                                                     "distance_m": 56, "duration_s": 45})

    def vision_ready(self):
        return True

    def maps_ready(self):
        return True

    def speech_ready(self):
        return False

    def analyze(self, jpeg):
        cap = self.captions.pop(0) if self.captions else "a chair in a room"
        return {"caption": cap, "objects": [], "text": ["EXIT"], "details": [], "tags": []}

    describe = staticmethod(AzureServices.describe)


class AgentTeamTests(Base):
    def setUp(self):
        super().setUp()
        self.store.update({"gps_source": "phone", "scout_interval": 5})
        self.hw = FakeHardware()
        self.gps = GpsService(self.store)
        self.gps.update_from_phone(52.52, 13.4, 4.0)
        self.mission = Mission()
        self.places = Places(Path(self.tmp.name) / "p.json")
        self.cam = FakeCamera()
        self.brain = Brain(self.hw, self.cam, self.store, FakePerception(), self.gps, self.mission, mock.Mock())
        self.brain.tick(time.monotonic())
        self.azure = FakeAzure()
        self.scout = Scout(self.brain, self.cam, FakePerception(), self.azure, mock.Mock(), self.store, self.gps)
        self.tools = AgentTools(self.brain, self.cam, FakePerception(), self.gps, self.places, self.mission,
                                mock.Mock(), self.store, Memory(Path(self.tmp.name) / "m.json"),
                                azure=self.azure, scout=self.scout)
        self.offline = OfflineAgent(self.tools)
        save = mock.patch("picar_os.scout.system.save_photo", return_value="photo.jpg")
        save.start()
        self.addCleanup(save.stop)

    def say(self, text):
        return self.offline.respond(text, lambda *a: None)

    def test_scout_observes_novelty_and_reports(self):
        self.scout.state, self.scout.started, self.scout.until = "exploring", time.monotonic(), time.monotonic() + 60
        first = self.scout.observe()
        second = self.scout.observe()                 # same scene: nothing new, no photo
        third = self.scout.observe()                  # a dog appears
        self.assertEqual(first["photo"], "photo.jpg")
        self.assertIsNone(second["photo"])
        self.assertEqual(third["photo"], "photo.jpg")
        self.assertIn("dog", third["new"])
        self.assertIn("lat", first)
        self.scout._finish("time up")
        self.assertIn("3 observations", self.scout.report)
        self.assertIn("a dog on a rug", self.scout.report)

    def test_scout_start_and_interrupt(self):
        msg = self.scout.start(1)
        self.assertIn("1 minutes", msg)
        self.assertEqual(self.brain.mode.name, "avoid")
        self.brain.set_estop(True)                   # E-stop -> manual -> scout ends itself
        for _ in range(30):
            if self.scout.state == "done":
                break
            time.sleep(0.05)
        self.assertEqual(self.scout.state, "done")
        self.assertIn("interrupted", self.scout.report)

    def test_route_to_builds_mission(self):
        content, err = self.tools.run("route_to", {"destination": "park"})
        self.assertFalse(err, content)
        self.assertEqual(self.brain.mode.name, "navigate")
        self.assertEqual(self.mission.waypoints[-1]["name"], "Near Park")
        self.azure.walking_route.assert_called_once()
        far = [{"name": "Far", "address": "", "lat": 53.5, "lon": 13.4, "distance_m": 100000}]
        self.azure.geocode.return_value = far
        content, err = self.tools.run("route_to", {"destination": "somewhere far"})
        self.assertTrue(err)
        self.assertIn("too far", content)

    def test_offline_commands_use_the_agents(self):
        self.assertIn("EXIT", self.say("read the sign"))
        self.assertIn("chair", self.say("what do you see?"))
        self.assertIn("Near Park", self.say("find the nearest park"))
        self.assertIn("Navigating", self.say("take me to the park"))
        self.brain.set_mode("manual")
        self.assertIn("Scout", self.say("explore and report for 2 minutes"))
        self.scout.stop("test over")


class CloudApiTests(Base):
    def setUp(self):
        super().setUp()
        self.brain = Brain(FakeHardware(), FakeCamera(), self.store, FakePerception())
        self.brain.tick(time.monotonic())
        self.client = create_app(self.brain, azure=self.az,
                                 scout=Scout(self.brain, self.brain.cam, None, self.az, None, self.store)).test_client()

    def test_cloud_config_never_returns_keys(self):
        r = self.client.post("/api/cloud", json={"azure_region": "westeurope", "azure_maps_key": "n" * 40}).get_json()
        self.assertEqual(r["settings"]["azure_region"], "westeurope")
        self.assertTrue(r["keys"]["azure_maps_key"])
        self.assertNotIn("n" * 40, json.dumps(r))
        self.assertEqual(secrets.get("azure_maps_key"), "n" * 40)
        self.assertEqual(self.client.post("/api/cloud", json={"azure_ai_key": "short"}).status_code, 400)

    def test_cloud_test_reports_azure_errors(self):
        with mock.patch.object(self.az.session, "get", return_value=Resp(401, {"error": {"message": "nope"}})):
            r = self.client.post("/api/cloud/test", json={"service": "maps"})
        self.assertEqual(r.status_code, 502)
        self.assertIn("rejected", r.get_json()["error"])

    def test_agents_overview(self):
        agents = self.client.get("/api/agents").get_json()["agents"]
        ids = [a["id"] for a in agents]
        self.assertEqual(ids, ["driver", "perception", "navigator", "voice", "safety", "energy", "scout"])
        self.assertIn("Azure Vision", agents[1]["engine"])
        self.assertIn("Azure Maps", agents[2]["engine"])


if __name__ == "__main__":
    unittest.main()
