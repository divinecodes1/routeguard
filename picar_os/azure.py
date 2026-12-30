"""Azure AI services for PiCar OS (works on an Azure for Students subscription).

  Speech   neural text-to-speech and speech-to-text (REST, short audio)
  Vision   Image Analysis 4.0: caption, dense captions, objects, OCR
           (deprecated by Microsoft, retiring 2028-09-25; captions need a supported region,
           e.g. East US, West US, West/North Europe, France Central, Southeast/East Asia, Korea Central)
  Maps     geocoding (Search 2025-01-01) and walking routes (Route Directions 2025-01-01)

Configuration: settings.azure_region / azure_vision_endpoint / azure_voice, and keys in
data/secrets.json (azure_ai_key, optional azure_vision_key, azure_maps_key). One
"Azure AI services" multi-service resource gives one key for Speech and Vision.
Every call has a short timeout and raises AzureError with a human-readable message;
callers always have an on-device fallback.
"""
from __future__ import annotations

import io
import logging
import math
import threading
import time
import wave
from html import escape

import numpy as np
import requests

from . import __version__, secrets
from .gps import haversine

log = logging.getLogger(__name__)
UA = f"PiCarOS/{__version__}"
MAPS = "https://atlas.microsoft.com"
VOICES = ["en-US-GuyNeural", "en-US-JennyNeural", "en-US-AriaNeural", "en-US-DavisNeural",
          "en-US-AndrewMultilingualNeural", "en-US-AvaMultilingualNeural", "en-GB-RyanNeural",
          "en-IN-PrabhatNeural", "en-IN-NeerjaNeural"]


RETRY_STATUS = (429, 500, 502, 503, 504)   # transient: retried once after a short wait
MAX_RETRY_WAIT_S = 3.0


class AzureError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(msg)
        self.status = status
        self.retry_after = retry_after


def _check(resp: requests.Response, service: str) -> None:
    if resp.ok:
        return
    hint = {401: "the key was rejected (wrong key, or key and region don't match)",
            403: "access denied for this key or subscription",
            404: "endpoint not found - check the region / endpoint URL",
            429: "rate limit or free-tier quota reached - try again later"}.get(resp.status_code, "")
    detail = ""
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        detail = str(err.get("message", "")) if isinstance(err, dict) else str(body)[:160]
    except ValueError:
        detail = resp.text[:160]
    retry_after = None
    try:
        retry_after = float((getattr(resp, "headers", None) or {}).get("retry-after", ""))
    except (TypeError, ValueError):
        pass
    raise AzureError(f"{service}: HTTP {resp.status_code} {hint} {detail[:200]}".strip(),
                     resp.status_code, retry_after)


def resample_to_16k(pcm: bytes, rate: int) -> bytes:
    """int16 mono PCM at `rate` -> 16 kHz (box low-pass + linear interpolation)."""
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if rate == 16000 or x.size == 0:
        return pcm
    k = max(1, int(round(rate / 16000)))
    if k > 1:   # crude anti-alias filter
        x = np.convolve(x, np.ones(k) / k, mode="same")
    n = int(x.size * 16000 / rate)
    y = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x)
    return np.clip(y, -32768, 32767).astype(np.int16).tobytes()


def wav_bytes(pcm16k: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm16k)
    return buf.getvalue()


class AzureServices:
    def __init__(self, store, timeout: float = 8.0) -> None:
        self.store = store
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = UA
        self.health: dict[str, dict] = {s: {"ok": None, "error": None, "t": None, "calls": 0}
                                        for s in ("speech", "vision", "maps")}
        self._tts_cache: dict[tuple[str, str], bytes] = {}
        self._vision_t = 0.0
        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()   # TTS cache: speech thread and API threads

    # ------------------------------------------------------------- config
    @property
    def region(self) -> str:
        return (self.store.s.azure_region or "").strip().lower().replace(" ", "")

    def speech_ready(self) -> bool:
        return bool(self.region and secrets.get("azure_ai_key"))

    def vision_ready(self) -> bool:
        return bool(self.store.s.azure_vision_endpoint and
                    (secrets.get("azure_vision_key") or secrets.get("azure_ai_key")))

    def maps_ready(self) -> bool:
        return bool(secrets.get("azure_maps_key"))

    def status(self) -> dict:
        return {
            "speech": {"configured": self.speech_ready(), "region": self.region, **self.health["speech"]},
            "vision": {"configured": self.vision_ready(), "endpoint": self.store.s.azure_vision_endpoint,
                       **self.health["vision"]},
            "maps": {"configured": self.maps_ready(), **self.health["maps"]},
            "keys": {k: v for k, v in secrets.status().items() if k.startswith("azure")},
        }

    def _record(self, service: str, ok: bool, error: str | None = None) -> None:
        h = self.health[service]
        h["ok"], h["error"], h["t"] = ok, error, time.time()
        h["calls"] += 1

    def _call(self, service: str, fn):
        for attempt in (1, 2):
            try:
                out = fn()
                self._record(service, True)
                return out
            except AzureError as exc:
                if attempt == 1 and exc.status in RETRY_STATUS:
                    ra = exc.retry_after
                    time.sleep(max(0.0, min(MAX_RETRY_WAIT_S, ra)) if ra is not None and ra == ra else 1.0)
                    continue
                self._record(service, False, str(exc))
                raise
            except requests.ConnectionError as exc:
                if attempt == 1 and not isinstance(exc, requests.Timeout):
                    time.sleep(0.5)        # dropped connection (Wi-Fi roam, stale keep-alive): try once more
                    continue
                msg = f"{service}: network error ({exc.__class__.__name__}) - is the Pi online?"
                self._record(service, False, msg)
                raise AzureError(msg) from exc
            except requests.RequestException as exc:
                msg = f"{service}: network error ({exc.__class__.__name__}) - is the Pi online?"
                self._record(service, False, msg)
                raise AzureError(msg) from exc
            except ValueError as exc:      # 200 with a body that isn't JSON
                msg = f"{service}: unreadable response from Azure"
                self._record(service, False, msg)
                raise AzureError(msg) from exc

    # ------------------------------------------------------------- speech
    def tts(self, text: str, voice: str | None = None) -> bytes:
        """Text -> 24 kHz 16-bit mono WAV bytes."""
        if not self.speech_ready():
            raise AzureError("speech: set the Azure region and AI services key first")
        voice = voice or self.store.s.azure_voice
        key = (voice, text)
        with self._cache_lock:
            cached = self._tts_cache.get(key)
        if cached is not None:
            return cached
        lang = "-".join(voice.split("-")[:2])
        ssml = (f"<speak version='1.0' xml:lang='{escape(lang, quote=True)}'><voice name='{escape(voice, quote=True)}'>"
                f"{escape(text)}</voice></speak>")

        def go():
            r = self.session.post(
                f"https://{self.region}.tts.speech.microsoft.com/cognitiveservices/v1",
                headers={"Ocp-Apim-Subscription-Key": secrets.get("azure_ai_key"),
                         "Content-Type": "application/ssml+xml",
                         "X-Microsoft-OutputFormat": "riff-24khz-16bit-mono-pcm"},
                data=ssml.encode("utf-8"), timeout=self.timeout)
            _check(r, "speech")
            return r.content
        wav = self._call("speech", go)
        if len(text) < 120:
            with self._cache_lock:
                if len(self._tts_cache) > 60:
                    self._tts_cache.pop(next(iter(self._tts_cache)))
                self._tts_cache[key] = wav
        return wav

    def stt(self, pcm: bytes, rate: int, language: str = "en-US") -> str:
        """int16 mono PCM -> recognised text ('' if nothing was understood)."""
        if not self.speech_ready():
            raise AzureError("speech: set the Azure region and AI services key first")
        audio = wav_bytes(resample_to_16k(pcm, rate))

        def go():
            r = self.session.post(
                f"https://{self.region}.stt.speech.microsoft.com/speech/recognition/conversation/"
                f"cognitiveservices/v1?language={language}&format=simple",
                headers={"Ocp-Apim-Subscription-Key": secrets.get("azure_ai_key"),
                         "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
                         "Accept": "application/json"},
                data=audio, timeout=self.timeout)
            _check(r, "speech")
            body = r.json()
            return body.get("DisplayText", "") if body.get("RecognitionStatus") == "Success" else ""
        return self._call("speech", go)

    # ------------------------------------------------------------- vision
    def analyze(self, jpeg: bytes, features: str = "caption,denseCaptions,objects,read") -> dict:
        """Image Analysis 4.0 -> {caption, details[], objects[], text[]}."""
        if not self.vision_ready():
            raise AzureError("vision: set the Vision endpoint and key first")
        with self._lock:                      # protect the free tier: max one call per 2 s
            wait = 2.0 - (time.monotonic() - self._vision_t)
            if wait > 0:
                time.sleep(wait)
            self._vision_t = time.monotonic()
        endpoint = self.store.s.azure_vision_endpoint.rstrip("/")
        key = secrets.get("azure_vision_key") or secrets.get("azure_ai_key")

        def go(feats):
            r = self.session.post(
                f"{endpoint}/computervision/imageanalysis:analyze",
                params={"api-version": "2024-02-01", "features": feats, "language": "en",
                        "gender-neutral-caption": "true"},
                headers={"Ocp-Apim-Subscription-Key": key, "Content-Type": "application/octet-stream"},
                data=jpeg, timeout=self.timeout)
            if r.status_code == 400 and "caption" in feats.lower() and "region" in r.text.lower():
                # this region has no captions: retry with what it supports
                return go("objects,read,tags")
            _check(r, "vision")
            return r.json()
        data = self._call("vision", lambda: go(features))
        return self.parse_analysis(data)

    @staticmethod
    def parse_analysis(data: dict) -> dict:
        w = (data.get("metadata") or {}).get("width") or 1
        h = (data.get("metadata") or {}).get("height") or 1
        cap = (data.get("captionResult") or {})
        caption_text = ((data.get("captionResult") or {}).get("text") or "").strip().lower()
        dense, seen = [], {caption_text}
        for d in (data.get("denseCaptionsResult") or {}).get("values", [])[1:]:   # [0] is the whole image
            t = d.get("text", "").strip()
            if d.get("confidence", 0) > 0.6 and t.lower() not in seen:
                seen.add(t.lower())
                dense.append(t)
        dense = dense[:5]
        objects = []
        for o in (data.get("objectsResult") or {}).get("values", []):
            tag = max(o.get("tags", []), key=lambda t: t.get("confidence", 0), default=None)
            if tag and tag.get("confidence", 0) > 0.5:
                b = o.get("boundingBox", {})
                objects.append({"label": tag["name"], "score": round(tag["confidence"], 2),
                                "box": [round(b.get("x", 0) / w, 3), round(b.get("y", 0) / h, 3),
                                        round((b.get("x", 0) + b.get("w", 0)) / w, 3),
                                        round((b.get("y", 0) + b.get("h", 0)) / h, 3)]})
        text = [line["text"] for block in (data.get("readResult") or {}).get("blocks", [])
                for line in block.get("lines", [])]
        tags = [t["name"] for t in (data.get("tagsResult") or {}).get("values", []) if t.get("confidence", 0) > 0.7]
        return {"caption": cap.get("text"), "caption_confidence": cap.get("confidence"),
                "details": dense, "objects": objects, "text": text[:10], "tags": tags[:10]}

    @staticmethod
    def describe(result: dict) -> str:
        parts = []
        if result.get("caption"):
            parts.append(result["caption"].rstrip(".").capitalize())
        if result.get("details"):
            parts.append("I also notice " + ", ".join(result["details"][:3]))
        elif result.get("objects"):
            parts.append("Objects: " + ", ".join(o["label"] for o in result["objects"][:5]))
        elif result.get("tags") and not result.get("caption"):
            parts.append("It looks like: " + ", ".join(result["tags"][:5]))
        if result.get("text"):
            parts.append("I can read: " + "; ".join(result["text"][:3]))
        return ". ".join(parts) + "." if parts else "I can't make out anything specific."

    # ------------------------------------------------------------- maps
    def geocode(self, query: str, near: tuple[float, float] | None = None, top: int = 5) -> list[dict]:
        """Free text -> [{name, address, lat, lon, distance_m, type}] (nearest first if `near`)."""
        if not self.maps_ready():
            raise AzureError("maps: add your Azure Maps key first")
        params = {"api-version": "2025-01-01", "query": query, "top": top}
        if near:
            params["coordinates"] = f"{near[1]},{near[0]}"        # lon,lat

        def go():
            r = self.session.get(f"{MAPS}/geocode", params=params,
                                 headers={"subscription-key": secrets.get("azure_maps_key")}, timeout=self.timeout)
            _check(r, "maps")
            return r.json()
        data = self._call("maps", go)
        out = []
        for f in (data.get("features") or []) if isinstance(data, dict) else []:
            try:
                lon, lat = (float(v) for v in f["geometry"]["coordinates"][:2])
                # prefer the "Route" geocode point (e.g. a park entrance) when given
                for gp in f.get("properties", {}).get("geocodePoints", []):
                    if "Route" in gp.get("usageTypes", []):
                        lon, lat = (float(v) for v in gp["geometry"]["coordinates"][:2])
                        break
            except (KeyError, TypeError, ValueError, AttributeError):
                continue                   # one malformed result must not hide the others
            if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            props = f.get("properties") or {}
            addr = (props.get("address") or {}).get("formattedAddress") or query
            item = {"name": addr.split(",")[0], "address": addr, "lat": lat, "lon": lon,
                    "type": props.get("type"), "confidence": props.get("confidence")}
            if near:
                item["distance_m"] = round(haversine(near[0], near[1], lat, lon))
            out.append(item)
        if near:
            out.sort(key=lambda i: i["distance_m"])
        return out

    def walking_route(self, start: tuple[float, float], end: tuple[float, float]) -> dict:
        """Pedestrian route -> {points: [[lat, lon], ...], distance_m, duration_s}."""
        if not self.maps_ready():
            raise AzureError("maps: add your Azure Maps key first")
        body = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [start[1], start[0]]},
             "properties": {"pointIndex": 0, "pointType": "waypoint"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [end[1], end[0]]},
             "properties": {"pointIndex": 1, "pointType": "waypoint"}}],
            "travelMode": "walking", "routeOutputOptions": ["routePath"]}

        def go():
            r = self.session.post(f"{MAPS}/route/directions", params={"api-version": "2025-01-01"},
                                  headers={"subscription-key": secrets.get("azure_maps_key"),
                                           "Content-Type": "application/geo+json"},
                                  json=body, timeout=self.timeout)
            _check(r, "maps")
            return r.json()
        return self.parse_route(self._call("maps", go))

    @staticmethod
    def parse_route(data: dict) -> dict:
        for f in (data.get("features") or []) if isinstance(data, dict) else []:
            if not isinstance(f, dict):
                continue
            props = f.get("properties") or {}
            geom = f.get("geometry") or {}
            if props.get("type") == "RoutePath" and geom.get("type") in ("MultiLineString", "LineString"):
                lines = geom.get("coordinates") or []
                lines = lines if geom["type"] == "MultiLineString" else [lines]
                pts = []
                for line in lines:
                    for c in line if isinstance(line, list) else []:
                        try:
                            lat, lon = float(c[1]), float(c[0])
                        except (TypeError, ValueError, IndexError, KeyError):
                            continue
                        if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                            pts.append([lat, lon])
                if not pts:
                    continue
                return {"points": pts, "distance_m": props.get("distanceInMeters"),
                        "duration_s": props.get("durationInSeconds")}
        raise AzureError("maps: no walking route found between these points")


def route_waypoints(points: list[list[float]], spacing_m: float = 8.0, name: str = "Destination") -> list[dict]:
    """Thin a dense route polyline into mission waypoints about `spacing_m` apart,
    always keeping corners (heading change > 30 deg) and the final point."""
    if not points:
        return []
    out = [points[0]]
    for i in range(1, len(points) - 1):
        prev, cur, nxt = out[-1], points[i], points[i + 1]
        if haversine(prev[0], prev[1], cur[0], cur[1]) >= spacing_m:
            out.append(cur)
            continue
        a1 = math.atan2(cur[1] - prev[1], cur[0] - prev[0])
        a2 = math.atan2(nxt[1] - cur[1], nxt[0] - cur[0])
        turn = abs((math.degrees(a2 - a1) + 180) % 360 - 180)
        if turn > 30 and haversine(prev[0], prev[1], cur[0], cur[1]) >= 2.0:
            out.append(cur)
    if haversine(out[-1][0], out[-1][1], points[-1][0], points[-1][1]) > 0.5:
        out.append(points[-1])
    pts = out[1:] if len(out) > 1 else out          # the first point is where we already are
    wps = [{"lat": p[0], "lon": p[1], "name": f"{name} ({i + 1}/{len(pts)})"} for i, p in enumerate(pts)]
    wps[-1]["name"] = name
    return wps
