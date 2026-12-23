"""Flask web server: serves the mobile UI and the JSON/MJPEG API.

Two listeners:
  http://<pi>:8080    works everywhere
  https://<pi>:8443   self-signed; phones need a secure page for the
                      microphone, GPS and compass (accept the warning once)
"""
from __future__ import annotations

import argparse
import hmac
import io
import ipaddress
import logging
import math
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import cv2
from flask import Flask, Response, abort, jsonify, make_response, request, send_from_directory

from . import __version__, system
from . import secrets
from .agent import MODEL, AgentHub, AgentTools, Memory
from .azure import VOICES, AzureError, AzureServices, route_waypoints
from .battery import BatteryMonitor
from .brain import Brain
from .failsafe import LoopWatchdog, reset_motor_controller
from .camera import FRONT_SENSOR, REAR_SENSOR, Camera, select_ai_model
from .floorcal import KINDS as FLOOR_KINDS, CalibrationError, FloorCalibration
from .gps import GpsService, Mission, Places
from .hardware import Hardware
from .perception import Perception
from .routeguard.cloud_client import TOKEN_SECRET as RG_TOKEN_SECRET
from .routeguard.mode import DEFAULT_LINE_REF, CameraDetections, RouteGuard
from .teleop_recorder import TeleopRecorder, list_episodes
from .settings import DATA_DIR, SettingsStore
from .speech import Listener, Speech
from .scout import Scout
from .vla import VLAPilot
from .vision import COLOR_RANGES

log = logging.getLogger("picar_os")
WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")
DEFAULT_PORTS = {"http": 80, "https": 443}
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
TLS_DIR = DATA_DIR / "tls"
GRAY_READS = 12           # floor sensor reads per calibration sample...
GRAY_READ_GAP = 0.04      # ...spread over ~0.5 s, so a car still being moved is caught
MAX_BODY = 1 << 20        # 1 MiB: far above any real request, stops memory-exhaustion bodies
SERVOS = ("steer", "pan", "tilt")
PIN_MAX_TRIES = 5         # different wrong PINs from one client address...
PIN_LOCKOUT_S = 60.0      # ...lock it out this long (a 4-digit PIN would otherwise fall in minutes)
PIN_TRIES_WINDOW_S = 600.0
# Host names no public DNS can hand out, so a DNS-rebinding page can never use them (see check_host)
# .fritz.box: names a FRITZ!Box router answers itself for its LAN (raspberrypi.fritz.box) instead of asking
# public DNS. (.box is a public TLD: a browser using its own DNS-over-HTTPS bypasses the router - small
# residual risk, accepted because this is the name the owner's router hands out.)
LOCAL_SUFFIXES = (".local", ".lan", ".home", ".home.arpa", ".internal", ".localdomain", ".localhost",
                  ".fritz.box")


def allowed_hosts_from_env() -> tuple[str, ...]:
    """PICAR_OS_ALLOWED_HOSTS: extra host names (comma-separated) the app is opened by, or *."""
    return tuple(h.strip().lower().rstrip(".") for h in os.environ.get("PICAR_OS_ALLOWED_HOSTS", "").split(",")
                 if h.strip())


def host_allowed(host: str, extra: tuple[str, ...] = ()) -> bool:
    """True for IP addresses, single-label names (localhost, raspberrypi), local-only suffixes
    (.local mDNS, .lan, .home.arpa ...) and the names in `extra`."""
    if "*" in extra:
        return True
    try:
        name = urlsplit("//" + host).hostname
    except ValueError:
        return False
    if not name:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    name = name.rstrip(".")
    return "." not in name or name.endswith(LOCAL_SUFFIXES) or name in extra


def create_app(brain: Brain, pin: str | None = None, hub: AgentHub | None = None,
               places: Places | None = None, listener: Listener | None = None,
               https_port: int | None = None, azure: AzureServices | None = None,
               scout: Scout | None = None, rear: Camera | None = None,
               vla: VLAPilot | None = None, routeguard: RouteGuard | None = None,
               allowed_hosts: tuple[str, ...] = ()) -> Flask:
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY
    hw, cam, store = brain.hw, brain.cam, brain.store
    gps, mission, perception, speech = brain.gps, brain.mission, brain.perception, brain.speech
    floor_cal, floor_lock = FloorCalibration(), threading.Lock()
    pin_tries: dict[str, dict] = {}         # client address -> {"tried": {wrong PINs}, "first": t, "until": t}
    pin_lock = threading.Lock()

    def body() -> dict:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    def finite(value, name: str) -> float:
        """A required finite number from the request body (ValueError -> 400 otherwise)."""
        if value is None or isinstance(value, bool):
            raise ValueError(f"{name} is required")
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None
        if not math.isfinite(num):
            raise ValueError(f"{name} must be a finite number")
        return num

    def number(value, name: str, default: float) -> float:
        """An optional finite number: missing/null gives `default`, anything else must be finite.
        Python's JSON parser accepts NaN/Infinity, and NaN slips through min/max clamps
        (max(-1, min(1, nan)) == 1.0 - full speed), so they never reach the control code."""
        return default if value is None else finite(value, name)

    def opt_number(value, name: str) -> float | None:
        return None if value is None else finite(value, name)

    def integer(value, name: str, default: int) -> int:
        num = number(value, name, default)
        if num != int(num):
            raise ValueError(f"{name} must be a whole number")
        return int(num)

    def flag(value, default: bool) -> bool:
        """JSON booleans, 0/1 and "true"/"false" strings; anything unrecognised is `default`
        (bool("false") would be True)."""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and math.isfinite(value):
            return value != 0
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("1", "true", "yes", "on"):
                return True
            if v in ("0", "false", "no", "off"):
                return False
        return default

    def opt_str(value) -> str | None:
        return None if value is None or value == "" else str(value)

    def same_origin(origin: str) -> bool:
        """True if the browser's Origin header names this very server (scheme://host[:port])."""
        try:
            src, dst = urlsplit(origin), urlsplit("//" + request.host)
            if src.scheme not in DEFAULT_PORTS or not src.hostname:
                return False                # "null" (sandboxed iframe, file://) and junk
            default = DEFAULT_PORTS[src.scheme]
            return (src.hostname == dst.hostname            # urlsplit lower-cases host names
                    and (src.port or default) == (dst.port or default))
        except ValueError:                  # malformed port
            return False

    @app.before_request
    def check_host():
        """DNS rebinding: a web page on evil.example can re-point its own name at the car's IP and
        then pass the same-origin checks below (Origin and Host both say evil.example). Only names
        no public DNS can hand out are served; others are added with PICAR_OS_ALLOWED_HOSTS."""
        if host_allowed(request.host, allowed_hosts):
            return None
        msg = f"unknown host name {request.host!r}: add it to PICAR_OS_ALLOWED_HOSTS or use the IP address"
        return (jsonify(error=msg), 403) if request.path.startswith("/api/") else (msg, 403)

    @app.before_request
    def check_body_size():
        """Werkzeug 2.2 (Debian bookworm) applies MAX_CONTENT_LENGTH to form posts only, not to
        get_json(): enforce it here for every request, chunked uploads included."""
        length = request.content_length
        if length is not None and length > MAX_BODY:
            return jsonify(error="request body too large"), 413
        env = request.environ
        if length is None and env.get("wsgi.input_terminated"):      # chunked: no length up front
            buf, raw = io.BytesIO(), env["wsgi.input"]
            while buf.tell() <= MAX_BODY:
                chunk = raw.read(min(65536, MAX_BODY + 1 - buf.tell()))
                if not chunk:
                    break
                buf.write(chunk)
            if buf.tell() > MAX_BODY:
                return jsonify(error="request body too large"), 413
            # hand the body on as an ordinary sized one (request.stream is not read yet)
            env["wsgi.input"], env["CONTENT_LENGTH"] = io.BytesIO(buf.getvalue()), str(buf.tell())
            env.pop("wsgi.input_terminated", None)
        return None

    def pin_ok() -> tuple | None:
        """None when the X-Pin header is right, else the error response. Five different wrong PINs
        from one address lock it out for a minute (a repeated stale PIN is not a guess)."""
        given, ip, now = request.headers.get("X-Pin", ""), request.remote_addr or "?", time.monotonic()
        with pin_lock:
            entry = pin_tries.get(ip)
            if entry and now < entry["until"]:
                wait = int(entry["until"] - now) + 1
                return jsonify(error=f"Too many wrong PINs - try again in {wait} s"), 429, {"Retry-After": str(wait)}
        if hmac.compare_digest(given.encode(), pin.encode()):
            with pin_lock:
                pin_tries.pop(ip, None)
            return None
        if not given:                       # the app asks for the PIN on this answer
            return jsonify(error="PIN required"), 401
        locked = False
        with pin_lock:
            for k in [k for k, e in pin_tries.items() if now >= e["until"] and now - e["first"] > PIN_TRIES_WINDOW_S]:
                del pin_tries[k]            # forget old, unlocked entries: the dict stays small
            entry = pin_tries.setdefault(ip, {"tried": set(), "first": now, "until": 0.0})
            entry["tried"].add(given[:64])
            if len(entry["tried"]) >= PIN_MAX_TRIES:
                entry.update(tried=set(), first=now, until=now + PIN_LOCKOUT_S)
                locked = True
        if locked:
            log.warning("%d wrong PINs from %s: locked out for %.0f s", PIN_MAX_TRIES, ip, PIN_LOCKOUT_S)
            brain.event(f"{PIN_MAX_TRIES} wrong PINs from {ip} - locked out for {PIN_LOCKOUT_S:.0f} s", "warn")
        return jsonify(error="wrong PIN"), 401

    @app.before_request
    def check_request():
        """Guard every state-changing API call against cross-site requests (CSRF).

        A web page the phone happens to visit can send "simple" cross-site POSTs
        (text/plain, form data or no body) without a CORS preflight. Requiring
        application/json forces a preflight, which this server never approves, and
        a foreign Origin header is refused outright. Clients that are not browsers
        (the ROS bridge: python-requests with json=...) send JSON and no Origin.
        The optional PIN (PICAR_OS_PIN) is checked on top of that."""
        if request.method not in WRITE_METHODS or not request.path.startswith("/api/"):
            return None
        origin = request.headers.get("Origin")
        if origin is not None and not same_origin(origin):
            return jsonify(error="cross-site request refused"), 403
        if not request.is_json:
            return jsonify(error="send a JSON body with Content-Type: application/json"), 415
        if pin:
            # Stopping is always safe: anyone at the car's app can E-stop without the PIN
            # (releasing it still needs the PIN). Garbage "on" reads as stop, like api_estop.
            if request.path == "/api/estop" and request.method == "POST" and flag(body().get("on"), True):
                return None
            return pin_ok()
        return None

    @app.after_request
    def security_headers(resp):
        # the UI has drive, E-stop and power buttons: no framing (clickjacking), no MIME sniffing
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        if request.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.errorhandler(413)
    def too_large(_exc):
        return jsonify(error="request body too large"), 413

    @app.errorhandler(ValueError)
    def bad_value(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(RuntimeError)
    def conflict(exc):
        return jsonify(error=str(exc)), 409

    @app.errorhandler(AzureError)
    def azure_error(exc):
        return jsonify(error=str(exc)), 502

    # ------------------------------------------------------------- pages
    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    def camera_arg() -> Camera:
        """?cam=front (default) or ?cam=rear"""
        which = request.args.get("cam", "front")
        if which == "front":
            return cam
        if which == "rear" and rear is not None:
            return rear
        abort(404)

    @app.get("/stream.mjpg")
    def stream():
        return Response(camera_arg().mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.get("/snapshot.jpg")
    def snapshot():
        return Response(camera_arg().latest_jpeg(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------- state
    @app.get("/api/info")
    def api_info():
        return jsonify(
            version=__version__,
            simulated=hw.simulated,
            pin_required=bool(pin),
            https_port=https_port,
            ips=system.ip_addresses(),
            colors=list(COLOR_RANGES),
            modes=[{"name": m.name, "label": m.label, "description": m.description, "icon": m.icon}
                   for m in brain.modes.values() if not m.hidden],
            features={"detector": bool(perception and perception.detector_ok),
                      "agent": hub is not None, "voice": listener is not None, "gps": gps is not None,
                      "rear_camera": rear is not None, "vla": vla is not None,
                      "routeguard": routeguard is not None},
        )

    @app.get("/api/state")
    def api_state():
        since = request.args.get("events_since", type=int, default=0)
        cam_st = cam.status()
        return jsonify(
            **brain.telemetry,
            # health fields too: the app shows "stalled - reconnecting" from them
            camera={k: cam_st.get(k) for k in ("available", "fps", "error", "frame_age", "stale", "stalled",
                                               "stalls", "ai")},
            rear_camera=rear.status() if rear else None,
            perception=perception.snapshot() if perception else None,
            gps=gps.status() if gps else None,
            mission=mission.to_dict() if mission else None,
            agent=hub.status() if hub else None,
            vla=vla.status(full=False) if vla else None,
            voice=listener.status() if listener else None,
            speaking=bool(speech and speech.speaking.is_set()),
            events=[e for e in list(brain.events) if e["id"] > since],   # snapshot: the brain thread appends
            simulated=hw.simulated,
            app_started=brain.started,      # event/agent ids restart with the app: the UI resyncs on change
            version=__version__,
        )

    @app.get("/api/system")
    def api_system():
        return jsonify(**system.info(), loop_hz=brain.loop_hz,
                       perception_hz=perception.hz if perception else None,
                       app_uptime_s=int(time.time() - brain.started))

    # ------------------------------------------------------------- control
    @app.post("/api/drive")
    def api_drive():
        b = body()
        brain.manual_drive(number(b.get("speed"), "speed", 0.0), number(b.get("steer"), "steer", 0.0))
        return jsonify(ok=True)

    @app.post("/api/look")
    def api_look():
        b = body()
        brain.manual_look(number(b.get("pan"), "pan", 0.0), number(b.get("tilt"), "tilt", 0.0))
        return jsonify(ok=True)

    @app.post("/api/mode")
    def api_mode():
        name = body().get("mode", "")
        if not isinstance(name, str) or name not in brain.modes or brain.modes[name].hidden:
            return jsonify(error=f"unknown mode {name!r}"), 400
        if brain.estop and name != "manual":
            return jsonify(error="Release the emergency stop first"), 409
        if name == "navigate" and (mission is None or mission.current() is None):
            return jsonify(error="Add waypoints on the Map first"), 409
        brain.set_mode(name)
        return jsonify(ok=True, mode=brain.mode.name)

    @app.post("/api/estop")
    def api_estop():
        on = flag(body().get("on"), True)       # unreadable -> stop (the safe side)
        if on and hub:
            hub.cancel()
        brain.set_estop(on)
        return jsonify(ok=True, estop=brain.estop)

    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        if request.method == "POST":
            return jsonify(store.update(body()))
        return jsonify(store.to_dict())

    # ------------------------------------------------------------- GPS & navigation
    @app.post("/api/gps")
    def api_gps():
        b = body()
        if gps is None:
            return jsonify(error="GPS not available"), 503
        lat, lon = finite(b.get("lat"), "lat"), finite(b.get("lon"), "lon")
        accuracy = None if b.get("accuracy") is None else finite(b["accuracy"], "accuracy")
        accepted = gps.update_from_phone(lat, lon, accuracy, b.get("alt"), b.get("speed"), b.get("course"))
        return jsonify(ok=True, accepted=accepted, source=gps.source)

    @app.post("/api/gps/search")
    def api_gps_search():
        if gps is None:
            return jsonify(error="GPS not available"), 503
        gps.search()
        return jsonify(ok=True, setting=store.s.gps_source, **gps.status())

    @app.post("/api/compass")
    def api_compass():
        heading = opt_number(body().get("heading"), "heading")
        if gps and heading is not None:         # no reading is not "north"
            gps.update_compass(heading % 360)
        return jsonify(ok=True)

    @app.get("/api/gps/track")
    def api_track():
        return jsonify(track=list(gps.track) if gps else [])

    @app.route("/api/mission", methods=["GET", "POST"])
    def api_mission():
        if request.method == "POST":
            b = body()
            action = b.get("action")
            if action == "add":
                mission.add(finite(b.get("lat"), "lat"), finite(b.get("lon"), "lon"), b.get("name"))
            elif action == "set":
                wps = b.get("waypoints", [])
                if not isinstance(wps, list) or len(wps) > 1000:
                    raise ValueError("waypoints must be a list of up to 1000 {lat, lon, name}")
                mission.set(wps)
            elif action == "clear":
                if brain.mode.name == "navigate":
                    brain.set_mode("manual")
                mission.clear()
            elif action == "start":
                if mission.current() is None:
                    return jsonify(error="Add waypoints first"), 409
                if brain.estop:
                    return jsonify(error="Release the emergency stop first"), 409
                brain.set_mode("navigate")
            elif action == "stop":
                brain.set_mode("manual")
            else:
                return jsonify(error="action must be add|set|clear|start|stop"), 400
        return jsonify(**mission.to_dict(), nav=brain.telemetry.get("nav", {}))

    @app.route("/api/places", methods=["GET", "POST", "DELETE"])
    def api_places():
        if places is None:
            return jsonify(places=[])
        if request.method == "POST":
            b = body()
            if "lat" in b and "lon" in b:
                lat, lon = finite(b["lat"], "lat"), finite(b["lon"], "lon")
            else:
                fix = gps.current() if gps else None
                if fix is None:
                    return jsonify(error="No GPS fix - share your phone's GPS first"), 409
                lat, lon = fix.lat, fix.lon
            places.add(str(b.get("name", "")), lat, lon)
        elif request.method == "DELETE":
            places.remove(str(body().get("name", "")))
        return jsonify(places=places.list())

    # ------------------------------------------------------------- battery & charging
    @app.get("/api/battery")
    def api_battery():
        power = brain.power
        if power is None:
            return jsonify(error="battery monitor not available"), 503
        points = max(1, min(1440, request.args.get("points", 1440, type=int)))
        hist = list(power.history)[-points:]
        return jsonify(**power.status(), history=hist, simulated=hw.simulated,
                       sim_charger=getattr(hw, "sim_charger", False))

    @app.post("/api/battery/charge_mode")
    def api_charge_mode():
        on = flag(body().get("on"), True)
        if on and brain.estop:
            return jsonify(error="Release the emergency stop first"), 409
        brain.set_mode("charge" if on else "manual")
        return jsonify(ok=True, mode=brain.mode.name)

    @app.post("/api/battery/return_home")
    def api_return_home():
        name = brain.return_home()
        return jsonify(ok=True, destination=name)

    @app.post("/api/battery/sim_charger")
    def api_sim_charger():
        if not hw.simulated:
            return jsonify(error="only available in simulation"), 409
        hw.sim_charger = flag(body().get("on"), True)
        return jsonify(ok=True, sim_charger=hw.sim_charger)

    # ------------------------------------------------------------- Azure cloud services
    def need_azure():
        if azure is None:
            raise RuntimeError("Azure services are not available")
        return azure

    @app.route("/api/cloud", methods=["GET", "POST"])
    def api_cloud():
        az = need_azure()
        if request.method == "POST":
            b = body()
            store.update({k: b[k] for k in ("azure_region", "azure_vision_endpoint", "azure_voice",
                                            "cloud_stt", "cloud_vision", "azure_openai_endpoint",
                                            "azure_openai_deployment", "azure_brain_effort", "ai_brain") if k in b})
            keys = {k: (str(b[k] if b[k] is not None else "").strip() or None)
                    for k in ("azure_ai_key", "azure_vision_key", "azure_maps_key", "azure_openai_key") if k in b}
            for k, v in keys.items():
                if v and (len(v) < 20 or " " in v):
                    raise ValueError(f"{k.replace('_', ' ')} doesn't look like an Azure key")
            if keys:
                secrets.set_many(keys)
        cfg = store.s
        brain = {"configured": bool(hub and hub.azure_brain.configured()),
                 "backend": hub.backend() if hub else "offline"}
        return jsonify(**az.status(), brain=brain,
                       settings={"azure_region": cfg.azure_region,
                                 "azure_vision_endpoint": cfg.azure_vision_endpoint,
                                 "azure_voice": cfg.azure_voice, "cloud_stt": cfg.cloud_stt,
                                 "cloud_vision": cfg.cloud_vision, "azure_openai_endpoint": cfg.azure_openai_endpoint,
                                 "azure_openai_deployment": cfg.azure_openai_deployment,
                                 "azure_brain_effort": cfg.azure_brain_effort, "ai_brain": cfg.ai_brain},
                       voices=VOICES)

    @app.post("/api/cloud/test")
    def api_cloud_test():
        az = need_azure()
        service = body().get("service")
        if service == "speech":
            wav = az.tts("Hello! Azure Speech is working. This is my new voice.")
            if speech:
                # play the sample in the Azure voice this once, without touching the voice setting
                speech.say("Hello! Azure Speech is working. This is my new voice.", voice="azure")
            return jsonify(ok=True, detail=f"Synthesised {len(wav) // 1024} KB of audio with {store.s.azure_voice}.")
        if service == "vision":
            jpeg = cam.jpeg_for_ai(640)
            if jpeg is None:
                return jsonify(error="camera not available"), 503
            res = az.analyze(jpeg)
            return jsonify(ok=True, detail=az.describe(res), result=res)
        if service == "maps":
            fix = gps.current() if gps else None
            near = (fix.lat, fix.lon) if fix else None
            res = az.geocode("park" if near else "Space Needle", near, top=1)
            return jsonify(ok=True, detail=(f"Found {res[0]['address']}" if res else "Maps answered (no results)."))
        if service == "brain":
            if hub is None or not hub.azure_brain.configured():
                return jsonify(error="Azure OpenAI brain is not configured"), 409
            import time as _t
            t0 = _t.time()
            data = hub.azure_brain._post([{"role": "user", "content": "Reply with exactly: brain online"}])
            try:
                reply = str(data["choices"][0]["message"].get("content") or "")
            except (KeyError, IndexError, TypeError, AttributeError):
                return jsonify(error="Azure OpenAI sent an unexpected reply"), 502
            return jsonify(ok=True, detail=f"{hub.azure_brain.model_label} answered “{reply.strip()}” "
                                           f"in {_t.time() - t0:.1f} s")
        return jsonify(error="service must be speech|vision|maps|brain"), 400

    @app.get("/api/maps/search")
    def api_maps_search():
        az = need_azure()
        q = request.args.get("q", "").strip()
        if len(q) < 2:
            return jsonify(results=[])
        fix = gps.current() if gps else None
        return jsonify(results=az.geocode(q, (fix.lat, fix.lon) if fix else None, top=6))

    @app.post("/api/maps/route")
    def api_maps_route():
        az = need_azure()
        b = body()
        fix = gps.current() if gps else None
        if fix is None:
            return jsonify(error="No GPS fix - share your phone's GPS first"), 409
        lat, lon, name = finite(b.get("lat"), "lat"), finite(b.get("lon"), "lon"), str(b.get("name") or "Destination")[:40]
        route = az.walking_route((fix.lat, fix.lon), (lat, lon))
        wps = route_waypoints(route["points"], 8.0, name)
        mission.set(wps)
        return jsonify(ok=True, points=route["points"], waypoints=len(wps),
                       distance_m=route.get("distance_m"), duration_s=route.get("duration_s"))

    # ------------------------------------------------------------- agents
    @app.get("/api/agents")
    def api_agents():
        return jsonify(agents=agent_statuses(brain, hub, listener, azure, scout, speech, vla))

    @app.route("/api/scout", methods=["GET", "POST"])
    def api_scout():
        if scout is None:
            return jsonify(error="scout not available"), 503
        if request.method == "POST":
            b = body()
            if b.get("action") == "stop":
                scout.stop("stopped from the app")
            else:
                if brain.estop:
                    return jsonify(error="Release the emergency stop first"), 409
                scout.start(opt_number(b.get("minutes"), "minutes"))
        return jsonify(scout.status())

    @app.route("/api/vla", methods=["GET", "POST"])
    def api_vla():
        if vla is None:
            return jsonify(error="VLA pilot not available"), 503
        if request.method == "POST":
            b = body()
            if b.get("action") == "stop":
                vla.stop("stopped from the app")
            else:
                if brain.estop:
                    return jsonify(error="Release the emergency stop first"), 409
                vla.start(str(b.get("instruction") or ""), opt_number(b.get("minutes"), "minutes"))
        return jsonify(vla.status())

    # ------------------------------------------------------------- teleop dataset recorder (training/vla/README.md)
    teleop = TeleopRecorder(brain, cam, rear)
    app.teleop = teleop                        # main() ends a running episode on shutdown

    @app.get("/api/teleop/status")
    def teleop_status():
        return jsonify(teleop.status())

    @app.post("/api/teleop/start")
    def teleop_start():
        b = body()
        if brain.mode.name != "manual":
            brain.set_mode("manual")           # recording is for hand driving; autopilots stay off
        teleop.start(str(b.get("task", "")), str(b.get("operator", "")), str(b.get("scene", "")),
                     str(b.get("lighting", "")), str(b.get("notes", "")),
                     rate_hz=number(b.get("rate_hz"), "rate_hz", 10.0),
                     image_width=integer(b.get("image_width"), "image_width", 320))
        return jsonify(teleop.status())

    @app.post("/api/teleop/stop")
    def teleop_stop():
        b = body()
        ep = teleop.stop(str(b.get("result", "success")), str(b.get("notes", "")))
        return jsonify(saved=ep.episode_id if ep and ep.result != "discard" else None,
                       steps=ep.steps if ep else 0, result=ep.result if ep else None, **teleop.status())

    @app.post("/api/teleop/erase")
    def teleop_erase():
        n = teleop.erase_last(number(body().get("seconds"), "seconds", 5.0))
        return jsonify(erased=n, **teleop.status())

    @app.get("/api/teleop/episodes")
    def teleop_episodes():
        eps = list_episodes(teleop.base_dir)
        tasks: dict[str, int] = {}
        for e in eps:
            if e.get("result") == "success":
                tasks[e.get("task", "?")] = tasks.get(e.get("task", "?"), 0) + 1
        return jsonify(episodes=eps[:50], success_per_task=tasks)

    # ------------------------------------------------------------- RouteGuard mission (docs/ROUTEGUARD.md)
    def need_rg() -> RouteGuard:
        if routeguard is None:
            abort(make_response(jsonify(error="RouteGuard not available"), 503))
        return routeguard

    @app.get("/api/routeguard/status")
    def rg_status():
        return jsonify(need_rg().status())

    @app.post("/api/routeguard/start")
    def rg_start():
        b = body()
        rg = need_rg()
        target, mode = opt_str(b.get("target")), opt_str(b.get("mode"))
        if hub:
            hub.cancel()                    # one driver at a time
        if vla:
            vla.stop("RouteGuard mission started")
        return jsonify(rg.start(target, mode))

    @app.post("/api/routeguard/stop")
    def rg_stop():
        return jsonify(need_rg().stop("operator"))

    @app.post("/api/routeguard/mode")
    def rg_mode():
        return jsonify(need_rg().set_decision_mode(str(body().get("mode", ""))))

    @app.post("/api/routeguard/token")
    def rg_token():
        """Device token for the gateway (write-only, like every other secret)."""
        need_rg()
        tok = str(body().get("token", "")).strip()
        if tok and (len(tok) < 16 or " " in tok):
            raise ValueError("that does not look like a RouteGuard device token")
        secrets.set_many({RG_TOKEN_SECRET: tok or None})
        return jsonify(ok=True, token_set=bool(secrets.get(RG_TOKEN_SECRET)))

    @app.get("/api/routeguard/events")
    def rg_events():
        rg = need_rg()
        session = request.args.get("session")
        if not session:
            return jsonify(sessions=rg.sessions())
        try:
            return jsonify(session=session, events=rg.events(session, request.args.get("limit", 500, type=int)))
        except LookupError as exc:
            return jsonify(error=str(exc)), 404

    @app.get("/api/routeguard/image")
    def rg_image():
        rg = need_rg()
        name = request.args.get("name", "")
        if "/" in name or "\\" in name or not name.endswith(".jpg"):
            abort(404)
        try:
            folder = rg.session_dir(request.args.get("session", "")) / "images"
        except (LookupError, ValueError):   # unknown or malformed session id
            abort(404)
        return send_from_directory(folder, name)

    # ------------------------------------------------------------- AI agent & voice
    @app.post("/api/agent/message")
    def agent_message():
        if hub is None:
            return no_agent()
        b = body()
        return jsonify(ok=True, id=hub.submit(str(b.get("text", "")), str(b.get("source", "chat"))[:20]))

    @app.get("/api/agent/log")
    def agent_log():
        since = request.args.get("since", type=int, default=0)
        entries = [e for e in list(hub.log) if e["id"] > since] if hub else []   # snapshot: hub thread appends
        return jsonify(entries=entries, status=hub.status() if hub else None)

    def no_agent():
        return jsonify(error="agent not available"), 503

    @app.post("/api/agent/key")
    def agent_key():
        if hub is None:
            return no_agent()
        hub.set_api_key(str(body().get("key", "")).strip() or None)
        return jsonify(hub.status())

    @app.post("/api/agent/cancel")
    def agent_cancel():
        if hub is None:
            return no_agent()
        hub.cancel()
        brain.set_mode("manual")
        return jsonify(ok=True)

    @app.post("/api/agent/reset")
    def agent_reset():
        if hub is None:
            return no_agent()
        hub.reset()
        return jsonify(ok=True)

    @app.delete("/api/agent/memory")
    def agent_memory():
        if hub is None:
            return no_agent()
        hub.tools.memory.clear()
        return jsonify(hub.status())

    @app.post("/api/voice/listen")
    def api_voice_listen():
        """Push-to-talk on the car microphone: listen for one sentence only."""
        if not store.s.voice_enabled:
            return jsonify(error="voice is disabled"), 503
        if listener is None or not listener.listen_once():
            return jsonify(error="the car microphone is not available"), 503
        return jsonify(ok=True)

    @app.post("/api/speak")
    def api_speak():
        text = str(body().get("text", "")).strip()
        if not text or speech is None:
            return jsonify(error="nothing to say"), 400
        if not store.s.voice_enabled:
            return jsonify(error="voice is disabled"), 503
        speech.say(text)
        return jsonify(ok=True)

    # ------------------------------------------------------------- media & power
    @app.post("/api/photo")
    def api_photo():
        which = str(body().get("cam", "front"))
        source = rear if which == "rear" else cam
        if source is None:
            return jsonify(error="no rear camera"), 404
        frame = source.snapshot()
        if frame is None:
            return jsonify(error="camera not available"), 503
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return jsonify(error="could not encode the photo"), 500
        try:
            name = system.save_photo(jpeg.tobytes())
        except OSError as exc:
            log.warning("saving photo failed: %s", exc)
            return jsonify(error="could not save the photo (disk full?)"), 507
        brain.event(f"Photo saved: {name}")
        return jsonify(ok=True, name=name, url=f"/photos/{name}")

    @app.get("/api/photos")
    def api_photos():
        return jsonify(photos=system.list_photos())

    @app.get("/photos/<name>")
    def photo(name: str):
        if "/" in name or "\\" in name or not name.endswith(".jpg"):
            abort(404)
        return send_from_directory(system.PHOTO_DIR, name)

    @app.post("/api/power")
    def api_power():
        action = body().get("action")
        if action not in ("reboot", "shutdown"):
            return jsonify(error="action must be reboot or shutdown"), 400
        if hw.simulated:                     # never reboot the laptop running the simulator
            return jsonify(error="not available in simulation"), 409
        brain.set_estop(True)
        brain.event(f"System {action} requested", "warn")
        if speech:
            speech.say("Shutting down. Goodbye." if action == "shutdown" else "Rebooting. Back in a minute.")
        system.power(action)
        return jsonify(ok=True)

    # ------------------------------------------------------------- calibration
    @app.get("/api/calibration")
    def api_calibration():
        return jsonify(**hw.calibration(), samples=floor_cal.to_dict(), mode=brain.mode.name,
                       can_undo=floor_cal.previous is not None)

    @app.post("/api/calibration/start")
    def cal_start():
        if brain.estop:
            return jsonify(error="Release the emergency stop first"), 409
        brain.set_mode("calibrate")
        return jsonify(ok=True)

    @app.post("/api/calibration/servo")
    def cal_servo():
        b = body()
        servo, offset, save = b.get("servo"), number(b.get("offset"), "offset", 0.0), flag(b.get("save"), False)
        if servo not in SERVOS:
            raise ValueError("servo must be steer, pan or tilt")
        if brain.mode.name != "calibrate":
            brain.set_mode("calibrate")
        hw.set_servo_offset(servo, offset, save)
        if save:
            brain.event(f"Saved {servo} servo offset {offset:+.1f} deg")
        return jsonify(hw.calibration())

    @app.post("/api/calibration/motor")
    def cal_motor():
        b = body()
        hw.set_motor_direction(integer(b.get("motor"), "motor", 0), integer(b.get("value"), "value", 0))
        brain.event(f"Saved motor {b.get('motor')} direction {b.get('value')}")
        return jsonify(hw.calibration())

    @app.post("/api/calibration/motor_test")
    def cal_motor_test():
        if brain.estop:
            return jsonify(error="Release the emergency stop first"), 409
        brain.motor_test(number(body().get("seconds"), "seconds", 2.0))
        return jsonify(ok=True)

    @app.post("/api/calibration/grayscale")
    def cal_grayscale():
        """action: sample_floor | sample_line | sample_dark | sample_air | save | undo | clear (kind optional)

        dark = the darkest surface the car should drive on (black road, dark
        carpet); it only moves the edge threshold, never the line reference.
        See floorcal.py for how samples combine and what is checked."""
        b = body()
        action = str(b.get("action") or "")
        try:
            if action.startswith("sample_"):
                kind = action.removeprefix("sample_")
                if kind not in FLOOR_KINDS:
                    return jsonify(error="unknown sample"), 400
                # stop the car and keep the servos still while sampling
                if brain.mode.name != "calibrate":
                    try:
                        brain.set_mode("calibrate")
                    except RuntimeError as exc:
                        return jsonify(error=str(exc)), 409
                reads = []
                for i in range(GRAY_READS):
                    try:
                        reads.append([int(v) for v in hw.grayscale()])
                    except Exception as exc:  # noqa: BLE001 - I2C errors surface as OSError etc.
                        log.warning("grayscale read failed: %s", exc)
                        return jsonify(error="The floor sensors are not responding - check the grayscale "
                                             "module cable on the Robot HAT (A0-A2)."), 503
                    if i + 1 < GRAY_READS:
                        time.sleep(GRAY_READ_GAP)
                with floor_lock:
                    warnings = floor_cal.add(kind, reads)
                    samples = floor_cal.to_dict()
                return jsonify(samples=samples, warnings=warnings, kind=kind)
            if action == "clear":
                with floor_lock:
                    floor_cal.clear(b.get("kind") or None)
                    return jsonify(samples=floor_cal.to_dict())
            if action == "save":
                with floor_lock:
                    plan = floor_cal.plan(hw.line_reference, hw.cliff_reference)
                    before = {"line": hw.line_reference, "cliff": hw.cliff_reference}
                    try:
                        if plan["line"]:
                            hw.set_line_reference(plan["line"])
                        if plan["cliff"]:
                            hw.set_cliff_reference(plan["cliff"])
                    except Exception as exc:  # noqa: BLE001 - config file write / picarx errors
                        log.exception("saving grayscale reference failed")
                        hw.set_line_reference(before["line"])
                        hw.set_cliff_reference(before["cliff"])
                        return jsonify(error=f"Saving failed ({exc}); the old thresholds are kept."), 500
                    for key, ref, now in (("line", plan["line"], hw.line_reference),
                                          ("cliff", plan["cliff"], hw.cliff_reference)):
                        if ref and [round(v) for v in now] != [round(v) for v in ref]:
                            return jsonify(error=f"The {key} threshold did not stick (now {now}) - "
                                                 "check /opt/picar-x/picar-x.conf is writable."), 500
                    floor_cal.previous = before
                saved = [k for k in ("line", "cliff") if plan[k]]
                brain.event("Saved floor sensor thresholds: " + ", ".join(
                    f"{'line' if k == 'line' else 'edge'} {'/'.join(str(v) for v in plan[k])}" for k in saved))
                for w in plan["warnings"]:
                    brain.event(w, "warn")
                return jsonify(**hw.calibration(), saved=saved, skipped=plan["skipped"],
                               warnings=plan["warnings"], can_undo=True)
            if action == "undo":
                with floor_lock:
                    prev = floor_cal.previous
                    if not prev:
                        return jsonify(error="Nothing to undo"), 400
                    hw.set_line_reference(prev["line"])
                    hw.set_cliff_reference(prev["cliff"])
                    floor_cal.previous = None
                brain.event("Floor sensor thresholds restored")
                return jsonify(**hw.calibration(), can_undo=False)
        except CalibrationError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(error="unknown action"), 400

    return app


# --------------------------------------------------------------------- agents overview
def agent_statuses(brain, hub, listener, azure, scout, speech, vla=None) -> list[dict]:
    """One card per specialist agent: what it runs on and what it's doing."""
    t = brain.telemetry
    az = azure.status() if azure else {}
    p = brain.perception
    backend = hub.backend() if hub else "offline"
    agents = [{
        "id": "driver", "name": "Driver", "role": "Talks with you, plans and delegates",
        "engine": {"claude": f"Claude ({MODEL})", "azure": hub.azure_brain.model_label if hub else ""}.get(
            backend, "Offline planner (no AI brain configured)"),
        "state": hub.status()["state"] if hub else "off", "ok": True,
        "detail": next((e["text"] for e in reversed(list(hub.log)) if e["role"] == "assistant"), "") if hub else "",
    }, {
        "id": "perception", "name": "Perception", "role": "Sees objects, people, signs and lanes",
        "engine": "SSD-MobileNet on the Pi" + (" + Azure Vision" if az.get("vision", {}).get("configured") else ""),
        "state": ((getattr(p, "thermal", "ok") if getattr(p, "thermal", "ok") != "ok" else f"{getattr(p, 'hz', 0)} Hz")
                  if p else "off"),
        "ok": not az.get("vision", {}).get("error"),
        "detail": (az.get("vision", {}).get("error") or "") or
                  (", ".join(sorted({d.label for d in p.fresh_objects()})) if p else ""),
    }, {
        "id": "navigator", "name": "Navigator", "role": "GPS, places, routes and missions",
        "engine": f"GPS ({brain.gps.source if brain.gps else 'none'})" +
                  (" + Azure Maps" if az.get("maps", {}).get("configured") else ""),
        "state": "navigating" if t.get("mode") == "navigate" else ("fix" if brain.gps and brain.gps.current() else "no fix"),
        "ok": not az.get("maps", {}).get("error"),
        "detail": az.get("maps", {}).get("error") or (t.get("status", "") if t.get("mode") == "navigate" else ""),
    }, {
        "id": "voice", "name": "Voice", "role": "Hears “hey car” and speaks",
        "engine": ("Vosk wake word + Azure Speech" if az.get("speech", {}).get("configured") else "Vosk + Piper (offline)"),
        "state": listener.state if listener else "off", "ok": not az.get("speech", {}).get("error"),
        "detail": az.get("speech", {}).get("error") or
                  (f"heard: “{listener.last_heard}” ({listener.engine})" if listener and listener.last_heard else ""),
    }, {
        "id": "safety", "name": "Safety", "role": "Collision, edge, traffic and E-stop layers (cannot be overridden)",
        "engine": "Deterministic, 20 Hz", "state": "intervening" if t.get("intervention") else "watching", "ok": True,
        "detail": (t.get("intervention") or {}).get("reason", ""),
    }, {
        "id": "energy", "name": "Energy", "role": "Battery level, charging and protection",
        "engine": "Battery monitor", "state": (t.get("power") or {}).get("state", "unknown"),
        "ok": not (t.get("power") or {}).get("critical"),
        "detail": f"{(t.get('power') or {}).get('soc', '?')}%",
    }]
    if scout:
        st = scout.status()
        last = st["observations"][-1] if st["observations"] else None
        agents.append({
            "id": "scout", "name": "Scout", "role": "Explores on its own and reports what it finds",
            "engine": "Explore autopilot + " + ("Azure Vision" if az.get("vision", {}).get("configured") else "on-car detector"),
            "state": st["state"] + (f" ({st['seconds_left']} s left)" if st["state"] == "exploring" else ""),
            "ok": True,
            "detail": st["report"] or ((last.get("caption") or ", ".join(last.get("objects", []))) if last else ""),
        })
    if vla:
        v = vla.status(full=False)
        agents.append({
            "id": "pilot", "name": "Pilot (VLA)", "role": "Drives to goals it can see: camera + instruction → actions",
            "engine": (v["backend"] if v["state"] == "running" else v["available_backend"]) or "no model configured",
            "state": v["state"] + (f" (step {v['step']}, {v['latency']} s/step)" if v["state"] == "running" else ""),
            "ok": v["available"],
            "detail": (v["thought"] if v["state"] == "running" else v["result"]) or v["instruction"],
        })
    return agents


# --------------------------------------------------------------------- TLS
def ensure_certificate() -> tuple[str, str] | None:
    """Create a self-signed certificate for this Pi (once)."""
    cert, key = TLS_DIR / "cert.pem", TLS_DIR / "key.pem"
    if cert.exists() and key.exists() and cert.stat().st_size > 0 and key.stat().st_size > 0:
        return str(cert), str(key)
    TLS_DIR.mkdir(parents=True, exist_ok=True)
    cert.unlink(missing_ok=True)    # remove half-written files from an interrupted run
    key.unlink(missing_ok=True)
    host = socket.gethostname()
    san = ",".join([f"DNS:{host}", f"DNS:{host}.local", "DNS:localhost", "IP:127.0.0.1"]
                   + [f"IP:{ip}" for ip in system.ip_addresses()])
    try:
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                        "-keyout", str(key), "-out", str(cert), "-subj", "/CN=PiCar OS",
                        "-addext", f"subjectAltName={san}"],
                       check=True, capture_output=True, timeout=60)
        os.chmod(key, 0o600)
        return str(cert), str(key)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not create TLS certificate (%s); HTTPS disabled", exc)
        return None


# --------------------------------------------------------------------- main
SHUTDOWN_TIMEOUT_S = 6.0  # clean-up longer than this is stuck in a driver: stop the wheels and exit


def stop_car(brain: Brain) -> None:
    """First shutdown step: end the control loop and stop the motors before anything slow (VLA, agent,
    cameras) is stopped. Only the brain loop commands the motors, so nothing restarts them after this."""
    try:
        brain.stop()                          # joins the loop (<= 2 s), then hw.stop() even if it hung
    except Exception:  # noqa: BLE001 - try the motors directly
        log.exception("brain stop failed during shutdown")
        try:
            brain.hw.stop()
        except Exception:  # noqa: BLE001
            log.exception("motor stop failed during shutdown")


def force_exit(hw: Hardware, code: int = 0) -> None:
    """Shutdown timer: clean-up hung (audio, camera or I2C driver). Stop the wheels without waiting on
    any lock a stuck thread may hold, then exit. Started by hand there is no ExecStopPost to do it."""
    t = threading.Thread(target=hw.stop, name="exit-motor-stop", daemon=True)
    t.start()
    t.join(0.5)                               # hw.lock may be held by the thread that hung
    if not hw.simulated:
        reset_motor_controller()              # MCU reset over GPIO: works with a stuck I2C bus too
    os._exit(code)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="picar-os", description="PiCar-X autonomous car OS")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PICAR_OS_PORT", 8080)))
    parser.add_argument("--https-port", type=int, default=int(os.environ.get("PICAR_OS_HTTPS_PORT", 8443)),
                        help="0 disables HTTPS")
    parser.add_argument("--simulate", action="store_true", help="run without PiCar-X hardware")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("werkzeug", "picamera2", "httpx", "httpx2", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log.info("PiCar OS %s starting%s", __version__, " (simulation)" if args.simulate else "")

    store = SettingsStore()
    hw = Hardware(simulate=args.simulate)
    # IMX500 network: stock SSD or the RouteGuard YOLO export (rg_detector); a missing RouteGuard
    # model falls back to the stock one and is flagged in the Mission panel and SELF_CHECK
    ai = select_ai_model(store.s.rg_detector, store.s.ai_camera_detection)
    if ai["note"]:
        log.warning(ai["note"])
    cam = Camera(hflip=store.s.cam_hflip, vflip=store.s.cam_vflip, simulate=args.simulate,
                 sensor=FRONT_SENSOR, name="front", ai_model=ai["model"], ai_labels=ai["labels"],
                 ai_kind=ai["kind"], ai_source=ai["source"], detector_version=ai["detector_version"],
                 ai_note=ai["note"])
    rear = None
    if store.s.rear_camera:
        rear = Camera(fps=15, hflip=store.s.rear_hflip, vflip=store.s.rear_vflip, simulate=args.simulate,
                      sensor=REAR_SENSOR, name="rear", on_demand=True,
                      wb_fn=lambda: None if store.s.rear_auto_wb else (store.s.rear_red_gain,
                                                                       store.s.rear_blue_gain))
    perception = Perception(cam, store)
    gps = GpsService(store, simulate=args.simulate)
    places = Places(DATA_DIR / "places.json")
    mission = Mission()
    speech = Speech(store, hw.enable_speaker, simulate=args.simulate)
    # keep simulated battery data out of the real car's history
    power = BatteryMonitor(hw, store, history_path=DATA_DIR / ("battery_history_sim.json" if hw.simulated
                                                                 else "battery_history.json"))
    brain = Brain(hw, cam, store, perception, gps, mission, speech, power=power, places=places)
    power.speed_fn = lambda: brain.telemetry.get("speed", 0)
    power.busy_fn = speech.busy             # the speaker amp sags the pack: not a charger when it stops
    power.on_event = brain.battery_event
    routeguard = RouteGuard(store, CameraDetections(cam), sonar_ok=lambda: bool(getattr(hw, "sonar_ok", True)),
                            line_calibrated=lambda: [float(v) for v in hw.line_reference] != DEFAULT_LINE_REF,
                            jpeg_source=lambda: cam.jpeg_for_ai(640))
    routeguard.attach(brain)
    azure = AzureServices(store)
    speech.azure = azure
    scout = Scout(brain, cam, perception, azure, speech, store, gps)
    vla = VLAPilot(brain, cam, perception, store)
    tools = AgentTools(brain, cam, perception, gps, places, mission, speech, store, Memory(), azure=azure, scout=scout,
                       vla=vla)
    hub = AgentHub(tools, speech, store)
    listener = Listener(store, speech, on_command=lambda text: hub.submit(text, "voice"), simulate=args.simulate)
    listener.azure = azure

    tls = ensure_certificate() if args.https_port else None
    https_port = args.https_port if tls else None
    app = create_app(brain, pin=os.environ.get("PICAR_OS_PIN") or None, hub=hub, places=places,
                     listener=listener, https_port=https_port, azure=azure, scout=scout, rear=rear, vla=vla,
                     routeguard=routeguard, allowed_hosts=allowed_hosts_from_env())

    def on_term(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, on_term)

    # Motor fail-safe: if the control loop stalls, reset the motor controller and restart.
    loop_dog = LoopWatchdog(lambda: hw.moving, log_path=DATA_DIR / "failsafe.log")
    brain.watchdog = loop_dog
    for part in (hw, cam, rear, perception, gps, speech, power, brain, hub, listener):
        if part is not None:
            part.start()
    loop_dog.ready(arm=not hw.simulated)
    loop_dog.start()
    if tls:
        from werkzeug.serving import make_server
        https = make_server(args.host, https_port, app, threaded=True, ssl_context=tls)
        threading.Thread(target=https.serve_forever, name="https", daemon=True).start()
    for ip in system.ip_addresses() or ["<pi-ip>"]:
        log.info("Open on your phone:  http://%s:%d", ip, args.port)
        if tls:
            log.info("   voice/GPS/compass: https://%s:%d  (accept the certificate once)", ip, https_port)
    if store.s.voice_enabled:
        speech.say("PiCar online. All systems ready.")
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        # If a driver (audio, camera, I2C) blocks during cleanup, don't hang forever: systemd / the
        # user expects the process to end - and the wheels to stop, even if stopping them hangs.
        watchdog = threading.Timer(SHUTDOWN_TIMEOUT_S, force_exit, args=(hw,))
        watchdog.daemon = True
        watchdog.start()
        stop_car(brain)                        # before anything slow below: the car stops first
        loop_dog.stop()                        # a deliberate shutdown is not a stall
        log.info("shutting down")
        vla.stop("shutting down")
        if app.teleop.recording:
            app.teleop.stop("failure", "PiCar OS shut down during the episode")
        for part in (listener, hub, brain, power, perception, gps, speech, cam, rear):
            if part is None:
                continue
            try:
                part.stop()
            except Exception:  # noqa: BLE001
                pass
        hw.close()
