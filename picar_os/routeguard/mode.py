"""RouteGuard inside PiCar OS: the courier mission as a PiCar OS mode (proposal sections 4, 7, 10).

Wiring only; the logic lives in tracker.py, mission.py, rules.py, cloud_client.py and inspector.py.
On every 20 Hz brain tick RouteGuardMode.step:
  1. feeds each *new* IMX500 result exactly once into the Tracker (it counts frames, so a result
     must not be fed again on the next tick) and logs it to frames.jsonl,
  2. builds a MissionInput from the confirmed tracks, sonar, floor sensors and the self-check,
  3. steps the Mission, and
  4. turns the MissionOutput into a Command. Steering comes from PiCar OS LineFollowMode; speed is
     capped at the mission's speed cap, which is 0 in every state except FOLLOW_ROUTE.
The Command then passes the brain's safety layers like any other mode's (autonomous, cliff guard
on): no decision, local or cloud, can make the car faster or closer than those layers allow.

Decision clients are built at mission start (A: LocalRulesClient, B/C: GatewayClient). There is no
fallback between them: a failed or late cloud answer ends in REQUEST_HELP, so failures stay
attributable. This module imports modes.py (and through it OpenCV); the rest of the routeguard
package stays importable without hardware libraries.
"""
from __future__ import annotations

import base64
import collections
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

from ..camera import camera_frozen
from ..modes import Command, LineFollowMode, Mode, Sensors
from ..settings import gateway_url_ok
from .cloud_client import GatewayClient, device_token
from .contract import (DATA_DIR, THRESHOLDS_JSON, DecisionClient, DecisionMode, DecisionRequest, EventType,
                       MissionConfig, MissionState, RawDetection, TrackerConfig, TrackSummary)
from .inspector import PROJECT_ROOT, Inspector, load_events
from .mission import TERMINAL, Mission, MissionInput, MissionOutput
from .rules import LocalRulesClient
from .tracker import Tracker, load_thresholds, rescale

log = logging.getLogger(__name__)

S = MissionState
MODE_NAME = "routeguard"
TARGETS = ("station_a", "station_b")
DETECTOR_STALE_S = 1.0          # no IMX500 result this long = detector failure (> 20 frames at 23 fps)
PROBE_TIMEOUT_S = 5.0           # gateway /healthz at mission start (SELF_CHECK "network")
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
DEFAULT_LINE_REF = [1000.0, 1000.0, 1000.0]   # SunFounder's uncalibrated floor-sensor reference (picarx.py)
SAY = {S.SELF_CHECK: "Mission started. Running my self check.", S.FOLLOW_ROUTE: "Following the route.",
       S.YIELD: "Pedestrian on the route. Yielding.", S.BLOCKED: "Route blocked. Waiting.",
       S.JUNCTION: "Junction. Looking left and right.", S.WAIT_FOR_AI: "Asking the decision mode.",
       S.ARRIVED: "Arrived. Mission complete.", S.REQUEST_HELP: "I need help. Stopped.",
       S.FAULT: "Fault. Mission stopped.", S.IDLE: "Mission ended."}


# ------------------------------------------------------------------ detector source
class DetectorSource:
    """Where raw IMX500 detections come from. A fake in tests, CameraDetections on the car."""

    def latest(self) -> tuple[int, float, list[RawDetection]]:
        """(sequence number, monotonic time, detections >= MIN_THRESHOLD); seq 0 = no result yet."""
        return 0, 0.0, []

    def status(self) -> dict:
        """camera/model: True ok, False failed, None still starting (model upload takes 32-45 s)."""
        return {"camera": None, "model": None, "source": "none", "version": "unknown", "note": None,
                "hz": 0.0, "error": None}


class CameraDetections(DetectorSource):
    def __init__(self, cam) -> None:
        self.cam = cam

    def latest(self) -> tuple[int, float, list[RawDetection]]:
        seq, t, raw = self.cam.ai_raw
        return seq, t, [RawDetection(label, score, tuple(box)) for label, score, box in raw]

    def status(self) -> dict:
        cam = self.cam
        camera = True if cam.available else (False if cam.error else None)
        if camera_frozen(cam):
            # stalled (or no new frame for FRAME_STALE_S): even once reopened, a mission must not
            # start on a camera that is not delivering - SELF_CHECK fails instead of waiting
            camera = False
        if cam.ai_source != "routeguard":
            model = False                       # stock COCO labels are not RouteGuard classes
        elif cam.ai_ok:
            model = True
        elif cam.imx500 is None and cam.ai_error:
            model = False                       # network could not be loaded
        else:
            model = None                        # uploading to the sensor
        return {"camera": camera, "model": model, "source": cam.ai_source, "version": cam.detector_version,
                "note": cam.ai_note or (None if cam.ai_source == "routeguard" else
                                        "stock model loaded: set rg_detector to routeguard and restart"),
                "hz": cam.ai_hz, "error": cam.ai_error or cam.error}


# ------------------------------------------------------------------ mode B images
def _has_pedestrian(req: DecisionRequest) -> bool:
    tracks = list(req.tracks) + [t for side in (req.scan or {}).values() for t in (side or [])]
    return any(t.get("label") == "pedestrian" for t in tracks)


class JunctionImageClient(DecisionClient):
    """Mode B: attaches the current junction view (one JPEG) to junction requests. Never when any
    pedestrian track is present, ahead or in the scan (section 14); the GatewayClient strips them
    again and the gateway refuses them, so this is the first of three checks. The request only
    carries confirmed tracks, so `people_fn` also vetoes the image for a pedestrian that is merely
    a candidate (unconfirmed track or any raw box >= MIN_THRESHOLD); if it fails, no image."""

    def __init__(self, inner: DecisionClient, jpeg_fn: Callable[[], bytes | None],
                 people_fn: Callable[[], bool] | None = None) -> None:
        self.inner, self.mode, self.jpeg_fn, self.people_fn = inner, inner.mode, jpeg_fn, people_fn

    def _people_in_view(self) -> bool:
        if self.people_fn is None:
            return False
        try:
            return bool(self.people_fn())
        except Exception:   # noqa: BLE001 - unknown means "maybe": send no image
            log.exception("routeguard: pedestrian check failed")
            return True

    def submit(self, request: DecisionRequest, now_monotonic: float) -> None:
        if (request.event_type == EventType.JUNCTION.value and not _has_pedestrian(request)
                and not self._people_in_view()):
            try:
                jpeg = self.jpeg_fn()
            except Exception:   # noqa: BLE001 - no image is still a valid request
                log.exception("routeguard: no junction image")
                jpeg = None
            if jpeg:
                request.images = [base64.b64encode(jpeg).decode("ascii")]
        self.inner.submit(request, now_monotonic)

    def poll(self) -> tuple[dict | None, float | None]:
        return self.inner.poll()

    def cancel(self) -> None:
        self.inner.cancel()


def probe_gateway(url: str) -> bool:
    """True if the gateway answers GET /healthz. Runs on its own thread."""
    import requests                     # lazy: keeps the module importable without requests
    try:
        return requests.get(url.rstrip("/") + "/healthz", timeout=PROBE_TIMEOUT_S).ok
    except requests.RequestException:
        return False


# ------------------------------------------------------------------ the mode
@dataclass
class RouteGuardMode(Mode):
    name: str = MODE_NAME
    label: str = "RouteGuard"
    description: str = "Courier mission from Station A to Station B with the on-camera detector."
    icon: str = "route"
    hidden: bool = True                 # started from the Mission panel with a target and a decision mode
    autonomous: bool = True             # traffic, collision, sonar-fault, edge, stuck, E-STOP all apply
    cliff_guard: bool = True
    rg: Any = None                      # the RouteGuard controller

    def step(self, s: Sensors, cfg) -> Command:
        if self.rg is None:
            return Command(0, 0, status="RouteGuard is not set up")
        return self.rg.tick(s, cfg)


class RouteGuard:
    """Owns the tracker, mission, inspector and clients; the server and the brain talk to this."""

    def __init__(self, store, source: DetectorSource, *, sonar_ok: Callable[[], bool] = lambda: True,
                 line_calibrated: Callable[[], bool] = lambda: True,
                 jpeg_source: Callable[[], bytes | None] | None = None, base_dir: str | Path = DATA_DIR,
                 thresholds_path: str | Path = PROJECT_ROOT / THRESHOLDS_JSON,
                 probe: Callable[[str], bool] = probe_gateway,
                 client_factory: Callable[[str], DecisionClient] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.store, self.source = store, source
        self.sonar_ok, self.line_calibrated = sonar_ok, line_calibrated
        self.jpeg_source = jpeg_source
        base = Path(base_dir)
        self.base_dir = base if base.is_absolute() else PROJECT_ROOT / base
        self.thresholds_path = Path(thresholds_path)
        self.probe, self.client_factory, self.clock = probe, client_factory, clock
        self.brain = None
        self.lock = threading.RLock()
        self.mode = RouteGuardMode(rg=self)
        self.line = LineFollowMode()
        self.mission = Mission(MissionConfig(), LocalRulesClient(), None)
        self.tracker = Tracker()
        self.thresholds_version = "unknown"
        self.inspector: Inspector | None = None
        self.selected_mode = getattr(store.s, "rg_decision_mode", "A")
        self.last_output: MissionOutput | None = None
        self._tracks: list[TrackSummary] = []
        self._seq, self._frame_t, self._frame_n = 0, 0.0, 0
        self._frame_times: collections.deque[float] = collections.deque(maxlen=30)
        self._net: bool | None = None
        self._net_gen = 0
        self._prev_drive, self._prev_state = "stop", S.IDLE.value
        self._self_check: dict = {}

    def attach(self, brain) -> None:
        """Register the mode with the brain and share its lock (the tick already holds it)."""
        self.brain = brain
        self.lock = brain.lock
        brain.modes[MODE_NAME] = self.mode

    # ------------------------------------------------------------ operator API
    def start(self, target: str | None = None, mode: str | None = None) -> dict:
        with self.lock:
            self._sync()
            cfg = self.store.s
            target = target or cfg.rg_target_station
            mode = mode or self.selected_mode
            if target not in TARGETS:
                raise ValueError(f"target must be one of {', '.join(TARGETS)}")
            mode = DecisionMode(mode).value if mode in ("A", "B", "C") else None
            if mode is None:
                raise ValueError("mode must be A, B or C")
            if self.brain is not None and self.brain.estop:
                raise RuntimeError("Release the emergency stop first")
            if self.mission.moving:
                raise RuntimeError("Stop the car before starting a new mission")
            client = self._client(mode)                    # ValueError if B/C are not configured
            if self.mission.state != S.IDLE:
                self.mission.stop("new mission", self.clock())
            self._new_tracker()
            if self.inspector is not None:
                self.inspector.close()
            self.inspector = Inspector(self.base_dir, jpeg_source=self.jpeg_source, background=True)
            m = self.mission
            m.cfg = MissionConfig(route_speed=float(cfg.rg_route_speed))
            m.inspector = self.inspector
            m.detector_version = self.source.status().get("version") or "unknown"
            m.set_mode(mode, client)
            self._start_probe(mode)
            if self.brain is not None and self.brain.mode is not self.mode:
                self.brain.set_mode(MODE_NAME)             # RuntimeError on E-STOP / critical battery
            m.start(target, mode, self.clock())
            self.selected_mode = mode
            return self.status()

    def stop(self, reason: str = "operator") -> dict:
        with self.lock:
            if self.mission.state != S.IDLE:
                self.mission.stop(reason, self.clock())
            if self.brain is not None and self.brain.mode is self.mode:
                self.brain.set_mode("manual")
            return self.status()

    def set_decision_mode(self, mode: str) -> dict:
        """Mode changes only while no mission runs (section 10: no switching during a mission)."""
        with self.lock:
            self._sync()
            if mode not in ("A", "B", "C"):
                raise ValueError("mode must be A, B or C")
            if self.mission.state not in (S.IDLE, *TERMINAL) or self.mission.moving:
                raise RuntimeError("Change the decision mode only while no mission is running")
            self.selected_mode = mode
            try:
                self.store.update({"rg_decision_mode": mode})
            except Exception:   # noqa: BLE001 - the in-memory choice still applies
                log.exception("could not save rg_decision_mode")
            return self.status()

    # ------------------------------------------------------------ 20 Hz tick (brain thread)
    def tick(self, s: Sensors, cfg) -> Command:
        with self.lock:
            now = s.now
            seq, t, dets = self.source.latest()
            if seq and seq != self._seq:                   # a new detector frame: feed it once
                self._seq, self._frame_t = seq, t
                self._frame_n += 1
                self._frame_times.append(t)
                self._tracks = self.tracker.update(dets, t)
                if self.inspector is not None and self.mission.state != S.IDLE:
                    self.inspector.log_frame(self._frame_n, t, dets)
            st = self.source.status()
            detector_ok = st.get("model") is True and self._seq > 0 and now - self._frame_t <= DETECTOR_STALE_S
            self._self_check = self._checks(st)
            inp = MissionInput(tracks=list(self._tracks), ultrasonic_cm=s.distance,
                               ultrasonic_valid=bool(self.sonar_ok()), grayscale=list(s.grayscale),
                               line=list(s.line), detector_ok=detector_ok,
                               self_check={k: v for k, v in self._self_check.items() if k != "detail"})
            out = self.mission.step(inp, now)
            self.last_output = out
            return self._command(out, s, cfg)

    def _command(self, out: MissionOutput, s: Sensors, cfg) -> Command:
        moving_state = out.state == S.FOLLOW_ROUTE.value
        drive = out.drive if moving_state else "stop"
        cap = max(0.0, float(out.speed_cap)) if drive != "stop" else 0.0
        if drive == "creep_reacquire" and self._prev_drive != "creep_reacquire":
            self.line.lost_since = None                    # LineFollowMode's search starts now
        line_cmd = self.line.step(s, replace(cfg, line_speed=cap))   # always: keeps last_side current
        speed = steer = 0.0
        if drive == "follow_line":
            speed, steer = min(max(line_cmd.speed, 0.0), cap), line_cmd.steer
        elif drive == "creep_reacquire":
            speed = max(-cap, min(line_cmd.speed, cap))    # PiCar OS searches by reversing towards the line
            steer = line_cmd.steer
        if not moving_state:                               # the invariant again, at the last step
            speed = 0.0
        event = None
        if out.state != self._prev_state:
            event = SAY.get(S(out.state))
        self._prev_drive, self._prev_state = drive, out.state
        return Command(speed, steer, out.pan, None, f"RouteGuard {out.state}: {out.status}", event)

    # ------------------------------------------------------------ status / logs
    def status(self) -> dict:
        with self.lock:
            self._sync()
            m, out, cfg = self.mission, self.last_output, self.store.s
            st = self.source.status()
            hz = 0.0
            ft = list(self._frame_times)
            if len(ft) >= 2 and ft[-1] > ft[0]:
                hz = round((len(ft) - 1) / (ft[-1] - ft[0]), 1)
            sid = self.inspector.session_id if self.inspector else None
            return {
                "state": m.state.value, "mode": m.mode if m.state != S.IDLE else self.selected_mode,
                "selected_mode": self.selected_mode, "target": m.target_station, "epoch": m.mission_epoch,
                "reason": m.reason, "moving": m.moving,
                "active": self.brain is not None and self.brain.mode is self.mode,
                "status": out.status if out else "", "speed_cap": out.speed_cap if out else 0.0,
                "pan": out.pan if out else None,
                "tracks": [asdict(t) for t in self._tracks],
                "candidates": len(self.tracker.all_tracks(self.clock())),
                "last_decision": m.last_decision, "validator": self._validator_result(),
                "self_check": self._self_check or self._checks(st),
                "detector": {**st, "fps": hz, "thresholds_version": self.thresholds_version},
                "session": sid, "events_url": f"/api/routeguard/events?session={sid}" if sid else None,
                "gateway": {"url": cfg.rg_gateway_url, "token_set": bool(device_token())},
                "route_speed": cfg.rg_route_speed,
            }

    def sessions(self, limit: int = 50) -> list[str]:
        if not self.base_dir.is_dir():
            return []
        dirs = [p for p in self.base_dir.iterdir() if p.is_dir() and SESSION_RE.match(p.name)]
        return [p.name for p in sorted(dirs, key=lambda p: p.name, reverse=True)[:limit]]

    def session_dir(self, session: str) -> Path:
        if not isinstance(session, str) or not SESSION_RE.match(session) or ".." in session:
            raise ValueError("bad session id")
        d = self.base_dir / session
        if not d.is_dir():
            raise LookupError(f"no session {session}")
        return d

    def events(self, session: str, limit: int = 500) -> list[dict]:
        """A session's events.jsonl, newest last. Request images are replaced by their count."""
        path = self.session_dir(session) / "events.jsonl"
        ins = self.inspector
        if ins is not None and ins.session_id == session:
            ins.flush(1.0)                  # the live session: include what the writer still holds
        if not path.exists():
            return []
        out = []
        for rec in load_events(path)[-max(1, min(int(limit), 5000)):]:
            d = rec.to_dict()
            if d.get("request") and d["request"].get("images"):
                d["request"] = {**d["request"], "images": f"{len(d['request']['images'])} image(s) omitted"}
            out.append(d)
        return out

    # ------------------------------------------------------------ helpers
    def _client(self, mode: str) -> DecisionClient:
        if self.client_factory is not None:
            return self.client_factory(mode)
        if mode == DecisionMode.A.value:
            return LocalRulesClient()
        cfg = self.store.s
        if not cfg.rg_gateway_url or not gateway_url_ok(cfg.rg_gateway_url):
            raise ValueError(f"Mode {mode} needs the gateway URL (https://...) in the Mission settings")
        if not device_token():
            raise ValueError(f"Mode {mode} needs the RouteGuard device token (Mission settings or "
                             "ROUTEGUARD_DEVICE_TOKEN)")
        client: DecisionClient = GatewayClient(mode, cfg.rg_gateway_url, deadline_s=self.mission.cfg.cloud_deadline_s)
        if mode == DecisionMode.B.value and self.jpeg_source is not None:
            client = JunctionImageClient(client, self.jpeg_source, self._pedestrian_candidate)
        return client

    def _pedestrian_candidate(self) -> bool:
        """Any pedestrian the detector may be seeing now, confirmed or not (privacy, section 14)."""
        with self.lock:
            _, _, dets = self.source.latest()
            return (any(d.label == "pedestrian" for d in dets)
                    or any(t["label"] == "pedestrian" for t in self.tracker.all_tracks(self.clock())))

    def _new_tracker(self) -> None:
        version, thresholds = load_thresholds(self.thresholds_path)
        self.thresholds_version = version
        cfg = TrackerConfig(thresholds=thresholds)
        hz = float(self.source.status().get("hz") or 0.0)
        if hz > 1.0:
            cfg = rescale(cfg, hz)          # same time windows at the measured rate (section 9)
        self.tracker = Tracker(cfg, route_region=self.mission.cfg.route_region)
        self._tracks = []
        self._frame_times.clear()

    def _checks(self, st: dict) -> dict:
        line_ok = bool(self.line_calibrated())
        thresholds_ok = self.thresholds_version != "unknown"
        checks: dict = {"camera": st.get("camera"), "model": st.get("model"),
                        "calibration": line_ok and thresholds_ok}
        if self.mission.mode in (DecisionMode.B.value, DecisionMode.C.value):
            checks["network"] = self._net
        checks["detail"] = {"floor_sensors_calibrated": line_ok,
                            "thresholds": self.thresholds_version if thresholds_ok else "missing (results/thresholds.json "
                                          "-> models/routeguard/thresholds.json)",
                            "detector_note": st.get("note")}
        return checks

    def _start_probe(self, mode: str) -> None:
        self._net_gen += 1
        if mode == DecisionMode.A.value:
            self._net = None
            return
        self._net, gen, url = None, self._net_gen, self.store.s.rg_gateway_url

        def run() -> None:
            try:
                ok = bool(self.probe(url))
            except Exception:   # noqa: BLE001
                ok = False
            if gen == self._net_gen:
                self._net = ok
        threading.Thread(target=run, name="routeguard-probe", daemon=True).start()

    def _validator_result(self) -> str | None:
        reason = self.mission.reason or ""
        if reason.startswith("rejected:"):
            return reason.split(":", 1)[1]
        if reason == "decision_timeout":
            return "timeout"
        return "ok" if self.mission.last_decision else None

    def _sync(self) -> None:
        """E-STOP or another mode took over mid-mission: the mission ends (it is no longer stepped)."""
        b = self.brain
        if b is not None and b.mode is not self.mode and self.mission.state not in (S.IDLE, *TERMINAL):
            self.mission.stop("left RouteGuard mode (E-STOP or mode change)", self.clock())
