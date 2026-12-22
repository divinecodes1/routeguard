"""The control loop: sense -> plan (active mode) -> safety layers -> act.

Safety is a stack of layers applied on top of the active behaviour, highest
priority last (in the spirit of Brooks' subsumption architecture):

  1. behaviour (mode)          what the car wants to do
  2. traffic rules             stop at stop signs, yield to pedestrians (autopilot)
  3. collision guard           speed-dependent stopping distance + time-to-collision
  4. edge guard                grayscale sensors see "air" -> back off
  5. emergency stop            overrides everything

Every intervention is recorded with a reason so the UI and the AI agent can
explain *why* the car did what it did.
"""
from __future__ import annotations

import collections
import logging
import math
import statistics
import threading
import time

from .camera import Camera, camera_blind
from .gps import GpsService, Mission
from .hardware import Hardware
from .modes import AgentMode, Command, Mode, Sensors, build_modes, stopping_distance
from .settings import SettingsStore

log = logging.getLogger(__name__)

LOOP_HZ = 20
MANUAL_TIMEOUT = 0.6       # s without a joystick update -> stop (phone lost Wi-Fi)
TTC_LIMIT = 0.7            # s, brake if a collision is closer than this in time
STOP_SIGN_WAIT = 2.5       # s full stop at a stop sign
STOP_SIGN_IGNORE = 6.0     # s before the same stop sign is obeyed again
EDGE_CONFIRM = 2           # consecutive ticks (100 ms) below the edge threshold before backing off
ECHO_HOLD = 1.0            # s a near obstacle is remembered after its echo vanishes
ECHO_HOLD_RANGE = 80.0     # cm, only obstacles closer than this are held
STUCK_TIME = 2.0           # s of driving forward with a frozen camera image = stuck
STUCK_BACKOFF = 1.0        # s reversing (and turning) after getting stuck
BLIND_REVERSE = -25.0      # % speed for reverse manoeuvres - there is no rear sensor
MOTOR_TEST_MAX = 2.0       # s, longest calibration motor test
PEDESTRIAN_REARM = 1.0     # s a person must be gone before a new "yielding" event
SONAR_FAULT_MANUAL_CAP = 30.0   # % forward speed limit in manual while the sonar is down
NO_DETECTOR_CAP = 20.0     # % autopilot speed limit while the object detector is down
CAMERA_STALE = 2.0         # s without a new front-camera frame = frozen/lost (same as camera.FRAME_STALE_S)
ESTOP_ALLOWED_MODES = ("manual", "charge", "calibrate")


def _finite(value, default: float = 0.0) -> float:
    """float(value), or `default` for NaN/inf. Plain clamping is not enough: max(lo, min(hi, nan))
    returns hi, so a NaN speed would become full throttle."""
    v = float(value)
    return v if math.isfinite(v) else default


class Brain:
    def __init__(self, hw: Hardware, cam: Camera, store: SettingsStore,
                 perception=None, gps: GpsService | None = None,
                 mission: Mission | None = None, speech=None, power=None, places=None) -> None:
        self.hw, self.cam, self.store = hw, cam, store
        self.perception = perception
        self.gps = gps
        self.mission = mission or Mission()
        self.speech = speech
        self.power = power          # BatteryMonitor (None in some tests)
        self.places = places
        self.modes: dict[str, Mode] = build_modes(self.mission)
        self.mode: Mode = self.modes["manual"]
        self.lock = threading.RLock()

        self.estop = False
        self.manual_speed = 0.0
        self.manual_steer = 0.0
        self.manual_time = 0.0
        self.manual_pan = 0.0
        self.manual_tilt = 0.0

        # perception-derived state
        self._dist_hist: collections.deque[float] = collections.deque(maxlen=3)
        self._last_dist: tuple[float, float] | None = None
        self.closing_speed = 0.0
        self.distance: float | None = None

        # safety state
        self._backoff_until = 0.0
        self._edge_ticks = 0               # consecutive ticks the floor sensors saw an edge
        self._edge_reason = "floor sensors see an edge"
        self._fwd_since: float | None = None   # driving forward continuously since
        self._stuck_until = 0.0
        self._stuck_dir = 1
        self._stop_sign_until = 0.0
        self._stop_sign_ignore_until = 0.0
        self._pedestrian_seen = float("-inf")   # last tick a person made us yield
        self._sonar_ok = True
        self._camera_ok = True
        self._camera_stalls = 0            # cam.stalls last seen: a new stall raises an event
        self._detector_warned = False
        self.intervention: dict | None = None      # {layer, reason, t}
        self.interventions: collections.deque[dict] = collections.deque(maxlen=20)

        self._charge_auto = False      # charge mode was entered automatically
        self._charge_auto_done = False # don't re-enter after the user left charge mode
        self._returning_home = False
        self._thermal = "ok"
        self._errors = 0
        self.events: collections.deque[dict] = collections.deque(maxlen=60)
        self._event_id = 0
        self._event_lock = threading.Lock()   # event() is called from the loop, HTTP and battery threads
        self._narrated: dict[str, float] = {}
        self.telemetry: dict = {}
        self.loop_hz = 0.0
        self.started = time.time()
        self._last_tick = None

        self._running = False
        self._thread: threading.Thread | None = None
        self.watchdog = None       # failsafe.LoopWatchdog, set by main(): beaten after every healthy tick

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return                                 # a second loop thread would fight over the motors
        self._running = True
        self._thread = threading.Thread(target=self._run, name="brain", daemon=True)
        self._thread.start()
        self.event("PiCar OS started" + (" (simulation)" if self.hw.simulated else ""))

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        self.hw.stop()

    # ------------------------------------------------------------- reporting
    def event(self, text: str, level: str = "info", say: bool = False, key: str | None = None,
              urgent: bool = False) -> None:
        speak = False
        with self._event_lock:
            self._event_id += 1
            self.events.append({"id": self._event_id, "t": time.time(), "level": level, "text": text})
            if say and self.speech and (self.store.s.narrate or urgent):
                k = key or text
                now = time.monotonic()
                if now - self._narrated.get(k, 0) > 8.0:     # don't repeat the same line constantly
                    self._narrated[k] = now
                    speak = True
        getattr(log, "warning" if level == "warn" else "info")(text)
        if speak:
            self.speech.say(text)

    def _intervene(self, layer: str, reason: str, now: float) -> None:
        if not self.intervention or self.intervention["reason"] != reason:
            self.interventions.append({"layer": layer, "reason": reason, "t": time.time()})
        self.intervention = {"layer": layer, "reason": reason, "t": now}

    # -------------------------------------------------------------- commands
    def battery_event(self, text: str, level: str = "info", say: bool = False) -> None:
        """Callback for the BatteryMonitor: battery news is always spoken."""
        self.event(text, level, say=say, key="battery:" + text[:24], urgent=True)

    @property
    def battery_off(self) -> bool:
        return bool(self.power and self.power.state == "off")

    def set_mode(self, name: str, force: bool = False) -> None:
        if name not in self.modes:
            raise ValueError(f"unknown mode {name!r}")
        with self.lock:
            if self.mode.name == name:
                return
            # force only bypasses the battery check, never the emergency stop:
            # otherwise the car would drive off by itself once it is released
            if self.estop and name not in ESTOP_ALLOWED_MODES:
                raise RuntimeError("Release the emergency stop first")
            if (self.modes[name].autonomous and not force and self.power is not None
                    and self.power.critical):
                raise RuntimeError(f"Battery is critically low ({self.power.soc:.0f}%) - "
                                   "please charge me before using autopilot.")
            if self.mode.name == "charge" or name == "charge":
                self._charge_auto = False
            if name == "manual" and self.mode.name == "charge":
                self._charge_auto_done = True        # user left charge mode: don't force it back
            try:
                self.hw.stop()
            except Exception:  # noqa: BLE001 - finish the switch: the loop stops the motors on its own errors
                log.exception("motor stop failed during mode change")
            self.manual_speed = self.manual_steer = 0.0
            # a stuck back-out belongs to the old mode: switching to Manual (or a battery/E-stop
            # forced switch) must stop the car, not keep reversing blind for up to a second
            self._stuck_until, self._fwd_since = 0.0, None
            self.mode = self.modes[name]
            self.mode.enter(time.monotonic())
            if self.perception:
                self.perception.target_mode = self.mode.vision
                self.perception.lane_enabled = self.mode.lane
                self.perception.high_rate = bool(self.mode.autonomous or self.mode.vision
                                                 or self.mode.lane or self.mode.name == "agent")
                self.perception.paused = self.mode.name == "charge"
            if name != "navigate":
                self._returning_home = False
            if self.mode.autonomous:
                self.event(f"Autopilot engaged: {self.mode.label}.", say=True, key="mode")
            elif not self.mode.hidden:
                self.event(f"Mode: {self.mode.label}")

    def set_estop(self, on: bool) -> None:
        with self.lock:
            self.estop = bool(on)
            # joystick input sent while stopped must not drive the car the moment it is released
            self.manual_speed = 0.0
            if self.estop:
                try:
                    self.hw.stop()
                except Exception:  # noqa: BLE001 - the flag is set: the loop holds speed 0 regardless
                    log.exception("motor stop failed during emergency stop")
                self.set_mode("manual")
            self.event("EMERGENCY STOP" if self.estop else "Emergency stop released",
                       "warn" if self.estop else "info")

    def manual_drive(self, speed: float, steer: float) -> None:
        """speed/steer are -1..1 from the joystick; scaled by settings here."""
        cfg = self.store.s
        speed, steer = _finite(speed), _finite(steer)
        with self.lock:
            self.manual_speed = max(-1.0, min(1.0, speed)) * cfg.max_speed
            self.manual_steer = max(-1.0, min(1.0, steer)) * 30
            self.manual_time = time.monotonic()

    def manual_look(self, pan: float, tilt: float) -> None:
        with self.lock:
            self.manual_pan = max(-90.0, min(90.0, _finite(pan, self.manual_pan)))
            self.manual_tilt = max(-35.0, min(65.0, _finite(tilt, self.manual_tilt)))

    def motor_test(self, seconds: float = 2.0) -> None:
        mode = self.modes["calibrate"]
        with self.lock:
            if self.estop:
                raise RuntimeError("Release the emergency stop first")
            self.set_mode("calibrate")
            seconds = max(0.0, min(_finite(seconds), MOTOR_TEST_MAX))
            mode.motor_test_until = time.monotonic() + seconds  # type: ignore[attr-defined]

    def agent_maneuver(self, speed: float, steer: float, seconds: float) -> AgentMode:
        """Start a timed manoeuvre for the AI agent; returns the mode to poll."""
        if self.estop:
            raise RuntimeError("emergency stop is active")
        cfg = self.store.s
        speed = max(-cfg.max_speed, min(cfg.max_speed, _finite(speed)))
        steer = max(-30.0, min(30.0, _finite(steer)))
        seconds = max(0.1, min(5.0, _finite(seconds, 0.1)))
        self.set_mode("agent")
        mode: AgentMode = self.modes["agent"]  # type: ignore[assignment]
        mode.maneuver(speed, steer, seconds)
        return mode

    # ------------------------------------------------------------------ loop
    def _run(self) -> None:
        period = 1.0 / LOOP_HZ
        ticks, t0 = 0, time.monotonic()
        while self._running:
            start = time.monotonic()
            healthy = False
            try:
                self.tick(start)
                self._errors = 0
                healthy = True
            except Exception as exc:  # noqa: BLE001
                self._errors += 1
                log.exception("control loop error")
                try:
                    self.hw.stop()
                    healthy = True             # the tick failed, but the motors are commanded to stop
                except Exception:  # noqa: BLE001
                    pass
                # telemetry must not keep reporting the last (moving) command: the battery
                # monitor and the UI read the speed from it
                self.telemetry = {**self.telemetry, "speed": 0, "status": f"hardware error: {exc}"}
                if self._errors in (1, 10, 100):
                    self.event(f"Hardware error: {exc}", "warn")
                time.sleep(0.2)
            if healthy and self.watchdog is not None:
                self.watchdog.beat()
            ticks += 1
            if start - t0 >= 2.0:
                self.loop_hz = round(ticks / (start - t0), 1)
                ticks, t0 = 0, start
            time.sleep(max(0.0, period - (time.monotonic() - start)))

    def _filter_distance(self, raw: float | None, now: float) -> float | None:
        """Median-of-3 filter plus a smoothed closing speed (cm/s).

        A near obstacle that suddenly returns no echo has not vanished: the
        ping was deflected (a smooth wall met at an angle) or the obstacle is
        inside the sensor's minimum range. For ECHO_HOLD seconds the last
        distance is kept and extrapolated with the closing speed instead of
        reporting a clear road.
        """
        if raw is not None and not math.isfinite(raw):
            raw = None          # NaN compares False with every gap: it would switch the collision guard off
        if raw is None and self._last_dist is not None:
            last, t = self._last_dist
            if last < ECHO_HOLD_RANGE and now - t < ECHO_HOLD:
                return max(2.0, last - max(self.closing_speed, 0.0) * (now - t))
        if raw is None:
            self._dist_hist.clear()
            self._last_dist = None
            self.closing_speed *= 0.5
            return None
        self._dist_hist.append(raw)
        d = statistics.median(self._dist_hist)
        if self._last_dist is not None:
            dt = now - self._last_dist[1]
            if dt > 0:
                inst = (self._last_dist[0] - d) / dt
                self.closing_speed = 0.7 * self.closing_speed + 0.3 * max(-200.0, min(200.0, inst))
        self._last_dist = (d, now)
        return d

    def _stuck_guard(self, cmd: Command, mode: Mode, now: float) -> str | None:
        if now < self._stuck_until:
            cmd.speed, cmd.steer = BLIND_REVERSE, -30.0 * self._stuck_dir
            self._intervene("stuck", "camera image stopped changing while driving forward", now)
            return "stuck - backing out"
        if not (mode.autonomous and cmd.speed > 0 and self.perception):
            self._fwd_since = None
            return None
        if self._fwd_since is None:
            self._fwd_since = now
        static = getattr(self.perception, "scene_static", None)
        if now - self._fwd_since >= STUCK_TIME and static and static(STUCK_TIME):
            self._fwd_since = None
            self._stuck_until = now + STUCK_BACKOFF
            self._stuck_dir = -self._stuck_dir          # try the other side next time
            self.event("I'm not moving - something is in the way. Backing out.", "warn",
                       say=True, key="stuck")
            return self._stuck_guard(cmd, mode, now)
        return None

    def tick(self, now: float) -> None:
        cfg = self.store.s
        distance = self._filter_distance(self.hw.distance(), now)
        self.distance = distance
        gray = self.hw.grayscale()
        line = self.hw.line_status(gray)
        cliff = self.hw.is_cliff(gray)
        power = self.power.status() if self.power else {}
        self._battery_policy(power, now)
        p = self.perception
        if p and getattr(p, "thermal", "ok") != self._thermal:
            self._thermal = p.thermal
            t = p.cpu_temp or 0
            msg = {"hot": f"CPU is very hot ({t:.0f} C) - object detection paused to cool down. "
                          "A fan or heatsink on the Pi 5 fixes this.",
                   "warm": f"CPU is warm ({t:.0f} C) - vision slowed down.",
                   "ok": "CPU temperature back to normal - full vision restored."}[p.thermal]
            self.event(msg, "warn" if p.thermal != "ok" else "info")
        sonar_ok = bool(getattr(self.hw, "sonar_ok", True))
        detector_ok = bool(getattr(p, "detector_healthy", True)) if p else True
        # fresh results only: after a camera freeze the last target/lane would be followed forever
        target = (p.fresh_target() if hasattr(p, "fresh_target") else p.target) \
            if p and p.target_mode else None
        objects = p.fresh_objects() if p else []
        lane = (p.fresh_lane() if hasattr(p, "fresh_lane") else p.lane) if p else None
        # the shared rule (camera.camera_blind): stalled, no new frame for CAMERA_STALE s, or a real
        # camera that is not open. Perception drops its results on the same rule a bit earlier
        # (Perception.CAMERA_STALE), so whenever this caps the speed, no stale target/lane is left.
        camera_ok = not camera_blind(self.cam, CAMERA_STALE)
        stalls = getattr(self.cam, "stalls", 0)
        stalls = stalls if isinstance(stalls, int) else 0
        fix = self.gps.current() if self.gps else None
        heading = self.gps.heading()[0] if self.gps else None

        with self.lock:
            mode = self.mode
            if now - self.manual_time > MANUAL_TIMEOUT:
                self.manual_speed = 0.0   # keep steering, but stop moving
            s = Sensors(now, distance, gray, line, cliff, target,
                        self.manual_speed, self.manual_steer, self.manual_pan, self.manual_tilt,
                        objects, lane, fix, heading, self.closing_speed)
            cmd: Command = mode.step(s, cfg)
            # every guard below compares `cmd.speed > 0`, which is False for NaN - and the
            # hardware clamp turns NaN into full speed. A broken command means stop.
            if not (math.isfinite(cmd.speed) and math.isfinite(cmd.steer)):
                log.error("mode %s returned a non-finite command (%r, %r) - stopping",
                          mode.name, cmd.speed, cmd.steer)
                cmd.speed, cmd.steer = 0.0, 0.0
            if cmd.pan is not None and not math.isfinite(cmd.pan):
                cmd.pan = None
            if cmd.tilt is not None and not math.isfinite(cmd.tilt):
                cmd.tilt = None
            status = cmd.status
            if cmd.event:
                self.event(cmd.event, say=True, key=cmd.event.split(" ")[0])
            self.intervention = None

            # ---------------- 2. traffic rules (autonomous modes) ----------
            if cfg.traffic_rules and mode.autonomous and cmd.speed > 0:
                status = self._traffic_rules(cmd, objects, now) or status
                # without a working detector stop signs and people go unseen
                if not detector_ok and cmd.speed > NO_DETECTOR_CAP:
                    cmd.speed = NO_DETECTOR_CAP
                    status = "object detector unavailable - driving slowly"
                    self._intervene("traffic", "object detector unavailable - driving slowly", now)
            if not detector_ok and cfg.traffic_rules and mode.autonomous and not self._detector_warned:
                self._detector_warned = True
                self.event("Object detector unavailable - I can't see stop signs or people, "
                           "driving slowly.", "warn")
            elif detector_ok and self._detector_warned:
                self._detector_warned = False
                self.event("Object detector working again - traffic rules restored.")

            # ---------------- 2a. frozen camera ----------------------------
            # The front camera can freeze without an error. That blinds the detector and the
            # stuck guard (which then never fires), so autopilots crawl as without a detector.
            if stalls > self._camera_stalls:
                self.event(f"Front camera stalled - reconnecting it (stall {stalls} since start).", "warn")
            self._camera_stalls = stalls
            if camera_ok != self._camera_ok:
                self._camera_ok = camera_ok
                if camera_ok:
                    self.event("Front camera delivering frames again.")
                else:
                    self.event("Front camera not delivering frames - autopilot speed limited.", "warn")
            if not camera_ok and mode.autonomous and cmd.speed > NO_DETECTOR_CAP:
                cmd.speed = NO_DETECTOR_CAP
                status = "camera frozen - driving slowly"
                self._intervene("sensor", "front camera delivers no new frames - speed limited", now)

            # ---------------- 3. collision guard ---------------------------
            # The hard stopping-distance stop applies to every mode (the
            # manual joystick only when the obstacle brake is enabled).
            # Modes that back away by themselves return a negative speed.
            guard = cfg.obstacle_brake or mode.name != "manual"
            if guard and cmd.speed > 0 and distance is not None:
                need = stopping_distance(cfg, cmd.speed)
                ttc = distance / self.closing_speed if self.closing_speed > 5 else None
                if distance < need:
                    cmd.speed = 0.0
                    status = f"collision guard: {distance:.0f} cm < {need:.0f} cm"
                    self._intervene("collision", f"obstacle {distance:.0f} cm ahead", now)
                elif cfg.ttc_brake and ttc is not None and ttc < TTC_LIMIT and distance < cfg.safe_distance * 1.5:
                    cmd.speed = 0.0
                    status = f"collision guard: impact in {ttc:.1f} s"
                    self._intervene("collision", f"closing fast - {ttc:.1f} s to impact", now)

            # ---------------- 3a. ultrasonic fault -------------------------
            # A dead sonar reports "nothing ahead": fail closed instead.
            if sonar_ok != self._sonar_ok:
                self._sonar_ok = sonar_ok
                if sonar_ok:
                    self.event("Ultrasonic sensor working again.")
                else:
                    self.event("Ultrasonic sensor not responding - autonomous driving blocked", "warn")
            if not sonar_ok and cmd.speed > 0:
                if mode.name == "manual":
                    if cmd.speed > SONAR_FAULT_MANUAL_CAP:
                        cmd.speed = SONAR_FAULT_MANUAL_CAP
                        self._intervene("sensor", "ultrasonic sensor not responding - speed limited", now)
                else:
                    cmd.speed = 0.0
                    status = "ultrasonic sensor not responding"
                    self._intervene("sensor", "ultrasonic sensor not responding", now)

            # ---------------- 4. edge guard --------------------------------
            # a single dark reading (a stain, a tape seam) is not an edge
            self._edge_ticks = self._edge_ticks + 1 if cliff else 0
            if cfg.cliff_guard and mode.cliff_guard and self._edge_ticks >= EDGE_CONFIRM \
                    and cmd.speed > 0 and now >= self._backoff_until:
                self._backoff_until = now + 0.5
                ref = "/".join(f"{v:.0f}" for v in self.hw.cliff_reference)
                self._edge_reason = (f"floor sensors read {'/'.join(map(str, gray))}, "
                                     f"edge threshold {ref}")
                self.event("Edge detected - backing away", "warn", say=True, key="edge")
                log.warning("edge: %s", self._edge_reason)
            if now < self._backoff_until:
                cmd.speed, cmd.steer = BLIND_REVERSE, 0.0
                status = "edge detected - backing away"
                self._intervene("edge", self._edge_reason, now)

            # ---------------- 4a. stuck guard ------------------------------
            # The last line of defence for obstacles the ultrasonic misses (a
            # wall met at an angle, soft or thin things): if an autonomous mode
            # has been driving forward but the camera image has not changed,
            # the car is pushing against something.
            status = self._stuck_guard(cmd, mode, now) or status

            # ---------------- 4b. battery saver ------------------------------
            if power.get("critical") and abs(cmd.speed) > 40:
                cmd.speed = 40.0 if cmd.speed > 0 else -40.0
                self._intervene("battery", f"battery critical ({power.get('soc')}%) - speed limited", now)
            if mode.name == "charge":
                if power.get("state") == "full":
                    status = "fully charged - you can unplug me"
                elif power.get("charging"):
                    eta = power.get("to_full_min")
                    status = f"charging - {power.get('soc')}%" + (f", about {eta} min to full" if eta else "")
                else:
                    status = f"parked - {power.get('soc', '?')}% (no charger detected)"

            # ---------------- 5. emergency stop ----------------------------
            if self.estop:
                cmd.speed, status = 0.0, "EMERGENCY STOP"
                self._intervene("estop", "emergency stop is active", now)

            pan = cmd.pan if cmd.pan is not None else self.manual_pan
            tilt = cmd.tilt if cmd.tilt is not None else self.manual_tilt

            # still under the brain lock (order brain.lock -> hw.lock, as in
            # set_estop), so an E-stop can't slip in before this command
            self.hw.drive(cmd.speed, cmd.steer)
            self.hw.look(pan, tilt)
        if self.gps:
            dt = 0.05 if self._last_tick is None else min(0.2, now - self._last_tick)
            self.gps.motion_step(cmd.speed, cmd.steer, dt)   # sim fix + GPS-track heading
        self._last_tick = now

        nav = self.modes["navigate"]
        self.telemetry = {
            "mode": mode.name,
            "status": status,
            "estop": self.estop,
            "speed": round(cmd.speed),
            "steer": round(cmd.steer, 1),
            "pan": round(pan, 1),
            "tilt": round(tilt, 1),
            "distance": round(distance, 1) if distance is not None else None,
            "closing_speed": round(self.closing_speed, 1),
            "sonar_ok": sonar_ok,
            "camera_ok": camera_ok,
            "stopping_distance": round(stopping_distance(cfg, max(cmd.speed, 0)), 1),
            "grayscale": gray,
            "line": line,
            "cliff": cliff,
            "battery": power.get("voltage"),
            "battery_soc": power.get("soc"),
            "battery_low": bool(power.get("low")),
            "battery_off": self.battery_off,
            "power": power,
            "intervention": {k: v for k, v in self.intervention.items() if k != "t"} if self.intervention else None,
            "nav": getattr(nav, "wp_status", {}) if mode.name == "navigate" else {},
            "loop_hz": self.loop_hz,
        }

    def _battery_policy(self, power: dict, now: float) -> None:
        """Charge-mode automation, critical-battery protection and return-to-charger."""
        if not power:
            return
        cfg = self.store.s
        mode = self.mode
        charging = power.get("charging")
        # automatic charge mode: only from manual, when nobody is driving, and only once the voltage
        # has proven a charger - a false detection must not pause the car (or switch protection off)
        if charging and power.get("charge_confirmed", True) and cfg.auto_charge_mode and not self._charge_auto_done and mode.name == "manual" \
                and not self.estop and now - self.manual_time > 3.0:
            self.set_mode("charge")
            self._charge_auto = True
            self.event("Charge mode: motors and vision paused while I charge.")
        if not charging:
            self._charge_auto_done = False
            if mode.name == "charge" and self._charge_auto and power.get("state") != "full":
                self.set_mode("manual")
                self.event("Charger removed - leaving charge mode.")
        # critical battery: stop autopilot, optionally head to the charger by GPS
        if power.get("critical") and mode.autonomous and not self._returning_home:
            if cfg.auto_return_home and self._start_return_home():
                return
            self.set_mode("manual")
            self.event("Autopilot stopped: battery critical.", "warn")

    def _start_return_home(self) -> bool:
        if self.estop:
            return False
        place = None
        if self.places:
            place = self.places.find("charger") or self.places.find("home")
        fix = self.gps.current() if self.gps else None
        if not place or fix is None:
            return False
        self.mission.set([{"lat": place["lat"], "lon": place["lon"], "name": place["name"]}])
        self._returning_home = True
        self.set_mode("navigate", force=True)
        self.event(f"Battery critical - driving back to {place['name']} to charge.", "warn", say=True, urgent=True)
        return True

    def return_home(self) -> str:
        """User-requested drive to the saved place 'charger' (or 'home')."""
        if self.estop:
            raise RuntimeError("Release the emergency stop first")
        if not self._start_return_home():
            raise RuntimeError("Save a place called 'charger' or 'home' on the Map, and make sure GPS has a fix.")
        return self.mission.current()["name"]

    def _traffic_rules(self, cmd: Command, objects, now: float) -> str | None:
        """Stop-sign and pedestrian handling. Mutates cmd; returns a status or None."""
        if now < self._stop_sign_until:
            cmd.speed = 0.0
            self._intervene("traffic", "stopped at a stop sign", now)
            return f"stop sign - waiting {self._stop_sign_until - now:.1f} s"
        for d in objects:
            ahead = abs(d.cx) < 0.6
            if d.label == "stop sign" and d.width > 0.12 and ahead and now > self._stop_sign_ignore_until:
                self._stop_sign_until = now + STOP_SIGN_WAIT
                self._stop_sign_ignore_until = now + STOP_SIGN_WAIT + STOP_SIGN_IGNORE
                cmd.speed = 0.0
                self.event("Stop sign. Coming to a full stop.", say=True, key="stopsign")
                self._intervene("traffic", "stop sign ahead", now)
                return "stop sign - full stop"
            if d.label == "person" and ahead and d.height > 0.45:
                cmd.speed = 0.0
                if now - self._pedestrian_seen > PEDESTRIAN_REARM:   # once per encounter
                    self.event("Pedestrian ahead. Yielding.", say=True, key="pedestrian")
                self._pedestrian_seen = now
                self._intervene("traffic", f"yielding to a person ({d.score:.0%})", now)
                return "yielding to pedestrian"
        return None
