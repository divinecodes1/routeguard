"""Teleop dataset recorder: drive the car by hand, record what it saw, sensed and did.

Builds training data for the VLA pilot (and for a small on-car student policy). While you drive
in Manual mode, every control tick (default 10 Hz) stores:

  front camera   JPEG (front/<step>.jpg)
  rear camera    JPEG (rear/<step>.jpg), if the car has one
  ultrasonic     filtered distance (cm, None = nothing in range), closing speed, sensor health
  grayscale      the three raw channels, line state and the edge (cliff) flag
  action         the command the car actually EXECUTED after the safety layers (speed %, steer deg,
                 camera pan/tilt deg) - this is what a policy learns - plus the joystick command
                 (operator intent) and any safety intervention, so overridden steps can be filtered

Layout, one folder per episode (data/teleop/<episode_id>/):
  episode.json   task instruction, operator, scene tags, rate, result, counts
  steps.jsonl    one JSON line per step (see Step below)
  front/000000.jpg, rear/000000.jpg

Why these choices (research_notes/vla-small-robot-cars/data_training_small_cars.md):
log at the control rate with the executed command, not only at model-query times; about 50
episodes per task to start; an "erase last seconds" button and idle skipping as in DonkeyCar,
because clean, consistent driving matters more than volume. training/vla/convert_to_lerobot.py
turns the episodes into a LeRobot v3 dataset.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .settings import DATA_DIR

log = logging.getLogger("picar.teleop")

TELEOP_DIR = DATA_DIR / "teleop"
RESULTS = ("success", "failure", "discard")
MIN_FREE_BYTES = 200 * 1024 * 1024    # stop writing steps below this much free disk (keep the OS alive)
DISK_CHECK_S = 2.0
STALE_CAM_S = 2.0                     # a camera with no new frame for this long (while recording) has frozen


@dataclass
class Step:
    step: int
    t: float                          # seconds since episode start (monotonic)
    t_wall: float
    # observation
    front: str | None                 # relative image path, None if no fresh frame
    rear: str | None
    front_seq: int | None             # camera frame counters, to spot stale/duplicated frames
    rear_seq: int | None
    ultrasonic_cm: float | None
    closing_speed: float | None       # cm/s towards the obstacle
    sonar_ok: bool
    grayscale: list[int]
    line: list[int]                   # [left, centre, right], 1 = on the line
    cliff: bool
    battery_soc: float | None
    battery_v: float | None
    gps: dict | None                  # {lat, lon, accuracy_m, speed_mps, course_deg, source}, None = no fresh fix
    heading_deg: float | None         # car heading (compass or GPS course), None = unknown
    heading_src: str | None
    detections: list | None           # IMX500 on-sensor objects [[label, score, [x0,y0,x1,y1]], ...], None = no AI model
    loop_hz: float | None             # safety loop rate, to spot an overloaded Pi
    # action (executed, after safety layers)
    speed: float                      # % of top speed, negative = reverse
    steer: float                      # degrees, -30 left .. +30 right
    pan: float
    tilt: float
    # operator intent and context
    joy_speed: float                  # joystick command before safety layers
    joy_steer: float
    mode: str
    intervention: str | None          # "<layer>: <reason>" when a safety layer changed the command
    estop: bool


@dataclass
class Episode:
    episode_id: str
    task: str                         # natural-language instruction, e.g. "drive to the red box"
    operator: str = ""
    scene: str = ""                   # e.g. "lab-floor", "demo-room"
    lighting: str = ""
    notes: str = ""
    rate_hz: float = 10.0
    image_width: int = 320
    started: float = 0.0              # unix time
    duration_s: float = 0.0
    steps: int = 0
    front_frames: int = 0
    rear_frames: int = 0
    skipped_idle: int = 0
    erased: int = 0
    result: str | None = None         # success | failure | discard (set when the episode ends)
    software: dict = field(default_factory=dict)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "episode"


class TeleopRecorder:
    """Records manual-driving episodes in a background thread. One episode at a time."""

    def __init__(self, brain, front_cam=None, rear_cam=None, base_dir: Path | str = TELEOP_DIR,
                 clock=time.monotonic, wall=time.time) -> None:
        self.brain, self.front_cam, self.rear_cam = brain, front_cam, rear_cam
        self.base_dir = Path(base_dir)
        self.clock, self.wall = clock, wall
        self.lock = threading.Lock()
        self._meta_lock = threading.Lock()   # one episode.json writer at a time: they share the .tmp file
        self.episode: Episode | None = None
        self.dir: Path | None = None
        self._steps_f = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._t0 = 0.0
        self._last_seq = {"front": None, "rear": None}
        self._idle_since: float | None = None
        self.skip_idle_s = 2.0            # drop steps after the car has been still this long
        self.require_manual = True
        self.last_error: str | None = None
        self.min_free_bytes = MIN_FREE_BYTES
        self._disk_t = -1e9
        self._disk_ok = True
        self._rate_hz = 10.0
        self._fresh_t = {"front": 0.0, "rear": 0.0}   # clock time of each camera's last new frame
        self._stale: set[str] = set()

    # ------------------------------------------------------------- control
    @property
    def recording(self) -> bool:
        return self.episode is not None

    def start(self, task: str, operator: str = "", scene: str = "", lighting: str = "", notes: str = "",
              rate_hz: float = 10.0, image_width: int = 320) -> Episode:
        task = " ".join(str(task).split())
        if not task:
            raise ValueError("give the episode a task instruction, e.g. 'drive to the red box'")
        try:
            rate_hz = float(rate_hz)
            image_width = int(float(image_width))
        except (TypeError, ValueError):
            raise ValueError("rate_hz and image_width must be numbers") from None
        if rate_hz != rate_hz:                                   # NaN
            raise ValueError("rate_hz must be a number")
        rate_hz = max(1.0, min(20.0, rate_hz))                   # the control loop runs at 20 Hz
        image_width = int(max(160, min(640, image_width)))
        with self.lock:                  # check and claim atomically: two app requests can't both start
            if self.episode is not None:
                raise RuntimeError("already recording - stop the current episode first")
            now_wall = self.wall()
            base_id = time.strftime("%Y%m%d-%H%M%S", time.localtime(now_wall)) + "-" + _slug(task)
            ep_id, n = base_id, 1
            while (self.base_dir / ep_id).exists():       # same task in the same second: never append
                n += 1                                     # to (and corrupt) another episode's steps
                ep_id = f"{base_id}-{n}"
            d = self.base_dir / ep_id
            (d / "front").mkdir(parents=True, exist_ok=True)
            if self.rear_cam is not None:
                (d / "rear").mkdir(exist_ok=True)
            steps_f = open(d / "steps.jsonl", "a", encoding="utf-8")   # fails before any state changes
            ep = Episode(ep_id, task, operator.strip(), scene.strip(), lighting.strip(), notes.strip(),
                         rate_hz, image_width, now_wall, software={"recorder": 1})
            self.episode, self.dir, self._steps_f = ep, d, steps_f
            self._t0 = self.clock()
            self._last_seq = {"front": None, "rear": None}
            self._idle_since = None
            self.last_error = None
            self._disk_t = -1e9
            self._fresh_t = {"front": self._t0, "rear": self._t0}
            self._stale = set()
        self._write_meta()
        # a fresh event per episode: a previous loop that outlived stop()'s join (SD card stall) keeps
        # its own set event and exits, instead of being revived to record this episode a second time
        self._stop = threading.Event()
        self._rate_hz = rate_hz
        self._thread = threading.Thread(target=self._run, name="teleop-recorder", daemon=True)
        self._thread.start()
        log.info("recording episode %s: %s", ep_id, task)
        return ep

    def stop(self, result: str = "success", notes: str = "") -> Episode | None:
        """End the episode. result: success | failure | discard (discard deletes it)."""
        if result not in RESULTS:
            raise ValueError(f"result must be one of {RESULTS}")
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        with self.lock:
            ep, d = self.episode, self.dir
            if ep is None:
                return None
            if self._steps_f:
                self._steps_f.close()
                self._steps_f = None
            ep.duration_s = round(self.clock() - self._t0, 2)
            ep.result = result
            if notes:
                ep.notes = (ep.notes + " | " + notes.strip()).strip(" |")
            self.episode, self.dir = None, None
        if result == "discard":
            shutil.rmtree(d, ignore_errors=True)
            log.info("discarded episode %s", ep.episode_id)
        else:
            self._write_meta(ep, d)
            log.info("saved episode %s (%d steps, %s)", ep.episode_id, ep.steps, result)
        return ep

    def erase_last(self, seconds: float = 5.0) -> int:
        """Delete the last `seconds` of the running episode (a mistake you want gone). Returns steps removed."""
        with self.lock:
            ep, d = self.episode, self.dir
            if ep is None or self._steps_f is None:
                return 0
            seconds = float(seconds)
            if seconds != seconds:                    # NaN would erase nothing silently
                raise ValueError("seconds must be a number")
            self._steps_f.flush()
            path = d / "steps.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            cutoff = (self.clock() - self._t0) - max(0.0, seconds)
            keep, drop = [], []
            for line in lines:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    t = float(rec["t"])
                except (ValueError, KeyError, TypeError):
                    continue                          # a torn line (disk full / power cut): drop it
                (drop if t >= cutoff else keep).append((line, rec))
            for _, rec in drop:
                for key in ("front", "rear"):
                    if rec.get(key):
                        (d / rec[key]).unlink(missing_ok=True)
                        ep.front_frames -= key == "front"
                        ep.rear_frames -= key == "rear"
            # rewrite atomically: a power cut mid-erase must not lose the whole episode
            tmp = d / "steps.jsonl.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("".join(x + "\n" for x, _ in keep))
                f.flush()
                os.fsync(f.fileno())
            self._steps_f.close()
            try:
                os.replace(tmp, path)
            finally:
                self._steps_f = open(path, "a", encoding="utf-8")   # never leave a closed file behind
            ep.steps -= len(drop)
            ep.erased += len(drop)
        self._write_meta()
        return len(drop)

    def status(self) -> dict:
        ep = self.episode
        out = {"recording": ep is not None, "error": self.last_error,
               "rear_camera": self.rear_cam is not None, "dir": str(self.base_dir)}
        if ep:
            out.update(episode_id=ep.episode_id, task=ep.task, steps=ep.steps,
                       seconds=round(self.clock() - self._t0, 1), front_frames=ep.front_frames,
                       rear_frames=ep.rear_frames, skipped_idle=ep.skipped_idle, rate_hz=ep.rate_hz,
                       stale_cameras=sorted(self._stale))
        return out

    # ------------------------------------------------------------- loop
    def _run(self) -> None:
        stop_evt = self._stop                 # this episode's event (start() made it before this thread)
        period = 1.0 / self._rate_hz          # not self.episode: stop() may already have cleared it
        if self.rear_cam is not None:
            try:
                self.rear_cam._demand(wait=2.0)       # wake the on-demand rear camera before step 0
            except Exception as exc:  # noqa: BLE001
                log.warning("rear camera did not start: %s", exc)
        nxt = self.clock()
        while not stop_evt.is_set():
            try:
                self.record_step()
            except Exception as exc:  # noqa: BLE001 - never take the car down for a log
                self.last_error = f"{exc.__class__.__name__}: {exc}"
                log.exception("recorder step failed")
            nxt += period
            delay = nxt - self.clock()
            if delay < -period:                       # fell behind (slow SD card): don't burst
                nxt = self.clock()
                delay = 0
            stop_evt.wait(max(0.0, delay))

    def record_step(self) -> bool:
        """Record one step now. Returns False if it was skipped (not manual, idle)."""
        b = self.brain
        tel = dict(getattr(b, "telemetry", {}) or {})
        mode = str(tel.get("mode", getattr(getattr(b, "mode", None), "name", "")))
        with getattr(b, "lock", threading.Lock()):
            joy_speed = float(getattr(b, "manual_speed", 0.0))
            joy_steer = float(getattr(b, "manual_steer", 0.0))
        speed = float(tel.get("speed") or 0.0)
        gps, heading, heading_src = self._gps(b)
        detections = self._detections()
        now = self.clock()
        with self.lock:
            ep, d = self.episode, self.dir
            if ep is None:
                return False
            if self.require_manual and mode != "manual":
                return False
            moving = abs(speed) > 0.5 or abs(joy_speed) > 0.5
            if moving:
                self._idle_since = None
            else:
                self._idle_since = self._idle_since if self._idle_since is not None else now
                if now - self._idle_since > self.skip_idle_s:
                    ep.skipped_idle += 1
                    return False
            if not self._disk_space_ok(d, now):
                return False
            n = ep.steps
            front, fseq = self._save_frame(self.front_cam, "front", n, ep.image_width, d)
            rear, rseq = self._save_frame(self.rear_cam, "rear", n, ep.image_width, d)
            ep.front_frames += front is not None
            ep.rear_frames += rear is not None
            self._check_stale(now, front, rear)
            iv = tel.get("intervention")
            step = Step(
                step=n, t=round(now - self._t0, 3), t_wall=round(self.wall(), 3),
                front=front, rear=rear, front_seq=fseq, rear_seq=rseq,
                ultrasonic_cm=tel.get("distance"), closing_speed=tel.get("closing_speed"),
                sonar_ok=bool(tel.get("sonar_ok", True)), grayscale=list(tel.get("grayscale") or []),
                line=list(tel.get("line") or []), cliff=bool(tel.get("cliff", False)),
                battery_soc=tel.get("battery_soc"), battery_v=tel.get("battery"),
                gps=gps, heading_deg=heading, heading_src=heading_src, detections=detections,
                loop_hz=tel.get("loop_hz"),
                speed=speed, steer=float(tel.get("steer") or 0.0),
                pan=float(tel.get("pan") or 0.0), tilt=float(tel.get("tilt") or 0.0),
                joy_speed=round(joy_speed, 1), joy_steer=round(joy_steer, 1), mode=mode,
                intervention=f"{iv.get('layer')}: {iv.get('reason')}" if isinstance(iv, dict) else None,
                estop=bool(tel.get("estop", False)))
            self._steps_f.write(json.dumps(asdict(step)) + "\n")
            self._steps_f.flush()                     # a battery cut loses at most one step
            ep.steps += 1
            steps = ep.steps
        if steps % 50 == 0:
            self._write_meta()
        return True

    def _check_stale(self, now: float, front: str | None, rear: str | None) -> None:
        """Flag a camera that has stopped delivering new frames. Measured at recorded steps only, so idle
        skipping is not a stall: a camera that freezes without an error would otherwise leave an episode
        with one front image for hundreds of steps (seen on the car; the converter then skips it)."""
        for name, cam, img in (("front", self.front_cam, front), ("rear", self.rear_cam, rear)):
            if cam is None:
                continue
            if img is not None:
                self._fresh_t[name] = now
                if name in self._stale:
                    self._stale.discard(name)
                    log.info("teleop recorder: %s camera delivers frames again", name)
            elif now - self._fresh_t[name] > STALE_CAM_S and name not in self._stale:
                self._stale.add(name)
                log.warning("teleop recorder: %s camera has sent no new frame for %.0f s - check it",
                            name, now - self._fresh_t[name])

    def _disk_space_ok(self, d: Path, now: float) -> bool:
        """False (and last_error set) while the disk is nearly full: a full SD card corrupts the step
        log, leaves half-written JPEGs and can take down the OS itself. Checked every DISK_CHECK_S."""
        if now - self._disk_t >= DISK_CHECK_S:
            self._disk_t = now
            try:
                free = shutil.disk_usage(d).free
            except OSError:
                free = None
            ok = free is None or free >= self.min_free_bytes
            if not ok and self._disk_ok:
                log.error("teleop recorder: disk almost full (%d MB free) - not recording steps", free // 2**20)
            if not ok:
                self.last_error = f"disk almost full ({free // 2**20} MB free) - recording paused"
            elif not self._disk_ok and self.last_error and self.last_error.startswith("disk almost full"):
                self.last_error = None
            self._disk_ok = ok
        return self._disk_ok

    @staticmethod
    def _gps(brain) -> tuple[dict | None, float | None, str | None]:
        g = getattr(brain, "gps", None)
        if g is None:
            return None, None, None
        try:
            f = g.current()
            heading, src = g.heading()
        except Exception:  # noqa: BLE001 - a GPS hiccup must not stop recording
            return None, None, None
        fix = None if f is None else {"lat": round(f.lat, 7), "lon": round(f.lon, 7), "accuracy_m": f.accuracy,
                                      "speed_mps": f.speed, "course_deg": f.course, "source": f.source}
        return fix, (round(heading, 1) if heading is not None else None), (src if heading is not None else None)

    def _detections(self) -> list | None:
        """Objects from the IMX500's on-sensor model, if one is loaded and its result is fresh (< 0.5 s)."""
        cam = self.front_cam
        if cam is None or not getattr(cam, "ai_model", None):
            return None
        if time.monotonic() - float(getattr(cam, "ai_t", 0.0) or 0.0) > 0.5:
            return []
        return [[label, round(float(score), 3), [round(v, 4) for v in box]]
                for label, score, box in list(getattr(cam, "ai_detections", []) or [])]

    def _save_frame(self, cam, name: str, n: int, width: int, d: Path) -> tuple[str | None, int | None]:
        """Encode the newest frame if it is new since the last step (stale frames are not repeated)."""
        if cam is None:
            return None, None
        if getattr(cam, "on_demand", False):
            cam._demand_t = time.monotonic()          # keep an on-demand camera streaming
        seq, frame = cam.frame_with_seq()
        if frame is None or seq == self._last_seq[name]:
            return None, seq if frame is not None else None
        self._last_seq[name] = seq
        import cv2                                    # lazy: keeps the module importable anywhere
        h, w = frame.shape[:2]
        if w != width:
            frame = cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None, seq
        rel = f"{name}/{n:06d}.jpg"
        tmp = d / (rel + ".tmp")
        try:
            tmp.write_bytes(buf.tobytes())
            os.replace(tmp, d / rel)
        except OSError:
            tmp.unlink(missing_ok=True)                # no half-written JPEGs left behind (disk full)
            raise
        return rel, seq

    def _write_meta(self, ep: Episode | None = None, d: Path | None = None) -> None:
        running = ep is None                           # an update of the running episode, not stop()'s final one
        with self.lock:
            ep = ep or self.episode
            d = d or self.dir
            if ep is None or d is None:
                return
            data = json.dumps(asdict(ep), indent=2)
        with self._meta_lock:      # the loop (every 50 steps), erase_last and stop() can all write it
            if running and self.episode is not ep:
                return                                 # ended meanwhile: never overwrite the final result
            tmp = d / "episode.json.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())                   # the rename must never expose an empty file
            os.replace(tmp, d / "episode.json")


def list_episodes(base_dir: Path | str = TELEOP_DIR) -> list[dict]:
    """Saved episodes, newest first (for the app and for dataset QA)."""
    out = []
    for meta in sorted(Path(base_dir).glob("*/episode.json"), reverse=True):
        try:
            out.append(json.loads(meta.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out
