"""Perception: object detection, lane detection and target tracking.

Runs in its own thread on the newest camera frame, so a slow detector never
lowers the video frame rate. Results are plain dataclasses with normalised
image coordinates (0..1, origin top-left) so the UI can draw them as an AR
overlay and the planner can reason about them.

Detector: SSD-MobileNet v1 (COCO, 300x300, uint8 TFLite) - the model that
ships with SunFounder's vilib at /opt/vilib/detect.tflite.
"""
from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .camera import camera_blind
from .vision import Target, Vision

log = logging.getLogger(__name__)

DETECT_MODEL = Path("/opt/vilib/detect.tflite")
DETECT_LABELS = Path("/opt/vilib/coco_labels.txt")
# Objects the planner cares about; everything else is still shown in the UI.
RELEVANT = {"person", "stop sign", "traffic light", "car", "bicycle", "dog", "cat",
            "chair", "bottle", "cup", "sports ball", "teddy bear", "backpack"}
HFOV_DEG = 62.0   # OV5647 horizontal field of view
# Mean absolute grey-level change (0..255) between consecutive 80x60 frames.
# Measured on the car: ~0.15 standing still; driving forward is well above 1.
STATIC_DIFF = 0.6


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]   # x0, y0, x1, y1 (0..1)

    @property
    def cx(self) -> float:          # -1 (left) .. 1 (right)
        return (self.box[0] + self.box[2]) - 1.0

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    def to_dict(self) -> dict:
        return {"label": self.label, "score": round(self.score, 2),
                "box": [round(v, 3) for v in self.box]}


@dataclass
class Lane:
    offset: float          # -1 (line is left) .. 1 (line is right) at the bottom of the ROI
    angle: float           # deg, + means the line leans right going away from the car
    confidence: float      # 0..1
    points: list[list[float]] = field(default_factory=list)   # polyline (normalised) for the UI

    def to_dict(self) -> dict:
        return {"offset": round(self.offset, 3), "angle": round(self.angle, 1),
                "confidence": round(self.confidence, 2), "points": self.points}


class ObjectDetector:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.ok = False
        self.error: str | None = None
        try:
            from tflite_runtime.interpreter import Interpreter
            self.labels = self._labels(DETECT_LABELS)
            self.it = Interpreter(str(DETECT_MODEL), num_threads=2)
            self.it.allocate_tensors()
            inp = self.it.get_input_details()[0]
            self.input_index = inp["index"]
            self.size = (int(inp["shape"][2]), int(inp["shape"][1]))
            self.outputs = [d["index"] for d in self.it.get_output_details()]
            self.ok = True
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            log.warning("object detector unavailable: %s", exc)

    @staticmethod
    def _labels(path: Path) -> dict[int, str]:
        out = {}
        for line in path.read_text().splitlines():
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                out[int(parts[0])] = parts[1].strip()
        return out

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if not self.ok:
            return []
        img = cv2.cvtColor(cv2.resize(frame_bgr, self.size), cv2.COLOR_BGR2RGB)
        self.it.set_tensor(self.input_index, np.expand_dims(img, 0))
        self.it.invoke()
        boxes, classes, scores, count = (self.it.get_tensor(i) for i in self.outputs)
        out = []
        for i in range(int(count[0])):
            score = float(scores[0][i])
            if score < self.threshold:
                continue
            y0, x0, y1, x1 = (float(np.clip(v, 0, 1)) for v in boxes[0][i])
            label = self.labels.get(int(classes[0][i]), str(int(classes[0][i])))
            out.append(Detection(label, score, (x0, y0, x1, y1)))
        return out


class LaneDetector:
    """Finds a dark line/lane marking in the lower part of the image.

    Approach (Duckietown-style, classical CV): bottom ROI -> grayscale ->
    blur -> Otsu threshold (dark = foreground) -> largest contour -> fit a
    line. Returns where the line crosses the bottom of the ROI and its angle.
    """

    ROI_TOP = 0.55

    def detect(self, frame_bgr: np.ndarray) -> Lane | None:
        h, w = frame_bgr.shape[:2]
        y0 = int(h * self.ROI_TOP)
        if w <= 0 or h - y0 < 4:
            return None
        roi = cv2.resize(frame_bgr[y0:], (160, max(8, int(160 * (h - y0) / w))))
        rh, rw = roi.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        thr, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if gray.mean() - thr < 25:        # no real contrast -> no line
            return None
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < rw * rh * 0.01 or area > rw * rh * 0.6:   # specks, or the whole floor
            return None
        vx, vy, x, y = (float(v) for v in cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01).ravel())
        if not all(np.isfinite((vx, vy, x, y))) or abs(vy) < 1e-3:
            return None
        bottom_x = x + (rh - 1 - y) * vx / vy
        top_x = x + (0 - y) * vx / vy
        offset = float(np.clip(bottom_x / rw * 2 - 1, -1.5, 1.5))
        angle = float(np.degrees(np.arctan2(top_x - bottom_x, rh)))
        conf = float(min(1.0, area / (rw * rh * 0.08)))
        to_norm = lambda px, py: [round(px / rw, 3), round((py / rh) * (1 - self.ROI_TOP) + self.ROI_TOP, 3)]
        return Lane(offset, angle, conf, [to_norm(bottom_x, rh - 1), to_norm(top_x, 0)])


class Perception:
    """Background thread that runs the enabled detectors on the newest frame."""

    def __init__(self, camera, store) -> None:
        self.camera = camera
        self.store = store
        self.vision = Vision()
        self.detector = ObjectDetector() if not camera.simulate else None
        self.lanes = LaneDetector()

        # requested by the brain
        self.target_mode: str | None = None      # "face" | "color" | None
        self.lane_enabled = False
        self.high_rate = False                   # set by the brain while autopilot/AI needs vision
        self.paused = False                      # charge mode: no vision at all

        # thermal governor: a Pi 5 without a fan throttles at ~85 C
        self.cpu_temp: float | None = None
        self.thermal = "ok"                      # ok | warm | hot
        self._temp_t = 0.0

        # results
        self.objects: list[Detection] = []
        self.objects_t = 0.0
        self.target: Target | None = None
        self.target_t = 0.0
        self.lane: Lane | None = None
        self.lane_t = 0.0
        self.hz = 0.0
        self._running = False
        # scene change between processed frames, for the brain's stuck guard
        self.motion: collections.deque[tuple[float, float]] = collections.deque(maxlen=40)
        self._prev_small: np.ndarray | None = None

    @property
    def on_sensor(self) -> bool:
        """Detections come from the IMX500 AI Camera itself (no CPU cost, unaffected by heat)."""
        return getattr(self.camera, "imx500", None) is not None

    @property
    def detector_ok(self) -> bool:
        return self.on_sensor or bool(self.detector and self.detector.ok)

    DETECTOR_STALE = 2.0       # s without detector results -> detection is not actually running

    @property
    def detector_healthy(self) -> bool:
        """Truthful runtime health of object detection (detector_ok only says a
        detector exists). True when detection is off or perception is paused;
        otherwise only if results arrived within DETECTOR_STALE seconds - this
        catches the CPU detector paused by heat and an IMX500 whose on-sensor
        results stopped arriving (e.g. tensor decode failing)."""
        if self.paused or not getattr(self.store.s, "object_detection", False):
            return True
        return time.monotonic() - self.objects_t <= self.DETECTOR_STALE

    @property
    def detector_source(self) -> str:
        return "imx500" if self.on_sensor else ("cpu" if self.detector and self.detector.ok else "none")

    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._run, name="perception", daemon=True).start()

    def stop(self) -> None:
        self._running = False

    def _read_temp(self, now: float) -> None:
        if now - self._temp_t < 3.0:
            return
        self._temp_t = now
        try:
            self.cpu_temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
        except (OSError, ValueError):
            self.cpu_temp = None
            return
        prev = self.thermal
        # hysteresis so the state doesn't flap around a threshold
        if self.cpu_temp >= 83 or (prev == "hot" and self.cpu_temp > 79):
            self.thermal = "hot"
        elif self.cpu_temp >= 78 or (prev == "warm" and self.cpu_temp > 74):
            self.thermal = "warm"
        else:
            self.thermal = "ok"
        if self.thermal != prev:
            log.warning("CPU %.0f C - perception thermal state %s", self.cpu_temp, self.thermal)

    @property
    def target_hz(self) -> float:
        hz = 8.0 if self.high_rate else 3.0
        # with on-sensor detection the thread only does cheap work, so heat costs less rate
        hot = 4.0 if self.on_sensor and self.high_rate else 1.0
        return {"ok": hz, "warm": min(hz, 4.0), "hot": hot}[self.thermal]

    def _run(self) -> None:
        last_seq, n, t0 = -1, 0, time.monotonic()
        next_t = 0.0
        while self._running:
            now = time.monotonic()
            self._read_temp(now)
            if now < next_t:
                time.sleep(min(0.05, next_t - now))
                continue
            seq, frame = self.camera.frame_with_seq()
            if frame is None or seq == last_seq:
                if self.camera_stale():
                    self._drop_results()      # _process() never runs without new frames
                time.sleep(0.02)
                continue
            last_seq = seq
            next_t = now + 1.0 / self.target_hz
            try:
                self._process(frame, now)
            except Exception:  # noqa: BLE001
                log.exception("perception error")
                time.sleep(0.2)
            n += 1
            if now - t0 >= 2:
                self.hz, n, t0 = round(n / (now - t0), 1), 0, now

    def _track_motion(self, frame: np.ndarray, now: float) -> None:
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 60),
                           interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._prev_small is not None:
            self.motion.append((now, float(np.mean(np.abs(small - self._prev_small)))))
        self._prev_small = small

    def scene_static(self, window: float, now: float | None = None) -> bool:
        """True when every frame-to-frame change over the last `window` seconds
        was camera noise. Needs >= 3 samples covering most of the window, so a
        slow (hot) or stalled perception thread never reports "static"."""
        now = time.monotonic() if now is None else now
        # list() snapshots the deque atomically: iterating it directly while the
        # perception thread appends raises "deque mutated during iteration"
        recent = [(t, d) for t, d in list(self.motion) if now - t <= window]
        if len(recent) < 3 or now - recent[0][0] < 0.7 * window:
            return False
        return max(d for _, d in recent) < STATIC_DIFF

    def _process(self, frame: np.ndarray, now: float) -> None:
        self._track_motion(frame, now)
        if self.paused:
            self.objects, self.target, self.lane = [], None, None
            return
        s = self.store.s
        # when hot, keep only what the active behaviour needs (tracking/lane), drop the CPU detector;
        # on-sensor (IMX500) detection costs no CPU, so it keeps running
        if s.object_detection and self.on_sensor:
            cam_t = self.camera.ai_t
            if cam_t > self.objects_t:
                self.objects = [Detection(lbl, sc, box) for lbl, sc, box in self.camera.ai_detections]
                self.objects_t = cam_t
        elif s.object_detection and self.detector_ok and self.thermal != "hot":
            self.objects, self.objects_t = self.detector.detect(frame), now
        elif self.objects:
            self.objects = []
        if self.target_mode:
            t = self.vision.detect(frame, self.target_mode, s.target_color)
            if t is not None:
                self.target, self.target_t = t, now
            elif now - self.target_t > 0.5:
                self.target = None
        else:
            self.target = None
        if self.lane_enabled:
            lane = self.lanes.detect(frame)
            if lane is not None:
                self.lane, self.lane_t = lane, now
            elif now - self.lane_t > 0.4:
                self.lane = None
        else:
            self.lane = None

    # ------------------------------------------------------------- queries
    # The camera froze or is gone (camera.camera_blind): drop every vision result. Earlier than the
    # brain's speed cap (brain.CAMERA_STALE, 2 s) on purpose: by the time the car is limited to a
    # crawl it has nothing stale left to follow. The front camera runs at 20 fps: 1 s is 20 lost frames.
    CAMERA_STALE = 1.0

    def camera_stale(self) -> bool:
        return camera_blind(self.camera, self.CAMERA_STALE)

    def _drop_results(self) -> None:
        # timestamps stay: detector_healthy must still see that no detection arrived
        if self.objects or self.target is not None or self.lane is not None:
            self.objects, self.target, self.lane = [], None, None

    def fresh_objects(self, max_age: float = 0.8) -> list[Detection]:
        objs, t = self.objects, self.objects_t
        return objs if time.monotonic() - t < max_age and not self.camera_stale() else []

    # target/lane are only cleared in _process(): when the camera freezes (no new frames, no
    # error) or this thread dies, the last one would stay "seen" forever and Follow/Lane keep
    # would drive on towards it. Generous enough for 1 Hz processing when the CPU is hot.
    VISION_STALE = 1.5

    def fresh_target(self, max_age: float = VISION_STALE) -> Target | None:
        target, t = self.target, self.target_t
        return target if time.monotonic() - t < max_age and not self.camera_stale() else None

    def fresh_lane(self, max_age: float = VISION_STALE) -> Lane | None:
        lane, t = self.lane, self.lane_t
        return lane if time.monotonic() - t < max_age and not self.camera_stale() else None

    def snapshot(self) -> dict:
        # read each result once: the perception thread may set it to None between a check and a use
        stale = self.camera_stale()
        target, lane = (None, None) if stale else (self.target, self.lane)
        motion = self.motion[-1] if self.motion else None
        return {
            "camera_stale": stale,
            "objects": [d.to_dict() for d in self.fresh_objects()],
            "target": target.to_dict() | {"box": self._norm_box(target)} if target else None,
            "lane": lane.to_dict() if lane else None,
            "hz": self.hz,
            "detector": self.detector_ok,
            "detector_healthy": self.detector_healthy,
            "detector_source": self.detector_source,
            "thermal": self.thermal,
            "cpu_temp": self.cpu_temp,
            "motion": round(motion[1], 2) if motion else None,
        }

    def _norm_box(self, t: Target) -> list[float]:
        w, h = self.camera.size
        x, y, bw, bh = t.box
        return [round(x / w, 3), round(y / h, 3), round((x + bw) / w, 3), round((y + bh) / h, 3)]

    def describe(self) -> str:
        """Short natural-language summary for the AI agent."""
        objs = self.fresh_objects(1.5)
        if not objs:
            return "no objects detected"
        parts = []
        for d in sorted(objs, key=lambda d: -d.score)[:6]:
            side = "left" if d.cx < -0.33 else "right" if d.cx > 0.33 else "ahead"
            parts.append(f"{d.label} {side} ({d.score:.0%}, {d.width:.0%} of view width)")
        return "; ".join(parts)
