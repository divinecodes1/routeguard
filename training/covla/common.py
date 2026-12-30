"""Shared definitions for the small on-car VLA policy: CoVLA pre-training and PiCar fine-tuning.

Everything here is plain Python + NumPy + OpenCV so the car, the college GPU server and Azure ML use
exactly the same image preprocessing, tokenizer and action conventions. Training code (torch) lives
in model.py / data.py / train.py.

Action convention (the car's, picar_os/modes.py): steer_norm = steer_deg / 30, negative = LEFT,
positive = RIGHT; speed_norm = speed % / 100 (negative = reverse). CoVLA actions are mapped into the
same convention (see covla_steer_norm); the two domains keep separate action heads in the model, so
"0.5 speed" means a fraction of each platform's own range, never the same physical speed.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable

import numpy as np

# ---- observation / action shapes (docs/PICAR_X_VLA_ARCHITECTURE.md: 160x120 front RGB, 4-step history, 10 Hz)
IMG_W, IMG_H = 160, 120
RATE_HZ = 10.0
HISTORY = 4                 # frames the GRU sees (0.3 s of history at 10 Hz)
CHUNK = 10                  # future actions predicted per step (1 s at 10 Hz); run receding-horizon
TRAJ_POINTS = 10            # auxiliary CoVLA target: future path, resampled to this many points
TRAJ_SCALE_M = 30.0         # path x/y in metres are divided by this
MAX_TOKENS = 32
PAD, UNK = 0, 1
DOMAINS = ("covla", "picar")
PROPRIO = ("ego_speed_norm", "ego_speed_valid", "ultrasonic_norm", "ultrasonic_valid")
JPEG_QUALITY = 90

# ---- CoVLA -> car convention. CoVLA's CAN fields follow openpilot naming (vEgo, steeringAngleDeg):
# steeringAngleDeg is the steering-WHEEL angle with LEFT positive (ISO 8855), vEgo in m/s. These are
# conventions of the source format, not stated on the dataset card - inspect_covla.py checks the sign
# against the future path and the yaw rate, and writes pictures to confirm it by eye.
COVLA_STEER_SIGN = -1.0      # steeringAngleDeg (left +) -> car convention (right +)
COVLA_STEER_REF_DEG = 360.0  # steering-wheel degrees that count as full lock (|steer_norm| = 1)
COVLA_SPEED_REF = 20.0       # m/s that count as speed_norm 1 (72 km/h)
ULTRASONIC_MAX_CM = 300.0


# ================================================================ images
def crop_resize(img: np.ndarray, w: int = IMG_W, h: int = IMG_H) -> np.ndarray:
    """Centre-crop to the target aspect ratio (4:3), then resize. Same for both domains, so a wide
    CoVLA frame and the car's 4:3 frame end up with the same geometry. BGR in, BGR out (uint8)."""
    import cv2

    ih, iw = img.shape[:2]
    target = w / h
    if iw / ih > target:                       # too wide: cut the sides
        nw = int(round(ih * target))
        x0 = (iw - nw) // 2
        img = img[:, x0:x0 + nw]
    elif iw / ih < target:                     # too tall: cut top and bottom equally
        nh = int(round(iw / target))
        y0 = (ih - nh) // 2
        img = img[y0:y0 + nh]
    interp = cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def encode_jpeg(img: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    import cv2

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("JPEG does not decode")
    return img


# ================================================================ language
_WORD = re.compile(r"[a-z0-9]+")
_SWAP = {"left": "right", "right": "left", "leftward": "rightward", "rightward": "leftward",
         "leftmost": "rightmost", "rightmost": "leftmost"}


def tokenize(text: str | None) -> list[str]:
    return _WORD.findall((text or "").lower())


def mirror_words(words: list[str]) -> list[str]:
    """Swap left/right words: used with a horizontally flipped image and negated steering."""
    return [_SWAP.get(t, t) for t in words]


class Vocab:
    """Word-level vocabulary: tiny, ONNX-friendly (token ids in, no tokenizer library on the car)."""

    def __init__(self, words: Iterable[str] = ()):
        self.itos = ["<pad>", "<unk>"]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.extend(words)

    def __len__(self) -> int:
        return len(self.itos)

    def extend(self, words: Iterable[str]) -> list[str]:
        added = []
        for w in words:
            if w not in self.stoi:
                self.stoi[w] = len(self.itos)
                self.itos.append(w)
                added.append(w)
        return added

    @classmethod
    def build(cls, texts: Iterable[str], max_size: int = 8000, min_count: int = 2) -> Vocab:
        counts = Counter(t for text in texts for t in tokenize(text))
        # left/right must always be in the vocabulary: mirroring swaps them
        for w in _SWAP:
            counts[w] = max(counts[w], min_count)
        keep = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_count]
        return cls(keep[: max(0, max_size - 2)])

    def encode(self, text: str | None, max_len: int = MAX_TOKENS, mirror: bool = False) -> list[int]:
        words = tokenize(text)
        if mirror:
            words = mirror_words(words)
        ids = [self.stoi.get(w, UNK) for w in words][:max_len]
        return ids + [PAD] * (max_len - len(ids))

    def to_json(self) -> list[str]:
        return list(self.itos)

    @classmethod
    def from_json(cls, itos: list[str]) -> Vocab:
        v = cls()
        v.itos = list(itos)
        v.stoi = {w: i for i, w in enumerate(v.itos)}
        if v.itos[:2] != ["<pad>", "<unk>"]:
            raise ValueError("vocabulary must start with <pad>, <unk>")
        return v


# ================================================================ CoVLA targets
def _f(v, default: float = math.nan) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def covla_steer_norm(steering_angle_deg, sign: float = COVLA_STEER_SIGN) -> float:
    a = _f(steering_angle_deg)
    return math.nan if math.isnan(a) else max(-1.0, min(1.0, sign * a / COVLA_STEER_REF_DEG))


def covla_speed_norm(v_ego) -> float:
    v = _f(v_ego)
    return math.nan if math.isnan(v) else max(0.0, min(1.0, v / COVLA_SPEED_REF))


def resample_trajectory(traj, points: int = TRAJ_POINTS) -> np.ndarray | None:
    """CoVLA 'trajectory' (N x 3, ego frame, metres) -> points x 2 (x forward, y lateral, + = left) / TRAJ_SCALE_M,
    skipping the origin point. None if missing or malformed."""
    try:
        a = np.asarray(traj, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 2 or not np.all(np.isfinite(a[:, :2])):
        return None
    idx = np.linspace(1, a.shape[0] - 1, points).round().astype(int)
    return (a[idx, :2] / TRAJ_SCALE_M).astype(np.float32)


def split_of(key: str, val_frac: float) -> str:
    """Deterministic train/val split by a scene or episode id (never by frame: no leakage)."""
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_frac else "train"


def dump_json(obj, path) -> None:
    from pathlib import Path

    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)
