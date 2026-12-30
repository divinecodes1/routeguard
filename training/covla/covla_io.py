"""Read a local copy of the CoVLA dataset (turing-motors/CoVLA-Dataset on Hugging Face).

The dataset card lists the per-frame field names (vEgo, steeringAngleDeg, trajectory, caption, ...)
but not which file holds which field or the file formats. This reader therefore looks for a scene's
files by name and accepts the likely formats:

    videos/**/<scene>.(mp4|mkv|avi|mov|webm)   or a folder of frames  images/**/<scene>/*.jpg|png
    states/**/<scene>.(jsonl|json|parquet|csv) per-frame CAN/pose data (+ trajectory, maybe caption)
    captions/**/<scene>.(jsonl|json|parquet|csv)  per-frame captions (if not already in the states)

Run inspect_covla.py on the real download first: it reports what was found and what is missing.
Pickle files are refused on purpose (loading a pickle runs code).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".webm", ".h264", ".h265", ".hevc")
IMAGE_EXT = (".jpg", ".jpeg", ".png")
TABLE_EXT = (".jsonl", ".json", ".parquet", ".csv")
CAPTION_FIELDS = ("caption", "plain_caption", "rich_caption", "text", "description")


def scene_id(path: Path) -> str:
    """'videos/f/2022-07-14--14-32-55--10_first.mp4' -> '2022-07-14--14-32-55--10_first'."""
    name = path.name
    for ext in sorted(VIDEO_EXT + TABLE_EXT + (".tar.gz", ".gz"), key=len, reverse=True):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return path.stem


@dataclass
class Scene:
    id: str
    video: Path | None = None            # a video file, or a folder of frame images
    states: Path | None = None
    captions: Path | None = None
    extra: dict = field(default_factory=dict)


def discover(root: Path) -> dict[str, Scene]:
    """Map scene id -> files, searching the dataset's top-level folders."""
    root = Path(root)
    scenes: dict[str, Scene] = {}

    def get(sid: str) -> Scene:
        return scenes.setdefault(sid, Scene(sid))

    for sub in ("videos", "video", "images", "frames"):
        base = root / sub
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in VIDEO_EXT:
                get(scene_id(p)).video = p
            elif p.is_dir() and any(c.suffix.lower() in IMAGE_EXT for c in p.iterdir() if c.is_file()):
                if not any(c.is_dir() for c in p.iterdir()):
                    get(p.name).video = p
    for sub, attr in (("states", "states"), ("captions", "captions")):
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in TABLE_EXT:
                s = get(scene_id(p))
                if getattr(s, attr) is None:
                    setattr(s, attr, p)
    return scenes


# ================================================================ tables
def _frame_key(k) -> int | None:
    m = re.fullmatch(r"\s*(\d+)\s*", str(k))
    return int(m.group(1)) if m else None


def _normalise(rows: list) -> list[dict]:
    """Records as a list of dicts with an int 'frame_id'. Accepts {"12": {...}} wrapped lines too."""
    out = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        if len(r) == 1:
            (k, v), = r.items()
            if isinstance(v, dict) and _frame_key(k) is not None:
                r = {**v}
                r.setdefault("frame_id", _frame_key(k))
        r = dict(r)
        fid = _frame_key(r.get("frame_id")) if r.get("frame_id") is not None else None
        r["frame_id"] = fid if fid is not None else i
        out.append(r)
    out.sort(key=lambda r: r["frame_id"])
    return out


def load_records(path: Path) -> list[dict]:
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".pkl", ".pickle"):
        raise ValueError(f"{path.name}: refusing to unpickle (it can run code); convert it to JSON first")
    if suf == ".jsonl":
        rows = []
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return _normalise(rows)
    if suf == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, list):
            return _normalise(data)
        if isinstance(data, dict):
            if all(_frame_key(k) is not None for k in data) and all(isinstance(v, dict) for v in data.values()):
                return _normalise([{**v, "frame_id": _frame_key(k)} for k, v in data.items()])
            lists = {k: v for k, v in data.items() if isinstance(v, list)}
            if lists and len({len(v) for v in lists.values()}) == 1:          # columnar
                n = len(next(iter(lists.values())))
                return _normalise([{k: v[i] for k, v in lists.items()} for i in range(n)])
            return _normalise([data])
        raise ValueError(f"{path.name}: unexpected JSON top level {type(data).__name__}")
    if suf in (".parquet", ".csv"):
        import pandas as pd

        df = pd.read_parquet(path) if suf == ".parquet" else pd.read_csv(path)
        return _normalise(json.loads(df.to_json(orient="records")))
    raise ValueError(f"{path.name}: unsupported table format")


def caption_of(rec: dict) -> str | None:
    for k in CAPTION_FIELDS:
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def captions_by_frame(records: list[dict]) -> dict[int, str]:
    return {r["frame_id"]: c for r in records if (c := caption_of(r))}


def caption_at(caps: dict[int, str], frame: int, keys: list[int] | None = None) -> str | None:
    """Caption for a frame, or the latest earlier one (captions may be given per segment)."""
    if frame in caps:
        return caps[frame]
    keys = keys if keys is not None else sorted(caps)
    j = int(np.searchsorted(keys, frame, side="right")) - 1
    return caps[keys[j]] if j >= 0 else None


# ================================================================ frames
class Frames:
    """Random-ish access to a scene's frames, read in increasing order (video decoding is sequential)."""

    def __init__(self, src: Path, fps_hint: float = 20.0):
        self.src = Path(src)
        self.files: list[Path] | None = None
        if self.src.is_dir():
            self.files = sorted(p for p in self.src.iterdir() if p.suffix.lower() in IMAGE_EXT)
            self.fps, self.count = fps_hint, len(self.files)
            self.size = None
            self._cap = None
        else:
            import cv2

            self._cap = cv2.VideoCapture(str(self.src))
            if not self._cap.isOpened():
                raise ValueError(f"{self.src.name}: video does not open (OpenCV built without its codec?)")
            fps = self._cap.get(cv2.CAP_PROP_FPS)
            self.fps = fps if fps and np.isfinite(fps) and fps > 0 else fps_hint
            self.count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.size = (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._pos = 0

    def read(self, indices: list[int]):
        """Yield (index, BGR image) for increasing indices; a frame that can't be read is skipped."""
        import cv2

        for i in indices:
            if self.files is not None:
                if 0 <= i < len(self.files):
                    img = cv2.imread(str(self.files[i]), cv2.IMREAD_COLOR)
                    if img is not None:
                        yield i, img
                continue
            if i < self._pos:
                continue
            while self._pos < i:                   # grab() skips without decoding into an array
                if not self._cap.grab():
                    return
                self._pos += 1
            ok, img = self._cap.read()
            self._pos += 1
            if not ok:
                return
            yield i, img

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
