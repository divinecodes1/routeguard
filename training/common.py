"""Shared helpers for the RouteGuard training tools (workstation / Kaggle / Colab, and the Pi recorder).

One dataset layout everywhere, so Ultralytics, the QA checks, the evaluation and the thresholds
all find images and labels the same way:

    <root>/images/<session_id>/<file>.jpg     recorded by record_on_car.py
    <root>/labels/<session_id>/<file>.txt     YOLO txt: "cls cx cy w h", normalised 0..1
    <root>/sessions.csv                       one row per recording session (scene, lighting, persons)
    <root>/sources.csv                        pedestrian source tags: key,source (toy | person)
    <root>/train.txt, val.txt, test.txt       split manifests ("./images/..." lines, Ultralytics style)
    <root>/routeguard.yaml                    dataset YAML (CLASSES order from the contract)

Manifests sit in the root because Ultralytics resolves "./" entries against the manifest's own
directory. Predictions are exchanged as JSONL, one line per image:
    {"image": "<session>/<stem>", "detections": [RawDetection as dict, box x0,y0,x1,y1 normalised]}
so float, INT8 (workstation) and on-car IMX500 predictions are evaluated by the same code.
Standard library only (Python 3.11).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picar_os.routeguard.contract import (  # noqa: E402  (re-exported for the tools)
    CLASSES, HAZARDS, MARKERS, MIN_THRESHOLD, RawDetection, iou as iou_xyxy)

__all__ = ["CLASSES", "HAZARDS", "MARKERS", "MIN_THRESHOLD", "RawDetection", "ROOT", "DEFAULT_DATASET",
           "IMAGE_EXTS", "Box", "iou_xyxy", "label_path_for", "image_key", "parse_label_line", "yolo_to_xyxy",
           "read_labels", "read_manifest", "write_manifest", "load_ground_truth", "SourceTags",
           "write_predictions", "read_predictions", "read_sessions"]

DEFAULT_DATASET = ROOT / "data" / "routeguard_dataset"   # data/ is git-ignored: images of people stay local
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
Box = tuple[float, float, float, float]


def label_path_for(image: Path) -> Path:
    """Same rule as Ultralytics: the last 'images' directory becomes 'labels', suffix .txt."""
    parts = list(Path(image).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"{image}: not under an images/ directory")


def image_key(image: str | Path) -> str:
    """Machine-independent image id: '<session>/<stem>'."""
    p = Path(str(image).replace("\\", "/"))
    return f"{p.parent.name}/{p.stem}"


def parse_label_line(line: str) -> tuple[int, float, float, float, float]:
    """'cls cx cy w h' -> tuple; ValueError on a malformed line (no range checks here)."""
    f = line.split()
    if len(f) != 5:
        raise ValueError(f"expected 5 fields, got {len(f)}")
    vals = [float(v) for v in f]
    if not all(math.isfinite(v) for v in vals):
        # "nan"/"inf" parse as floats and slip past every range check (all comparisons are False)
        raise ValueError("non-finite value")
    c = vals[0]
    if c != int(c):
        raise ValueError(f"class id {f[0]} is not an integer")
    return int(c), vals[1], vals[2], vals[3], vals[4]


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float) -> Box:
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def read_labels(path: Path) -> list[tuple[int, Box]]:
    """Ground-truth boxes of one label file (missing file = no objects)."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            c, cx, cy, w, h = parse_label_line(line)
            if not 0 <= c < len(CLASSES):
                # a negative id would silently index CLASSES from the end and skew every metric
                raise ValueError(f"{path}: class id {c} out of range 0..{len(CLASSES) - 1}")
            out.append((c, yolo_to_xyxy(cx, cy, w, h)))
    return out


def read_manifest(path: Path) -> list[Path]:
    path = Path(path)
    out = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s:
            out.append(path.parent / s[2:] if s.startswith("./") else Path(s))
    return out


def write_manifest(path: Path, images: list[Path], root: Path) -> None:
    lines = ["./" + Path(p).resolve().relative_to(Path(root).resolve()).as_posix() for p in images]
    Path(path).write_text("".join(ln + "\n" for ln in sorted(lines)))


def load_ground_truth(manifest: Path) -> dict[str, list[tuple[int, Box]]]:
    return {image_key(p): read_labels(label_path_for(p)) for p in read_manifest(manifest)}


class SourceTags:
    """Pedestrian source tags (toy | person) from sources.csv with columns key,source.

    key is a session id, '<session>/<stem>' for one image, or '<session>/<stem>:<n>' for one
    box (n = 0-based box index in the label file, blank lines not counted). The most specific key wins, so a whole toy session needs
    one row and a mixed image only needs rows for its exceptions.
    """

    def __init__(self, rows: dict[str, str] | None = None) -> None:
        self.rows = dict(rows or {})

    @staticmethod
    def load(path: Path | None) -> "SourceTags":
        if path is None or not Path(path).exists():
            return SourceTags()
        with open(path, newline="") as f:
            return SourceTags({r["key"].strip(): r["source"].strip() for r in csv.DictReader(f) if r.get("key")})

    def source(self, key: str, line: int) -> str | None:
        session = key.split("/", 1)[0]
        for k in (f"{key}:{line}", key, session):
            if k in self.rows:
                return self.rows[k]
        return None


def write_predictions(path: Path, preds: dict[str, list[RawDetection]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for key in sorted(preds):
            f.write(json.dumps({"image": key, "detections": [asdict(d) for d in preds[key]]}) + "\n")


def read_predictions(path: Path) -> dict[str, list[RawDetection]]:
    """Reads our JSONL and also the recorder's detections.jsonl (same 'image'/'detections' keys).

    The on-car log can end in a line torn by a power cut: an unparsable line is skipped with a
    warning on stderr instead of aborting the whole evaluation. Detections with a non-finite
    score or box are dropped (NaN would sort and compare arbitrarily in the matcher)."""
    out: dict[str, list[RawDetection]] = {}
    bad = 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or "image" not in row:
                raise ValueError("not a prediction row")
        except ValueError:
            bad += 1
            continue
        if row.get("inference") is False:
            continue                     # recorder frame without a new IMX500 result: not evaluable
        dets = []
        for d in row.get("detections") or []:
            try:
                label, score, box = d["label"], float(d["score"]), tuple(float(v) for v in d["box"])
            except (KeyError, TypeError, ValueError):
                bad += 1                 # one malformed detection must not abort the whole evaluation
                continue
            if math.isfinite(score) and len(box) == 4 and all(math.isfinite(v) for v in box):
                dets.append(RawDetection(label, score, box))  # type: ignore[arg-type]
        out.setdefault(image_key(row["image"]), []).extend(dets)
    if bad:
        print(f"warning: {path}: skipped {bad} unreadable line(s) or detection(s)", file=sys.stderr)
    return out


def read_sessions(root: Path) -> list[dict[str, str]]:
    p = Path(root) / "sessions.csv"
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))
