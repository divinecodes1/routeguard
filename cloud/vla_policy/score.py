"""Azure ML scoring script for the small VLA driving policy (ONNX, CPU).

init() loads policy.onnx + policy_meta.json from AZUREML_MODEL_DIR. run(raw) takes

  {"images": ["<base64 JPEG>", ...],   1-4 front-camera frames, OLDEST FIRST, ~0.1 s apart
   "instruction": "drive to the red box",
   "ultrasonic_cm": 42.0,               optional; null/missing = no reading
   "request_id": "abc"}                 optional, echoed back

and returns {"request_id", "model_version", "dt_s": 0.1,
             "steps": [{"t_s": 0.1, "steer_deg": -12.3, "speed_pct": 24.0}, ... 10 steps],
             "unknown_words": [...], "latency_ms"}
Steering: negative = left, positive = right, +-30 deg; speed in percent. The policy only proposes:
the car runs these steps receding-horizon, caps the speed itself, drops replies that arrive late,
and PiCar OS's safety layers (collision, edge, battery, E-stop) still apply to every step.
Any problem returns {"error": reason} and no steps, so a bad request can never move the car.

A model exported with --domain covla (pre-trained only, never fine-tuned on the PiCar) also needs
"ego_speed_mps", the current speed of the filmed car, and answers in that car's units:
  "steps": [{"t_s": 0.1, "steering_wheel_deg": -12.3, "speed_mps": 8.1}, ...], "domain": "covla"
The field names differ on purpose: PiCar code that reads steer_deg / speed_pct cannot drive on them.

Local test without Azure:
  python cloud/vla_policy/score.py --model-dir models/vla_policy --image f1.jpg --image f2.jpg --instruction "go"
The same preprocessing as training (training/covla/common.py) is used; deploy.py stages it next to this file.
"""
from __future__ import annotations

import base64
import binascii
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    from training.covla import common as C
except ImportError:                                    # running from the repo checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from training.covla import common as C

MAX_IMAGE_B64 = 400_000          # ~300 KB JPEG per frame
MAX_INSTRUCTION = 200
_state: dict = {}


def load(model_dir: Path) -> dict:
    import onnxruntime as ort

    root = Path(model_dir)
    meta_path = root / "policy_meta.json" if (root / "policy_meta.json").exists() else next(root.rglob("policy_meta.json"))
    meta = json.loads(meta_path.read_text())
    sess = ort.InferenceSession(str(meta_path.parent / "policy.onnx"), providers=["CPUExecutionProvider"])
    return {"sess": sess, "meta": meta, "vocab": C.Vocab.from_json(meta["vocab"])}


def init() -> None:
    _state.update(load(Path(os.environ.get("AZUREML_MODEL_DIR", "."))))


def _frames(images) -> np.ndarray:
    if not isinstance(images, list) or not 1 <= len(images) <= C.HISTORY:
        raise ValueError(f"images must be a list of 1-{C.HISTORY} base64 JPEGs")
    out = []
    for b64 in images:
        if not isinstance(b64, str) or len(b64) > MAX_IMAGE_B64:
            raise ValueError("each image must be a base64 string under 300 KB")
        try:
            raw = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image is not valid base64") from exc
        out.append(C.crop_resize(C.decode_jpeg(raw)))
    while len(out) < C.HISTORY:                       # too short a history: repeat the oldest frame
        out.insert(0, out[0])
    return np.stack(out).transpose(0, 3, 1, 2).astype(np.float32)[None]


def _covla_proprio(ego_speed) -> np.ndarray:
    """CoVLA training always had the current speed, so it is required; that car has no ultrasonic sensor."""
    if ego_speed is None or isinstance(ego_speed, bool):
        raise ValueError("ego_speed_mps (current speed in m/s) is required by this model")
    try:
        v = float(ego_speed)
    except (TypeError, ValueError) as exc:
        raise ValueError("ego_speed_mps must be a number") from exc
    if not math.isfinite(v) or v < 0:
        raise ValueError("ego_speed_mps must be a number >= 0")
    return np.tile(np.asarray([C.covla_speed_norm(v), 1.0, 1.0, 0.0], np.float32), (1, C.HISTORY, 1))


def _proprio(ultrasonic) -> np.ndarray:
    us = None
    if ultrasonic is not None:
        try:
            us = float(ultrasonic)
        except (TypeError, ValueError) as exc:
            raise ValueError("ultrasonic_cm must be a number or null") from exc
        if not math.isfinite(us) or us < 0:
            us = None
    row = [0.0, 0.0, min(us, C.ULTRASONIC_MAX_CM) / C.ULTRASONIC_MAX_CM if us is not None else 1.0, 1.0 if us is not None else 0.0]
    return np.tile(np.asarray(row, np.float32), (1, C.HISTORY, 1))


def predict(state: dict, req: dict) -> dict:
    t0 = time.perf_counter()
    meta, vocab = state["meta"], state["vocab"]
    text = req.get("instruction") or ""
    if not isinstance(text, str) or len(text) > MAX_INSTRUCTION:
        raise ValueError(f"instruction must be a string of at most {MAX_INSTRUCTION} characters")
    tokens = np.asarray([vocab.encode(text)], np.int64)
    domain = meta.get("domain", "picar")
    proprio = _covla_proprio(req.get("ego_speed_mps")) if domain == "covla" else _proprio(req.get("ultrasonic_cm"))
    acts = state["sess"].run(["actions"], {"images": _frames(req.get("images")), "tokens": tokens,
                                           "proprio": proprio})[0][0]
    if not np.all(np.isfinite(acts)):
        raise ValueError("model produced a non-finite action")
    dt = 1.0 / float(meta.get("rate_hz", C.RATE_HZ))
    acts = np.clip(acts, -1, 1)
    if domain == "covla":
        steps = [{"t_s": round(dt * (k + 1), 3), "steering_wheel_deg": round(float(a[0]) * C.COVLA_STEER_REF_DEG, 1),
                  "speed_mps": round(max(0.0, float(a[1])) * C.COVLA_SPEED_REF, 2)} for k, a in enumerate(acts)]
    else:
        steps = [{"t_s": round(dt * (k + 1), 3), "steer_deg": round(float(a[0]) * meta["steer_deg_per_unit"], 2),
                  "speed_pct": round(float(a[1]) * meta["speed_pct_per_unit"], 1)} for k, a in enumerate(acts)]
    return {"request_id": req.get("request_id"), "model_version": meta["model_version"], "domain": domain,
            "dt_s": dt, "steps": steps,
            "unknown_words": sorted({w for w in C.tokenize(text) if w not in vocab.stoi}),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


def run(raw: str | bytes | dict) -> dict:
    try:
        req = raw if isinstance(raw, dict) else json.loads(raw)
        if not isinstance(req, dict):
            return {"error": "bad_request"}
        return predict(_state, req)
    except ValueError as exc:
        return {"error": f"bad_request: {exc}"}
    except Exception as exc:  # noqa: BLE001 - never an action on an unexpected failure
        return {"error": exc.__class__.__name__}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="score one request locally")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--image", action="append", required=True, help="JPEG file, oldest first (1-4)")
    ap.add_argument("--instruction", default="")
    ap.add_argument("--ultrasonic", type=float)
    ap.add_argument("--ego-speed", type=float, help="m/s, needed by a --domain covla model")
    a = ap.parse_args()
    _state.update(load(a.model_dir))
    body = {"images": [base64.b64encode(Path(p).read_bytes()).decode() for p in a.image],
            "instruction": a.instruction, "ultrasonic_cm": a.ultrasonic, "ego_speed_mps": a.ego_speed}
    print(json.dumps(run(body), indent=2))
