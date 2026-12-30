"""Export a fine-tuned checkpoint to ONNX for serving (cloud/vla_policy, Azure ML endpoint).

  python -m training.covla.export_onnx --ckpt runs/picar_ft/best.pt --out models/vla_policy

Writes <out>/policy.onnx and <out>/policy_meta.json (vocabulary, input contract, action scaling,
training metrics). If onnxruntime is installed it also checks that ONNX and PyTorch agree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from training.covla import common as C  # noqa: E402
from training.covla.model import SinglePolicy, load_checkpoint  # noqa: E402


def export(ckpt: Path, out: Path, domain: str = "picar", opset: int = 17) -> dict:
    net, vocab, ck = load_checkpoint(ckpt)
    if domain not in net.heads:
        raise SystemExit(f"checkpoint has no '{domain}' head (heads: {list(net.heads)})")
    if domain == "picar" and ck.get("stage") != "finetune":
        print("WARNING: this checkpoint was not fine-tuned on PiCar data - its picar head is untrained", file=sys.stderr)
    model = SinglePolicy(net.eval(), domain).eval()
    out.mkdir(parents=True, exist_ok=True)
    images = torch.zeros(1, C.HISTORY, 3, C.IMG_H, C.IMG_W)
    tokens = torch.zeros(1, C.MAX_TOKENS, dtype=torch.long)
    proprio = torch.zeros(1, C.HISTORY, len(C.PROPRIO))
    path = out / "policy.onnx"
    kw = dict(input_names=["images", "tokens", "proprio"], output_names=["actions"], opset_version=opset,
              dynamic_axes={"images": {0: "batch"}, "tokens": {0: "batch"}, "proprio": {0: "batch"}, "actions": {0: "batch"}})
    try:
        torch.onnx.export(model, (images, tokens, proprio), str(path), dynamo=False, **kw)
    except TypeError:                                  # older torch without the dynamo argument
        torch.onnx.export(model, (images, tokens, proprio), str(path), **kw)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    meta = {"model_version": f"picar-vla-{digest}", "exported": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "checkpoint": {"stage": ck.get("stage"), "epoch": ck.get("epoch"), "git": ck.get("git"),
                           "metrics": ck.get("metrics")},
            "domain": domain, "vocab": vocab.to_json(), **ck["constants"],
            "action_columns": ["steer_norm", "speed_norm"], "steer_deg_per_unit": 30.0, "speed_pct_per_unit": 100.0}
    (out / "policy_meta.json").write_text(json.dumps(meta, indent=1))
    check = verify(model, path)
    print(json.dumps({"onnx": str(path), "model_version": meta["model_version"], "check": check}, indent=2))
    return {"path": str(path), "meta": meta, "check": check}


def verify(model, path: Path) -> str:
    try:
        import onnxruntime as ort
    except ImportError:
        return "skipped (pip install onnxruntime to compare ONNX with PyTorch)"
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (2, C.HISTORY, 3, C.IMG_H, C.IMG_W)).astype(np.float32)
    tokens = rng.integers(0, 5, (2, C.MAX_TOKENS)).astype(np.int64)
    proprio = rng.random((2, C.HISTORY, len(C.PROPRIO))).astype(np.float32)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(["actions"], {"images": images, "tokens": tokens, "proprio": proprio})[0]
    with torch.no_grad():
        want = model(torch.from_numpy(images), torch.from_numpy(tokens), torch.from_numpy(proprio)).numpy()
    diff = float(np.abs(got - want).max())
    if diff > 1e-3:
        raise SystemExit(f"ONNX output differs from PyTorch by {diff}")
    return f"ok (max difference {diff:.1e})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--domain", default="picar", choices=C.DOMAINS)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args(argv)
    export(args.ckpt, args.out, args.domain, args.opset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
