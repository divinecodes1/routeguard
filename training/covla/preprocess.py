"""Turn downloaded CoVLA scenes into compact training shards for the on-car policy.

Per scene: frames sampled at 10 Hz (common.RATE_HZ), centre-cropped to 4:3 and resized to 160x120
(the car's input), JPEG-encoded into one frames.bin; plus meta.npz with, for every kept frame,
  actions   (CHUNK, 2)  steer_norm, speed_norm at t+0.1 s ... t+1.0 s (car convention: + = right)
  act_mask  (CHUNK,)    0 where the clip ends before that step or the CAN value is missing
  traj      (TRAJ_POINTS, 2), traj_mask   CoVLA future path / 30 m (auxiliary target)
  proprio   (4,)        ego speed now (+ valid flag); ultrasonic "not present"
  caption   index into the scene's caption list
The run is resumable (finished scenes are skipped) and writes manifest.json with counts, the
conventions used and a steering-sign check over all frames.

  python training/covla/preprocess.py --root /data/covla --out /data/covla_shards --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.covla import common as C  # noqa: E402
from training.covla import covla_io as io  # noqa: E402

VERSION = 1


def _row_at(rows: list[dict], by_id: dict[int, int], frame: int) -> dict | None:
    j = by_id.get(frame)
    return rows[j] if j is not None else None


def process_scene(scene: io.Scene, out_dir: Path, steer_sign: float, fps_hint: float) -> dict:
    """Write one scene's shard; returns a summary (also used by the tests)."""
    sid = scene.id
    dst = out_dir / "scenes" / sid
    done = dst / "meta.npz"
    if done.exists():
        with np.load(done) as m:
            return {"scene": sid, "frames": int(m["frame_idx"].shape[0]), "skipped": "exists"}
    if scene.video is None or scene.states is None:
        return {"scene": sid, "frames": 0, "skipped": "missing " + ("video" if scene.video is None else "states")}

    rows = io.load_records(scene.states)
    by_id = {r["frame_id"]: i for i, r in enumerate(rows)}
    caps = io.captions_by_frame(rows)
    if not caps and scene.captions is not None:
        caps = io.captions_by_frame(io.load_records(scene.captions))
    cap_keys = sorted(caps)

    frames = io.Frames(scene.video, fps_hint=fps_hint)
    try:
        fps = frames.fps
        step = fps / C.RATE_HZ                       # video frames per policy step (2 at 20 fps)
        last = max(by_id) if by_id else -1
        n_src = frames.count if frames.count > 0 else last + 1
        n_src = min(n_src, last + 1) if last >= 0 else n_src
        wanted = sorted({int(round(k * step)) for k in range(int(n_src / step) + 1) if round(k * step) < n_src})

        def act(frame: int) -> tuple[float, float]:
            r = _row_at(rows, by_id, frame)
            if r is None:
                return math.nan, math.nan
            return C.covla_steer_norm(r.get("steeringAngleDeg"), steer_sign), C.covla_speed_norm(r.get("vEgo"))

        dst.mkdir(parents=True, exist_ok=True)
        part = dst / "frames.bin.part"
        offsets = [0]
        keep_idx, actions, act_mask, trajs, traj_mask, proprio, cap_idx = [], [], [], [], [], [], []
        captions: list[str] = []
        cap_pos: dict[str, int] = {}
        sign_pairs = []                               # (steer_norm, path y at the end (+ = left), yaw rate)
        with part.open("wb") as fb:
            for i, img in frames.read(wanted):
                r = _row_at(rows, by_id, i)
                if r is None:
                    continue
                a = np.zeros((C.CHUNK, 2), np.float32)
                m = np.zeros(C.CHUNK, np.float32)
                for j in range(C.CHUNK):
                    s, v = act(int(round(i + (j + 1) * step)))
                    if not (math.isnan(s) or math.isnan(v)):
                        a[j] = (s, v)
                        m[j] = 1.0
                if not m.any():
                    continue
                t = C.resample_trajectory(r.get("trajectory"))
                v_now = C.covla_speed_norm(r.get("vEgo"))
                data = C.encode_jpeg(C.crop_resize(img))
                fb.write(data)
                offsets.append(offsets[-1] + len(data))
                keep_idx.append(i)
                actions.append(a)
                act_mask.append(m)
                trajs.append(t if t is not None else np.zeros((C.TRAJ_POINTS, 2), np.float32))
                traj_mask.append(0.0 if t is None else 1.0)
                proprio.append([0.0 if math.isnan(v_now) else v_now, 0.0 if math.isnan(v_now) else 1.0, 1.0, 0.0])
                text = io.caption_at(caps, i, cap_keys) or ""
                if text not in cap_pos:
                    cap_pos[text] = len(captions)
                    captions.append(text)
                cap_idx.append(cap_pos[text])
                s0 = C.covla_steer_norm(r.get("steeringAngleDeg"), steer_sign)
                yaw = _yaw_rate(r)
                if not math.isnan(s0):
                    sign_pairs.append((s0, float(t[-1, 1]) if t is not None else math.nan, yaw))
        if not keep_idx:
            part.unlink(missing_ok=True)
            return {"scene": sid, "frames": 0, "skipped": "no usable frames"}
        part.replace(dst / "frames.bin")
        np.savez(dst / "meta.part.npz",
                 frame_idx=np.asarray(keep_idx, np.int32), offsets=np.asarray(offsets, np.int64),
                 actions=np.stack(actions), act_mask=np.stack(act_mask),
                 traj=np.stack(trajs), traj_mask=np.asarray(traj_mask, np.float32),
                 proprio=np.asarray(proprio, np.float32), caption=np.asarray(cap_idx, np.int32),
                 captions_json=np.frombuffer(json.dumps(captions).encode(), np.uint8),
                 sign_pairs=np.asarray(sign_pairs, np.float32).reshape(-1, 3),
                 fps=np.float32(fps))
        (dst / "meta.part.npz").replace(done)          # meta.npz last: its presence means "scene done"
        return {"scene": sid, "frames": len(keep_idx), "fps": fps}
    finally:
        frames.close()


def _yaw_rate(r: dict) -> float:
    """Yaw rate from angular_velocities_calib if present (openpilot calib frame: z down, so + = turning right)."""
    v = r.get("angular_velocities_calib")
    try:
        return float(v[2]) if v is not None and len(v) >= 3 else math.nan
    except (TypeError, ValueError):
        return math.nan


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20 or np.std(a[ok]) < 1e-6 or np.std(b[ok]) < 1e-6:
        return None
    return round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3)


def sign_check(out_dir: Path) -> dict:
    """Steering vs path and yaw rate over all shards. CoVLA's path y is positive to the LEFT and yaw z
    positive to the RIGHT (both checked against the ECEF motion, docs/COVLA_TRAINING.md), so the path is
    negated here and both correlations come out positive when steer_norm + = right."""
    pairs = [np.load(p)["sign_pairs"] for p in sorted((out_dir / "scenes").glob("*/meta.npz"))]
    pairs = [p for p in pairs if p.size]
    if not pairs:
        return {"frames": 0}
    a = np.concatenate(pairs)
    turning = np.abs(a[:, 0]) > 0.05
    res = {"frames": int(a.shape[0]), "turning_frames": int(turning.sum()),
           "corr_steer_vs_path_right": _corr(a[turning, 0], -a[turning, 1]),
           "corr_steer_vs_yaw_rate": _corr(a[turning, 0], a[turning, 2])}
    vals = [v for k, v in res.items() if k.startswith("corr") and v is not None]
    res["verdict"] = ("no data to check" if not vals else
                      "consistent (steer_norm + = right)" if all(v > 0.3 for v in vals) else
                      "SUSPICIOUS - look at inspect_covla.py's pictures; rerun with --steer-sign 1 if inverted")
    return res


def _work(args):
    scene, out_dir, steer_sign, fps_hint = args
    try:
        return process_scene(scene, out_dir, steer_sign, fps_hint)
    except Exception as exc:  # noqa: BLE001 - one bad scene must not stop the batch
        return {"scene": scene.id, "frames": 0, "skipped": f"error: {exc}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="local CoVLA download (see download.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", type=int, default=0, help="only the first N scenes (0 = all found)")
    ap.add_argument("--steer-sign", type=float, default=C.COVLA_STEER_SIGN,
                    help="-1: steeringAngleDeg is left-positive (openpilot). Use 1 only if the sign check says inverted")
    ap.add_argument("--fps-hint", type=float, default=20.0, help="frame rate for image folders (videos carry their own)")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)

    found = io.discover(args.root)
    scenes = [s for s in sorted(found.values(), key=lambda s: s.id) if s.video is not None and s.states is not None]
    missing = len(found) - len(scenes)
    if args.scenes:
        scenes = scenes[: args.scenes]
    if not scenes:
        print(f"no scene with both a video and a states file under {args.root} - run inspect_covla.py", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(scenes)} scenes to process ({missing} found without video or states), {args.workers} workers")
    t0 = time.time()
    results = []
    jobs = [(s, args.out, args.steer_sign, args.fps_hint) for s in scenes]
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_work, jobs), 1):
            results.append(r)
            if r.get("skipped", "").startswith("error") or k % 25 == 0 or k == len(jobs):
                print(f"  [{k}/{len(jobs)}] {r['scene']}: {r.get('frames', 0)} frames {r.get('skipped', '')}", flush=True)

    ok = sorted(r["scene"] for r in results if r.get("frames", 0) > 0)
    split = {sid: C.split_of(sid, args.val_frac) for sid in ok}
    manifest = {
        "version": VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": str(args.root),
        "image": [C.IMG_H, C.IMG_W], "rate_hz": C.RATE_HZ, "chunk": C.CHUNK, "traj_points": C.TRAJ_POINTS,
        "conventions": {"steer_sign": args.steer_sign, "steer_ref_deg": C.COVLA_STEER_REF_DEG,
                        "speed_ref_mps": C.COVLA_SPEED_REF, "traj_scale_m": C.TRAJ_SCALE_M,
                        "steer_norm": "+ = right (car convention)"},
        "scenes": {sid: {"split": split[sid]} for sid in ok},
        "frames": int(sum(r.get("frames", 0) for r in results)),
        "skipped": {r["scene"]: r["skipped"] for r in results if r.get("frames", 0) == 0},
        "sign_check": sign_check(args.out),
        "seconds": round(time.time() - t0, 1),
    }
    C.dump_json(manifest, args.out / "manifest.json")
    print(json.dumps({k: manifest[k] for k in ("frames", "sign_check", "seconds")}, indent=2))
    print(f"train scenes {sum(v == 'train' for v in split.values())}, val scenes {sum(v == 'val' for v in split.values())}"
          f", skipped {len(manifest['skipped'])} -> {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
