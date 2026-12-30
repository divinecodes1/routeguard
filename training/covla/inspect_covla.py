"""Check a local CoVLA download before preprocessing: layout, formats, fields, frame rate, steering sign.

  python training/covla/inspect_covla.py --root D:/covla [--out covla_inspect]

Prints a report (also saved as <out>/report.json) and writes <out>/steer_*.jpg: the frames with the
strongest steering, labelled with steer_norm in the car's convention (+ = RIGHT). Open them: where it
says "RIGHT", the road must bend right. If it is the other way round, preprocess with --steer-sign 1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.covla import common as C  # noqa: E402
from training.covla import covla_io as io  # noqa: E402

EXPECTED = ("frame_id", "vEgo", "steeringAngleDeg", "trajectory", "caption", "angular_velocities_calib",
            "leftBlinker", "rightBlinker", "intrinsic_matrix")


def describe(v):
    if isinstance(v, (list, tuple)):
        try:
            return f"array{list(np.asarray(v).shape)}"
        except Exception:  # noqa: BLE001
            return f"list[{len(v)}]"
    if isinstance(v, str):
        return f"str({v[:60]!r})"
    return type(v).__name__ + (f"({v})" if isinstance(v, (int, float, bool)) else "")


def tree(root: Path, depth: int = 2) -> dict:
    out = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        exts = Counter(p.suffix.lower() or "(none)" for p in d.rglob("*") if p.is_file())
        out[d.name] = dict(exts.most_common(6))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("covla_inspect"))
    ap.add_argument("--scenes", type=int, default=20, help="scenes to sample for statistics")
    args = ap.parse_args(argv)
    import cv2

    args.out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"root": str(args.root), "top_level_files": sorted(p.name for p in args.root.iterdir() if p.is_file()),
                 "folders": tree(args.root)}
    scenes = io.discover(args.root)
    full = [s for s in scenes.values() if s.video is not None and s.states is not None]
    rep["scenes"] = {"found": len(scenes), "with_video": sum(s.video is not None for s in scenes.values()),
                     "with_states": sum(s.states is not None for s in scenes.values()),
                     "with_captions_file": sum(s.captions is not None for s in scenes.values()),
                     "usable": len(full)}
    if not full:
        rep["problem"] = "no scene has both a video and a states file - check the folder names above"
        print(json.dumps(rep, indent=2))
        (args.out / "report.json").write_text(json.dumps(rep, indent=2))
        return 1

    first = sorted(full, key=lambda s: s.id)[0]
    rows = io.load_records(first.states)
    fr = io.Frames(first.video)
    rep["first_scene"] = {
        "id": first.id, "video": str(first.video.relative_to(args.root)), "states": str(first.states.relative_to(args.root)),
        "captions": str(first.captions.relative_to(args.root)) if first.captions else None,
        "video_fps": fr.fps, "video_frames": fr.count, "video_size": fr.size, "state_rows": len(rows),
        "frame_id_range": [rows[0]["frame_id"], rows[-1]["frame_id"]] if rows else None,
        "fields": {k: describe(v) for k, v in rows[0].items()} if rows else {},
        "missing_expected_fields": [k for k in EXPECTED if rows and k not in rows[0]],
    }
    fr.close()
    if not io.captions_by_frame(rows) and first.captions:
        caps = io.load_records(first.captions)
        rep["first_scene"]["caption_rows"] = len(caps)
        rep["first_scene"]["caption_fields"] = {k: describe(v) for k, v in caps[0].items()} if caps else {}

    # statistics + strongest-steering pictures over a sample of scenes
    sample = sorted(full, key=lambda s: s.id)[: args.scenes]
    steer, path_right, yaw, speed, mismatch = [], [], [], [], []
    best: list[tuple[float, str, int]] = []
    for s in sample:
        try:
            rs = io.load_records(s.states)
        except Exception as exc:  # noqa: BLE001
            mismatch.append(f"{s.id}: states unreadable ({exc})")
            continue
        f = io.Frames(s.video)
        if f.count and abs(f.count - len(rs)) > 2:
            mismatch.append(f"{s.id}: {f.count} video frames vs {len(rs)} state rows")
        f.close()
        for r in rs:
            sn = C.covla_steer_norm(r.get("steeringAngleDeg"))
            t = C.resample_trajectory(r.get("trajectory"))
            av = r.get("angular_velocities_calib")
            steer.append(sn)
            path_right.append(-float(t[-1, 1]) if t is not None else math.nan)     # CoVLA path y: + = left
            yaw.append(float(av[2]) if isinstance(av, (list, tuple)) and len(av) >= 3 else math.nan)
            speed.append(C._f(r.get("vEgo")))
            if not math.isnan(sn):
                best.append((sn, s.id, r["frame_id"]))
    a = np.asarray(steer, float)

    def corr(b):
        b = np.asarray(b, float)
        ok = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 0.05)
        return None if ok.sum() < 20 else round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3)

    sp = np.asarray(speed, float)
    rep["sample"] = {
        "scenes": len(sample), "frames": len(steer),
        "vEgo_m_s": {"min": float(np.nanmin(sp)), "median": float(np.nanmedian(sp)), "max": float(np.nanmax(sp))} if np.isfinite(sp).any() else None,
        "steer_norm_abs_p95": float(np.nanpercentile(np.abs(a), 95)) if np.isfinite(a).any() else None,
        "corr_steer_vs_path_right": corr(path_right), "corr_steer_vs_yaw_rate": corr(yaw),
        "frame_count_mismatches": mismatch[:10],
        "note": "both correlations should be clearly positive (steer_norm + = right); confirm with the pictures",
    }
    best.sort(key=lambda x: -abs(x[0]))
    written = []
    by_scene = {s.id: s for s in sample}
    for sn, sid, fid in best[:200]:
        if len(written) >= 6 or any(w[1] == sid for w in written):
            continue
        f = io.Frames(by_scene[sid].video)
        img = next((im for _, im in f.read([fid])), None)
        f.close()
        if img is None:
            continue
        img = C.crop_resize(img, 480, 360)
        label = f"steer_norm {sn:+.2f} = {'RIGHT' if sn > 0 else 'LEFT'}"
        cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        name = f"steer_{len(written)}_{'right' if sn > 0 else 'left'}.jpg"
        cv2.imwrite(str(args.out / name), img)
        written.append((name, sid))
    rep["pictures"] = [w[0] for w in written]
    (args.out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    print(f"\nreport + pictures in {args.out}/ - check that the pictures labelled RIGHT turn right")
    return 0


if __name__ == "__main__":
    sys.exit(main())
