"""Pack the recorded teleop episodes (data/teleop) into one training-ready dataset folder.

  python3 training/vla/pack_teleop.py --src data/teleop --out data/datasets/picar_teleop_pack

Runs on the Pi with what is already installed (NumPy, OpenCV, Pillow): no PyTorch, no LeRobot.
The recordings are only read; nothing in data/teleop is changed or deleted. EVERY episode goes into
the pack - frozen camera, no driving, unfinished - with flags, so training decides what to use.

Pack layout (copy the whole folder to the training PC, e.g. scp -r):
  manifest.json                    format, conventions, per-episode metadata + flags + split, QA report
  episodes/<id>/front.bin          new front frames only, 160x120 JPEG, concatenated
  episodes/<id>/rear.bin           same for the rear camera
  episodes/<id>/steps.npz          per-step arrays (see STEP_ARRAYS)
  episodes/<id>/extras.jsonl       per-step detections, GPS, heading, intervention text, mode

A step points at the camera's latest new frame (front_frame / rear_frame, -1 before the first one) and
says how old it is (front_age_s). training/covla/data.py applies the same rule as the LeRobot
converter: a frame older than 0.5 s is not used for a step.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.covla import common as C  # noqa: E402
from training.vla import convert_to_lerobot as cv  # noqa: E402

PACK_FORMAT = "picar-teleop-pack"
VERSION = 1
CAMS = ("front", "rear")
STEP_ARRAYS = {
    "t": "seconds since the episode started",
    "action": "executed [steer_norm, speed_norm] after the safety layers (steer/30, + = right; speed %/100) - the target",
    "joy": "operator command [steer_norm, speed_norm] before the safety layers",
    "pan_tilt": "camera [pan/90, tilt/65]",
    "ultrasonic_cm": "filtered range, NaN if missing", "sonar_ok": "sensor health",
    "closing_speed": "approach speed (cm/s)", "grayscale": "3 raw channels", "line": "3 line flags",
    "cliff": "floor-edge flag", "intervention": "a safety layer changed the command", "estop": "E-stop on",
    "battery_v": "pack voltage", "loop_hz": "safety-loop rate",
    "front_frame / rear_frame": "index of the latest new frame in <cam>.bin, -1 = none yet",
    "front_new / rear_new": "this step brought a new frame",
    "front_age_s / rear_age_s": "age of that frame at this step (NaN = none)",
    "front_offsets / rear_offsets": "byte offsets into <cam>.bin (n_frames + 1)",
}


def _f(v, default=math.nan) -> float:
    return cv._num(v, default)


def pack_episode(d: Path, meta: dict, steps: list[dict], dst: Path, task_map: dict) -> dict:
    """Write one episode; returns its manifest entry."""
    import cv2

    dst.mkdir(parents=True)
    n = len(steps)
    idx = {c: np.full(n, -1, np.int32) for c in CAMS}
    age = {c: np.full(n, np.nan, np.float32) for c in CAMS}
    new = {c: np.zeros(n, bool) for c in CAMS}
    offsets = {c: [0] for c in CAMS}
    last: dict[str, tuple[int, float]] = {}
    unreadable = {c: 0 for c in CAMS}
    files = {c: (dst / f"{c}.bin").open("wb") for c in CAMS}
    try:
        for k, s in enumerate(steps):
            t = _f(s.get("t"))
            for c in CAMS:
                rel = cv.fresh_image(s, c, d)               # exists and decodes (Pillow), else None
                if rel:
                    img = cv2.imread(str(d / rel), cv2.IMREAD_COLOR)
                    if img is None:
                        unreadable[c] += 1
                    else:
                        data = C.encode_jpeg(C.crop_resize(img))
                        files[c].write(data)
                        offsets[c].append(offsets[c][-1] + len(data))
                        last[c] = (len(offsets[c]) - 2, t)
                        new[c][k] = True
                if c in last:
                    idx[c][k] = last[c][0]
                    age[c][k] = t - last[c][1] if math.isfinite(t) and math.isfinite(last[c][1]) else 0.0
    finally:
        for f in files.values():
            f.close()

    arr = {
        "t": np.array([_f(s.get("t")) for s in steps], np.float64),
        "action": np.clip(np.array([[_f(s.get("steer"), 0) / 30, _f(s.get("speed"), 0) / 100] for s in steps], np.float32).reshape(-1, 2), -1, 1),
        "joy": np.clip(np.array([[_f(s.get("joy_steer"), 0) / 30, _f(s.get("joy_speed"), 0) / 100] for s in steps], np.float32).reshape(-1, 2), -1, 1),
        "pan_tilt": np.array([[_f(s.get("pan"), 0) / 90, _f(s.get("tilt"), 0) / 65] for s in steps], np.float32).reshape(-1, 2),
        "ultrasonic_cm": np.array([_f(s.get("ultrasonic_cm")) for s in steps], np.float32),
        "sonar_ok": np.array([bool(s.get("sonar_ok", True)) for s in steps]),
        "closing_speed": np.array([_f(s.get("closing_speed"), 0) for s in steps], np.float32),
        "grayscale": np.array([(list(s.get("grayscale") or []) + [0, 0, 0])[:3] for s in steps], np.float32).reshape(-1, 3),
        "line": np.array([(list(s.get("line") or []) + [0, 0, 0])[:3] for s in steps], np.float32).reshape(-1, 3),
        "cliff": np.array([bool(s.get("cliff")) for s in steps]),
        "intervention": np.array([bool(s.get("intervention")) for s in steps]),
        "estop": np.array([bool(s.get("estop")) for s in steps]),
        "battery_v": np.array([_f(s.get("battery_v")) for s in steps], np.float32),
        "loop_hz": np.array([_f(s.get("loop_hz")) for s in steps], np.float32),
    }
    for c in CAMS:
        arr[f"{c}_frame"], arr[f"{c}_new"], arr[f"{c}_age_s"] = idx[c], new[c], age[c]
        arr[f"{c}_offsets"] = np.asarray(offsets[c], np.int64)
    np.savez(dst / "steps.npz", **arr)
    with (dst / "extras.jsonl").open("w") as f:
        for s in steps:
            f.write(json.dumps({"step": s.get("step"), "mode": s.get("mode"), "intervention": s.get("intervention"),
                                "detections": s.get("detections"), "gps": s.get("gps"),
                                "heading_deg": s.get("heading_deg"), "heading_src": s.get("heading_src"),
                                "battery_soc": s.get("battery_soc")}) + "\n")

    cams = {}
    for c in CAMS:
        h = cv.camera_health(steps, c, d)
        usable = len(cv.usable_rows(steps, [c], False, d)) if any(s.get(c) for s in steps) else 0
        cams[c] = {"frames": len(offsets[c]) - 1, "referenced": sum(1 for s in steps if s.get(c)),
                   "broken": h["broken"] + unreadable[c], "frozen": bool(any(s.get(c) for s in steps) and h["frozen"]),
                   "usable_steps": usable, "trainable": cv.skip_reason(steps, [c], d) is None}
    result = meta.get("result")
    moves = any(abs(_f(s.get("speed"), 0)) > 0.5 for s in steps)
    flags = []
    if result != "success":
        flags.append(result or "unfinished")
    flags += [f"{c}_frozen" for c in CAMS if cams[c]["frozen"]]
    flags += [f"{c}_missing" for c in CAMS if cams[c]["referenced"] == 0]
    flags += [f"{c}_broken_images" for c in CAMS if cams[c]["broken"]]
    flags += [] if moves else ["no_driving"]
    interv = round(100 * float(arr["intervention"].mean()), 1) if n else 0.0
    if interv > 10:
        flags.append("many_interventions")
    task_rec = " ".join(str(meta.get("task") or "?").split())
    return {"task": cv.task_of(meta, task_map), "task_recorded": task_rec, "result": result or "unfinished",
            "steps": n, "duration_s": _f(meta.get("duration_s")), "rate_hz": _f(meta.get("rate_hz")),
            "scene": meta.get("scene") or "", "lighting": meta.get("lighting") or "", "notes": meta.get("notes") or "",
            "started_unix": _f(meta.get("started")), "cameras": cams, "moves": moves,
            "intervened_steps_pct": interv, "flags": flags}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("data/teleop"))
    ap.add_argument("--out", type=Path, default=Path("data/datasets/picar_teleop_pack"))
    ap.add_argument("--task-map", type=Path, help="default: <src>/task_map.json")
    ap.add_argument("--val-frac", type=float, default=0.2, help="episodes held out (by episode id, stable)")
    ap.add_argument("--force", action="store_true", help="replace an existing pack at --out")
    args = ap.parse_args(argv)

    src, out = args.src.resolve(), args.out.resolve()
    if out == src or src in out.parents:
        print("--out must not be inside the recordings folder", file=sys.stderr)
        return 2
    if out.exists():
        if not (args.force and (out / "manifest.json").is_file()
                and json.loads((out / "manifest.json").read_text()).get("format") == PACK_FORMAT):
            print(f"{out} exists - use --force to replace a previous pack (only a pack is ever replaced)", file=sys.stderr)
            return 2
    task_map = cv.load_task_map(args.task_map or (src / cv.TASK_MAP_FILE))
    eps = cv.episodes(src)
    if not eps:
        print(f"no episodes in {src}", file=sys.stderr)
        return 1
    tmp = out.with_name(out.name + ".part")
    if tmp.exists():
        shutil.rmtree(tmp)
    t0 = time.time()
    entries = {}
    for d, meta, steps in eps:
        e = pack_episode(d, meta, steps, tmp / "episodes" / d.name, task_map)
        e["split"] = C.split_of(d.name, args.val_frac)
        entries[d.name] = e
        print(f"  {d.name}: {e['steps']} steps, front {e['cameras']['front']['frames']} / rear "
              f"{e['cameras']['rear']['frames']} frames, {e['split']}, flags: {', '.join(e['flags']) or '-'}", flush=True)
    report = cv.qa(src, task_map)
    manifest = {
        "format": PACK_FORMAT, "version": VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": str(args.src), "image": [C.IMG_H, C.IMG_W], "jpeg_quality": C.JPEG_QUALITY, "color": "BGR",
        "max_stale_s": cv.MAX_STALE_S, "min_fresh": cv.MIN_FRESH, "min_rows": cv.MIN_ROWS, "val_frac": args.val_frac,
        "conventions": {"steer_norm": "steer_deg / 30, negative = left, positive = right",
                        "speed_norm": "speed % / 100, negative = reverse", "pan": "pan_deg / 90 (+ = right)",
                        "tilt": "tilt_deg / 65 (+ = up)"},
        "step_arrays": STEP_ARRAYS, "episodes": entries,
        "totals": {"episodes": len(entries), "steps": sum(e["steps"] for e in entries.values()),
                   "trainable_front_success": sum(1 for e in entries.values()
                                                  if e["result"] == "success" and e["cameras"]["front"]["trainable"]),
                   "trainable_rear_success": sum(1 for e in entries.values()
                                                 if e["result"] == "success" and e["cameras"]["rear"]["trainable"])},
        "qa": report,
    }
    C.dump_json(manifest, tmp / "manifest.json")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(json.dumps(manifest["totals"], indent=2))
    print(f"pack: {out} ({size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
