"""FrodoBots-7K (small tele-operated sidewalk robots) -> the same training shards as preprocess.py.

Source: huggingface.co/datasets/BitRobot/berkeley-frodobots-lerobot-7k (LeRobot v3, 10 Hz, AV1 video).

  python training/covla/frodobots.py download --root ~/frodobots --videos 8
  python training/covla/frodobots.py convert  --root ~/frodobots --out ~/frodobots_shards
  python -m training.covla.train pretrain --shards ~/frodobots_shards --out runs/frodobots_pre

What was measured on a sample (561 recordings from the start, middle and end) and is applied here:
  * the driver's command is observation.action_original. observation.action_mbra did not match the
    commands, wheels, gyro or pictures at all, and `action` has impossible values elsewhere in the set.
  * full command = about 0.8 m/s and 0.6 rad/s; angular + = LEFT, so it is negated (car: + = right).
  * in 152 of the 935 front videos the index does not add up (recordings overlap or leave gaps). In the
    one examined, two of three sets of recordings had steering that did not belong to the pictures.
    Such videos are neither downloaded nor converted.
  * the picture reacts late, so a frame is paired with the command given --delay frames earlier.
The robot steers with its wheel speeds. Its path curvature (turn rate / speed) is converted to the
front-wheel angle that makes the PiCar drive the same curve, as a fraction of STEER_REF_DEG. Turning on the spot has no such angle
and is left out, as are standing still, reversing, a stuck robot and a frozen camera.

There are no instructions in this dataset: captions are empty and the model cannot learn language
from it. Recordings of one place stay in one split (GPS cell of about 1 km), so validation is on
places the model has not seen.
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

REPO = "BitRobot/berkeley-frodobots-lerobot-7k"
DOMAIN = "frodobots"
VERSION = 1
FRONT = "videos/observation.images.front"

MPS_PER_CMD = 0.8            # measured: GPS distance on straight stretches / linear command
RADPS_PER_CMD = 0.6          # measured: gyro and heading change in steady turns / angular command
PICAR_WHEELBASE_M = 0.095    # picar_os/fusion.py
STEER_REF_DEG = 6.0          # front-wheel angle that counts as steer_norm 1 HERE. These robots curve gently (typical
                             # angle under 1 deg); with the car's 30 deg the training loss would hardly see steering
DELAY = 5                    # frames from command to motion in the picture (0.5 s)

MIN_LIN = 0.1                # slower than this (or reversing) has no useful steering angle
MAX_ANG = 2.0                # commands beyond this are corrupt values
MIN_RPM, MAX_RPM = 5.0, 300.0
MIN_SEGMENT = 20             # 2 s
FROZEN_DIFF = 0.3            # mean grey-level change per pixel below this = same picture again

# observation.state columns used
_GYRO_YAW, _RPM, _LAT, _LON = 11, slice(17, 21), 21, 22


# ================================================================ conversion (NumPy only)
def steer_norm(lin, ang) -> np.ndarray:
    """Robot command -> car steering, -1..1 of STEER_REF_DEG, + = right. NaN where there is no such angle."""
    lin, ang = np.asarray(lin, np.float64), np.asarray(ang, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = (ang * RADPS_PER_CMD) / (lin * MPS_PER_CMD)             # 1/m, + = left
        deg = np.degrees(np.arctan(PICAR_WHEELBASE_M * curvature))
    ok = np.isfinite(deg) & (lin >= MIN_LIN)
    return np.where(ok, np.clip(-deg / STEER_REF_DEG, -1.0, 1.0), np.nan)


def delayed(x: np.ndarray, delay: int) -> np.ndarray:
    """Row t gets the command given `delay` frames earlier; the first rows get NaN."""
    out = np.full(x.shape, np.nan, np.float64)
    if delay < len(x):
        out[delay:] = x[: len(x) - delay] if delay else x
    return out


def targets(command: np.ndarray, state: np.ndarray, delay: int = DELAY) -> tuple[np.ndarray, np.ndarray]:
    """One recording -> (actions (N,2) steer_norm/speed_norm, usable (N,) bool)."""
    cmd = delayed(np.asarray(command, np.float64), delay)
    lin, ang = cmd[:, 0], cmd[:, 1]
    rpm = np.asarray(state, np.float64)[:, _RPM]
    act = np.stack([steer_norm(lin, ang), np.clip(lin, 0.0, 1.0)], -1)
    with np.errstate(invalid="ignore"):
        ok = (lin >= MIN_LIN) & (lin <= 1.0) & (np.abs(ang) <= MAX_ANG)
        ok &= np.isfinite(rpm).all(1) & (np.abs(rpm) <= MAX_RPM).all(1)
        ok &= np.median(rpm, axis=1) > MIN_RPM                              # driving, not pushing against something
    ok &= np.isfinite(act).all(1)
    return act.astype(np.float32), ok


def segments(ok: np.ndarray, min_len: int = MIN_SEGMENT) -> list[tuple[int, int]]:
    """Unbroken runs of usable rows [a, b): the model's 4-frame history must really be 0.1 s apart."""
    edge = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edge[::2], edge[1::2]) if b - a >= min_len]


def chunk_targets(act: np.ndarray, ok: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Actions at t+1..t+CHUNK for rows [a, b), masked where the future row is unusable or missing."""
    idx = np.arange(a, b)[:, None] + np.arange(1, C.CHUNK + 1)[None]
    inside = idx < len(act)
    idx = np.minimum(idx, len(act) - 1)
    mask = inside & ok[idx]
    return np.where(mask[..., None], act[idx], 0.0).astype(np.float32), mask.astype(np.float32)


def place_of(state: np.ndarray) -> str:
    """GPS cell of about 1 km; 'nogps' if the recording has no believable position."""
    ll = np.asarray(state, np.float64)[:, [_LAT, _LON]]
    ll = ll[np.isfinite(ll).all(1) & (np.abs(ll[:, 0]) <= 85) & (np.abs(ll[:, 1]) <= 180) & (np.abs(ll).sum(1) > 0.01)]
    if not len(ll):
        return "nogps"
    lat, lon = np.median(ll, axis=0)
    return f"{lat:.2f}_{lon:.2f}"


def split_places(places: dict[str, int], val_frac: float) -> dict[str, str]:
    """place -> split. Hash order, so adding data does not reshuffle much; whole places only.
    Places without GPS always train: they could be anywhere, also in a validation place."""
    split = {p: "train" for p in places}
    known = sorted(p for p in places if p != "nogps")
    if val_frac <= 0 or len(known) < 2:
        return split
    for p in known:
        split[p] = C.split_of(p, val_frac)
    vals = [p for p in known if split[p] == "val"]
    if not vals:                                    # few places: hold out the smallest one
        split[min(known, key=lambda p: (places[p], p))] = "val"
    elif len(vals) == len(known):
        split[max(known, key=lambda p: (places[p], p))] = "train"
    return split


# ================================================================ files
def _video_rel(chunk: int, file: int) -> str:
    return f"{FRONT}/chunk-{chunk:03d}/file-{file:03d}.mp4"


def _data_rel(chunk: int, file: int) -> str:
    return f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"


def load_index(root: Path) -> dict[tuple[int, int], list[dict]]:
    """(video chunk, video file) -> its recordings, from whichever meta/episodes files are present."""
    import pyarrow.parquet as pq

    cols = {"episode_index": "ep", "length": "n", "data/chunk_index": "dc", "data/file_index": "df",
            f"{FRONT}/chunk_index": "vc", f"{FRONT}/file_index": "vf", f"{FRONT}/from_timestamp": "t0"}
    out: dict[tuple[int, int], list[dict]] = {}
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise SystemExit(f"no meta/episodes files under {root} - run the download step first")
    for f in files:
        for r in pq.read_table(f, columns=list(cols)).to_pylist():
            e = {v: r[k] for k, v in cols.items()}
            out.setdefault((e["vc"], e["vf"]), []).append(e)
    return {k: sorted(v, key=lambda e: e["t0"]) for k, v in sorted(out.items())}


def index_problem(eps: list[dict], fps: float, video_frames: int | None = None) -> str | None:
    """Why the recordings listed for one video cannot be trusted, or None. They must fill the video from
    frame 0 without overlaps or gaps, else pictures get another recording's steering."""
    at = 0
    for e in eps:
        start = round(e["t0"] * fps)
        if start != at:
            return f"recordings {'overlap' if start < at else 'leave a gap'} at frame {min(start, at)}"
        at += e["n"]
    if video_frames is not None and video_frames != at:
        return f"index lists {at} frames, the video has {video_frames}"
    return None


def count_frames(path: Path) -> int:
    import av

    with av.open(str(path)) as box:
        return box.streams.video[0].frames


def spread(items: list, n: int) -> list:
    """n items spread evenly over the list: neighbouring files are often the same robot and place."""
    if n <= 0 or n >= len(items):
        return list(items)
    return [items[int((i + 0.5) * len(items) / n)] for i in range(n)]


def read_frames(path: Path, start: int, count: int, fps: float):
    """Yield (offset, BGR image) for frames start .. start+count-1."""
    import av

    with av.open(str(path)) as box:
        s = box.streams.video[0]
        s.codec_context.thread_count = 2
        box.seek(int(start / fps / s.time_base), stream=s)
        for fr in box.decode(s):
            k = round(float(fr.pts * s.time_base) * fps) - start
            if k < 0:
                continue
            if k >= count:
                return
            yield k, fr.to_ndarray(format="bgr24")


# ================================================================ convert
def write_segment(dst: Path, video: Path, start: int, fps: float, act, ok, state, a: int, b: int) -> str | None:
    """Write rows [a, b) of one recording. Returns a reason if the segment is not usable."""
    data, offsets, still, prev = [], [0], 0, None
    want = 0
    for k, img in read_frames(video, start + a, b - a, fps):
        if k != want:
            return "missing video frames"
        want += 1
        small = C.crop_resize(img)
        grey = small.mean(2)
        still += prev is not None and float(np.abs(grey - prev).mean()) < FROZEN_DIFF
        prev = grey
        data.append(C.encode_jpeg(small))
        offsets.append(offsets[-1] + len(data[-1]))
    if want != b - a:
        return "missing video frames"
    if still > 0.3 * (b - a):
        return "frozen camera"
    actions, mask = chunk_targets(act, ok, a, b)
    keep = mask.any(1)                                  # only the very last row can have no future
    n = int(np.flatnonzero(keep)[-1]) + 1 if keep.any() else 0
    if n < C.HISTORY:
        return "no future actions"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "frames.bin").write_bytes(b"".join(data[:n]))
    # the PiCar has no speed sensor: "no ego speed" and "no ultrasonic", exactly as in fine-tuning
    proprio = np.tile(np.array([0.0, 0.0, 1.0, 0.0], np.float32), (n, 1))
    np.savez(dst / "meta.part.npz", frame_idx=np.arange(a, a + n, dtype=np.int32),
             offsets=np.asarray(offsets[: n + 1], np.int64), actions=actions[:n], act_mask=mask[:n],
             traj=np.zeros((n, C.TRAJ_POINTS, 2), np.float32), traj_mask=np.zeros(n, np.float32),
             proprio=proprio, caption=np.zeros(n, np.int32),
             captions_json=np.frombuffer(json.dumps([""]).encode(), np.uint8),
             sign_pairs=np.stack([act[a:a + n, 0], -np.asarray(state)[a:a + n, _GYRO_YAW]], -1).astype(np.float32),
             fps=np.float32(fps))
    (dst / "meta.part.npz").replace(dst / "meta.npz")
    return None


def convert_video(root: Path, out: Path, key: tuple[int, int], eps: list[dict], delay: int, fps: float) -> dict:
    """All recordings in one video file. The result is stored, so a rerun skips finished files."""
    import pyarrow.parquet as pq

    settings = {"version": VERSION, "delay": delay, "episodes": [e["ep"] for e in eps]}
    done = out / "videos" / f"{key[0]:03d}-{key[1]:03d}.json"
    if done.exists():
        old = json.loads(done.read_text())
        if old["settings"] == settings:
            return old
    want = {e["ep"] for e in eps}
    cmd, st, ep_of, fi = [], [], [], []
    for dc, df in sorted({(e["dc"], e["df"]) for e in eps}):
        t = pq.read_table(root / _data_rel(dc, df), filters=[("episode_index", ">=", min(want)), ("episode_index", "<=", max(want))],
                          columns=["observation.action_original", "observation.state", "episode_index", "frame_index"])
        if not t.num_rows:
            continue
        cmd.append(np.stack(t["observation.action_original"].to_numpy(zero_copy_only=False)))
        st.append(np.stack(t["observation.state"].to_numpy(zero_copy_only=False)))
        ep_of.append(t["episode_index"].to_numpy())
        fi.append(t["frame_index"].to_numpy())
    cmd, st, ep_of, fi = (np.concatenate(x) for x in (cmd, st, ep_of, fi))

    res = {"settings": settings, "scenes": {}, "rows": 0, "frames": 0, "dropped": {}}

    def drop(why: str, n: int) -> None:
        if n:
            res["dropped"][why] = res["dropped"].get(why, 0) + int(n)

    for e in eps:
        rows = np.flatnonzero(ep_of == e["ep"])
        res["rows"] += len(rows)
        if len(rows) != e["n"] or not np.array_equal(fi[rows], np.arange(len(rows))):
            drop("rows do not match the index", len(rows))
            continue
        act, ok = targets(cmd[rows], st[rows], delay)
        segs = segments(ok)
        used = sum(b - a for a, b in segs)
        drop("not driving forward / bad values", (~ok).sum())
        drop("shorter than 2 s", ok.sum() - used)
        place = place_of(st[rows])
        for j, (a, b) in enumerate(segs):
            sid = f"ep{e['ep']:06d}_{j:02d}"
            why = write_segment(out / "scenes" / sid, root / _video_rel(*key), round(e["t0"] * fps), fps, act, ok, st[rows], a, b)
            if why:
                drop(why, b - a)
                continue
            n = b - a
            res["scenes"][sid] = {"place": place, "frames": n}
            res["frames"] += n
    done.parent.mkdir(parents=True, exist_ok=True)
    C.dump_json(res, done)
    return res


def _work(job):
    key = job[2]
    try:
        return key, convert_video(*job)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
        return key, {"error": f"{type(exc).__name__}: {exc}", "scenes": {}, "rows": 0, "frames": 0, "dropped": {}}


def statistics(out: Path, scenes: list[str]) -> dict:
    """Steering spread, and a direction check against the gyro (both + = right)."""
    pairs = [np.load(out / "scenes" / s / "meta.npz")["sign_pairs"] for s in scenes]
    if not pairs:
        return {"frames": 0, "verdict": "no data to check"}
    a = np.concatenate(pairs)
    turn = np.abs(a[:, 0]) > 0.05
    q = a[turn & np.isfinite(a).all(1)]
    corr = round(float(np.corrcoef(q.T)[0, 1]), 3) if len(q) >= 20 and (q.std(0) > 1e-6).all() else None
    return {"frames": len(a), "turning_frames": int(turn.sum()), "steer_std_norm": round(float(a[:, 0].std()), 4),
            "steer_clipped_frac": round(float(np.mean(np.abs(a[:, 0]) >= 1.0)), 4),
            "corr_steer_vs_gyro_right": corr,
            "verdict": "no data to check" if corr is None else
                       "consistent (steer_norm + = right)" if corr > 0.2 else "SUSPICIOUS - do not train on this"}


def cmd_convert(args) -> int:
    info = json.loads((args.root / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    if fps != C.RATE_HZ:
        print(f"dataset runs at {fps} fps, the policy at {C.RATE_HZ} Hz - not supported", file=sys.stderr)
        return 1
    index = load_index(args.root)
    jobs, missing, excluded = [], 0, {}
    for key, eps in index.items():
        if not (args.root / _video_rel(*key)).is_file():
            continue
        if not all((args.root / _data_rel(e["dc"], e["df"])).is_file() for e in eps):
            missing += 1
            continue
        why = index_problem(eps, fps, count_frames(args.root / _video_rel(*key)))
        if why:
            excluded[f"{key[0]:03d}/{key[1]:03d}"] = why
            print(f"  video {key[0]:03d}/{key[1]:03d} left out: {why}", flush=True)
            continue
        jobs.append((args.root, args.out, key, spread(eps, args.episodes_per_video), args.delay, fps))
    if not jobs:
        print(f"no usable front video with its data table under {args.root} - run the download step first", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} video files to convert ({missing} without their data table), {args.workers} workers", flush=True)
    t0, results = time.time(), {}
    with Pool(args.workers) as pool:
        for k, (key, r) in enumerate(pool.imap_unordered(_work, jobs), 1):
            results[key] = r
            print(f"  [{k}/{len(jobs)}] video {key[0]:03d}/{key[1]:03d}: {r['frames']} of {r['rows']} frames "
                  f"{r.get('error', '')}", flush=True)
    scenes = {s: v for key in sorted(results) for s, v in results[key]["scenes"].items()}
    places: dict[str, int] = {}
    for v in scenes.values():
        places[v["place"]] = places.get(v["place"], 0) + v["frames"]
    split = split_places(places, args.val_frac)
    dropped: dict[str, int] = {}
    for r in results.values():
        for why, n in r["dropped"].items():
            dropped[why] = dropped.get(why, 0) + n
    count = {s: sum(v["frames"] for v in scenes.values() if split[v["place"]] == s) for s in ("train", "val")}
    manifest = {
        "version": VERSION, "domain": DOMAIN, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": REPO,
        "image": [C.IMG_H, C.IMG_W], "rate_hz": C.RATE_HZ, "chunk": C.CHUNK, "traj_points": C.TRAJ_POINTS,
        "conventions": {"steer_norm": "front-wheel deg for the same curve / steer_ref_deg, + = right (car convention)",
                        "steer_ref_deg": STEER_REF_DEG,
                        "speed_norm": "linear command, 1 = about 0.8 m/s", "delay_frames": args.delay,
                        "mps_per_cmd": MPS_PER_CMD, "radps_per_cmd": RADPS_PER_CMD, "wheelbase_m": PICAR_WHEELBASE_M},
        # places are only numbered here: exact positions of the robots are not needed for training
        "scenes": {s: {"split": split[v["place"]], "place": sorted(places).index(v["place"])} for s, v in scenes.items()},
        "places": len(places), "frames": sum(count.values()), "frames_by_split": count, "dropped": dropped,
        "excluded_videos": excluded,
        "errors": {f"{k[0]:03d}/{k[1]:03d}": r["error"] for k, r in results.items() if "error" in r},
        "sign_check": statistics(args.out, sorted(scenes)), "seconds": round(time.time() - t0, 1),
    }
    C.dump_json(manifest, args.out / "manifest.json")
    print(json.dumps({k: manifest[k] for k in ("frames_by_split", "places", "dropped", "excluded_videos", "errors", "sign_check", "seconds")}, indent=2))
    if not count["val"]:
        print("WARNING: no validation frames - convert more video files", file=sys.stderr)
    return 1 if manifest["errors"] or not scenes else 0


# ================================================================ download
def cmd_download(args) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    revision = args.revision or api.dataset_info(REPO).sha

    def get(name: str) -> None:
        hf_hub_download(REPO, name, repo_type="dataset", revision=revision, local_dir=args.root)

    sizes = {f.path: f.size for f in api.list_repo_tree(REPO, repo_type="dataset", revision=revision, recursive=True)
             if getattr(f, "size", None) is not None}
    meta = [n for n in sizes if n.startswith("meta/")]
    print(f"index files: {len(meta)}, {sum(sizes[n] for n in meta) / 1e9:.2f} GB (revision {revision[:10]})", flush=True)
    args.root.mkdir(parents=True, exist_ok=True)
    for n in meta:
        get(n)
    index = load_index(args.root)
    fps = float(json.loads((args.root / "meta" / "info.json").read_text())["fps"])
    clean = [k for k in sorted(index) if index_problem(index[k], fps) is None]
    print(f"{len(clean)} of {len(index)} videos have a consistent index", flush=True)
    chosen = spread(clean, args.videos)
    names = [_video_rel(*k) for k in chosen] + sorted({_data_rel(e["dc"], e["df"]) for k in chosen for e in index[k]})
    absent = [n for n in names if n not in sizes]
    if absent:
        print(f"files missing in the repository: {absent[:5]}", file=sys.stderr)
        return 1
    hours = sum(e["n"] for k in chosen for e in index[k]) / 36000
    print(f"{len(chosen)} video files, {hours:.0f} hours of driving, {sum(sizes[n] for n in names) / 1e9:.1f} GB", flush=True)
    if args.list_only:
        return 0
    for i, n in enumerate(names, 1):
        get(n)
        print(f"  [{i}/{len(names)}] {n}", flush=True)
    C.dump_json({"repo": REPO, "revision": revision, "files": names}, args.root / "selection.json")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download", help="fetch some front videos (spread over the dataset) and their tables")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--videos", type=int, default=8, help="video files, about 0.4 GB and 4 hours each")
    p.add_argument("--list-only", action="store_true", help="fetch only the index (0.4 GB) and show the size")
    p.add_argument("--revision", help="dataset commit (default: the newest)")
    p.set_defaults(func=cmd_download)
    p = sub.add_parser("convert", help="write training shards")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--delay", type=int, default=DELAY, choices=range(0, 21), metavar="0-20",
                   help="frames from command to picture (default %(default)s)")
    p.add_argument("--episodes-per-video", type=int, default=0, help="use only N recordings of each file (0 = all)")
    p.add_argument("--val-frac", type=float, default=0.1, help="fraction of PLACES held out")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.set_defaults(func=cmd_convert)
    args = ap.parse_args(argv)
    args.root = args.root.expanduser()
    if args.cmd == "convert":
        args.out = args.out.expanduser()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
