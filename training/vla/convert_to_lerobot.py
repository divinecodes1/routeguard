"""Teleop episodes (data/teleop/<episode>/) -> dataset QA report and a LeRobot v3 dataset.

Run on the workstation / Colab after copying data/teleop from the car:

    python training/vla/convert_to_lerobot.py qa      --src data/teleop
    python training/vla/convert_to_lerobot.py convert --src data/teleop --out datasets/picar_teleop \
        --repo-id <hf_user>/picar_teleop [--results success] [--drop-intervened] [--cameras front,rear]

Feature schema (one row per recorded step, at the episode's rate, default 10 Hz):
  observation.images.<camera> video (H, W, 3)      one per --cameras entry (default front and rear)
  observation.state          float32[12]           STATE_NAMES (normalised sensors + camera pose)
  action                     float32[4]            ACTION_NAMES, the EXECUTED command, normalised
  task                       the episode's instruction (LeRobot maps it to a task index)

What is left out, so it never reaches training (episodes stay on disk untouched):
  - an image that is missing or does not decode (power cut mid-write) counts as no new frame
  - a step whose newest image of any chosen camera is older than MAX_STALE_S is dropped: a step
    without a new frame reuses the previous image only while it is that recent
  - an episode in which a chosen camera froze (new frames in < MIN_FRESH of its steps) is skipped;
    convert such episodes without that camera, e.g. --cameras rear

Task aliases: <src>/task_map.json (or --task-map FILE) maps recorded task names to the one name to
train on, e.g. {"room scout 1": "scout the room"}. Matching ignores case and extra spaces.

LeRobot's create()/add_frame()/save_episode()/finalize() API was not verified against the newest
release (see research notes); pin the lerobot version you install and adjust here if it moved.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
from collections import Counter
from pathlib import Path

STATE_NAMES = ("ultrasonic_norm", "ultrasonic_valid", "closing_speed_norm", "gray_l", "gray_c", "gray_r",
               "line_l", "line_c", "line_r", "cliff", "pan_norm", "tilt_norm")
ACTION_NAMES = ("speed_norm", "steer_norm", "pan_norm", "tilt_norm")
GRAY_MAX = 4095.0
CAMERAS = ("front", "rear")
MAX_STALE_S = 0.5          # reuse a camera's previous image for at most this long
MIN_FRESH = 0.25           # a camera with new frames in fewer of an episode's steps than this has frozen
MIN_ROWS = 10              # episodes with fewer usable steps are skipped
TASK_MAP_FILE = "task_map.json"


def load_episode(d: Path) -> tuple[dict, list[dict]]:
    """An episode's meta and steps. A torn line (battery cut while recording) is skipped instead of
    making the whole episode unreadable; the recorder promises such a cut loses at most one step."""
    meta = json.loads((d / "episode.json").read_text(encoding="utf-8"))
    steps = []
    for x in (d / "steps.jsonl").read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            s = json.loads(x)
        except ValueError:
            continue
        if isinstance(s, dict):
            steps.append(s)
    return meta, steps


def _num(v, default: float = 0.0) -> float:
    """Finite float or default: NaN/inf/garbage in a log must not reach the training tensors."""
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def load_task_map(path: Path | None) -> dict[str, str]:
    """{recorded task (lower case, single spaces): task to train on}; {} if there is no file."""
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a JSON object like {{\"room scout 1\": \"scout the room\"}}")
    return {" ".join(str(k).split()).lower(): " ".join(str(v).split()) for k, v in data.items()}


def task_of(meta: dict, task_map: dict[str, str] | None = None) -> str:
    task = " ".join(str(meta.get("task") or "?").split())
    return (task_map or {}).get(task.lower(), task)


@functools.lru_cache(maxsize=None)
def _decodes(path: str, size: int, mtime_ns: int) -> bool:   # size/mtime: a changed file is checked again
    try:
        from PIL import Image
    except ImportError:                          # no Pillow: at least require a non-empty file
        return size > 0
    try:
        with Image.open(path) as im:
            im.load()                            # a truncated JPEG fails here, not at open()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def image_ok(path: Path) -> bool:
    """The image exists and decodes. A power cut can leave JPEGs that exist but are cut short."""
    try:
        st = path.stat()
    except OSError:
        return False
    return _decodes(str(path), st.st_size, st.st_mtime_ns)


def fresh_image(s: dict, cam: str, d: Path | None) -> str | None:
    """The step's new image for a camera, or None if it has none or the file is missing or broken."""
    img = s.get(cam)
    return img if img and (d is None or image_ok(d / img)) else None


def episodes(src: Path, results: set[str] | None = None) -> list[tuple[Path, dict, list[dict]]]:
    out = []
    for meta_path in sorted(src.glob("*/episode.json")):
        d = meta_path.parent
        try:
            meta, steps = load_episode(d)
        except (OSError, ValueError) as exc:
            print(f"skip {d.name}: unreadable ({exc})")
            continue
        if results and meta.get("result") not in results:
            continue
        out.append((d, meta, steps))
    return out


def state_vector(s: dict) -> list[float]:
    us = _num(s.get("ultrasonic_cm"), math.nan)
    valid = math.isfinite(us) and bool(s.get("sonar_ok", True))
    g = (list(s.get("grayscale") or []) + [0, 0, 0])[:3]
    line = (list(s.get("line") or []) + [0, 0, 0])[:3]
    return [min(max(us, 0.0), 300.0) / 300.0 if valid else 1.0, 1.0 if valid else 0.0,
            max(-100.0, min(100.0, _num(s.get("closing_speed")))) / 100.0,
            *(min(max(_num(v), 0.0), GRAY_MAX) / GRAY_MAX for v in g),
            *(_num(v) for v in line), 1.0 if s.get("cliff") else 0.0,
            _num(s.get("pan")) / 90.0, _num(s.get("tilt")) / 65.0]


def action_vector(s: dict) -> list[float]:
    return [_num(s.get("speed")) / 100.0, _num(s.get("steer")) / 30.0,
            _num(s.get("pan")) / 90.0, _num(s.get("tilt")) / 65.0]


def usable_rows(steps: list[dict], cams: list[str] | tuple[str, ...], drop_intervened: bool,
                d: Path | None = None, max_stale_s: float | None = MAX_STALE_S) -> list[tuple[dict, dict[str, str]]]:
    """(step, {camera: image path}) for the steps every camera has a recent image for.
    A step without a new frame reuses the camera's previous image while that is at most max_stale_s old
    (None: no limit); otherwise, and before a camera's first image, the step is dropped. So a camera
    that froze never pairs one picture with many different actions. An image that is missing on disk
    (erased, lost in a power cut) or does not decode counts as no new frame."""
    out = []
    last: dict[str, tuple[str, float]] = {}
    for s in steps:
        t = _num(s.get("t"), math.nan)
        for c in cams:
            img = fresh_image(s, c, d)
            if img:
                last[c] = (img, t)
        if drop_intervened and s.get("intervention"):
            continue
        imgs = {}
        for c in cams:
            if c not in last:
                break
            img, t_img = last[c]
            if max_stale_s is not None and t - t_img > max_stale_s + 1e-6:   # NaN t compares False: kept
                break
            imgs[c] = img
        else:
            out.append((s, imgs))
    return out


def usable_steps(steps: list[dict], cam: str, drop_intervened: bool, d: Path | None = None,
                 max_stale_s: float | None = MAX_STALE_S) -> list[tuple[dict, str]]:
    """(step, image path) pairs for one camera; see usable_rows."""
    return [(s, imgs[cam]) for s, imgs in usable_rows(steps, [cam], drop_intervened, d, max_stale_s)]


def camera_health(steps: list[dict], cam: str, d: Path | None) -> dict:
    """New frames, broken images and whether the camera froze in this episode."""
    referenced = [s[cam] for s in steps if s.get(cam)]
    fresh = sum(1 for s in steps if fresh_image(s, cam, d))
    return {"fresh": fresh, "broken": len(referenced) - fresh,
            "frozen": bool(steps) and fresh < MIN_FRESH * len(steps)}


def skip_reason(steps: list[dict], cams, d: Path | None, drop_intervened: bool = False) -> str | None:
    """Why an episode can't be converted with these cameras, or None if it can."""
    for c in cams:
        if not any(s.get(c) for s in steps):
            return f"no {c} camera images - leave it out with --cameras"
        h = camera_health(steps, c, d)
        if h["frozen"]:
            return (f"{c} camera frozen ({h['fresh']}/{len(steps)} steps have a new frame) - "
                    f"leave it out with --cameras {','.join(x for x in cams if x != c) or '<other camera>'}")
    n = len(usable_rows(steps, cams, drop_intervened, d))
    return f"only {n} usable steps" if n < MIN_ROWS else None


def qa(src: Path, task_map: dict[str, str] | None = None) -> dict:
    eps = episodes(src)
    tasks, results, renamed = Counter(), Counter(), Counter()
    total = interv = stale_front = estop = 0
    healthy_steps = healthy_stale_front = 0
    seconds = 0.0
    no_rear = 0
    frozen: dict[str, list[str]] = {c: [] for c in CAMERAS}
    broken: dict[str, int] = {}
    no_driving, unfinished = [], []
    choices = {"front+rear": ("front", "rear"), "front": ("front",), "rear": ("rear",)}
    convertible = Counter()
    for d, meta, steps in eps:
        task = task_of(meta, task_map)
        if task != " ".join(str(meta.get("task") or "?").split()):
            renamed[f"{meta.get('task')} -> {task}"] += 1
        tasks[task] += 1
        results[meta.get("result") or "unfinished"] += 1
        if not meta.get("result"):
            unfinished.append(d.name)
        seconds += _num(meta.get("duration_s"))      # a hand-edited / torn value must not abort the QA
        total += len(steps)
        interv += sum(1 for s in steps if s.get("intervention"))
        stale = sum(1 for s in steps if not s.get("front"))
        stale_front += stale
        estop += sum(1 for s in steps if s.get("estop"))
        no_rear += not any(s.get("rear") for s in steps)
        if steps and not any(abs(_num(s.get("speed"))) > 0.5 for s in steps):
            no_driving.append(d.name)
        health = {c: camera_health(steps, c, d) for c in CAMERAS}
        for c, h in health.items():
            if h["frozen"] and any(s.get(c) for s in steps):     # no images at all = no such camera
                frozen[c].append(d.name)
            if h["broken"]:
                broken[d.name] = broken.get(d.name, 0) + h["broken"]
        if not health["front"]["frozen"]:
            healthy_steps += len(steps)
            healthy_stale_front += stale
        if meta.get("result") == "success":
            for name, cams in choices.items():
                convertible[name] += skip_reason(steps, cams, d) is None
    report = {"episodes": len(eps), "steps": total, "minutes": round(seconds / 60, 1),
              "results": dict(results), "episodes_per_task": dict(tasks),
              "intervened_steps_pct": round(100 * interv / total, 1) if total else 0.0,
              "stale_front_pct": round(100 * stale_front / total, 1) if total else 0.0,
              "estop_steps": estop, "episodes_without_rear": no_rear,
              "frozen_camera_episodes": {c: v for c, v in frozen.items() if v},
              "broken_images": broken, "episodes_without_driving": no_driving,
              "unfinished_episodes": unfinished,
              "convertible_success_episodes": {k: convertible[k] for k in choices},
              "advice": []}
    if renamed:
        report["task_aliases_applied"] = dict(renamed)
    for task, n in tasks.items():
        if n < 50:
            report["advice"].append(f"'{task}': {n} episodes - SmolVLA guidance is ~50 per task (25 was not enough)")
    for c, v in report["frozen_camera_episodes"].items():
        report["advice"].append(f"{c} camera froze in {len(v)} episode(s) - the converter skips them unless you "
                                f"leave that camera out (--cameras ...); check the camera before recording")
    if healthy_steps and 100 * healthy_stale_front / healthy_steps > 20:
        report["advice"].append("many steps have no fresh front frame - lower the record rate or image size")
    if broken:
        report["advice"].append(f"{sum(broken.values())} images do not decode (power cut?) - the converter treats them as missing")
    if no_driving:
        report["advice"].append(f"{len(no_driving)} episode(s) never move the car - mark them failure or map them to their own task")
    if report["intervened_steps_pct"] > 10:
        report["advice"].append("safety layers changed >10% of commands - drive more carefully or use --drop-intervened")
    return report


def convert(src: Path, out: Path, repo_id: str, results: set[str], drop_intervened: bool,
            cams: list[str], task_map: dict[str, str] | None = None) -> None:
    import numpy as np
    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset   # pip install lerobot (pin the version)

    if not cams or any(c not in CAMERAS for c in cams):
        raise SystemExit(f"--cameras takes one or more of {', '.join(CAMERAS)}")
    eps = []
    for d, meta, steps in episodes(src, results):
        why = skip_reason(steps, cams, d, drop_intervened)
        if why:
            print(f"skip {d.name}: {why}")
        else:
            eps.append((d, meta, steps))
    if not eps:
        raise SystemExit("no episodes to convert - check --src, --results and --cameras (run qa first)")
    fps = {round(m.get("rate_hz", 10)) for _, m, _ in eps}
    if len(fps) != 1:
        raise SystemExit(f"episodes use different rates {fps}; convert each rate separately")
    d0, _, st0 = eps[0]
    _, imgs0 = usable_rows(st0, cams, drop_intervened, d0)[0]
    with Image.open(d0 / imgs0[cams[0]]) as im:
        w, h = im.size
    video = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    features = {f"observation.images.{c}": dict(video) for c in cams}
    features["observation.state"] = {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)}
    features["action"] = {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": list(ACTION_NAMES)}
    ds = LeRobotDataset.create(repo_id=repo_id, fps=fps.pop(), features=features, root=out,
                               robot_type="picar_x", use_videos=True)
    tasks = Counter()
    for d, meta, steps in eps:
        task = task_of(meta, task_map)
        for s, imgs in usable_rows(steps, cams, drop_intervened, d):
            frame = {"observation.state": np.asarray(state_vector(s), dtype=np.float32),
                     "action": np.asarray(action_vector(s), dtype=np.float32),
                     "task": task}
            for c, rel in imgs.items():
                img = Image.open(d / rel).convert("RGB")
                if img.size != (w, h):        # every frame must match the declared feature shape
                    img = img.resize((w, h))
                frame[f"observation.images.{c}"] = np.asarray(img)
            ds.add_frame(frame)
        ds.save_episode()
        tasks[task] += 1
    ds.finalize()          # without this the parquet files are incomplete
    print(f"wrote {sum(tasks.values())} episodes to {out} (cameras: {', '.join(cams)}; tasks: {dict(tasks)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("qa", help="dataset health report")
    c = sub.add_parser("convert", help="write a LeRobot v3 dataset")
    for p in (q, c):
        p.add_argument("--src", type=Path, default=Path("data/teleop"))
        p.add_argument("--task-map", type=Path, default=None,
                       help=f"JSON {{recorded task: task to train on}} (default: <src>/{TASK_MAP_FILE} if present)")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--repo-id", required=True)
    c.add_argument("--results", default="success", help="comma-separated: success,failure")
    c.add_argument("--drop-intervened", action="store_true", help="drop steps a safety layer changed")
    c.add_argument("--cameras", default="front,rear", help="comma-separated cameras to include: front,rear")
    c.add_argument("--no-rear", action="store_true", help="same as leaving rear out of --cameras")
    a = ap.parse_args()
    if a.task_map and not a.task_map.is_file():
        raise SystemExit(f"--task-map {a.task_map}: no such file")
    tmap = load_task_map(a.task_map or a.src / TASK_MAP_FILE)
    if a.cmd == "qa":
        print(json.dumps(qa(a.src, tmap), indent=2))
    else:
        cams = [x.strip() for x in a.cameras.split(",") if x.strip() and not (a.no_rear and x.strip() == "rear")]
        results = {x.strip() for x in a.results.split(",") if x.strip()}   # "success, failure" works too
        convert(a.src, a.out, a.repo_id, results, a.drop_intervened, cams, tmap)


if __name__ == "__main__":
    main()
