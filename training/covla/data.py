"""PyTorch datasets: pre-training shards (CoVLA from preprocess.py, FrodoBots from frodobots.py) and PiCar teleop episodes - either the raw recordings
(data/teleop, read in place) or a pack made by training/vla/pack_teleop.py (same selection rules).

Both yield the same sample layout:
  images (T,3,H,W) uint8, tokens (L,) int64, proprio (T,4), actions (CHUNK,2), act_mask (CHUNK,),
  traj (P,2), traj_mask () , domain (str)
Augmentation (training only): brightness/contrast jitter, small shifts, and a horizontal mirror that
also negates steering, mirrors the path and swaps "left"/"right" in the instruction.
Teleop episodes are only read; episodes that can't be used (frozen front camera, no driving, not a
success) are skipped here, never deleted.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from training.covla import common as C

PACK_FORMAT = "picar-teleop-pack"      # training/vla/pack_teleop.py


def _augment(frames: np.ndarray, rng: random.Random) -> np.ndarray:
    """frames: (T,H,W,3) uint8, same jitter/shift for the whole history."""
    a = frames.astype(np.float32)
    gain, bias = rng.uniform(0.75, 1.25), rng.uniform(-20, 20)
    a = np.clip(a * gain + bias, 0, 255)
    dx, dy = rng.randint(-6, 6), rng.randint(-4, 4)
    a = np.roll(a, (dy, dx), axis=(1, 2))
    return a.astype(np.uint8)


def _pack(frames: np.ndarray, tokens, proprio, actions, act_mask, traj, traj_mask, domain: str) -> dict:
    return {"images": torch.from_numpy(np.ascontiguousarray(frames.transpose(0, 3, 1, 2))),
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "proprio": torch.from_numpy(np.asarray(proprio, np.float32)),
            "actions": torch.from_numpy(np.asarray(actions, np.float32)),
            "act_mask": torch.from_numpy(np.asarray(act_mask, np.float32)),
            "traj": torch.from_numpy(np.asarray(traj, np.float32)),
            "traj_mask": torch.tensor(float(traj_mask)),
            "domain": domain}


class CovlaShards(Dataset):
    def __init__(self, root: Path, split: str, vocab: C.Vocab | None = None, augment: bool = False,
                 caption_dropout: float = 0.3, mirror_p: float = 0.5, max_scenes: int = 0):
        self.root = Path(root)
        man = json.loads((self.root / "manifest.json").read_text())
        self.domain = man.get("domain", "covla")       # which action head these targets belong to
        ids = sorted(s for s, v in man["scenes"].items() if v["split"] == split)
        if max_scenes:
            ids = ids[:max_scenes]
        self.scenes, self.index = [], []
        for k, sid in enumerate(ids):
            d = self.root / "scenes" / sid
            with np.load(d / "meta.npz") as m:
                meta = {key: m[key] for key in ("offsets", "actions", "act_mask", "traj", "traj_mask", "proprio", "caption")}
                meta["captions"] = json.loads(bytes(m["captions_json"]).decode())
            meta["bin"] = d / "frames.bin"
            self.scenes.append(meta)
            self.index.extend((k, i) for i in range(len(meta["caption"])))
        self.vocab, self.augment = vocab, augment
        self.caption_dropout, self.mirror_p = caption_dropout, mirror_p
        self._fh: dict[int, object] = {}

    def captions(self) -> list[str]:
        return [c for s in self.scenes for c in s["captions"]]

    def __len__(self) -> int:
        return len(self.index)

    def _frame(self, k: int, i: int) -> np.ndarray:
        s = self.scenes[k]
        fh = self._fh.get(k)
        if fh is None:
            if len(self._fh) > 64:                     # keep few files open per worker
                for f in self._fh.values():
                    f.close()
                self._fh.clear()
            fh = self._fh[k] = open(s["bin"], "rb")
        a, b = int(s["offsets"][i]), int(s["offsets"][i + 1])
        fh.seek(a)
        return C.decode_jpeg(fh.read(b - a))

    def __getitem__(self, n: int) -> dict:
        k, i = self.index[n]
        s = self.scenes[k]
        rng = random.Random() if self.augment else random.Random(n)
        hist = [max(0, i - (C.HISTORY - 1 - j)) for j in range(C.HISTORY)]     # repeat the first frame at a clip start
        frames = np.stack([self._frame(k, j) for j in hist])
        actions, traj = s["actions"][i].copy(), s["traj"][i].copy()
        text = s["captions"][s["caption"][i]]
        if self.augment and rng.random() < self.caption_dropout:
            text = ""
        mirror = self.augment and rng.random() < self.mirror_p
        if self.augment:
            frames = _augment(frames, rng)
        if mirror:
            frames = frames[:, :, ::-1]
            actions[:, 0] *= -1
            traj[:, 1] *= -1
        tokens = self.vocab.encode(text, mirror=mirror) if self.vocab else [C.PAD] * C.MAX_TOKENS
        proprio = s["proprio"][hist]
        return _pack(frames, tokens, proprio, actions, s["act_mask"][i], traj, s["traj_mask"][i], self.domain)


class TeleopEpisodes(Dataset):
    """PiCar teleop recordings (picar_os/teleop_recorder.py format), front camera only."""

    def __init__(self, src: Path, split: str, vocab: C.Vocab | None = None, augment: bool = False,
                 val_frac: float = 0.2, results=("success",), drop_intervened: bool = False,
                 task_map: Path | None = None, mirror_p: float = 0.0):
        # no mirroring by default: a recorded route in one room ("drive to hall") mirrored is a different
        # route, unlike CoVLA, where the caption describes the motion and is mirrored with it
        from training.vla import convert_to_lerobot as cv

        self.src = Path(src)
        self.items: list[tuple[int, int]] = []
        self.episodes: list[dict] = []
        self.skipped: dict[str, str] = {}
        self.vocab, self.augment, self.mirror_p = vocab, augment, mirror_p
        self._cache: dict[tuple[int, int], np.ndarray] = {}
        man = self.src / "manifest.json"
        if man.is_file():
            data = json.loads(man.read_text())
            if data.get("format") == PACK_FORMAT:       # training/vla/pack_teleop.py output
                self._init_pack(data, split, val_frac, results, drop_intervened,
                                cv.load_task_map(task_map) if task_map else None)
                return
        tmap = cv.load_task_map(task_map or (self.src / cv.TASK_MAP_FILE))
        for d, meta, steps in cv.episodes(self.src, set(results) if results else None):
            why = cv.skip_reason(steps, ["front"], d, drop_intervened)
            if why:
                self.skipped[d.name] = why
                continue
            if C.split_of(d.name, val_frac) != split:
                continue
            rows = cv.usable_steps(steps, "front", drop_intervened, d)
            if len(rows) < C.HISTORY:
                self.skipped[d.name] = "too few usable steps"
                continue
            acts = np.array([[cv._num(s.get("steer")) / 30.0, cv._num(s.get("speed")) / 100.0] for s, _ in rows], np.float32)
            prop = []
            for s, _ in rows:
                us = cv._num(s.get("ultrasonic_cm"), math.nan)
                ok = math.isfinite(us) and bool(s.get("sonar_ok", True))
                prop.append([0.0, 0.0, min(max(us, 0.0), C.ULTRASONIC_MAX_CM) / C.ULTRASONIC_MAX_CM if ok else 1.0, 1.0 if ok else 0.0])
            ep = {"dir": d, "task": cv.task_of(meta, tmap), "images": [img for _, img in rows],
                  "actions": np.clip(acts, -1, 1), "proprio": np.asarray(prop, np.float32)}
            self._add(ep)

    def _add(self, ep: dict) -> None:
        k = len(self.episodes)
        self.episodes.append(ep)
        self.items.extend((k, i) for i in range(len(ep["actions"])))

    def _init_pack(self, man: dict, split: str, val_frac: float, results, drop_intervened: bool,
                   task_map: dict | None) -> None:
        """Same selection rules as the raw recordings (convert_to_lerobot.usable_rows / skip_reason)."""
        max_stale, min_rows = float(man["max_stale_s"]), int(man["min_rows"])
        for eid, e in sorted(man["episodes"].items()):
            if results and e["result"] not in results:
                continue
            cam = e["cameras"]["front"]
            if cam["referenced"] == 0:
                self.skipped[eid] = "no front camera images"
                continue
            if cam["frozen"]:
                self.skipped[eid] = f"front camera frozen ({cam['frames']}/{e['steps']} steps have a new frame)"
                continue
            d = self.src / "episodes" / eid
            with np.load(d / "steps.npz") as z:
                a = {k: z[k] for k in ("action", "ultrasonic_cm", "sonar_ok", "intervention",
                                       "front_frame", "front_age_s", "front_offsets")}
            age = np.nan_to_num(a["front_age_s"], nan=0.0)
            ok = (a["front_frame"] >= 0) & (age <= max_stale + 1e-6)
            if drop_intervened:
                ok &= ~a["intervention"]
            rows = np.flatnonzero(ok)
            if len(rows) < min_rows:
                self.skipped[eid] = f"only {len(rows)} usable steps"
                continue
            if C.split_of(eid, val_frac) != split:
                continue
            us = a["ultrasonic_cm"][rows].astype(np.float64)
            good = np.isfinite(us) & a["sonar_ok"][rows]
            prop = np.zeros((len(rows), 4), np.float32)
            prop[:, 2] = np.where(good, np.clip(np.nan_to_num(us), 0, C.ULTRASONIC_MAX_CM) / C.ULTRASONIC_MAX_CM, 1.0)
            prop[:, 3] = good
            task = (task_map or {}).get(e["task_recorded"].lower(), e["task"]) if task_map else e["task"]
            self._add({"dir": d, "task": task, "pack_frames": a["front_frame"][rows],
                       "offsets": a["front_offsets"], "actions": a["action"][rows].astype(np.float32),
                       "proprio": prop})

    def tasks(self) -> list[str]:
        return sorted({e["task"] for e in self.episodes})

    def __len__(self) -> int:
        return len(self.items)

    def _frame(self, k: int, i: int) -> np.ndarray:
        key = (k, i)
        img = self._cache.get(key)
        if img is None:
            import cv2

            e = self.episodes[k]
            if "pack_frames" in e:                             # pack: already 160x120 JPEG in front.bin
                f = int(e["pack_frames"][i])
                a, b = int(e["offsets"][f]), int(e["offsets"][f + 1])
                with open(e["dir"] / "front.bin", "rb") as fh:
                    fh.seek(a)
                    img = C.decode_jpeg(fh.read(b - a))
            else:
                raw = cv2.imread(str(e["dir"] / e["images"][i]), cv2.IMREAD_COLOR)
                if raw is None:
                    raise ValueError(f"unreadable image {e['dir'] / e['images'][i]}")
                img = C.crop_resize(raw)
            self._cache[key] = img                             # teleop sets are small: cache decoded frames
        return img

    def __getitem__(self, n: int) -> dict:
        k, i = self.items[n]
        e = self.episodes[k]
        rng = random.Random() if self.augment else random.Random(n)
        hist = [max(0, i - (C.HISTORY - 1 - j)) for j in range(C.HISTORY)]
        frames = np.stack([self._frame(k, j) for j in hist])
        idx = np.arange(i, i + C.CHUNK)
        mask = (idx < len(e["actions"])).astype(np.float32)
        actions = e["actions"][np.minimum(idx, len(e["actions"]) - 1)].copy()
        mirror = self.augment and rng.random() < self.mirror_p
        if self.augment:
            frames = _augment(frames, rng)
        if mirror:
            frames = frames[:, :, ::-1]
            actions[:, 0] *= -1
        tokens = self.vocab.encode(e["task"], mirror=mirror) if self.vocab else [C.PAD] * C.MAX_TOKENS
        return _pack(frames, tokens, e["proprio"][hist], actions, mask,
                     np.zeros((C.TRAJ_POINTS, 2), np.float32), 0.0, "picar")
