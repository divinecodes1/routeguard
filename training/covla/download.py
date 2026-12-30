"""Download a reproducible subset of CoVLA (gated: accept the terms on Hugging Face and log in first).

  pip install huggingface_hub
  huggingface-cli login                     # or: hf auth login (newer huggingface_hub)
  python training/covla/download.py --root D:/covla --scenes 500

What it does:
  1. Lists the dataset's files and picks --scenes videos with a seeded hash, so the same command
     always picks the same scenes (and a later, larger run is a superset of a smaller one).
  2. Downloads those videos plus the small files (metadata.jsonl, README, tutorial, license).
  3. Downloads states.tar.gz (~12 GB, one archive for all scenes) and captions.tar.gz, and extracts
     only the members that belong to the chosen scenes. --delete-archives removes the archives
     afterwards to save disk (they are needed again for a larger run).
Writes <root>/selection.json. Total for 500 scenes: roughly 25 GB of video + the 12 GB archive.

License (dataset card): academic and non-commercial use only; no redistribution of the data or of
derivatives without Turing Inc.'s written permission; credit Turing in publications.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.covla.covla_io import VIDEO_EXT, scene_id  # noqa: E402

REPO = "turing-motors/CoVLA-Dataset"
SMALL_FILES = ("metadata.jsonl", "README.md", "tutorial.ipynb", "covla_dataset_license.pdf")
ARCHIVES = ("states.tar.gz", "captions.tar.gz")


def pick(video_paths: list[str], n: int, seed: int) -> list[str]:
    """Deterministic subset: sort by a seeded hash of the scene id. n <= 0 means all."""
    key = lambda p: hashlib.sha1(f"{seed}:{scene_id(Path(p))}".encode()).hexdigest()  # noqa: E731
    ranked = sorted(video_paths, key=key)
    return ranked if n <= 0 else ranked[:n]


def member_scene(name: str) -> str:
    return scene_id(Path(name))


def extract_selected(archive: Path, dest: Path, scenes: set[str], everything: bool = False) -> dict:
    """Extract members whose file name is a chosen scene id (states/<scene>.jsonl etc.)."""
    n_total = n_out = 0
    examples = []
    with tarfile.open(archive, "r:*") as tar:
        for m in tar:
            if not m.isfile():
                continue
            n_total += 1
            if len(examples) < 5:
                examples.append(m.name)
            if not (everything or member_scene(m.name) in scenes):
                continue
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest.resolve())):       # no ../ escapes from the archive
                raise ValueError(f"unsafe path in archive: {m.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(m)
            if src is None:
                continue
            with src, open(target, "wb") as f:
                while chunk := src.read(1 << 20):
                    f.write(chunk)
            n_out += 1
    return {"archive": archive.name, "members": n_total, "extracted": n_out, "example_members": examples}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="local folder for the dataset")
    ap.add_argument("--scenes", type=int, default=500, help="number of 30 s scenes (0 = all 10,000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--list-only", action="store_true", help="show what would be downloaded and stop")
    ap.add_argument("--delete-archives", action="store_true", help="remove the .tar.gz files after extracting")
    ap.add_argument("--workers", type=int, default=8, help="parallel video downloads")
    args = ap.parse_args(argv)

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    files = api.list_repo_files(args.repo, repo_type="dataset")
    videos = [f for f in files if f.lower().startswith("videos/") and f.lower().endswith(VIDEO_EXT)]
    if not videos:
        print("no video files found under videos/ - the layout changed; files seen:", files[:30], file=sys.stderr)
        return 1
    chosen = pick(videos, args.scenes, args.seed)
    ids = sorted(scene_id(Path(p)) for p in chosen)
    print(f"{len(videos)} videos in {args.repo}; chosen {len(chosen)} (seed {args.seed})")
    if args.list_only:
        print("\n".join(chosen[:20]) + ("\n..." if len(chosen) > 20 else ""))
        return 0

    args.root.mkdir(parents=True, exist_ok=True)
    present = set(files)
    snapshot_download(args.repo, repo_type="dataset", local_dir=args.root, max_workers=args.workers,
                      allow_patterns=chosen + [f for f in SMALL_FILES if f in present])
    report = {"repo": args.repo, "seed": args.seed, "scenes": ids, "archives": []}
    for name in ARCHIVES:
        if name not in present:
            report["archives"].append({"archive": name, "missing": True})
            continue
        path = Path(hf_hub_download(args.repo, name, repo_type="dataset", local_dir=args.root / "_archives"))
        print(f"extracting chosen scenes from {name} ...", flush=True)
        r = extract_selected(path, args.root, set(ids), everything=(name == "captions.tar.gz" and args.scenes <= 0))
        report["archives"].append(r)
        print(f"  {r['extracted']} of {r['members']} files")
        if r["extracted"] == 0:
            print(f"  WARNING: no member of {name} matched a chosen scene id; member names look like "
                  f"{r['example_members']} - send this output so the matching can be fixed", file=sys.stderr)
        if args.delete_archives:
            path.unlink()
    (args.root / "selection.json").write_text(json.dumps(report, indent=2))
    print(f"done -> {args.root}  (next: python training/covla/inspect_covla.py --root {args.root})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
