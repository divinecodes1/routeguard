"""Train the small VLA policy: pre-train on CoVLA or FrodoBots, then fine-tune on the PiCar teleop recordings.

  python -m training.covla.train pretrain --shards D:/covla_shards --out runs/covla_pre --epochs 15
  python -m training.covla.train finetune --teleop data/teleop --init runs/covla_pre/best.pt --out runs/picar_ft

Runs on a CUDA GPU if there is one (mixed precision), else Apple MPS, else CPU. Each run folder gets
best.pt (lowest validation loss), last.pt, metrics.jsonl and summary.json. Every number in them
comes from the run itself. --smoke runs a few batches only, to check an installation end to end.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from training.covla import common as C  # noqa: E402
from training.covla.data import CovlaShards, TeleopEpisodes  # noqa: E402
from training.covla.model import PolicyNet, load_checkpoint  # noqa: E402

STEER_UNITS = {"covla": (C.COVLA_STEER_REF_DEG, "steering-wheel deg"), "picar": (30.0, "deg"), "frodobots": (6.0, "deg")}
SPEED_UNITS = {"covla": (C.COVLA_SPEED_REF, "m/s"), "picar": (100.0, "%"), "frodobots": (0.8, "m/s")}


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def losses(out: dict, batch: dict, traj_weight: float) -> tuple[torch.Tensor, dict]:
    m = batch["act_mask"].unsqueeze(-1)
    per = F.smooth_l1_loss(out["actions"], batch["actions"], reduction="none", beta=0.05) * m
    act = per.sum() / (m.sum() * 2).clamp(min=1.0)
    loss = act
    parts = {"action": act.detach()}
    tm = batch["traj_mask"]
    if traj_weight > 0 and tm.sum() > 0:
        tl = (F.smooth_l1_loss(out["traj"], batch["traj"], reduction="none", beta=0.05).mean((1, 2)) * tm).sum() / tm.sum()
        loss = loss + traj_weight * tl
        parts["traj"] = tl.detach()
    return loss, parts


def to_device(batch: dict, dev: torch.device) -> dict:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(net: PolicyNet, loader: DataLoader, dev: torch.device, domain: str, traj_weight: float,
             max_batches: int = 0) -> dict:
    net.eval()
    tot = n = 0.0
    err = torch.zeros(2, dtype=torch.float64)
    cnt = 0.0
    for b, batch in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        batch = to_device(batch, dev)
        out = net(batch["images"], batch["tokens"], batch["proprio"], domain)
        loss, _ = losses(out, batch, traj_weight)
        tot += float(loss) * len(batch["tokens"])
        n += len(batch["tokens"])
        m = batch["act_mask"][:, 0]                      # first step of the chunk = what gets executed now
        err += ((out["actions"][:, 0] - batch["actions"][:, 0]).abs() * m.unsqueeze(-1)).sum(0).double().cpu()
        cnt += float(m.sum())
    net.train()
    if not n:
        return {}
    (sref, su), (vref, vu) = STEER_UNITS[domain], SPEED_UNITS[domain]
    mae = (err / max(cnt, 1.0)).tolist()
    return {"loss": tot / n, "steer_mae_norm": mae[0], "speed_mae_norm": mae[1],
            f"steer_mae_{su.replace(' ', '_')}": mae[0] * sref, f"speed_mae_{vu}": mae[1] * vref, "samples": int(n)}


def save(path: Path, net: PolicyNet, vocab: C.Vocab, stage: str, domain: str, args, epoch: int, metrics: dict) -> None:
    ck = {"model": net.state_dict(), "model_config": dict(net.config), "vocab": vocab.to_json(), "stage": stage, "domain": domain,
          "epoch": epoch, "metrics": metrics, "git": git_commit(),
          "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"},
          "constants": {"img": [C.IMG_H, C.IMG_W], "rate_hz": C.RATE_HZ, "history": C.HISTORY, "chunk": C.CHUNK,
                        "max_tokens": C.MAX_TOKENS, "proprio": list(C.PROPRIO), "color": "BGR",
                        "steer_norm": "steer_deg / 30, + = right", "speed_norm": "speed % / 100"}}
    tmp = path.with_suffix(".part")
    torch.save(ck, tmp)
    tmp.replace(path)


def run(net: PolicyNet, vocab: C.Vocab, train_ds, val_ds, domain: str, args, stage: str) -> dict:
    dev = pick_device(args.device)
    net.to(dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = {"num_workers": args.workers, "pin_memory": dev.type == "cuda", "persistent_workers": args.workers > 0}
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=len(train_ds) > args.batch, **kw)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, **kw) if len(val_ds) else None
    if val_dl is None:
        print("WARNING: no validation samples - best.pt is chosen on the training loss", file=sys.stderr)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_total = max(1, args.epochs * len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total))))
    amp = dev.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    traj_w = args.traj_weight if domain == "covla" else 0.0
    best = math.inf
    log = (out / "metrics.jsonl").open("a")
    print(f"{stage}: {len(train_ds)} train / {len(val_ds)} val samples, device {dev}, "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    t0, step = time.time(), 0
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= getattr(args, "freeze_encoder_epochs", 0)
        for p in net.encoder.parameters():
            p.requires_grad_(not frozen)
        run_loss, nb = 0.0, 0
        for b, batch in enumerate(train_dl):
            if args.smoke and b >= 3:
                break
            batch = to_device(batch, dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                pred = net(batch["images"], batch["tokens"], batch["proprio"], domain)
                loss, _ = losses(pred, batch, traj_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss)
            nb += 1
            step += 1
            if step % args.log_every == 0:
                print(f"  epoch {epoch} step {step} loss {run_loss / nb:.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
        train_loss = run_loss / max(nb, 1)
        val = evaluate(net, val_dl, dev, domain, traj_w, 3 if args.smoke else 0) if val_dl else {}
        rec = {"epoch": epoch, "train_loss": train_loss, "encoder_frozen": frozen,
               **{f"val_{k}": v for k, v in val.items()}, "minutes": round((time.time() - t0) / 60, 2)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print("  " + json.dumps(rec), flush=True)
        score = val.get("loss", train_loss)
        save(out / "last.pt", net, vocab, stage, domain, args, epoch, rec)
        if score < best:
            best = score
            save(out / "best.pt", net, vocab, stage, domain, args, epoch, rec)
    log.close()
    summary = {"stage": stage, "best_score": best, "epochs": args.epochs, "train_samples": len(train_ds),
               "val_samples": len(val_ds), "device": str(dev), "minutes": round((time.time() - t0) / 60, 2),
               "git": git_commit()}
    C.dump_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=2))
    return summary


def cmd_pretrain(args) -> int:
    seed_all(args.seed)
    train_ds = CovlaShards(args.shards, "train", augment=True, max_scenes=args.max_scenes)
    val_ds = CovlaShards(args.shards, "val", augment=False, max_scenes=args.max_scenes)
    if not len(train_ds):
        print(f"no training samples in {args.shards}", file=sys.stderr)
        return 1
    domain = train_ds.domain
    net = None
    vocab = C.Vocab.build(train_ds.captions(), max_size=args.vocab_size)
    if args.init:
        net, old, ck = load_checkpoint(args.init)
        old.extend(vocab.to_json()[2:])                 # keep the checkpoint's word ids
        vocab = old
        net.grow_vocab(len(vocab))
        print(f"initialised from {args.init} (domain {ck.get('domain', 'covla')}, epoch {ck.get('epoch')})")
    train_ds.vocab = val_ds.vocab = vocab
    print(f"vocabulary: {len(vocab)} words from {len(set(train_ds.captions()))} distinct captions")
    net = net or PolicyNet(len(vocab))
    net.add_domain(domain)
    run(net, vocab, train_ds, val_ds, domain, args, "pretrain")
    return 0


def cmd_finetune(args) -> int:
    seed_all(args.seed)
    results = tuple(r.strip() for r in args.results.split(",") if r.strip())
    common = {"val_frac": args.val_frac, "results": results, "drop_intervened": args.drop_intervened,
              "task_map": args.task_map}
    train_ds = TeleopEpisodes(args.teleop, "train", augment=True, mirror_p=args.mirror, **common)
    val_ds = TeleopEpisodes(args.teleop, "val", augment=False, **common)
    for name, why in sorted(train_ds.skipped.items()):
        print(f"  skipped episode {name}: {why}")
    if not len(train_ds):
        print("no usable teleop episodes for training (front camera needed) - see the skip reasons above", file=sys.stderr)
        return 1
    if args.init:
        net, vocab, ck = load_checkpoint(args.init)
        if ck.get("stage") == "pretrain" and not args.fresh_head:
            net.heads["picar"].load_state_dict(net.heads[ck.get("domain", "covla")].state_dict())   # start from the driving prior
        print(f"initialised from {args.init} (stage {ck.get('stage')}, epoch {ck.get('epoch')})")
    else:
        vocab, net = C.Vocab(), None
        print("WARNING: no --init checkpoint - training from scratch on teleop data only", file=sys.stderr)
    added = vocab.extend(w for t in train_ds.tasks() + val_ds.tasks() for w in C.tokenize(t))
    if net is None:
        net = PolicyNet(len(vocab))
    net.grow_vocab(len(vocab))
    if added:
        print(f"added {len(added)} instruction words to the vocabulary: {' '.join(added[:20])}")
    train_ds.vocab = val_ds.vocab = vocab
    run(net, vocab, train_ds, val_ds, "picar", args, "finetune")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, epochs, lr, batch):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--epochs", type=int, default=epochs)
        p.add_argument("--lr", type=float, default=lr)
        p.add_argument("--weight-decay", type=float, default=1e-4)
        p.add_argument("--batch", type=int, default=batch)
        p.add_argument("--warmup", type=int, default=500, help="linear warm-up steps")
        p.add_argument("--workers", type=int, default=4, help="data loader processes (0 on Windows if it hangs)")
        p.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | mps | cpu")
        p.add_argument("--no-amp", action="store_true", help="disable mixed precision on CUDA")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--log-every", type=int, default=100)
        p.add_argument("--smoke", action="store_true", help="3 batches per epoch: installation check only")

    p = sub.add_parser("pretrain", help="pre-train on CoVLA or FrodoBots shards")
    common(p, 15, 3e-4, 128)
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--init", type=Path, help="continue from another pre-trained checkpoint (its licence terms carry over)")
    p.add_argument("--traj-weight", type=float, default=0.5, help="weight of the auxiliary future-path loss")
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--max-scenes", type=int, default=0, help="use only N scenes per split (0 = all)")
    p.set_defaults(func=cmd_pretrain)

    p = sub.add_parser("finetune", help="fine-tune on PiCar teleop episodes")
    common(p, 30, 1e-4, 32)
    p.add_argument("--teleop", type=Path, required=True, help="data/teleop copied from the car")
    p.add_argument("--init", type=Path, help="pre-trained checkpoint (best.pt from pretrain)")
    p.add_argument("--fresh-head", action="store_true", help="don't copy the pre-trained action head into the PiCar head")
    p.add_argument("--freeze-encoder-epochs", type=int, default=3)
    p.add_argument("--results", default="success", help="episode results to use, comma separated")
    p.add_argument("--drop-intervened", action="store_true", help="leave out steps a safety layer changed")
    p.add_argument("--task-map", type=Path, help="task_map.json (default: <teleop>/task_map.json)")
    p.add_argument("--val-frac", type=float, default=0.2, help="fraction of EPISODES held out")
    p.add_argument("--mirror", type=float, default=0.0, help="mirror probability (off: routes are room-specific)")
    p.set_defaults(func=cmd_finetune, traj_weight=0.0)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
