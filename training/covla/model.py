"""The small VLA policy (docs/PICAR_X_VLA_ARCHITECTURE.md, simplified to front camera + language).

  images  (B, T, 3, 120, 160) float in 0..255, BGR, T = HISTORY frames, oldest first
  tokens  (B, L) int64 word ids (common.Vocab), 0 = padding
  proprio (B, T, 4) ego speed + valid flag, ultrasonic + valid flag (common.PROPRIO)
  ->  actions (B, CHUNK, 2) in -1..1: [steer_norm, speed_norm] per future 0.1 s step
      traj    (B, TRAJ_POINTS, 2) CoVLA future path (auxiliary, pre-training only)

A compact CNN keeps a coarse 3x4 spatial grid (left/right position matters for steering), a GRU
fuses the last four frames, the instruction modulates the fused feature (FiLM), and every domain
(CoVLA car, PiCar) has its own action head on the shared trunk. ~0.5 M parameters: cheap to serve
on a CPU-only Azure endpoint.
"""
from __future__ import annotations

import torch
from torch import nn

from training.covla import common as C


def conv(cin: int, cout: int, k: int, s: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PolicyNet(nn.Module):
    def __init__(self, vocab_size: int, domains=C.DOMAINS, chunk: int = C.CHUNK, traj_points: int = C.TRAJ_POINTS,
                 feat: int = 128, text_dim: int = 64, hidden: int = 256):
        super().__init__()
        self.config = {"vocab_size": vocab_size, "domains": list(domains), "chunk": chunk,
                       "traj_points": traj_points, "feat": feat, "text_dim": text_dim, "hidden": hidden}
        self.chunk, self.traj_points = chunk, traj_points
        self.encoder = nn.Sequential(conv(3, 24, 5, 2), conv(24, 32, 3, 2), conv(32, 48, 3, 2),
                                     conv(48, 64, 3, 2), conv(64, 64, 3, 1), nn.AdaptiveAvgPool2d((3, 4)),
                                     nn.Flatten(), nn.Linear(64 * 12, feat), nn.ReLU(inplace=True))
        self.proprio = nn.Sequential(nn.Linear(len(C.PROPRIO), 32), nn.ReLU(inplace=True))
        self.step = nn.Sequential(nn.Linear(feat + 32, feat), nn.ReLU(inplace=True))
        self.gru = nn.GRU(feat, feat, batch_first=True)
        self.embed = nn.Embedding(vocab_size, text_dim, padding_idx=C.PAD)
        self.text = nn.Sequential(nn.Linear(text_dim, text_dim), nn.ReLU(inplace=True))
        self.film = nn.Linear(text_dim, 2 * feat)
        self.trunk = nn.Sequential(nn.Linear(feat + text_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                   nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.heads = nn.ModuleDict({d: nn.Linear(hidden, chunk * 2) for d in domains})
        self.traj_head = nn.Linear(hidden, traj_points * 2)

    def text_feature(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = (tokens != C.PAD).unsqueeze(-1).float()
        emb = (self.embed(tokens) * mask).sum(1) / mask.sum(1).clamp(min=1.0)   # empty text -> zeros
        return self.text(emb)

    def forward(self, images: torch.Tensor, tokens: torch.Tensor, proprio: torch.Tensor, domain: str) -> dict:
        b, t = images.shape[:2]
        x = images.reshape(b * t, *images.shape[2:]).float() / 255.0 - 0.5
        f = self.encoder(x).reshape(b, t, -1)
        f = self.step(torch.cat([f, self.proprio(proprio.float())], -1))
        _, h = self.gru(f)
        h = h[-1]
        txt = self.text_feature(tokens)
        gamma, beta = self.film(txt).chunk(2, -1)
        h = h * (1 + gamma) + beta
        z = self.trunk(torch.cat([h, txt], -1))
        return {"actions": torch.tanh(self.heads[domain](z)).reshape(b, self.chunk, 2),
                "traj": self.traj_head(z).reshape(b, self.traj_points, 2)}

    def add_domain(self, domain: str, copy_from: str | None = None) -> None:
        """Give a new platform its own action head (optionally starting from another head's weights)."""
        if domain in self.heads:
            return
        head = nn.Linear(self.config["hidden"], self.chunk * 2).to(self.traj_head.weight.device)
        if copy_from:
            head.load_state_dict(self.heads[copy_from].state_dict())
        self.heads[domain] = head
        self.config["domains"] = [*self.config["domains"], domain]

    def grow_vocab(self, new_size: int) -> None:
        """Add embedding rows for words first seen in fine-tuning data (old rows are kept)."""
        old = self.embed
        if new_size <= old.num_embeddings:
            return
        emb = nn.Embedding(new_size, old.embedding_dim, padding_idx=C.PAD).to(old.weight.device)
        with torch.no_grad():
            emb.weight.normal_(0, 0.02)
            emb.weight[: old.num_embeddings] = old.weight
            emb.weight[C.PAD].zero_()
        self.embed = emb
        self.config["vocab_size"] = new_size


class SinglePolicy(nn.Module):
    """One domain, actions only: the graph that is exported to ONNX and served."""

    def __init__(self, net: PolicyNet, domain: str = "picar"):
        super().__init__()
        self.net, self.domain = net, domain

    def forward(self, images, tokens, proprio):
        return self.net(images, tokens, proprio, self.domain)["actions"]


def load_checkpoint(path, map_location="cpu") -> tuple[PolicyNet, C.Vocab, dict]:
    ck = torch.load(path, map_location=map_location, weights_only=True)   # plain tensors/dicts only: no code runs
    cfg = dict(ck["model_config"])
    net = PolicyNet(**cfg)
    net.load_state_dict(ck["model"])
    return net, C.Vocab.from_json(ck["vocab"]), ck
