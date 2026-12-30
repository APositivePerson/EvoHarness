"""A social motion encoder with a 96-dimensional interface for the RSI editor."""

import torch
from torch import nn
import torch.nn.functional as F
from rsi21.motion import cv
from rsi21.model import Synth as BaseEditor


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.merge = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(approximate="tanh"),
            nn.Dropout(0.1),
            nn.Linear(4 * d, d),
        )

    def forward(self, h):
        b, length, d = h.shape
        q, k, v = (
            self.qkv(self.norm(h))
            .reshape(b, length, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(q, k, v)
        h = h + self.merge(a.transpose(1, 2).reshape(b, length, d))
        return h + self.ff(h)


class Motion(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.embed = nn.Linear(8, d)
        self.pos = nn.Parameter(torch.randn(1, 8, d) * 0.02)
        self.blocks = nn.Sequential(*(Block(d) for _ in range(6)))
        self.pool = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 96), nn.LayerNorm(96))
        self.head = nn.Linear(96, 36)
        nn.init.normal_(self.head.weight, std=0.002)
        nn.init.zeros_(self.head.bias)

    def encode(self, x, near=None):
        vel = torch.diff(x, dim=1, prepend=x[:, :1])
        if near is None:
            near = x.new_zeros((*x.shape[:2], 3))
        feat = torch.cat([x, vel, vel.norm(dim=-1, keepdim=True), near], -1)
        h = self.embed(feat)
        return self.pool(self.blocks(h + self.pos.to(h.dtype))[:, -1])

    def forward(self, x, near=None):
        raw = self.head(self.encode(x, near)).float().view(-1, 12, 3)
        return cv(x) + raw[:, :, :2].cumsum(1), raw[:, :, 2].clamp(-3, 3)


class Synth(BaseEditor):
    def __init__(self):
        super().__init__()
        self.motion = Motion()
