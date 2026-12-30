from pathlib import Path
import numpy as np
import torch as t
from torch import nn
import sys
import os
import csv
from .prepare import out


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(4, 96)
        self.pos = nn.Parameter(t.randn(1, 8, 96) * 0.02)
        self.net = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(96, 4, 384, 0.1, batch_first=True),
            3,
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(96, 36)

    def encode(self, x):
        v = t.diff(x, dim=1, prepend=x[:, :1])
        return self.net(self.input(t.cat((x, v), -1)) + self.pos)[:, -1]

    def forward(self, x):
        raw = self.head(self.encode(x)).reshape(-1, 12, 3)
        return cv(x) + raw[:, :, :2].cumsum(1), raw[:, :, 2].clamp(-3, 3)


def cv(x):
    return (
        (x[:, -1:] - x[:, -3:-2])
        * 0.5
        * t.arange(1, 13, device=x.device)[None, :, None]
    )


def load(name):
    return t.from_numpy(np.load(out / (name + ".npz"))["xy"])


def report(name, methods, data):
    for label, fn in methods.items():
        with t.no_grad():
            pred = t.cat([fn(a[:, :8]) for a in data.split(256)])
            e = (pred - data[:, 8:]).norm(dim=-1)
            yield [name, label, len(e), float(e.mean()), float(e[:, -1].mean())]


def pretrain(src, seed, epochs, dev, dest):
    t.manual_seed(seed)
    m = Motion().to(dev)
    opt = t.optim.AdamW(m.parameters(), lr=0.0005)
    names = ["thor", "magni"] if src == "pooled" else [src]
    x, val = [
        t.cat([load(n + "_" + part) for n in names]).to(dev)
        for part in ["train", "val"]
    ]
    best = float("inf")
    tmp = dest.with_suffix(".tmp")
    for epoch in range(epochs):
        m.train()
        for idx in t.randperm(len(x), device=dev).split(128):
            a = x[idx]
            pred, log = m(a[:, :8])
            error = (pred - a[:, 8:]).square().sum(-1)
            loss = (0.5 * error * (-2 * log).exp() + 2 * log + 0.2 * error).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        m.eval()
        with t.no_grad():
            score = float((m(val[:, :8])[0] - val[:, 8:]).norm(dim=-1).mean())
        if score < best:
            best = score
            t.save(m.state_dict(), tmp)
        print(src, seed, epoch + 1, "validation ADE", round(score, 4), flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    mode = sys.argv[1]
    path = Path(os.environ.get("OUT", "runs/rsi21"))
    path.mkdir(exist_ok=True, parents=True)
    methods = {"cv": cv, "static": lambda x: x[:, -1:].expand(-1, 12, -1)}
    dev = "cuda" if t.cuda.is_available() else "cpu"
    if mode == "pretrain":
        if dev == "cpu" and os.getenv("ALLOW_CPU") != "1":
            raise SystemExit("CUDA unavailable")
        for src in ["magni", "thor", "pooled"]:
            for seed in range(int(os.environ.get("SEEDS", 5))):
                dest = path / f"{src}-{seed}.pt"
                if not dest.exists():
                    pretrain(
                        src, seed, int(os.environ.get("PRE_EPOCHS", 40)), dev, dest
                    )
                m = Motion()
                m.load_state_dict(t.load(dest, map_location="cpu", weights_only=True))
                m.eval()
                methods[f"{src}-{seed}"] = lambda x, m=m: m(x)[0]
    with (path / f"{mode}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["test", "model", "n", "ADE", "FDE"])
        for p in sorted(out.glob("*_test.npz")):
            for row in report(p.stem, methods, load(p.stem)):
                print(row)
                w.writerow(row)
