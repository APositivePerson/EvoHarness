import torch as t
from torch import nn
from torch.nn import functional as F
from .language import pool, ROOT
from .world import clip_for
import numpy as np
import random


def tokens(p):
    return [(70 + p[0], 0, 0, 0)] + list(p[1:]) + [(134, 0, 0, 0)] * (5 - len(p))


class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        self.sensor = nn.GRU(11, 64, batch_first=True)
        self.symbol = nn.ModuleList(nn.Embedding(n, 16) for n in (135, 3, 70, 13))
        self.ast = nn.GRU(64, 64, batch_first=True)
        self.joint = nn.Sequential(
            nn.Linear(224, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU()
        )
        self.value = nn.Linear(64, 1)
        self.key = nn.Linear(64, 32)
        self.verify = nn.Sequential(nn.Linear(68, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, motion, code):
        # Separate the two padded rollouts.
        trace = x.reshape(-1, 36, 11)
        end = trace[:, :, 10].sum(1).long().clamp(min=1) - 1
        context = (
            self.sensor(trace)[0][t.arange(len(trace), device=x.device), end]
            .view(len(x), 2, 64)
            .mean(1)
        )
        seq = code.flatten(0, 1)
        emb = t.cat([layer(seq[:, :, k]) for k, layer in enumerate(self.symbol)], -1)
        h = self.ast(emb)[0][
            t.arange(len(seq), device=x.device), (seq[:, :, 0] != 134).sum(1) - 1
        ].view(len(x), -1, 64)
        z = self.joint(
            t.cat(
                [h, t.cat([context, motion], 1)[:, None].expand(-1, h.shape[1], -1)], 2
            )
        )
        return self.value(z).squeeze(-1), F.normalize(self.key(z), dim=-1), z


def correct(v, key, support, feedback):
    K = key @ key[:, :support].transpose(1, 2)
    w = t.linalg.solve(
        K[:, :support] + 0.15 * t.eye(support, device=v.device),
        (feedback - v[:, :support]).unsqueeze(-1),
    )
    return v + (K @ w).squeeze(-1)


@t.no_grad()
def context(bank, encoder, ids, device):
    x = t.tensor([a["x"] for a in bank.get((i, 0, ROOT) for i in ids)], device=device)
    clip = t.tensor(np.stack([clip_for(i)[:8] for i in ids]), device=device)
    return x / x.new_tensor([10, 5, 5, 6, 3, 5, 1, 8, 10, 1, 1]), encoder.encode(clip)


@t.no_grad()
def search(model, bank, ids, ctx, seed, parent=ROOT, mode="full"):
    model.eval()
    device = ctx[0].device
    tried = [[parent] for i in ids]
    evidence = [[] for i in ids]
    for step in range(5):
        raw = bank.get((i, j, ps[-1]) for i, ps in zip(ids, tried) for j in (1, 2))
        for k, row in enumerate(evidence):
            a, b = raw[2 * k : 2 * k + 2]
            row.append([a["u"], b["u"], a["J"], b["J"]])
        ev = t.tensor(evidence, device=device)
        means = ev[:, :, :2].mean(-1)
        robust = means - 0.25 * ev[:, :, :2].std(-1)
        if step == 4:
            break
        candidates = []
        # Mutation is seeded by real trial feedback. All arms score 59 legal alternatives.
        for i, ps, best in zip(ids, tried, robust.argmax(1).tolist()):
            key = (seed, i, step)
            if mode == "legacy":
                options = [(j,) for j in range(64) if (j,) not in ps]
                random.Random(str(key)).shuffle(options)
            else:
                options = [q for q in pool(ps[best], key, 64) if q not in ps]
            assert len(options) >= 59
            candidates.append(options[:59])
        code = t.tensor(
            [[tokens(p) for p in ps + opts] for ps, opts in zip(tried, candidates)],
            device=device,
        )
        v, k, _ = model(*ctx, code)
        score = correct(v, k, step + 1, means)[:, step + 1 :]
        if mode == "random":
            choices = [
                random.Random(str((seed, i, step, "choice"))).randrange(59) for i in ids
            ]
        else:
            choices = score.argmax(1).tolist()
        for ps, opts, c in zip(tried, candidates, choices):
            ps.append(opts[c])
    code = t.tensor([[tokens(p) for p in ps] for ps in tried], device=device)
    _, _, h = model(*ctx, code)
    rank = 0.5 * robust + 0.5 * model.verify(t.cat([h, ev], -1)).squeeze(-1)
    return [
        dict(
            i=i,
            trials=ps,
            evidence=feedback,
            scores=scores,
            chosen=ps[int(np.argmax(scores))],
        )
        for i, ps, feedback, scores in zip(ids, tried, evidence, rank.tolist())
    ]
