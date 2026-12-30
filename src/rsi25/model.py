import torch as t
from torch import nn
from torch.nn import functional as F
from rsi23.editor import Editor, tokens
from rsi23.language import validate, ROOT
from .world import clip_for
import numpy as np

sizes = (32, 70, 3, 70, 13, 70, 3, 70, 13)


def decode(seq):
    b, *r = seq
    return validate((2 * b + 1, tuple(r[:4]), tuple(r[4:])))


def encode(p):
    return [p[0] // 2] + [v for r in p[1:3] for v in r] + [0] * (4 * (3 - len(p)))


class Planner(Editor):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(71, 64)
        self.pos = nn.Parameter(t.randn(9, 64) * 0.02)
        self.ar = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(64, 4, 192, 0.0, batch_first=True), 2
        )
        self.out = nn.Linear(64, 70)
        self.head = nn.Linear(64, 5)
        self.acquire = nn.Sequential(nn.Linear(66, 32), nn.GELU(), nn.Linear(32, 1))
        self.register_buffer("mask", t.arange(70)[None, :] >= t.tensor(sizes)[:, None])

    def logits(self, h, seq):
        n = seq.shape[-1] + 1
        x = F.pad(seq, (1, 0), value=70)
        a = self.emb(x) + self.pos[:n] + h[:, None]
        m = t.ones(n, n, device=h.device, dtype=t.bool).triu(1)
        return self.out(self.ar(a, mask=m)).masked_fill(self.mask[:n], -1e5)

    def utility(self, z):
        y = self.head(z)
        mu = y.mean(-1)
        sd = y.std(-1)
        w = self.acquire(
            t.cat([z.detach(), mu.detach()[..., None], sd.detach()[..., None]], -1)
        ).squeeze(-1)
        return y, mu, sd, w


@t.no_grad()
def context(bank, enc, ids, device):
    x = t.tensor([r["x"] for r in bank.get((i, 0, ROOT) for i in ids)], device=device)
    clips = t.tensor(np.stack([clip_for(i)[:8] for i in ids]), device=device)
    return x / x.new_tensor([10, 5, 5, 6, 3, 5, 1, 8, 10, 1, 1]), enc.encode(clips)


@t.no_grad()
def complete(net, state, parent, ps):
    # Only reached after insufficient distinct samples. Each unused yielding
    # base supplies one distinct conditional greedy continuation.
    count = 16 - len(ps)
    if not count:
        return ps
    prefix = t.empty(1, 0, dtype=t.long, device=state.device)
    order = (
        net.logits(state, prefix)[0, 0, :32]
        .argsort(descending=True, stable=True)
        .tolist()
    )
    used = {p[0] for p in [parent, *ps]}
    bases = [i for i in order if 2 * i + 1 not in used][:count]
    seq = t.tensor(bases, device=state.device)[:, None]
    for _ in range(8):
        token = net.logits(state.expand(count, -1), seq)[:, -1].argmax(1, keepdim=True)
        seq = t.cat([seq, token], 1)
    result = ps + [decode(v) for v in seq.tolist()]
    assert len(set(result)) == 16 and parent not in result
    return result


@t.no_grad()
def choose(net, bank, ids, ctx, seed, arm, parent=ROOT, train=False, source=None):
    dev = ctx[0].device

    def features(ps):
        return net(*ctx, t.tensor([[tokens(p) for p in pp] for pp in ps], device=dev))[
            2
        ]

    decoder = source if train else net
    assert decoder is not None
    pc = t.tensor([[tokens(parent)] for _ in ids], device=dev)
    state = decoder(*ctx, pc)[2][:, 0]
    h = state.repeat_interleave(32, 0)
    rng = t.Generator(device=dev).manual_seed(2500000 + seed * 100000 + ids[0])
    seq = t.empty(len(h), 0, dtype=t.long, device=dev)
    for j, n in enumerate(sizes):
        logits = decoder.logits(h, seq)[:, -1, :n]
        if not train and arm == "uniform":
            logits = t.zeros_like(logits)
        seq = t.cat([seq, t.multinomial(logits.softmax(-1), 1, generator=rng)], 1)
    choices = []
    filled = []
    unique = []
    diversity = []
    for j, group in enumerate(seq.reshape(len(ids), 32, 9).tolist()):
        ps = list(dict.fromkeys(decode(v) for v in group if decode(v) != parent))
        unique.append(len(ps))
        if len(ps) > 16 and (train or arm != "plain"):
            ps = spread(ps)
        ps = ps[:16]
        filled.append(16 - len(ps))
        if len(ps) < 16:
            ps = complete(decoder, state[j : j + 1], parent, ps)
        choices.append(ps)
        diversity.append(len(set((p[1][3], p[2][3]) for p in ps)))
    z = features(choices)
    _, mu, sd, w = net.utility(z)
    score = mu
    if train:
        score = mu + sd + (0 if arm in ("greedy", "no_meta") else 0.3 * w.tanh())
        if arm == "random_support":
            score = t.rand(mu.shape, generator=rng, device=dev)
        if arm == "greedy":
            score = mu
    if arm == "random":
        score = t.rand(mu.shape, generator=rng, device=dev)
    selected = []
    for k in range(4):
        idx = score.argmax(1)
        selected.append(idx)
        if train and arm not in ("random_support", "greedy"):
            score = score - 0.15 * F.cosine_similarity(
                z, z[t.arange(len(ids), device=dev), idx][:, None], dim=-1
            )
        score = score.scatter(1, idx[:, None], -1e8)
    indices = t.stack(selected, 1).tolist()
    tried = [
        [parent] + [ps[k] for k in inds]
        for ps, inds in zip(choices, t.stack(selected, 1).tolist())
    ]
    raw = bank.get((i, j, p) for i, ps in zip(ids, tried) for p in ps for j in (1, 2))
    ev = (
        t.tensor([[v["u"], v["J"]] for v in raw], device=dev)
        .view(len(ids), 5, 2, 2)
        .transpose(-1, -2)
        .reshape(len(ids), 5, 4)
    )
    z = features(tried)
    score = (
        0.25 * net.utility(z)[1]
        + 0.5 * ev[:, :, :2].mean(-1)
        + 0.25 * net.verify(t.cat([z, ev], -1)).squeeze(-1)
    )
    if train:
        means, unc, weights = mu.tolist(), sd.tolist(), w.tolist()
    return [
        dict(
            i=i,
            filled=filled[j],
            unique=unique[j],
            action_pairs=diversity[j],
            trials=ps,
            evidence=e,
            scores=s,
            chosen=ps[int(np.argmax(s))],
            **(
                dict(
                    pool=choices[j],
                    indices=indices[j],
                    mu=means[j],
                    sd=unc[j],
                    meta=weights[j],
                )
                if train
                else {}
            ),
        )
        for j, (i, ps, e, s) in enumerate(zip(ids, tried, ev.tolist(), score.tolist()))
    ]


def spread(ps):
    # weighted farthest-first; emphasize distinct action pairs and predicates
    a = np.array([encode(p) for p in ps])
    d = ((a[:, None] != a[None, :]) * np.array([1, 1, 1, 1, 3, 1, 1, 1, 3])).sum(-1)
    take = [0]
    while len(take) < 16:
        take.append(int(d[take].min(0).argmax()))
    return [ps[i] for i in take]


def decision(z, mu, w, y, e, verify, arm):
    # Exact virtual gradient step on the mean of five linear heads (bias fixed).
    inner = t.arange(len(z), device=z.device) % 3 != 2
    xi = z[inner, 1:].reshape(-1, 64)
    err = (mu[inner, 1:] - y[inner, 1:]).reshape(-1)
    alpha = w[inner, 1:].reshape(-1).softmax(0)
    step = 0.2 * err[:, None] * xi
    update = alpha @ step
    # Removing one trial and renormalizing the same inner objective.
    minus = (update - alpha[:, None] * step) / (1 - alpha[:, None]).clamp_min(1e-6)
    updates = t.cat([update[None], minus.detach()], 0)
    pred = mu[~inner][None] - t.einsum("bkd,nd->nbk", z[~inner], updates)
    score = (
        0.25 * pred
        + 0.25 * verify[~inner][None]
        + 0.5 * e[~inner, :, :2].mean(-1)[None]
    )
    value = (
        (t.softmax(score * 10, -1) * (y[~inner] - y[~inner, :1])[None]).sum(-1).mean(-1)
    )
    credit = (value[0] - value[1:]).detach()
    target = credit / credit.square().mean().sqrt().clamp_min(1e-5)
    cf = F.smooth_l1_loss(w[inner, 1:].reshape(-1), target)
    outer = F.mse_loss(pred[0], y[~inner]) if arm == "prediction" else -value[0]
    if arm == "prediction":
        err_minus = (pred.detach() - y[~inner]).square().mean((1, 2))
        credit = err_minus[1:] - err_minus[0]
        cf = F.smooth_l1_loss(
            w[inner, 1:].reshape(-1),
            credit / credit.square().mean().sqrt().clamp_min(1e-5),
        )
    return outer + (0.0 if arm == "no_credit" else 0.15) * cf, credit


def objective(net, batch, arm):
    x, m, c, e, y, seq, valid = batch
    z = net(x, m, c)[2]
    heads, mu, _, w = net.utility(z)
    verify = net.verify(t.cat([z, e], -1)).squeeze(-1)
    fit = (
        (heads - y[..., None]).square() * (t.rand_like(heads) > 0.25)
    ).mean() + F.mse_loss(verify, y)
    outer, credit = decision(z, mu, w, y, e, verify, arm)
    target = seq.reshape(-1, 9)
    logits = net.logits(z[:, 0].repeat_interleave(4, 0), target[:, :-1])
    ce = (
        F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        .mean(1)
        .view(-1, 4)
    )
    policy = (ce * valid * ((y[:, 1:] - y[:, :1]) * 3).clamp(-4, 4).exp()).mean()
    entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1).mean()
    return fit + 0.15 * policy + float(arm != "no_meta") * outer - 0.03 * float(
        arm != "no_entropy"
    ) * entropy, credit
