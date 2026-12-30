"""Training-only intervention acquisition. No target-map query is exposed."""

from pathlib import Path
import copy
import os
import json
import sys
import torch as t
from torch.nn import functional as F
import numpy as np
from rsi22.network import Motion
from .editor import Editor, context, search, tokens, correct
from .physics import Bank
from .language import ROOT

arms = ("full", "random_support", "no_anchor", "no_guard", "no_credit", "legacy")


def encoder(seed, device):
    net = Motion()
    net.load_state_dict(
        t.load(f"runs/rsi22/pooled-{seed}.pt", map_location="cpu", weights_only=True)
    )
    return net.eval().to(device)


def loss_fn(net, teacher, batch, anchor, k, credit=1.0):
    x, m, c, s, y, base, old = batch
    v, key, h = net(x, m, c)
    f = correct(v, key, k, s[:, :k, :2].mean(2))
    check = net.verify(t.cat([h, s], -1)).squeeze(-1)
    # Focus on within-map differences, even when all alternatives fail.
    ranking = F.cross_entropy(f * 4, (y * 4).softmax(1))
    loss = (
        ranking
        + F.mse_loss(check, y)
        + F.mse_loss(v, y)
        + F.mse_loss(f[:, k:], y[:, k:])
    )
    with t.no_grad():
        v0, _, h0 = teacher(x, m, c)
        q0 = teacher.verify(t.cat([h0, s], -1)).squeeze(-1)
    retention = (((v - v0) ** 2 + (check - q0) ** 2) * old[:, None]).mean()
    stripped = c.clone()
    stripped[:, :, 1:] = c.new_tensor([134, 0, 0, 0])
    base_v = net(x, m, stripped)[0]
    delta = y - base
    paired = ((v - base_v - delta).square() * (1 + 4 * delta.abs())).mean()
    return loss + anchor * retention + credit * paired


def teach(net, history, epochs, anchor, device, credit):
    teacher = copy.deepcopy(net).eval()
    features = tuple(t.cat([part[k] for part in history]) for k in range(6))
    old = t.arange(len(features[0]), device=device) < len(features[0]) - len(
        history[-1][0]
    )
    opt = t.optim.AdamW(net.parameters(), lr=0.0006)
    log = []
    net.train()
    for ep in range(epochs):
        costs = []
        for idx in t.randperm(len(old), device=device).split(16):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(
                net,
                teacher,
                tuple(f[idx] for f in (*features, old)),
                anchor,
                1 + ep % 4,
                credit,
            )
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            costs.append(float(loss.detach()))
        log.append(float(np.mean(costs)))
    net.eval()
    return log


def acquire(net, bank, ids, ctx, seed, mode, device):
    rows = search(net, bank, ids, ctx, seed, mode=mode)
    raw = bank.get((row["i"], 3, p) for row in rows for p in row["trials"])
    stripped = bank.get((row["i"], 3, p[:1]) for row in rows for p in row["trials"])
    for k, row in enumerate(rows):
        row["base_returns"] = stripped[5 * k : 5 * k + 5]
        row["training_returns"] = raw[5 * k : 5 * k + 5]
    c = t.tensor([[tokens(p) for p in row["trials"]] for row in rows], device=device)
    s = t.tensor([row["evidence"] for row in rows], device=device)
    y = t.tensor([r["u"] for r in raw], device=device).view(-1, 5)
    return (
        *ctx,
        c,
        s,
        y,
        t.tensor([r["u"] for r in stripped], device=device).view(-1, 5),
    ), rows


def assess(model, bank, ids, ctx, seed, mode):
    rows = search(model, bank, ids, ctx, seed, mode=mode)
    actual = bank.get((r["i"], 3, r["chosen"]) for r in rows)
    return rows, actual


def gate(before, after):
    a = np.array([z["J"] for z in before])
    b = np.array([z["J"] for z in after])
    wins = int((b > a).sum())
    losses = int((b < a).sum())
    diff = float(np.mean([y["u"] - x["u"] for x, y in zip(before, after)]))
    return dict(
        win=wins,
        regress=losses,
        gain=diff,
        pass_gate=bool(wins >= losses and losses <= 1 and diff >= 0),
    )


def train(path, bank, seed, arm, epochs, device):
    t.manual_seed(seed)
    enc = encoder(seed, device)
    net = Editor().to(device).eval()
    history = []
    parent = ROOT
    mode = "legacy" if arm == "legacy" else "full"
    for gen in range(4):
        save = path / f"{arm}-{seed}-{gen}.pt"
        ids = list(range(32 * gen, 32 * (gen + 1)))
        guard = list(range(128 + 16 * gen, 144 + 16 * gen))
        start = bank.calls
        ctx = context(bank, enc, ids, device)
        sample, rows = acquire(
            net,
            bank,
            ids,
            ctx,
            seed,
            "random" if arm == "random_support" else mode,
            device,
        )
        history.append(sample)
        candidate = copy.deepcopy(net)
        losses = teach(
            candidate,
            history,
            epochs,
            0.0 if arm == "no_anchor" else 2.0,
            device,
            float(arm != "no_credit"),
        )
        ctx = context(bank, enc, guard, device)
        before, old = assess(net, bank, guard, ctx, seed, mode)
        after, new = assess(candidate, bank, guard, ctx, seed, mode)
        decision = gate(old, new)
        accepted = gen == 0 or arm == "no_guard" or decision["pass_gate"]
        # Extract a program from validated support trajectories, never from test maps.
        if accepted:
            net = candidate

            def advantage(r):
                e = np.array(r["evidence"])[:, :2].mean(1)
                return e[r["trials"].index(r["chosen"])] - e[0]

            parent = max(after, key=advantage)["chosen"]
        budget = bank.calls - start
        assert budget == 32 * 42 + 16 * (2 + 2 * 22)
        trace = dict(
            seed=seed,
            arm=arm,
            generation=gen,
            epochs=epochs,
            updates=epochs * 2 * (gen + 1),
            episodes=budget,
            accepted=accepted,
            gate=decision,
            parent=parent,
            loss=losses,
        )
        print(json.dumps({k: v for k, v in trace.items() if k != "loss"}), flush=True)
        trace.update(
            training=rows, incumbent=before, challenger=after, old=old, new=new
        )
        save.with_suffix(".json").write_text(json.dumps(trace))
        t.save(
            dict(
                model=net.state_dict(), proposal=candidate.state_dict(), parent=parent
            ),
            save.with_suffix(".tmp"),
        )
        os.replace(save.with_suffix(".tmp"), save)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    device = "cuda" if t.cuda.is_available() else "cpu"
    if device == "cpu" and os.getenv("ALLOW_CPU") != "1":
        raise SystemExit("CUDA unavailable")
    bank = Bank(path, int(os.getenv("WORKERS", 10)))
    try:
        for seed in range(int(os.getenv("SEEDS", 5))):
            for arm in arms:
                if not (path / f"{arm}-{seed}-3.pt").exists():
                    train(path, bank, seed, arm, int(os.getenv("EPOCHS", 20)), device)
    finally:
        bank.close()
