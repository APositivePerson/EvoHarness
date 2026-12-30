import torch as t
from torch import nn
from torch.nn import functional as F
from .world import codes


class Synth(nn.Module):
    """Exact probability of each grammatical sentence via a recurrent decoder."""

    def __init__(self, d=96):
        super().__init__()
        from .motion import Motion

        self.motion = Motion()
        self.project = nn.Linear(36, 96)
        self.obs = nn.Linear(11, d)
        self.pos = nn.Parameter(t.randn(1, 72, d) * 0.02)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True),
            4,
            enable_nested_tensor=False,
        )
        self.register_buffer("grammar", t.tensor(codes))
        self.cell = nn.GRUCell(d, d)
        self.emb = nn.Embedding(16, d)
        self.heads = nn.ModuleList(nn.Linear(d, n) for n in [4, 4, 2, 2])
        self.metric = nn.Linear(d, 32)
        self.value = nn.Linear(d, 1)
        self.check = nn.Sequential(nn.Linear(d + 6, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        real = x[:, :8, 11:13]
        x = x[:, :, :11]
        mask = x[:, :, -1] == 0
        z = self.encoder(self.obs(x) + self.pos, src_key_padding_mask=mask)
        z = (z * (~mask).unsqueeze(-1)).sum(1) / (~mask).sum(1, keepdim=True)
        r = self.motion.encode(real)
        z = z + r + self.project(self.motion.head(r))
        h = z[:, None].expand(-1, 64, -1).reshape(-1, z.shape[-1])
        logp = 0
        for k, head in enumerate(self.heads):
            token = self.grammar[:, k].repeat(len(x))
            logp = logp + head(h).float().log_softmax(-1).gather(1, token[:, None])
            h = self.cell(self.emb(token + 4 * k), h)
        h = h.reshape(len(x), 64, -1).float()
        v = F.normalize(self.metric(h).float(), dim=-1)
        return (
            logp.view(len(x), 64),
            self.value(h).squeeze(-1).float(),
            v @ v.transpose(1, 2),
            h,
        )

    def verify(self, h, signals):
        return self.check(t.cat([h, signals.float()], -1)).squeeze(-1)


def update(v, K, idx, y):
    if not idx.shape[1]:
        return v
    rows = t.arange(len(v), device=v.device)[:, None]
    A = K[rows, idx]
    B = A.gather(2, idx[:, None].expand(-1, idx.shape[1], -1))
    w = t.linalg.solve(
        B + 0.1 * t.eye(idx.shape[1], device=v.device), (y - v[rows, idx]).unsqueeze(-1)
    )
    with __import__('torch').autocast(device_type=v.device.type, enabled=False):
        correction = (A.float().transpose(1, 2) @ w.float()).squeeze(-1)
        return v.float() + correction


def utility(y):
    ok = y[..., 0] == 0
    joint = ok.all(-1).float()
    return joint + 0.12 * ok.float().mean(-1) - 0.20 * (y[..., 0] == 1).float().mean(
        -1
    ) - 0.05 * y[..., 1].mean(-1) / 360, joint
