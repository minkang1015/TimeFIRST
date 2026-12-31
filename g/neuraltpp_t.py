"""Neural TPP g-variant: an autoregressive intensity-free gap model.

Same fairness contract as the other g's in sweep_t.py: per entity the model receives the
stratum sigma(s) and the real count N, and it only decides the inter-event structure. It
learns the gap dynamics from the real child sequences with a GRU over the gap history and a
log-normal mixture head over the next gap, which is a history-dependent generalization of the
renewal g (iid gaps) and the copula g (a fixed cross-position correlation). It samples N-1 gaps
autoregressively; window placement is delegated to sweep_t._place_from_gaps so the sweep still
compares placement method only.

sample_gaps(lg, seed) -> {entity: np.ndarray of gaps (days)}.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_LOG2PI = float(np.log(2 * np.pi))


class GapTPP(nn.Module):
    """GRU history encoder + K-component log-normal mixture over the next gap."""

    def __init__(self, n_strata, d_emb=8, d_hid=32, K=5):
        super().__init__()
        self.emb = nn.Embedding(n_strata, d_emb)
        self.gru = nn.GRU(1 + d_emb, d_hid, batch_first=True)
        self.head = nn.Linear(d_hid, 3 * K)
        self.K = K

    def step_params(self, out):
        w, mu, ls = self.head(out).chunk(3, dim=-1)
        return torch.log_softmax(w, dim=-1), mu, ls.clamp(-7.0, 4.0)

    def forward(self, log_prev, st_idx, h=None):
        # log_prev: (B,T,1), st_idx: (B,) long
        st = self.emb(st_idx).unsqueeze(1).expand(-1, log_prev.size(1), -1)
        out, h = self.gru(torch.cat([log_prev, st], dim=-1), h)
        return (*self.step_params(out), h)


def _mixture_nll(logw, mu, ls, target):
    """target: (B,T,1) log-gap. Returns (B,T) negative log-likelihood."""
    comp = -0.5 * ((target - mu) / ls.exp()) ** 2 - ls - 0.5 * _LOG2PI
    return -torch.logsumexp(logw + comp, dim=-1)


def _build(lg):
    """Per-entity (stratum, real gaps in days), the log floor, and padded training tensors."""
    floor = max(lg.grid_sec / 86400.0, 1e-4)
    seqs, strata = [], []
    for i, e in enumerate(lg.ent):
        t = np.sort(lg.ev.loc[lg.ev["ent"] == e, "cont"].to_numpy())
        seqs.append(np.diff(t) if len(t) > 1 else np.zeros(0))
        strata.append(int(lg.st[i]))
    return floor, seqs, np.asarray(strata, dtype=np.int64)


def sample_gaps(lg, seed):
    torch.manual_seed(seed)
    floor, seqs, strata = _build(lg)
    n_strata = int(strata.max()) + 1

    # training tensors: teacher forcing, input at k is log g_{k-1} (BOS=log floor), target is log g_k.
    train = [(s, np.log(np.clip(g, floor, None))) for s, g in zip(strata, seqs) if len(g) >= 1]
    if not train:                                   # nothing to learn (every entity has a single event)
        return {e: np.zeros(0) for e in lg.ent}
    Lmax = max(len(g) for _, g in train)
    B = len(train)
    inp = np.full((B, Lmax, 1), np.log(floor), dtype=np.float32)
    tgt = np.zeros((B, Lmax, 1), dtype=np.float32)
    mask = np.zeros((B, Lmax), dtype=np.float32)
    st_tr = np.zeros(B, dtype=np.int64)
    for b, (s, lg_gap) in enumerate(train):
        m = len(lg_gap)
        tgt[b, :m, 0] = lg_gap
        inp[b, 1:m, 0] = lg_gap[:-1]
        mask[b, :m] = 1.0
        st_tr[b] = s
    inp_t = torch.from_numpy(inp).to(DEVICE)
    tgt_t = torch.from_numpy(tgt).to(DEVICE)
    mask_t = torch.from_numpy(mask).to(DEVICE)
    st_t = torch.from_numpy(st_tr).to(DEVICE)

    model = GapTPP(n_strata).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    model.train()
    for ep in range(200):
        opt.zero_grad()
        logw, mu, ls, _ = model(inp_t, st_t)
        nll = _mixture_nll(logw, mu, ls, tgt_t)
        loss = (nll * mask_t).sum() / mask_t.sum()
        loss.backward()
        opt.step()
    print(f"[neuraltpp] strata={n_strata} seqs={B} Lmax={Lmax} final-nll={loss.item():.4f}", flush=True)

    # batched autoregressive sampling: one BOS step, then feed each sampled log-gap back in.
    model.eval()
    counts = np.array([int(lg.N[i]) for i in range(len(lg.ent))], dtype=np.int64)
    steps = int(max(counts.max() - 1, 0))
    all_st = torch.from_numpy(np.asarray([int(s) for s in lg.st], dtype=np.int64)).to(DEVICE)
    Bn = len(lg.ent)
    with torch.no_grad():
        st_emb = model.emb(all_st).unsqueeze(1)                     # (Bn,1,d_emb)
        prev = torch.full((Bn, 1, 1), float(np.log(floor)), device=DEVICE)
        h = None
        cols = []
        for _ in range(steps):
            out, h = model.gru(torch.cat([prev, st_emb], dim=-1), h)
            logw, mu, ls = model.step_params(out)                  # (Bn,1,K)
            comp = torch.distributions.Categorical(logits=logw).sample()  # (Bn,1)
            idx = comp.unsqueeze(-1)                               # (Bn,1,1)
            m = mu.gather(-1, idx).squeeze(-1)
            s = ls.gather(-1, idx).squeeze(-1).exp()
            log_gap = m + s * torch.randn_like(m)                 # (Bn,1)
            cols.append(log_gap)
            prev = log_gap.unsqueeze(-1)
        samp = torch.cat(cols, dim=1).cpu().numpy() if cols else np.zeros((Bn, 0), dtype=np.float32)

    gaps = np.clip(np.exp(samp) - floor, 0.0, None)
    return {e: gaps[i, :max(int(lg.N[i]) - 1, 0)] for i, e in enumerate(lg.ent)}
