"""g-axis sweep: skeleton-variant generator that swaps in different formalizations of time generation.

Fairness contract (same convention as lgcp_t.py): every g receives the same per-entity input —
stratum σ(s), active window [f, l], count N′=N — and differs **only in how it places events within
the window**. The output contract is identical too:
data/{ds}/generating/skeleton_g-{name}.csv (account_id, seq, t_offset).

g variants (spanning formalizations):
  poisson   homogeneous Poisson = uniform in window (conditional uniformity; cal=off, σ²=0) — minimal PP / lower bound
  ipp       inhomogeneous Poisson = calendar profile only (σ²=0) — LGCP with the latent ablated
  lgcp      current default (lgcp_t.LGCP_T as-is) — calendar × AR(1) latent
  renewal   per-stratum empirical gap resampling (gap-first, no intensity) — can express sub-Poisson
  copula    Gaussian copula on the gap vector (N−1 dims) (distribution-first, no dynamics) —
            preserves per-position marginals + cross-position correlation (acf)
  (occupancy is excluded: defined as a 2-state Markov over daily occupancy, it makes no claim about
   sub-day structure. It is undefined on fine-grained contracts, so it is dropped from the sweep —
   a matter of definitional scope, not performance.)

Window-conditioning approximation (renewal/copula): if the drawn gaps sum past the window, rescale
proportionally to the window length; if short, place the start uniformly in the window — the gap
distribution's shape (burstiness) is preserved and only the total span is truncated. This
approximation is a deliberate trade-off stated in each g's definition and recorded in provenance.

  python3 sweep_t.py berka --g renewal [--seed 7]
  python3 sweep_t.py berka --g all
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lgcp_t  # noqa: E402  (reuse LGCP_T, _axes, _gaps, _burst)

sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
from core.provenance import stamp  # noqa: E402

NEW = os.path.abspath(os.path.join(HERE, ".."))
MIN_STRAT = 40  # min entities to fit a stratum (global fallback below it)


# ---------------------------------------------------------------- placement strategies
# Always pass fc/lc. place() skips anchor clipping when these are None (lgcp_t.py:280); the grid dd
# starts at floor(f) and hh reaches 23:00, so it is up to a day wider than the actual window
# [t0, t1] on each side. Without clipping, inner points exceed the anchors and the active span grows
# longer than real.
def place_poisson(lg, i, rng):
    return lg.place(lg.f[i], lg.l[i], lg.st[i], int(lg.N[i]), 0.0, 0.0, rng, cal=False,
                    fc=lg.t0[i], lc=lg.t1[i])


def place_ipp(lg, i, rng):
    return lg.place(lg.f[i], lg.l[i], lg.st[i], int(lg.N[i]), 0.0, 0.0, rng, cal=True,
                    fc=lg.t0[i], lc=lg.t1[i])


def _fit_gap_pools(lg):
    """Per-stratum real gap pools (for empirical renewal)."""
    pools, gpool = {}, []
    for e, sub in lg.ev.groupby("ent"):
        t = np.sort(sub["cont"].to_numpy())
        g = np.diff(t)
        gpool.append(g)
        s = int(sub["st"].iloc[0])
        pools.setdefault(s, []).append(g)
    gpool = np.concatenate(gpool)
    out = {}
    for s, lst in pools.items():
        cat = np.concatenate(lst)
        out[s] = cat if len(lst) >= MIN_STRAT else gpool
    return out, gpool


def _place_from_gaps(gaps, fi, li, rng, lg, fc=None, lc=None):
    """Gap sequence → window-conditioned placement (shape preserved, rescaled if the span overflows).

    The bucket scale uses the value calspec chose, same as lgcp, and the within-bucket residual is
    resampled from the same real pool — the time representation must be shared across all g so the
    sweep compares 'placement method' only.

    If fc/lc are given, the result is clipped to the actual window [fc, lc]. Gap-based g does not fix
    the anchors by design, but bucket flooring and residual addition push points outside the window
    (measured online_retail renewal: 173 points escaped). Without clipping, §5.3 would compare
    presence/absence of clipping rather than placement method, so conditions are matched to the lgcp
    family. The cost is that the last gap at the window edge gets compressed."""
    W = li - fi
    span = gaps.sum()
    if span > W and span > 0:
        gaps = gaps * (W / span)
        span = W
    start = fi + (rng.uniform(0, W - span) if W > span else 0.0)
    t = start + np.concatenate([[0.0], np.cumsum(gaps)])
    bd = lg.bucket_sec / 86400.0                       # bucket size (days)
    base = np.floor(t / bd) * bd
    r = lg.rng_resid.choice(lg.resid, size=len(base)) / 86400.0
    v = base + r
    if fc is not None:
        v = np.clip(v, float(fc), float(lc))
    return np.sort(v)


def make_renewal(lg, seed):
    rng = np.random.default_rng(seed)
    pools, gpool = _fit_gap_pools(lg)
    out = {}
    for i, e in enumerate(lg.ent):
        pool = pools.get(int(lg.st[i]), gpool)
        gaps = rng.choice(pool, size=int(lg.N[i]) - 1) if lg.N[i] > 1 else np.zeros(0)
        out[e] = _place_from_gaps(gaps, lg.f[i], lg.l[i], rng, lg,
                                  fc=lg.t0[i], lc=lg.t1[i])
    return out


def make_copula(lg, seed):
    """Gaussian copula on per-stratum (global fallback) gap vectors — per-position marginals + cross-position correlation."""
    rng = np.random.default_rng(seed)
    vecs, by_st = [], {}
    L = int(lg.N.max())
    for e, sub in lg.ev.groupby("ent"):
        t = np.sort(sub["cont"].to_numpy())
        if len(t) != L:  # entities outside the fixed-L contract fall back to renewal
            continue
        g = np.diff(t)
        vecs.append(g)
        by_st.setdefault(int(sub["st"].iloc[0]), []).append(g)

    def fit(mat):
        mat = np.asarray(mat)
        # per-column rank → normal scores (ties get average rank)
        z = np.empty_like(mat)
        for j in range(mat.shape[1]):
            r = pd.Series(mat[:, j]).rank(method="average").to_numpy()
            z[:, j] = norm.ppf(r / (len(r) + 1))
        c = np.corrcoef(z, rowvar=False)
        c = np.nan_to_num(c, nan=0.0)
        np.fill_diagonal(c, 1.0)
        # positive semidefinite correction
        w, V = np.linalg.eigh(c)
        c = (V * np.clip(w, 1e-6, None)) @ V.T
        d = np.sqrt(np.diag(c))
        c = c / np.outer(d, d)
        return np.linalg.cholesky(c), mat

    g_chol, g_mat = fit(vecs)
    st_fit = {s: fit(m) for s, m in by_st.items() if len(m) >= MIN_STRAT}

    out = {}
    for i, e in enumerate(lg.ent):
        if int(lg.N[i]) != L:
            pool = np.concatenate([v for v in vecs])
            gaps = rng.choice(pool, size=max(int(lg.N[i]) - 1, 0))
        else:
            chol, mat = st_fit.get(int(lg.st[i]), (g_chol, g_mat))
            z = chol @ rng.standard_normal(L - 1)
            u = norm.cdf(z)
            gaps = np.array([np.quantile(mat[:, j], u[j]) for j in range(L - 1)])
        out[e] = _place_from_gaps(gaps, lg.f[i], lg.l[i], rng, lg,
                                  fc=lg.t0[i], lc=lg.t1[i])
    return out


def make_neuraltpp(lg, seed):
    """Neural TPP g: an autoregressive intensity-free gap model learns the gap dynamics and
    samples N-1 gaps per entity; placement is shared with renewal via _place_from_gaps."""
    import neuraltpp_t

    rng = np.random.default_rng(seed)
    gapmap = neuraltpp_t.sample_gaps(lg, seed)
    out = {}
    for i, e in enumerate(lg.ent):
        out[e] = _place_from_gaps(gapmap[e], lg.f[i], lg.l[i], rng, lg,
                                  fc=lg.t0[i], lc=lg.t1[i])
    return out


def make_occupancy(lg, seed):
    """2-state Markov (per-stratum p01·p11) over the daily 0/1 grid + distributing events over occupied days."""
    rng = np.random.default_rng(seed)
    # fit per-stratum transition probabilities
    stats = {}
    for e, sub in lg.ev.groupby("ent"):
        s = int(sub["st"].iloc[0])
        di = np.sort(sub["di"].unique())
        f, l = di.min(), di.max()
        occ = np.zeros(l - f + 1, bool)
        occ[di - f] = True
        a = stats.setdefault(s, [0, 0, 0, 0])  # n01,d0, n11,d1 (transition counts)
        for k in range(1, len(occ)):
            if occ[k - 1]:
                a[3] += 1
                a[2] += int(occ[k])
            else:
                a[1] += 1
                a[0] += int(occ[k])
    gtot = [sum(v[k] for v in stats.values()) for k in range(4)]
    def probs(s):
        a = stats.get(s, gtot)
        if a[1] + a[3] < 200:
            a = gtot
        p01 = a[0] / max(a[1], 1)
        p11 = a[2] / max(a[3], 1)
        return p01, p11

    out = {}
    for i, e in enumerate(lg.ent):
        p01, p11 = probs(int(lg.st[i]))
        W = int(lg.l[i] - lg.f[i] + 1)
        occ = np.zeros(W, bool)
        occ[0] = True  # first day of window = first event day (definition of the matched window)
        for k in range(1, W):
            occ[k] = rng.random() < (p11 if occ[k - 1] else p01)
        days = np.flatnonzero(occ)
        picks = rng.choice(days, size=int(lg.N[i]), replace=True)
        # Clip to the actual window [t0, t1] — occupied days lie on the integer-day grid counted from
        # f[i], but the actual window can be narrower than that grid so the last day exceeds t1
        # (measured online_retail 582 points, 3.2%). Same reason as renewal — match conditions with
        # the lgcp family.
        v = np.clip((lg.f[i] + picks).astype(float), float(lg.t0[i]), float(lg.t1[i]))
        out[e] = np.sort(v)
    return out


MAKERS = {
    "poisson":   lambda lg, seed: {e: place_poisson(lg, i, np.random.default_rng(seed + i))
                                   for i, e in enumerate(lg.ent)},
    "ipp":       lambda lg, seed: {e: place_ipp(lg, i, np.random.default_rng(seed + i))
                                   for i, e in enumerate(lg.ent)},
    "lgcp":      lambda lg, seed: lg.generate(seed=seed),
    "renewal":   make_renewal,
    "neuraltpp": make_neuraltpp,
    # occupancy is registered for generation only; the scoring side (eval/gsweep.py) excludes it on
    # definitional-scope grounds. The body is intact.
    "occupancy": make_occupancy,
    #
    # copula (make_copula) is deliberately not registered — it is incompatible with the natural-N
    # contract. This method assumes a fixed-L contract and skips every entity with len(t) != L
    # (L = max N); under a fixed-20 setup all entities passed, but under natural N exactly one
    # entity holds the max in all four datasets (berka 643·coupon 768·online_retail 510·sparkov 460).
    # With a single training sample the cross-position correlation matrix is undefined, so fit()
    # cannot proceed — the method's premise collapses. Reviving it would require rebuilding a fixed
    # length (e.g. "the first k gaps of entities with N ≥ k+1"), which changes the method, so it is
    # excluded from §5.3. The body is kept.
}


def duration_ks(gen_map, ev):
    rd = np.array([sub["cont"].max() - sub["cont"].min() for _, sub in ev.groupby("ent")])
    gd = np.array([c.max() - c.min() for c in gen_map.values() if len(c) >= 2])
    return round(1 - ks_2samp(gd, rd).statistic, 3)


def gen_n_windows(lg, seed):
    """Generated-N mode. Replace each entity's real (N, activity window) with a count drawn
    from p̂(N|stratum) and a donor window from the same (stratum, N-quartile), exactly as
    lgcp_t.generate's gn path does. The (N, window) is fixed once here and shared by every
    placement formulation, so the sweep still isolates the placement method, only now the
    counts are generated rather than given, matching the main table's Generated-N block."""
    counts = lg.sample_counts(seed=seed)
    qn, cell, strat, allidx = lg._window_pools()          # quartile edges from the real N
    rng = np.random.default_rng(seed + 20_000_003)        # donor stream, disjoint from placement
    N = np.empty(len(lg.ent), dtype=int)
    f, l, t0, t1 = lg.f.copy(), lg.l.copy(), lg.t0.copy(), lg.t1.copy()
    for i, e in enumerate(lg.ent):
        Ni = int(counts[e])
        nb = int(np.digitize(Ni, qn))
        pool = cell.get((int(lg.st[i]), nb)) or []
        if len(pool) < 5:
            pool = strat.get(int(lg.st[i]), allidx)
        if len(pool) < 5:
            pool = allidx
        d = int(rng.choice(pool))
        N[i] = Ni
        f[i], l[i], t0[i], t1[i] = lg.f[d], lg.l[d], lg.t0[d], lg.t1[d]
    lg.N, lg.f, lg.l, lg.t0, lg.t1 = N, f, l, t0, t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--g", required=True, help="|".join(MAKERS) + "|all")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--nmode", default="matched", choices=["matched", "gn"],
                    help="matched=real N (placement only); gn=generated N + donor window")
    a = ap.parse_args()

    lg = lgcp_t.LGCP_T(a.ds)
    if a.nmode == "gn":
        gen_n_windows(lg, a.seed)
    names = list(MAKERS) if a.g == "all" else [a.g]
    for name in names:
        # Rebuild the residual sampler from the seed for each g. lg.rng_resid is created once in
        # __init__ (lgcp_t.py:219) and consumed in turn by _fit and each placement strategy; left
        # as-is, whatever the previous g consumed shifts the stream so `--g all` differs from `--g
        # <one>` run alone. The sweep must compare placement method only, but run order was leaking
        # into the result. Add a large prime to stay disjoint from the placement rng (a.seed) and
        # keep an independent stream.
        #
        # lgcp_t.generate() was left untouched on purpose. This pipeline spawns fresh per process, so
        # generate takes over after _fit consumes deterministically and is already reproducible;
        # changing it here would alter the skeleton that produced the current main results table.
        lg.rng_resid = np.random.default_rng(a.seed + 10_000_019)
        # In gn mode the windows are already the donor windows, so lgcp must not re-bootstrap.
        gm = (lg.generate(seed=a.seed, boot_window=False)
              if (a.nmode == "gn" and name == "lgcp") else MAKERS[name](lg, a.seed))
        res = lgcp_t._axes(gm, lg.ev, lg.day_dow, lg.day_dom, lg.has_hour)
        res["duration"] = duration_ks(gm, lg.ev)
        print(f"=== {a.ds} :: g={name} ===")
        for k, v in res.items():
            print(f"  {k:12} {v}")
        rows = [(e, j, float(t)) for e, arr in gm.items() for j, t in enumerate(arr)]
        sk = pd.DataFrame(rows, columns=["account_id", "seq", "t_offset"])
        tag = "" if a.nmode == "matched" else f"-{a.nmode}"
        out = f"{NEW}/data/{a.ds}/generating/skeleton_g-{name}{tag}.csv"
        sk.to_csv(out, index=False)
        stamp(out, inputs=[f"{NEW}/data/{a.ds}/raw/trans.csv", f"{NEW}/data/{a.ds}/raw/account.csv"],
              code=[__file__, os.path.join(HERE, "lgcp_t.py"), os.path.join(HERE, "calspec.py")],
              ds=a.ds, g=name, seed=a.seed, nmode=a.nmode, bucket=lg.spec["bucket"], grid=lg.spec["grid"])
        print(f"[g-sweep:{a.ds}:{name}] skeleton {sk.shape} → {out}", flush=True)


if __name__ == "__main__":
    main()
