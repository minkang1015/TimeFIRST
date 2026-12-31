"""g: structural temporal-skeleton generator (LGCP-lite Cox process), self-contained.

Operates on data/{ds}/raw/{account,trans}.csv (the contract format), with no external imports.

Math (TPP view, Cox process):
  λ_e(t) = s_{st(e)}(t) · exp(η_e(t))
    s(t)  = per-stratum calendar profile (dow×dom[×hour]) — empirical MLE (histogram)
    η     = AR(1) latent Gaussian — burstiness. (φ,σ²) moment-matched to real burstiness / inter-event.
  Sampling: N′ ~ p̂(N|stratum) (empirical) →
            keep window endpoints for N′ >= 2 and draw interior positions from normalized intensity.

t_offset → calendar recovery: elapsed days from D0[ds] (berka: 1993-01-01).

Usage:
  python3 lgcp_t.py berka            # fit → print T-axis checks → save skeleton_useg.csv
Output contract:
  new/data/{ds}/generating/skeleton_useg.csv   columns: account_id, seq, t_offset
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import ks_2samp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calspec  # noqa: E402  — bucket scale / output grid decision (shared across all g)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from core.provenance import stamp  # noqa: E402  — record output provenance

NEW = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# ---- constants ----
MIN_STRAT = 30                                  # min events for a per-stratum profile
Kd, Km, Kh = 7, 32, 24
PHI_DOMAIN = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]   # φ domain (bounded); selected via inter-event
SIG_HI = 20.0                                   # σ² bisection upper bound
MAXBIN = 40000   # place() expands the window onto a dense grid, so Wd × 24 ≤ MAXBIN allows hourly
                 # buckets for windows up to 1666 days. Sub-bucket (minute/second) detail is filled
                 # by resampling empirical offsets, not by the grid, so it is not bound by this.
# Calendar date of t_offset=0 for each dataset (base date for elapsed-day recovery).
D0 = {"online_retail_calendar": "2009-12-01",
      "coupon_hires": "2011-07-01", "online_retail_hires": "2009-12-01", "sparkov_hires": "2019-01-02",
      "berka": "1993-01-01", "berka_free": "1993-01-01", "coupon": "2011-07-01",
      "coupon_free": "2011-07-01", "online_retail_free": "2009-12-01", "sparkov_free": "2019-01-02",
      "online_retail": "2009-12-01", "sparkov": "2019-01-02",
      "berka_mia": "1993-01-01", "sparkov_mia": "2019-01-02",
      "coupon_mia": "2011-07-01", "online_retail_mia": "2009-12-01"}

# ---- per-dataset stratum axes ----
STRATUM = {"online_retail_calendar": dict(num=[],        cat=["Country"]),
           "coupon_hires":        dict(num=["AGE"], cat=["SEX_ID"]),
           "online_retail_hires": dict(num=[],      cat=["Country"]),
           "sparkov_hires":       dict(num=["age"], cat=["gender", "state"]),
           "berka":         dict(num=["district_id_attr"], cat=["frequency"]),
           "berka_free":    dict(num=["district_id_attr"], cat=["frequency"]),
           "sparkov":       dict(num=["age"],              cat=["gender", "state"]),
           "berka_mia":     dict(num=["district_id_attr"], cat=["frequency"]),
           "sparkov_mia":   dict(num=["age"],              cat=["gender", "state"]),
           "coupon_mia":    dict(num=["AGE"],              cat=["SEX_ID"]),
           "online_retail_mia": dict(num=[],               cat=["Country"]),
           "sparkov_free":  dict(num=["age"],              cat=["gender", "state"]),
           "coupon_free":   dict(num=["AGE"],              cat=["SEX_ID"]),
           "online_retail_free": dict(num=[],              cat=["Country"]),
           "coupon":        dict(num=["AGE"],              cat=["SEX_ID"]),
           "online_retail": dict(num=[],                   cat=["Country"])}


# ---- calendar profile / inter-event gap / burstiness helpers ----
def prof(x, K):
    c = np.bincount(np.asarray(x), minlength=K).astype(float) + 1e-9
    return c / c.sum()


def tvc(p, q):
    return float(1.0 - 0.5 * np.abs(p - q).sum())


def hour_of(cont):
    """Fractional day offset → hour (0..23). Recovery must always go through this function.

    Two issues must be handled at once. (1) h/24 is not exactly representable in binary float, so
    8/24*24 = 7.999...; naive truncation shifts 8 of 24 hours down by one (34.9% of rows, measured).
    (2) In contracts where minute/second survive, 8:45 has hour 8, so rounding pushes the second
    half of every hour into the next hour (TVC_hour .988 → .919, measured). The fix is 'floor with a
    tiny margin' — the 1e-9 hour (3.6 µs) margin exceeds the float error (~2e-12 h, measured) yet is
    below the real minimum unit (1 s). Fit (real profile) and scoring (generated) must use the same
    function."""
    cont = np.asarray(cont, float)
    return np.floor((cont - np.floor(cont)) * 24 + 1e-9).astype(int) % 24


def _gaps(cl):  # collect all within-entity inter-event gaps
    out = [np.diff(np.sort(np.asarray(c, float))) for c in cl if len(c) >= 2]
    return np.concatenate(out) if out else np.array([])


def _burst(cl):  # Goh & Barabási 2008 burstiness B=(σ−μ)/(σ+μ), averaged over entities
    B = []
    for c in cl:
        d = np.diff(np.sort(np.asarray(c, float)))
        if len(d) >= 2:
            mu, sd = d.mean(), d.std()
            if mu + sd > 1e-12:
                B.append((sd - mu) / (sd + mu))
    return float(np.mean(B)) if B else float("nan")


def _acf1(cl):  # lag-1 autocorrelation of inter-event gaps, averaged over entities
    A = []
    for c in cl:
        d = np.diff(np.sort(np.asarray(c, float)))
        if len(d) >= 3 and d.std() > 1e-12:
            A.append(np.corrcoef(d[:-1], d[1:])[0, 1])
    return float(np.mean(A)) if A else float("nan")


# ---- AR(1) latent-Gaussian sampler ----
def ar1(phi, sig2, n, rng):
    if n <= 0:
        return np.zeros(0)
    if sig2 <= 0:
        return np.zeros(n)
    if phi <= 0:
        return rng.normal(0.0, np.sqrt(sig2), n)
    z = rng.normal(0.0, 1.0, n)
    eta = lfilter([np.sqrt(sig2 * (1 - phi ** 2))], [1.0, -phi], z)
    eta[0] = rng.normal(0.0, np.sqrt(sig2))
    return eta


# ---- parent-attribute stratification ----
def strata(parent, num, cat, edges_map=None, q=4):
    parts, edges_out = [], {}
    for c in num:
        x = pd.to_numeric(parent[c], errors="coerce")
        e = edges_map[c] if edges_map else np.nanquantile(x, np.linspace(0, 1, q + 1)[1:-1])
        edges_out[c] = e
        parts.append(np.digitize(x.fillna(x.median()), e))
    for c in cat:
        s = parent[c].astype(str)
        maj = s.mode().iloc[0] if edges_map is None else edges_map[c]
        edges_out[c] = maj
        if s.nunique() <= 4:
            cats = sorted(s.unique())
            parts.append(s.map({v: i for i, v in enumerate(cats)}).fillna(0).astype(int).to_numpy())
        else:
            parts.append((s != maj).astype(int).to_numpy())
    if not parts:
        return np.zeros(len(parent), int), edges_out
    out = parts[0].astype(int)
    for p in parts[1:]:
        out = out * (int(p.max()) + 1) + p.astype(int)
    return out, edges_out


# ---- build/per_entity over the new contract data ----
def build(ds):
    if ds not in D0:
        raise SystemExit(f"D0 unregistered: {ds} — register after verifying the t_offset base date")
    acc = pd.read_csv(f"{NEW}/data/{ds}/raw/account.csv")
    tr = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv")
    d0 = pd.Timestamp(D0[ds])
    ts = d0 + pd.to_timedelta(tr["t_offset"].to_numpy(), "D")
    cont = tr["t_offset"].to_numpy(float)
    di = np.floor(cont).astype(int)
    sc = STRATUM[ds]
    rb, _ = strata(acc, sc["num"], sc["cat"])
    smap = dict(zip(acc["account_id"].to_numpy(), np.asarray(rb)))
    ent = tr["account_id"].to_numpy()
    dr = pd.date_range(d0, periods=int(di.max()) + 1, freq="D")
    day_dow = dr.dayofweek.to_numpy()
    day_dom = dr.day.to_numpy()
    ev = pd.DataFrame({"ent": ent, "di": di, "cont": cont,
                       "dow": ts.dayofweek.to_numpy(), "dom": ts.day.to_numpy(),
                       "hour": hour_of(cont),   # ts.hour has the float shift — use hour_of
                       "st": np.array([smap.get(e, -1) for e in ent])})
    return ev.sort_values(["ent", "cont"]).reset_index(drop=True), day_dow, day_dom, d0


def per_entity(ev):
    g = ev.groupby("ent")
    ent = np.array(list(g.groups.keys()))
    N = g.size().to_numpy().astype(float)
    f = g["di"].min().to_numpy()
    l = g["di"].max().to_numpy()
    exp = (l - f + 1).astype(float)
    st = g["st"].first().to_numpy()
    t0 = g["cont"].min().to_numpy()
    t1 = g["cont"].max().to_numpy()   # real endpoints — used only as donor windows in generate(), not per-entity anchors
    return ent, N, f, l, exp, st, t0, t1


# ---- LGCP_T ----
class LGCP_T:
    """Generator: fits calendar profiles + (φ,σ²) on real, then places T per entity."""

    def __init__(self, ds, *, fit_subset=600, seed=0):
        self.ds = ds
        self.ev, self.day_dow, self.day_dom, self.d0 = build(ds)
        # ---- calspec decides the time representation from the data (shared across all g) ----
        # Round to whole seconds first. The contract's t_offset is fractional days, so recovery
        # leaves float residue (~7e-9 s, measured); left as-is the seconds jitter slightly and
        # calspec wrongly flags `second` as active (online_retail seconds are all 00, so the grid
        # should be minute).
        _sec = np.round(self.ev["cont"].to_numpy() * 86400.0)
        self.spec = calspec.spec(self.d0 + pd.to_timedelta(_sec, "s"))
        self.bucket_sec, self.grid_sec = self.spec["bucket_sec"], self.spec["grid_sec"]
        self.has_hour = self.bucket_sec == 3600
        # Within-bucket residual pool: real offsets snapped to the output grid. Resampling from here
        # can never produce a value absent from the source (all-00 seconds → only 00; 15-min grid →
        # only multiples of 15 min). After snapping to the grid we take the residual mod bucket_sec
        # again — snapping can cross a boundary and yield bucket_sec itself, leaking into the next
        # bucket (measured: 3600 mixed in, giving 3601 unique values).
        self.resid = (np.round((_sec % self.bucket_sec) / self.grid_sec)
                      * self.grid_sec) % self.bucket_sec
        print(f"[calspec:{ds}] bucket {self.spec['bucket']} | grid {self.spec['grid']} | "
              f"channels {self.spec['channels']} | residual uniques {len(np.unique(self.resid))}", flush=True)
        self.ent, self.N, self.f, self.l, self.exp, self.st, self.t0, self.t1 = per_entity(self.ev)
        self.eidx = {e: i for i, e in enumerate(self.ent)}
        self.rng_resid = np.random.default_rng(12345)   # dedicated to residual resampling

        # ---- s(t): per-stratum calendar profile (global fallback) ----
        ev = self.ev
        self.g_dow, self.g_dom, self.g_hour = prof(ev["dow"], Kd), prof(ev["dom"], Km), prof(ev["hour"], Kh)
        self.s_dow, self.s_dom, self.s_hour = {}, {}, {}
        for s in np.unique(self.st):
            m = (ev["st"] == s).to_numpy()
            if m.sum() >= MIN_STRAT:
                self.s_dow[s] = prof(ev["dow"][m], Kd)
                self.s_dom[s] = prof(ev["dom"][m], Km)
                self.s_hour[s] = prof(ev["hour"][m], Kh)

        # ---- (φ,σ²): σ² by bisection to real burstiness, φ selected via inter-event ----
        rc = {e: np.sort(sub["cont"].to_numpy()) for e, sub in ev.groupby("ent")}
        rng = np.random.default_rng(seed)
        vi = rng.choice(len(self.ent), min(fit_subset, len(self.ent)), replace=False)
        B_target = _burst([rc[self.ent[i]] for i in vi])
        real_gaps = _gaps([rc[self.ent[i]] for i in vi])
        self.phi, self.sig2 = self._fit(vi, B_target, real_gaps)
        print(f"[LGCP_T:{ds}] fit φ={self.phi} σ²={self.sig2:.3f} (B_target={B_target:.3f}) "
              f"strata_profiled={len(self.s_dow)}", flush=True)

    def prof_of(self, s):
        return (self.s_dow.get(s, self.g_dow), self.s_dom.get(s, self.g_dom),
                self.s_hour.get(s, self.g_hour))

    def place(self, fi, li, s, Ni, phi, sig2, rng, cal=True, fc=None, lc=None):
        """Draw Ni samples on the day(·hour) grid from w = s(t)·exp(η) (conditional uniformity)."""
        dp, mp, hp = self.prof_of(s)
        Wd = int(li - fi + 1)
        use_hour = self.has_hour and Wd * 24 <= MAXBIN
        if use_hour:
            dd = np.repeat(np.arange(fi, li + 1), 24)
            hh = np.tile(np.arange(24), Wd)
            base = dp[self.day_dow[dd]] * mp[self.day_dom[dd]] * hp[hh] if cal else np.ones(len(dd))
        else:
            dd = np.arange(fi, li + 1)
            base = dp[self.day_dow[dd]] * mp[self.day_dom[dd]] if cal else np.ones(len(dd))
        eta = ar1(phi, sig2, len(base), rng)
        w = base * np.exp(eta - eta.max())
        w /= w.sum()
        pick = rng.choice(len(w), size=int(Ni), p=w)
        if use_hour:
            # Intensity fixes only the bucket (hour) position; the within-bucket residual is
            # resampled from the real pool and attached.
            # End anchors: the window [f,l] is defined as "first/last event sat on the boundary",
            # so pin both ends to the actual continuous endpoints (fc, lc) and sample only the
            # inner Ni−2. Without anchors the sample extremes shrink inward and the active span
            # shortens (measured: mean −39.6 days).
            def _attach(idx, lo=None, hi=None):
                base = dd[idx] + hh[idx] / 24.0
                r = self.rng_resid.choice(self.resid, size=len(idx))
                v = base + r / 86400.0
                # Clamp inner points inside the anchors. dd starts at floor(f) and hh reaches 23:00,
                # so the grid is up to a day wider than the actual window [fc, lc] on each side.
                # Without clipping, inner points exceed the anchors and the active span grows longer
                # than real — worse when events are dense and the window is narrow (measured sparkov:
                # of 500, 169 below / 205 above escaped; span median +0.235 days, KS similarity .816.
                # online_retail was 2–3%, masked at .995).
                return v if lo is None else np.clip(v, float(lo), float(hi))
            if fc is not None and lc is not None and int(Ni) >= 2:
                k = int(Ni) - 2
                ii = rng.choice(len(w), size=k, p=w) if k > 0 else np.array([], dtype=int)
                return np.sort(np.concatenate([[float(fc)], _attach(ii, fc, lc), [float(lc)]]))
            return np.sort(_attach(pick))
        # Contract data without hour: keep integer days as-is (no jitter) — seed, eval, and fit all
        # align on the same grid. Same-day duplicates are a normal pattern present in real too (the
        # jitter was for hour-relevant data).
        # End anchors: window [f,l] means "first/last event sat on the boundary", so the
        # correct conditional sampling pins both ends + samples only the inner Ni−2 by intensity
        # (removes sample-extreme shrinkage).
        if int(Ni) >= 2:
            inner = rng.choice(len(w), size=int(Ni) - 2, p=w) if int(Ni) > 2 else np.array([], dtype=int)
            idx = np.concatenate([[0], inner, [len(dd) - 1]])
            return np.sort(dd[idx]).astype(float)
        return np.sort(dd[pick]).astype(float)

    def _fit(self, vi, B_target, real_gaps):
        best, best_iev = (0.9, 0.0), -1.0
        for phi in PHI_DOMAIN:
            lo, hi = 0.0, SIG_HI
            for _ in range(9):  # σ² bisection → B_gen ≈ B_target (B increases monotonically in σ²)
                mid = 0.5 * (lo + hi)
                rB = np.random.default_rng(31)
                gg = [self.place(self.f[i], self.l[i], self.st[i], self.N[i], phi, mid, rB,
                                 fc=self.t0[i], lc=self.t1[i]) for i in vi]
                if _burst(gg) < B_target:
                    lo = mid
                else:
                    hi = mid
            sig2 = 0.5 * (lo + hi)
            rE = np.random.default_rng(41)
            gg = [self.place(self.f[i], self.l[i], self.st[i], self.N[i], phi, sig2, rE,
                             fc=self.t0[i], lc=self.t1[i]) for i in vi]
            iev = (1 - ks_2samp(_gaps(gg), real_gaps).statistic) if len(real_gaps) else 0.0
            if iev > best_iev:
                best_iev, best = iev, (phi, sig2)
        return best

    def sample_counts(self, seed=7, min_cell=5):
        """Ñ ~ p̂(N | stratum) — count resampling for gn mode (the empirical p(N|σ(s)) of §4.1).

        Conditions on the stratum only, and σ(s) is a function of the parent attributes S. An earlier
        version also conditioned on the entity's exposure quartile, but exposure is the active span
        (last−first event) — a quantity derived from the child timestamps we are supposed to generate,
        so drawing N from it leaks the target the same way copying the real window did (see
        _window_pools). Measured non-contributing (N-KS Δ≈0 across datasets; the
        (N,span) coupling is reproduced by the donor window alone), so it is dropped for a fair, S-only
        count model, matching g/regular_t."""
        rng = np.random.default_rng(seed)
        counts = {}
        for i, e in enumerate(self.ent):
            pool = self.N[self.st == self.st[i]]
            if pool.size < min_cell:
                pool = self.N
            counts[e] = max(1, int(rng.choice(pool)))
        return counts

    def _window_pools(self):
        """Donor pools for the activity window, keyed by (stratum, N-quartile).

        The window [t0, t1] must be conditioned on the count N (given in matched mode, generated in gn
        mode) and the stratum S — never on the entity's own span. Copying the real endpoints leaks the
        child timestamps we are supposed to generate. N is the correct conditioning
        axis: same-N donors have coherent spans, so the (N, span) coupling is preserved."""
        qn = np.quantile(self.N, [0.25, 0.5, 0.75])
        nb = np.digitize(self.N, qn)
        cell, strat = {}, {}
        for i in range(len(self.ent)):
            s = int(self.st[i])
            cell.setdefault((s, int(nb[i])), []).append(i)
            strat.setdefault(s, []).append(i)
        return qn, cell, strat, list(range(len(self.ent)))

    def generate(self, counts=None, seed=7, boot_window=True):
        """Generate T per entity → {entity: cont array}. counts=None uses real N.

        boot_window=True (default): the activity window is sampled from a donor in the same
        (stratum, N-quartile), conditioned on N and S but never copying the entity's own endpoints.
        boot_window=False keeps the legacy behavior (copy real t0/t1) for comparison only."""
        rng = np.random.default_rng(seed)
        qn, cell, strat, allidx = self._window_pools()
        out = {}
        for i, e in enumerate(self.ent):
            Ni = int(counts[e]) if (counts is not None and e in counts) else int(self.N[i])
            if boot_window:
                nb = int(np.digitize(Ni, qn))
                pool = cell.get((int(self.st[i]), nb)) or []
                if len(pool) < 5:
                    pool = strat.get(int(self.st[i]), allidx)
                if len(pool) < 5:
                    pool = allidx
                d = int(rng.choice(pool))
            else:
                d = i
            out[e] = self.place(self.f[d], self.l[d], self.st[i], Ni, self.phi, self.sig2, rng,
                                fc=self.t0[d], lc=self.t1[d])
        return out


def _axes(gen_map, ev, day_dow, day_dom, has_hour):
    """Compare the generated T's 3 axes (inter-event, calendar, burstiness) against real.

    For hour-less contract data the real gaps are integers (including same-day duplicates), so the
    generated T is floored (to days) before comparison — preventing intra-day jitter from creating an
    artifact KS penalty (the seeded values are also floored integers)."""
    rc = {e: np.sort(sub["cont"].to_numpy()) for e, sub in ev.groupby("ent")}
    rl = list(rc.values())
    gl = [np.floor(c) for c in gen_map.values()] if not has_hour else list(gen_map.values())
    rg, gg = _gaps(rl), _gaps(gl)
    r_dow = prof(ev["dow"], Kd); r_dom = prof(ev["dom"], Km); r_hour = prof(ev["hour"], Kh)
    gd, gm, gh = [], [], []
    for cont in gen_map.values():
        di = np.clip(np.floor(cont).astype(int), 0, len(day_dow) - 1)
        gd.append(day_dow[di]); gm.append(day_dom[di])
        gh.append(hour_of(cont))
    gd, gm, gh = np.concatenate(gd), np.concatenate(gm), np.concatenate(gh)
    return {
        "interevt": round(1 - ks_2samp(gg, rg).statistic, 3) if len(rg) else None,
        "TVC_dow": round(tvc(prof(gd, Kd), r_dow), 3),
        "TVC_dom": round(tvc(prof(gm, Km), r_dom), 3),
        "TVC_hour": round(tvc(prof(gh, Kh), r_hour), 3) if has_hour else None,
        "burst_gen": round(_burst(gl), 3), "burst_real": round(_burst(rl), 3),
        "acf1_gen": round(_acf1(gl), 3), "acf1_real": round(_acf1(rl), 3),
    }


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "berka"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    nmode = sys.argv[3] if len(sys.argv) > 3 else "matched"  # matched | gn
    gen = LGCP_T(ds)
    counts = gen.sample_counts(seed=seed) if nmode == "gn" else None
    gm = gen.generate(counts=counts, seed=seed)
    res = _axes(gm, gen.ev, gen.day_dow, gen.day_dom, gen.has_hour)
    print(f"=== {ds}  g-skeleton T′ vs real ===")
    for k, v in res.items():
        print(f"  {k:12} {v}")
    rows = [(e, j, float(t)) for e, arr in gm.items() for j, t in enumerate(arr)]
    sk = pd.DataFrame(rows, columns=["account_id", "seq", "t_offset"])
    tag = "" if nmode == "matched" else f"_n{nmode}"
    out = f"{NEW}/data/{ds}/generating/skeleton_useg{tag}.csv"
    sk.to_csv(out, index=False)
    stamp(out, inputs=[f"{NEW}/data/{ds}/raw/trans.csv", f"{NEW}/data/{ds}/raw/account.csv"],
          code=[__file__, os.path.join(os.path.dirname(os.path.abspath(__file__)), "calspec.py")],
          ds=ds, seed=seed, nmode=nmode, bucket=gen.spec["bucket"], grid=gen.spec["grid"],
          channels=",".join(gen.spec["channels"]), phi=gen.phi, sig2=gen.sig2)
    print(f"[g:{ds}] skeleton {sk.shape} entities={sk['account_id'].nunique()} → {out}", flush=True)


if __name__ == "__main__":
    main()
