"""Cohort deviations and signed reproduction ratios for evaluation.

Use python -m eval.expanded_diagnostics for the complete paper protocol.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(D, "g"))
sys.path.insert(0, D)
from std_table import seeds_of  # noqa: E402
import calspec  # noqa: E402
from lgcp_t import D0  # noqa: E402  — calendar date of t_offset=0 (per dataset)

DS = ["berka", "coupon", "online_retail", "sparkov"]
MODELS = [("TabularARGN", "tabularargn", "model"),
          ("ClavaDDPM", "clavaddpm", "model"),
          ("REaLTabFormer", "rtf", "model"),
          ("RCTGAN", "rctgan", "model"),
          ("RDBDiff", "rdbdiff", "model"),
          ("RelDiff", "reldiff", "model"),
          ("RGCLD", "rgcld", "model"),
          ("+g skeleton", "clavaddpm", "skel")]   # the skeleton is shared across models, so measure only one
# arm name unification: native/sreal → model, skel-gn → skel
ORDINAL = {("sparkov", "age"), ("coupon", "AGE")}
MIN_COH = 20


def parent_of(ds):
    a = pd.read_csv(f"{D}/data/{ds}/raw/account.csv")
    return a, [c for c in a.columns if c.endswith("_id")][0]


def channels_of(ds):
    t = pd.read_csv(f"{D}/data/{ds}/raw/trans.csv", usecols=["t_offset"])
    sec = np.round(t.t_offset.to_numpy(float) * 86400.0)
    return calspec.spec(pd.Timestamp("2000-01-01") + pd.to_timedelta(sec, "s"))["channels"]


def cohorts_of(ds):
    """[(column, rule, [(label, id set), ...])]"""
    a, key = parent_of(ds)
    out = []
    for c in [x for x in a.columns if x != key]:
        keep = a[a[c] >= 0] if (a[c] < 0).any() else a          # exclude sentinel
        v = keep[c]
        if (ds, c) in ORDINAL:
            t1, t2 = v.quantile([1/3, 2/3])
            grp, rule = [(f"<{t1:.0f}", v < t1), (f"{t1:.0f}-{t2:.0f}", (v >= t1) & (v <= t2)),
                         (f">{t2:.0f}", v > t2)], "tercile"
        else:
            top = v.value_counts().index[0]
            grp, rule = [(f"={top:g}", v == top), ("rest", v != top)], "top-vs-rest"
        g = [(lab, set(keep.loc[m, key])) for lab, m in grp]
        out.append((c, rule, [(l, i) for l, i in g if len(i) >= MIN_COH]))
    return out


def counts(df, ids):
    return df[df.entity.isin(ids)].groupby("entity").size().to_numpy(float)


def profile(df, ids, ds, ch):
    """Calendar profile of the cohort (probability distribution). One channel."""
    t = df.loc[df.entity.isin(ids), "t_offset"].to_numpy(float)
    if not len(t):
        return None
    day = np.floor(t).astype(int)
    date = pd.Timestamp(D0[ds]) + pd.to_timedelta(day, "D")
    if ch == "dow":
        c = np.bincount(date.dayofweek.to_numpy(), minlength=7)
    elif ch == "dom":
        c = np.bincount(date.day.to_numpy() - 1, minlength=31)
    else:   # hour — same rule as g/lgcp_t.hour_of (floor with a small epsilon added)
        c = np.bincount(np.floor((t - day) * 24 + 1e-9).astype(int) % 24, minlength=24)
    c = c.astype(float)
    return c / c.sum() if c.sum() else None


def deviations(df, coh, ds, ch=None):
    """One vector concatenating each cohort's deviation from pooled. ch=None gives the N axis (scalar per cohort)."""
    allids = set().union(*[i for _, i in coh])
    if ch is None:
        pooled = counts(df, allids).mean()
        return np.array([counts(df, i).mean() - pooled for _, i in coh])
    p0 = profile(df, allids, ds, ch)
    if p0 is None:
        return None
    parts = [profile(df, i, ds, ch) for _, i in coh]
    if any(p is None for p in parts):
        return None
    return np.concatenate([p - p0 for p in parts])


def rho(dm, dr):
    """Signed reproduction ratio. Undefined when the magnitude of dr is near 0."""
    den = float(dr @ dr)
    return float(dm @ dr) / den if den > 1e-12 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="*", default=DS)
    ap.add_argument("--csv")
    args = ap.parse_args()

    rows = []
    for ds in args.ds:
        chans = channels_of(ds)
        _, key = parent_of(ds)
        real = pd.read_csv(f"{D}/data/{ds}/raw/trans.csv").rename(columns={key: "entity"})
        print(f"\n{'='*80}\n{ds}   channels {chans}\n{'='*80}")
        for col, rule, coh in cohorts_of(ds):
            if len(coh) < 2:
                print(f"\n  [{col}] {rule} — only {len(coh)} cohorts (≥{MIN_COH} people) → unmeasured")
                continue
            axes = [("N", None)] + [(c, c) for c in chans]
            DR = {a: deviations(real, coh, ds, c) for a, c in axes}
            print(f"\n  [{col}] {rule}  " + ", ".join(f"{l}({len(i)})" for l, i in coh))
            print(f"    {'|δ_real|':14}" + "".join(f"{np.linalg.norm(DR[a]):>10.3f}"
                                                   if DR[a] is not None else f"{'—':>10}"
                                                   for a, _ in axes))
            print(f"    {'model':14}" + "".join(f"{a:>10}" for a, _ in axes) + "   seeds")
            for label, m, arm in MODELS:
                sd = seeds_of(ds, arm, m)
                if not sd:
                    print(f"    {label:14}{'(no output)':>10}")
                    continue
                cells = []
                for a, c in axes:
                    if DR[a] is None:
                        cells.append("—"); continue
                    v = [rho(deviations(pd.read_csv(p).rename(columns={"entity": "entity"}),
                                        coh, ds, c), DR[a]) for _, p in sd]
                    cells.append(f"{np.mean(v):+.2f}")
                    rows.append(dict(ds=ds, col=col, rule=rule, axis=a, model=label,
                                     rho=np.mean(v), rho_sd=np.std(v),
                                     dr_norm=float(np.linalg.norm(DR[a])), seeds=len(sd)))
                print(f"    {label:14}" + "".join(f"{x:>10}" for x in cells) + f"   {len(sd)}")
    if args.csv:
        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"\nsaved: {args.csv}")


if __name__ == "__main__":
    main()
