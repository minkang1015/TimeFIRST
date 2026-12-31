"""Quick evaluation panel — contract output (child_{treatment}_{method}.csv) vs raw real. (main env)

Compact metrics matching the Seq2Synth dimensions:
  ts (timestamp):  dup_frac (duplicate t, ~TimestampUniqueness) · range_ok (TemporalRangeCompliance)
                   · interevt KS-complement (TimeIntervalDistrSim) · duration KS-complement (TrajDurationSim)
  st (structural): card_sim (~SequenceLengthSimilarity) · Fano
  calendar:        TVC_dow / TVC_dom (BASE=2000-01-01 mapping; real and synth share the mapping, so the comparison is valid)
  2nd-order burst: burstiness
  value (X):       numeric-column KS-complement · categorical-column TVComplement
Usage:
  python3 new/eval/quick_panel.py <ds> <treatment>_<method> [...]   # e.g. berka base_rtf
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NEW = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BASE = pd.Timestamp("2000-01-01")

NUMCAT = {  # child value columns (same as adapter CFG)
    "berka":         (["log_amount", "log_balance"], "cat_code"),
    "berka_free":    (["log_amount", "log_balance"], "cat_code"),
    "coupon_free":   (["log_page", "log_cumpage"],   "cat_code"),
    "online_retail_free": (["log_amount", "log_cumamt"], None),
    "sparkov_free":  (["log_amount", "log_cumamt"],  "cat_code"),
    "sparkov":       (["log_amount", "log_cumamt"],  "cat_code"),
    "coupon":        (["log_page", "log_cumpage"],   "cat_code"),
    "online_retail": (["log_amount", "log_cumamt"],  None),
    "rossmann":      (["log_sales", "log_customers"], "cat_code"),
    "walmart":       (["log_sales", "log_cumsales"],  "cat_code"),
}


def _prof_int(x, K):
    h = np.bincount(np.asarray(x, int) % K, minlength=K).astype(float)
    s = h.sum()
    return h / s if s else h


def _tvc(p, q):
    return float(1 - 0.5 * np.abs(p - q).sum())


def _by_entity(df, tcol="t_offset", ecol="entity"):
    return [np.sort(sub[tcol].to_numpy()) for _, sub in df.groupby(ecol)]


def _gaps(lists):
    g = []
    for a in lists:
        if len(a) >= 2:
            g.extend(np.diff(a).tolist())
    return np.asarray(g, float)


def _burst(lists):
    vals = []
    for a in lists:
        if len(a) >= 3:
            d = np.diff(a)
            m, s = d.mean(), d.std()
            if m + s > 0:
                vals.append((s - m) / (s + m))
    return float(np.mean(vals)) if vals else float("nan")


def _dur(lists):
    return np.asarray([a[-1] - a[0] for a in lists if len(a) >= 2], float)


def _dup_frac(lists):
    """Fraction of duplicate timestamps within an entity (1 - TimestampUniqueness)."""
    dup = tot = 0
    for a in lists:
        if len(a) >= 2:
            d = np.diff(a)
            dup += int((d == 0).sum())
            tot += len(d)
    return dup / tot if tot else float("nan")


def ks_comp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return None
    return round(1 - ks_2samp(a, b).statistic, 3)


def panel(ds, tag):
    num, cat = NUMCAT[ds]
    real = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv").rename(columns={"account_id": "entity"})
    synth = pd.read_csv(f"{NEW}/data/{ds}/generating/child_{tag}.csv")

    rl, sl = _by_entity(real), _by_entity(synth)
    Nr = real.groupby("entity").size().to_numpy(float)
    Ns = synth.groupby("entity").size().to_numpy(float)
    rt, st = real["t_offset"].to_numpy(), synth["t_offset"].to_numpy()
    lo, hi = rt.min(), rt.max()

    def dow(t):
        return t.astype(int) % 7

    def dom(t):
        return (BASE + pd.to_timedelta(t.astype(int), "D")).day.to_numpy() - 1

    res = {
        # ts dimension
        "dup_frac":   round(_dup_frac(sl), 4),
        "dup_real":   round(_dup_frac(rl), 4),
        "range_ok":   round(float(((st >= lo) & (st <= hi)).mean()), 4),
        "interevt":   ks_comp(_gaps(sl), _gaps(rl)),
        "duration":   ks_comp(_dur(sl), _dur(rl)),
        # st dimension
        "card_sim":   ks_comp(Ns, Nr),
        "fano_syn":   round(float(Ns.var() / Ns.mean()), 2) if Ns.mean() else None,
        "fano_real":  round(float(Nr.var() / Nr.mean()), 2) if Nr.mean() else None,
        # calendar and burst
        "TVC_dow":    round(_tvc(_prof_int(dow(st), 7), _prof_int(dow(rt), 7)), 3),
        "TVC_dom":    round(_tvc(_prof_int(dom(st), 31), _prof_int(dom(rt), 31)), 3),
        "burst_syn":  round(_burst(sl), 3),
        "burst_real": round(_burst(rl), 3),
    }
    for c in num:
        if c in synth:
            res[f"val_{c}"] = ks_comp(synth[c].dropna(), real[c].dropna())
    if cat and cat in synth:
        K = int(max(real[cat].max(), synth[cat].max())) + 1
        res[f"val_{cat}"] = round(_tvc(_prof_int(synth[cat], K), _prof_int(real[cat], K)), 3)

    print(f"=== {ds} :: {tag}  (synth {len(Ns)}ent/{int(Ns.sum())}ev vs real {len(Nr)}ent/{int(Nr.sum())}ev) ===")
    for k, v in res.items():
        print(f"  {k:12} {v}")
    return res


if __name__ == "__main__":
    ds = sys.argv[1]
    for tag in sys.argv[2:]:
        panel(ds, tag)
