"""calspec: time-representation decision — picks the output grid and bucket scale from the data.

A component shared by all g. Each g decides only "which bucket to place an event in"; the bucket
scale and within-bucket residual handling follow the values this module sets. So swapping g does not
change the time representation, and differences between g arise only from placement method.

There are no arbitrary constants in the decision. The only test is `active` (does the value of this
unit vary), which is unambiguously true/false. Whether structure exists is not measured — because it
need not be:

  · Adding a structureless phase channel does no harm. κ is a product of profiles; with no structure
    that profile is flat and the intensity barely changes. Noise from low-sample strata is caught by
    the MIN_STRAT fallback.
  · Sub-bucket units (minute/second) are resampled from observed offsets, so any structure is
    replicated as-is. A 15-min grid yields only multiples of 15 min; all-00 seconds yield only 00.
    Guaranteed by construction, without a test.

(An earlier AutoSpec period-detection p* and TV threshold ε were both removed. The former is
unnecessary because κ does not 'pick' a period; the latter fails to reflect sample size — TV 0.02
passes on 1.3M rows while the same value is noise on 8k. The table's TV is reported for description
only.)

Usage:
  python3 calspec.py            # decision table for the 4 source datasets
  from calspec import spec      # spec(datetime_series) -> dict
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

MIN_ROWS = 200

# (name, extractor, support size, is exposure uniform within a day)
LEVELS = [("month",  lambda d: d.dt.month,      12, False),
          ("dom",    lambda d: d.dt.day,        31, False),
          ("dow",    lambda d: d.dt.dayofweek,   7, False),
          ("hour",   lambda d: d.dt.hour,       24, True),
          ("minute", lambda d: d.dt.minute,     60, True),
          ("second", lambda d: d.dt.second,     60, True)]

LADDER = ["hour", "minute", "second"]      # resolution ladder (nested) — sets the output grid
PHASE = ["dow", "dom", "hour"]             # κ phase factors (parallel) — month excluded (mixes with trend)
SEC = {"day": 86400, "hour": 3600, "minute": 60, "second": 1}


def _emp(vals, support):
    c = np.bincount(np.asarray(vals, int), minlength=support + 1).astype(float)[:support + 1]
    s = c.sum()
    return c / s if s else c


def _exposure(dates, extract, support):
    """Expand the observation window day by day to get how many days each value was exposed → expected distribution.

    dow/dom/month exposure is uneven with window length, so this — not uniform — is the correct
    baseline (a 90-day window shows only 3 months)."""
    span = pd.date_range(dates.min().normalize(), dates.max().normalize(), freq="D")
    return _emp(extract(pd.Series(span)), support)


def spec(ts):
    """datetime column → per-unit table + (bucket scale, output grid, κ channels)."""
    d = pd.Series(pd.to_datetime(pd.Series(ts).dropna()))
    if len(d) < MIN_ROWS:
        raise ValueError(f"rows {len(d)} < {MIN_ROWS} — cannot decide")
    rows = []
    for name, ex, sup, unif in LEVELS:
        v = ex(d)
        active = int(v.nunique()) > 1
        if unif:
            q = np.zeros(sup + 1); q[:sup] = 1.0 / sup      # hour/minute/second are 0..sup-1
        else:
            q = _exposure(d, ex, sup)
        tv = float(0.5 * np.abs(_emp(v, sup) - q).sum()) if active else float("nan")
        rows.append({"level": name, "n_values": int(v.nunique()), "active": active, "tv": tv})
    tab = pd.DataFrame(rows)
    by = {r.level: r for r in tab.itertuples()}

    grid = "day"
    for lv in LADDER:                       # coarsest first, stop at the first break (nested structure)
        if by[lv].active:
            grid = lv
        else:
            break
    bucket = "hour" if by["hour"].active else "day"
    channels = [lv for lv in PHASE if by[lv].active]
    return {"table": tab, "bucket": bucket, "grid": grid, "channels": channels,
            "bucket_sec": SEC[bucket], "grid_sec": SEC[grid]}


def _report(name, ts):
    r = spec(ts)
    print(f"\n=== {name} ===")
    print(f"  {'unit':8}{'n_val':>6}{'active':>9}{'TV(descr.)':>13}")
    for t in r["table"].itertuples():
        tv = f"{t.tv:>12.4f}" if t.active else f"{'—':>12}"
        print(f"  {t.level:8}{t.n_values:>5}{'  ✓' if t.active else '  ✗':>9}{tv}")
    print(f"  → bucket scale {r['bucket']} | output grid {r['grid']} | κ channels {r['channels']}")
    return r


if __name__ == "__main__":
    P = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/poc/data"
    b = pd.read_csv(f"{P}/berka/trans.asc", sep=";", usecols=["date"])
    _report("berka", pd.to_datetime(b.date.astype(str), format="%y%m%d", errors="coerce"))
    o = pd.read_csv(f"{P}/online_retail/online_retail_II.csv", usecols=["InvoiceDate"])
    _report("online_retail", pd.to_datetime(o.InvoiceDate, errors="coerce"))
    s = pd.read_csv(f"{P}/sparkov/cc_train.csv", usecols=["trans_date_trans_time"])
    _report("sparkov", pd.to_datetime(s.trans_date_trans_time, errors="coerce"))
    c = pd.read_csv(f"{P}/coupon/coupon_detail_train.csv", usecols=["I_DATE"])
    _report("coupon", pd.to_datetime(c.I_DATE, errors="coerce"))
