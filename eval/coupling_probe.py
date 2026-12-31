"""T×X coupling probe: did T actually influence X generation (sreal vs useg). Usage: probe.py <ds>

Metrics (time-cumulative column = berka log_balance / otherwise log_cum*):
  1) rho(t, cumcol): per-account Spearman — being cumulative, strongly positive in real.
  2) rho(gap, amtcol): coupling of the preceding gap with the value.
  3) late-minus-early: per-account (mean of cumcol over the later half − mean over the earlier half).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

COLS = {  # (cumulative/state column, event value column)
    "berka":         ("log_balance", "log_amount"),
    "berka_free":    ("log_balance", "log_amount"),
    "coupon_free":   ("log_cumpage", "log_page"),
    "online_retail_free": ("log_cumamt", "log_amount"),
    "sparkov_free":  ("log_cumamt",  "log_amount"),
    "sparkov":       ("log_cumamt",  "log_amount"),
    "coupon":        ("log_cumpage", "log_page"),
    "online_retail": ("log_cumamt",  "log_amount"),
    # regular datasets: rossmann has no cumulative column, so ρ(t, sales) is read as a monotone within-store trend
    # (seasonality is handled by the T-axis metrics). walmart's log_cumsales is cumulative.
    "rossmann":      ("log_sales",    "log_customers"),
    "walmart":       ("log_cumsales", "log_sales"),
}


def stats(df, cum, amt_col):
    rho_tb, rho_ga, lme = [], [], []
    for _, g in df.sort_values(["entity", "t_offset"]).groupby("entity"):
        t = g["t_offset"].to_numpy(float)
        b = g[cum].to_numpy(float)
        amt = g[amt_col].to_numpy(float)
        if len(t) >= 6 and np.std(b) > 1e-9 and np.std(t) > 1e-9:
            rho_tb.append(spearmanr(t, b).statistic)
        gaps = np.diff(t)
        if len(gaps) >= 5 and np.std(gaps) > 1e-9 and np.std(amt[1:]) > 1e-9:
            rho_ga.append(spearmanr(gaps, amt[1:]).statistic)
        h = len(t) // 2
        if h >= 3:
            lme.append(b[h:].mean() - b[:h].mean())
    return (np.array([v for v in rho_tb if np.isfinite(v)]),
            np.array([v for v in rho_ga if np.isfinite(v)]),
            np.array([v for v in lme if np.isfinite(v)]))


def main():
    DS = sys.argv[1] if len(sys.argv) > 1 else "berka"
    METHOD = sys.argv[2] if len(sys.argv) > 2 else "tabularargn"
    CUM, AMT = COLS[DS]

    G = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/data/{DS}"
    real = pd.read_csv(f"{G}/raw/trans.csv").rename(columns={"account_id": "entity"})
    treatments = {"real": real}
    for a in ("sreal", "useg", "useg_lbl", "aprime", "aprime_ot"):
        p = f"{G}/generating/child_{a}_{METHOD}.csv"
        if os.path.exists(p):
            treatments[a] = pd.read_csv(p)

    res = {a: stats(df, CUM, AMT) for a, df in treatments.items()}
    # Pooling ceiling (row-iid ceiling): ρ(t,cum) of the whole pool ignoring accounts — the theoretical max a
    # row-exchangeable model can reach for within-account ρ. Only the excess (within-account − pooled) is true sequence coupling.
    pooled = spearmanr(real["t_offset"], real[CUM]).statistic
    print(f"=== {DS} :: {METHOD} (cum={CUM}, amt={AMT}) ===")
    print(f"row-iid pooling ceiling ρ(t,{CUM}) = {pooled:.3f}   (excess = within-account ρ − {pooled:.3f})")
    print(f"{'':8} {'rho(t,cum) mean':>16} {'rho(gap,amt) mean':>18} {'late-early mean':>16}")
    for a, (tb, ga, le) in res.items():
        print(f"{a:8} {tb.mean():16.3f} {ga.mean():18.3f} {le.mean():16.3f}")
    print()
    rt, rg, rl = res["real"]
    print(f"{'':8} {'KS-sim rho(t,cum)':>18} {'KS-sim rho(gap,amt)':>20} {'KS-sim late-early':>18}")
    for a in [k for k in ("sreal", "useg", "useg_lbl", "aprime", "aprime_ot") if k in res]:
        tb, ga, le = res[a]
        print(f"{a:8} {1-ks_2samp(tb, rt).statistic:18.3f} "
              f"{1-ks_2samp(ga, rg).statistic:20.3f} {1-ks_2samp(le, rl).statistic:18.3f}")


if __name__ == "__main__":
    main()
