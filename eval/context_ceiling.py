"""Context-conditional pooling ceiling (refinement of Proposition 3). Usage: context_ceiling.py <ds>

Generalization of the global pooling ceiling (coupling_probe): if a model generates rows exchangeably
conditioned on account context ψ (parent features), the expected upper bound of within-account ρ(t,cum)
is "the pooled ρ(t,cum) of the pool within the same context stratum, ignoring accounts". The finer the
stratification (extreme: account = stratum), the closer it converges to the real within-account ρ, so we
report it as a curve over k (number of strata) — a given model's ceiling is one point on the curve
corresponding to the context resolution that model actually consumes.

Stratification = standard parts: sklearn StandardScaler + KMeans(k) on parent numeric features (id excluded).
Aggregation = account-count weighted mean of per-stratum pooled Spearman ρ(t,cum).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DS = sys.argv[1] if len(sys.argv) > 1 else "berka"
COLS = {
    "berka":         "log_balance",
    "sparkov":       "log_cumamt",
    "coupon":        "log_cumpage",
    "online_retail": "log_cumamt",
    "rossmann":      "log_sales",
    "walmart":       "log_cumsales",
}
CUM = COLS[DS]
KS = (1, 4, 16, 64)

G = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/data/{DS}"
tr = pd.read_csv(f"{G}/raw/trans.csv")
acc = pd.read_csv(f"{G}/raw/account.csv")

feat_cols = [c for c in acc.columns
             if not c.endswith("_id") and pd.api.types.is_numeric_dtype(acc[c])]
X = StandardScaler().fit_transform(acc[feat_cols].fillna(acc[feat_cols].median()))
n_acc = len(acc)

# real within-account ρ (limiting reference for the upper bound)
within = []
for _, g in tr.sort_values(["account_id", "t_offset"]).groupby("account_id"):
    t, b = g["t_offset"].to_numpy(float), g[CUM].to_numpy(float)
    if len(t) >= 6 and np.std(b) > 1e-9 and np.std(t) > 1e-9:
        r = spearmanr(t, b).statistic
        if np.isfinite(r):
            within.append(r)

def strat_ceiling(lab):
    acc2lab = dict(zip(acc["account_id"], lab))
    tr["_s"] = tr["account_id"].map(acc2lab)
    rows = []
    for s, g in tr.groupby("_s"):
        n_a = g["account_id"].nunique()
        if np.std(g[CUM]) > 1e-9 and np.std(g["t_offset"]) > 1e-9:
            r = spearmanr(g["t_offset"], g[CUM]).statistic
            if np.isfinite(r):
                rows.append((r, n_a))
    ceil = np.average([r for r, _ in rows], weights=[n for _, n in rows])
    return ceil, [n for _, n in rows]


print(f"=== {DS} :: context-conditional pooling ceiling ρ(t,{CUM}) — {len(feat_cols)} parent features, "
      f"{n_acc} accounts ===")
print(f"mean real within-account ρ (limiting reference) = {np.mean(within):.3f}")
for k in KS:
    if k == 1:
        lab = np.zeros(n_acc, dtype=int)
    else:
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    ceil, sizes = strat_ceiling(lab)
    print(f"  k={k:3d}: ceiling = {ceil:.3f}   (accounts per stratum min/med/max = "
          f"{min(sizes)}/{int(np.median(sizes))}/{max(sizes)})")

# exact combination = the maximum context resolution a model can reach from parent features (the true upper bound).
# If the combination's account-unique fraction is high, features ≈ identity → the ceiling approaches the
# real within-account ρ → that dataset is unsuitable for detecting sequence coupling (excess).
exact_lab = pd.factorize(acc[feat_cols].astype(str).agg("|".join, axis=1))[0]
ceil, sizes = strat_ceiling(exact_lab)
uniq = sum(1 for n in sizes if n == 1) / len(sizes)
print(f"  exact combination: ceiling = {ceil:.3f}   ({len(sizes)} combinations, single-account fraction {uniq:.2f})")
