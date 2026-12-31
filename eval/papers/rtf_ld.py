"""RTF paper metric — RF Logistic Detection (LD), reproducing paper Eq. (5).

μRA = (1/N) Σ max(0.5, ROC-AUC) × 2 − 1   (N=3 CV folds, RandomForest discriminator)
LD  = 100 × (1 − μRA)   — closer to 100 is better (indistinguishable).
Three levels: parent / child / merged(parent⋈child) (paper Table 2).

Targets (Rossmann, RTF): PARENT 81.04±4.54 / CHILD 52.08±0.89 / MERGED 28.33±2.31
                  (SDV): 31.77±3.41 / 6.53±0.39 / 2.80±0.25

  python3 new/eval/papers/rtf_ld.py <method>   # rossmann_paper/generating/{parent,child}_{method}.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

NEW = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RAW = f"{NEW}/data/rossmann_paper/raw"
GEN = f"{NEW}/data/rossmann_paper/generating"
JOIN = "Store"


def _featurize(df):
    x = df.copy()
    for c in x.columns:
        if np.issubdtype(x[c].dtype, np.datetime64) or c == "Date":
            x[c] = pd.to_datetime(x[c], errors="coerce").astype("int64") // 10**9
        elif x[c].dtype == object:
            x[c] = pd.factorize(x[c].astype(str))[0]
    return x.fillna(-999.0).astype(float).to_numpy()


def ld_score(real, synth, seed=0, folds=3):
    cols = [c for c in real.columns if c in synth.columns]
    real, synth = real[cols], synth[cols]
    n = min(len(real), len(synth))
    real = real.sample(n, random_state=seed)
    synth = synth.sample(n, random_state=seed)
    both = pd.concat([real, synth], ignore_index=True)
    X = _featurize(both)
    y = np.r_[np.ones(n), np.zeros(n)]
    aucs = []
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=8)
        clf.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    mu = float(np.mean([max(0.5, a) * 2 - 1 for a in aucs]))
    return 100 * (1 - mu), [round(a, 4) for a in aucs]


def main(tag):
    r_store = pd.read_csv(f"{RAW}/store.csv")
    r_hist = pd.read_csv(f"{RAW}/historical.csv").drop(columns=["Id"])
    s_store = pd.read_csv(f"{GEN}/parent_{tag}.csv")
    s_hist = pd.read_csv(f"{GEN}/child_{tag}.csv")

    r_merged = r_hist.merge(r_store, on=JOIN, how="left")
    s_merged = s_hist.merge(s_store, on=JOIN, how="left")

    print(f"=== RF-LD :: rossmann_paper :: {tag} ===")
    for name, (r, s) in {
        "PARENT": (r_store.drop(columns=[JOIN]), s_store.drop(columns=[JOIN], errors="ignore")),
        "CHILD": (r_hist.drop(columns=[JOIN]), s_hist.drop(columns=[JOIN], errors="ignore")),
        "MERGED": (r_merged.drop(columns=[JOIN]), s_merged.drop(columns=[JOIN], errors="ignore")),
    }.items():
        ld, aucs = ld_score(r, s)
        print(f"  {name:7} LD={ld:6.2f}   (fold AUCs {aucs})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "base_rtf")
