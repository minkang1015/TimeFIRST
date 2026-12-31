"""Membership inference (MIA) privacy experiment.

The generator was retrained on the member subset (data/{ds}/raw). Entities in
data/{ds}/holdout are non-members. We test whether an attacker, given only the
synthetic child table, can tell members from non-members. Child columns only (ids dropped).

Metrics, per (dataset, model, arm), comparing base (arm=model) vs +TimeFIRST (arm=skel):
  auc_ent : entity-level distance MIA. Per entity, score = -mean distance from its child rows to
            the nearest synthetic child row. AUC separating members from non-members. 0.5 = no
            membership signal; higher = more leakage.
  auc_row : the same at row level.
  dcr_of  : SDMetrics DCROverfittingProtection (train=members, validation=non-members). Higher is
            safer; a value near the ideal means the synthetic is not closer to members than to
            non-members.

The comparison applies to this distance-based attack and does not provide a privacy guarantee.

  python -m eval.expanded_diagnostics   # all paper runs
"""
import glob
import inspect
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from score import val_of  # noqa: E402  (num, cat) value columns, suffix-aware


def _feats(df, num, cat, scaler, cats):
    X = scaler.transform(df[["t_offset"] + num].to_numpy(float))
    if cat:
        c = df[cat[0]].astype(str).to_numpy()
        oh = np.zeros((len(df), len(cats)), float)
        idx = {v: i for i, v in enumerate(cats)}
        for i, v in enumerate(c):
            if v in idx:
                oh[i, idx[v]] = 1.0
        X = np.hstack([X, oh])
    return X


def _nn_dist(real, synX, num, cat, scaler, cats):
    Xr = _feats(real, num, cat, scaler, cats)
    d, _ = NearestNeighbors(n_neighbors=1).fit(synX).kneighbors(Xr)
    return d[:, 0]


REF_CAP = 12000   # synthetic reference rows for the NN attack
Q_CAP = 20000     # real query rows per class
DCR_SUB = 2000    # DCROverfittingProtection is pairwise, so subsample hard


def _sub(df, cap, rng):
    return df.sample(cap, random_state=rng) if len(df) > cap else df


def run(ds, model, arm, seed=1, synthetic_path=None):
    num, cat = val_of(ds)
    rng = np.random.RandomState(0)
    mem = pd.read_csv(f"{D}/data/{ds}/raw/trans.csv")
    hold = pd.read_csv(f"{D}/data/{ds}/holdout/trans.csv")
    if synthetic_path is None:
        paths = sorted(glob.glob(f"{D}/data/{ds}/generating/{model}_{arm}_s{seed}.csv"))
        if not paths:
            return None
        synthetic_path = paths[0]
    syn = pd.read_csv(synthetic_path).rename(columns={"entity": "account_id"})

    scaler = StandardScaler().fit(mem[["t_offset"] + num].to_numpy(float))
    cats = sorted(mem[cat[0]].astype(str).unique()) if cat else []
    synX = _feats(_sub(syn, REF_CAP, rng), num, cat, scaler, cats)
    mem_q, hold_q = _sub(mem, Q_CAP, rng), _sub(hold, Q_CAP, rng)

    dm = _nn_dist(mem_q, synX, num, cat, scaler, cats)
    dh = _nn_dist(hold_q, synX, num, cat, scaler, cats)
    # row-level AUC (member row closer to synthetic -> predicted member)
    y_row = np.r_[np.ones(len(dm)), np.zeros(len(dh))]
    auc_row = roc_auc_score(y_row, -np.r_[dm, dh])
    # entity-level AUC (mean distance per entity)
    em = pd.Series(dm, index=mem_q["account_id"].to_numpy()).groupby(level=0).mean()
    eh = pd.Series(dh, index=hold_q["account_id"].to_numpy()).groupby(level=0).mean()
    y_ent = np.r_[np.ones(len(em)), np.zeros(len(eh))]
    auc_ent = roc_auc_score(y_ent, -np.r_[em.to_numpy(), eh.to_numpy()])

    dcr_of = _dcr_overfit(ds, mem, hold, syn, num, cat)
    return dict(auc_ent=float(auc_ent), auc_row=float(auc_row), dcr_of=dcr_of,
                n_mem=len(em), n_hold=len(eh), n_syn=len(syn))


def _dcr_overfit(ds, mem, hold, syn, num, cat):
    try:
        from sdmetrics.single_table import DCROverfittingProtection
    except Exception:
        return float("nan")
    cols = ["t_offset"] + num + cat
    md = {"columns": {**{c: {"sdtype": "numerical"} for c in ["t_offset"] + num},
                      **{c: {"sdtype": "categorical"} for c in cat}}}
    options = {}
    if "table_name" in inspect.signature(DCROverfittingProtection.compute).parameters:
        md = {"tables": {"trans": md}}
        options["table_name"] = "trans"
    rng = np.random.RandomState(0)
    mem, syn, hold = (_sub(frame[cols], DCR_SUB, rng) for frame in (mem, syn, hold))
    return float(DCROverfittingProtection.compute(mem, syn, hold, md, **options))


def main(seeds=(1, 2, 3)):
    import json
    store = {}
    print(f"{'dataset':13} {'model':12} {'arm':6} {'auc_ent':>13} {'auc_row':>13} {'dcr_of':>13}  (mean+/-std over {len(seeds)} seeds)")
    for ds in ["berka_mia", "coupon_mia", "online_retail_mia", "sparkov_mia"]:
        for model in ["tabularargn", "clavaddpm"]:
            for arm in ["model", "skel"]:
                rs = [run(ds, model, arm, seed=s) for s in seeds]
                rs = [r for r in rs if r is not None]
                if not rs:
                    print(f"{ds:13} {model:12} {arm:6}   (no synthetic files)")
                    continue
                agg = {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0)
                       for k in ("auc_ent", "auc_row", "dcr_of")}
                store[f"{ds}|{model}|{arm}"] = {"n": len(rs), **agg}
                print(f"{ds:13} {model:12} {arm:6} "
                      f"{agg['auc_ent'][0]:6.3f}+/-{agg['auc_ent'][1]:.3f} "
                      f"{agg['auc_row'][0]:6.3f}+/-{agg['auc_row'][1]:.3f} "
                      f"{agg['dcr_of'][0]:6.3f}+/-{agg['dcr_of'][1]:.3f}", flush=True)
    json.dump(store, open(f"{HERE}/mia_values.json", "w"), indent=1)
    print("saved eval/mia_values.json")


if __name__ == "__main__":
    main()
