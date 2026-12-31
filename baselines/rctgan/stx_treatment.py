"""RCTGAN STX arms — sreal (conditional sampling on real parent + real N) / aprime (𝒞_R form (ii): extended conditioning input).

Structure (verified against the authors' code, see setup/adapt.py for compatibility changes):
  - Child generator PC_CTGAN: fit(train_data, parent_data) — generator input = [noise ⊕ parent row]
    (parent_data is aligned per child row via foreign-key merge, relational/rctgan.py parents_input_add).
  - sample(sizes, parent_data): dupli_rows replicates each parent row by its child count, then
    generates per-row conditionally. With sizes=[1]*M, one row per slot, Parent_index=range(M) — per-slot conditioning holds natively.

sreal: training is published as-is (adapter train). Only sampling uses real parents —
  sampled={"account": real}, attach nb_occ=real N, and call the wrapper's parent_child_sample_mini
  directly (method reuse, zero changes).

aprime (𝒞_R (ii)): FORMAL_SPEC §3 — remove t from the generation target and move it to a conditioning channel.
  - training: remove trans.t_offset from metadata (→ dropped from train_data) + a parents_input_add
    subclass adds a u(t)=z-score(t) column to the parent matrix → PC_CTGAN learns only x|(parent, u(t)).
  - sampling: expand the parent transform matrix per skeleton slot + a u(t′) column, sizes=[1]*M → t≡t′ substitution.

  venv/bin/python stx_treatment.py --ds berka --treatment sreal|aprime
Output: data/{ds}/generating/child_{arm}_rctgan.csv
"""
from __future__ import annotations

import argparse
import os
import pickle
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
JOIN = "account_id"
NB_OCC = f"trans_{JOIN}_nb_occ"

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "repo"))
import adapter  # noqa: E402  (reuse load/_metadata)



sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from core.provenance import stamp_child  # noqa: E402

# Skeleton path actually read. Recording a name-guessed path would let the checker pass a
# wrong provenance, so we record it at the exact point where the file is read.
_SKEL_USED = {"path": None}


def _skeleton(ds, nmode="matched"):
    default = f"{NEW}/data/{ds}/generating/skeleton_useg{'' if nmode == 'matched' else '_n' + nmode}.csv"
    _SKEL_USED["path"] = os.environ.get("TIMEFIRST_SKELETON", default)
    sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
    # Do not floor the skeleton timestamps. This floor is fixed-20-era code; back then the builder
    # erased the time so the data was already integer days and it was harmless. Since the 07-20
    # contract restored source resolution (sparkov/coupon seconds, online_retail minutes), this floor
    # now wipes out the entire sub-day structure of the skeleton.
    # rdbdiff/reldiff were fixed in commit c5b0969 but it was not propagated to this file (found 07-21).
    sk["t_offset"] = sk["t_offset"].astype(float)
    return sk


def _collect(ds, arm, trans_df):
    child = trans_df.rename(columns={JOIN: "entity"}).copy()
    child["t_offset"] = pd.to_numeric(child["t_offset"], errors="coerce").clip(lower=0)
    if "cat_code" in child.columns:
        K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
        child["cat_code"] = pd.to_numeric(child["cat_code"], errors="coerce").round().clip(0, K - 1).astype(int)
    keep = ["entity", "t_offset"] + [c for c in child.columns
                                     if c not in ("entity", "t_offset", "trans_id")]
    child = child[keep].dropna(subset=["t_offset"]).reset_index(drop=True)
    gdir = f"{NEW}/data/{ds}/generating"
    arm = {"sreal": "native", "aprime": "skel", "aprime-ngn": "skel-gn"}.get(arm, arm)  # normalize output name
    child.to_csv(f"{gdir}/child_{arm}_rctgan.csv", index=False)
    stamp_child(f"{gdir}/child_{arm}_rctgan.csv", ds=ds, arm=arm, model="rctgan",
                skeleton=_SKEL_USED["path"], code=[__file__])
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_{arm}_rctgan.csv", index=False)
    print(f"[rctgan:{ds}:{arm}] child={child.shape} entities={child['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} → {gdir}/child_{arm}_rctgan.csv", flush=True)


def _seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ---------------------------------------------------------------- sreal
def run_sreal(ds, seed):
    """Use the published training artifact as-is; conditionally sample only the children with real parents + real N."""
    _seed_all(seed)
    mpath = os.path.join(NEW, "models", ds, "rctgan", "model.pkl")
    if not os.path.exists(mpath):
        adapter.train(ds, seed)
    with open(mpath, "rb") as f:
        model = pickle.load(f)

    acc, tr = adapter.load(ds)
    counts = tr.groupby(JOIN).size()
    sampled = {"account": acc.copy()}
    sampled["account"][NB_OCC] = acc[JOIN].map(counts).fillna(0).astype(int)

    tt = model.transform("account", sampled["account"])
    tt.columns = [f"var_{i+1}" for i in range(len(tt.columns))]
    fkf = pd.DataFrame({JOIN: sampled["account"][JOIN], "_size_": sampled["account"][NB_OCC]})
    fkf["Parent_index"] = list(fkf.index)

    model.parent_child_sample_mini("trans", sampled, tt, fkf)
    _collect(ds, "sreal", sampled["trans"])


# ---------------------------------------------------------------- 𝒞_R
from rctgan.relational import RCTGAN  # noqa: E402


class CRRCTGAN(RCTGAN):
    """𝒞_R (ii): add a u(t) column to the trans parent-conditioning matrix (t is removed from
    metadata and absent from train_data — target purity). _tau_train is set before fit.
    (module-level definition — must be picklable; loading requires importing stx_treatment.)"""
    _tau_train = None  # z-scored t, tables["trans"] row order

    def parents_input_add(self, table_name, tables, parents_trandformed=None):
        out = super().parents_input_add(table_name, tables, parents_trandformed)
        if table_name == "trans":
            assert self._tau_train is not None and len(self._tau_train) == len(out)
            out = out.copy()
            out["var_tau"] = np.asarray(self._tau_train, dtype=float)
        return out


def run_cr(ds, seed, nmode="matched", train_seed=None):
    otag = "" if nmode == "matched" else f"-n{nmode}"
    acc, tr = adapter.load(ds)
    odir = os.path.join(NEW, "models", ds, "rctgan")
    os.makedirs(odir, exist_ok=True)
    checkpoint = os.path.join(odir, "model_cr.pkl" if train_seed is None else f"model_cr_s{train_seed}.pkl")
    if train_seed is not None and os.path.isfile(checkpoint):
        with open(checkpoint, "rb") as stream:
            saved = pickle.load(stream)
        model, mu, sd = saved["model"], saved["mu"], saved["sd"]
    else:
        _seed_all(seed if train_seed is None else train_seed)
        tr_nt = tr.drop(columns=["t_offset"])
        meta = adapter._metadata(acc, tr_nt)
        assert "t_offset" not in meta.get_table_meta("trans")["fields"]
        mu, sd = float(tr["t_offset"].mean()), float(tr["t_offset"].std())
        model = CRRCTGAN(meta)
        model._tau_train = ((tr["t_offset"] - mu) / sd).to_numpy()
        model.fit({"account": acc, "trans": tr_nt})
        with open(checkpoint + ".tmp", "wb") as stream:
            pickle.dump({"model": model, "mu": mu, "sd": sd}, stream)
        os.replace(checkpoint + ".tmp", checkpoint)
        print(f"[rctgan:{ds}:aprime] 𝒞_R training done (u(t)=zscore, μ={mu:.1f} σ={sd:.1f})", flush=True)

    # --- sampling: per skeleton slot [parent transform ⊕ u(t′)], sizes=[1]*M → t≡t′ ---
    if train_seed is not None:
        _seed_all(seed)
    sk = _skeleton(ds, nmode)
    acc_pos = {a: i for i, a in enumerate(acc[JOIN])}
    slot_parent = sk[JOIN].map(acc_pos).to_numpy()
    tprime = sk["t_offset"].to_numpy(float)

    sampled = {"account": acc.copy()}
    tt = model.transform("account", acc)
    tt.columns = [f"var_{i+1}" for i in range(len(tt.columns))]
    tt_slots = tt.iloc[slot_parent].reset_index(drop=True)
    tt_slots["var_tau"] = (tprime - mu) / sd

    fkf = pd.DataFrame({JOIN: acc[JOIN].iloc[slot_parent].to_numpy(),
                        "_size_": 1})
    fkf["Parent_index"] = list(fkf.index)

    model.parent_child_sample_mini("trans", sampled, tt_slots, fkf)
    trans = sampled["trans"]
    assert len(trans) == len(sk), f"slot-count mismatch: {len(trans)} vs {len(sk)}"
    trans["t_offset"] = tprime  # C1: t ≡ t′ (t is not a generation target — exact substitution)
    _collect(ds, "aprime" + otag, trans)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", required=True, choices=["sreal", "aprime"])
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--train-seed", type=int)
    ap.add_argument("--nmode", default="matched", choices=["matched", "free", "gn"])
    a = ap.parse_args()
    if a.treatment == "sreal":
        run_sreal(a.ds, a.seed)
    else:
        run_cr(a.ds, a.seed, a.nmode, train_seed=a.train_seed)
