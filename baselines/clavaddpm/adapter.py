"""ClavaDDPM adapter — contract interface.

The repo and venv are symlinks (external/{ClavaDDPM, venvs/clavaddpm}),
config matches the published reference run (diffusion 20000 iters, classifier 5000, clusters 20).

Structure (this file runs in the clavaddpm venv):
  train    : raw → input conversion (export) + run complex_pipeline (clustering + training + sampling in one)
  generate : workspace outputs → generating/{child,parent,counts}_base_clavaddpm.csv (collect)

Note: ClavaDDPM mistakes any column containing the '_id' substring for a key and drops it
(pipeline_utils.py) → so replace '_id' with '_feat' in parent feature column names and record it in meta.

  venv/bin/python adapter.py train    --ds berka
  venv/bin/python adapter.py generate --ds berka --treatment base
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.join(HERE, "repo")
JOIN = "account_id"


def _domain(df, id_cols, discrete_cols):
    dom = {}
    for c in df.columns:
        if c in id_cols:
            continue
        if c in discrete_cols:
            dom[c] = {"type": "discrete", "size": int(df[c].nunique())}
        else:
            dom[c] = {"type": "continuous", "size": int(max(df[c].nunique(), 2))}
    return dom


def export(ds, workdir):
    acc = pd.read_csv(f"{NEW}/data/{ds}/raw/account.csv")
    trans = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv")

    # parent feature: remove the '_id' substring (avoid key mis-detection), register all as continuous
    feat = [c for c in acc.columns if c != JOIN]
    safe = {c: (c.replace("_id", "_feat") if "_id" in c else c) for c in feat}
    account = acc.rename(columns=safe).copy()
    for c in safe.values():
        account[c] = pd.to_numeric(account[c], errors="coerce").astype(float)
    assert not account.isna().any().any(), "NaN in parent — check raw encoding"

    has_cat = "cat_code" in trans.columns
    idir = os.path.join(workdir, "input")
    os.makedirs(idir, exist_ok=True)
    account.to_csv(os.path.join(idir, "account.csv"), index=False)
    trans.to_csv(os.path.join(idir, "trans.csv"), index=False)
    json.dump(_domain(account, [JOIN], []), open(os.path.join(idir, "account_domain.json"), "w"))
    json.dump(_domain(trans, ["trans_id", JOIN], ["cat_code"] if has_cat else []),
              open(os.path.join(idir, "trans_domain.json"), "w"))
    json.dump({"relation_order": [[None, "account"], ["account", "trans"]],
               "tables": {"account": {"children": ["trans"], "parents": []},
                          "trans": {"children": [], "parents": ["account"]}}},
              open(os.path.join(idir, "dataset_meta.json"), "w"))

    config = {  # hyperparameters matching the published reference run
        "general": {"data_dir": os.path.abspath(idir), "exp_name": f"{ds}_clava",
                    "workspace_dir": os.path.abspath(os.path.join(workdir, "workspace")),
                    "sample_prefix": "", "test_data_dir": None},
        "clustering": {"parent_scale": 1.0, "num_clusters": 20, "clustering_method": "both"},
        "diffusion": {"d_layers": [512, 1024, 1024, 512], "dropout": 0.0, "num_timesteps": 1000,
                      "model_type": "mlp", "iterations": 20000, "batch_size": 4096,
                      "lr": 6e-4, "gaussian_loss_type": "mse", "weight_decay": 1e-5,
                      "scheduler": "cosine"},
        "classifier": {"d_layers": [128, 256, 512, 256, 128], "lr": 1e-4, "dim_t": 128,
                       "batch_size": 4096, "iterations": 5000},
        "sampling": {"batch_size": 20000, "classifier_scale": 1.0},
        "matching": {"num_matching_clusters": 1, "matching_batch_size": 1000,
                     "unique_matching": True, "no_matching": False},
    }
    json.dump(config, open(os.path.join(workdir, "config.json"), "w"), indent=2)
    json.dump({"parent_safe": safe, "has_cat": has_cat},
              open(os.path.join(workdir, "adapter_meta.json"), "w"))
    print(f"[clava:{ds}] export account={account.shape} trans={trans.shape} → {idir}", flush=True)


def train(ds, seed=9):
    workdir = os.path.join(HERE, "work", ds)
    os.makedirs(workdir, exist_ok=True)
    export(ds, workdir)
    cfg = os.path.abspath(os.path.join(workdir, "config.json"))
    print(f"[clava:{ds}] complex_pipeline starting (GPU)", flush=True)
    launch = """
import random
import runpy
import sys
import numpy as np
import torch

seed = int(sys.argv.pop(1))
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
runpy.run_path("complex_pipeline.py", run_name="__main__")
"""
    r = subprocess.run([sys.executable, "-c", launch, str(seed), "--config_path", cfg], cwd=REPO)
    assert r.returncode == 0, f"complex_pipeline failed (exit {r.returncode})"
    print(f"[clava:{ds}] pipeline done → {workdir}/workspace", flush=True)


def generate_base(ds):
    workdir = os.path.join(HERE, "work", ds)
    meta = json.load(open(os.path.join(workdir, "adapter_meta.json")))
    syn = pd.read_csv(os.path.join(workdir, "workspace", "trans", "_final", "trans_synthetic.csv"))

    child = pd.DataFrame()
    child["entity"] = syn[JOIN].astype(int)
    child["t_offset"] = pd.to_numeric(syn["t_offset"], errors="coerce").clip(lower=0)
    real_cols = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", nrows=1).columns
    for c in real_cols:
        if c in ("trans_id", JOIN, "t_offset", "cat_code"):
            continue
        child[c] = pd.to_numeric(syn[c], errors="coerce")
    if meta["has_cat"]:
        K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
        child["cat_code"] = syn["cat_code"].round().clip(0, K - 1).astype(int)
    child = child.dropna(subset=["t_offset"]).reset_index(drop=True)

    gdir = f"{NEW}/data/{ds}/generating"
    child.to_csv(f"{gdir}/child_base_clavaddpm.csv", index=False)
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_base_clavaddpm.csv", index=False)

    acc_path = os.path.join(workdir, "workspace", "account", "_final", "account_synthetic.csv")
    if os.path.exists(acc_path):
        acc = pd.read_csv(acc_path)
        rev = {v: k for k, v in meta["parent_safe"].items()}
        acc = acc.rename(columns=rev).rename(columns={JOIN: "entity"})
        acc.to_csv(f"{gdir}/parent_base_clavaddpm.csv", index=False)
    print(f"[clava:{ds}:base] child={child.shape} mean_count={cnt['N'].mean():.2f} "
          f"→ {gdir}/*_base_clavaddpm.csv", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "generate"])
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", default="base", choices=["base", "sreal", "useg", "aprime"])
    ap.add_argument("--epochs", type=int, default=0)  # for contract compatibility (ClavaDDPM uses config iterations)
    ap.add_argument("--seed", type=int, default=9)
    a = ap.parse_args()
    if a.cmd == "train":
        if a.treatment == "aprime":  # A′ conditional retraining (prerequisite: cluster_ckpt from base train)
            import aprime_train
            aprime_train.main(a.ds, a.seed)
        else:
            train(a.ds, a.seed)
    elif a.treatment == "base":
        generate_base(a.ds)
    else:  # sreal / useg / aprime — STX arms (stx_treatment.py, same venv)
        import stx_treatment
        stx_treatment.run(a.ds, a.treatment, a.seed)


if __name__ == "__main__":
    main()
