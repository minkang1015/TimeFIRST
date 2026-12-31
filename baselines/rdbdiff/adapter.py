"""RDBDiff (rdb-diffusion/GRDM) adapter — contract interface. Family B.

The repo and venv are symlinks (torch 2.5.1+cu121).
Input format is identical to ClavaDDPM → reuse export from ../clavaddpm/adapter.py.
Hyperparameters matching the published reference run (steps 20000).

  venv/bin/python adapter.py train    --ds berka [--steps 20000]
  venv/bin/python adapter.py generate --ds berka --treatment base
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.join(HERE, "repo")
JOIN = "account_id"
EXP = "newbase"  # separate workspace name

sys.path.insert(0, os.path.join(HERE, "..", "clavaddpm"))
import adapter as clava  # noqa: E402  (reuse export — same input format)


def train(ds, steps, seed):
    workdir = os.path.join(HERE, "work", ds)
    os.makedirs(workdir, exist_ok=True)
    clava.export(ds, workdir)  # input/ + adapter_meta.json (same format)
    idir = os.path.abspath(os.path.join(workdir, "input"))
    config = {  # same as the reference run
        "data": {"dataset_name": ds, "data_path": idir, "dimension_tables": []},
        "model": {"gnn_aggr": "sum", "d_layers": [512, 1024, 1024, 512], "dropout": 0.0, "dim_t": 128},
        "diffusion": {"num_timesteps": 1000, "gaussian_loss_type": "mse", "scheduler": "cosine"},
        "trainer": {"lr": 6e-4, "weight_decay": 1e-5, "steps": steps},
        "sampler": {"sample_batch_size": 20000, "size_multiplier": 1.0},
    }
    cfg = os.path.join(workdir, "rdbdiff_config.json")
    json.dump(config, open(cfg, "w"), indent=2)
    env = dict(os.environ, WANDB_DISABLED="true", WANDB_MODE="disabled")
    print(f"[rdbdiff:{ds}] main.py starting (GPU, steps={steps})", flush=True)
    r = subprocess.run([sys.executable, "main.py", os.path.abspath(cfg),
                        "--exp_name", EXP, "--seed", str(seed)], cwd=REPO, env=env)
    assert r.returncode == 0, f"rdbdiff main.py failed (exit {r.returncode})"
    print(f"[rdbdiff:{ds}] done → repo/rdbdiff_workspace/{ds}/{EXP}/seed_{seed}", flush=True)


def generate_base(ds, seed):
    ws = os.path.join(REPO, "rdbdiff_workspace", ds, EXP, f"seed_{seed}")
    hits = (glob.glob(os.path.join(ws, "**", "trans*synthet*.csv"), recursive=True)
            or glob.glob(os.path.join(ws, "**", "synthetic_database", "trans*.csv"), recursive=True))
    assert hits, f"no synthetic trans: {ws}"
    syn = pd.read_csv(sorted(hits)[0])

    child = pd.DataFrame()
    child["entity"] = syn[JOIN].astype(int)
    child["t_offset"] = pd.to_numeric(syn["t_offset"], errors="coerce").clip(lower=0)
    real_cols = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", nrows=1).columns
    for c in real_cols:
        if c in ("trans_id", JOIN, "t_offset", "cat_code"):
            continue
        child[c] = pd.to_numeric(syn[c], errors="coerce")
    if "cat_code" in syn:
        K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
        child["cat_code"] = syn["cat_code"].round().clip(0, K - 1).astype(int)
    child = child.dropna(subset=["t_offset"]).reset_index(drop=True)

    gdir = f"{NEW}/data/{ds}/generating"
    child.to_csv(f"{gdir}/child_base_rdbdiff.csv", index=False)
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_base_rdbdiff.csv", index=False)
    ahits = glob.glob(os.path.join(os.path.dirname(sorted(hits)[0]), "account*synthet*.csv")) \
        or glob.glob(os.path.join(ws, "**", "account*synthet*.csv"), recursive=True)
    if ahits:
        meta = json.load(open(os.path.join(HERE, "work", ds, "adapter_meta.json")))
        rev = {v: k for k, v in meta["parent_safe"].items()}
        acc = pd.read_csv(sorted(ahits)[0]).rename(columns=rev).rename(columns={JOIN: "entity"})
        acc.to_csv(f"{gdir}/parent_base_rdbdiff.csv", index=False)
    print(f"[rdbdiff:{ds}:base] child={child.shape} mean_count={cnt['N'].mean():.2f} "
          f"→ {gdir}/*_base_rdbdiff.csv", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "generate"])
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", default="base", choices=["base"])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.ds, a.steps, a.seed)
    else:
        generate_base(a.ds, a.seed)


if __name__ == "__main__":
    main()
