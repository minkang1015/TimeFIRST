"""RelDiff adapter — contract interface. Family B (joint graph diffusion + SBM structure).

Official pipeline as-is: preprocess_data.py → train_joint_diffusion.py → sample_joint_diffusion.py
(repo default hyperparameters, --no-wandb). Data is registered in the syntherela layout
repo/data/original/{ds}/{account.csv,trans.csv,metadata.json}.
Output: repo/data/synthetic/{ds}/**/trans.csv → contract conversion.

  venv/bin/python adapter.py train    --ds berka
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


def _register(ds):
    from sdv.metadata import MultiTableMetadata

    odir = os.path.join(REPO, "data", "original", ds)
    os.makedirs(odir, exist_ok=True)
    acc = pd.read_csv(f"{NEW}/data/{ds}/raw/account.csv")
    tr = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv")
    acc.to_csv(os.path.join(odir, "account.csv"), index=False)
    tr.to_csv(os.path.join(odir, "trans.csv"), index=False)

    meta = MultiTableMetadata()
    meta.detect_from_dataframes({"account": acc, "trans": tr})
    meta.update_column(table_name="account", column_name=JOIN, sdtype="id")
    meta.update_column(table_name="trans", column_name="trans_id", sdtype="id")
    meta.update_column(table_name="trans", column_name=JOIN, sdtype="id")
    meta.update_column(table_name="trans", column_name="t_offset", sdtype="numerical")
    if "cat_code" in tr.columns:
        meta.update_column(table_name="trans", column_name="cat_code", sdtype="categorical")
    meta.set_primary_key(table_name="account", column_name=JOIN)
    meta.set_primary_key(table_name="trans", column_name="trans_id")
    # Fix detect's misclassifications: ① feature columns containing '_id' (district_id_attr etc.)
    # detected as id → numerical ② semantic sdtypes (administrative_unit etc. — sparkov 'state')
    # are not consumed by RelDiff preprocessing, so the column silently drops → force to a standard type
    keys = {"account": {JOIN}, "trans": {"trans_id", JOIN}}
    std = {"numerical", "categorical", "boolean", "datetime", "id"}
    md_now = meta.to_dict()
    dfs = {"account": acc, "trans": tr}
    for tname, tmeta in md_now["tables"].items():
        for cname, cmeta in tmeta["columns"].items():
            if cname in keys[tname]:
                continue
            sd = cmeta.get("sdtype")
            if sd == "id" or sd not in std:
                is_num = pd.api.types.is_numeric_dtype(dfs[tname][cname])
                meta.update_column(table_name=tname, column_name=cname,
                                   sdtype="numerical" if is_num else "categorical")
    rels = {(r["parent_table_name"], r["child_table_name"]) for r in meta.to_dict().get("relationships", [])}
    if ("account", "trans") not in rels:
        meta.add_relationship(parent_table_name="account", child_table_name="trans",
                              parent_primary_key=JOIN, child_foreign_key=JOIN)
    mpath = os.path.join(odir, "metadata.json")
    if os.path.exists(mpath):
        os.remove(mpath)
    meta.save_to_json(mpath)
    md = json.load(open(mpath))
    for t in md.get("tables", {}).values():
        for col in t.get("columns", {}).values():
            if col.get("sdtype") == "numerical":
                col.setdefault("computer_representation", "Float")
    json.dump(md, open(mpath, "w"), indent=2)
    print(f"[reldiff:{ds}] data registered → {odir}", flush=True)


def _run(script, args):
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"),
               WANDB_DISABLED="true", WANDB_MODE="disabled")
    cmd = [sys.executable, os.path.join("src", "scripts", script), *args]
    print(f"[reldiff] $ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=REPO, env=env)
    assert r.returncode == 0, f"{script} failed (exit {r.returncode})"


def train(ds, seed):
    _register(ds)
    dc = os.path.join(HERE, "dataset_config.toml")  # repo defect: if unset, Path(None) raises TypeError
    cfg = os.path.join(HERE, "reldiff_config.toml") if os.path.exists(os.path.join(HERE, "reldiff_config.toml")) \
        else os.path.join(HERE, "reldiff_config_headless.toml")
    # headless config: check_val_every=20000 — avoids the periodic eval's plotly/kaleido render (needs Chrome).
    # All other hyperparameters are the repo defaults.
    _run("preprocess_data.py", ("--dataset_name", ds))
    _run("train_joint_diffusion.py", (ds, "--no-wandb", "--dataset-config-path", dc,
                                      "--config-path", cfg))
    print(f"[reldiff:{ds}] training done", flush=True)


def generate_base(ds, seed):
    import shutil
    sdir = os.path.join(REPO, "data", "synthetic", ds)
    shutil.rmtree(sdir, ignore_errors=True)
    _run("sample_joint_diffusion.py",
         (ds, "--dataset-config-path", os.path.join(HERE, "dataset_config.toml")))
    hits = glob.glob(os.path.join(sdir, "**", "trans.csv"), recursive=True)
    assert hits, f"no synthetic trans: {sdir}"
    syn = pd.read_csv(sorted(hits)[0])

    child = syn.rename(columns={JOIN: "entity"}).copy()
    child["entity"] = pd.factorize(child["entity"])[0]
    child["t_offset"] = pd.to_numeric(child["t_offset"], errors="coerce").clip(lower=0)
    if "cat_code" in child.columns:
        K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
        child["cat_code"] = pd.to_numeric(child["cat_code"], errors="coerce").round().clip(0, K - 1).astype(int)
    keep = ["entity", "t_offset"] + [c for c in child.columns
                                     if c not in ("entity", "t_offset", "trans_id")]
    child = child[keep].dropna(subset=["t_offset"]).reset_index(drop=True)

    gdir = f"{NEW}/data/{ds}/generating"
    child.to_csv(f"{gdir}/child_base_reldiff.csv", index=False)
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_base_reldiff.csv", index=False)
    ahits = glob.glob(os.path.join(sdir, "**", "account.csv"), recursive=True)
    if ahits:
        pd.read_csv(sorted(ahits)[0]).rename(columns={JOIN: "entity"}).to_csv(
            f"{gdir}/parent_base_reldiff.csv", index=False)
    print(f"[reldiff:{ds}:base] child={child.shape} mean_count={cnt['N'].mean():.2f} "
          f"→ {gdir}/*_base_reldiff.csv", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "generate"])
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", default="base", choices=["base"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.ds, a.seed)
    else:
        generate_base(a.ds, a.seed)


if __name__ == "__main__":
    main()
