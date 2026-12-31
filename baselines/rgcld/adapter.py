"""RGCLD adapter — contract interface. Family A (latent diffusion + GNN).

Official pipeline as-is: preprocess_data.py → train.py → sample.py (repo default hyperparameters).
Data registration: repo/data/original/{ds}/{account.csv,trans.csv,metadata.json(SDV MultiTable)}.
Output: repo/data/synthetic/{ds}/RGCLD/**/trans.csv → contract conversion.

  venv/bin/python adapter.py train    --ds berka
  venv/bin/python adapter.py generate --ds berka --treatment base
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.join(HERE, "repo")
JOIN = "account_id"


def _register(ds):
    """our raw → repo/data/original/{ds}/ (CSV + SDV MultiTableMetadata json)."""
    from sdv.metadata import MultiTableMetadata

    odir = os.path.join(REPO, "data", "original", ds)
    os.makedirs(odir, exist_ok=True)
    acc = pd.read_csv(f"{NEW}/data/{ds}/raw/account.csv")
    tr = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv")
    # online_retail workaround: the single-column (Country, integer code as float) table hits their
    # preprocessing's untested path (treated as numeric + internal binning → embedding index overflow)
    # → register it as a string category to route through their verified categorical path
    # (information preserved: code → "c<code>")
    if ds in ("online_retail", "online_retail_free"):
        acc["Country"] = "c" + acc["Country"].astype(int).astype(str)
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
    # detect misclassifies feature columns containing '_id' (district_id_attr etc.) as id → fix to numerical
    keys = {"account": {JOIN}, "trans": {"trans_id", JOIN}}
    md_now = meta.to_dict()
    for tname, tmeta in md_now["tables"].items():
        for cname, cmeta in tmeta["columns"].items():
            if cmeta.get("sdtype") == "id" and cname not in keys[tname]:
                meta.update_column(table_name=tname, column_name=cname, sdtype="numerical")
    rels = {(r["parent_table_name"], r["child_table_name"]) for r in meta.to_dict().get("relationships", [])}
    if ("account", "trans") not in rels:
        meta.add_relationship(parent_table_name="account", child_table_name="trans",
                              parent_primary_key=JOIN, child_foreign_key=JOIN)
    mpath = os.path.join(odir, "metadata.json")
    if os.path.exists(mpath):
        os.remove(mpath)
    meta.save_to_json(mpath)

    # RGCLD preprocessing requires a computer_representation key on numerical columns (avoid KeyError)
    import json
    md = json.load(open(mpath))
    for t in md.get("tables", {}).values():
        for col in t.get("columns", {}).values():
            if col.get("sdtype") == "numerical":
                col.setdefault("computer_representation", "Float")
    json.dump(md, open(mpath, "w"), indent=2)
    print(f"[rgcld:{ds}] data registered → {odir}", flush=True)


def _run(script, ds, extra=()):
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"),
               WANDB_DISABLED="true", WANDB_MODE="disabled")
    cmd = [sys.executable, os.path.join("src", "scripts", script), "--dataset-name", ds, *extra]
    print(f"[rgcld] $ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=REPO, env=env)
    assert r.returncode == 0, f"{script} failed (exit {r.returncode})"


def train(ds, seed):
    _register(ds)
    _run("preprocess_data.py", ds)
    _run("train.py", ds, ("--seed", str(seed)))
    print(f"[rgcld:{ds}] training done (ckpt → repo/ckpt/{ds})", flush=True)


def generate_base(ds, seed):
    sdir = os.path.join(REPO, "data", "synthetic", ds)
    shutil.rmtree(sdir, ignore_errors=True)
    _run("sample.py", ds, ("--seed", str(seed)))
    hits = glob.glob(os.path.join(sdir, "RGCLD", "**", "trans.csv"), recursive=True)
    assert hits, f"no synthetic trans: {sdir}"
    syn = pd.read_csv(sorted(hits)[0])

    child = syn.rename(columns={JOIN: "entity"}).copy()
    child["entity"] = pd.factorize(child["entity"])[0]  # id may be a string, so integerize
    child["t_offset"] = pd.to_numeric(child["t_offset"], errors="coerce").clip(lower=0)
    if "cat_code" in child.columns:
        K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
        child["cat_code"] = pd.to_numeric(child["cat_code"], errors="coerce").round().clip(0, K - 1).astype(int)
    keep = ["entity", "t_offset"] + [c for c in child.columns
                                     if c not in ("entity", "t_offset", "trans_id")]
    child = child[keep].dropna(subset=["t_offset"]).reset_index(drop=True)

    gdir = f"{NEW}/data/{ds}/generating"
    child.to_csv(f"{gdir}/child_base_rgcld.csv", index=False)
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_base_rgcld.csv", index=False)
    ahits = glob.glob(os.path.join(sdir, "RGCLD", "**", "account.csv"), recursive=True)
    if ahits:
        pd.read_csv(sorted(ahits)[0]).rename(columns={JOIN: "entity"}).to_csv(
            f"{gdir}/parent_base_rgcld.csv", index=False)
    print(f"[rgcld:{ds}:base] child={child.shape} mean_count={cnt['N'].mean():.2f} "
          f"→ {gdir}/*_base_rgcld.csv", flush=True)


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
