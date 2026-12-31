"""RC-TGAN adapter — contract interface. Conditioning-GAN family.

Official README usage (legacy SDV 0.x Metadata API): add_table/add_relationship →
RCTGAN(metadata).fit(tables) → model.sample(). Model saved via pickle.

  venv/bin/python adapter.py train    --ds berka
  venv/bin/python adapter.py generate --ds berka --treatment base
"""
from __future__ import annotations

import argparse
import os
import pickle
import random

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
JOIN = "account_id"


def load(ds):
    acc = pd.read_csv(f"{NEW}/data/{ds}/raw/account.csv")
    tr = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv")
    return acc, tr


def _metadata(acc, tr):
    from rctgan import Metadata

    def fields_of(df, ids):
        f = {}
        for c in df.columns:
            if c in ids:
                f[c] = {"type": "id", "subtype": "integer"}
            elif c == "cat_code":
                f[c] = {"type": "categorical"}
            else:
                f[c] = {"type": "numerical", "subtype": "float"}
        return f

    meta = Metadata()
    meta.add_table(name="account", data=acc, primary_key=JOIN,
                   fields_metadata=fields_of(acc, [JOIN]))
    meta.add_table(name="trans", data=tr, primary_key="trans_id",
                   fields_metadata=fields_of(tr, ["trans_id", JOIN]))
    meta.add_relationship(parent="account", child="trans", foreign_key=JOIN)
    return meta


def train(ds, seed):
    from rctgan.relational import RCTGAN
    import torch

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    acc, tr = load(ds)
    meta = _metadata(acc, tr)
    model = RCTGAN(meta)
    model.fit({"account": acc, "trans": tr})
    os.makedirs(os.path.join(NEW, "models", ds, "rctgan"), exist_ok=True)
    with open(os.path.join(NEW, "models", ds, "rctgan", "model.pkl"), "wb") as f:
        pickle.dump(model, f)
    print(f"[rctgan:{ds}] training done → models/{ds}.pkl", flush=True)


def generate_base(ds, seed):
    import torch

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    with open(os.path.join(NEW, "models", ds, "rctgan", "model.pkl"), "rb") as f:
        model = pickle.load(f)
    out = model.sample()
    acc, trs = out["account"], out["trans"]

    child = trs.rename(columns={JOIN: "entity"}).copy()
    child["t_offset"] = pd.to_numeric(child["t_offset"], errors="coerce").clip(lower=0)
    if "cat_code" in child.columns:
        K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
        child["cat_code"] = pd.to_numeric(child["cat_code"], errors="coerce").round().clip(0, K - 1).astype(int)
    keep = ["entity", "t_offset"] + [c for c in child.columns
                                     if c not in ("entity", "t_offset", "trans_id")]
    child = child[keep].dropna(subset=["t_offset"]).reset_index(drop=True)

    gdir = f"{NEW}/data/{ds}/generating"
    child.to_csv(f"{gdir}/child_base_rctgan.csv", index=False)
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_base_rctgan.csv", index=False)
    acc.rename(columns={JOIN: "entity"}).to_csv(f"{gdir}/parent_base_rctgan.csv", index=False)
    print(f"[rctgan:{ds}:base] child={child.shape} mean_count={cnt['N'].mean():.2f} "
          f"→ {gdir}/*_base_rctgan.csv", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "generate"])
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", default="base", choices=["base"])
    ap.add_argument("--seed", type=int, default=9)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.ds, a.seed)
    else:
        generate_base(a.ds, a.seed)


if __name__ == "__main__":
    main()
