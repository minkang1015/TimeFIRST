"""RTF paper track — Rossmann (reproduces the paper's §4 relational experiment).

Paper setup: parent=store, child=historical (original columns as-is), GPT-2 (base) seq2seq.
Targets (Table 2, RF-LD): RTF PARENT 81.04±4.54 / CHILD 52.08±0.89 / MERGED 28.33±2.31.
Data caveat: the SyntheRela variant rossmann_subsampled — unlike the paper (Patki lineage) it
has no Sales column → small absolute-LD differences are possible, so judge consistency by rank
and value band relative to SDV.

  venv/bin/python paper_rossmann.py train    [--epochs 100]
  venv/bin/python paper_rossmann.py generate
Scoring: new/eval/papers/rtf_ld.py
"""
from __future__ import annotations

import argparse
import glob
import json as _json
import os
import random

import numpy as np
import pandas as pd

_orig_dumps = _json.dumps  # repo defect workaround (same as adapter.py)
_json.dumps = lambda o, *a, **k: _orig_dumps(o, *a, **{**k, "default": str})

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW = f"{NEW}/data/rossmann_paper/raw"
GEN = f"{NEW}/data/rossmann_paper/generating"
MDIR = os.path.join(HERE, "models", "rossmann_paper")
JOIN = "Store"


def load():
    store = pd.read_csv(f"{RAW}/store.csv")
    hist = pd.read_csv(f"{RAW}/historical.csv").drop(columns=["Id"])
    hist["Date"] = pd.to_datetime(hist["Date"])
    hist["StateHoliday"] = hist["StateHoliday"].astype(str)  # mixed 0/'a'/'b' → categorical
    return store, hist


def _latest(path):
    d = sorted(glob.glob(os.path.join(path, "id*")), key=os.path.getmtime)
    assert d, f"no saved model under {path}"
    return d[-1]


def train(epochs, seed, device):
    from realtabformer import REaLTabFormer
    import torch

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    store, hist = load()
    os.makedirs(MDIR, exist_ok=True)
    print(f"[rtf-paper] store={store.shape} hist={hist.shape}", flush=True)

    pm = REaLTabFormer(model_type="tabular", epochs=epochs, batch_size=8, random_state=seed,
                       checkpoints_dir=os.path.join(MDIR, "_pck"),
                       samples_save_dir=os.path.join(MDIR, "_pss"))
    pm.fit(store.drop(JOIN, axis=1), device=device, num_bootstrap=500, gen_kwargs={},
           save_full_every_epoch=0)
    pm.save(os.path.join(MDIR, "parent"))

    # output_max_length=None required (official README pattern): with the default (512), rossmann
    # sequences (~52 rows×19 tokens≈990) are all filtered out and training uses empty targets →
    # relational_max_length=3 collapse
    cm = REaLTabFormer(model_type="relational", epochs=epochs, batch_size=8, random_state=seed,  # 990-token sequence: batch 64 exhausts GPU memory
                       parent_realtabformer_path=_latest(os.path.join(MDIR, "parent")),
                       output_max_length=None,
                       checkpoints_dir=os.path.join(MDIR, "_cck"),
                       samples_save_dir=os.path.join(MDIR, "_css"))
    cm.fit(hist, in_df=store, join_on=JOIN, device=device, num_bootstrap=500, gen_kwargs={})
    cm.save(os.path.join(MDIR, "child"))
    import shutil  # checkpoints are only for early-stop recovery — unneeded after final save (several GB of disk)
    for d in ("_pck", "_cck", "_pss", "_css"):
        shutil.rmtree(os.path.join(MDIR, d), ignore_errors=True)
    print(f"[rtf-paper] saved → {MDIR} (checkpoints cleaned up)", flush=True)


def generate(seed, device, gen_batch):
    from realtabformer import REaLTabFormer
    import torch

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    store, _ = load()
    pm = REaLTabFormer.load_from_dir(_latest(os.path.join(MDIR, "parent")))
    cm = REaLTabFormer.load_from_dir(_latest(os.path.join(MDIR, "child")))

    gp = pm.sample(store.shape[0], device=device)
    synth = cm.sample(input_unique_ids=gp.index, input_df=gp, gen_batch=gen_batch, device=device)

    os.makedirs(GEN, exist_ok=True)
    gp = gp.reset_index().rename(columns={"index": JOIN})
    synth = synth.reset_index().rename(columns={"index": JOIN})
    gp.to_csv(f"{GEN}/parent_base_rtf.csv", index=False)
    synth.to_csv(f"{GEN}/child_base_rtf.csv", index=False)
    print(f"[rtf-paper] parent={gp.shape} child={synth.shape} → {GEN}/*_base_rtf.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "generate"])
    ap.add_argument("--epochs", type=int, default=1000)  # library default (= presumed paper setting)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    (train(a.epochs, a.seed, a.device) if a.cmd == "train"
     else generate(a.seed, a.device, a.gen_batch))
