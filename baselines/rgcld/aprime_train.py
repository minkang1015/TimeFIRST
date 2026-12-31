"""RGCLD 𝒞_R (purified) — **remove the t-token from the diffusion target** and train it only as a conditioning channel.

Follows the v3 canon (FORMAL_SPEC §3 𝒞_R): "f does not even learn T".
  - diffusion target = X-token block only (t-token excluded: 16 → 12 dims)
  - condition = GNN context embedding (64) ⊕ τ (normalized timestamp, 1) = 65 dims
  - (the old version left the t-token in the target — discarded as a concept violation, marked impure in the ledger)
Decoding note: the VAE decoder requires all 4 tokens as input → at sampling, supply the t-nearest real
token (k=1 lookup) from the training latents into the t-slot **as decoder input only** (irrelevant to
generation/training; output t is fixed to t′).

  venv/bin/python aprime_train.py --ds berka
Saves: repo/ckpt/{ds}/trans/mlp_aprime/{model.pt, tau_scaler.json}   (the purified version claims this path)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "repo")
sys.path.insert(0, os.path.join(REPO, "src"))
os.chdir(REPO)

RUN = "mlp"


def main(ds, seed, epochs):
    import torch
    from relgdiff.generation.diffusion import train_diff
    from relgdiff.generation.tabsyn.latent_utils import get_input_train

    train_z, cond_z, _, _, _ = get_input_train(f"{ds}/trans", is_cond=True, run=RUN)
    # get_input_train: latents[:,1:,:] flattened [B, cols*C]; first column token = t_offset
    C = np.load(f"ckpt/{ds}/trans/vae/{RUN}/latents.npy").shape[2]
    train_z_x = train_z[:, C:]  # drop t-token → only the X-token block is the diffusion target

    tv = pd.read_csv(f"data/original/{ds}/trans.csv")["t_offset"].to_numpy(float)
    assert len(tv) == len(train_z) == len(cond_z)
    mu, sd = float(tv.mean()), float(tv.std())
    tau = torch.tensor(((tv - mu) / sd).reshape(-1, 1)).float()
    cond_ext = torch.cat([cond_z, tau], dim=1)

    out = f"ckpt/{ds}/trans/{RUN}_aprime"
    os.makedirs(out, exist_ok=True)
    json.dump({"mu": mu, "sd": sd, "C": C, "pure": True},
              open(os.path.join(out, "tau_scaler.json"), "w"))

    train_diff(train_z_x, cond_ext, out, epochs=epochs, is_cond=True,
               model_type="mlp", device="cuda" if torch.cuda.is_available() else "cpu",
               seed=seed)
    print(f"[cr:{ds}] 𝒞_R purified training done (target {train_z_x.shape[1]} dims = X-tokens only, "
          f"condition {cond_ext.shape[1]} dims) → {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=4000)
    a = ap.parse_args()
    main(a.ds, a.seed, a.epochs)
