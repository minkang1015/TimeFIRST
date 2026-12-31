"""RDBDiff(GRDM) STX arms — sreal / aprime (𝒞_R). Canonical FORMAL_SPEC v3.

sreal: **repo unmodified** — works with their native features alone:
  dimension_tables=["account"] (account nodes are not denoised, keeping real features)
  + --fixed_structure (real graph = S=real, N=N′)  → main.py subprocess as-is.

aprime (𝒞_R, observed-masking parameterization): the t column of the trans node feature (column 0;
sort_columns guarantees [id, t_offset, num.., cat] order)
  training: no forward noise + excluded from the loss (relational_gaussian_loss, masked at 2 points)
  sampling: kept fixed at τ(t′) (initialization + every step)
τ = their cached QuantileTransformer (column-independent). t≡t′ exactly. dimension_tables=["account"].

  venv/bin/python stx_treatment.py --ds berka --treatment sreal|aprime
Output: data/{ds}/generating/{child,counts}_{arm}_rdbdiff.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.join(HERE, "repo")
JOIN = "account_id"
STEPS = 20000  # same as the adapter reference run



sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from core.provenance import stamp_child  # noqa: E402

# Skeleton path actually read. Recording a name-guessed path would let the checker pass a
# wrong provenance, so we record it at the exact point where the file is read.
_SKEL_USED = {"path": None}


def _ensure_input(ds, workdir=None):
    """Reuse the clavaddpm export (same input format) — keep it if it already exists."""
    if workdir is None:
        workdir = os.path.join(HERE, "work", ds)
    if not os.path.exists(os.path.join(workdir, "input", "trans.csv")):
        sys.path.insert(0, os.path.join(HERE, "..", "clavaddpm"))
        import adapter as clava
        os.makedirs(workdir, exist_ok=True)
        clava.export(ds, workdir)
    return os.path.abspath(os.path.join(workdir, "input"))


def _config(ds, idir):
    return {
        "data": {"dataset_name": ds, "data_path": idir,
                 "dimension_tables": ["account"]},  # S=real: account not denoised (observed)
        "model": {"gnn_aggr": "sum", "d_layers": [512, 1024, 1024, 512],
                  "dropout": 0.0, "dim_t": 128},
        "diffusion": {"num_timesteps": 1000, "gaussian_loss_type": "mse",
                      "scheduler": "cosine"},
        "trainer": {"lr": 6e-4, "weight_decay": 1e-5, "steps": STEPS},
        "sampler": {"sample_batch_size": 20000, "size_multiplier": 1.0},
    }


def _collect(ds, arm, trans_df, tprime=None):
    child = pd.DataFrame()
    child["entity"] = trans_df[JOIN].astype(int).to_numpy()
    child["t_offset"] = (tprime if tprime is not None
                         else pd.to_numeric(trans_df["t_offset"], errors="coerce").clip(lower=0).to_numpy())
    for c in trans_df.columns:
        if c in ("trans_id", JOIN, "t_offset"):
            continue
        if c == "cat_code":
            K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
            child[c] = pd.to_numeric(trans_df[c], errors="coerce").round().clip(0, K - 1).astype(int)
        else:
            child[c] = pd.to_numeric(trans_df[c], errors="coerce")
    child = child.dropna().reset_index(drop=True)
    gdir = f"{NEW}/data/{ds}/generating"
    arm = {"sreal": "native", "aprime": "skel", "aprime-ngn": "skel-gn"}.get(arm, arm)  # normalize output name
    child.to_csv(f"{gdir}/child_{arm}_rdbdiff.csv", index=False)
    stamp_child(f"{gdir}/child_{arm}_rdbdiff.csv", ds=ds, arm=arm, model="rdbdiff",
                skeleton=_SKEL_USED["path"], code=[__file__])
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_{arm}_rdbdiff.csv", index=False)
    print(f"[rdbdiff:{ds}:{arm}] child={child.shape} entities={child['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} → {gdir}/child_{arm}_rdbdiff.csv", flush=True)


def run_sreal(ds, seed, train_seed=None):
    """published main.py as-is (dimension_tables=account + fixed_structure)."""
    workdir = os.path.join(HERE, "work" if train_seed is None else "work/expanded", ds)
    idir = _ensure_input(ds, workdir)
    cfg = os.path.join(workdir, "rdbdiff_sreal_config.json")
    json.dump(_config(ds, idir), open(cfg, "w"), indent=2)
    env = dict(os.environ, WANDB_DISABLED="true", WANDB_MODE="disabled")
    checkpoint_seed = seed if train_seed is None else train_seed
    if train_seed is not None:
        env["TIMEFIRST_RDBDIFF_SAMPLE_SEED"] = str(seed)
    report_args = ["--skip_eval"] if train_seed is not None else []
    r = subprocess.run([sys.executable, "main.py", os.path.abspath(cfg),
                        "--exp_name", "sreal_dim", "--seed", str(checkpoint_seed),
                        "--fixed_structure", "--no_wandb", *report_args], cwd=REPO, env=env)
    assert r.returncode == 0, f"main.py failed (exit {r.returncode})"
    sample_dir = "synthetic_data_real_structure"
    if train_seed is not None:
        sample_dir += f"_s{seed}"
    ws = os.path.join(REPO, "rdbdiff_workspace", ds, "sreal_dim", f"seed_{checkpoint_seed}",
                      sample_dir, "synthetic_database")
    hits = glob.glob(os.path.join(ws, "trans*synthetic*.csv")) or \
        glob.glob(os.path.join(ws, "trans*.csv"))
    assert hits, f"no synthetic trans: {ws}"
    _collect(ds, "sreal", pd.read_csv(sorted(hits)[0]))


def _make_ngn_input(ds, idir):
    """gn input directory: replace trans with gn skeleton rows (value columns are median placeholders — overwritten during sampling).

    Supplies the Ñ-graph for pathway C (structure input): their code builds the graph from this table.
    The remaining files (account, etc.) are copied from the real input (parents stay S=real).
    """
    import shutil
    ndir = os.path.abspath(os.path.join(idir, "..", "input_ngn"))
    shutil.rmtree(ndir, ignore_errors=True)
    shutil.copytree(idir, ndir)
    base = pd.read_csv(os.path.join(idir, "trans.csv"))
    _SKEL_USED["path"] = f"{NEW}/data/{ds}/generating/skeleton_useg_ngn.csv"
    sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
    tr = pd.DataFrame({"trans_id": np.arange(len(sk)),
                       JOIN: sk[JOIN].to_numpy(),
                       # Do not floor the skeleton timestamps. The source contract has sub-day
                       # resolution (sparkov/coupon seconds, online_retail minutes), so flooring
                       # would wipe out the entire sub-day structure of the skeleton.
                       "t_offset": sk["t_offset"].astype(float).to_numpy()})
    for c in base.columns:
        if c in tr.columns:
            continue
        med = pd.to_numeric(base[c], errors="coerce").median()
        tr[c] = int(round(med)) if pd.api.types.is_integer_dtype(base[c]) else float(med)
    tr = tr[base.columns]
    tr.to_csv(os.path.join(ndir, "trans.csv"), index=False)
    print(f"[rdbdiff:{ds}] gn input built: trans {len(base)} rows → {len(tr)} rows → {ndir}", flush=True)
    return ndir


def run_cr(ds, seed, nmode="matched", train_seed=None):
    """𝒞_R: mirror of main.py + (masked loss, t-column-fixed sampler). t column = trans feature 0.

    nmode="gn": train on the real graph as-is; only the sampling graph is swapped for the gn skeleton's Ñ-structure.
    """
    import torch
    import wandb
    from copy import deepcopy

    os.chdir(REPO)
    sys.path.insert(0, REPO)
    from rdbdiff.dataloader import get_neighbor_dataloader
    from rdbdiff.dataset import RDBDiffDataset
    from rdbdiff.model import GRDM, GNNDenoiser
    from rdbdiff.sampler import GRDMSampler
    from rdbdiff.trainer import GRDMTrainer
    from rdbdiff.utils import (get_col_to_stype_dict, make_pkey_fkey_graph,
                               manual_seed, preprocess_database, read_pickle)

    checkpoint_seed = seed if train_seed is None else train_seed
    manual_seed(checkpoint_seed)
    wandb.init(project="RDBDiff", mode="disabled")
    workdir = os.path.join(HERE, "work" if train_seed is None else "work/expanded", ds)
    idir = _ensure_input(ds, workdir)
    cfg = _config(ds, idir)
    dimension_tables = cfg["data"]["dimension_tables"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workspace = f"rdbdiff_workspace/{ds}/cr/seed_{checkpoint_seed}"
    os.makedirs(workspace, exist_ok=True)

    # --- data/graph (main.py §1 as-is) ---
    database_real = RDBDiffDataset(idir, cache_dir=None).get_db()
    normalizers_dir = os.path.join(workspace, "normalizers")
    preprocess_database(database_real, normalizers_dir, checkpoint_seed)
    col_to_stype = get_col_to_stype_dict(database_real, idir)
    graph_real = make_pkey_fkey_graph(database_real, col_to_stype_dict=col_to_stype)
    node_type_to_d_in = {nt: graph_real[nt].x.shape[1] for nt in graph_real.node_types}
    train_loader, n_total = get_neighbor_dataloader(
        data=graph_real, batch_size=4096, shuffle=True, disjoint=True,
        num_neighbors=[-1], dimension_tables=dimension_tables,
        node_type_to_d_in=node_type_to_d_in)

    TCOL = 0  # sort_columns: [id..., t_offset(first continuous), ...] — trans feature 0
    _cols_no_id = [c for c in database_real.table_dict["trans"].df.columns
                   if not c.endswith("_id")]
    assert _cols_no_id[TCOL] == "t_offset", f"TCOL assumption violated: {_cols_no_id}"

    class CRGRDM(GRDM):
        """𝒞_R observed-masking: no forward noise on the trans t column + excluded from the loss."""

        def relational_gaussian_loss(self, batch):
            batch_size = batch.batch_size
            t, _ = self.sample_time(batch_size, self.device, "uniform")
            x_dict = batch.x_dict
            x_in, t_in, x_target = {}, {}, {}
            for node_type in x_dict:
                subgraph_ids = batch[node_type].batch
                t_b = t[subgraph_ids]
                if self.dimension_tables is not None and node_type in self.dimension_tables:
                    x_in[node_type] = x_dict[node_type]
                    t_in[node_type] = torch.zeros_like(t_b)
                    continue
                x_num = x_dict[node_type]
                noise = torch.randn_like(x_num)
                x_num_t = self.gaussian_q_sample(x_num, t_b, noise=noise)
                if node_type == "trans":
                    x_num_t = x_num_t.clone()
                    x_num_t[:, TCOL] = x_num[:, TCOL]  # observed: no noise on the t column
                x_in[node_type] = x_num_t
                t_in[node_type] = t_b
                n_inp = torch.isin(batch.input_id, batch[node_type].n_id).sum().item()
                if n_inp > 0:
                    assert torch.isin(batch[node_type].n_id[:n_inp], batch.input_id).all()
                    x_target[node_type] = {
                        "t": t_b[:n_inp], "x_num": x_num[:n_inp],
                        "x_num_t": x_num_t[:n_inp], "noise": noise[:n_inp]}
            assert np.sum([x_target[nt]["x_num"].size(0) for nt in x_target]) == batch_size
            model_out = self._denoise_fn(x_in=x_in, t_in=t_in, batch=batch)
            losses = {}
            for node_type in model_out:
                mo = model_out[node_type]
                tgt = x_target[node_type]
                if node_type == "trans":
                    mo = mo.clone()
                    mo[:, TCOL] = tgt["noise"][:, TCOL]  # exclude the t column from the loss
                losses[node_type] = self._gaussian_loss(
                    mo, tgt["x_num"], tgt["x_num_t"], tgt["t"], tgt["noise"])
            loss = torch.stack([v.mean() for v in losses.values()]).sum()
            return loss, losses

    # --- model/training (main.py §2 as-is, only the class replaced) ---
    node_type_to_rtdl = {nt: (cfg["model"]["d_layers"] if graph_real[nt].num_nodes >= 10000
                              else [512, 1024, 512])
                         for nt in graph_real.node_types
                         if dimension_tables is None or nt not in dimension_tables}
    denoiser = GNNDenoiser(node_type_to_d_in,
                           {"node_types": graph_real.node_types,
                            "edge_types": graph_real.edge_types,
                            "aggr": cfg["model"]["gnn_aggr"], "num_layers": 1},
                           {"dropout": cfg["model"]["dropout"],
                            "d_layers": cfg["model"]["d_layers"]},
                           cfg["model"]["dim_t"], dimension_tables=dimension_tables,
                           node_type_to_rtdl_d_layers=node_type_to_rtdl).to(device)
    grdm = CRGRDM(denoise_fn=denoiser, num_timesteps=1000, gaussian_loss_type="mse",
                  scheduler="cosine", device=device,
                  dimension_tables=dimension_tables).to(device)
    grdm.train()
    ckpt_dir = os.path.join(workspace, "model_checkpoint")
    trainer = GRDMTrainer(diffusion_model=grdm, train_dataloader=train_loader,
                          lr=cfg["trainer"]["lr"], weight_decay=cfg["trainer"]["weight_decay"],
                          steps=cfg["trainer"]["steps"], save_dir=ckpt_dir, device=device,
                          train_batch_size=4096, n_total_target_nodes=n_total,
                          max_epochs=None,
                          target_node_types=[nt for nt in graph_real.node_types
                                             if nt not in dimension_tables])
    if not trainer.is_model_already_trained():
        trainer.run_training_loop()
        trainer.save_model_and_loss_history()
    else:
        trainer.load_model()
    grdm._denoise_fn = trainer.ema_model
    grdm.eval()
    if train_seed is not None:
        manual_seed(seed)

    # --- gn: swap the sampling graph for the Ñ-structure (training/normalizers stay based on real data) ---
    arm = "aprime"
    skf = "skeleton_useg.csv"
    if nmode == "gn":
        arm = "aprime-ngn"
        skf = "skeleton_useg_ngn.csv"
        ndir = _make_ngn_input(ds, idir)
        database_s = RDBDiffDataset(ndir, cache_dir=None).get_db()
        preprocess_database(database_s, normalizers_dir, seed)  # load and apply the existing normalizers
        graph_real = make_pkey_fkey_graph(database_s, col_to_stype_dict=col_to_stype)
        idir = ndir  # from here on raw_trans (τ ordering, output ids) is based on the gn input

    # --- τ(t′): skeleton → trans node order (original row order) → normalize ---
    raw_trans = pd.read_csv(os.path.join(idir, "trans.csv"))
    _SKEL_USED["path"] = os.environ.get("TIMEFIRST_SKELETON", f"{NEW}/data/{ds}/generating/{skf}")
    sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
    sk["t_offset"] = sk["t_offset"].astype(float)   # do not floor (see comment above)
    by_acc = {a: g["t_offset"].to_numpy() for a, g in sk.groupby(JOIN)}
    fill = {a: 0 for a in by_acc}
    tprime = np.empty(len(raw_trans))
    for i, a in enumerate(raw_trans[JOIN].to_numpy()):
        tprime[i] = by_acc[a][fill[a]]
        fill[a] += 1
    normalizer = read_pickle(os.path.join(normalizers_dir, "trans_normalizer.pkl"))
    cols_no_id = [c for c in database_real.table_dict["trans"].df.columns
                  if not c.endswith("_id")]
    med = np.nanmedian(raw_trans[cols_no_id].to_numpy(float), axis=0)
    raw_mat = np.tile(med, (len(tprime), 1))
    raw_mat[:, TCOL] = tprime
    tau_norm = torch.tensor(normalizer.transform(raw_mat)[:, TCOL]).float()

    # --- sampling (main.py §3-4 fixed_structure + fixed t column) ---
    class CRSampler(GRDMSampler):
        def __init__(self, *a, tau=None, **k):
            super().__init__(*a, **k)
            self._tau = tau

        @torch.no_grad()
        def sample_node_attributes(self, graph):
            self.diffusion_model.eval()
            for nt in graph.node_types:
                if self.dimension_tables is not None and nt in self.dimension_tables:
                    continue
                graph[nt].x = torch.randn_like(graph[nt].x)
            graph["trans"].x[:, TCOL] = self._tau  # observed condition: clean from the start
            for t_step in reversed(range(0, self.num_timesteps)):
                dataloader = self.get_dataloader(graph)
                den = {nt: [] for nt in graph.node_types}
                for batch in dataloader:
                    batch = batch.to(self.device)
                    x_in = batch.x_dict
                    t_in = {nt: torch.full((x_in[nt].size(0),), t_step,
                                           device=self.device, dtype=torch.long)
                            for nt in batch.node_types}
                    if self.dimension_tables is not None:
                        for nt in self.dimension_tables:
                            t_in[nt] = torch.zeros_like(t_in[nt])
                    model_out = self.diffusion_model._denoise_fn(x_in, t_in, batch)
                    for nt in model_out:
                        n_inp = torch.isin(batch.input_id, batch[nt].n_id).sum().item()
                        if n_inp > 0:
                            z_t = self.diffusion_model.gaussian_p_sample(
                                model_out[nt], x_in[nt][:n_inp],
                                t_in[nt][:n_inp], clip_denoised=False)["sample"]
                            den[nt].append(z_t.detach().cpu().float())
                for nt in graph.node_types:
                    if self.dimension_tables is not None and nt in self.dimension_tables:
                        continue
                    graph[nt].x = torch.cat(den[nt], dim=0)
                graph["trans"].x[:, TCOL] = self._tau  # re-fix every step
            return graph

    sampler = CRSampler(diffusion_model=grdm, save_dir=ckpt_dir, num_timesteps=1000,
                        num_neighbors=[-1], sample_batch_size=20000, device=device,
                        dimension_tables=dimension_tables,
                        node_type_to_d_in=node_type_to_d_in, tau=tau_norm)
    graph_empty = deepcopy(graph_real)
    for nt in graph_empty.node_types:
        if nt in dimension_tables:
            continue
        graph_empty[nt].x = torch.zeros_like(graph_empty[nt].x)
    graph_syn = sampler.sample_node_attributes(graph_empty)

    X = graph_syn["trans"].x.detach().cpu().numpy()
    X_denorm = normalizer.inverse_transform(X)
    out = raw_trans[["trans_id", JOIN]].copy()
    for j, c in enumerate(cols_no_id):
        out[c] = X_denorm[:, j]
    _collect(ds, arm, out, tprime=tprime)  # t ≡ t′ exact


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", required=True, choices=["sreal", "aprime"])
    ap.add_argument("--nmode", default="matched", choices=["matched", "gn"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seed", type=int)
    a = ap.parse_args()
    if a.treatment == "sreal":
        run_sreal(a.ds, a.seed, a.train_seed)
    else:
        run_cr(a.ds, a.seed, nmode=a.nmode, train_seed=a.train_seed)
