"""RelDiff STX arms — sreal (native observed table) / aprime (𝒞_R observed-coordinate masking).

sreal: their native `dimension_tables=["account"]` (consumed via dataset config — account nodes are
  not denoised, keeping real features) + `--structure original` (default, real graph) → S=real.
  **Zero code changes** — just dataset_config_stx.toml + a `--run-id sreal` retrain (the base ckpt
  cannot be reused because of the net_conditioning="t" switch).

aprime (𝒞_R): observed-coordinate masking, form (i) — same parameterization as ClavaDDPM/RDBDiff (FORMAL_SPEC §3).
  trans numerical feature TCOL=0 (t_offset; QuantileTransformer(normal) coordinate, verified via info.json):
    - training: no forward noise (x_num_t[:,TCOL]=x_num[:,TCOL]) + exclude the column from the loss
      → f does not learn T and only listens to it as a condition
    - sampling: keep τ(t′) fixed at edm_update input and output (including the initial prior, every step)
  Implementation: run their train/sample scripts via runpy **unmodified**, only replacing the module
  attribute reldiff.diffusion.unified_ctime_diffusion.MultiTableUnifiedCtimeDiffusion with
  CRDiffusion. Only mixed_loss is copied from the original + masking at 2 points (no other detour).

  venv/bin/python stx_treatment.py --ds berka --treatment sreal
  venv/bin/python stx_treatment.py --ds berka --treatment aprime
Output: data/{ds}/generating/child_{arm}_reldiff.csv (aprime exactly substitutes t≡t′)
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import glob
import json
import os
import pickle
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.environ.get("RELDIFF_REPO", os.path.join(HERE, "repo"))
JOIN = "account_id"

sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from core.provenance import stamp_child  # noqa: E402

# Skeleton path actually read. Guessing from the name would leave a wrong provenance, so we record it at the point of reading.
_SKEL_USED = {"path": None}
TCOL = 0  # trans numerical feature 0 = t_offset (verified at runtime via info.json)

DC_STX = os.path.join(HERE, "dataset_config_stx.toml")
# Overrides for falsification experiments (default is the published setting): RELDIFF_CFG=alternate config,
# RELDIFF_TAG=suffix for run-id and output arm name (e.g. _h1 → ckpt multisreal_h1, child_sreal_h1_reldiff.csv)
CFG = os.environ.get("RELDIFF_CFG", os.path.join(HERE, "reldiff_config_headless.toml"))
TAG = os.environ.get("RELDIFF_TAG", "")


def _enter_repo():
    os.chdir(REPO)
    src = os.path.join(REPO, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["WANDB_MODE"] = "disabled"


def _register(ds):
    sys.path.insert(0, HERE)
    import adapter
    adapter.REPO = REPO
    adapter._register(ds)


def _run_script(script, argv):
    """Run their script in the current interpreter (runpy so the module patch takes effect)."""
    path = os.path.join(REPO, "src", "scripts", script)
    sys.argv = [script, *argv]
    print(f"[reldiff:stx] runpy {script} {' '.join(argv)}", flush=True)
    runpy.run_path(path, run_name="__main__")


def _assert_tcol(ds):
    info = json.load(open(os.path.join(REPO, f"data/processed/{ds}/trans/info.json")))
    m = {int(k): v for k, v in info["idx_name_mapping"].items()}
    assert m[info["num_col_idx"][TCOL]] == "t_offset", f"TCOL assumption violated: {m}"


def _seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _prepare_seeded(ds, train_seed):
    if train_seed is None:
        return
    _seed(train_seed)
    if not os.path.isfile(f"data/processed/{ds}/trans/info.json"):
        _run_script("preprocess_data.py", ["--dataset_name", ds])


@contextmanager
def training_lock(ds, run_id):
    folder = Path(REPO) / "ckpt" / ds
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f".multi{run_id}.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _run_training(ds, run_id, workers, batch_size=None):
    args = [ds, "--no-wandb", "--dataset-config-path", DC_STX, "--config-path", CFG,
            "--run-id", run_id, "--num-workers", str(workers)]
    if batch_size is not None:
        args.extend(["--batch-size", str(batch_size)])
    _run_script("train_joint_diffusion.py", args)


def _train_stx(ds, run_id, train_seed):
    if os.environ.get("RELDIFF_SKIP_TRAIN") == "1":
        return
    marker = Path("ckpt") / ds / f"multi{run_id}" / f"train_s{train_seed}.ok"
    with training_lock(ds, run_id):
        if train_seed is not None and marker.is_file():
            return
        _run_training(ds, run_id, os.environ.get("RELDIFF_WORKERS", "0"))
        if train_seed is not None:
            marker.touch()


def _make_ngn_trans(ds):
    """gn: table replacing registered trans with gn skeleton rows (value columns are median placeholders — only structure and node count are used)."""
    base = pd.read_csv(os.path.join(REPO, f"data/original/{ds}/trans.csv"))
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
    return tr[base.columns]


def _tau(ds, skf="skeleton_useg.csv"):
    """skeleton t′ → sorted to original trans.csv row order → their QuantileTransformer coordinate."""
    raw = pd.read_csv(os.path.join(REPO, f"data/original/{ds}/trans.csv"))
    _SKEL_USED["path"] = os.environ.get("TIMEFIRST_SKELETON", f"{NEW}/data/{ds}/generating/{skf}")
    sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
    sk["t_offset"] = sk["t_offset"].astype(float)   # do not floor (see comment above)
    by_acc = {a: g["t_offset"].to_numpy() for a, g in sk.groupby(JOIN)}
    fill = {a: 0 for a in by_acc}
    tprime = np.empty(len(raw))
    for i, a in enumerate(raw[JOIN].to_numpy()):
        tprime[i] = by_acc[a][fill[a]]
        fill[a] += 1
    with open(os.path.join(REPO, f"data/processed/{ds}/trans/num_transform.pkl"), "rb") as f:
        nt = pickle.load(f)
    num_cols = [c for i, c in sorted(
        {int(k): v for k, v in json.load(
            open(os.path.join(REPO, f"data/processed/{ds}/trans/info.json"))
        )["idx_name_mapping"].items()}.items()) if i in json.load(
            open(os.path.join(REPO, f"data/processed/{ds}/trans/info.json")))["num_col_idx"]]
    med = np.nanmedian(raw[num_cols].to_numpy(float), axis=0)
    mat = np.tile(med, (len(tprime), 1))
    mat[:, TCOL] = tprime
    tau_norm = nt.transform(mat)[:, TCOL]
    return tprime, tau_norm


def _make_cr_class():
    """MultiTableUnifiedCtimeDiffusion subclass — masking at 2 points + τ clamp."""
    import torch
    import reldiff.diffusion.unified_ctime_diffusion as ucd

    class CRDiffusion(ucd.MultiTableUnifiedCtimeDiffusion):
        _tau = None  # set only during sampling (torch.Tensor, trans row order)

        # ---- sampling: fix τ at input and output (the sample_all loop calls edm_update every step) ----
        def edm_update(self, data, x_num_cur_dict, x_cat_cur_dict, *args, **kw):
            if CRDiffusion._tau is not None and "trans" in x_num_cur_dict:
                tau = CRDiffusion._tau.to(x_num_cur_dict["trans"].device)
                x_num_cur_dict["trans"][:, TCOL] = tau  # observed condition: includes the initial prior
            out_num, out_cat, q_xs = super().edm_update(
                data, x_num_cur_dict, x_cat_cur_dict, *args, **kw)
            if CRDiffusion._tau is not None and "trans" in out_num:
                tau = CRDiffusion._tau.to(out_num["trans"].device)
                out_num["trans"][:, TCOL] = tau  # re-fix every step
            return out_num, out_cat, q_xs

        # ---- training: copy of the original mixed_loss + masking at 2 points (marked ◆) ----
        def mixed_loss(self, batch, t_batch=None):
            x_num_dict = batch.x_num_dict
            x_cat_dict = batch.x_cat_dict
            time_dict = dict()
            sigma_num_dict = dict()
            sigma_cat_dict = dict()
            dsigma_cat_dict = dict()
            if self.is_disjoint:
                num_subgraphs = max(batch.batch_size_dict.values())
            else:
                num_subgraphs = 1
            if t_batch is None:
                if self.timestep_sampling == "uniform":
                    t_batch = torch.rand(num_subgraphs, device=self.device)
                elif self.timestep_sampling == "low_discrepancy":
                    t_batch = ucd.low_discrepancy_sampler(num_subgraphs, device=self.device)
                elif self.timestep_sampling == "antithetic":
                    t_batch = ucd.antithetic_sampler(num_subgraphs, device=self.device)
            else:
                t_batch = t_batch.unsqueeze(-1).to(self.device)
            x_num_t_dict = dict()
            x_cat_t_dict = dict()
            x_cat_t_soft_dict = dict()
            for table_name in x_num_dict.keys():
                if (
                    self.dequantize
                    and table_name in self.dequantizers
                    and x_num_dict[table_name].size(1) > 0
                ):
                    x_num_dict[table_name] = self.dequantizers[table_name].transform(
                        x_num_dict[table_name]
                    )
                with self.activate_table(table_name):
                    x_num = x_num_dict[table_name]
                    x_cat = x_cat_dict[table_name].long()
                    if self.noise_dist == "uniform_t":
                        if self.is_disjoint:
                            subgraph_ids = batch.batch_dict[table_name]
                        else:
                            subgraph_ids = torch.zeros(
                                x_num.shape[0], device=self.device
                            ).long()
                        t = t_batch[subgraph_ids]
                        t = t[:, None]
                        sigma_num = self.num_schedule_dict[table_name].total_noise(t)
                        sigma_cat = self.cat_schedule_dict[table_name].total_noise(t)
                        dsigma_cat = self.cat_schedule_dict[table_name].rate_noise(t)
                    else:
                        raise NotImplementedError(
                            f"The noise distribution--{self.noise_dist}-- is not implemented for CTIME "
                        )
                    move_chance = -torch.expm1(-sigma_cat)

                    x_num_t = x_num
                    if x_num.shape[1] > 0:
                        noise = torch.randn_like(x_num)
                        x_num_t = x_num + noise * sigma_num
                        if table_name == "trans":
                            x_num_t = x_num_t.clone()
                            x_num_t[:, TCOL] = x_num[:, TCOL]  # ◆ observed: no noise on the t column

                    x_cat_t = x_cat
                    if x_cat.shape[1] > 0:
                        is_learnable = self.cat_scheduler == "log_linear_per_column"
                        strategy = "soft" if is_learnable else "hard"
                        with self.activate_table(table_name) as self.active_table:
                            x_cat_t, x_cat_t_soft = self.q_xt(
                                x_cat, move_chance, strategy=strategy
                            )
                    else:
                        x_cat_t_soft = torch.zeros_like(x_cat).float()
                    x_num_t_dict[table_name] = x_num_t
                    x_cat_t_dict[table_name] = x_cat_t
                    x_cat_t_soft_dict[table_name] = x_cat_t_soft
                    time_dict[table_name] = t.squeeze(-1)
                    sigma_num_dict[table_name] = sigma_num
                    sigma_cat_dict[table_name] = sigma_cat
                    dsigma_cat_dict[table_name] = dsigma_cat

            model_out_num_dict, model_out_cat_dict = self._denoise_fn(
                x_num_t_dict,
                x_cat_t_soft_dict,
                time_dict,
                sigma=sigma_num_dict,
                batch=batch,
            )

            d_loss_dict = dict()
            c_loss_dict = dict()

            c_loss = torch.tensor(0.0, device=self.device)
            d_loss = torch.tensor(0.0, device=self.device)
            for table_name in x_num_dict.keys():
                mask = torch.isin(batch[table_name].n_id, batch[table_name].input_id)
                c_loss_dict[table_name] = torch.tensor(0.0, device=self.device)
                d_loss_dict[table_name] = torch.tensor(0.0, device=self.device)
                if mask.sum() == 0 or table_name in self.dimension_tables:
                    continue
                model_out_num = model_out_num_dict[table_name]
                model_out_cat = model_out_cat_dict[table_name]
                x_num = x_num_dict[table_name][mask]
                x_cat = x_cat_dict[table_name][mask]
                x_cat_t = x_cat_t_dict[table_name][mask]
                sigma_num = sigma_num_dict[table_name][mask]
                sigma_cat = sigma_cat_dict[table_name][mask]
                dsigma_cat = dsigma_cat_dict[table_name][mask]

                if x_num.shape[1] > 0:
                    c_loss_table = self._edm_loss(model_out_num, x_num, sigma_num)
                    if table_name == "trans":
                        keep = [j for j in range(x_num.shape[1]) if j != TCOL]
                        c_loss_table = c_loss_table[:, keep]  # ◆ exclude the t column from the loss
                    c_loss_dict[table_name] += c_loss_table.mean()
                if x_cat.shape[1] > 0:
                    with self.activate_table(table_name) as self.active_table:
                        logits = self._subs_parameterization(model_out_cat, x_cat_t)
                        d_loss_table = self._absorbed_closs(
                            logits, x_cat, sigma_cat, dsigma_cat
                        )
                    d_loss_dict[table_name] += d_loss_table.mean()
                c_loss += c_loss_dict[table_name]
                d_loss += d_loss_dict[table_name]
            c_loss_dict["total"] = c_loss
            d_loss_dict["total"] = d_loss

            return d_loss_dict, c_loss_dict

    return CRDiffusion, ucd


def _collect(ds, arm, tprime=None):
    sdir = os.path.join(REPO, "data", "synthetic", ds)
    # RelDiff* — when the structure is swapped, the authors' sampler saves with a postfix on
    # method_name (sample_joint_diffusion.py:252-254). --structure generated → RelDiff_gen/.
    # run_sreal/run_cr wipe synthetic/{ds} before each run, so there is no arm confusion.
    hits = sorted(glob.glob(os.path.join(sdir, "RelDiff*", "**", "trans.csv"), recursive=True),
                  key=os.path.getmtime)
    assert hits, f"no synthetic trans: {sdir}"
    syn = pd.read_csv(hits[-1])  # latest run

    child = pd.DataFrame()
    child["entity"] = pd.factorize(syn[JOIN])[0]
    if tprime is not None:
        assert len(syn) == len(tprime), f"row-count mismatch: {len(syn)} vs {len(tprime)}"
        child["t_offset"] = tprime  # 𝒞_R: exact t≡t′ substitution
    else:
        child["t_offset"] = pd.to_numeric(syn["t_offset"], errors="coerce").clip(lower=0)
    for c in syn.columns:
        if c in (JOIN, "t_offset", "trans_id"):
            continue
        if c == "cat_code":
            K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
            child[c] = pd.to_numeric(syn[c], errors="coerce").round().clip(0, K - 1).astype(int)
        else:
            child[c] = pd.to_numeric(syn[c], errors="coerce")
    child = child.dropna(subset=["t_offset"]).reset_index(drop=True)

    gdir = os.environ.get("RELDIFF_GENERATING_DIR", f"{NEW}/data/{ds}/generating")
    arm = {"sreal": "native", "aprime": "skel", "aprime-ngn": "skel-gn", "sreal_h1": "native-h1",
           "sreal-gs": "native-gs"}.get(arm, arm)  # normalize output name
    child.to_csv(f"{gdir}/child_{arm}_reldiff.csv", index=False)
    stamp_child(f"{gdir}/child_{arm}_reldiff.csv", ds=ds, arm=arm, model="reldiff",
                skeleton=_SKEL_USED.get("path"), code=[__file__])
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_{arm}_reldiff.csv", index=False)
    print(f"[reldiff:{ds}:{arm}] child={child.shape} entities={child['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} → {gdir}/child_{arm}_reldiff.csv", flush=True)


def run_sreal(ds, structure="original", seed=None, train_seed=None):
    """Zero code changes: dataset_config_stx(dimension_tables=account) + run-id sreal.

    structure="original" (default): give the real graph as-is → per-parent child counts are the real
      values. The S=real ablation. Output arm=native.
    structure="generated": the authors' main method. Sample with the SBM-generated graph
      (repo/data/structure/{ds}_graph_gen.pkl) so the model decides per-parent child counts
      → the self-N of block (a). Output arm=native-gs.
      Structure is only used at the sampling stage, so training is shared. Set RELDIFF_SKIP_TRAIN=1
      to sample only from the existing sreal checkpoint and skip retraining (several hours).
    """
    _register(ds)
    _enter_repo()
    _prepare_seeded(ds, train_seed)
    import shutil
    shutil.rmtree(os.path.join(REPO, "data", "synthetic", ds), ignore_errors=True)
    _train_stx(ds, "sreal" + TAG, train_seed)
    _assert_tcol(ds)
    if seed is not None:
        _seed(seed)
    _run_script("sample_joint_diffusion.py",
                [ds, "--dataset-config-path", DC_STX, "--config-path", CFG,
                 "--run-id", "sreal" + TAG, "--structure", structure])
    _collect(ds, ("sreal" if structure == "original" else "sreal-gs") + TAG)


def run_cr(ds, nmode="matched", seed=None, train_seed=None):
    """𝒞_R: patch in CRDiffusion, then run their train/sample scripts as-is.

    nmode="gn": train on the real graph as-is; just before sampling, swap the registered trans for
    the gn skeleton's Ñ-structure (restored on exit) — supplies the Ñ-graph for pathway C.
    """
    _register(ds)
    _enter_repo()
    _prepare_seeded(ds, train_seed)
    import shutil
    CRDiffusion, ucd = _make_cr_class()
    ucd.MultiTableUnifiedCtimeDiffusion = CRDiffusion  # the from-import picks up this attribute

    shutil.rmtree(os.path.join(REPO, "data", "synthetic", ds), ignore_errors=True)
    _train_stx(ds, "cr" + TAG, train_seed)
    _assert_tcol(ds)

    import torch
    skf = "skeleton_useg_ngn.csv" if nmode == "gn" else "skeleton_useg.csv"
    arm = ("aprime-ngn" if nmode == "gn" else "aprime") + TAG
    orig = os.path.join(REPO, f"data/original/{ds}/trans.csv")
    bak = orig + ".matched"
    pdirt = os.path.join(REPO, f"data/processed/{ds}/trans")
    pbak = pdirt + "_matched_bak"
    try:
        if nmode == "gn":
            shutil.copy(orig, bak)
            tr_ngn = _make_ngn_trans(ds)
            tr_ngn.to_csv(orig, index=False)
            # the sampling graph is built from processed, so replace the processed artifacts with the Ñ version too
            # (reuse the real-fitted transformer/info as-is — same coordinate system as the trained model)
            shutil.rmtree(pbak, ignore_errors=True)
            shutil.copytree(pdirt, pbak)
            info = json.load(open(os.path.join(pdirt, "info.json")))
            nmap = {int(k): v for k, v in info["idx_name_mapping"].items()}
            num_names = [nmap[i] for i in info["num_col_idx"]]
            pcols = list(pd.read_csv(os.path.join(pdirt, "data.csv"), nrows=1).columns)
            tr_ngn[pcols].to_csv(os.path.join(pdirt, "data.csv"), index=False)
            with open(os.path.join(pdirt, "num_transform.pkl"), "rb") as f:
                _nt = pickle.load(f)
            Xn = np.asarray(_nt.transform(tr_ngn[num_names].to_numpy(float)), dtype=np.float64)
            np.save(os.path.join(pdirt, "X_num.npy"), Xn)
            Xc_old = np.load(os.path.join(pbak, "X_cat.npy"), allow_pickle=True)
            if Xc_old.shape[1] > 0:
                # preserve cardinality: sample from real X_cat rows (the model regenerates values —
                # only cardinality matters, since get_categories=num_unique rebuilds the tokenizer, so every category must appear).
                rng = np.random.default_rng(0)
                Xc = Xc_old[rng.integers(0, len(Xc_old), size=len(tr_ngn))].copy()
                for j in range(Xc.shape[1]):  # ensure every unique category appears at least once
                    uniq = np.unique(Xc_old[:, j])
                    Xc[:len(uniq), j] = uniq
            else:
                Xc = np.empty((len(tr_ngn), 0), dtype=Xc_old.dtype)
            np.save(os.path.join(pdirt, "X_cat.npy"), Xc)
            nm_old = np.load(os.path.join(pbak, "num_missing.npy"))
            np.save(os.path.join(pdirt, "num_missing.npy"),
                    np.zeros((len(tr_ngn), nm_old.shape[1]), dtype=nm_old.dtype))
            print(f"[reldiff:{ds}] gn structure swapped: trans {len(tr_ngn)} rows (original+processed)", flush=True)
        tprime, tau_norm = _tau(ds, skf=skf)
        CRDiffusion._tau = torch.tensor(tau_norm).float()
        if seed is not None:
            _seed(seed)
        _run_script("sample_joint_diffusion.py",
                    [ds, "--dataset-config-path", DC_STX, "--config-path", CFG,
                     "--run-id", "cr" + TAG])
        _collect(ds, arm, tprime=tprime)
    finally:
        if nmode == "gn" and os.path.exists(bak):
            shutil.copy(bak, orig)
            os.remove(bak)
        if nmode == "gn" and os.path.isdir(pbak):
            shutil.rmtree(pdirt, ignore_errors=True)
            shutil.move(pbak, pdirt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", required=True, choices=["sreal", "aprime"])
    ap.add_argument("--nmode", default="matched", choices=["matched", "gn"])
    # expose the authors' sampler --structure as-is. It only matters for sreal
    # (𝒞_R's skeleton decides Ñ, so it does not go through the structure-swap path).
    ap.add_argument("--structure", default="original", choices=["original", "generated", "2k"])
    # accept the unified interface (run.py). The other 6 models take --seed; only RelDiff did not.
    # The authors' train/sample scripts use their own RNG so it is not fully deterministic, but we fix
    # the torch/np seed to accept run.py's --seed and tie re-sampling variance to the seed.
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--train-seed", type=int)
    a = ap.parse_args()
    import numpy as _np
    import torch as _t
    _t.manual_seed(a.seed)
    _np.random.seed(a.seed)
    if a.treatment == "sreal":
        run_sreal(a.ds, structure=a.structure, seed=a.seed, train_seed=a.train_seed)
    else:
        if a.structure != "original":
            ap.error("--structure can only be used with --treatment sreal")
        run_cr(a.ds, nmode=a.nmode, seed=a.seed, train_seed=a.train_seed)
