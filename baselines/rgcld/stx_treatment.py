"""RGCLD STX arms — sreal / useg. Latent-diffusion realization of Family A.

Same operation as ClavaDDPM: "clamp the t block to forward-noise along the denoising trajectory".
Only the granularity differs — ClavaDDPM uses a single data-coordinate scalar, RGCLD uses a latent
t-token block (token_dim entries).
(TabSyn-style VAE: latents [B, 1+num_cols, C]; drop token 0 (CLS), one token per column → t_offset = block [0:C])

One RGCLD-specific approximation: the T′→t-token translation is not unique (encoder attention mixes in
other columns) → use a lookup table of "per-t-bin mean t-token" from the training latents as the
representative value. **Round-trip verification gate**: plant the looked-up token, decode, and report
the error of whether the decoded t returns to T′ (failure means the clamp is unsuitable).

sreal: fixed graph structure (fix_structure=original) + **inject real account features** (real df into
their update_graph_features) → the GNN embedding conditions on real S. Published code unmodified.

  venv/bin/python stx_treatment.py --ds berka --treatment sreal|useg
Output: new/data/{ds}/generating/{child,counts}_{arm}_rgcld.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.join(HERE, "repo")
sys.path.insert(0, os.path.join(REPO, "src"))
os.chdir(REPO)  # repo code uses relative paths (data/, ckpt/)

JOIN = "account_id"
RUN = "mlp"  # adapter train default (factor/pe unused)


# ---------- T′ → t-token lookup table + round-trip check ----------


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from core.provenance import stamp_child  # noqa: E402

# Skeleton path actually read. Recording a name-guessed path would let the checker pass a
# wrong provenance, so we record it at the exact point where the file is read.
_SKEL_USED = {"path": None}


def build_token_lookup(ds, k=1):
    """T′→t-token translation: mean of the k t-tokens whose training-row t is closest to T′ (kNN).

    Bin averaging (64 bins) turns the ~32-day bin width directly into error (round-trip median |Δt|
    20 days) → kNN localizes it, approaching the VAE reconstruction floor (~2 days).
    Returns: look(t_array)->[B,C].
    """
    z = np.load(f"ckpt/{ds}/trans/vae/{RUN}/latents.npy")  # [N, 1+cols, C]
    tok = z[:, 1:, :]                                       # drop CLS
    # latents.npy vstacks train/test then unshuffles via idx.argsort() → original row order (autoencoder.py 255-261)
    tv = pd.read_csv(f"data/original/{ds}/trans.csv")["t_offset"].to_numpy(float)
    assert len(tv) == len(tok), f"latents({len(tok)}) vs original trans({len(tv)}) row mismatch"
    C = tok.shape[2]
    order = np.argsort(tv, kind="stable")
    tv_s = tv[order]
    tok_s = tok[order, 0, :]                                # sorted t-tokens [N, C]
    csum = np.vstack([np.zeros((1, C)), np.cumsum(tok_s, axis=0)])  # cumulative sum for bin sums

    def look(tq):
        tq = np.asarray(tq, float)
        pos = np.searchsorted(tv_s, tq)
        lo = np.clip(pos - k // 2, 0, len(tv_s) - k)
        hi = lo + k
        return (csum[hi] - csum[lo]) / k

    return look, tok, tv, C


def roundtrip_check(look, tok, tv, info, num_inverse, cat_inverse, n=3000, seed=0):
    """(a) VAE original reconstruction error vs (b) error after lookup-token substitution — |Δt| in days."""
    from relgdiff.generation.tabsyn.latent_utils import split_num_cat

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tok), min(n, len(tok)), replace=False)
    C = tok.shape[2]
    flat = tok[idx].reshape(len(idx), -1).astype(np.float32)
    num_a, _ = split_num_cat(flat.copy(), info, num_inverse, cat_inverse)
    flat_b = flat.copy()
    flat_b[:, :C] = look(tv[idx])
    num_b, _ = split_num_cat(flat_b, info, num_inverse, cat_inverse)
    e_recon = np.abs(num_a[:, 0] - tv[idx])   # t_offset = num column 0 (idx_name_mapping)
    e_look = np.abs(num_b[:, 0] - tv[idx])
    return e_recon, e_look


# ---------- clamped EDM sampler (diffusion_utils.sample replica + t-block injection) ----------

def sample_clamped(net, num_samples, dim, tgt_diff, blk_dim, num_steps=50,
                   device="cuda", z_cond=None):
    """VE(EDM) sampling: after each step, t block ← tgt + σ·ε (forward formula); exact paste at the end.

    tgt_diff: [num_samples, blk_dim] — t-token target in diffusion space ((z−mean)/2).
    Block = the first blk_dim coordinates of the flat vector (t_offset is the first column token).
    """
    import torch
    from torch.utils.data import DataLoader
    from relgdiff.generation.tabsyn.diffusion_utils import (
        sample_step, SIGMA_MIN, SIGMA_MAX, rho)

    latents = torch.randn([num_samples, dim], device=device)
    step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
    sigma_min = max(SIGMA_MIN, net.sigma_min)
    sigma_max = min(SIGMA_MAX, net.sigma_max)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    x_next = latents.to(torch.float32) * t_steps[0]
    x_out = torch.zeros([num_samples, dim], device="cpu", dtype=torch.float32)
    tgt = torch.tensor(tgt_diff, dtype=torch.float32)

    batch_size = 1000
    data = torch.cat([x_next, z_cond, tgt.to(device)], dim=1)
    loader = DataLoader(data, batch_size=batch_size)
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            inputs = batch.float().to(device)
            xb = inputs[:, :dim]
            zc = inputs[:, dim:-blk_dim]
            tg = inputs[:, -blk_dim:]
            xb[:, :blk_dim] = tg + t_steps[0] * torch.randn_like(tg)  # initialize centered on target too
            for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
                xb = sample_step(net, num_steps, i, t_cur, t_next, xb, z_cond=zc)
                if t_next > 0:
                    xb[:, :blk_dim] = tg + t_next * torch.randn_like(tg)  # inject forward-noise
            xb[:, :blk_dim] = tg  # exact paste (diffusion space)
            end = min(batch_size * (bi + 1), num_samples)
            x_out[batch_size * bi:end] = xb.detach().cpu()
    return x_out.to(device)


# ---------- main ----------

def _make_ngn_structure(ds):
    """gn structure directory: data/original/{ds}_ngn — replace trans with gn skeleton rows.

    Supplies the Ñ-graph for pathway C (structure input). account/metadata are copied from the
    registered version (parent S=real unchanged); trans value columns are median placeholders (only
    the graph structure and node count are used; features are the generation target).
    """
    import shutil
    base = os.path.join("data", "original", ds)
    ndir = os.path.join("data", "original", f"{ds}_ngn")
    shutil.rmtree(ndir, ignore_errors=True)
    os.makedirs(ndir)
    shutil.copy(os.path.join(base, "account.csv"), ndir)
    shutil.copy(os.path.join(base, "metadata.json"), ndir)
    bt = pd.read_csv(os.path.join(base, "trans.csv"))
    _SKEL_USED["path"] = f"{NEW}/data/{ds}/generating/skeleton_useg_ngn.csv"
    sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
    tr = pd.DataFrame({"trans_id": np.arange(len(sk)),
                       JOIN: sk[JOIN].to_numpy(),
                       # do not floor — same reason as the gn path above
                       "t_offset": sk["t_offset"].astype(float).to_numpy()})
    for c in bt.columns:
        if c in tr.columns:
            continue
        med = pd.to_numeric(bt[c], errors="coerce").median()
        tr[c] = int(round(med)) if pd.api.types.is_integer_dtype(bt[c]) else float(med)
    tr = tr[bt.columns]
    tr.to_csv(os.path.join(ndir, "trans.csv"), index=False)
    print(f"[rgcld:{ds}] gn structure registered: trans {len(bt)} rows → {len(tr)} rows → {ndir}", flush=True)
    return f"{ds}_ngn"


def run(ds, arm, seed, nmode="matched"):
    import torch
    from syntherela.metadata import Metadata
    from syntherela.data import load_tables, remove_sdv_columns
    from relgdiff.data.sample_structures import sample_structures
    from relgdiff.data.update_graph import update_graph_features
    from relgdiff.embedding_generation.embeddings import compute_hetero_gnn_embeddings
    from relgdiff.generation.diffusion import sample_diff, get_denoise_function
    from relgdiff.generation.tabsyn.model import Model
    from relgdiff.generation.tabsyn.latent_utils import (
        get_input_generate, split_num_cat, recover_data)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    metadata = Metadata().load_from_json(f"data/original/{ds}/metadata.json")
    tables_real, metadata2 = remove_sdv_columns(load_tables(f"data/original/{ds}", metadata), metadata)

    # structure = original graph (S=real protocol) — for gn, swap to the Ñ-structure directory
    struct_ds = _make_ngn_structure(ds) if nmode == "gn" else ds
    hetero = sample_structures(f"data/original/{struct_ds}", metadata, num_structures=None,
                               pos_enc=None, fix_structure=True)
    # inject real account features → GNN conditions on real S (published function as-is)
    hetero = update_graph_features(hetero, tables_real["account"], "account", metadata2)

    # embedding dim (their scheme: (T-1)*C)
    embedding_dims = {}
    for t in metadata.get_tables():
        zp = f"ckpt/{ds}/{t}/vae/{RUN}/latents.npy"
        if os.path.exists(zp):
            _, T, C = np.load(zp).shape
            embedding_dims[t] = (T - 1) * C
    gnn_layers = len(metadata.get_tables())
    cond = compute_hetero_gnn_embeddings(
        hetero, embedding_table="trans", model_save_dir=f"ckpt/{ds}/hetero_gnn/",
        embedding_dim=embedding_dims, hidden_channels=128, num_layers=gnn_layers,
        mlp_layers=3, pos_enc=None)
    os.makedirs(f"ckpt/{ds}/trans/{RUN}/gen", exist_ok=True)
    np.save(f"ckpt/{ds}/trans/{RUN}/gen/cond_z.npy", cond)

    # child node → parent (account) mapping (by node order)
    fk_edge = None
    for parent in metadata.get_parents("trans"):
        for fk in metadata.get_foreign_keys(parent, "trans"):
            fk_edge = hetero[(parent, fk, "trans")].edge_index[0].cpu().numpy()
    assert fk_edge is not None
    # graph node index (0-based, account row order) → original account_id.
    # Identity for 0-based-contract ds; needed for walmart (1001-based) to align skeleton lookup and output entity.
    _acc_ids = pd.read_csv(f"{NEW}/data/{ds}/raw/account.csv")[JOIN].to_numpy()
    fk_edge = _acc_ids[fk_edge]

    gdir = f"{NEW}/data/{ds}/generating"

    if arm == "sreal":
        syn_df = sample_diff(f"{ds}/trans", RUN, is_cond=True, model_type="mlp",
                             device=device, denoising_steps=100, normalization="quantile")
        out_t = pd.to_numeric(syn_df["t_offset"], errors="coerce").clip(lower=0)
    elif arm == "aprime":  # stage-2 (retrofit): standard sampling with the τ′-condition-extended retrained model
        import json as _json
        from relgdiff.generation.tabsyn.diffusion_utils import sample as edm_sample

        skf = "skeleton_useg_ngn.csv" if nmode == "gn" else "skeleton_useg.csv"
        sk = pd.read_csv(f"{gdir}/{skf}").sort_values([JOIN, "seq"])
        # Do not floor. The source contract has sub-day resolution, so flooring erases the
        # sub-day structure of the skeleton. int cast also truncates the fractional part, so
        # keep it as float.
        sk["t_offset"] = sk["t_offset"].astype(float)
        cnt_sk = sk.groupby(JOIN).size()
        uniq, cnt_fk = np.unique(fk_edge, return_counts=True)
        assert (cnt_sk.reindex(uniq).to_numpy() == cnt_fk).all(), "node count ≠ skeleton count"
        by_acc = {a_: g["t_offset"].to_numpy() for a_, g in sk.groupby(JOIN)}
        fill = {a_: 0 for a_ in by_acc}
        tprime = np.empty(len(fk_edge))
        for i, a_ in enumerate(fk_edge):
            tprime[i] = by_acc[a_][fill[a_]]
            fill[a_] += 1

        sc = _json.load(open(f"ckpt/{ds}/trans/{RUN}_aprime/tau_scaler.json"))
        assert sc.get("pure"), "old (impure) ckpt — retrain with the purified aprime_train.py"
        tau = torch.tensor(((tprime - sc["mu"]) / sc["sd"]).reshape(-1, 1)).float().to(device)
        cond_ext = torch.cat([torch.tensor(cond).float().to(device), tau], dim=1)

        train_z, _, _, info, num_inverse, cat_inverse = get_input_generate(
            f"{ds}/trans", run=RUN, normalization="quantile")
        Ctok = int(sc["C"])
        in_dim_x = train_z.shape[1] - Ctok          # target = X-token block only (purified)
        mean_x = train_z[:, Ctok:].mean(0)
        denoise_fn = get_denoise_function(in_dim_x, cond_ext.shape[1], True,
                                          device=device, model_type="mlp")
        model = Model(denoise_fn=denoise_fn, hid_dim=in_dim_x, is_cond=True).to(device)
        model.load_state_dict(torch.load(f"ckpt/{ds}/trans/{RUN}_aprime/model.pt"))

        x = edm_sample(model.denoise_fn_D, len(fk_edge), in_dim_x, num_steps=100,
                       device=device, z_cond=cond_ext)
        x = x * 2 + mean_x.to(device)
        # decoder-input t-slot: t-nearest real token (irrelevant to generation/training; output t is fixed to t′)
        look, _, _, _C2 = build_token_lookup(ds, k=1)
        t_tok = look(tprime).astype(np.float32)
        full = np.concatenate([t_tok, x.float().cpu().numpy()], axis=1)
        syn_num, syn_cat = split_num_cat(full, info, num_inverse, cat_inverse)
        syn_df = recover_data(syn_num, syn_cat, info)
        syn_df.rename(columns={int(k): v for k, v in info["idx_name_mapping"].items()},
                      inplace=True)
        # condition-listening diagnostic: did the t-token follow T′ from the condition alone (no clamp!)
        dec_t = pd.to_numeric(syn_df["t_offset"], errors="coerce").to_numpy(float)
        gap = np.abs(dec_t - tprime)
        print(f"[aprime:{ds}] decoded t vs T′ |Δ| median {np.nanmedian(gap):.2f} days "
              f"(p90 {np.nanquantile(gap, .9):.2f} days) — decoder-input t-slot sanity (purified: t not generated)", flush=True)
        out_t = pd.Series(tprime)
    else:  # useg — latent t-token clamp
        look, tok, tv, C = build_token_lookup(ds)
        train_z, _, _, info, num_inverse, cat_inverse = get_input_generate(
            f"{ds}/trans", run=RUN, normalization="quantile")
        # round-trip check (gate)
        e_recon, e_look = roundtrip_check(look, tok, tv, info, num_inverse, cat_inverse)
        print(f"[rt:{ds}] VAE reconstruction |Δt| median {np.median(e_recon):.2f} days / "
              f"lookup-token substitution |Δt| median {np.median(e_look):.2f} days "
              f"(p90 {np.quantile(e_look, .9):.2f} days)", flush=True)

        # skeleton → per-node T′ (assign each account's sorted T′ to its nodes in order)
        _SKEL_USED["path"] = os.environ.get("TIMEFIRST_SKELETON", f"{gdir}/skeleton_useg.csv")
        sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
        # Do not floor. The source contract has sub-day resolution, so flooring erases the
        # sub-day structure of the skeleton. int cast also truncates the fractional part, so
        # keep it as float.
        sk["t_offset"] = sk["t_offset"].astype(float)
        cnt_sk = sk.groupby(JOIN).size()
        uniq, cnt_fk = np.unique(fk_edge, return_counts=True)
        assert (cnt_sk.reindex(uniq).to_numpy() == cnt_fk).all(), "node count ≠ skeleton N′"
        tprime = np.empty(len(fk_edge))
        by_acc = {a: g["t_offset"].to_numpy() for a, g in sk.groupby(JOIN)}
        fill = {a: 0 for a in by_acc}
        for i, a in enumerate(fk_edge):
            tprime[i] = by_acc[a][fill[a]]
            fill[a] += 1

        mean = train_z.mean(0)
        in_dim = train_z.shape[1]
        tgt_tok = look(tprime)                                   # [B, C] token space
        tgt_diff = (tgt_tok - mean[:C].numpy()) / 2              # diffusion space
        z_cond = torch.tensor(cond).float().to(device)

        denoise_fn = get_denoise_function(in_dim, z_cond.shape[1], True,
                                          device=device, model_type="mlp")
        model = Model(denoise_fn=denoise_fn, hid_dim=in_dim, is_cond=True).to(device)
        model.load_state_dict(torch.load(f"ckpt/{ds}/trans/{RUN}/model.pt"))

        x = sample_clamped(model.denoise_fn_D, len(fk_edge), in_dim, tgt_diff, C,
                           num_steps=100, device=device, z_cond=z_cond)
        x = x * 2 + mean.to(device)
        syn_num, syn_cat = split_num_cat(x.float().cpu().numpy(), info, num_inverse, cat_inverse)
        syn_df = recover_data(syn_num, syn_cat, info)
        syn_df.rename(columns={int(k): v for k, v in info["idx_name_mapping"].items()},
                      inplace=True)
        # whether the condition targeted the actual T′: report distance between decoded t and T′, then fix t to T′ per contract
        dec_t = pd.to_numeric(syn_df["t_offset"], errors="coerce").to_numpy(float)
        gap = np.abs(dec_t - tprime)
        print(f"[useg:{ds}] decoded t vs T′ |Δ| median {np.nanmedian(gap):.2f} days "
              f"(p90 {np.nanquantile(gap, .9):.2f} days)", flush=True)
        out_t = pd.Series(tprime)

    child = pd.DataFrame({"entity": fk_edge, "t_offset": out_t.to_numpy()})
    for c in syn_df.columns:
        if c not in ("t_offset", "trans_id", JOIN):
            child[c] = pd.to_numeric(syn_df[c], errors="coerce") if c != "cat_code" else \
                pd.to_numeric(syn_df[c], errors="coerce").round().astype("Int64")
    child = child.dropna().reset_index(drop=True)
    _b = {"useg": "posthoc", "aprime": "skel", "sreal": "native"}.get(arm, arm)  # normalize output name
    otag = f"{_b}-gn" if nmode == "gn" else _b
    child.to_csv(f"{gdir}/child_{otag}_rgcld.csv", index=False)
    stamp_child(f"{gdir}/child_{otag}_rgcld.csv", ds=ds, arm=otag, model="rgcld",
                skeleton=_SKEL_USED["path"], code=[__file__], seed=seed)
    cnt = child.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_{otag}_rgcld.csv", index=False)
    tag = "(t=T′ fixed) " if arm in ("useg", "aprime") else ""
    print(f"[rgcld:{ds}:{otag}] child={child.shape} entities={child['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} {tag}→ {gdir}/child_{otag}_rgcld.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", required=True, choices=["sreal", "useg", "aprime"])
    ap.add_argument("--nmode", default="matched", choices=["matched", "gn"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    run(a.ds, a.treatment, a.seed, nmode=a.nmode)
