"""ClavaDDPM STX arms — sreal (comparison arm) / useg (RePaint clamp). Family A.

Repo unmodified: load the training artifacts (cluster_ckpt + model ckpt) and call their child
generation function (conditional_sampling_by_group_size) as-is, injecting at only two points —
  ① count: patch sample_from_dict with a skeleton-N′ queue (useg)
  ② T: patch diffusion.conditional_sample with the RePaint clamp version (useg)
     each step, inject "T′ (normalized) noised to that step's level" into the t_offset dimension, exact paste at the end.
sreal uses neither patch — the published flow with real parent labels (the S=real conditioning arm).

  venv/bin/python stx_treatment.py --ds berka --treatment useg
Output: new/data/{ds}/generating/{child,counts}_{arm}_clavaddpm.csv
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.join(HERE, "repo")
sys.path.insert(0, REPO)
JOIN = "account_id"



sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from core.provenance import stamp_child  # noqa: E402

# Skeleton path actually read. Recording a name-guessed path would let the checker pass a
# wrong provenance, so we record it at the exact point where the file is read.
_SKEL_USED = {"path": None}


def load_ckpts(ds, ckpt_name="account_trans_ckpt.pkl"):
    ws = os.path.join(HERE, "work", ds, "workspace", f"{ds}_clava")
    cl = pickle.load(open(os.path.join(ws, "cluster_ckpt.pkl"), "rb"))
    child = pickle.load(open(os.path.join(ws, "models", ckpt_name), "rb"))
    cfg = json.load(open(os.path.join(HERE, "work", ds, "config.json")))
    return cl, child, cfg


def time_label_sampler(cl, nbins=12, alpha=1.0, seed=11):
    """p̂(row_label | parent_label, time_bin) — counted from the training clustering artifact (no extra training).

    An empirical distribution to tie T′ to ClavaDDPM's native conditioning channel, the cluster label.
    Since labels are assigned per child row at training time, counting the real (parent_label, t_bin)
    row-label distribution lets us give different labels (= different regimes) depending on the time
    within an account. Laplace α smoothing; unobserved cells fall back to the (parent_label) marginal.
    Returns: sample(parent_label, t_values)->labels
    """
    tr = cl["tables"]["trans"]["df"]
    acc = cl["tables"]["account"]["df"]
    ycol = [c for c in tr.columns if c.endswith("_cluster")][0]
    plab_map = acc.set_index(JOIN)[ycol].astype(float).astype(int)
    row_lab = tr[ycol].astype(float).astype(int).to_numpy()
    par_lab = tr[JOIN].map(plab_map).to_numpy()
    tvals = tr["t_offset"].to_numpy(float)
    edges = np.quantile(tvals, np.linspace(0, 1, nbins + 1))[1:-1]
    bins = np.digitize(tvals, edges)
    K = int(row_lab.max()) + 1
    cnt = np.zeros((int(par_lab.max()) + 1, nbins, K))
    for pl, b, rl in zip(par_lab, bins, row_lab):
        cnt[pl, b, rl] += 1
    marg = np.zeros((cnt.shape[0], K))
    for pl in range(cnt.shape[0]):
        marg[pl] = cnt[pl].sum(0)
    rng = np.random.default_rng(seed)

    def sample(parent_label, t_arr):
        out = np.empty(len(t_arr), dtype=int)
        for i, t in enumerate(t_arr):
            b = int(np.digitize([t], edges)[0])
            c = cnt[parent_label, b]
            if c.sum() < 1:
                c = marg[parent_label]
            p = (c + alpha) / (c + alpha).sum()
            out[i] = rng.choice(K, p=p)
        return out

    return sample


def clamped_conditional_sample(diffusion, known_norm_t, tcol, clean=False):
    """RePaint clamp version of conditional_sample — copy of the original loop (tab_ddpm) + t_offset injection.

    known_norm_t: [B] T′ in normalized (quantile) space. tcol: index of the t_offset column in the gaussian block.
    clean=False: each step inject T′ noised to that step's level (RePaint — for useg/no-retraining)
    clean=True : each step fix a clean T′ (A′ — for the model where t was observed during training)
    """
    import torch

    def _sample(ys, model_kwargs=None, cond_fn=None):
        device = diffusion.log_alpha.device
        b = len(ys)
        z_norm = torch.randn((b, diffusion.num_numerical_features), device=device)
        has_cat = diffusion.num_classes[0] != 0
        log_z = torch.zeros((b, 0), device=device).float()
        if has_cat:
            uniform_logits = torch.zeros((b, len(diffusion.num_classes_expanded)), device=device)
            log_z = diffusion.log_sample_categorical(uniform_logits)

        known = torch.zeros((b, diffusion.num_numerical_features), device=device)
        known[:, tcol] = torch.as_tensor(known_norm_t, device=device, dtype=known.dtype)

        out_dict = {"y": ys.long().to(device)}
        # no_grad: the original loop accumulates a 1000-step graph and is memory-heavy on 12k batches — the clamp
        # version blocks it explicitly (classifier-guidance cond_fn locally restores grad via torch.enable_grad(), so no effect)
        with torch.no_grad():
            for i in reversed(range(0, diffusion.num_timesteps)):
                t = torch.full((b,), i, device=device, dtype=torch.long)
                if clean:  # A′: observed condition as-is (same usage as training)
                    z_norm[:, tcol] = known[:, tcol]
                else:  # RePaint: T′ noised to the current step's level (same blur as the other cells)
                    noised = diffusion.gaussian_q_sample(known, t)
                    z_norm[:, tcol] = noised[:, tcol]
                model_out = diffusion._denoise_fn(
                    torch.cat([z_norm, log_z], dim=1).float(), t, **out_dict)
                model_out_num = model_out[:, :diffusion.num_numerical_features]
                model_out_cat = model_out[:, diffusion.num_numerical_features:]
                z_norm = diffusion.gaussian_p_sample(
                    model_out_num, z_norm, t, clip_denoised=False,
                    model_kwargs=model_kwargs, cond_fn=cond_fn)["sample"]
                if has_cat:
                    log_z = diffusion.p_sample(model_out_cat, log_z, t, out_dict)

        z_norm[:, tcol] = known[:, tcol]  # ② final exact paste → output T ≡ T′
        z_ohe = torch.exp(log_z).round()
        z_cat = log_z
        if has_cat:
            from tab_ddpm.gaussian_multinomial_diffsuion import ohe_to_categories
            z_cat = ohe_to_categories(z_ohe, diffusion.num_classes)
        sample = torch.cat([z_norm, z_cat], dim=1).cpu()
        return sample, out_dict

    return _sample


def run(ds, arm, seed, nmode="matched"):
    otag = "" if nmode == "matched" else f"-n{nmode}"
    import torch
    import pipeline_utils as pu

    torch.manual_seed(seed)
    np.random.seed(seed)

    if arm.startswith("aprime"):
        # pickle gotcha: training via running aprime_train.py directly saves the class under __main__
        # → the loading process must alias it into its own __main__ to find it
        import __main__
        import aprime_train
        __main__.APrimeDiffusion = aprime_train.APrimeDiffusion
        cl, child_ckpt, cfg = load_ckpts(ds, "account_trans_aprime_ckpt.pkl")
    else:
        cl, child_ckpt, cfg = load_ckpts(ds)
    tables = cl["tables"]
    size_dicts = cl["all_group_lengths_prob_dicts"][("account", "trans")]
    di = child_ckpt["df_info"]
    dataset = child_ckpt["dataset"]
    y_col = di["y_col"]

    parent = tables["account"]["df"].sort_values(JOIN).reset_index(drop=True)
    acc_ids = parent[JOIN].astype(int).to_numpy()
    labels = parent[y_col].astype(float).astype(int).tolist()

    # child training df (id-dropped) — the real reference argument to conditional_sampling_by_group_size
    child_df = tables["trans"]["df"]
    child_df = child_df.drop(columns=[c for c in child_df.columns if "_id" in c])

    gdir = f"{NEW}/data/{ds}/generating"

    if arm in ("useg", "useg_lbl", "aprime", "aprime_ot"):
        if arm == "aprime_ot":  # ORACLE-T: T′ = real timestamp (diagnostic to separate conditioning cost vs g blame)
            raw = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv")[[JOIN, "t_offset"]]
            raw = raw.sort_values([JOIN, "t_offset"]).reset_index(drop=True)
            raw["seq"] = raw.groupby(JOIN).cumcount()
            sk = raw
        else:
            _SKEL_USED["path"] = os.environ.get(
                "TIMEFIRST_SKELETON", f"{gdir}/skeleton_useg{'' if nmode == 'matched' else '_n' + nmode}.csv")
            sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
        # floor only for datasets whose contract t_offset is integer days (grid align). Datasets with
        # live time resolution (e.g. online_retail_calendar, t_offset=fractional days) lose the entire
        # sub-day phase if floored, so keep them — real lives on that grid, so fit/gen/eval stay on the same grid.
        if float(np.nanmax(np.abs(sk["t_offset"].to_numpy(float) % 1.0))) < 1e-9:
            sk["t_offset"] = np.floor(sk["t_offset"]).astype(int)
        nprime = sk.groupby(JOIN).size().reindex(acc_ids)
        assert not nprime.isna().any(), "account missing from the skeleton"
        nprime = nprime.astype(int).tolist()

        # T′ → normalized space (QuantileTransformer is column-independent — dummy columns get the median)
        tcol = list(di["num_cols"]).index("t_offset")
        nfeat = dataset.X_num["train"].shape[1]
        raw_med = np.nanmedian(child_df[di["num_cols"]].to_numpy(float), axis=0)
        t_all = sk["t_offset"].to_numpy(float)  # concat in account-sorted order (same order as ys construction)
        raw = np.tile(np.concatenate([raw_med, np.zeros(nfeat - len(raw_med))]), (len(t_all), 1))
        raw[:, tcol] = t_all
        known_norm_t = dataset.num_transform.transform(raw)[:, tcol]

        # useg_lbl: assign per-row labels to match T′ time bins (tie T′ into the native label channel)
        row_labels = None
        if arm == "useg_lbl":
            lab_sampler = time_label_sampler(cl)
            plab = dict(zip(acc_ids, labels))
            parts = []
            for a, g in sk.groupby(JOIN):
                parts.append(lab_sampler(plab[int(a)], g["t_offset"].to_numpy(float)))
            row_labels = np.concatenate(parts)
            assert len(row_labels) == len(t_all)

        # patch ①: count = N′ queue (membership always true to pass the published guard)
        queue = list(nprime)
        pu_sample_orig = pu.sample_from_dict
        pu.sample_from_dict = lambda prob_dict: queue.pop(0)

        class AlwaysIn(dict):
            def __contains__(self, k):
                return True
        size_dicts_arm = AlwaysIn(size_dicts)

        # patch ②: clamp sampler (batch chunks follow the ys construction order → offset slice)
        offset = {"i": 0}
        orig_cs = child_ckpt["diffusion"].conditional_sample

        def cs_sliced(ys, model_kwargs=None, cond_fn=None):
            b = len(ys)
            s = offset["i"]
            offset["i"] += b
            if row_labels is not None:  # useg_lbl: tie T′ into the label channel (per-row substitution)
                import torch as _t
                ys = _t.tensor(row_labels[s:s + b].reshape(-1, 1), requires_grad=False)
                model_kwargs = {"y": ys}
            fn = clamped_conditional_sample(child_ckpt["diffusion"], known_norm_t[s:s + b], tcol,
                                            clean=arm.startswith("aprime"))
            return fn(ys, model_kwargs=model_kwargs, cond_fn=cond_fn)

        child_ckpt["diffusion"].conditional_sample = cs_sliced
    elif arm == "selftime":
        # forced real-N + own timestamps (§5.3 left): fix only the count via the N′ queue (patch ①), skip clamp (patch ②).
        # → t_offset is generated by the model's diffusion (own timestamps); only the count is controlled to real-N.
        _SKEL_USED["path"] = f"{gdir}/skeleton_useg.csv"
        sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
        nprime = sk.groupby(JOIN).size().reindex(acc_ids)
        assert not nprime.isna().any(), "account missing from the skeleton"
        nprime = nprime.astype(int).tolist()
        queue = list(nprime)
        pu_sample_orig = pu.sample_from_dict
        pu.sample_from_dict = lambda prob_dict: queue.pop(0)

        class AlwaysIn(dict):
            def __contains__(self, k):
                return True
        size_dicts_arm = AlwaysIn(size_dicts)
    else:  # sreal — published as-is (real parent label conditioning)
        size_dicts_arm = size_dicts

    _, gen, sizes = pu.conditional_sampling_by_group_size(
        df=child_df, df_info=di, dataset=dataset,
        label_encoders=child_ckpt["label_encoders"],
        classifier=child_ckpt["classifier"], diffusion=child_ckpt["diffusion"],
        group_labels=labels, sample_batch_size=cfg["sampling"]["batch_size"],
        group_lengths_prob_dicts=size_dicts_arm, is_y_cond="none",
        classifier_scale=cfg["sampling"]["classifier_scale"])

    if arm in ("useg", "useg_lbl", "aprime", "aprime_ot"):
        pu.sample_from_dict = pu_sample_orig
        child_ckpt["diffusion"].conditional_sample = orig_cs
        assert offset["i"] == len(t_all), f"clamp consumption mismatch {offset['i']} vs {len(t_all)}"
    elif arm == "selftime":
        pu.sample_from_dict = pu_sample_orig  # restore only the count patch (clamp not applied)

    # assemble output (same contract as adapter.generate_base): gen columns '0..' = num_cols+cat_cols+y_col
    cols = list(di["num_cols"]) + list(di["cat_cols"]) + [y_col]
    gen.columns = cols
    out = pd.DataFrame()
    out["entity"] = np.repeat(acc_ids, sizes)
    out["t_offset"] = pd.to_numeric(gen["t_offset"], errors="coerce").to_numpy()
    for c in di["num_cols"]:
        if c != "t_offset":
            out[c] = pd.to_numeric(gen[c], errors="coerce").to_numpy()
    if "cat_code" in cols:
        K = int(pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv", usecols=["cat_code"])["cat_code"].max()) + 1
        out["cat_code"] = pd.to_numeric(gen["cat_code"], errors="coerce").round().clip(0, K - 1).astype(int)

    if arm in ("useg", "useg_lbl", "aprime", "aprime_ot"):
        # clean up quantile-inverse floating point — snap to the contract grid.
        # integer-day contract: round as-is. time-resolution contract (fractional days): snap to the
        # hour (1/24) grid to preserve the sub-day phase (integer rounding wipes the hour entirely).
        _skv = sk["t_offset"].to_numpy(float)
        _hourly = float(np.nanmax(np.abs(_skv % 1.0))) >= 1e-9
        if _hourly:
            # in 𝒞_R the timestamp is a condition, not a generated value. Quantile-inverse only maps
            # back to values present in the training set (off by up to a few hours at time resolution),
            # so restore the skeleton timestamps given as the condition — C1 holds by construction (§4.4).
            _seq = sk.sort_values([JOIN, "seq"]).groupby(JOIN)["t_offset"].apply(np.asarray)
            out["t_offset"] = np.concatenate([_seq.loc[a].astype(float) for a in acc_ids])
        else:
            out["t_offset"] = out["t_offset"].round().astype(int)  # clean up quantile-inverse floating point
        ref = sk.groupby(JOIN)["t_offset"].apply(lambda s: np.sort(s.to_numpy()))
        bad, maxd = 0, 0.0
        for e, g in out.groupby("entity"):
            got = np.sort(g["t_offset"].to_numpy())
            want = ref.loc[e]
            same = (len(got) == len(want)) and (
                np.allclose(got, want, rtol=0, atol=1e-6) if _hourly else np.array_equal(got, want))
            if not same:
                bad += 1
                if len(got) == len(want):
                    maxd = max(maxd, float(np.abs(got - want).max()))
        assert bad == 0, f"{bad} accounts with T′ mismatch (max |Δ|={maxd})"
    else:
        out["t_offset"] = out["t_offset"].clip(lower=0)

    out = out.dropna().reset_index(drop=True)
    # normalize output name: internal arm → standard name. useg(clamp)=posthoc, aprime=skel(operator), sreal=native
    oarm = {"sreal": "native", "useg": "posthoc", "useg_lbl": "posthoc-lbl",
            "aprime": "skel", "aprime_ot": "skel-oracle", "selftime": "realN-own"}.get(arm, arm)
    ootag = "" if nmode == "matched" else f"-{nmode}"
    out.to_csv(f"{gdir}/child_{oarm}{ootag}_clavaddpm.csv", index=False)
    stamp_child(f"{gdir}/child_{oarm}{ootag}_clavaddpm.csv", ds=ds, arm=f"{oarm}{ootag}",
                model="clavaddpm", skeleton=_SKEL_USED["path"], code=[__file__], seed=seed)
    cnt = out.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_{oarm}{ootag}_clavaddpm.csv", index=False)
    tag = "(T≡T′ check passed) " if arm in ("useg", "useg_lbl", "aprime", "aprime_ot") else ""
    print(f"[clava:{ds}:{arm}{otag}] child={out.shape} entities={out['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} {tag}→ {gdir}/child_{arm}{otag}_clavaddpm.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", required=True, choices=["sreal", "useg", "useg_lbl", "aprime", "aprime_ot", "selftime"])
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--nmode", default="matched", choices=["matched", "free", "gn"])
    a = ap.parse_args()
    run(a.ds, a.treatment, a.seed, a.nmode)
