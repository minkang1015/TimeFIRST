"""TabularARGN adapter — contract interface. Family C.

Uses mostlyai-engine's functional API directly (split/analyze/encode/train/generate)
(the sklearn wrapper only supports fit-then-sample, so train/generate cannot be split).

2-model setup (same role split as RTF):
  parent model: flat TabularARGN — S columns only (for full synthesis)
  child model:  sequential TabularARGN — ctx=parent(S), tgt=child(t_offset + value columns)

Note: sample/generate natively support seed_data (fixed-column conditioning) and
ctx_data (context replacement) → so the PLUG arm (T teacher-force) and S=real fixing
are possible without surgery.

  venv/bin/python adapter.py train    --ds berka
  venv/bin/python adapter.py generate --ds berka --treatment base
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
JOIN = "account_id"

CFG = {  # same as the rtf adapter
    "berka":         dict(S=["frequency", "district_id_attr"], num=["log_amount", "log_balance"], cat="cat_code"),
    "berka_free":    dict(S=["frequency", "district_id_attr"], num=["log_amount", "log_balance"], cat="cat_code"),
    "coupon_free":   dict(S=["AGE", "SEX_ID", "PREF_NAME"],    num=["log_page", "log_cumpage"],   cat="cat_code"),
    "online_retail_free": dict(S=["Country"],                  num=["log_amount", "log_cumamt"],  cat=None),
    "sparkov_free":  dict(S=["age", "gender", "state"],        num=["log_amount", "log_cumamt"],  cat="cat_code"),
    "sparkov":       dict(S=["age", "gender", "state"],        num=["log_amount", "log_cumamt"],  cat="cat_code"),
    "berka_mia":     dict(S=["frequency", "district_id_attr"], num=["log_amount", "log_balance"], cat="cat_code"),
    "sparkov_mia":   dict(S=["age", "gender", "state"],        num=["log_amount", "log_cumamt"],  cat="cat_code"),
    "coupon_mia":    dict(S=["AGE", "SEX_ID", "PREF_NAME"],    num=["log_page", "log_cumpage"],   cat="cat_code"),
    "online_retail_mia": dict(S=["Country"],                   num=["log_amount", "log_cumamt"],  cat=None),
    "coupon":        dict(S=["AGE", "SEX_ID", "PREF_NAME"],    num=["log_page", "log_cumpage"],   cat="cat_code"),
    "online_retail": dict(S=["Country"],                       num=["log_amount", "log_cumamt"],  cat=None),
    "rossmann":      dict(S=["StoreType", "Assortment", "CompetitionDistance", "Promo2"],
                          num=["log_sales", "log_customers"], cat="cat_code"),
    "walmart":       dict(S=["Type", "Size", "Dept"],          num=["log_sales", "log_cumsales"], cat="cat_code"),
}



sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from core.provenance import stamp_child  # noqa: E402

# The skeleton path actually read. Recording a name guessed from convention lets the
# checker pass a wrong provenance, so record it at the point of reading. For arms that
# use no skeleton (base/native/sreal), pass None explicitly at stamp time — this
# prevents a leftover value from an earlier call in the same process being recorded.
_SKEL_USED = {"path": None}


def load(ds):
    cfg = CFG[ds]
    acc = pd.read_csv(f"{NEW}/data/{ds}/raw/account.csv")
    tr = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv")
    parent = acc[[JOIN] + cfg["S"]].copy()
    ccols = [JOIN, "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    child = tr[ccols].copy()
    child["t_offset"] = child["t_offset"].astype(float)
    if cfg["cat"]:
        child[cfg["cat"]] = child[cfg["cat"]].astype("category")
    return parent, child, cfg


def _ws(ds, which):
    return os.path.join(NEW, "models", ds, "tabularargn", which)  # single store


def _lift_seq_len_cap(cws, child, ds):
    """value_protection clips seq_len.max to ~99th pct (cap<real), so a long sequence from the g
    skeleton gets truncated at encode/generation (a few parents lose tail events → +skeleton's
    time-axis metrics diverge from other models). Keep value-column protection but restore only
    seq_len.max to the real max, so the skeleton (≤real) is held intact. Must be called right after
    analyze and just before encode, so encode's sequence truncation does not trigger."""
    import json as _json
    sp = os.path.join(cws, "ModelStore", "tgt-stats", "stats.json")
    st = _json.load(open(sp))
    rm = int(child.groupby(JOIN).size().max())
    old = (st.get("seq_len") or {}).get("max")
    if isinstance(st.get("seq_len"), dict) and (old is None or old < rm):
        st["seq_len"]["max"] = rm
        _json.dump(st, open(sp, "w"))
        print(f"[argn:{ds}] seq_len.max {old}->{rm} (value_protection clip lifted; prevents skeleton truncation)", flush=True)


def train(ds, seed, max_epochs, device):
    from mostlyai import engine

    engine.init_logging()
    engine.set_random_state(seed)
    parent, child, _ = load(ds)

    # parent model (flat, S only — key column dropped: not a modeling target)
    pws = _ws(ds, "parent")
    os.makedirs(pws, exist_ok=True)
    engine.split(tgt_data=parent.drop(columns=[JOIN]), workspace_dir=pws)
    engine.analyze(workspace_dir=pws)
    engine.encode(workspace_dir=pws)
    engine.train(workspace_dir=pws, max_epochs=max_epochs, device=device)
    print(f"[argn:{ds}] parent training done → {pws}", flush=True)

    # child model (sequential, ctx=parent)
    cws = _ws(ds, "child")
    os.makedirs(cws, exist_ok=True)
    engine.split(tgt_data=child, ctx_data=parent,
                 tgt_context_key=JOIN, ctx_primary_key=JOIN, workspace_dir=cws)
    engine.analyze(workspace_dir=cws)
    _lift_seq_len_cap(cws, child, ds)
    engine.encode(workspace_dir=cws)
    engine.train(workspace_dir=cws, max_epochs=max_epochs, device=device)
    print(f"[argn:{ds}] child training done → {cws}", flush=True)


def _ntrue(ds):
    """Real event count per entity (the N-conditioning feature n_true)."""
    tr = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv")
    return tr.groupby(JOIN).size().rename("n_true")


def load_ncond(ds):
    """N-conditioned variant: add the real count n_true as a conditioning feature to the parent (S=real).
    Adapts to ARGN the same situation as structure-input models (RDBDiff, etc.) receiving the real N via the graph."""
    parent, child, cfg = load(ds)
    nt = _ntrue(ds)
    parent = parent.merge(nt, left_on=JOIN, right_index=True, how="left")
    parent["n_true"] = parent["n_true"].fillna(0).astype(int)
    return parent, child, cfg


def train_ncond(ds, seed, max_epochs, device):
    """N-conditioned child retraining: ctx=parent⊕n_true → child_ncond workspace.
    In §5.3 the parent model is S=real fixed, so it needs no retraining — only the child is retrained with the count condition added."""
    from mostlyai import engine

    engine.init_logging()
    engine.set_random_state(seed)
    parent, child, _ = load_ncond(ds)
    cws = _ws(ds, "child_ncond")
    os.makedirs(cws, exist_ok=True)
    engine.split(tgt_data=child, ctx_data=parent,
                 tgt_context_key=JOIN, ctx_primary_key=JOIN, workspace_dir=cws)
    engine.analyze(workspace_dir=cws)
    _lift_seq_len_cap(cws, child, ds)
    engine.encode(workspace_dir=cws)
    engine.train(workspace_dir=cws, max_epochs=max_epochs, device=device)
    print(f"[argn:{ds}] N-conditioned child training done → {cws}", flush=True)


def generate_ncond(ds, seed, device):
    """§5.3 left (in-distribution given-N): condition on parent⊕real n_true and force the
    sequence length to the real N (seed row count → truncate at N′). The model places time itself.
    Thanks to the n_true condition, the length model targets the real N, so it is more natural than selftime."""
    from mostlyai import engine

    engine.init_logging()
    engine.set_random_state(seed)
    parent, child, cfg = load_ncond(ds)
    gdir = f"{NEW}/data/{ds}/generating"
    cws = _ws(ds, "child_ncond")

    _SKEL_USED["path"] = f"{gdir}/skeleton_useg.csv"
    sk = pd.read_csv(_SKEL_USED["path"])
    sk = sk.sort_values([JOIN, "seq"] if "seq" in sk.columns else [JOIN, "t_offset"])
    seed_df = sk[[JOIN]].copy()  # force count only (no t_offset → the model generates the time)
    import json as _json
    _st = _json.load(open(os.path.join(cws, "ModelStore", "tgt-stats", "stats.json")))
    _cap = int(_st.get("seq_len", {}).get("max", 10**9))
    seed_df = seed_df.groupby(JOIN, group_keys=False).head(_cap).reset_index(drop=True)
    nprime = seed_df.groupby(JOIN).size()

    engine.generate(workspace_dir=cws, ctx_data=parent, seed_data=seed_df, device=device)
    syn = pd.read_parquet(os.path.join(cws, "SyntheticData"))
    syn["__i"] = syn.groupby(JOIN).cumcount()
    syn = syn[syn["__i"] < syn[JOIN].map(nprime)].drop(columns="__i").reset_index(drop=True)

    synth = syn.rename(columns={JOIN: "entity"}).copy()
    synth["t_offset"] = pd.to_numeric(synth["t_offset"], errors="coerce").clip(lower=0)
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    if cfg["cat"]:
        synth[cfg["cat"]] = pd.to_numeric(synth[cfg["cat"]], errors="coerce").round().astype("Int64")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"]).reset_index(drop=True)

    synth.to_csv(f"{gdir}/child_ncond_tabularargn.csv", index=False)
    stamp_child(f"{gdir}/child_ncond_tabularargn.csv", ds=ds, arm="ncond", model="tabularargn",
                skeleton=_SKEL_USED["path"], code=[__file__], seed=seed)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_ncond_tabularargn.csv", index=False)
    ok = int((cnt.set_index("entity")["N"].reindex(nprime.index).fillna(0).astype(int) == nprime).sum())
    print(f"[argn:{ds}:ncond] child={synth.shape} entities={synth['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} count_match={ok}/{len(nprime)} "
          f"→ {gdir}/child_ncond_tabularargn.csv", flush=True)


def generate_base(ds, seed, device):
    """BASE (full synthesis): the parent model generates S′ → the child generates a sequence conditioned on S′."""
    from mostlyai import engine

    engine.init_logging()
    engine.set_random_state(seed)
    parent, _, cfg = load(ds)

    pws, cws = _ws(ds, "parent"), _ws(ds, "child")
    engine.generate(workspace_dir=pws, sample_size=len(parent), device=device)
    gp = pd.read_parquet(os.path.join(pws, "SyntheticData"))
    gp.insert(0, JOIN, range(len(gp)))

    engine.generate(workspace_dir=cws, ctx_data=gp, device=device)
    syn = pd.read_parquet(os.path.join(cws, "SyntheticData"))

    synth = syn.rename(columns={JOIN: "entity"}).copy()
    synth["t_offset"] = pd.to_numeric(synth["t_offset"], errors="coerce").clip(lower=0)
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    if cfg["cat"]:
        synth[cfg["cat"]] = pd.to_numeric(synth[cfg["cat"]], errors="coerce").round().astype("Int64")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"]).reset_index(drop=True)

    gdir = f"{NEW}/data/{ds}/generating"
    gp.rename(columns={JOIN: "entity"}).to_csv(f"{gdir}/parent_base_tabularargn.csv", index=False)
    synth.to_csv(f"{gdir}/child_base_tabularargn.csv", index=False)
    stamp_child(f"{gdir}/child_base_tabularargn.csv", ds=ds, arm="base", model="tabularargn",
                skeleton=None, code=[__file__], seed=seed)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_base_tabularargn.csv", index=False)
    print(f"[argn:{ds}:base] child={synth.shape} mean_count={cnt['N'].mean():.2f} "
          f"→ {gdir}/*_base_tabularargn.csv", flush=True)


def generate_sreal(ds, seed, device):
    """S=real fixed arm (PROTOCOL §1): give the real parent as ctx_data and generate only the child (native)."""
    from mostlyai import engine

    engine.init_logging()
    engine.set_random_state(seed)
    parent, _, cfg = load(ds)

    engine.generate(workspace_dir=_ws(ds, "child"), ctx_data=parent, device=device)
    syn = pd.read_parquet(os.path.join(_ws(ds, "child"), "SyntheticData"))

    synth = syn.rename(columns={JOIN: "entity"}).copy()
    synth["t_offset"] = pd.to_numeric(synth["t_offset"], errors="coerce").clip(lower=0)
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    if cfg["cat"]:
        synth[cfg["cat"]] = pd.to_numeric(synth[cfg["cat"]], errors="coerce").round().astype("Int64")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"]).reset_index(drop=True)

    gdir = f"{NEW}/data/{ds}/generating"
    synth.to_csv(f"{gdir}/child_native_tabularargn.csv", index=False)
    stamp_child(f"{gdir}/child_native_tabularargn.csv", ds=ds, arm="native", model="tabularargn",
                skeleton=None, code=[__file__], seed=seed)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_native_tabularargn.csv", index=False)
    print(f"[argn:{ds}:sreal] child={synth.shape} entities={synth['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} → {gdir}/child_native_tabularargn.csv", flush=True)


def generate_useg(ds, seed, device, nmode="matched", ncond=False):
    """STX arm (PROTOCOL PLUG): S=real + inject g's T′ skeleton as seed_data (Family C).

    Native engine behavior (repo _tabular/generation.py):
      ① the seed column (t_offset) moves to the front of generation order — "T first" within a row, automatically
      ② each sequence's seed rows are forced as a prefix (per-step partial seed) → X is sampled conditioned on T′
      ③ after finishing, the seed values overwrite the first N′ steps of the output → output T ≡ T′ (assert below)
    The model may keep generating past N′, so truncate at N′ (count-fixing device).
    Training unmodified — uses the same child model as sreal, only the sampling branches.

    ncond=True: to match §5.3 right to the left (ncond own-time) with the same model, apply the
    skeleton to the N-conditioned child model (child_ncond) instead of base. The parent includes
    n_true (load_ncond) and the output is child_useg-ncond_tabularargn.csv. This way the arrow goes
    ncond-model self-time → ncond-model skeleton — same model, so the cs·lg comparison reflects only
    the difference in time source (𝒞_E rigor).
    """
    from mostlyai import engine

    engine.init_logging()
    engine.set_random_state(seed)
    parent, child, cfg = load_ncond(ds) if ncond else load(ds)
    cws = _ws(ds, "child_ncond" if ncond else "child")

    gdir = f"{NEW}/data/{ds}/generating"
    ntag = ("" if nmode == "matched" else f"-{nmode}") + ("-ncond" if ncond else "")
    _SKEL_USED["path"] = os.environ.get(
        "TIMEFIRST_SKELETON", f"{gdir}/skeleton_useg{'' if nmode == 'matched' else '_n' + nmode}.csv")
    sk = pd.read_csv(_SKEL_USED["path"])
    sk = sk.sort_values([JOIN, "seq"] if "seq" in sk.columns else [JOIN, "t_offset"])
    seed_df = sk[[JOIN, "t_offset"]].copy()
    # If the training t_offset is integer (day units), floor the skeleton's intra-day jitter (fractional
    # part) — the engine restores an integer column (min_decimal=0), so a fractional seed is rejected on
    # cast during overwrite. No information loss (no hour).
    if (child["t_offset"] % 1 == 0).all():
        seed_df["t_offset"] = np.floor(seed_df["t_offset"]).astype("int64")
    else:
        seed_df["t_offset"] = seed_df["t_offset"].astype(float)
    # Pre-truncate in the adapter any seed exceeding the model's trained sequence-length cap
    # (including the value_protection clip). The engine's own truncation branch
    # (generation.py:893 groupby.apply) excludes the group column from the result in this venv's
    # pandas and raises KeyError, so prevent that branch from firing (repo-unmodified principle).
    import json as _json
    _st = _json.load(open(os.path.join(cws, "ModelStore", "tgt-stats", "stats.json")))
    _cap = int(_st.get("seq_len", {}).get("max", 10**9))
    _before = len(seed_df)
    seed_df = seed_df.groupby(JOIN, group_keys=False).head(_cap).reset_index(drop=True)
    if len(seed_df) < _before:
        print(f"[argn:{ds}:useg] seed pre-truncation: model seq_len_max={_cap}, {_before - len(seed_df)} rows truncated", flush=True)
    nprime = seed_df.groupby(JOIN).size()

    engine.generate(workspace_dir=cws, ctx_data=parent, seed_data=seed_df, device=device)
    syn = pd.read_parquet(os.path.join(cws, "SyntheticData"))

    # N′ truncation: keep only the first N′ steps of each sequence (preserving generation order)
    syn["__i"] = syn.groupby(JOIN).cumcount()
    syn = syn[syn["__i"] < syn[JOIN].map(nprime)].drop(columns="__i").reset_index(drop=True)

    # Check ①: output T ≡ skeleton T′
    out_t = pd.to_numeric(syn["t_offset"], errors="coerce").to_numpy()
    chk = syn.assign(t=out_t).groupby(JOIN)["t"].apply(lambda s: np.sort(s.to_numpy()))
    ref = seed_df.groupby(JOIN)["t_offset"].apply(lambda s: np.sort(s.to_numpy()))
    bad = [k for k in ref.index if not np.allclose(chk.loc[k], ref.loc[k], atol=1e-6)]
    assert not bad, f"{len(bad)} accounts with T′ mismatch (e.g. {bad[:3]})"

    synth = syn.rename(columns={JOIN: "entity"}).copy()
    synth["t_offset"] = pd.to_numeric(synth["t_offset"], errors="coerce").clip(lower=0)
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    if cfg["cat"]:
        synth[cfg["cat"]] = pd.to_numeric(synth[cfg["cat"]], errors="coerce").round().astype("Int64")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"]).reset_index(drop=True)

    synth.to_csv(f"{gdir}/child_skel{ntag}_tabularargn.csv", index=False)
    stamp_child(f"{gdir}/child_skel{ntag}_tabularargn.csv", ds=ds, arm=f"skel{ntag}", model="tabularargn",
                skeleton=_SKEL_USED["path"], code=[__file__], seed=seed)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_skel{ntag}_tabularargn.csv", index=False)
    print(f"[argn:{ds}:useg{ntag}] child={synth.shape} entities={synth['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} (T≡T′ check passed) → {gdir}/child_skel{ntag}_tabularargn.csv", flush=True)


def generate_selftime(ds, seed, device):
    """Real-N forced + own time (§5.3 left, the 'model itself given the count' baseline).

    Reuse useg's count-forcing device (seed row count → force N′ + truncate at N′), but do not put
    t_offset in the seed. That is, seed_df = N′ rows holding JOIN only → the engine forces each
    sequence to N′ rows while the model generates t_offset and values itself (own time). The matched
    skeleton holds the real N, so the count is fixed to real-N and only the time placement is the
    comparison target against useg (g skeleton). Since time is not seeded, there is no T≡T′ check (useg)."""
    from mostlyai import engine

    engine.init_logging()
    engine.set_random_state(seed)
    parent, child, cfg = load(ds)

    gdir = f"{NEW}/data/{ds}/generating"
    _SKEL_USED["path"] = f"{gdir}/skeleton_useg.csv"
    sk = pd.read_csv(_SKEL_USED["path"])
    sk = sk.sort_values([JOIN, "seq"] if "seq" in sk.columns else [JOIN, "t_offset"])
    seed_df = sk[[JOIN]].copy()  # force count only (no t_offset → the model generates the time)

    # Same length-cap pre-truncation as useg (avoids the engine's own truncation-branch KeyError)
    import json as _json
    _st = _json.load(open(os.path.join(_ws(ds, "child"), "ModelStore", "tgt-stats", "stats.json")))
    _cap = int(_st.get("seq_len", {}).get("max", 10**9))
    seed_df = seed_df.groupby(JOIN, group_keys=False).head(_cap).reset_index(drop=True)
    nprime = seed_df.groupby(JOIN).size()

    engine.generate(workspace_dir=_ws(ds, "child"), ctx_data=parent, seed_data=seed_df, device=device)
    syn = pd.read_parquet(os.path.join(_ws(ds, "child"), "SyntheticData"))

    # N′ truncation: keep only the first N′ steps of each sequence (the model may keep generating past N′)
    syn["__i"] = syn.groupby(JOIN).cumcount()
    syn = syn[syn["__i"] < syn[JOIN].map(nprime)].drop(columns="__i").reset_index(drop=True)

    synth = syn.rename(columns={JOIN: "entity"}).copy()
    synth["t_offset"] = pd.to_numeric(synth["t_offset"], errors="coerce").clip(lower=0)
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    if cfg["cat"]:
        synth[cfg["cat"]] = pd.to_numeric(synth[cfg["cat"]], errors="coerce").round().astype("Int64")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"]).reset_index(drop=True)

    synth.to_csv(f"{gdir}/child_realN-own_tabularargn.csv", index=False)
    stamp_child(f"{gdir}/child_realN-own_tabularargn.csv", ds=ds, arm="realN-own", model="tabularargn",
                skeleton=_SKEL_USED["path"], code=[__file__], seed=seed)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_realN-own_tabularargn.csv", index=False)
    # Count-forcing check: does output N match the real N′ (did the engine force the seed row count)
    ok = int((cnt.set_index("entity")["N"].reindex(nprime.index).fillna(0).astype(int) == nprime).sum())
    print(f"[argn:{ds}:selftime] child={synth.shape} entities={synth['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} count_match={ok}/{len(nprime)} "
          f"→ {gdir}/child_realN-own_tabularargn.csv", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "generate"])
    ap.add_argument("--ds", required=True, choices=list(CFG))
    ap.add_argument("--treatment", default="base", choices=["base", "sreal", "useg", "selftime", "ncond", "ncondskel"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--nmode", default="matched", choices=["matched", "free", "gn"])
    a = ap.parse_args()
    if a.cmd == "train":
        if a.treatment == "ncond":
            train_ncond(a.ds, a.seed, a.epochs, a.device)
        else:
            train(a.ds, a.seed, a.epochs, a.device)
    elif a.treatment == "useg":
        generate_useg(a.ds, a.seed, a.device, a.nmode)
    elif a.treatment == "selftime":
        generate_selftime(a.ds, a.seed, a.device)
    elif a.treatment == "ncond":
        generate_ncond(a.ds, a.seed, a.device)
    elif a.treatment == "ncondskel":
        generate_useg(a.ds, a.seed, a.device, ncond=True)
    elif a.treatment == "sreal":
        generate_sreal(a.ds, a.seed, a.device)
    else:
        generate_base(a.ds, a.seed, a.device)


if __name__ == "__main__":
    main()
