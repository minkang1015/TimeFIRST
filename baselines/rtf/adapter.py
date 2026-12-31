"""REaLTabFormer adapter — contract interface.

Follows the official README usage:
  - parent model: fit with the join key (account_id) dropped
  - child sampling: drop the join key from input_df
  (Including it shifts the column-position prefix, so all encoder tokens
   become UNK and the conditioning no longer works.)

Run (dedicated venv):
  venv/bin/python adapter.py train    --ds berka [--epochs 50]
  venv/bin/python adapter.py generate --ds berka --treatment base [--seed 9]

Input:  new/data/{ds}/raw/{account,trans}.csv
Models: new/baselines/rtf/models/{ds}/{parent,child}/id*/
Output: new/data/{ds}/generating/{parent,child,counts}_{arm}_rtf.csv
"""
from __future__ import annotations

import argparse
import glob
import json as _json
import os
import sys
import random

import numpy as np
import pandas as pd

# repo defect: save() puts a PosixPath into config and json serialization raises
# TypeError. Work around with default=str (upstream #save issue).
_orig_dumps = _json.dumps
_json.dumps = lambda o, *a, **k: _orig_dumps(o, *a, **{**k, "default": str})

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
MODELS = os.path.join(NEW, "models")  # single store for final models: new/models/{ds}/rtf/

# Output filename suffix (--tag). Lets multiple seeds write to distinct files.
# e.g. --tag _s1 → child_sreal_rtf_s1.csv plus that file's provenance record.
# Attaching the suffix at generation time keeps
# the csv and its record always created together under the same name.
SUF = ""

# S = parent attributes (contract: same as S_fixed); num/cat = child value columns. t_offset is the child time column.
CFG = {
    "berka":         dict(S=["frequency", "district_id_attr"], num=["log_amount", "log_balance"], cat="cat_code"),
    "sparkov":       dict(S=["age", "gender", "state"],        num=["log_amount", "log_cumamt"],  cat="cat_code"),
    "coupon":        dict(S=["AGE", "SEX_ID", "PREF_NAME"],    num=["log_page", "log_cumpage"],   cat="cat_code"),
    "online_retail": dict(S=["Country"],                       num=["log_amount", "log_cumamt"],  cat=None),
    "rossmann":      dict(S=["StoreType", "Assortment", "CompetitionDistance", "Promo2"],
                          num=["log_sales", "log_customers"], cat="cat_code"),
    "walmart":       dict(S=["Type", "Size", "Dept"],          num=["log_sales", "log_cumsales"], cat="cat_code"),
    # Free-N variant: same column layout as the fixed variant. RTF serializes an
    # entity's entire event sequence into one context, so under natural N the
    # context-length limit binds — only online_retail_free is trainable (89%
    # fit within omax 4096; berka 3.7%, sparkov 6%, coupon 38.5% are structurally
    # excluded).
    "berka_free":         dict(S=["frequency", "district_id_attr"], num=["log_amount", "log_balance"], cat="cat_code"),
    "coupon_free":        dict(S=["AGE", "SEX_ID", "PREF_NAME"],    num=["log_page", "log_cumpage"],   cat="cat_code"),
    "online_retail_free": dict(S=["Country"],                       num=["log_amount", "log_cumamt"],  cat=None),
    "sparkov_free":       dict(S=["age", "gender", "state"],        num=["log_amount", "log_cumamt"],  cat="cat_code"),
}
JOIN = "account_id"



sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from core.provenance import stamp_child  # noqa: E402
from core import hparams  # noqa: E402
from core import timegrid  # noqa: E402

# Generation batch values come from a single place, core/hparams.py.
HP, TP = hparams.gen("rtf"), hparams.train("rtf")
GEN_BATCH, USEG_CHUNK = HP["gen_batch"], HP["useg_chunk"]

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
    # Feed time as integer grid units. Passing a float makes RTF truncate to 4
    # decimals, giving an 8.64-second grid that cannot represent second resolution.
    child["t_offset"] = timegrid.to_units(child["t_offset"], ds)
    if cfg["cat"]:
        child[cfg["cat"]] = child[cfg["cat"]].astype(int)
    return parent, child, cfg


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def _latest_exp(path):
    d = sorted(glob.glob(os.path.join(path, "id*")), key=os.path.getmtime)
    assert d, f"no saved model under {path}"
    return d[-1]


def train(ds, epochs, seed, device):
    from realtabformer import REaLTabFormer

    _seed_all(seed)
    parent, child, _ = load(ds)
    mdir = os.path.join(MODELS, ds, "rtf")
    os.makedirs(mdir, exist_ok=True)
    print(f"[train:{ds}] parent={parent.shape} child={child.shape} epochs={epochs}", flush=True)

    # Parent model — official pattern: drop the join key
    pm = REaLTabFormer(model_type="tabular", epochs=epochs, batch_size=TP["parent_batch_size"],
                       random_state=seed,
                       checkpoints_dir=os.path.join(mdir, "_pck"),
                       samples_save_dir=os.path.join(mdir, "_pss"))
    # gen_kwargs={} required: repo defect — if unset, fit calls sample(**None) internally → TypeError
    # save_full_every_epoch=0 required: a mid-training full save calls save() with experiment_id unset → AssertionError
    pm.fit(parent.drop(JOIN, axis=1), device=device, num_bootstrap=TP["num_bootstrap"], gen_kwargs={},
           save_full_every_epoch=0)
    pm.save(os.path.join(mdir, "parent"))

    # Child model — fit receives a df including the join key and drops it internally.
    # All values come from the fixed table in core/hparams.py.
    # The RTF repo is unmodified — REaLTabFormer(**training_args_kwargs) passes them to HF TrainingArguments.
    print(f"[rtf:{ds}] " + " ".join(f"{k}={v}" for k, v in TP.items()), flush=True)
    cm = REaLTabFormer(model_type="relational", epochs=epochs, random_state=seed,
                       batch_size=TP["child_batch_size"],
                       output_max_length=TP["output_max_length"],
                       gradient_checkpointing=TP["gradient_checkpointing"],
                       gradient_accumulation_steps=TP["gradient_accumulation_steps"],
                       parent_realtabformer_path=_latest_exp(os.path.join(mdir, "parent")),
                       checkpoints_dir=os.path.join(mdir, "_cck"),
                       samples_save_dir=os.path.join(mdir, "_css"))
    cm.fit(child, in_df=parent, join_on=JOIN, device=device, num_bootstrap=TP["num_bootstrap"], gen_kwargs={})
    cm.save(os.path.join(mdir, "child"))
    import shutil  # checkpoints are only for early-stop recovery — unneeded after final save (several GB of disk)
    for d in ("_pck", "_cck", "_pss", "_css"):
        shutil.rmtree(os.path.join(mdir, d), ignore_errors=True)
    print(f"[train:{ds}] saved → {mdir}/{{parent,child}} (checkpoints cleaned up)", flush=True)


def generate_base(ds, seed, gen_batch, device):
    """BASE arm (full synthesis): parent is also RTF-generated — official behavior for the published-consistency check."""
    from realtabformer import REaLTabFormer

    _seed_all(seed)
    parent, _, cfg = load(ds)
    mdir = os.path.join(MODELS, ds, "rtf")
    pm = REaLTabFormer.load_from_dir(_latest_exp(os.path.join(mdir, "parent")))
    cm = REaLTabFormer.load_from_dir(_latest_exp(os.path.join(mdir, "child")))

    gp = pm.sample(parent.shape[0], device=device)            # S columns only (trained without the join key)
    synth = cm.sample(input_unique_ids=gp.index, input_df=gp,  # ← input without join key: official pattern
                      gen_batch=gen_batch, device=device)

    synth = synth.reset_index().rename(columns={"index": "entity"})
    gp = gp.reset_index().rename(columns={"index": "entity"})
    synth["t_offset"] = timegrid.to_days(
        pd.to_numeric(synth["t_offset"], errors="coerce").clip(lower=0), ds)
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"])

    gdir = f"{NEW}/data/{ds}/generating"
    os.makedirs(gdir, exist_ok=True)
    gp[["entity"] + cfg["S"]].to_csv(f"{gdir}/parent_base_rtf{SUF}.csv", index=False)
    synth.to_csv(f"{gdir}/child_base_rtf{SUF}.csv", index=False)
    stamp_child(f"{gdir}/child_base_rtf{SUF}.csv", ds=ds, arm="base", model="rtf",
                skeleton=None, code=[__file__], seed=seed, gen_batch=gen_batch)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_base_rtf{SUF}.csv", index=False)
    print(f"[generate:{ds}:base] child={synth.shape} parents={len(gp)} "
          f"mean_count={cnt['N'].mean():.2f} → {gdir}/*_base_rtf.csv", flush=True)


def generate_sreal(ds, seed, gen_batch, device, shard=None):
    """S=real fixed arm (PROTOCOL §1): condition on the real parent (S_fixed) and generate only the child."""
    from realtabformer import REaLTabFormer

    if shard is not None:
        index, total = shard
        seed = int(np.random.SeedSequence([seed, index]).generate_state(1)[0])
    _seed_all(seed)
    parent, _, cfg = load(ds)
    if shard is not None:
        parent = parent.iloc[index::total]
    cm = REaLTabFormer.load_from_dir(_latest_exp(os.path.join(MODELS, ds, "rtf", "child")))

    synth = cm.sample(input_unique_ids=parent[JOIN],            # link by real account_id
                      input_df=parent.drop(JOIN, axis=1),       # S columns only (official pattern)
                      gen_batch=gen_batch, device=device)

    synth = synth.reset_index().rename(columns={"index": "entity"})
    synth["t_offset"] = timegrid.to_days(
        pd.to_numeric(synth["t_offset"], errors="coerce").clip(lower=0), ds)
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"])

    gdir = f"{NEW}/data/{ds}/generating"
    synth.to_csv(f"{gdir}/child_sreal_rtf{SUF}.csv", index=False)
    stamp_child(f"{gdir}/child_sreal_rtf{SUF}.csv", ds=ds, arm="sreal", model="rtf",
                skeleton=None, code=[__file__], seed=seed, gen_batch=gen_batch, shard=shard)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_sreal_rtf{SUF}.csv", index=False)
    print(f"[generate:{ds}:sreal] child={synth.shape} entities={synth['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} → {gdir}/child_sreal_rtf.csv", flush=True)


def _decode_tpieces(dec, ids, sep):
    """Piece-token id tuple → the real value that token actually represents (same path as the sampler output).

    A token string is "<column-name><sep><value-piece>", so take only the last
    piece and concatenate (inverse of data_utils' piece splitting). If there is
    more than one decimal point, keep only the first, like fix_multi_decimal.
    Returns None if unparsable.
    """
    s = "".join(str(dec["id2token"][i]).split(sep)[-1] for i in ids)
    if s.count(".") > 1:
        p = s.split(".")
        s = ".".join([p[0], "".join(p[1:])])
    try:
        return float(s)
    except ValueError:
        return None


def _tpiece_encoding(cm, child, sk_vals):
    """Machinery to translate a T′ integer into RTF piece-token ids.

    Encode all candidate integers with the same transform used at training
    (process_data + col_transform_data) to build a map 'representable integer →
    piece-id tuple'. token2id has cross-column string collisions (e.g. "47" exists
    in several columns), so always map from each column's id range in column_token_ids.
    Returns: (encodable_ints[np.ndarray], int→(id,...) dict, tpiece_positions{col_idx→piece_no})
    """
    from realtabformer.data_utils import SPECIAL_COL_SEP, process_data

    dec = cm.vocab["decoder"]
    # t_offset piece columns and their position in generation order: "..._t_offset_NN" within processed_columns
    tcols = [(i, c) for i, c in enumerate(cm.processed_columns) if "___t_offset_" in c]
    assert tcols, f"could not find t_offset piece columns: {cm.processed_columns}"
    val2id = {c: {dec["id2token"][i]: i for i in dec["column_token_ids"][c]} for _, c in tcols}

    # Encode candidates (fill other columns with the first real-data row as dummies —
    # we only care about the t pieces). Candidates are the union of values the skeleton
    # will force and values seen in training. Both are grid-unit integers (D1) — keeping
    # them integer routes through RTF's integer path (no digit limit), so the encoding
    # is lossless. Passing floats can fall into the 4-decimal path.
    cand = np.unique(np.concatenate([np.asarray(sk_vals, np.int64),
                                     child["t_offset"].to_numpy(np.int64)]))
    proto = child.drop(columns=[JOIN]).iloc[0]
    enc_df = pd.DataFrame({col: [proto[col]] * len(cand) for col in child.columns if col != JOIN})
    enc_df["t_offset"] = cand.astype(np.int64)   # keep integer (see comment above)
    out_df, _ = process_data(enc_df, col_transform_data=cm.col_transform_data)
    assert list(out_df.columns) == cm.processed_columns, "processed column order differs from training"

    # The dict key must be 'the value the token actually decodes to', not the candidate.
    # process_data is a lossy transform — it rounds by numeric_precision (=4) and truncates
    # the string by max_len. So feeding candidate 208.354167 yields a token representing only
    # "208.3542", and using the candidate as the forced value makes the output T and T′
    # structurally disagree (measured on online_retail: 17,255 of 18,284 rows mismatch →
    # all 417 accounts violated). The representable grid is the set of decoded values, so
    # keying by decoded value snaps onto the actual grid and T ≡ T′ holds exactly.
    enc_map = {}
    for r in range(len(cand)):
        ids = []
        for _, c in tcols:
            ids.append(val2id[c].get(out_df[c].iloc[r]))
        if all(i is not None for i in ids):
            v = _decode_tpieces(dec, tuple(ids), SPECIAL_COL_SEP)
            if v is not None:
                enc_map[v] = tuple(ids)
    encodable = np.array(sorted(enc_map))
    assert len(encodable), "no representable t_offset (transform/vocab mismatch)"
    tpos = {i: p for p, (i, _) in enumerate(tcols)}
    return encodable, enc_map, tpos


def generate_useg(ds, seed, gen_batch, device, nmode="matched", skeleton_path=None):
    """STX arm (PROTOCOL PLUG, Family C teacher-forcing): force-inject g's T′ as tokens.

    nmode="gn" uses a skeleton where g also resampled Ñ (skeleton_useg_ngn.csv) and tags the output -ngn.

    Keep RTF's own allow-list mechanism (_prefix_allowed_tokens_fn → col_idx_ids) intact and
    ① narrow the allow-list at the t_offset piece slot to a single T′ piece, ② narrow the row
    boundary ([BMEM]/[EOS]) slot to an N′ counter. No changes to training or repo code — just a
    sampler subclass injection. A T′ outside the vocabulary snaps to the nearest representable
    integer (count reported).
    """
    from realtabformer import REaLTabFormer
    from realtabformer.data_utils import SpecialTokens
    from realtabformer.rtf_sampler import RelationalSampler

    _seed_all(seed)
    parent, child, cfg = load(ds)
    cm = REaLTabFormer.load_from_dir(_latest_exp(os.path.join(MODELS, ds, "rtf", "child")))

    gdir = f"{NEW}/data/{ds}/generating"
    skf = "skeleton_useg_ngn.csv" if nmode == "gn" else "skeleton_useg.csv"
    _SKEL_USED["path"] = skeleton_path or os.environ.get("TIMEFIRST_SKELETON", f"{gdir}/{skf}")
    otag = "useg-ngn" if nmode == "gn" else "useg"
    sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])
    # Put the skeleton on the same grid-unit integers as the training encoding.
    sk["t_offset"] = timegrid.to_units(sk["t_offset"], ds)

    encodable, enc_map, tpos = _tpiece_encoding(cm, child, sk["t_offset"])
    # Snap: nearest representable value (grid = set of token decode values; see _tpiece_encoding comment).
    # The encoder resolution is 4 decimals, so under the day-unit contract the snap error is at
    # most 5e-5 day (≈4.3 s).
    pos = np.searchsorted(encodable, sk["t_offset"].to_numpy())
    pos = np.clip(pos, 0, len(encodable) - 1)
    lo = encodable[np.maximum(pos - 1, 0)]
    hi = encodable[pos]
    snapped = np.where(np.abs(sk["t_offset"] - lo) <= np.abs(hi - sk["t_offset"]), lo, hi)
    n_snap = int((snapped != sk["t_offset"].to_numpy()).sum())
    sk["t_forced"] = snapped

    # Forcing table aligned to input (parent) row order: forced[row][j] = piece-id tuple, nprime[row]
    acc_order = parent[JOIN].tolist()
    by_acc = {a: [enc_map[float(v)] for v in g["t_forced"]] for a, g in sk.groupby(JOIN)}
    forced = [by_acc.get(a, []) for a in acc_order]
    nprime = [len(f) for f in forced]
    assert all(n > 0 for n in nprime), "there is an account missing from the skeleton"

    dec = cm.vocab["decoder"]
    bmem_id = dec["token2id"][SpecialTokens.BMEM]
    emem_id = dec["token2id"][SpecialTokens.EMEM]
    eos_id = dec["token2id"][SpecialTokens.EOS]

    class STXRelationalSampler(RelationalSampler):
        """Teacher-forcing sampler that narrows the allow-list to δ (position math same as the original)."""

        def _prefix_allowed_tokens_fn(self, batch_id, input_ids):
            len_ids = len(input_ids)
            if len_ids <= 1:  # the [EOS] → [BOS] prefix region uses the original logic
                return self._get_relational_col_idx_ids(len_ids)
            idx = len_ids - 2
            period = self.col_size + 2
            row = idx // period
            col_idx = (idx % period) - 1
            if col_idx == -1:  # row boundary: [BMEM](continue) vs [EOS](stop) → decided by N′
                return [bmem_id] if row < self._nprime[batch_id] else [eos_id]
            if col_idx >= self.col_size:  # [EMEM]
                return [emem_id]
            p = self._tpos.get(col_idx)
            if p is not None and row < self._nprime[batch_id]:  # t_offset piece: δ-forced
                return [self._forced[batch_id][row][p]]
            return self.col_idx_ids[col_idx]  # X piece: original allow-list unchanged

    sampler = STXRelationalSampler(
        model_type=cm.model_type, model=cm.model, vocab=cm.vocab,
        processed_columns=cm.processed_columns, max_length=cm.relational_max_length,
        col_size=cm.relational_col_size, col_idx_ids=cm.col_idx_ids, columns=cm.columns,
        datetime_columns=cm.datetime_columns, column_dtypes=cm.column_dtypes,
        column_has_missing=cm.column_has_missing, drop_na_cols=cm.drop_na_cols,
        col_transform_data=cm.col_transform_data, in_col_transform_data=cm.in_col_transform_data,
        random_state=cm.random_state, device=device)
    sampler._tpos = tpos

    # Call in parent chunks. The forced injection has _prefix_allowed_tokens_fn use batch_id
    # directly as the row index into the forcing table (self._forced[batch_id]), but
    # sample_relational sorts/groups the input by related_num and then re-splits by gen_batch,
    # so batch_id is "position within a batch within a group". Thus batch_id == row index holds
    # only for 'one group + one batch'. Feeding everything as one batch satisfies that, but the
    # KV cache grows as batch×length and exhausts GPU memory (online_retail's 417 in
    # one batch). Calling per chunk keeps the
    # condition within each call while memory shrinks to chunk size. Since only the chunk's
    # forcing table is passed, index misalignment cannot arise at all.
    CH = USEG_CHUNK
    parts = []
    for i in range(0, len(parent), CH):
        sampler._forced = forced[i:i + CH]
        sampler._nprime = nprime[i:i + CH]
        pc = parent.iloc[i:i + CH]
        parts.append(sampler.sample_relational(
            input_unique_ids=pc[JOIN], input_df=pc.drop(JOIN, axis=1),
            gen_batch=len(pc), device=device))
        # Empty the cache between chunks — if the allocator carries cache across chunks it
        # fills GPU memory.
        import torch as _torch
        _torch.cuda.empty_cache()
        print(f"  [useg] {min(i + CH, len(parent))}/{len(parent)}", flush=True)
    synth = pd.concat(parts)

    synth = synth.reset_index().rename(columns={"index": "entity"})
    synth["t_offset"] = pd.to_numeric(synth["t_offset"], errors="coerce")
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    n_before = len(synth)
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"])
    n_drop = n_before - len(synth)

    # Check ①: output T ≡ forced T′ (multiset containment over rows excluding invalid drops + count report).
    # Compare values as-is — comparing after .astype(int) would truncate 208.354… to 208 under a
    # decimal-resolution contract and never match the forced value.
    # For this comparison to hold, t_forced must be a 'token-representable value'. Using the candidate
    # directly as the forced value causes total violation here due to the encoder's 4-decimal
    # resolution (measured on online_retail: all 417 accounts). _tpiece_encoding fixes it by taking
    # the grid as decoded values.
    # Force-injection reproduces the token exactly, so values must match exactly; round at 6 decimals
    # only to absorb parse error.
    _q = lambda v: np.round(np.asarray(v, float), 6)
    ref = sk.groupby(JOIN)["t_forced"].apply(lambda s: list(np.sort(_q(s))))
    bad = 0
    for e, g in synth.groupby("entity"):
        got = sorted(_q(g["t_offset"]).tolist())
        want = ref.get(e, [])
        cnt = pd.Series(want).value_counts().subtract(pd.Series(got).value_counts(), fill_value=0)
        if (cnt < 0).any():  # a non-forced time was produced → a real violation
            bad += 1
    assert bad == 0, f"{bad} accounts violate T′"

    # Do the checks on grid-unit integers, then convert back to day-unit floats (the contract) just before saving.
    synth["t_offset"] = timegrid.to_days(synth["t_offset"], ds)

    synth.to_csv(f"{gdir}/child_{otag}_rtf{SUF}.csv", index=False)
    stamp_child(f"{gdir}/child_{otag}_rtf{SUF}.csv", ds=ds, arm=otag, model="rtf",
                skeleton=_SKEL_USED["path"], code=[__file__], seed=seed, useg_chunk=USEG_CHUNK)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_{otag}_rtf{SUF}.csv", index=False)
    print(f"[generate:{ds}:{otag}] child={synth.shape} entities={synth['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} snap={n_snap} invalid_drop={n_drop} "
          f"(T≡T′ check passed) → {gdir}/child_{otag}_rtf.csv", flush=True)


def generate_selftime(ds, seed, gen_batch, device):
    """Real-N forced + own time (§5.3 left, the 'model itself given the count' baseline).

    Of useg's forcing machinery, keep only the row boundary ([BMEM]/[EOS]) narrowed to N′ and
    turn off t_offset piece forcing (emptying _tpos means the δ-forcing branch is never taken).
    So the count is fixed to the real N of the matched skeleton while the model produces time and
    values on its own. Same control condition as TabularARGN generate_selftime.

    Since time is not forced, neither the T≡T′ check nor the piece encoding (_tpiece_encoding) is needed.
    Per the protocol footnote, forcing given-N on an AR-family model can push the stop token outside
    the training distribution (off-policy) — note this when interpreting.
    """
    from realtabformer import REaLTabFormer
    from realtabformer.data_utils import SpecialTokens
    from realtabformer.rtf_sampler import RelationalSampler

    _seed_all(seed)
    parent, child, cfg = load(ds)
    cm = REaLTabFormer.load_from_dir(_latest_exp(os.path.join(MODELS, ds, "rtf", "child")))

    gdir = f"{NEW}/data/{ds}/generating"
    _SKEL_USED["path"] = f"{gdir}/skeleton_useg.csv"  # matched skeleton = real N
    sk = pd.read_csv(_SKEL_USED["path"]).sort_values([JOIN, "seq"])

    acc_order = parent[JOIN].tolist()
    by_acc = sk.groupby(JOIN).size().to_dict()
    nprime = [int(by_acc.get(a, 0)) for a in acc_order]
    assert all(n > 0 for n in nprime), "there is an account missing from the skeleton"

    dec = cm.vocab["decoder"]
    bmem_id = dec["token2id"][SpecialTokens.BMEM]
    emem_id = dec["token2id"][SpecialTokens.EMEM]
    eos_id = dec["token2id"][SpecialTokens.EOS]

    class NOnlyRelationalSampler(RelationalSampler):
        """Sampler that narrows only the row boundary to N′ (t and X keep the original allow-list)."""

        def _prefix_allowed_tokens_fn(self, batch_id, input_ids):
            len_ids = len(input_ids)
            if len_ids <= 1:
                return self._get_relational_col_idx_ids(len_ids)
            idx = len_ids - 2
            period = self.col_size + 2
            row = idx // period
            col_idx = (idx % period) - 1
            if col_idx == -1:  # row boundary: [BMEM](continue) vs [EOS](stop) → decided by N′
                return [bmem_id] if row < self._nprime[batch_id] else [eos_id]
            if col_idx >= self.col_size:  # [EMEM]
                return [emem_id]
            return self.col_idx_ids[col_idx]  # t and X all use the original allow-list

    sampler = NOnlyRelationalSampler(
        model_type=cm.model_type, model=cm.model, vocab=cm.vocab,
        processed_columns=cm.processed_columns, max_length=cm.relational_max_length,
        col_size=cm.relational_col_size, col_idx_ids=cm.col_idx_ids, columns=cm.columns,
        datetime_columns=cm.datetime_columns, column_dtypes=cm.column_dtypes,
        column_has_missing=cm.column_has_missing, drop_na_cols=cm.drop_na_cols,
        col_transform_data=cm.col_transform_data, in_col_transform_data=cm.in_col_transform_data,
        random_state=cm.random_state, device=device)

    # Call in chunks for the same reason as generate_useg (keep batch_id == row index + memory).
    CH = USEG_CHUNK
    parts = []
    for i in range(0, len(parent), CH):
        sampler._nprime = nprime[i:i + CH]
        pc = parent.iloc[i:i + CH]
        parts.append(sampler.sample_relational(
            input_unique_ids=pc[JOIN], input_df=pc.drop(JOIN, axis=1),
            gen_batch=len(pc), device=device))
        import torch as _torch
        _torch.cuda.empty_cache()
        print(f"  [selftime] {min(i + CH, len(parent))}/{len(parent)}", flush=True)
    synth = pd.concat(parts)

    synth = synth.reset_index().rename(columns={"index": "entity"})
    synth["t_offset"] = timegrid.to_days(
        pd.to_numeric(synth["t_offset"], errors="coerce").clip(lower=0), ds)
    for c in cfg["num"]:
        synth[c] = pd.to_numeric(synth[c], errors="coerce")
    keep = ["entity", "t_offset"] + cfg["num"] + ([cfg["cat"]] if cfg["cat"] else [])
    n_before = len(synth)
    synth = synth[keep].dropna(subset=["t_offset"] + cfg["num"])
    n_drop = n_before - len(synth)

    synth.to_csv(f"{gdir}/child_realN-own_rtf{SUF}.csv", index=False)
    stamp_child(f"{gdir}/child_realN-own_rtf{SUF}.csv", ds=ds, arm="realN-own", model="rtf",
                skeleton=_SKEL_USED["path"], code=[__file__], seed=seed, useg_chunk=USEG_CHUNK)
    cnt = synth.groupby("entity").size().rename("N").reset_index()
    cnt.to_csv(f"{gdir}/counts_realN-own_rtf{SUF}.csv", index=False)
    # Count-forcing check (same diagnostic as ARGN selftime): does output N match the real N′
    want = pd.Series(nprime, index=acc_order)
    got = cnt.set_index("entity")["N"].reindex(want.index).fillna(0).astype(int)
    ok = int((got == want).sum())
    print(f"[generate:{ds}:selftime] child={synth.shape} entities={synth['entity'].nunique()} "
          f"mean_count={cnt['N'].mean():.2f} count_match={ok}/{len(want)} invalid_drop={n_drop} "
          f"→ {gdir}/child_realN-own_rtf.csv", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "generate"])
    ap.add_argument("--ds", required=True, choices=list(CFG))
    ap.add_argument("--treatment", default="base",
                    choices=["base", "sreal", "useg", "selftime"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--nmode", default="matched", choices=["matched", "free", "gn"])
    ap.add_argument("--device", default=None, help="cuda|cpu (default: cuda if available)")
    ap.add_argument("--tag", default="", help="output filename suffix (e.g. _s1) — a distinct file per seed")
    ap.add_argument("--skeleton", help="Explicit timestamp scaffold for useg generation")
    ap.add_argument("--shard", nargs=2, type=int, metavar=("INDEX", "TOTAL"))
    a = ap.parse_args()
    if a.skeleton and (a.cmd != "generate" or a.treatment != "useg"):
        ap.error("--skeleton requires generate --treatment useg")
    if a.shard is not None:
        index, total = a.shard
        if a.cmd != "generate" or a.treatment != "sreal" or not a.tag or not 0 <= index < total:
            ap.error("--shard requires tagged sreal generation and 0 <= INDEX < TOTAL")

    global SUF
    SUF = a.tag

    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gen_batch = int(os.environ.get("TIMEFIRST_RTF_GEN_BATCH", GEN_BATCH))
    if gen_batch < 1:
        ap.error("TIMEFIRST_RTF_GEN_BATCH must be positive")
    if a.cmd == "train":
        train(a.ds, a.epochs, a.seed, device)
    elif a.treatment == "useg":
        generate_useg(a.ds, a.seed, GEN_BATCH, device, nmode=a.nmode, skeleton_path=a.skeleton)
    elif a.treatment == "selftime":
        generate_selftime(a.ds, a.seed, GEN_BATCH, device)
    elif a.treatment == "sreal":
        generate_sreal(a.ds, a.seed, gen_batch, device, a.shard)
    else:
        generate_base(a.ds, a.seed, gen_batch, device)


if __name__ == "__main__":
    main()
