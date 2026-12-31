#!/usr/bin/env python3
"""Common generation wrapper — same interface, only the model name changes.

    python run.py --model <M> --arm self|skel --ds <D> --seed <S> [--gpu <G>]

Three purposes:
  1) Unified entry point: absorbs the 7 models' disparate CLIs (treatment
     sreal/useg/aprime, --nmode gn, --structure generated) into a single
     (--model, --arm) argument pair.
  2) Seed collection: renames the canonical output CSV to child_{arm}_{model}_s{S}.csv
     so eval/std_table.py aggregates by seed (the generation code does not add the _s
     suffix).
  3) **Single source of terminology**: gathers arm terms (self/skel <-> internal
     native/skel-gn/aprime...) and paper notation in the LABEL/MAP tables below. If
     terminology is rearranged while writing the paper, only this file changes.

Existing adapter/stx_treatment/artifacts/tables are untouched — this is a thin layer on top.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Terminology layer (if paper terms change, only this needs editing) ────────
# arm keys self/skel = the table's two columns (model's own time / skeleton injection).
# If the paper uses different words, changing just these keys and LABEL makes callers
# and docs follow.
LABEL = {"self": "model", "skel": "+skeleton"}   # table column labels

# model -> arm -> generation method.
#   out = the artifact filename arm (internal implementation name). If internal names
#         like native/skel-gn/aprime are rearranged into paper terms, only the out
#         value changes, and std_table/tables follow the same name.
#   entry = entry script (run via venv/bin/python inside each baselines/{model}/).
#   args = that model's own fixed arguments (confines the disparate treatment/nmode/structure here).
#   env = required environment variables (e.g. reldiff's RELDIFF_SKIP_TRAIN).
MAP = {
  "tabularargn": {
    "self": dict(entry="adapter.py",       out="native",    args=["generate", "--treatment", "sreal"]),
    "skel": dict(entry="adapter.py",       out="skel-gn",   args=["generate", "--treatment", "useg", "--nmode", "gn"]),
  },
  "clavaddpm": {
    "self": dict(entry="stx_treatment.py", out="native",    args=["--treatment", "sreal"]),
    "skel": dict(entry="stx_treatment.py", out="skel-gn",   args=["--treatment", "aprime", "--nmode", "gn"]),
  },
  "rtf": {
    # gen_batch is no longer a CLI flag — it comes from core/hparams.py (gen_batch=16). It is only
    # the DataLoader batch size (entities are generated independently), so it does not drive OOM.
    "self": dict(entry="adapter.py",       out="sreal",     args=["generate", "--treatment", "sreal"]),
    "skel": dict(entry="adapter.py",       out="useg-ngn",  args=["generate", "--treatment", "useg", "--nmode", "gn"]),
  },
  "rdbdiff": {
    "self": dict(entry="stx_treatment.py", out="native",    args=["--treatment", "sreal"]),
    "skel": dict(entry="stx_treatment.py", out="skel",      args=["--treatment", "aprime"]),
  },
  "reldiff": {
    "self": dict(entry="stx_treatment.py", out="native-gs", args=["--treatment", "sreal", "--structure", "generated"],
                 env={"RELDIFF_SKIP_TRAIN": "1"}),
    "skel": dict(entry="stx_treatment.py", out="skel",      args=["--treatment", "aprime"],
                 env={"RELDIFF_SKIP_TRAIN": "1"}),
  },
  "rctgan": {
    "self": dict(entry="stx_treatment.py", out="native",    args=["--treatment", "sreal"]),
    "skel": dict(entry="stx_treatment.py", out="skel",      args=["--treatment", "aprime"]),
  },
  "rgcld": {
    "self": dict(entry="stx_treatment.py", out="native",    args=["--treatment", "sreal"]),
    "skel": dict(entry="stx_treatment.py", out="skel",      args=["--treatment", "aprime"]),
  },
}
# Model token in the artifact filename (same as the baselines directory name — map here if different).
FILE_MODEL = {m: m for m in MAP}

# Fast resample where changing the seed only perturbs the value channel vs arms that
# need retraining per seed (basis for the survey).
RETRAIN = {("rdbdiff", "self"), ("rdbdiff", "skel"), ("rctgan", "skel")}

# ── Operator class (how the skeleton is injected into f) — single canonical paper term ─
# A second axis **orthogonal** to the N axis (who sets the count: the main table's a/b
# blocks). Block (a) also mixes TF and RT, so the table itself shows the two axes are
# independent.
#   TF = 𝒞_E "training-free": inject the skeleton by slot substitution at sampling time
#        without retraining f (treatment=useg).
#   RT = 𝒞_R "retrained"    : remove time from the training objective, move it to a
#        conditioning path, and retrain once (treatment=aprime).
# If the paper notation (𝒞_E/𝒞_R · training-free/retrained · table tags TF/RT) is rearranged, only this changes.
OPCLASS = {
    "tabularargn": "TF", "rtf": "TF",                        # autoregressive 2 -> 𝒞_E
    "clavaddpm": "RT", "rdbdiff": "RT", "reldiff": "RT",     # diffusion 4 …
    "rctgan": "RT", "rgcld": "RT",                           # … + GAN 1 -> 𝒞_R
}
OPCLASS_WORD = {"TF": ("𝒞_E", "training-free"), "RT": ("𝒞_R", "retrained")}

# Invariant: the skel arm's treatment determines the operator class (useg->TF, aprime->RT).
# Catches a future mismatch from editing only one of MAP or OPCLASS at module load time.
for _m, _spec in MAP.items():
    assert (OPCLASS[_m] == "TF") == ("useg" in _spec["skel"]["args"]), \
        f"OPCLASS[{_m}] and skel treatment mismatch — both must be fixed"

# ── Count source: generated vs given (N generated/given) — main table's (a)/(b) blocks. Orthogonal to C ──
# generated: even with S=real the model makes the count itself, so it differs from real -> (a). Decided by measurement.
# given    : the count is supplied externally so it matches real -> (b). Either the protocol ties it (RCTGAN/RDBDiff/RGCLD),
#            or, for RelDiff, the authors' SBM (micro_degs) preserves degree by construction and it is tied.
# Note: C is a formal model-internal judgment, but this axis is a measured result (an empirical split) under the S=real protocol.
NREGIME = {
    "tabularargn": "generated", "clavaddpm": "generated", "rtf": "generated",    # (a)
    "rdbdiff": "given", "reldiff": "given", "rctgan": "given", "rgcld": "given",  # (b)
}


def main():
    ap = argparse.ArgumentParser(description="common generation wrapper (same, only the model name changes)")
    ap.add_argument("--model", required=True, choices=list(MAP))
    ap.add_argument("--arm", required=True, choices=["self", "skel"])
    ap.add_argument("--ds", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu", default="", help="CUDA_VISIBLE_DEVICES (inherited if empty)")
    ap.add_argument("--tag", default="", help="optional suffix on the seed artifact (e.g. a variant name) so a "
                    "regenerated arm does not clobber the existing one; only the dest name changes")
    a = ap.parse_args()

    spec = MAP[a.model][a.arm]
    bdir = os.path.join(ROOT, "baselines", a.model)
    gdir = os.path.join(ROOT, "data", a.ds, "generating")
    # canon = what the adapter/stx writes (its internal name); dest = unified scheme
    # {model}_{arm}_s{seed}.csv (arm names unified: self→model, skel→skel).
    fname = f"child_{spec['out']}_{FILE_MODEL[a.model]}"
    canon = os.path.join(gdir, fname + ".csv")
    new_arm = "model" if a.arm == "self" else "skel"
    suf = f"_{a.tag}" if a.tag else ""
    dest = os.path.join(gdir, f"{FILE_MODEL[a.model]}_{new_arm}{suf}_s{a.seed}.csv")

    cmd = ["venv/bin/python", spec["entry"]] + spec["args"] + ["--ds", a.ds, "--seed", str(a.seed)]
    env = dict(os.environ)
    if a.gpu != "":
        env["CUDA_VISIBLE_DEVICES"] = a.gpu
    env.update(spec.get("env", {}))

    cls = OPCLASS[a.model]
    sym, word = OPCLASS_WORD[cls]
    warn = "  [retrain]" if (a.model, a.arm) in RETRAIN else ""
    print(f"[run] {a.model}[{cls}={sym} {word}; N={NREGIME[a.model]}]/{a.arm}({LABEL[a.arm]}) "
          f"ds={a.ds} seed={a.seed}{warn} → {os.path.basename(dest)}", flush=True)

    # Temporarily set aside the canonical CSV that is the table value. Each model's
    # generation code overwrites child_{arm}_{model}.csv every run, so running without
    # setting it aside would replace the existing table value with this seed's output.
    # We move the output to _s{S} and then restore canonical, so the table value stays
    # unchanged and only seed artifacts are added. If another seed of the same
    # (model,arm,ds) races to back up/restore canon/.runbak simultaneously, canon gets
    # stranded in .runbak. A per-cell flock serializes only the same cell (other cells
    # run in parallel).
    lockf = open(os.path.join(gdir, f".lock_{fname}"), "w")
    fcntl.flock(lockf, fcntl.LOCK_EX)
    try:
        bak = canon + ".runbak"
        had = os.path.exists(canon)
        if had:
            shutil.move(canon, bak)
        try:
            r = subprocess.run(cmd, cwd=bdir, env=env)
            if r.returncode != 0:
                sys.exit(f"[run] generation failed (exit {r.returncode}): {' '.join(cmd)}")
            if not os.path.exists(canon):
                sys.exit(f"[run] canonical artifact missing: {canon}")
            shutil.move(canon, dest)
        finally:
            if had and os.path.exists(bak):
                shutil.move(bak, canon)
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN)
        lockf.close()
    print(f"[run] OK → {dest}  (canonical table value preserved)", flush=True)


if __name__ == "__main__":
    main()
