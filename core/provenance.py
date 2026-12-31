"""Artifact provenance — makes a generated file carry a record of "what it was made from."

Without provenance a file has only a name, so staleness can only be guessed from the
file's timestamp, and that guess is often wrong. A skel arm, for instance, holds time
fixed via the skeleton, so its contents look identical and staleness cannot be detected
from them at all.

The fix is to eliminate the guessing. On write, drop a <file>.meta.json beside it, and
compare input hashes not on write but **on read**. Then "stale" becomes a comparison
result rather than a guess.

  from core.provenance import stamp, check
  stamp(out_csv, inputs=[raw_csv, skel_csv], code=[__file__], seed=7, mode="matched")
  r = check(out_csv)        # {"ok": bool, "reason": str, ...}

CLI:
  python3 core/provenance.py data/berka_free/generating     # check a whole folder
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys

SUFFIX = ".meta.json"

# Repo root. Recorded paths are all relative to this, so if the value changes every
# existing .meta.json appears wholly invalid. This file lives in core/, so we go up one
# level — a single dirname would make root be core/ and break all verification.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _rel(p):
    root = _ROOT
    try:
        return os.path.relpath(os.path.abspath(p), root)
    except ValueError:
        return os.path.abspath(p)


def _git():
    """Commit hash + working-tree dirty flag. The commit alone is not enough — most
    artifacts were built from uncommitted changes, so we also record the dirty flag and
    the hashes of the relevant sources."""
    root = _ROOT
    try:
        c = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        d = subprocess.run(["git", "-C", root, "status", "--porcelain"],
                           capture_output=True, text=True, timeout=10)
        return {"commit": c.stdout.strip() or None, "dirty": bool(d.stdout.strip())}
    except Exception:
        return {"commit": None, "dirty": None}


def stamp(out_path, *, inputs=(), code=(), **params):
    """Write a provenance record beside the artifact. Returns: meta dict."""
    meta = {
        "output": {"path": _rel(out_path), "sha256": _sha(out_path),
                   "bytes": os.path.getsize(out_path)},
        "inputs": {_rel(p): _sha(p) for p in inputs if os.path.exists(p)},
        "code": {_rel(p): _sha(p) for p in code if os.path.exists(p)},
        "params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                   for k, v in params.items()},
        "git": _git(),
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    with open(str(out_path) + SUFFIX, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    return meta


def check(out_path, *, check_code=False):
    """Compare the record against the current state.

    reason:
      no_meta      no record — provenance unknown (artifact predates this mechanism)
      missing      the artifact itself is gone
      self_changed artifact differs from the recorded hash (overwritten after stamping)
      input_changed an input changed -> this artifact is stale
      code_changed  the generating code changed (only when check_code=True)
      ok
    """
    mp = str(out_path) + SUFFIX
    if not os.path.exists(out_path):
        return {"ok": False, "reason": "missing"}
    if not os.path.exists(mp):
        return {"ok": False, "reason": "no_meta"}
    m = json.load(open(mp))
    root = _ROOT
    if _sha(out_path) != m["output"]["sha256"]:
        return {"ok": False, "reason": "self_changed"}
    for rel, h in m.get("inputs", {}).items():
        p = os.path.join(root, rel)
        if not os.path.exists(p):
            return {"ok": False, "reason": "input_changed", "detail": f"{rel} missing"}
        if _sha(p) != h:
            return {"ok": False, "reason": "input_changed", "detail": rel}
    if check_code:
        for rel, h in m.get("code", {}).items():
            p = os.path.join(root, rel)
            if not os.path.exists(p) or _sha(p) != h:
                return {"ok": False, "reason": "code_changed", "detail": rel}
    return {"ok": True, "reason": "ok", "params": m.get("params", {})}


def scan(d, *, check_code=False):
    """Check every CSV in a folder -> list of (path, result)."""
    out = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".csv"):
            continue
        out.append((f, check(os.path.join(d, f), check_code=check_code)))
    return out


def stamp_child(out_path, *, ds, arm, model, skeleton=None, code=(), **params):
    """Adapter-artifact only — records the raw contract and (if used) the skeleton as
    inputs.

    The skeleton path passed must be the one the adapter 'actually read'. Guessing it by
    name here (whether skeleton_useg.csv or _ngn.csv) would record the wrong provenance,
    which is worse than having none — because the checker would then pass it."""
    root = _ROOT
    ins = [os.path.join(root, "data", ds, "raw", "trans.csv"),
           os.path.join(root, "data", ds, "raw", "account.csv")]
    if skeleton:
        ins.append(skeleton)
    return stamp(out_path, inputs=ins, code=code, ds=ds, arm=arm, model=model,
                 skeleton=(_rel(skeleton) if skeleton else None), **params)


if __name__ == "__main__":
    tgt = sys.argv[1] if len(sys.argv) > 1 else "data"
    root = _ROOT
    dirs = ([tgt] if os.path.basename(tgt) == "generating"
            else sorted(os.path.join(root, tgt, d, "generating")
                        for d in os.listdir(os.path.join(root, tgt))
                        if os.path.isdir(os.path.join(root, tgt, d, "generating"))))
    tot = {}
    for d in dirs:
        rs = scan(d)
        if not rs:
            continue
        agg = {}
        for _, r in rs:
            agg[r["reason"]] = agg.get(r["reason"], 0) + 1
            tot[r["reason"]] = tot.get(r["reason"], 0) + 1
        print(f"  {_rel(d):46} " + "  ".join(f"{k} {v}" for k, v in sorted(agg.items())))
    print("\nTotal: " + "  ".join(f"{k} {v}" for k, v in sorted(tot.items())))
