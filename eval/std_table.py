"""Multi-seed mean±std — the tool that produces the ± values in the §5.2 and §5.3 tables.

Seeds are discovered on disk rather than hardcoded, so cases like RelDiff — which has no canonical
file and only _s2·_s3·_s4 — are handled correctly; all scoring is delegated to the single eval/score.py.

Seed selection rules:
  · consider both `child_{arm}_{model}.csv` (canonical) and `..._s1..._sN` as candidates
  · byte-identical files count as one — a copy is not an independent seed
  · if a provenance record exists, report validity alongside

  python3 eval/std_table.py reldiff --ds berka coupon --arms native skel
  python3 eval/std_table.py clavaddpm --root-suffix _free --arms realN-own skel
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, D)
from score import score  # noqa: E402
from core.provenance import check  # noqa: E402

DS = ["berka", "coupon", "online_retail", "sparkov"]


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def seeds_of(ds, arm, model, *, exclude=(), limit=3):
    """List of (tag, path). Drop byte-identical files and keep only the latest `limit`."""
    gdir = f"{D}/data/{ds}/generating"
    cands = [("canon", f"{gdir}/{model}_{arm}.csv")]
    cands += [(f"s{i}", f"{gdir}/{model}_{arm}_s{i}.csv") for i in range(1, 9)]
    out, seen = [], {}
    for tag, p in cands:
        if tag in exclude or not os.path.exists(p):
            continue
        h = _sha(p)
        if h in seen:                       # a copy — not an independent seed
            continue
        seen[h] = tag
        out.append((tag, p))
    return out[-limit:] if limit else out


def cell(ds, arm, model, *, exclude=(), limit=3, with_lg=True, with_ff=True):
    sd = seeds_of(ds, arm, model, exclude=exclude, limit=limit)
    rows = []
    for tag, p in sd:
        r = score(ds, p, with_lg=with_lg, with_ff=with_ff)
        r["seed"], r["prov"] = tag, check(p)["reason"]
        rows.append(r)
    out = {"seeds": rows, "n": len(rows)}
    for m in ("ff", "ts", "cs", "sd", "lg"):  # ff is §5.2 only — §5.3 calls turn it off with --no-ff
        a = np.array([r[m] for r in rows], float)
        a = a[np.isfinite(a)]
        out[m] = (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0) if len(a) else (float("nan"), 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ds", nargs="+", default=DS)
    ap.add_argument("--root-suffix", default="", help="e.g. _free, _hires")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="seed tags to exclude (e.g. s1)")
    ap.add_argument("--no-lg", action="store_true")
    ap.add_argument("--no-ff", action="store_true",
                    help="skip joint-FF — when both arms receive the real N and the count axis is meaningless, as in §5.3")
    a = ap.parse_args()

    ffh = "" if a.no_ff else f"{'joint-FF':>16}"
    print(f"{'dataset':16}{'arm':10}{ffh}{'ts':>16}{'cs':>16}{'sd':>16}{'lg':>16}   seeds")
    for ds in a.ds:
        root = ds + a.root_suffix
        for arm in a.arms:
            c = cell(root, arm, a.model, exclude=a.exclude, limit=3,
                     with_lg=not a.no_lg, with_ff=not a.no_ff)
            if c["n"] == 0:
                print(f"{root:16}{arm:10}  — no output")
                continue
            f = lambda m: f"{c[m][0]:.3f}±{c[m][1]:.3f}"        # noqa: E731
            tags = ",".join(r["seed"] for r in c["seeds"])
            bad = [r["seed"] for r in c["seeds"] if r["prov"] != "ok"]
            note = f"  (provenance unverified: {','.join(bad)})" if bad else ""
            ffc = "" if a.no_ff else f"{f('ff'):>16}"
            print(f"{root:16}{arm:10}{ffc}{f('ts'):>16}{f('cs'):>16}{f('sd'):>16}{f('lg'):>16}"
                  f"   {tags}{note}")


if __name__ == "__main__":
    main()
