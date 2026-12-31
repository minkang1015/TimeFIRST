"""§5.3 g-sweep scoring — how the four axes move as g is swapped.

All scoring is delegated to the single eval/score.py, recomputed on the fly every time so the scores
can never be staler than the outputs they are computed from.

Two of the six g's are dropped. Both are a matter of definition scope, not performance.
  occupancy  a 2-state Markov over daily occupancy, so it makes no claim below one day → undefined under a fine-time contract
  copula     models the joint distribution of equal-length gap vectors, so every entity must have the same N
             → undefined under a natural-N contract (samples drop to ≤1 and no correlation matrix can be formed)

The remaining four split into two families — intensity-based (poisson·ipp·lgcp) and interval-based (renewal).
This establishes the claim that different formalizations can be plugged into the slot.

  python3 eval/gsweep.py --models tabularargn clavaddpm
  python3 eval/gsweep.py --root-suffix _hires --no-lg
"""
from __future__ import annotations

import argparse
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
GMETH = ["lgcp", "poisson", "ipp", "renewal"]
AXES = ("ts", "cs", "lg", "coup")


def childpath(ds, g, model):
    """g-sweep output {model}_skel-{g}_s1.csv. Before the name unification this was
    child_skel-{g}_{model}.csv with no suffix (single seed); the _s1 suffix was added then. It is
    distinguished from the main table's {model}_skel (=default g, shared with reldiff, different seed)
    by the -{g} suffix."""
    gdir = f"{D}/data/{ds}/generating"
    return f"{gdir}/{model}_skel-{g}_s1.csv"


def sweep(models, ds_list, suffix="", with_lg=True):
    out = {}
    for model in models:
        for g in GMETH:
            cells = {a: [] for a in AXES}
            miss = []
            for ds in ds_list:
                root = ds + suffix
                f = childpath(root, g, model)
                if not os.path.exists(f):
                    miss.append(ds)
                    continue
                r = score(root, f, with_lg=with_lg)
                for a in AXES:
                    cells[a].append(r[a])
                if check(f)["reason"] != "ok":
                    cells.setdefault("_noprov", []).append(ds)
            out[(model, g)] = (cells, miss)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["tabularargn", "clavaddpm", "reldiff"])
    ap.add_argument("--ds", nargs="+", default=DS)
    ap.add_argument("--root-suffix", default="")
    ap.add_argument("--no-lg", action="store_true")
    a = ap.parse_args()

    res = sweep(a.models, a.ds, a.root_suffix, with_lg=not a.no_lg)
    for model in a.models:
        print(f"\n===== {model} (dataset mean) =====")
        print(f"{'g':12}" + "".join(f"{x:>16}" for x in AXES) + "   n")
        for g in GMETH:
            cells, miss = res[(model, g)]
            def ms(v):                                        # noqa: E306
                v = [x for x in v if np.isfinite(x)]
                # ddof=1 — same definition as eval/std_table.py. Mixing them would make ± mean different things within one table.
                s = np.std(v, ddof=1) if len(v) > 1 else 0.0
                return (np.mean(v), s, len(v)) if v else (float("nan"), 0.0, 0)
            cols = ""
            for x in AXES:
                m, s, n = ms(cells[x])
                cols += f"{m:>10.3f}±{s:.3f}" if np.isfinite(m) else f"{'—':>16}"
            n = ms(cells["ts"])[2]
            note = f"  (missing: {','.join(miss)})" if miss else ""
            print(f"{g:12}{cols}   {n}{note}")


if __name__ == "__main__":
    main()
