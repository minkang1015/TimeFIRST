"""Temporal skeleton for regular-grid data — the degenerate case of Definition 1.

For data with zero gap variance (rossmann: daily grid, walmart: weekly grid), p(T|s,N) is
deterministic (the grid), so the point-process MLE = grid recovery. Count-then-placement degenerates
to (N′, t0′) empirical sampling + deterministic placement, and this script uses the matched-(N,t0)
convention (N′=real N, t0′=real t0 — the same control as the fixed L=20 on the 4 irregular datasets).
Hence **T′ ≡ real T, and oracle-T equals useg** — on regular data the experimental question is
"does the model break the deterministic time axis (sreal) vs preserve it when supplied (STX)".

  python3 regular_t.py rossmann
Output: data/{ds}/generating/skeleton_useg.csv (account_id, seq, t_offset — same contract as lgcp_t)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

NEW = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "rossmann"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    nmode = sys.argv[3] if len(sys.argv) > 3 else "matched"  # matched | gn
    tr = pd.read_csv(f"{NEW}/data/{ds}/raw/trans.csv").sort_values(["account_id", "t_offset"])
    gaps = tr.groupby("account_id")["t_offset"].diff().dropna()
    step = float(gaps.mode().iat[0])
    share = float((gaps == step).mean())
    on_grid = float((np.mod(gaps, step) == 0).mean())
    assert on_grid >= 0.999, (f"{ds} is not a grid series (step {step} multiple ratio "
                              f"{on_grid:.3f}) — use lgcp_t.py")

    if nmode == "gn":
        # gn: Ñ ~ p̂(N | stratum) empirical resampling + grid slots drawn without replacement,
        # weighted by global slot-occupancy frequency
        # (grid count-then-placement — the only residual DOF of p(T|s,N) is slot occupancy).
        rng = np.random.default_rng(seed)
        acc = pd.read_csv(f"{NEW}/data/{ds}/raw/account.csv")
        strat_col = next((c for c in ("Type", "StoreType", "frequency") if c in acc.columns), None)
        strat = acc.set_index("account_id")[strat_col] if strat_col else None
        slots = np.sort(tr["t_offset"].unique())
        w = tr["t_offset"].value_counts().reindex(slots).to_numpy(float)
        w = w / w.sum()
        N_real = tr.groupby("account_id").size()
        rows = []
        for a in acc["account_id"]:
            pool = N_real[strat[strat == strat.get(a)].index.intersection(N_real.index)]                 if strat is not None else N_real
            if len(pool) < 5:
                pool = N_real
            Ni = min(int(rng.choice(pool.to_numpy())), len(slots))
            pick = np.sort(rng.choice(len(slots), size=Ni, replace=False, p=w))
            rows += [(a, j, float(slots[k])) for j, k in enumerate(pick)]
        sk = pd.DataFrame(rows, columns=["account_id", "seq", "t_offset"])
        out = f"{NEW}/data/{ds}/generating/skeleton_useg_ngn.csv"
    else:
        # matched convention: fix each entity's grid-slot occupancy (including missing weeks) as
        # observed → T′ ≡ real T. (If continuous occupancy share<1 the grid has holes — slot
        # occupancy is a structural control on par with N.)
        rows = []
        for a, g in tr.groupby("account_id"):
            t = g["t_offset"].to_numpy(float)
            rows += [(a, j, float(v)) for j, v in enumerate(t)]
        sk = pd.DataFrame(rows, columns=["account_id", "seq", "t_offset"])
        out = f"{NEW}/data/{ds}/generating/skeleton_useg.csv"
    sk.to_csv(out, index=False)
    n = tr.groupby("account_id").size()
    print(f"=== {ds}  regular skeleton ===")
    print(f"  grid step={step:.0f}, continuous occupancy {share:.4f}, grid match {on_grid:.4f} (T′≡real T, "
          f"p(T|s,N) deterministic → g exact, oracle-T≡useg)")
    print(f"  entities {sk['account_id'].nunique()}, N range {n.min()}~{n.max()}")
    print(f"[g:{ds}] skeleton {sk.shape} → {out}", flush=True)


if __name__ == "__main__":
    main()
