"""Table value builder — compute each cell's score 'once', pin it in a cache, and store the aggregate.

Why: score.py's cs is ~40s per cell (per-timestamp loop), so recomputing everything on each tex edit is
~2 hours. Scores are always the same for identical child CSV contents, so **cache by file-content sha**.

  scores_cache.json  {"{ds}:{sha}": {ff,ts,cs,sd,lg,coup}}   ← per-file score (pinned)
  table_values.json  {"{ds}|{model}|{arm}": {metric:[mean,std], n}}  ← aggregate table values read by tex

First run: compute in parallel only the uncached files → save cache and table values.
Later runs: if files are unchanged, all cache hits → instant. Recompute only changed files.

  python3 eval/build_table_values.py           # compute only what's missing, then refresh table values
  python3 eval/build_table_values.py --print    # also print table values for humans
"""
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, D)
from score import score          # noqa: E402
from std_table import seeds_of   # noqa: E402

CACHE = f"{HERE}/scores_cache.json"
STORE = f"{HERE}/table_values.json"
METRICS = ("ff", "ts", "cs", "sd", "lg", "coup")
# model → (self arm-out, skel arm-out). Every model uses the two arm names
# model (self-generated) and skel (skeleton). Data files are {model}_{arm}_s{seed}.csv too.
MODELS = {m: ("model", "skel") for m in
          ["tabularargn", "clavaddpm", "rtf", "rdbdiff", "reldiff", "rctgan", "rgcld"]}
DS = ["berka", "coupon", "online_retail", "sparkov"]


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _work(t):
    ds, key, p = t
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            r = score(ds, p)
        return (key, {m: r[m] for m in METRICS}, None)
    except Exception as e:                      # noqa: BLE001
        return (key, None, repr(e))


def _agg(cache, keys, metric):
    a = np.array([cache[k][metric] for k in keys if k in cache], float)
    a = a[np.isfinite(a)]
    if not len(a):
        return (float("nan"), 0.0)
    return (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0)


def main():
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    cells, tasks = {}, []
    for ds in DS:
        for m, arms in MODELS.items():
            for arm in arms:
                keys = []
                for _tag, p in seeds_of(ds, arm, m, limit=3):
                    key = f"{ds}:{_sha(p)}"
                    keys.append(key)
                    if key not in cache:
                        tasks.append((ds, key, p))
                cells[(ds, m, arm)] = keys
    total = sum(len(v) for v in cells.values())
    print(f"[cache] total seeds {total} · new compute {len(tasks)} · hits {total - len(tasks)}", flush=True)
    if tasks:
        N = max(2, (os.cpu_count() or 4) - 2)
        print(f"[cache] computing {len(tasks)} in parallel with {N} workers…", flush=True)
        with mp.Pool(N) as pool:
            for key, r, err in pool.map(_work, tasks):
                if err:
                    print(f"  ERR {key}: {err}", flush=True)
                else:
                    cache[key] = r
        json.dump(cache, open(CACHE, "w"))
        print(f"[cache] saved {CACHE} ({len(cache)} entries)", flush=True)

    store = {}
    for ds in DS:
        for m, arms in MODELS.items():
            for arm in arms:
                keys = [k for k in cells[(ds, m, arm)] if k in cache]
                if not keys:
                    continue
                store[f"{ds}|{m}|{arm}"] = {mt: [round(_agg(cache, keys, mt)[0], 4),
                                                 round(_agg(cache, keys, mt)[1], 4)] for mt in METRICS} | {"n": len(keys)}
    json.dump(store, open(STORE, "w"), indent=1, ensure_ascii=False)
    print(f"[store] saved {STORE} ({len(store)} cells)", flush=True)

    if "--print" in sys.argv:
        print("\n=== table values (mean±std) ===", flush=True)
        for m, arms in MODELS.items():
            for ds in DS:
                for arm in arms:
                    k = f"{ds}|{m}|{arm}"
                    if k not in store:
                        print(f"{m:12}{ds:16}{arm:10} missing", flush=True)
                        continue
                    v = store[k]
                    s = " ".join(f"{mt}={v[mt][0]:.3f}±{v[mt][1]:.3f}" for mt in METRICS)
                    print(f"{m:12}{ds:16}{arm:10} n={v['n']} {s}", flush=True)
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
