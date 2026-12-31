"""Run the paper diagnostics once, after generation: python -m eval.expanded_diagnostics."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from run_expanded import (
    DATASETS, GENERATION_SEEDS, MODELS, PRIVACY_MODELS, RESULTS, SWEEP_MODELS, TEMPORAL_VARIANTS,
)
from eval import cohort_audit, coupling_probe, e2_breakdown, mia, score

OUTPUT = RESULTS / "diagnostics"


def write_json(path, content):
    path.with_suffix(".tmp").write_text(json.dumps(content, indent=2))
    os.replace(path.with_suffix(".tmp"), path)


def main_sample(ds, real, cohort_reference, coupling_reference, path):
    synthetic = pd.read_csv(path)
    span, interval = e2_breakdown.ts_sub(real, synthetic)
    fd, tm, ac = e2_breakdown.lg_sub(ds, real, synthetic)
    observed = coupling_probe.stats(synthetic, *coupling_probe.COLS[ds])
    coupling = {}
    for label, original, sample in zip(
        ("time_value_spearman", "gap_value_spearman", "late_minus_early"), coupling_reference, observed
    ):
        coupling[label] = {
            "real_mean": float(original.mean()) if len(original) else None,
            "synthetic_mean": float(sample.mean()) if len(sample) else None,
            "similarity": float(1 - ks_2samp(original, sample).statistic) if len(original) and len(sample) else None,
        }
    cohorts = []
    for column, rule, axis, channel, groups, reference in cohort_reference:
        result = cohort_audit.deviations(synthetic, groups, ds, channel)
        if result is not None and np.isfinite(result).all():
            rho = cohort_audit.rho(result, reference)
            cohorts.append({"column": column, "rule": rule, "axis": axis,
                            "rho": float(rho) if np.isfinite(rho) else None})
    return {"time_span": span, "time_interval": interval,
            "first_difference": fd, "transition_matrix": tm, "autocorrelation": ac,
            "time_value": coupling, "cohorts": cohorts}


@lru_cache(maxsize=1)
def references(ds):
    real = score.real_of(ds)
    entities = real.rename(columns={"account_id": "entity"})
    cohorts = []
    for column, rule, groups in cohort_audit.cohorts_of(ds):
        if len(groups) < 2:
            continue
        for channel in (None, *cohort_audit.channels_of(ds)):
            original = cohort_audit.deviations(entities, groups, ds, channel)
            if original is not None and np.isfinite(original).all():
                cohorts.append((column, rule, channel or "N", channel, groups, original))
    coupling = coupling_probe.stats(entities, *coupling_probe.COLS[ds])
    return real, cohorts, coupling


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        identifiers = {key: record.pop(key) for key in ("dataset", "model", "arm", "seed")}
        ds, arm = identifiers["dataset"], identifiers["arm"]
        if ds.endswith("_mia"):
            groups["privacy"].append({**identifiers, **record})
        elif arm.startswith("sweep"):
            groups["sweep"].append({**identifiers, **record})
        else:
            groups["cohort"].extend({**identifiers, **cohort} for cohort in record.pop("cohorts"))
            groups["coupling"].extend({**identifiers, "metric": key, **values}
                                      for key, values in record.pop("time_value").items())
            groups["breakdown"].append({**identifiers, **record})
    for kind, rows in groups.items():
        table = pd.DataFrame(rows)
        keys = ["dataset", "model", "arm"]
        if kind == "cohort":
            keys += ["column", "rule", "axis"]
        if kind == "coupling":
            keys += ["metric"]
        grouped = table.drop(columns="seed").groupby(keys)
        summary = grouped.agg(["mean", "std"])
        summary["n"] = grouped.size()
        summary.to_csv(OUTPUT / f"{kind}_summary.csv")


def tasks():
    arms = ("base", "timefirst")
    for ds in DATASETS:
        yield from product([ds], MODELS, arms, GENERATION_SEEDS)
        yield from product([f"{ds}_mia"], PRIVACY_MODELS, arms, GENERATION_SEEDS)
        yield from product([ds], SWEEP_MODELS, (f"sweep-{v}" for v in TEMPORAL_VARIANTS), GENERATION_SEEDS)


def evaluate(task):
    ds, model, arm, seed, path = task
    if ds.endswith("_mia"):
        content = mia.run(ds, model, arm, seed, synthetic_path=path)
    elif arm.startswith("sweep-"):
        content = score.score(ds, path, with_ff=False)
    else:
        real, cohorts, coupling = references(ds)
        content = main_sample(ds, real, cohorts, coupling, path)
    name = f"{ds}_{model}_{arm}_s{seed}"
    record = {"dataset": ds, "model": model, "arm": arm, "seed": seed, **content}
    write_json(OUTPUT / f"{name}.json", record)
    print(name, flush=True)
    return record


def main(workers=1):
    # Check the entire expected input set before overwriting any previous scores.
    inputs = []
    for ds, model, arm, seed in tasks():
        path = RESULTS / "generated" / ds / model / arm / f"seed_{seed}/child.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Run generation first. Missing {path}")
        inputs.append((ds, model, arm, seed, path))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Tasks are ordered by dataset so each worker caches only one reference.
    references.cache_clear()
    if workers == 1:
        summarize(map(evaluate, inputs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            summarize(pool.map(evaluate, inputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="CPU processes (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    main(args.workers)
