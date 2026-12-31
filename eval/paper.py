"""Assemble the manuscript tables from fresh per-seed results, without model fitting."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_expanded import (
    DATASETS,
    MODELS,
    GENERATION_SEEDS,
    PRIVACY_MODELS,
    SWEEP_MODELS,
    TEMPORAL_VARIANTS,
)

GENERATED = ["tabularargn", "clavaddpm", "rtf"]
GIVEN = ["rctgan", "rdbdiff", "reldiff", "rgcld"]
ARMS = ["base", "timefirst"]
DATA_ORDER = ["berka", "coupon", "online_retail", "sparkov"]
AXES = ["ff", "ts", "cs", "sd", "lg"]
KEY = ["dataset", "model", "arm"]
ATTR = [
    "frequency",
    "district_id_attr",
    "AGE",
    "SEX_ID",
    "PREF_NAME",
    "Country",
    "age",
    "gender",
    "state",
]


def summary(path, levels=3):
    """Read the two header rows written by pandas groupby(...).agg(...)."""
    frame = pd.read_csv(path, header=[0, 1], index_col=list(range(levels)))
    if (
        not frame.index.is_unique
        or not frame["n"].eq(len(GENERATION_SEEDS)).all().all()
    ):
        raise ValueError(f"Missing seeds or duplicate groups in {path}")
    return frame


def tables(root):
    res = root / "results"
    diag = res / "diagnostics"
    raw = pd.read_csv(res / "main_per_seed.csv")
    expected = pd.MultiIndex.from_product([DATASETS, MODELS, ARMS, GENERATION_SEEDS])
    actual = raw.set_index(KEY + ["seed"]).index
    if (
        not actual.is_unique
        or len(actual) != len(expected)
        or len(expected.difference(actual))
    ):
        raise ValueError(
            "Expected one main result for each dataset, model, arm and seed"
        )
    if not np.isfinite(raw[AXES]).all().all():
        raise ValueError("Non-finite main metric")

    ordered = [*GENERATED, *GIVEN]
    index = pd.MultiIndex.from_product([DATA_ORDER, ordered, ARMS], names=KEY)
    main = raw.groupby(KEY)[AXES].agg(["mean", "std"]).loc[index]
    main.columns = ["_".join(col) for col in main.columns]
    detail = (
        summary(diag / "breakdown_summary.csv").xs("mean", axis=1, level=1).loc[index]
    )
    if not np.allclose(
        detail[["time_span", "time_interval"]].mean(axis=1), main.ts_mean
    ):
        raise ValueError("Inconsistent span/interval and TS scores")
    if not np.array_equal(
        detail.transition_matrix.isna(), index.get_level_values(0) == "online_retail"
    ):
        raise ValueError("Unexpected missing transition score")
    breakdown = (
        main[["ff_mean", "cs_mean", "sd_mean"]]
        .join(detail)
        .groupby(["model", "arm"], sort=False)
        .mean()
    )
    breakdown = breakdown[
        [
            "ff_mean",
            "time_span",
            "time_interval",
            "cs_mean",
            "sd_mean",
            "first_difference",
            "transition_matrix",
            "autocorrelation",
        ]
    ]

    cohort = (
        summary(diag / "cohort_summary.csv", 6)[("rho", "mean")]
        .rename("rho")
        .reset_index()
    )
    if len(cohort) != 34 * len(ordered) * len(ARMS):
        raise ValueError("Incomplete cohort results")
    generated_cohorts = cohort[cohort.model.isin(GENERATED)].copy()
    generated_cohorts.loc[generated_cohorts.arm == "timefirst", "model"] = "+TimeFIRST"
    matrix = generated_cohorts.pivot_table(
        index=["axis", "dataset", "column"], columns="model", values="rho"
    )
    positions = {v: i for i, v in enumerate(ATTR)}
    axes = ["N", "hour", "dow", "dom"]
    keys = sorted(matrix.index, key=lambda row: (axes.index(row[0]), positions[row[2]]))
    matrix = matrix.loc[keys, GENERATED + ["+TimeFIRST"]]

    sweep = summary(diag / "sweep_summary.csv").xs("mean", axis=1, level=1)
    variants = ["sweep-" + v for v in TEMPORAL_VARIANTS]
    sw_index = pd.MultiIndex.from_product(
        [DATA_ORDER, SWEEP_MODELS, variants], names=KEY
    )
    sweep = sweep.loc[sw_index, AXES[1:]]
    base = (
        raw[raw.model.isin(SWEEP_MODELS) & raw.arm.eq("base")]
        .groupby(KEY)[AXES[1:]]
        .mean()
    )
    comparisons = pd.concat([base, sweep]).groupby(["model", "arm"]).mean()
    comparisons = comparisons.loc[
        [(m, a) for m in SWEEP_MODELS for a in ["base", *variants]]
    ]
    privacy = summary(diag / "privacy_summary.csv")["auc_ent"]
    privacy = privacy.loc[
        [(d + "_mia", m, a) for d in DATA_ORDER for m in PRIVACY_MODELS for a in ARMS]
    ]

    utility = pd.read_csv(res / "final_utility/summary.csv").set_index(
        ["model", "dataset"]
    )
    if not utility.index.is_unique:
        raise ValueError("Duplicate utility tasks")
    utility = utility.loc[
        [(m, d) for m in ordered for d in DATA_ORDER], ["base_mean", "timefirst_mean"]
    ]

    frames = {
        "3_fidelity": main,
        "4_components": breakdown,
        "5_cohorts": matrix,
        "6_temporal": comparisons,
        "7_privacy": privacy,
        "8_utility": utility,
    }
    for name, values in frames.items():
        if not np.isfinite(values).all().all():
            raise ValueError(f"Non-finite result in {name}")
    return frames


def export(root, check=False):
    target = root / "results/tables"
    target.mkdir(parents=True, exist_ok=True)
    errors = []
    for name, values in tables(root).items():
        file = name + ".csv"
        decimals = 2 if name == "5_cohorts" else 3
        shown = values.round(decimals)
        shown = shown.mask(shown == 0, 0.0)
        shown.to_csv(target / file, float_format=f"%.{decimals}f")
        if check:
            source = Path(__file__).resolve().parents[1] / "benchmarks" / file
            ref = pd.read_csv(source, index_col=list(range(values.index.nlevels)))
            if (
                not np.isfinite(ref).all().all()
                or not shown.index.equals(ref.index)
                or not shown.columns.equals(ref.columns)
            ):
                raise ValueError(f"Unexpected row or column labels for {name}")
            diff = (shown - ref).abs()
            mismatches = int((diff > 1e-10).sum().sum())
            print(
                f"{name}: {mismatches}/{diff.size} differ, max absolute difference {diff.max().max():.6g}"
            )
            if mismatches:
                errors.append(name)
    if errors:
        raise SystemExit("Rounded results differ in " + ", ".join(errors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument(
        "--check", action="store_true", help="Compare at manuscript precision"
    )
    args = cli.parse_args()
    export(args.root, args.check)
