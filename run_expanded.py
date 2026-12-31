"""Run the four paper datasets serially, using one adapter environment per model.

Build the raw contracts first. Existing artifacts are reused for interrupted runs.
Use a fresh checkout when changing data, code or training settings.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from core.provenance import stamp

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATASETS = ("berka", "online_retail", "sparkov", "coupon")
TRAIN_SEED = 9
GENERATION_SEEDS = (1, 2, 3)
FIDELITY_METRICS = ("ff", "ts", "cs", "sd", "lg", "coup")
PRIVACY_MODELS = ("tabularargn", "clavaddpm")
SWEEP_MODELS = ("tabularargn", "clavaddpm")
TEMPORAL_VARIANTS = ("lgcp", "ipp", "poisson")
MODELS = {
    "rtf": ("adapter.py", "sreal", "useg", "sreal", "useg-ngn", "gn"),
    "tabularargn": ("adapter.py", "sreal", "useg", "native", "skel-gn", "gn"),
    "clavaddpm": ("stx_treatment.py", "sreal", "useg", "native", "posthoc-gn", "gn"),
    "rgcld": ("stx_treatment.py", "sreal", "useg", "native", "posthoc", "matched"),
    "rdbdiff": ("stx_treatment.py", "sreal", "aprime", "native", "skel", "matched"),
    "reldiff": ("stx_treatment.py", "sreal", "aprime", "native", "skel", "matched"),
    "rctgan": ("stx_treatment.py", "sreal", "aprime", "native", "skel", "matched"),
}
TRAIN_SEPARATELY = {"rtf", "tabularargn", "clavaddpm", "rgcld", "rctgan"}


@contextmanager
def lock(name):
    import fcntl

    (RESULTS / "state").mkdir(parents=True, exist_ok=True)
    with (RESULTS / "state" / f"{name}.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def call(model, script, args, logfile, **env):
    folder = ROOT / "baselines" / model
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    print(f"Running {model}/{script}, see {RESULTS / 'logs' / logfile}", flush=True)
    with (RESULTS / "logs" / logfile).open("ab") as log:
        subprocess.run(
            [folder / "venv/bin/python", script, *args],
            cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled", **env},
        )


def prepare_skeletons(ds):
    if str(ROOT / "g") not in sys.path:
        sys.path.insert(0, str(ROOT / "g"))
    from lgcp_t import LGCP_T

    destination = RESULTS / "skeletons" / ds
    destination.mkdir(parents=True, exist_ok=True)
    inputs = [ROOT / "data" / ds / "raw" / f"{table}.csv" for table in ("account", "trans")]
    with lock(f"{ds}_prepare"):
        files = {(mode, seed): destination / f"{mode}_s{seed}.csv"
                 for mode in ("matched", "gn") for seed in GENERATION_SEEDS}
        if all(path.is_file() and path.with_suffix(".csv.meta.json").is_file() for path in files.values()):
            return
        temporal = LGCP_T(ds, seed=TRAIN_SEED)
        for (mode, seed), path in files.items():
            counts = temporal.sample_counts(seed=seed) if mode == "gn" else None
            sample = temporal.generate(counts=counts, seed=seed)
            parts = [pd.DataFrame({"account_id": account, "seq": range(len(times)), "t_offset": times})
                     for account, times in sample.items()]
            pd.concat(parts, ignore_index=True).to_csv(path, index=False)
            stamp(path, inputs=inputs, code=[ROOT / "g/lgcp_t.py"], ds=ds, nmode=mode,
                  train_seed=TRAIN_SEED, seed=seed)


def prepare_privacy_data(ds):
    source = ROOT / "data" / ds / "raw"
    destination = ROOT / "data" / f"{ds}_mia"
    marker = RESULTS / "state" / f"{ds}_privacy_split.ok"
    with lock(f"{ds}_privacy_split"):
        if marker.is_file():
            return
        acc, tr = (pd.read_csv(source / f"{table}.csv") for table in ("account", "trans"))
        keys = np.random.default_rng(TRAIN_SEED).permutation(acc.account_id.to_numpy())
        for name, subset in (("raw", keys[:len(keys) // 2]), ("holdout", keys[len(keys) // 2:])):
            folder = destination / name
            folder.mkdir(parents=True, exist_ok=True)
            parent = acc[acc.account_id.isin(subset)].sort_values("account_id").copy()
            child = tr[tr.account_id.isin(subset)].copy()
            mapping = pd.Series(np.arange(len(parent)), index=parent.account_id)
            parent["account_id"] = mapping.to_numpy()
            child["account_id"] = child.account_id.map(mapping)
            parent.to_csv(folder / "account.csv", index=False)
            child.to_csv(folder / "trans.csv", index=False)
            for schema in ("account_domain.json", "trans_domain.json", "dataset_meta.json"):
                shutil.copyfile(source / schema, folder / schema)
        (destination / "generating").mkdir(exist_ok=True)
        marker.touch()


def collect(ds, model, arm, seed, output_name, skeleton=None, *, output_suffix="", source=None):
    if source is None:
        source = ROOT / "data" / ds / "generating"
    destination = RESULTS / "generated" / ds / model / arm / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    child = source / f"child_{output_name}_{model}{output_suffix}.csv"
    if not child.is_file():
        raise FileNotFoundError(child)
    times = pd.read_csv(child, usecols=["entity", "t_offset"])
    if times.empty or times.entity.isna().any() or not np.isfinite(times.t_offset).all():
        raise ValueError(f"Invalid generated event table: {child}")
    target = destination / "child.csv"
    partial = target.with_suffix(".tmp")
    shutil.copyfile(child, partial)
    os.replace(partial, target)
    counts = source / f"counts_{output_name}_{model}{output_suffix}.csv"
    if counts.is_file():
        shutil.copyfile(counts, destination / "counts.csv")
    inputs = [ROOT / "data" / ds / "raw" / f"{table}.csv" for table in ("account", "trans")]
    if skeleton is not None:
        inputs.append(skeleton)
    stamp(target, inputs=inputs, ds=ds, model=model, arm=arm, seed=seed, train_seed=TRAIN_SEED)
    observed = {"entities": int(times.entity.nunique()), "events": len(times)}
    if skeleton is not None:
        reference = pd.read_csv(skeleton, usecols=["account_id", "t_offset"])
        got = times.assign(second=np.rint(times.t_offset * 86400)).groupby(["entity", "second"]).size()
        expected = reference.assign(second=np.rint(reference.t_offset * 86400)).groupby(
            ["account_id", "second"]
        ).size()
        delta = got.rename_axis(index=expected.index.names).subtract(expected, fill_value=0)
        observed.update({
            "scaffold_events": len(reference),
            "missing_scaffold_events": int(-delta.clip(upper=0).sum()),
            "extra_or_moved_events": int(delta.clip(lower=0).sum()),
        })
    (destination / "sample.json").write_text(json.dumps(observed, indent=2))


def train_and_generate(ds, model, *, only_arm=None):
    script, base, retrofit, base_out, skel_out, mode = MODELS[model]
    training = RESULTS / "state" / f"{ds}_{model}_train.ok"
    prepare_skeletons(ds)
    (ROOT / "data" / ds / "generating").mkdir(parents=True, exist_ok=True)
    (ROOT / "models" / ds).mkdir(parents=True, exist_ok=True)
    if model in TRAIN_SEPARATELY and not training.exists():
        args = ["train", "--ds", ds, "--seed", str(TRAIN_SEED)]
        if model in {"rtf", "tabularargn"}:
            args += ["--device", "cuda"]
        env = {"TIMEFIRST_CLAVA_TRAIN_ONLY": "1"} if model == "clavaddpm" else {}
        call(model, "adapter.py", args, f"{ds}_{model}_train.log", **env)
        training.touch()
    for arm, treatment, output in (("base", base, base_out), ("timefirst", retrofit, skel_out)):
        if only_arm is not None and arm != only_arm:
            continue
        for seed in GENERATION_SEEDS:
            if model == "rtf" and arm == "timefirst":
                generate_rtf_seed(ds, seed)
                continue
            prefix = f"{ds}_{model}_{arm}_s{seed}"
            done = RESULTS / "state" / f"{prefix}.ok"
            if done.is_file():
                continue
            args = ["--ds", ds, "--treatment", treatment, "--seed", str(seed)]
            if script == "adapter.py":
                args = ["generate", *args, "--device", "cuda"]
            if arm == "timefirst":
                args += ["--nmode", mode]
            if model in {"rctgan", "rdbdiff", "reldiff"}:
                args += ["--train-seed", str(TRAIN_SEED)]
            env = {}
            if model == "rtf" and arm == "base":
                # The full Coupon contract used eight parents per generation batch.
                env["TIMEFIRST_RTF_GEN_BATCH"] = "8" if ds == "coupon" else "16"
            if model == "reldiff":
                # The original GPU schedule used separate workspaces. Serial runs
                # use the same run IDs, batch size (4096) and measured loader sizes.
                workers = {("coupon", "base"): 8, ("coupon", "timefirst"): 6,
                           ("berka", "timefirst"): 2}.get((ds, arm), 0)
                env["RELDIFF_WORKERS"] = str(workers)
                env["RELDIFF_SKIP_TRAIN"] = "1" if seed != GENERATION_SEEDS[0] else "0"
            skeleton = None
            with lock(f"{ds}_{model}_output"):
                if done.is_file():
                    continue
                if arm == "timefirst":
                    skeleton = RESULTS / "skeletons" / ds / f"{mode}_s{seed}.csv"
                    env["TIMEFIRST_SKELETON"] = str(skeleton)
                if (ds, model, arm, seed) == ("coupon", "rtf", "base", 3):
                    coupon_rtf_shards(args, prefix)
                else:
                    call(model, script, args, f"{prefix}.log", **env)
                    collect(ds, model, arm, seed, output, skeleton)
                done.touch()


def coupon_rtf_shards(args, prefix):
    """Repeat the recorded seed-3 partition, even when only one GPU is available."""
    data = ROOT / "data/coupon"
    work = RESULTS / "work" / prefix
    work.mkdir(parents=True, exist_ok=True)
    accounts = pd.read_csv(data / "raw/account.csv", usecols=["account_id"])["account_id"]
    parts = []
    paths = []
    for index in range(2):
        tag = f"_s3_shard{index}"
        child = data / "generating" / f"child_sreal_rtf{tag}.csv"
        receipt = work / f"shard{index}.ok"
        if not (receipt.is_file() and child.is_file()):
            call("rtf", "adapter.py", [*args, "--tag", tag, "--shard", str(index), "2"],
                 f"{prefix}_shard{index}.log", TIMEFIRST_RTF_GEN_BATCH="8")
        part = pd.read_csv(child)
        if part.empty or not part.entity.isin(accounts.iloc[index::2]).all():
            raise ValueError(f"Unexpected customer IDs in {child}")
        receipt.touch()
        parts.append(part)
        paths.append(child)
    merged = pd.concat(parts, ignore_index=True).sort_values("entity", kind="stable")
    merged.to_csv(work / "child_sreal_rtf.csv", index=False)
    merged.groupby("entity").size().rename("N").to_csv(work / "counts_sreal_rtf.csv")
    collect("coupon", "rtf", "base", 3, "sreal", source=work)
    stamp(RESULTS / "generated/coupon/rtf/base/seed_3/child.csv",
          inputs=[data / "raw/account.csv", data / "raw/trans.csv", *paths],
          code=[__file__, ROOT / "baselines/rtf/adapter.py"], ds="coupon", model="rtf",
          arm="base", seed=3, train_seed=TRAIN_SEED, shards=2, gen_batch=8)


def generate_rtf_seed(ds, seed):
    """Generate from an existing checkpoint without altering shared adapter files."""
    if not (RESULTS / "state" / f"{ds}_rtf_train.ok").is_file():
        raise RuntimeError(f"RTF training has not completed for {ds}")
    prefix = f"{ds}_rtf_timefirst_s{seed}"
    done = RESULTS / "state" / f"{prefix}.ok"
    with lock(prefix):
        if done.is_file():
            return
        skeleton = RESULTS / "skeletons" / ds / f"gn_s{seed}.csv"
        tag = f"_parallel_s{seed}"
        call("rtf", "adapter.py", [
            "generate", "--ds", ds, "--treatment", "useg", "--seed", str(seed),
            "--device", "cuda", "--nmode", "gn", "--tag", tag, "--skeleton", str(skeleton),
        ], f"{prefix}.log")
        collect(ds, "rtf", "timefirst", seed, "useg-ngn", skeleton, output_suffix=tag)
        done.touch()


def prepare_sweep(ds):
    if str(ROOT / "g") not in sys.path:
        sys.path.insert(0, str(ROOT / "g"))
    from lgcp_t import LGCP_T
    from sweep_t import MAKERS

    directory = RESULTS / "skeletons" / ds
    directory.mkdir(parents=True, exist_ok=True)
    with lock(f"{ds}_sweep_skeletons"):
        paths = {(name, seed): directory / f"{name}_s{seed}.csv"
                 for name in TEMPORAL_VARIANTS for seed in GENERATION_SEEDS}
        if all(path.exists() for path in paths.values()):
            return
        temporal = LGCP_T(ds, seed=TRAIN_SEED)
        for (name, seed), path in paths.items():
            temporal.rng_resid = np.random.default_rng(seed + 10_000_019)
            sample = MAKERS[name](temporal, seed)
            parts = [pd.DataFrame({"account_id": account, "seq": range(len(times)), "t_offset": times})
                     for account, times in sample.items()]
            pd.concat(parts, ignore_index=True).to_csv(path.with_suffix(".tmp"), index=False)
            os.replace(path.with_suffix(".tmp"), path)


def generate_diagnostic(ds, model, kind):
    if kind == "privacy" and model in PRIVACY_MODELS:
        prepare_privacy_data(ds)
        train_and_generate(f"{ds}_mia", model)
        return
    if kind != "sweep" or model not in SWEEP_MODELS:
        raise ValueError(f"Unsupported diagnostic: {kind}/{model}")
    if not (RESULTS / "state" / f"{ds}_{model}_train.ok").is_file():
        raise RuntimeError(f"Run generate for {ds}/{model} before the sweep")
    prepare_sweep(ds)
    directory = RESULTS / "skeletons" / ds
    script, _, treatment, _, _, _ = MODELS[model]
    output_names = {"tabularargn": "skel", "clavaddpm": "posthoc"}
    for variant in TEMPORAL_VARIANTS:
        for seed in GENERATION_SEEDS:
            arm = f"{kind}-{variant}"
            prefix = f"{ds}_{model}_{arm}_s{seed}"
            done = RESULTS / "state" / f"{prefix}.ok"
            if done.exists():
                continue
            path = directory / f"{variant}_s{seed}.csv"
            args = ["--ds", ds, "--treatment", treatment, "--nmode", "matched", "--seed", str(seed)]
            if script == "adapter.py":
                args = ["generate", *args, "--device", "cuda"]
            with lock(f"{ds}_{model}_output"):
                call(model, script, args, f"{prefix}.log", TIMEFIRST_SKELETON=str(path))
                collect(ds, model, arm, seed, output_names[model], path)
                done.touch()


def evaluate(ds, model):
    from eval.score import score

    directory = RESULTS / "metrics" / ds
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in ("base", "timefirst"):
        for seed in GENERATION_SEEDS:
            path = RESULTS / "generated" / ds / model / arm / f"seed_{seed}/child.csv"
            destination = directory / f"{model}_{arm}_s{seed}.json"
            if destination.is_file():
                row = json.loads(destination.read_text())
            else:
                if not (RESULTS / "state" / f"{ds}_{model}_{arm}_s{seed}.ok").is_file():
                    continue
                metrics = score(ds, path)
                row = {"dataset": ds, "model": model, "arm": arm, "seed": seed, **metrics}
                destination.write_text(json.dumps(row, indent=2))
            rows.append(row)
    if len(rows) != 2 * len(GENERATION_SEEDS):
        return False
    summary = pd.DataFrame(rows).groupby("arm")[list(FIDELITY_METRICS)]
    summary.agg(["mean", "std"]).to_csv(directory / f"{model}_summary.csv")
    return True


def summarize():
    """Write paper-wide tables only after every expected per-seed file exists."""
    files = [RESULTS / "metrics" / ds / f"{model}_{arm}_s{seed}.json"
             for ds in DATASETS for model in MODELS for arm in ("base", "timefirst")
             for seed in GENERATION_SEEDS]
    results = pd.DataFrame(json.loads(path.read_text()) for path in files)
    results.to_csv(RESULTS / "main_per_seed.csv", index=False)
    grouped = results.groupby(["dataset", "model", "arm"])[list(FIDELITY_METRICS)]
    grouped.agg(["mean", "std"]).to_csv(RESULTS / "main_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate", "evaluate", "privacy", "sweep", "all"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    if args.stage == "prepare" and args.model:
        parser.error("prepare is shared across models; omit --model")
    diagnostics = {"privacy": PRIVACY_MODELS, "sweep": SWEEP_MODELS}
    eligible = diagnostics.get(args.stage, MODELS)
    if args.model and args.model not in eligible:
        parser.error(f"{args.stage} only supports {', '.join(eligible)}")
    datasets = [args.dataset] if args.dataset else DATASETS
    models = [args.model] if args.model else eligible
    for ds in datasets:
        if args.stage == "prepare":
            prepare_skeletons(ds)
            continue
        for model in models:
            if args.stage in ("generate", "all"):
                train_and_generate(ds, model)
            if args.stage in ("evaluate", "all") and not evaluate(ds, model):
                raise RuntimeError(f"Incomplete generation for {ds}/{model}, run generate first")
            for kind, supported in diagnostics.items():
                if args.stage in (kind, "all") and model in supported:
                    generate_diagnostic(ds, model, kind)
    if args.stage in ("evaluate", "all") and not args.dataset and not args.model:
        summarize()


if __name__ == "__main__":
    main()
