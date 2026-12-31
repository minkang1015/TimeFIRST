"""Reproduce the four downstream tasks reported in the TimeFIRST paper."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

TASKS = {
    "berka": ("volume_up", 7, "AP"),
    "coupon": ("next_visit", 28, "RMSLE"),
    "online_retail": ("orders_down", 28, "AP"),
    "sparkov": ("spending_by_hour_band", 28, "RMSLE"),
}
MODELS = ("tabularargn", "clavaddpm", "rtf", "rctgan", "rdbdiff", "reldiff", "rgcld")
SEEDS = (1, 2, 3)
PREDICTOR_SEED = 9
LOOKBACK = 28


def read_events(path, dataset, key):
    value = "log_page" if dataset == "coupon" else "log_amount"
    columns = pd.read_csv(path, nrows=0).columns
    if dataset == "online_retail" and value not in columns:
        value = "log_amt"
    events = pd.read_csv(path, usecols=[key, "t_offset", value]).rename(
        columns={key: "entity", value: "value"}
    )
    if events.entity.isna().any() or not np.isfinite(events[["t_offset", "value"]]).all().all():
        raise ValueError(f"Missing or non-finite event data in {path}")
    events["value"] = events.value.clip(lower=0)
    return events


def examples(events, dataset, origins, end):
    """Use half-open windows. Only entities active in the past 28 days qualify."""
    _, horizon, _ = TASKS[dataset]
    offsets = events.t_offset.to_numpy(dtype=float)
    days = np.floor(offsets + 1e-9).astype(int)
    valid = (days >= 0) & (days < end)
    if not valid.any():
        raise ValueError("No events in the evaluation period")
    days = days[valid]
    ids, entities = pd.factorize(events.loc[valid, "entity"], sort=True)
    size = len(entities) * end
    index = ids * end + days
    values = np.expm1(events.loc[valid, "value"].to_numpy(dtype=float))

    def daily(weights=None):
        return np.bincount(index, weights=weights, minlength=size).reshape(-1, end)

    def prefix(array):
        return np.pad(array.cumsum(axis=1), ((0, 0), (1, 0)))

    count = daily()
    counts, active, amount = [prefix(a) for a in (count, count > 0, daily(values))]
    if dataset == "online_retail":
        purchases = prefix(daily(values > 0))
    elif dataset == "coupon":
        next_event = np.full(size, np.inf)
        np.minimum.at(next_event, index, offsets[valid])
        waiting = np.minimum.accumulate(next_event.reshape(-1, end)[:, ::-1], axis=1)[:, ::-1]
    elif dataset == "sparkov":
        band = np.floor((offsets[valid] - days) * 4 + 1e-9).astype(int) % 4
        bands = [prefix(daily(np.where(band == i, values, 0))) for i in range(4)]

    inputs, labels = [], []
    for start in origins:
        if start < LOOKBACK or start + horizon > end:
            raise ValueError(f"Invalid origin: {start}")
        history = amount if dataset == "online_retail" else counts
        recent = history[:, start] > history[:, start - LOOKBACK]
        if not recent.any():
            continue

        def delta(array, left, right):
            return array[recent, right] - array[recent, left]

        features = [delta(a, start - w, start)
                    for a in (counts, active, amount) for w in (7, 14, LOOKBACK)]
        if dataset == "berka":
            target = delta(counts, start, start + horizon) > delta(counts, start - horizon, start)
        elif dataset == "online_retail":
            target = delta(purchases, start, start + horizon) < delta(purchases, start - horizon, start)
        elif dataset == "coupon":
            target = np.clip(waiting[recent, start] - start, 0, horizon)
        else:
            features.extend(delta(a, start - LOOKBACK, start) for a in bands)
            target = np.column_stack([delta(a, start, start + horizon) for a in bands])
        inputs.append(np.column_stack(features))
        labels.append(target)
    if not inputs:
        raise ValueError("No active entities in the observation windows")
    return np.concatenate(inputs), np.concatenate(labels)


def score(dataset, train, test):
    x, y = train
    xt, yt = test
    if TASKS[dataset][2] == "AP":
        if np.unique(y).size != 2:
            raise ValueError("AP training requires both classes")
        model = XGBClassifier(random_state=PREDICTOR_SEED, n_jobs=1).fit(x, y)
        return average_precision_score(yt, model.predict_proba(xt)[:, 1])

    predictions = []
    for target in y.reshape(len(y), -1).T:
        model = HistGradientBoostingRegressor(random_state=PREDICTOR_SEED)
        model.fit(x, np.log1p(target))
        predictions.append(np.maximum(np.expm1(model.predict(xt)), 0))
    # Pool all examples and time bands before taking the square root.
    predicted = np.column_stack(predictions).reshape(yt.shape)
    return np.sqrt(np.mean((np.log1p(predicted) - np.log1p(yt)) ** 2))


def evaluate(job):
    dataset, model, arm, seed, path, end, test = job
    task, days, metric = TASKS[dataset]
    origins = range(LOOKBACK, end - 2 * days + 1, 7)
    train = examples(read_events(path, dataset, "entity"), dataset, origins, end)
    return dict(dataset=dataset, days=days, task=task, metric=metric, model=model,
                arm=arm, seed=seed, score=score(dataset, train, test))


def jobs(root, datasets, models, layout):
    for dataset in datasets:
        real = read_events(root / "data" / dataset / "raw/trans.csv", dataset, "account_id")
        end = int(np.floor(real.t_offset.max()))
        test = examples(real, dataset, [end - TASKS[dataset][1]], end)
        for model in models:
            for arm, tag in (("base", "model"), ("timefirst", "skel")):
                for seed in SEEDS:
                    if layout == "expanded":
                        path = root / "results/generated" / dataset / model / arm / f"seed_{seed}/child.csv"
                    else:
                        path = root / "data" / dataset / "generating" / f"{model}_{tag}_s{seed}.csv"
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    yield dataset, model, arm, seed, path, end, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--layout", choices=("main", "expanded"), default="expanded")
    parser.add_argument("--dataset", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--model", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/final_utility"))
    args = parser.parse_args()
    tasks = jobs(args.root, args.dataset, args.model, args.layout)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = pd.DataFrame(pool.map(evaluate, tasks))
    keys = ["dataset", "days", "task", "metric", "model"]
    paired = scores.pivot(index=keys + ["seed"], columns="arm", values="score")
    if not np.isfinite(paired.values).all() or not paired.groupby(level=keys).size().eq(len(SEEDS)).all():
        raise ValueError("Incomplete or non-finite seed scores")
    summary = paired.groupby(level=keys).agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    args.output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output / "scores.csv", index=False)
    summary.to_csv(args.output / "summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
