"""Single source of truth for the three table axes (ts, cs, lg). Every number in the paper comes from here.

Keeping every metric definition in one place ensures each reported number is computed under a
single, known definition.

  ts  time axis    = (active-span KS similarity + inter-event KS similarity) / 2
  cs  value axis   = mean of numeric-column KS similarity and categorical-column TV complement
  joint-FF coupling = complement of the count-vs-active-span 2D Fasano-Franceschini KS (the core §5.2 axis)
  coup coupling    = Spearman correlation between t and the cumulative column within an entity (entity mean)
  lg  longitudinal = mean of the three Seq2Synth longitudinal metrics
                 (FirstDifferenceKSComplement · TransitionMatrixTVDComplement ·
                  AutoCorrelationSimilarity)

lg note: on datasets with no categorical column (online_retail), TransitionMatrix returns a float NaN,
not None. Filtering with `is not None` alone lets the NaN into the mean and makes the whole thing NaN,
so we keep only finite values.

The Seq2Synth call arguments were carried over verbatim from the metadata of the existing outputs.
We verified that the real-side diagnostics (n_real_rows, n_real_flows, time_points) exactly match
the stored metadata.

  from eval.score import ts, cs, lg, VAL
  python3 eval/score.py <ds> <child.csv>      # score one file
"""
from __future__ import annotations

import os
import sys
import warnings

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# Value columns per dataset (numeric, categorical) — same meaning as the adapter CFG. This is the single definition site.
VAL = {
    "berka":         (["log_amount", "log_balance"], ["cat_code"]),
    "coupon":        (["log_page", "log_cumpage"],   ["cat_code"]),
    "online_retail": (["log_amount", "log_cumamt"],  []),
    "sparkov":       (["log_amount", "log_cumamt"],  ["cat_code"]),
}

# Cumulative column used by coupling — a column that increases monotonically over time within an entity.
CUM = {"berka": "log_balance", "coupon": "log_cumpage",
       "online_retail": "log_cumamt", "sparkov": "log_cumamt"}

# Longitudinal settings (ported from the original Seq2Synth call metadata). Only the
# autocorrelation mode and lag survive the native port below; the TT-Wasserstein knobs
# (n_fft_components, tt_*) were dropped because that term is not part of the axis.
LG_KW = dict(flow_independence="dependent", max_lag=12)


def val_of(ds):
    """Suffixed contracts like `berka_free` / `sparkov_hires` use the same value columns."""
    for base in VAL:
        if ds == base or ds.startswith(base + "_"):
            return VAL[base]
    raise KeyError(f"value columns not registered: {ds}")


def real_of(ds):
    return pd.read_csv(f"{D}/data/{ds}/raw/trans.csv")


def ts(real, syn):
    """Time axis — mean KS similarity of the active-span and inter-event distributions.

    Round to 9 digits (≈86μs) before feeding KS. ks_2samp is a rank test, so it reacts even to
    the last floating-point bit (ULP) — even among models that carry the skeleton verbatim, if
    denormalizing t_offset back to float leaves a nanosecond residual (measured: coupon clava,
    10 entities, up to 7.4ns), the KS step shifts by 1/N and the +skel ts diverges by 0.001 across
    models. 9 digits is far below any dataset's actual resolution
    (minimum, seconds = 1.16e-5 day), so it removes this noise with no signal loss."""
    rs = real.sort_values(["account_id", "t_offset"])
    ss = syn.sort_values(["entity", "t_offset"])
    ri = rs.groupby("account_id")["t_offset"].diff().dropna().round(9)
    si = ss.groupby("entity")["t_offset"].diff().dropna().round(9)
    rd = rs.groupby("account_id")["t_offset"].agg(lambda x: x.max() - x.min()).round(9)
    sd = ss.groupby("entity")["t_offset"].agg(lambda x: x.max() - x.min()).round(9)
    return float(((1 - ks_2samp(rd, sd).statistic) + (1 - ks_2samp(ri, si).statistic)) / 2)


def _prep(ds, real, syn):
    """Shared by cross_sectional and sd — real/synth pair keeping only entity, t_offset, and value columns."""
    num, cat = val_of(ds)
    keep = ["entity", "t_offset"] + num + cat
    r = real.rename(columns={"account_id": "entity"})
    r = r[[c for c in keep if c in r.columns]].reset_index(drop=True)
    s = syn[[c for c in keep if c in syn.columns]].reset_index(drop=True)
    return r, s, num, cat


def cs(ds, real, syn, full=False):
    """Cross-sectional axis (§5.1) — CS = (1/M) Σ_m Sim(X_m), the flat mean over the M mark columns
    of the per-column cross-sectional similarity: KS similarity for numeric columns, total-variation
    similarity for categorical columns. Both are measured **per real timestamp and averaged**, after
    **bucketing time to days**.

    Only the KS/TV (marginal-shape) terms enter the reported axis — this is exactly SDMetrics' "Column
    Shapes". The other five cross-sectional terms (StatisticSimilarity, CorrelationSim, RangeCoverage,
    CategoryCoverage, ContingencySim) are computed and available via `full=True` for the appendix
    breakdown, but are not reported in the main table: StatisticSimilarity/RangeCoverage/CategoryCoverage
    are strict subsets of KS/TV, and ContingencySim needs ≥2 categorical columns (always NaN here).

    Day bucketing: cross_sectional compares, at each distinct real timestamp, the value distribution of
    the events at that instant. At source resolution (seconds/minutes) timestamps barely overlap (~1
    event per section → every metric meaningless, coupon raw .000); rounding t_offset to days pools
    events per section (coupon day bucket 242.6) so the metrics are meaningful and fast. Day is the
    common observation unit across all four datasets; the bucket drives the value (coupon day .934 /
    hour .763 / second .000).

    `full=True` returns the seven-metric summary dict (appendix). Native port of Seq2Synth's
    cross_sectional compute (functions prefixed `_cs_`); the KS/TV terms were validated bit-for-bit
    against the original on 8 files (cat / no-cat, aligned / misaligned arms)."""
    r, s, num, cat = _prep(ds, real, syn)
    r["t_offset"] = np.round(r["t_offset"])
    s["t_offset"] = np.round(s["t_offset"])
    summary, kt = _cs_compute_all(r, s, time_col="t_offset", key_col="entity",
                                  num_cols=num, cat_cols=cat)
    if full:
        return summary
    v = [x for x in list(kt["ks"].values()) + list(kt["tv"].values()) if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def sd(ds, real, syn, full=False):
    """Global value axis — SD = (1/M) Σ_m Sim(X_m), the flat mean over the M mark columns of the
    **whole-column** (no time bucketing) marginal similarity: KS for numeric, TV for categorical.
    This is SDMetrics' "Column Shapes" measured globally — the counterpart of cs, which measures the
    same KS/TV per timestamp. sd is fast and insensitive to time resolution.

    As in cs, only the KS/TV terms enter the reported axis. The other six SDMetrics terms
    (StatisticSimilarity, CorrelationSim, RangeCoverage, CategoryCoverage, ContingencySim,
    StatisticMSAS) are computed and available via `full=True` for the appendix; ContingencySim and
    StatisticMSAS are always NaN here (no ≥2-categorical columns; no sequence pairs passed).

    `full=True` returns the eight-metric summary dict (appendix). Native port of Seq2Synth's sdmetric
    compute (functions prefixed `_sd_`; the KS/TV terms keep the standard `sdmetrics` package).
    Validated bit-for-bit against the original."""
    r, s, num, cat = _prep(ds, real, syn)
    summary, kt = _sd_compute_all(r, s, num_cols=num, cat_cols=cat)
    if full:
        return summary
    v = [x for x in list(kt["ks"].values()) + list(kt["tv"].values()) if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


# ── Longitudinal metrics: native port of the three Seq2Synth longitudinal scores ──
# score.lg used to call seq2synth's compute_all_longitudinal_metrics, which — regardless of
# LG_KEYS — always also computes a TT-Wasserstein term that needs the optional POT package,
# is slow, and prints a per-column log; that term is then discarded. The three metrics we keep
# depend only on ks_2samp + pandas, so they are ported here verbatim. Validated bit-for-bit
# (|diff|=0 on 8 files spanning cat/no-cat and aligned/misaligned arms).

def _lg_first_diff_ks(dr, dsy, key, tcol, col):
    """FirstDifferenceKSComplement — 1 − KS statistic of within-entity first differences Δx."""
    def diffs(df):
        out = []
        for _, g in df.groupby(key):
            v = g.sort_values(tcol)[col].dropna().to_numpy(float)
            if len(v) >= 2:
                out.extend(np.diff(v))
        return np.asarray(out, float)
    rd, sd = diffs(dr), diffs(dsy)
    if len(rd) < 2 or len(sd) < 2:
        return np.nan
    if np.std(rd) == 0 and np.std(sd) == 0 and np.isclose(rd[0], sd[0]):
        return 1.0
    return 1.0 - ks_2samp(rd, sd).statistic


def _lg_transition_tvd(dr, dsy, key, tcol, col):
    """TransitionMatrixTVDComplement — mean 1−TVD/(2K) of P(to|from,t) over the shared time grid.

    build only counts transitions whose timestamps land on adjacent real-grid points, so an arm at
    source resolution (self/native) misaligns with the daily-rounded real grid and returns nan, while
    the skeleton arm (T̃=T) aligns. Rounding both arms to days (below) makes both align, so the metric
    is computed symmetrically for every arm rather than appearing only on the skeleton side."""
    grid = pd.Index(sorted(dr[tcol].dropna().unique()))
    nxt = {grid[i]: grid[i + 1] for i in range(len(grid) - 1)}
    if not nxt:
        return np.nan

    def probs(df):
        w = df[[key, tcol, col]].dropna(subset=[key]).sort_values([key, tcol])
        if w.empty:
            return pd.Series(dtype=float), pd.Index([])
        nc = w.groupby(key, sort=False)[col].shift(-1)
        nt = w.groupby(key, sort=False)[tcol].shift(-1)
        tr = pd.DataFrame({"time": w[tcol].to_numpy(), "next_time": nt.to_numpy(),
                           "from": w[col].to_numpy(), "to": nc.to_numpy()}
                          ).dropna(subset=["time", "next_time", "from", "to"])
        exp = tr["time"].map(nxt)
        tr = tr[exp.notna() & tr["next_time"].eq(exp)]
        if tr.empty:
            return pd.Series(dtype=float), pd.Index([])
        cats = pd.Index(pd.unique(tr[["from", "to"]].to_numpy().ravel()))
        cnt = tr.groupby(["time", "from", "to"], sort=False).size()
        tot = cnt.groupby(level=["time", "from"], sort=False).transform("sum")
        return (cnt / tot).astype(float), cats
    rp, rc = probs(dr)
    sp, sc = probs(dsy)
    if rp.empty or sp.empty:
        return np.nan
    allc = pd.Index(pd.unique(np.concatenate([rc.to_numpy(), sc.to_numpy()])))
    if len(allc) == 0:
        return np.nan
    T = rp.index.get_level_values("time").unique().intersection(
        sp.index.get_level_values("time").unique())
    if len(T) == 0:
        return np.nan
    ra, sa = (rp[rp.index.get_level_values("time").isin(T)]
              .align(sp[sp.index.get_level_values("time").isin(T)], fill_value=0.0))
    tvd = (ra - sa).abs().groupby(level="time").sum()
    scores = 1.0 - tvd / (2 * len(allc))
    return float(scores.mean()) if not scores.empty else np.nan


def _lg_acf(series, max_lag):
    """ACF for lags 1..max_lag (clipped to len−1); zeros when the series is constant."""
    n = len(series)
    if n < max_lag + 1:
        max_lag = n - 1
    if max_lag <= 0:
        return np.array([])
    mean, var = np.mean(series), np.var(series)
    if var == 0:
        return np.zeros(max_lag)
    return np.array([np.mean((series[:n - h] - mean) * (series[h:] - mean)) / var
                     for h in range(1, max_lag + 1)])


def _lg_acf_similarity(dr, dsy, key, tcol, col, max_lag):
    """AutoCorrelationSimilarity (dependent / macro-trajectory mode) — 1 − MAE(ACF_real, ACF_syn)/2.

    The macro trajectory is the cross-sectional mean of the column at each time point."""
    def macro(df):
        return df.groupby(tcol)[col].mean().sort_index().to_numpy(float)
    rm, sm = macro(dr), macro(dsy)
    if len(rm) < max_lag + 1 or len(sm) < max_lag + 1:
        return np.nan
    ra, sa = _lg_acf(rm, max_lag), _lg_acf(sm, max_lag)
    if len(ra) == 0 or len(sa) == 0:
        return np.nan
    H = min(len(ra), len(sa))
    return 1.0 - np.mean(np.abs(ra[:H] - sa[:H])) / 2.0


def lg(ds, real, syn):
    """Longitudinal axis — finite mean of the three Seq2Synth longitudinal metrics, **time bucketed
    to days** (rounding both arms onto the day grid makes the transition matrix align with real and
    symmetric across arms; without it the self/native arm misaligns and drops the TM term, averaging
    a different metric set than the skeleton arm and producing a spurious gap).

    Each metric is the finite mean over its columns: FirstDifferenceKSComplement and
    AutoCorrelationSimilarity (dependent mode, max_lag=%d) over the numeric columns, and
    TransitionMatrixTVDComplement over the categorical columns; the axis is the finite mean of the
    three. Ported from Seq2Synth and validated to match it exactly.""" % LG_KW["max_lag"]
    r, s, num, cat = _prep(ds, real, syn)
    r["t_offset"] = np.round(r["t_offset"].to_numpy())
    s["t_offset"] = np.round(s["t_offset"].to_numpy())

    def fmean(vals):
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else np.nan
    ml = LG_KW["max_lag"]
    fd = fmean([_lg_first_diff_ks(r, s, "entity", "t_offset", c) for c in num])
    tm = fmean([_lg_transition_tvd(r, s, "entity", "t_offset", c) for c in cat])
    ac = fmean([_lg_acf_similarity(r, s, "entity", "t_offset", c, ml) for c in num])
    v = [x for x in (fd, tm, ac) if np.isfinite(x)]
    return float(sum(v) / len(v)) if v else float("nan")


# ── Cross-sectional value metrics: native port of Seq2Synth's run_cross_sectional ──
# For each distinct real timestamp, compare the real and synthetic value distributions of the events
# at that instant; the axis is the finite mean of the seven per-metric summary values. Ported verbatim
# from seq2synth/metrics/cross_sectional/run_cross_sectional.py (CLI/IO/config wrapping stripped).

def _cs_slice(grouped, t, feature_col):
    """The `feature_col` values of the events at time `t` (dropna); empty Series if absent."""
    if t not in grouped.groups:
        return pd.Series(dtype=float)
    group = grouped.get_group(t)
    if feature_col not in group.columns:
        return pd.Series(dtype=float)
    return group[feature_col].dropna()


def _cs_ks_complement(real_grouped, synth_grouped, times, num_col):
    """Per-timestamp 1 − KS statistic of the numeric column, averaged over timestamps."""
    scores = []
    for t in times:
        real_slice = pd.to_numeric(_cs_slice(real_grouped, t, num_col), errors="coerce").dropna()
        synth_slice = pd.to_numeric(_cs_slice(synth_grouped, t, num_col), errors="coerce").dropna()
        if len(real_slice) == 0 or len(synth_slice) == 0:
            continue
        ks_stat, _ = ks_2samp(real_slice.values, synth_slice.values)
        scores.append(1.0 - ks_stat)
    return float(np.mean(scores)) if scores else np.nan


def _cs_statistic_similarity(real_grouped, synth_grouped, times, num_col, epsilon=1e-10):
    """Per-timestamp mean/median/std agreement, range-normalised and clipped to [0,1]."""
    stat_funcs = {"mean": np.mean, "median": np.median, "std": np.std}
    all_scores = []
    for stat_func in stat_funcs.values():
        real_stats = {}
        synth_stats = {}
        for t in times:
            real_slice = pd.to_numeric(_cs_slice(real_grouped, t, num_col), errors="coerce").dropna()
            synth_slice = pd.to_numeric(_cs_slice(synth_grouped, t, num_col), errors="coerce").dropna()
            if len(real_slice) > 0:
                real_stats[t] = stat_func(real_slice.values)
            if len(synth_slice) > 0:
                synth_stats[t] = stat_func(synth_slice.values)
        if not real_stats:
            continue
        real_values = list(real_stats.values())
        range_real = max(real_values) - min(real_values)
        scores = [
            np.clip(1.0 - abs(real_stats[t] - synth_stats[t]) / (range_real + epsilon), 0.0, 1.0)
            for t in times
            if t in real_stats and t in synth_stats
        ]
        if scores:
            all_scores.append(np.mean(scores))
    return float(np.mean(all_scores)) if all_scores else np.nan


def _cs_range_coverage(real_grouped, synth_grouped, times, num_col):
    """Per-timestamp fraction of synthetic values inside the real [min,max], averaged."""
    scores = []
    for t in times:
        real_slice = pd.to_numeric(_cs_slice(real_grouped, t, num_col), errors="coerce").dropna()
        synth_slice = pd.to_numeric(_cs_slice(synth_grouped, t, num_col), errors="coerce").dropna()
        if len(real_slice) == 0 or len(synth_slice) == 0:
            continue
        scores.append(((synth_slice >= real_slice.min()) & (synth_slice <= real_slice.max())).mean())
    return float(np.mean(scores)) if scores else np.nan


def _cs_tv_complement(real_grouped, synth_grouped, times, cat_col):
    """Per-timestamp 1 − total-variation distance of the category distribution, averaged."""
    scores = []
    for t in times:
        real_slice = _cs_slice(real_grouped, t, cat_col).astype(str)
        synth_slice = _cs_slice(synth_grouped, t, cat_col).astype(str)
        if len(real_slice) == 0 or len(synth_slice) == 0:
            continue
        all_categories = set(real_slice.unique()) | set(synth_slice.unique())
        real_counts = real_slice.value_counts(normalize=True)
        synth_counts = synth_slice.value_counts(normalize=True)
        tvd = 0.5 * sum(abs(real_counts.get(c, 0.0) - synth_counts.get(c, 0.0)) for c in all_categories)
        scores.append(1.0 - tvd)
    return float(np.mean(scores)) if scores else np.nan


def _cs_category_coverage(real_grouped, synth_grouped, times, cat_col):
    """Per-timestamp fraction of real categories that also appear in synthetic, averaged."""
    scores = []
    for t in times:
        real_slice = _cs_slice(real_grouped, t, cat_col).astype(str)
        synth_slice = _cs_slice(synth_grouped, t, cat_col).astype(str)
        if len(real_slice) == 0:
            continue
        real_cats = set(real_slice.unique())
        synth_cats = set(synth_slice.unique()) if len(synth_slice) > 0 else set()
        scores.append(len(real_cats & synth_cats) / len(real_cats))
    return float(np.mean(scores)) if scores else np.nan


def _cs_correlation_similarity(real_grouped, synth_grouped, times, col_x, col_y):
    """Per-timestamp Pearson-correlation agreement 1 − |ρ_real − ρ_syn|/2, averaged."""
    scores = []
    for t in times:
        if t not in real_grouped.groups or t not in synth_grouped.groups:
            continue
        real_common = real_grouped.get_group(t)[[col_x, col_y]].apply(pd.to_numeric, errors="coerce").dropna()
        synth_common = synth_grouped.get_group(t)[[col_x, col_y]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(real_common) < 3 or len(synth_common) < 3:
            continue
        if real_common[col_x].std() == 0 or real_common[col_y].std() == 0:
            continue
        if synth_common[col_x].std() == 0 or synth_common[col_y].std() == 0:
            continue
        rho_real = real_common[col_x].corr(real_common[col_y])
        rho_synth = synth_common[col_x].corr(synth_common[col_y])
        if not np.isnan(rho_real) and not np.isnan(rho_synth):
            scores.append(1.0 - abs(rho_real - rho_synth) / 2.0)
    return float(np.mean(scores)) if scores else np.nan


def _cs_contingency_similarity(real_grouped, synth_grouped, times, col_a, col_b):
    """Per-timestamp 1 − TVD of the joint (col_a, col_b) category distribution, averaged."""
    scores = []
    for t in times:
        if t not in real_grouped.groups or t not in synth_grouped.groups:
            continue
        real_sub = real_grouped.get_group(t)[[col_a, col_b]].dropna()
        synth_sub = synth_grouped.get_group(t)[[col_a, col_b]].dropna()
        if len(real_sub) == 0 or len(synth_sub) == 0:
            continue
        real_pairs = real_sub[col_a].astype(str) + "|||" + real_sub[col_b].astype(str)
        synth_pairs = synth_sub[col_a].astype(str) + "|||" + synth_sub[col_b].astype(str)
        real_probs = real_pairs.value_counts(normalize=True)
        synth_probs = synth_pairs.value_counts(normalize=True)
        all_pairs = set(real_probs.index) | set(synth_probs.index)
        tvd = 0.5 * sum(abs(real_probs.get(pair, 0.0) - synth_probs.get(pair, 0.0)) for pair in all_pairs)
        scores.append(1.0 - tvd)
    return float(np.mean(scores)) if scores else np.nan


def _cs_safe_mean(values):
    nums = [v for v in values.values() if isinstance(v, (int, float)) and not np.isnan(v)]
    return float(np.mean(nums)) if nums else np.nan


def _cs_compute_all(real_df, synth_df, time_col, key_col, num_cols, cat_cols):
    """The seven-metric cross-sectional summary dict (key_col unused, kept for signature parity)."""
    times = sorted(real_df[time_col].dropna().unique())
    if not times:
        raise ValueError("No valid timestamps found in real data")
    real_grouped = real_df.groupby(time_col)
    synth_grouped = synth_df.groupby(time_col)

    ks_scores = {c: _cs_ks_complement(real_grouped, synth_grouped, times, c) for c in num_cols}
    stat_scores = {c: _cs_statistic_similarity(real_grouped, synth_grouped, times, c) for c in num_cols}
    range_scores = {c: _cs_range_coverage(real_grouped, synth_grouped, times, c) for c in num_cols}
    tv_scores = {c: _cs_tv_complement(real_grouped, synth_grouped, times, c) for c in cat_cols}
    coverage_scores = {c: _cs_category_coverage(real_grouped, synth_grouped, times, c) for c in cat_cols}
    corr_scores = {f"{a} x {b}": _cs_correlation_similarity(real_grouped, synth_grouped, times, a, b)
                   for a, b in combinations(num_cols, 2)}
    cont_scores = {f"{a} x {b}": _cs_contingency_similarity(real_grouped, synth_grouped, times, a, b)
                   for a, b in combinations(cat_cols, 2)}

    summary = {
        "CS-KSComplement": _cs_safe_mean(ks_scores),
        "CS-TVComplement": _cs_safe_mean(tv_scores),
        "CS-StatisticSimilarity": _cs_safe_mean(stat_scores),
        "CS-CorrelationSim": _cs_safe_mean(corr_scores),
        "CS-RangeCoverage": _cs_safe_mean(range_scores),
        "CS-CategoryCoverage": _cs_safe_mean(coverage_scores),
        "CS-ContingencySim": _cs_safe_mean(cont_scores),
    }
    # summary = the seven-metric breakdown (appendix); the second dict holds the raw
    # per-column KS/TV scores so cs() can form the headline §5.1 flat mean over columns.
    return summary, {"ks": ks_scores, "tv": tv_scores}


# ── SDMetrics value metrics: native port of Seq2Synth's sdmetric.py ──
# Whole-column (global) marginal + pairwise fidelity. The KS/TV terms delegate to the standard
# `sdmetrics` package (a dependency of the original, kept). Ported verbatim from
# seq2synth/sdmetric/sdmetric.py with contingency_pairs=None, sequence_pairs=None, parallel=False —
# exactly how score.sd invoked it (so ContingencySim/StatisticMSAS come out NaN).

def _sd_normalize_categorical_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    return str(value)


def _sd_normalize_categorical_series(series):
    return series.map(_sd_normalize_categorical_value)


def _sd_tv_complement(real_col, synth_col):
    from sdmetrics.single_column import TVComplement
    try:
        return TVComplement.compute(real_data=real_col, synthetic_data=synth_col)
    except Exception:
        return np.nan


def _sd_ks_complement(real_col, synth_col):
    from sdmetrics.single_column import KSComplement
    try:
        return KSComplement.compute(real_data=real_col, synthetic_data=synth_col)
    except Exception:
        return np.nan


def _sd_statistic_similarity(real_data, synth_data, value_col, epsilon=1e-6):
    try:
        real_mean = pd.to_numeric(real_data[value_col], errors="coerce").mean()
        synth_mean = pd.to_numeric(synth_data[value_col], errors="coerce").mean()
        if pd.isna(real_mean) or pd.isna(synth_mean):
            return np.nan
        denom = max(abs(real_mean), abs(synth_mean)) + epsilon
        return float(1 - (abs(real_mean - synth_mean) / denom))
    except Exception:
        return np.nan


def _sd_category_coverage(real_data, synth_data, value_col):
    try:
        real_values = set(_sd_normalize_categorical_series(real_data[value_col].dropna()).dropna().unique())
        synth_values = set(_sd_normalize_categorical_series(synth_data[value_col].dropna()).dropna().unique())
        if not real_values:
            return np.nan
        return float(len(real_values & synth_values) / len(real_values))
    except Exception:
        return np.nan


def _sd_range_coverage(real_data, synth_data, value_col):
    try:
        real_values = pd.to_numeric(real_data[value_col], errors="coerce").dropna()
        synth_values = pd.to_numeric(synth_data[value_col], errors="coerce").dropna()
        if len(real_values) == 0 or len(synth_values) == 0:
            return np.nan
        return float(synth_values.between(real_values.min(), real_values.max(), inclusive="both").mean())
    except Exception:
        return np.nan


def _sd_statistic_msas(real_data, synth_data, id_col, value_col, statistic="mean"):
    from sdmetrics.single_column import KSComplement
    _STAT_FNS = {
        "mean": lambda s: s.mean(),
        "median": lambda s: s.median(),
        "std": lambda s: s.std(),
        "min": lambda s: s.min(),
        "max": lambda s: s.max(),
    }
    try:
        fn = _STAT_FNS.get(statistic)
        if fn is None:
            raise ValueError(f"Unknown statistic '{statistic}'. Choose from: {list(_STAT_FNS)}")
        real_seq = pd.to_numeric(real_data[value_col], errors="coerce")
        synth_seq = pd.to_numeric(synth_data[value_col], errors="coerce")
        real_stats = real_data[[id_col]].assign(_v=real_seq).groupby(id_col)["_v"].agg(fn).dropna()
        synth_stats = synth_data[[id_col]].assign(_v=synth_seq).groupby(id_col)["_v"].agg(fn).dropna()
        if real_stats.empty or synth_stats.empty:
            return np.nan
        return KSComplement.compute(real_data=real_stats, synthetic_data=synth_stats)
    except Exception:
        return np.nan


def _sd_correlation_similarity(real_data, synth_data, col1, col2):
    try:
        real_pair = real_data[[col1, col2]].apply(pd.to_numeric, errors="coerce").dropna()
        synth_pair = synth_data[[col1, col2]].apply(pd.to_numeric, errors="coerce").dropna()
        rho_real = np.nan
        if len(real_pair) > 1:
            real_std_1 = real_pair[col1].std()
            real_std_2 = real_pair[col2].std()
            if real_std_1 != 0 and real_std_2 != 0:
                rho_real = real_pair[col1].corr(real_pair[col2])

        rho_synth = np.nan
        if len(synth_pair) > 1:
            synth_std_1 = synth_pair[col1].std()
            synth_std_2 = synth_pair[col2].std()
            if synth_std_1 != 0 and synth_std_2 != 0:
                rho_synth = synth_pair[col1].corr(synth_pair[col2])

        if pd.isna(rho_real):
            rho_real = 0.0
        if pd.isna(rho_synth):
            rho_synth = 0.0
        return float(1 - (abs(rho_real - rho_synth) / 2))
    except Exception:
        return np.nan


def _sd_contingency_similarity(real_data, synth_data, col_a, col_b):
    try:
        real_combined = pd.DataFrame({
            "a": _sd_normalize_categorical_series(real_data[col_a]),
            "b": _sd_normalize_categorical_series(real_data[col_b]),
        })
        synth_combined = pd.DataFrame({
            "a": _sd_normalize_categorical_series(synth_data[col_a]),
            "b": _sd_normalize_categorical_series(synth_data[col_b]),
        })
        p_real = real_combined.value_counts(normalize=True, dropna=False)
        p_synth = synth_combined.value_counts(normalize=True, dropna=False)
        all_keys = p_real.index.union(p_synth.index, sort=False)
        p_real = p_real.reindex(all_keys, fill_value=0.0)
        p_synth = p_synth.reindex(all_keys, fill_value=0.0)
        tvd = 0.5 * np.abs(p_real - p_synth).sum()
        return float(1 - tvd)
    except Exception:
        return np.nan


def _sd_compute_all(real_df, synth_df, num_cols, cat_cols):
    """The eight-metric SDMetrics summary dict, matching compute_all_sd_metrics with no pairs passed."""
    tv_scores = {c: _sd_tv_complement(real_df[c], synth_df[c]) for c in cat_cols} if cat_cols else {}
    ks_scores = {c: _sd_ks_complement(real_df[c], synth_df[c]) for c in num_cols} if num_cols else {}
    stat_scores = {c: _sd_statistic_similarity(real_df, synth_df, c) for c in num_cols} if num_cols else {}
    coverage_scores = {c: _sd_category_coverage(real_df, synth_df, c) for c in cat_cols} if cat_cols else {}
    range_scores = {c: _sd_range_coverage(real_df, synth_df, c) for c in num_cols} if num_cols else {}

    corr_scores = {}
    if len(num_cols) >= 2:
        pairs = [(num_cols[i], num_cols[j]) for i in range(len(num_cols)) for j in range(i + 1, len(num_cols))]
        corr_scores = {f"{c1} x {c2}": _sd_correlation_similarity(real_df, synth_df, c1, c2)
                       for c1, c2 in pairs}

    cont_scores = {}
    cat_pairs = [(cat_cols[i], cat_cols[j]) for i in range(len(cat_cols)) for j in range(i + 1, len(cat_cols))]
    if cat_pairs:
        cont_scores = {f"{a} x {b}": _sd_contingency_similarity(real_df, synth_df, a, b)
                       for a, b in cat_pairs}

    msas_scores = {}  # score.sd passes no sequence_pairs → StatisticMSAS is NaN

    def safe_mean(scores):
        vals = [v for v in scores.values() if not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(vals)) if vals else np.nan

    summary = {
        "KSComplement": safe_mean(ks_scores),
        "TVComplement": safe_mean(tv_scores),
        "StatisticSimilarity": safe_mean(stat_scores),
        "CorrelationSim": safe_mean(corr_scores),
        "RangeCoverage": safe_mean(range_scores),
        "CategoryCoverage": safe_mean(coverage_scores),
        "ContingencySim": safe_mean(cont_scores),
        "StatisticMSAS": safe_mean(msas_scores),
    }
    # summary = the eight-metric breakdown (appendix); the second dict holds the raw
    # per-column KS/TV scores so sd() can form the headline flat mean over columns.
    return summary, {"ks": ks_scores, "tv": tv_scores}


def _quad(pts, ox, oy):
    """Sample fractions of the four quadrants split by origin (ox,oy)."""
    x, y = pts[:, 0], pts[:, 1]
    return np.array([np.mean((x > ox) & (y > oy)), np.mean((x <= ox) & (y > oy)),
                     np.mean((x <= ox) & (y <= oy)), np.mean((x > ox) & (y <= oy))])


def _nd(df, key):
    """Per-entity (event count N, active span D)."""
    g = df.groupby(key)["t_offset"]
    return np.column_stack([g.size().to_numpy(float),
                            (g.max() - g.min()).to_numpy(float)])


def jointff(real, syn):
    """Count-vs-active-span coupling — complement of the Fasano-Franceschini 2D KS (1 − D).

    Place every point of both samples as an origin and take the max quadrant-fraction difference
    (max-over-points). This axis checks whether count and time match 'as a pair', so if the component
    that draws counts and the component that makes timestamps do not know each other, this value falls
    even when the marginals match."""
    A, B = _nd(real, "account_id"), _nd(syn, "entity")
    D = 0.0
    for pts in (A, B):
        for ox, oy in pts:
            D = max(D, float(np.abs(_quad(A, ox, oy) - _quad(B, ox, oy)).max()))
    return 1.0 - D


def cum_of(ds):
    for base in CUM:
        if ds == base or ds.startswith(base + "_"):
            return CUM[base]
    raise KeyError(f"cumulative column not registered: {ds}")


def coup(ds, syn):
    """Coupling — Spearman correlation between t and the cumulative column within an entity, averaged over entities.

    Checks whether time and value move together. Entities with fewer than 3 events are excluded since correlation is undefined."""
    c = cum_of(ds)
    if c not in syn.columns:
        return float("nan")
    rs = []
    # If an entity's t or cumulative column is constant, correlation is undefined and nan results —
    # this is expected and filtered below, so we only silence the warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _, sub in syn.groupby("entity"):
            if len(sub) < 3:
                continue
            r = spearmanr(sub["t_offset"].to_numpy(),
                          pd.to_numeric(sub[c], errors="coerce").to_numpy()).statistic
            if np.isfinite(r):
                rs.append(r)
    return float(np.mean(rs)) if rs else float("nan")


def score(ds, child_path, *, with_lg=True, with_ff=True):
    """Axes for one output. Returns: {"ff":…, "ts":…, "cs":…, "sd":…, "lg":…, "coup":…}

    There are two value axes — cs (cross_sectional, per-timestamp section, day bucket) and sd (SDMetrics,
    global). cs is not a subset of sd but a different view (cs is "the value distribution of that day's
    events", sd is "the whole column").

    The main table reports count-vs-active-span coupling, so joint-FF
    is discriminative. In the temporal sweep all variants receive the real N, so the count-axis question disappears and
    the table has only ts·cs·sd·lg columns — such calls should turn it off with with_ff=False. jointff
    scales with the square of the entity count, so leaving it on when unused is pure waste.
    coup is not reported in any current table.
    eval/gsweep.py only prints it for reference, so if you want it in a table, first decide
    where it goes."""
    real, syn = real_of(ds), pd.read_csv(child_path)
    out = {"ts": ts(real, syn), "cs": cs(ds, real, syn), "sd": sd(ds, real, syn),
           "coup": coup(ds, syn)}
    out["ff"] = jointff(real, syn) if with_ff else float("nan")
    out["lg"] = lg(ds, real, syn) if with_lg else float("nan")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    r = score(sys.argv[1], sys.argv[2])
    print(f"  joint-FF {r['ff']:.3f}   ts {r['ts']:.3f}   cs {r['cs']:.3f}   "
          f"sd {r['sd']:.3f}   lg {r['lg']:.3f}   coup {r['coup']:+.3f}")
