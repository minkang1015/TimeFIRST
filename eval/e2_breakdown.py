"""Time and longitudinal components for the expanded paper diagnostics."""

import numpy as np
from scipy.stats import ks_2samp

from eval import score as S

ML = S.LG_KW["max_lag"]


def ts_sub(real, syn):
    rs = real.sort_values(["account_id", "t_offset"])
    ss = syn.sort_values(["entity", "t_offset"])
    ri = rs.groupby("account_id")["t_offset"].diff().dropna().round(9)
    si = ss.groupby("entity")["t_offset"].diff().dropna().round(9)
    rd = rs.groupby("account_id")["t_offset"].agg(lambda x: x.max() - x.min()).round(9)
    sd = ss.groupby("entity")["t_offset"].agg(lambda x: x.max() - x.min()).round(9)
    span = 1.0 - ks_2samp(rd, sd).statistic
    intv = 1.0 - ks_2samp(ri, si).statistic
    return float(span), float(intv)


def lg_sub(ds, real, syn):
    r, s, num, cat = S._prep(ds, real, syn)
    r["t_offset"] = np.round(r["t_offset"].to_numpy())
    s["t_offset"] = np.round(s["t_offset"].to_numpy())

    def fmean(vals):
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else np.nan

    fd = fmean([S._lg_first_diff_ks(r, s, "entity", "t_offset", c) for c in num])
    tm = fmean([S._lg_transition_tvd(r, s, "entity", "t_offset", c) for c in cat])
    ac = fmean([S._lg_acf_similarity(r, s, "entity", "t_offset", c, ML) for c in num])
    return fd, tm, ac
