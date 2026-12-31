"""Build the four TimeFIRST contracts from the original event tables.

The paper protocol retains all parents with 21 to 800 events.
Time offsets use fractional days from the dataset-specific start date.
"""
from __future__ import annotations

from collections.abc import Callable
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

NEW = os.path.dirname(os.path.abspath(__file__))
POC = f"{NEW}/poc/data"
sys.path.insert(0, NEW)
from core.provenance import stamp  # noqa: E402

L = 20
MAX_ROWS = 800
SEED = 9
D0 = {
    "berka": "1993-01-01",
    "coupon": "2011-07-01",
    "online_retail": "2009-12-01",
    "sparkov": "2019-01-02",
}


def _toff(ts, d0):
    """Offset in days preserving source precision. The one place that replaces the old builders' .dt.normalize()."""
    return ((ts - d0).dt.total_seconds() / 86400.0).to_numpy(float)


def _write(ds, acc, tr, cat_col, n_elig, *, inputs=(), **params):
    out = f"{NEW}/data/{ds}/raw"
    os.makedirs(out, exist_ok=True)
    os.makedirs(f"{NEW}/data/{ds}/generating", exist_ok=True)
    tr = tr[tr.t_offset >= 0].sort_values(["account_id", "t_offset"])
    counts = tr.groupby("account_id").size().reindex(acc.account_id, fill_value=0)
    if acc.empty or not counts.between(L + 1, MAX_ROWS).all():
        raise ValueError(f"{ds}: expected 21 to 800 events per selected entity")
    tr.insert(0, "trans_id", range(len(tr)))
    acc.to_csv(f"{out}/account.csv", index=False)
    tr.to_csv(f"{out}/trans.csv", index=False)

    def write_schema(schema, name):
        (Path(out) / name).write_text(json.dumps(schema))

    write_schema(
        {
            "relation_order": [[None, "account"], ["account", "trans"]],
            "tables": {
                "account": {"children": ["trans"], "parents": []},
                "trans": {"children": [], "parents": ["account"]},
            },
        },
        "dataset_meta.json",
    )
    dom = {
        c: {"type": "continuous", "size": int(tr[c].nunique())}
        for c in tr.columns
        if c not in ("trans_id", "account_id") and c != cat_col
    }
    if cat_col:
        dom[cat_col] = {"type": "discrete", "size": int(tr[cat_col].nunique())}
    write_schema(dom, "trans_domain.json")
    write_schema(
        {
            c: {"type": "discrete", "size": int(acc[c].nunique())}
            for c in acc.columns
            if c != "account_id"
        },
        "account_domain.json",
    )
    params = {"seed": SEED, "max_ent": None, "L": L, "max_rows": MAX_ROWS, **params}
    for f in ("account.csv", "trans.csv"):
        stamp(
            f"{out}/{f}",
            inputs=inputs,
            code=[__file__],
            ds=ds,
            n_eligible=int(n_elig),
            n_entities=int(acc.account_id.nunique()),
            **params,
        )
    n = tr.groupby("account_id").size()
    frac = 100 * (tr.t_offset % 1 != 0).mean()
    print(
        f"[{ds}] eligible {n_elig} → entities {len(acc)} ({100*len(acc)/n_elig:.1f}%), rows {len(tr):,}, "
        f"N {n.min()}~{n.max()}(median {n.median():.0f}), fractional {frac:.1f}%"
    )


def build_coupon():
    """Build the visit contract from all eligible customers."""
    source = Path(POC) / "coupon" / "full"
    user_path = source / "user_list.csv"
    visit_path = source / "coupon_visit_train.csv"
    user_key = "USER_ID_hash"
    parent_cols = ["AGE", "SEX_ID", "PREF_NAME"]
    users = pd.read_csv(user_path, usecols=[user_key, *parent_cols]).sort_values(
        user_key
    )
    if users[user_key].isna().any() or not users[user_key].is_unique:
        raise ValueError("Expected a unique user ID on every Coupon user row")

    visits = pd.read_csv(
        visit_path, usecols=[user_key, "I_DATE", "PAGE_SERIAL", "PURCHASE_FLG"]
    )
    d0 = pd.Timestamp(D0["coupon"])
    dates = pd.to_datetime(visits["I_DATE"], format="%Y-%m-%d %H:%M:%S")
    if dates.isna().any() or dates.lt(d0).any():
        raise ValueError(
            "Coupon visit timestamps must be on or after the contract start date"
        )

    acc = users[parent_cols].copy()
    acc.insert(0, "account_id", np.arange(len(users)))
    for col in ("SEX_ID", "PREF_NAME"):
        acc[col] = pd.factorize(acc[col], sort=True)[0].astype(float)

    account_ids = visits[user_key].map(
        pd.Series(acc.account_id.to_numpy(), index=users[user_key])
    )
    if account_ids.isna().any():
        raise ValueError("Coupon visit references a missing user")
    visits = visits.assign(account_id=account_ids, t_offset=_toff(dates, d0))
    visits = visits.sort_values(["account_id", "t_offset"])
    counts = visits.account_id.value_counts()
    eligible = counts.index[counts.between(L + 1, MAX_ROWS)]
    acc = acc[acc.account_id.isin(eligible)].copy()
    visits = visits[visits.account_id.isin(eligible)].copy()
    mapping = pd.Series(np.arange(len(acc)), index=acc.account_id)
    visits["account_id"] = visits.account_id.map(mapping)
    acc["account_id"] = np.arange(len(acc))
    page = visits["PAGE_SERIAL"].clip(lower=0)
    tr = visits[["account_id", "t_offset"]].assign(
        log_page=np.log1p(page),
        log_cumpage=np.log1p(page.groupby(visits.account_id, sort=False).cumsum()),
        cat_code=visits["PURCHASE_FLG"],
    )
    _write("coupon", acc, tr, "cat_code", len(acc), inputs=(user_path, visit_path))


def build_berka():
    source = Path(POC) / "berka" / "full"
    account_path = source / "account.asc"
    trans_path = source / "trans.asc"
    acc = pd.read_csv(
        account_path, sep=";", usecols=["account_id", "frequency", "district_id"]
    )
    tr = pd.read_csv(
        trans_path, sep=";", usecols=["account_id", "date", "amount", "balance", "type"]
    )
    counts = tr["account_id"].value_counts()
    eligible = counts[counts.between(L + 1, MAX_ROWS)].index
    acc = acc[acc.account_id.isin(eligible)].sort_values("account_id")
    tr = tr[tr.account_id.isin(eligible)].copy()
    remap = pd.Series(np.arange(len(acc)), index=acc.account_id)
    acc = acc.assign(
        account_id=remap.to_numpy(),
        frequency=pd.Categorical(acc.frequency).codes.astype(float),
    )
    acc = acc.rename(columns={"district_id": "district_id_attr"})
    acc["district_id_attr"] = acc["district_id_attr"].astype(float)
    dates = pd.to_datetime(tr.date.astype(str), format="%y%m%d")
    tr = pd.DataFrame(
        {
            "account_id": tr.account_id.map(remap),
            "t_offset": _toff(dates, pd.Timestamp(D0["berka"])),
            "log_amount": np.log1p(tr.amount),
            "log_balance": np.log1p(tr.balance.clip(lower=0)),
            "cat_code": pd.Categorical(
                tr.type, categories=["PRIJEM", "VYBER", "VYDAJ"]
            ).codes,
        }
    )
    _write(
        "berka", acc, tr, "cat_code", len(eligible), inputs=(account_path, trans_path)
    )


def build_online_retail():
    source = Path(POC) / "online_retail"
    columns = ["Invoice", "InvoiceDate", "Quantity", "Price", "Customer ID", "Country"]
    path = source / "full" / "online_retail_II.xlsx"
    sheets = pd.read_excel(path, sheet_name=None, usecols=columns, engine="calamine")
    df = pd.concat(sheets.values(), ignore_index=True)
    df = df.dropna(subset=["Customer ID"])
    df["InvoiceDate"] = pd.to_datetime(df.InvoiceDate, errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df["amt"] = df.Quantity * df.Price
    inv = (
        df.groupby(["Customer ID", "Invoice"])
        .agg(
            Date=("InvoiceDate", "first"),
            amt=("amt", "sum"),
            Country=("Country", "first"),
        )
        .reset_index()
        .sort_values(["Customer ID", "Date"])
    )
    elig = [c for c, g in inv.groupby("Customer ID") if L + 1 <= len(g) <= MAX_ROWS]
    d0 = pd.Timestamp(D0["online_retail"])
    ar, tr_rows = [], []
    for new_id, source_id in enumerate(elig):
        g = inv[inv["Customer ID"] == source_id].sort_values("Date")
        ar.append((new_id, g.Country.iloc[0]))
        amt = np.clip(g.amt.to_numpy(float), 0, None)
        for t, la, cu in zip(
            _toff(g.Date, d0), np.log1p(amt), np.log1p(np.cumsum(amt))
        ):
            tr_rows.append((new_id, t, la, cu))
    acc = pd.DataFrame(ar, columns=["account_id", "Country"])
    acc["Country"] = pd.factorize(acc.Country, sort=True)[0].astype(float)
    tr = pd.DataFrame(
        tr_rows, columns=["account_id", "t_offset", "log_amount", "log_cumamt"]
    )
    _write("online_retail", acc, tr, None, len(elig), inputs=(path,))


def build_sparkov(window_days=90):
    """90-day observation window — under the natural window N explodes to a median
    of 1520 (580k rows) and, with every card always trading, exposure becomes
    constant. The observation window is a design variable to be documented."""
    source = Path(POC) / "sparkov"
    paths = tuple(
        source / "full" / name for name in ("fraudTrain.csv", "fraudTest.csv")
    )
    columns = [
        "trans_date_trans_time",
        "cc_num",
        "amt",
        "category",
        "dob",
        "gender",
        "state",
    ]
    frames = [
        pd.read_csv(path, usecols=columns, parse_dates=["trans_date_trans_time"])
        for path in paths
    ]
    df = pd.concat(frames, ignore_index=True).sort_values(
        ["cc_num", "trans_date_trans_time"]
    )
    d0 = pd.Timestamp(D0["sparkov"])
    df = df[
        (df.trans_date_trans_time.dt.normalize() - d0).dt.days.between(
            0, window_days - 1
        )
    ]
    elig = [c for c, g in df.groupby("cc_num") if L + 1 <= len(g) <= MAX_ROWS]
    ar, tr_rows = [], []
    for new_id, source_id in enumerate(elig):
        g = df[df.cc_num == source_id]
        ar.append(
            (
                new_id,
                float(2020 - pd.to_datetime(g.dob.iloc[0]).year),
                g.gender.iloc[0],
                g.state.iloc[0],
            )
        )
        amt = np.clip(g.amt.to_numpy(float), 0, None)
        for t, la, cu, cc in zip(
            _toff(g.trans_date_trans_time, d0),
            np.log1p(amt),
            np.log1p(np.cumsum(amt)),
            g.category,
        ):
            tr_rows.append((new_id, t, la, cu, cc))
    acc = pd.DataFrame(ar, columns=["account_id", "age", "gender", "state"])
    for c in ("gender", "state"):
        acc[c] = pd.factorize(acc[c], sort=True)[0].astype(float)
    tr = pd.DataFrame(
        tr_rows,
        columns=["account_id", "t_offset", "log_amount", "log_cumamt", "cat_code"],
    )
    tr["cat_code"] = pd.factorize(tr.cat_code, sort=True)[0]
    _write(
        "sparkov", acc, tr, "cat_code", len(elig), inputs=paths, window_days=window_days
    )


BUILD: dict[str, Callable[[], None]] = {
    "berka": build_berka,
    "coupon": build_coupon,
    "online_retail": build_online_retail,
    "sparkov": build_sparkov,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", default="all", choices=(*BUILD, "all"))
    parser.add_argument(
        "--all-eligible",
        action="store_true",
        help="Retained for compatibility. This is now the default.",
    )
    args = parser.parse_args()
    for name, build in BUILD.items():
        if args.dataset in (name, "all"):
            build()
