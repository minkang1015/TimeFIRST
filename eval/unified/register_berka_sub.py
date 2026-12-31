"""Register our berka subsample outputs as a Seq2Synth benchmark dataset (berka_sub).

- real:      new/data/berka/raw/{account,trans}.csv → data/real/berka_sub/ (+ metadata.json)
- synthetic: generating/child_base_{m}.csv (+parent) → data/synthetic/berka_sub/{MODEL}/
- config:    data/configs/berka_sub.json (berka_tabdit.json template, linear·absolute·irregular)
- Date reconstruction: 1993-01-01 + t_offset days (base_date from the rdbdiff adapter metadata)

  python3 new/eval/unified/register_berka_sub.py
"""
from __future__ import annotations

import json
import os

import pandas as pd

NEW = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
S2S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seq2synth")
BASE = pd.Timestamp("1993-01-01")
DS = "berka_sub"
MODELS = {  # our method tag → their folder-name convention (see walmart)
    "clavaddpm": "CLAVADDPM", "rdbdiff": "RDBDIFF", "rgcld": "RGCLD", "rctgan": "RCTGAN",
    "reldiff": "RelDiff", "rtf": "REALTABFORMER", "sdv": "SDV", "tabularargn": "TABULARARGN",
}


def to_tables(parent, child):
    acc = parent.rename(columns={"entity": "account_id"}).copy()
    tr = child.rename(columns={"entity": "account_id"}).copy()
    tr.insert(0, "trans_id", range(len(tr)))
    tr["Date"] = BASE + pd.to_timedelta(pd.to_numeric(tr["t_offset"]), unit="D")
    tr = tr[["trans_id", "account_id", "Date", "log_amount", "log_balance", "cat_code"]]
    return acc, tr


def metadata():
    return {
        "METADATA_SPEC_VERSION": "MULTI_TABLE_V1",
        "relationships": [{
            "parent_table_name": "account", "child_table_name": "trans",
            "parent_primary_key": "account_id", "child_foreign_key": "account_id",
        }],
        "tables": {
            "account": {
                "primary_key": "account_id",
                "columns": {
                    "account_id": {"sdtype": "id"},
                    "frequency": {"sdtype": "numerical"},
                    "district_id_attr": {"sdtype": "numerical"},
                },
            },
            "trans": {
                "primary_key": "trans_id",
                "columns": {
                    "trans_id": {"sdtype": "id"},
                    "account_id": {"sdtype": "id"},
                    "Date": {"sdtype": "datetime", "datetime_format": "%Y-%m-%d %H:%M:%S"},
                    "log_amount": {"sdtype": "numerical"},
                    "log_balance": {"sdtype": "numerical"},
                    "cat_code": {"sdtype": "categorical"},
                },
            },
        },
        "timestamp_fidelity": [{
            "table": "trans", "key_col": "account_id", "time_col": "Date",
            "periodicity": "Irregular", "time_repr": "Absolute",
        }],
    }


def main():
    # real
    rdir = os.path.join(S2S, "data", "real", DS)
    os.makedirs(rdir, exist_ok=True)
    acc = pd.read_csv(f"{NEW}/data/berka/raw/account.csv")
    tr = pd.read_csv(f"{NEW}/data/berka/raw/trans.csv").rename(columns={"account_id": "entity"})
    acc = acc.rename(columns={"account_id": "entity"})
    r_acc, r_tr = to_tables(acc, tr.drop(columns=["trans_id"]))
    r_acc.to_csv(os.path.join(rdir, "account.csv"), index=False)
    r_tr.to_csv(os.path.join(rdir, "trans.csv"), index=False)
    json.dump(metadata(), open(os.path.join(rdir, "metadata.json"), "w"), indent=2)
    print(f"[register] real: account={r_acc.shape} trans={r_tr.shape} → {rdir}")

    # synthetic (8 models)
    for tag, folder in MODELS.items():
        cpath = f"{NEW}/data/berka/generating/child_base_{tag}.csv"
        ppath = f"{NEW}/data/berka/generating/parent_base_{tag}.csv"
        if not (os.path.exists(cpath) and os.path.exists(ppath)):
            print(f"[register] SKIP {tag} (file not found)")
            continue
        child = pd.read_csv(cpath)
        parent = pd.read_csv(ppath)
        # If parent lacks an S column (format difference), leave it as-is against the
        # real schema without imputing, but warn.
        for col in ("frequency", "district_id_attr"):
            if col not in parent.columns:
                print(f"[register] WARN {tag}: {col} missing in parent")
        s_acc, s_tr = to_tables(parent, child)
        mdir = os.path.join(S2S, "data", "synthetic", DS, folder)
        os.makedirs(mdir, exist_ok=True)
        s_acc.to_csv(os.path.join(mdir, "account.csv"), index=False)
        s_tr.to_csv(os.path.join(mdir, "trans.csv"), index=False)
        print(f"[register] {folder}: account={s_acc.shape} trans={s_tr.shape}")

    # config
    cfg = {
        "dataset": DS, "data_structure": "linear",
        "time_representation": "absolute", "periodicity": "irregular",
        "trajectory_independence": "dependent",
        "tables": {
            "account": {"time_representation": "None", "periodicity": "None",
                        "trajectory_independence": "None", "time_col": "None"},
            "trans": {"time_representation": "absolute", "periodicity": "irregular",
                      "trajectory_independence": "dependent", "time_col": "Date"},
        },
    }
    json.dump(cfg, open(os.path.join(S2S, "data", "configs", f"{DS}.json"), "w"), indent=2)
    print("[register] config saved")


if __name__ == "__main__":
    main()
