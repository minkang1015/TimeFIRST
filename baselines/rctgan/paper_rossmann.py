"""RC-TGAN × rossmann_subsampled — anchor comparison for RelDiff Table 1 (SyntheRela scoring).

Follows the official README pattern (legacy SDV 0.x Metadata). Output is saved into the
RelDiff repo synthetic layout (RCTGAN/sample1/) so the verified benchmark.py can be reused.

  venv/bin/python paper_rossmann.py
"""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW = f"{NEW}/data/rossmann_paper/raw"
OUT = f"{NEW}/baselines/reldiff/repo/data/synthetic/rossmann_subsampled/RCTGAN/sample1"


def main():
    from rctgan import Metadata
    from rctgan.relational import RCTGAN
    import torch

    random.seed(9); np.random.seed(9); torch.manual_seed(9)
    store = pd.read_csv(f"{RAW}/store.csv")
    hist = pd.read_csv(f"{RAW}/historical.csv")
    hist["StateHoliday"] = hist["StateHoliday"].astype(str)

    def fields_of(df, ids, cats):
        f = {}
        for c in df.columns:
            if c in ids:
                f[c] = {"type": "id", "subtype": "integer"}
            elif c in cats or df[c].dtype == object or df[c].dtype == bool:
                f[c] = {"type": "categorical"}
            else:
                f[c] = {"type": "numerical", "subtype": "float"}
        return f

    meta = Metadata()
    meta.add_table(name="store", data=store, primary_key="Store",
                   fields_metadata=fields_of(store, ["Store"], ["StoreType", "Assortment", "PromoInterval"]))
    meta.add_table(name="historical", data=hist, primary_key="Id",
                   fields_metadata=fields_of(hist, ["Id", "Store"], ["StateHoliday"]))
    meta.add_relationship(parent="store", child="historical", foreign_key="Store")

    model = RCTGAN(meta)
    model.fit({"store": store, "historical": hist})
    out = model.sample()

    os.makedirs(OUT, exist_ok=True)
    out["store"].to_csv(f"{OUT}/store.csv", index=False)
    out["historical"].to_csv(f"{OUT}/historical.csv", index=False)
    print(f"[rctgan:rossmann] store={out['store'].shape} hist={out['historical'].shape} → {OUT}")


if __name__ == "__main__":
    main()
