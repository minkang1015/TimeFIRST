"""Register STX treatments into the Seq2Synth benchmark (berka_sub) as model folders.

Reuses the to_tables / path conventions from register_berka_sub.py (BASE
registration). Under the S=real protocol every arm's parent = real account.
Folder naming:
  {FOLDER}-SREAL  = no intervention (f generates the timing)
  {FOLDER}-STX    = operator arm (ARGN·RTF use useg (𝒞_E), the rest use aprime (𝒞_R))
  CLAVADDPM-CLAMP = post-hoc forced-clamp counterfactual baseline (useg)

  python3 register_berka_sub_treatments.py
"""
from __future__ import annotations

import os

import pandas as pd

import register_berka_sub as reg

NEW = reg.NEW
S2S = reg.S2S
DS = reg.DS

TREATMENTS = {  # method tag → (folder, {arm suffix: child-file arm name})
    "tabularargn": ("TABULARARGN", {"SREAL": "sreal", "STX": "useg"}),
    "rtf":         ("REALTABFORMER", {"SREAL": "sreal", "STX": "useg"}),
    "clavaddpm":   ("CLAVADDPM", {"SREAL": "sreal", "STX": "aprime", "CLAMP": "useg"}),
    "rgcld":       ("RGCLD", {"SREAL": "sreal", "STX": "aprime"}),
    "rdbdiff":     ("RDBDIFF", {"SREAL": "sreal", "STX": "aprime"}),
    "reldiff":     ("RelDiff", {"SREAL": "sreal", "STX": "aprime"}),
    "rctgan":      ("RCTGAN", {"SREAL": "sreal", "STX": "aprime"}),
}


def main():
    acc_real = pd.read_csv(f"{NEW}/data/berka/raw/account.csv").rename(
        columns={"account_id": "entity"})
    n = 0
    for tag, (folder, arms) in TREATMENTS.items():
        for suffix, arm in arms.items():
            cpath = f"{NEW}/data/berka/generating/child_{arm}_{tag}.csv"
            if not os.path.exists(cpath):
                print(f"[register-treatments] SKIP {folder}-{suffix} ({cpath} not found)")
                continue
            child = pd.read_csv(cpath)
            s_acc, s_tr = reg.to_tables(acc_real, child)
            mdir = os.path.join(S2S, "data", "synthetic", DS, f"{folder}-{suffix}")
            os.makedirs(mdir, exist_ok=True)
            s_acc.to_csv(os.path.join(mdir, "account.csv"), index=False)
            s_tr.to_csv(os.path.join(mdir, "trans.csv"), index=False)
            print(f"[register-treatments] {folder}-{suffix}: trans={s_tr.shape}")
            n += 1
    print(f"[register-treatments] {n} registered")


if __name__ == "__main__":
    main()
