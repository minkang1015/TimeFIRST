"""Time-grid detection and application — a shared contract-level stage.

What it does
------------
For each dataset it detects, from the data, the grid the times actually lie on (day /
minute / second) and aligns every model's inputs and outputs to that grid. The
detection itself is done by `g/calspec.py` — here we expose its result as a contract
unit and provide day<->grid-integer conversion and snapping.

Why it is needed
----------------
Without this stage each model handles time however it likes (the real contracts are
all exact seconds):

  ClavaDDPM/TabularARGN/RDBDiff/RGCLD/RelDiff   0.2~1.9% land on a second
      -> they emit continuous reals as-is. Rounding fixes it, but which grid to round to
        can only be known by looking at the data, and that judgment lived nowhere.
  RCTGAN                                        100% exactly on midnight
      -> everything within a day is gone.
  RTF                                           100% on its own 8.64-second grid
      -> because it writes numbers as 4-decimal text. Not recoverable by rounding.

So the problem is not "RTF is odd" but that **the stage detecting and aligning the grid
was missing**.

Applied at two points
---------------------
1. Output snap (`snap`) — all models. Pulls generated times onto the grid. Each value
   moves less than half a grid cell, so no retraining is needed.
2. Input encoding (`to_units`/`to_days`) — models that encode numbers lossily. Currently
   only RTF. RTF truncates reals to 4 decimals but places no digit limit on integers
   (`repo/src/realtabformer/data_utils.py:196`), so feeding grid-unit integers is
   lossless. The encoding changes, so retraining is needed.

For berka the grid is day and the contract is already integer days, so both points do
nothing.
"""
from __future__ import annotations

import functools
import os

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # one level above core/ = repo root
_D0 = pd.Timestamp("2000-01-01")   # reference point used only for grid detection — absolute date is irrelevant to detection


@functools.lru_cache(maxsize=None)
def grid_sec(ds: str) -> int:
    """This dataset's time grid (seconds). Detected from the contract's trans.csv."""
    import sys
    if os.path.join(_ROOT, "g") not in sys.path:
        sys.path.insert(0, os.path.join(_ROOT, "g"))
    import calspec

    t = pd.read_csv(os.path.join(_ROOT, "data", ds, "raw", "trans.csv"),
                    usecols=["t_offset"])["t_offset"].to_numpy(float)
    # Clear floating-point residue first — otherwise a minute grid is misjudged as seconds.
    sec = np.round(t * 86400.0)
    return int(calspec.spec(_D0 + pd.to_timedelta(sec, "s"))["grid_sec"])


def to_units(days, ds: str) -> np.ndarray:
    """Day-unit reals -> grid-unit integers. Fails immediately if a time is off the grid
    (no silent loss)."""
    u = np.asarray(days, float) * 86400.0 / grid_sec(ds)
    r = np.round(u)
    off = np.abs(u - r).max() if len(r) else 0.0
    assert off < 1e-6, f"{ds}: time does not land on the grid ({grid_sec(ds)}s) (max offset {off})"
    return r.astype(np.int64)


def to_days(units, ds: str) -> np.ndarray:
    """Grid-unit integers -> day-unit reals."""
    return np.asarray(units, float) * grid_sec(ds) / 86400.0


def snap(days, ds: str) -> np.ndarray:
    """Pull day-unit reals onto the grid. Applied to every model's output."""
    g = grid_sec(ds) / 86400.0
    return np.round(np.asarray(days, float) / g) * g


def report(ds: str, days) -> dict:
    """Diagnostic — how well the given times sit on the grid."""
    g = grid_sec(ds) / 86400.0
    v = np.asarray(days, float)
    d = np.abs(v - np.round(v / g) * g)
    return {"grid_sec": grid_sec(ds),
            "on_grid_pct": float(100 * np.mean(d < 1e-9)),
            "max_off_sec": float(d.max() * 86400) if len(v) else 0.0}
