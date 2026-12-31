"""Regression tests for the four published utility targets."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from eval.utility import TASKS, examples, jobs, read_events


def events(times, amounts):
    return pd.DataFrame({"entity": 1, "t_offset": times, "value": np.log1p(amounts)})


class UtilityTests(unittest.TestCase):
    def test_exact_tasks(self):
        self.assertEqual(TASKS, {
            "berka": ("volume_up", 7, "AP"),
            "coupon": ("next_visit", 28, "RMSLE"),
            "online_retail": ("orders_down", 28, "AP"),
            "sparkov": ("spending_by_hour_band", 28, "RMSLE"),
        })

    def test_berka_strict_growth_and_window_edges(self):
        history = events([0, 20, 21, 27], [1] * 4)
        x, y = examples(history, "berka", [28], 35)
        self.assertFalse(y[0])
        for times, grows in [([28, 34, 35], False), ([28, 31, 34], True)]:
            updated = pd.concat([history, events(times, [2] * 3)])
            new_x, new_y = examples(updated, "berka", [28], 35)
            np.testing.assert_array_equal(new_x, x)
            self.assertEqual(new_y[0], grows)

    def test_retail_counts_positive_purchases_only(self):
        df = events([0, 27, 28, 30, 56], [1, 1, 0, 10, 7])
        inactive = events([12, 33], [0, 10]).assign(entity=2)
        x, y = examples(pd.concat([df, inactive]), "online_retail", [28], 56)
        self.assertEqual(x.shape, (1, 9))
        self.assertEqual(y.tolist(), [True])

    def test_coupon_wait_uses_fractional_days_and_censors_nonreturns(self):
        df = events([17, 28.75, 28.25], [1, 2, 3])
        other = events([1, 56], [1, 3]).assign(entity=2)
        _, y = examples(pd.concat([df, other]), "coupon", [28], 56)
        np.testing.assert_allclose(y, [.25, 28])

    def test_sparkov_sums_spending_in_six_hour_bands(self):
        df = events([27, 28, 28.25, 28.5, 28.75, 30, 56], [2, 3, 4, 5, 6, 7, 10])
        x, y = examples(df, "sparkov", [28], 56)
        np.testing.assert_allclose(x[0, -4:], [2, 0, 0, 0])
        np.testing.assert_allclose(y, [[10, 4, 5, 6]])

    def test_main_paths_seed_order_and_final_partial_day(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "data/berka/raw"
            raw.mkdir(parents=True)
            (raw / "trans.csv").write_text(
                "account_id,t_offset,log_amount\n1,43,1\n1,44,1\n1,50,1\n1,51.2,1\n"
            )
            gen = raw.parent / "generating"
            gen.mkdir()
            for arm in ("model", "skel"):
                for seed in (1, 2, 3):
                    (gen / f"rtf_{arm}_s{seed}.csv").touch()
            tasks = list(jobs(root, ["berka"], ["rtf"], "main"))
            self.assertEqual(len(tasks), 6)
            self.assertEqual(tasks[0][2:4], ("base", 1))
            self.assertEqual(tasks[-1][2:4], ("timefirst", 3))
            self.assertEqual(tasks[0][-2], 51)
            self.assertEqual(tasks[0][-1][1].tolist(), [True])

    def test_bad_values_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            path.write_text("entity,t_offset,log_page\n1,0,inf\n")
            with self.assertRaises(ValueError):
                read_events(path, "coupon", "entity")
