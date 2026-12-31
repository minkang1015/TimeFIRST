"""Small CPU-only checks; no original records, checkpoints or GPU required."""

from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import build_contract as builder
from eval import expanded_diagnostics as diagnostics
from eval.utility import MODELS, SEEDS, TASKS
import run_expanded as run
import reproduce


class PipelineTests(unittest.TestCase):
    def test_jobs_match_paper(self):
        jobs = list(diagnostics.tasks())
        self.assertEqual(len(set(jobs)), 288)
        self.assertEqual(len(jobs), 288)
        self.assertEqual(set(run.DATASETS), set(TASKS))
        self.assertEqual(set(run.MODELS), set(MODELS))
        self.assertEqual(run.GENERATION_SEEDS, SEEDS)
        self.assertEqual(run.TRAIN_SEED, 9)
        self.assertEqual(sum(d.endswith("_mia") for d, *_ in jobs), 48)
        self.assertEqual(sum(a.startswith("sweep-") for _, _, a, _ in jobs), 72)
        self.assertEqual(set(run.TEMPORAL_VARIANTS), {"lgcp", "ipp", "poisson"})

    def test_manifest_detects_input_changes(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"data/test.csv": "wrong"}))
            with patch.object(reproduce, "ROOT", root), patch.object(
                reproduce, "MANIFEST", manifest
            ):
                with self.assertRaisesRegex(SystemExit, "missing data/test.csv"):
                    reproduce.check_files("data/")
                (root / "data").mkdir()
                (root / "data/test.csv").write_text("changed")
                with self.assertRaisesRegex(SystemExit, "expected wrong"):
                    reproduce.check_files("data/")

    def test_all_eligible_and_split_by_entity(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            raw = root / "poc/data/berka/full"
            raw.mkdir(parents=True)
            counts = [20, 801, 800] + [21] * 501
            ids = np.arange(len(counts))
            pd.DataFrame(
                {"account_id": ids, "frequency": "M", "district_id": ids}
            ).to_csv(raw / "account.asc", index=False, sep=";")
            pd.DataFrame(
                {
                    "account_id": np.repeat(ids, counts),
                    "date": 930102,
                    "amount": 1,
                    "balance": 10,
                    "type": "PRIJEM",
                }
            ).to_csv(raw / "trans.asc", index=False, sep=";")
            with patch.object(builder, "POC", root / "poc/data"), patch.object(
                builder, "NEW", root
            ):
                builder.build_berka()
            a = pd.read_csv(root / "data/berka/raw/account.csv")
            t = pd.read_csv(root / "data/berka/raw/trans.csv")
            self.assertEqual(len(a), 502)
            self.assertEqual(t.groupby("account_id").size().tolist(), counts[2:])
            self.assertTrue(t.t_offset.eq(1).all())
            (root / "results/state").mkdir(parents=True)
            lock = patch.object(run, "lock", return_value=nullcontext())
            with lock, patch.object(run, "ROOT", root), patch.object(
                run, "RESULTS", root / "results"
            ):
                run.prepare_privacy_data("berka")
            split = [
                pd.read_csv(root / "data/berka_mia" / name / "account.csv")
                for name in ("raw", "holdout")
            ]
            members, holdout = (set(part.district_id_attr) for part in split)
            self.assertFalse(members & holdout)
            self.assertEqual(members | holdout, set(a.district_id_attr))
            self.assertEqual(len(members), len(holdout))
