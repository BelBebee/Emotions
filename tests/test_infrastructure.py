"""Suite de validación de infraestructura y datasets preparados."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_ROOT, VALID_DATASETS, VALID_TASKS, ExperimentConfig
from src.data_loader import load_task_data
from src.trainer import run_single_experiment


def _norm_key(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().str.split().str.join(" ")


class TestInfrastructure(unittest.TestCase):
    def test_config_validation(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(dataset="invalid_ds", task="sentiments", arch="bert")
        with self.assertRaises(ValueError):
            ExperimentConfig(dataset="goemotions", task="sentiments", arch="bert", batch_size=32, grad_accum=3)
        cfg = ExperimentConfig(dataset="goemotions", task="sentiments", arch="bert")
        self.assertEqual(cfg.max_length, 64)
        self.assertEqual(cfg.dataset_dir, DATA_ROOT / "goemotions" / "sentiments")

    def test_prepared_datasets_integrity_and_no_leakage(self):
        self.assertTrue((DATA_ROOT / "preparation_report.json").is_file())
        for ds in VALID_DATASETS:
            for task in VALID_TASKS:
                task_dir = DATA_ROOT / ds / task
                splits, meta = load_task_data(task_dir)
                self.assertIn("classes", meta)
                keys = {s: set(_norm_key(df["text"])) for s, df in splits.items()}
                self.assertEqual(len(keys["train"] & keys["validation"]), 0, f"Leakage train/val in {ds}/{task}")
                self.assertEqual(len(keys["train"] & keys["test"]), 0, f"Leakage train/test in {ds}/{task}")
                self.assertEqual(len(keys["validation"] & keys["test"]), 0, f"Leakage val/test in {ds}/{task}")

    def test_smoke_run_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                dataset="goemotions",
                task="sentiments",
                arch="bert",
                learning_rate=2e-5,
                seed=42,
                epochs=1,
                batch_size=16,
                smoke_test=True,
                smoke_samples=32,
                output_root=Path(tmpdir),
            )
            res1 = run_single_experiment(cfg)
            self.assertEqual(res1["status"], "COMPLETED")
            self.assertTrue(Path(res1["predictions_path"]).is_file())

            # Re-ejecución sin --force debe omitirse (protección anti-sobrescritura)
            res2 = run_single_experiment(cfg)
            self.assertEqual(res2["status"], "SKIPPED")


if __name__ == "__main__":
    unittest.main()
