import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import torch

from thesis.training.evaluation import evaluate, benchmark
from thesis.training.summary import summarize
from thesis.training.tests.test_evaluation import fixture, identity, Nearest


class Offset(Nearest):
    def __init__(self, offset):
        super().__init__()
        self.offset = offset
    def forward(self, x):
        return super().forward(x) + self.offset


class SummaryTests(unittest.TestCase):
    def test_recompute_group_and_pair_without_mixing_protocols(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = fixture(root)
            runs = []
            for model, seed, protocol, offset in [("A", 1, "p", 0.02), ("A", 2, "p", 0.03), ("B", 1, "p", 0.01), ("B", 1, "other", 0.04)]:
                path = root / f"{model}_{seed}_{protocol}"
                evaluate(Offset(offset), records, path / "eval", identity(model, seed, protocol), "cpu")
                # Summary must ignore this convenience table and recompute raw records.
                (path / "eval/quality_summary.csv").write_text("incorrect summary\n")
                runs.append(path)
            report = summarize(runs, root / "summary")
            self.assertEqual(report["result_rows"], 4)
            self.assertEqual(report["seed_groups"], 3)
            self.assertEqual(report["paired_rows"], 1)
            with (root / "summary/quality_by_seed.csv").open() as stream:
                stats = list(csv.DictReader(stream))
            a = next(r for r in stats if r["model_variant"] == "A")
            self.assertEqual(a["seed_count"], "2")
            self.assertGreater(float(a["std_psnr_db"]), 0)

    def test_duplicate_copies_deduplicated_missing_images_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = fixture(root)
            run = root / "run"
            evaluate(Nearest(), records, run / "eval", identity(), "cpu")
            shutil.copytree(run / "eval", run / "copied")
            report = summarize([run], root / "summary")
            self.assertEqual(report["result_rows"], 1)
            self.assertEqual(report["duplicate_copies_ignored"], 1)
            path = run / "eval/per_image.csv"
            path.write_text(path.read_text().splitlines()[0] + "\n")
            with self.assertRaisesRegex(ValueError, "missing or extra"):
                summarize([run], root / "missing")

    def test_incomplete_retained_but_not_seed_statistic(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evaluate(Nearest(), fixture(root, size=5), root / "run/eval", identity(), "cpu")
            report = summarize([root / "run"], root / "summary")
            self.assertEqual(report["incomplete_result_rows"], 1)
            self.assertEqual(report["seed_groups"], 0)

    def test_different_checkpoints_same_seed_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = fixture(root)
            first = identity()
            second = dict(first, checkpoint_sha256="other")
            evaluate(Nearest(), records, root / "run/a", first, "cpu")
            evaluate(Nearest(), records, root / "run/b", second, "cpu")
            with self.assertRaisesRegex(ValueError, "multiple run attempts"):
                summarize([root / "run"], root / "summary")

    def test_benchmark_missing_measurement_and_failed_panel(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = fixture(root)
            run = root / "run"
            evaluate(Nearest(), records, run / "eval", identity(), "cpu")
            benchmark(Nearest(), records, run / "bench", identity(), "cpu", patch_size=8,
                      warmup=0, iterations=2, repeats=2)
            shutil.copytree(run / "bench", run / "bench_copy")
            result = summarize([run], root / "summary")
            self.assertEqual(result["timing_groups"], 1)
            path = run / "bench/timing_raw.csv"
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:-1])+"\n")
            with self.assertRaisesRegex(ValueError, "incomplete raw timings"):
                summarize([run], root / "bad")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = fixture(root)
            run = root / "run"
            evaluate(Nearest(), records, run / "eval", identity(), "cpu")
            benchmark(Nearest(), records, run / "bench", identity(), "cpu", patch_size=200,
                      warmup=0, iterations=1, repeats=1)
            result = summarize([run], root / "summary")
            self.assertEqual(result["timing_groups"], 1)
            with (root / "summary/timing_by_run.csv").open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["status"], "failed")
            self.assertEqual(row["sample_count"], "0")


if __name__ == "__main__":
    unittest.main()
