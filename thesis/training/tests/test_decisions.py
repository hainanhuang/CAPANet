"""Decision checks use generated engineering images, never research results."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from thesis.training.common import object_hash, write_json
from thesis.training.decisions import (select_r1, load_selection, calibrate_ffn, load_calibration,
                                      _formal_timing)
from thesis.training.engine import Trainer
from thesis.training.evaluation import benchmark
from thesis.training.tests.test_engine import fixture, small_config


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.manifest = fixture(cls.root)
        cls.evaluations, cls.benchmarks = [], []
        for variant in ("R1-B", "R1-C"):
            config = small_config(variant)
            trainer = Trainer(config, cls.manifest, cls.root / variant)
            result = trainer.run()
            cls.evaluations.append(trainer.output / "evaluations" / "step_00000004" / "evaluation.json")
            # Locate through artifacts rather than presume directory naming.
            cls.evaluations[-1] = next(p for p in trainer.output.rglob("evaluation.json")
                                      if json.loads(p.read_text())["identity"]["successful_update"] == 4)
            output = trainer.output / "benchmarks" / "decision"
            benchmark(trainer.model, trainer.val_records, output, trainer.identity(result["checkpoint"]), "cpu",
                      patch_size=4, warmup=0, iterations=2, repeats=1)
            cls.benchmarks.append(output / "benchmark.json")
        cls.selection = cls.root / "selection.json"
        select_r1(cls.evaluations, cls.benchmarks, cls.selection)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_pilot_selection_recomputes_and_cannot_unlock_formal(self):
        record = load_selection(self.selection, require_formal=False)
        self.assertIn(record["selected_variant"], ("R1-B", "R1-C"))
        with self.assertRaisesRegex(ValueError, "pilot"):
            load_selection(self.selection)
        damaged = copy.deepcopy(record)
        damaged["selected_variant"] = "R1-C" if record["selected_variant"] == "R1-B" else "R1-B"
        path = self.root / "tampered-selection.json"
        write_json(path, damaged)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            load_selection(path, require_formal=False)

    def test_changed_or_incomplete_raw_records_rejected(self):
        path = self.benchmarks[0].parent / "timing_raw.csv"
        saved = path.read_bytes()
        try:
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:-1])+"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_selection(self.selection, require_formal=False)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                select_r1(self.evaluations, self.benchmarks, self.root / "bad-selection.json")
        finally:
            path.write_bytes(saved)

    def test_test_split_and_environment_mismatch_rejected(self):
        path = self.benchmarks[0].parent.parent.parent / "environment.json"
        saved = path.read_bytes()
        try:
            env = json.loads(saved)
            env["torch"] = "different-runtime"
            write_json(path, env)
            with self.assertRaisesRegex(ValueError, "environment"):
                select_r1(self.evaluations, self.benchmarks, self.root / "env-selection.json")
        finally:
            path.write_bytes(saved)
        path = self.evaluations[0].parent / "per_image.csv"
        saved = path.read_bytes()
        try:
            path.write_text(path.read_text().replace(",val,", ",test,"))
            with self.assertRaises(ValueError):
                select_r1(self.evaluations, self.benchmarks, self.root / "test-selection.json")
        finally:
            path.write_bytes(saved)

    def test_actual_cpu_calibration_records_all_widths_and_provenance(self):
        selected = load_selection(self.selection, require_formal=False)
        root = self.root / "cpu-calibration"
        result = calibrate_ffn(self.selection, selected["source_config"], self.manifest, None, "cpu", root,
                               patch_size=4, warmup=0, iterations=2, repeats=1)
        self.assertEqual(len(result["attempts"]), 7)
        self.assertFalse(result["formal_ready"])
        self.assertEqual(load_calibration(root / "calibration.json", require_formal=False), result)
        with self.assertRaisesRegex(ValueError, "pilot"):
            load_calibration(root / "calibration.json")
        changed = copy.deepcopy(result)
        changed["ffn_dim"] = 1
        path = root / "tampered.json"
        write_json(path, changed)
        with self.assertRaisesRegex(ValueError, "selected width"):
            load_calibration(path, require_formal=False)
        artifact = Path(result["attempts"][0]["benchmark"]).parent.parent / "initialized_state.pt"
        saved = artifact.read_bytes()
        try:
            artifact.write_bytes(saved + b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_calibration(root / "calibration.json", require_formal=False)
        finally:
            artifact.write_bytes(saved)

    def test_declared_formal_latency_conditions_are_strict(self):
        signature = dict(device="cuda:0", precision="float32", batch="1", input_height="128", input_width="128",
                         warmup_count="20", iterations=100, repeats=3, tf32="False", cudnn_tf32="False",
                         environment=dict(gpu_name="NVIDIA GeForce RTX 3090", torch="2.8.0", cuda_runtime="12.8",
                                          precision="float32", tf32_matmul=False, tf32_cudnn=False))
        self.assertTrue(_formal_timing(signature))
        for field, value in (("batch", "2"), ("warmup_count", "0"), ("tf32", "True"), ("iterations", 10)):
            other = copy.deepcopy(signature)
            other[field] = value
            self.assertFalse(_formal_timing(other))
        signature["environment"]["gpu_name"] = "NVIDIA A100"
        self.assertFalse(_formal_timing(signature))

    def test_prepare_all_26_with_isolated_formal_decision_contract(self):
        # This unit fixture only checks the queue consumer contract. Source-loader
        # validation is exercised above with actual CPU artifacts; no formal GPU
        # evidence is fabricated or written to project data directories.
        from thesis.training.experiments import build_config, catalog, prepare
        source = build_config(next(r for r in catalog()["runs"] if r["run_id"] == "TR03"))
        selected = dict(selected_variant="R1-B", source_config=source)
        calibrated = dict(ffn_dim=103, source_config=source)
        calibration_path = self.root / "consumer-calibration-fixture.json"
        write_json(calibration_path, {"fixture_only": True})
        with mock.patch("thesis.training.decisions.load_selection", return_value=selected), \
             mock.patch("thesis.training.decisions.load_calibration", return_value=calibrated):
            result = prepare(self.root / "queue", selection=self.selection, calibration=calibration_path,
                             include_mechanisms=True)
        self.assertEqual((result["ready"], result["blocked"]), (26, 0))
        ffn = json.loads((self.root / "queue" / "TR06.json").read_text())
        self.assertEqual(ffn["model"]["overrides"]["ffn_dim"], 103)
        self.assertEqual(ffn["train"]["total_updates"], 250000)
        self.assertEqual(ffn["train"]["effective_batch"], 64)


if __name__ == "__main__":
    unittest.main()
