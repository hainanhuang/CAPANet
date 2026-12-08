import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from thesis.training.data import load_manifest, write_manifest
from thesis.training.evaluation import evaluate, benchmark, diagnose_candidates, _complexity


def fixture(root, size=12, image_id="a"):
    pixels = np.random.RandomState(4).randint(0, 256, (size, size+1, 3), dtype=np.uint8)
    lr, hr = root / (image_id + "_lr.png"), root / (image_id + "_hr.png")
    Image.fromarray(pixels).save(lr)
    Image.fromarray(pixels.repeat(2, 0).repeat(2, 1)).save(hr)
    records = [dict(dataset_id="fixture", split="val", image_id=image_id, scale=2, lr_path=str(lr), hr_path=str(hr))]
    manifest = root / (image_id + "_manifest.csv")
    write_manifest(records, manifest)
    return load_manifest(manifest).records


def identity(model="nearest", seed=1, protocol="p"):
    return dict(run_id=model, attempt_id="a0", protocol_version=protocol, model_variant=model,
                model_configuration_sha256=model, seed=seed, checkpoint_sha256=f"{model}-{seed}",
                comparison_protocol_sha256=protocol, dataset_manifest_sha256="data", successful_update=2)


class Nearest(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")


class EvaluationTests(unittest.TestCase):
    def test_frozen_evaluation_metrics_and_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = fixture(root)
            model = Nearest().train()
            report = evaluate(model, records, root / "eval", identity(), "cpu", save_images=True)
            self.assertTrue(model.training)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["datasets"][0]["mean_psnr_db"], "Infinity")
            self.assertEqual(report["datasets"][0]["mean_ssim"], 1.0)
            saved = json.loads((root / "eval/evaluation.json").read_text())
            self.assertTrue(saved["state_isolation_verified"])
            self.assertEqual(len(list((root / "eval/images").glob("*.png"))), 1)
            with self.assertRaises(FileExistsError):
                evaluate(model, records, root / "eval", identity(), "cpu")

    def test_state_mutation_invalidated_and_restored(self):
        class Mutating(Nearest):
            def __init__(self):
                super().__init__()
                self.register_buffer("count", torch.tensor(0))
            def forward(self, x):
                self.count.add_(1)
                return super().forward(x)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = Mutating()
            report = evaluate(model, fixture(root), root / "eval", identity(), "cpu")
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["evaluated_count"], 0)
            self.assertEqual(model.count.item(), 0)
            self.assertFalse(report["state_isolation_verified"])

    def test_failed_image_remains_incomplete(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = fixture(root, size=5)
            report = evaluate(Nearest(), records, root / "eval", identity(), "cpu")
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["failed_count"], 1)
            self.assertIsNone(report["datasets"][0]["mean_psnr_db"])

    def test_benchmark_counts_and_short_image_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = Nearest().train()
            records = fixture(root)
            report = benchmark(model, records, root / "bench", identity(), "cpu", patch_size=8, warmup=1, iterations=3, repeats=2)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["timing"][0]["sample_count"], 6)
            self.assertTrue(model.training)
            self.assertFalse(json.loads((root / "bench/complexity.json").read_text())["full_model_macs_available"])
            report = benchmark(model, records, root / "bad", identity(), "cpu", patch_size=20, warmup=0, iterations=1, repeats=1)
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["completed_images"], 0)

    def test_candidate_trace_is_separate_and_state_frozen(self):
        from thesis.training.model import create_model
        # Uses the integration model factory if available; no model definition edits.
        from thesis.training.config import resolve_config
        config = resolve_config(dict(run_id="trace", protocol_version="test", seed=1,
            model=dict(variant="R1-B", scale=2, overrides=dict(dim=8, heads=2, ffn_dim=16,
                num_centers=4, block_size=4, halo=2, k_min=2, stage_lengths=[2, 2]))))
        model = create_model(config, "cpu").train()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = fixture(root)
            before = model.centers.clone()
            result = diagnose_candidates(model, records, root / "trace", identity(), "cpu", patch_size=3, queries=4)
            self.assertEqual(result["sample_rows"], 16)
            self.assertTrue(torch.equal(before, model.centers))
            self.assertTrue(model.training)

    def test_declared_attention_and_routing_macs_hand_count(self):
        from types import SimpleNamespace
        class Counted(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Conv2d(3, 4, 1, bias=False)
                self.config = SimpleNamespace(dim=4)
                self.register_buffer("centers", torch.ones(1, 2, 4))
            def forward(self, x, diagnostics=False):
                y = self.projection(x)
                if not diagnostics:
                    return y
                # N=2 queries: layer 0 has 3 real/4 padded pairs; layer 1 has 2/2.
                matrices = [[torch.tensor([[[0, 1], [1, -1]]]), torch.tensor([[[0], [1]]])]]
                return y, dict(layer_candidates=matrices, routes=[SimpleNamespace(assignment=torch.tensor([[0, 1]]))])
        with torch.no_grad():
            result = _complexity(Counted(), torch.ones(1, 3, 1, 2))
        self.assertEqual(result["known_conv_linear_macs"], 2*4*3)
        self.assertEqual(result["attention_effective_qk_av_macs"], 2*4*5)
        self.assertEqual(result["attention_padded_qk_av_macs"], 2*4*6)
        self.assertEqual(result["routing_direction_center_macs"], 1*2*2*4)
        self.assertEqual(result["conv_linear_effective_attention_routing_macs"], 24+40+16)
        self.assertEqual(result["conv_linear_padded_attention_routing_macs"], 24+48+16)
        self.assertFalse(result["full_model_macs_available"])


if __name__ == "__main__":
    unittest.main()
