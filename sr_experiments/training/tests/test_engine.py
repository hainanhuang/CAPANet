import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from training.common import object_hash
from training.config import resolve_config
from training.data import write_manifest
from training.engine import Trainer, load_checkpoint, lr_at
from training.model import create_model


def fixture(root):
    rows = []
    rng = np.random.default_rng(618)
    for split, count in (("train", 3), ("val", 2), ("test", 2)):
        for index in range(count):
            low = rng.integers(0, 256, (7, 9, 3), dtype=np.uint8)
            high = low.repeat(4, 0).repeat(4, 1)
            lp, hp = root/f"{split}{index}_lr.png", root/f"{split}{index}_hr.png"
            Image.fromarray(low).save(lp)
            Image.fromarray(high).save(hp)
            rows.append(dict(image_id=f"{split}{index}", dataset_id="fixture", split=split, scale=4,
                             lr_path=str(lp), hr_path=str(hp)))
    path = root/"pairs.csv"
    write_manifest(rows, path)
    return path


def small_config(variant="R1-B"):
    return resolve_config(dict(run_id="test-"+variant, protocol_version="fixture-v1", seed=17,
        model=dict(variant=variant, overrides=dict(dim=8, heads=2, ffn_dim=16, num_centers=2,
            block_size=4, halo=2, k_min=2, stage_lengths=[1, 1, 1, 1] if variant == "R0" else [2, 2])),
        train=dict(total_updates=4, effective_batch=3, microbatch=2, patch_size=4,
                   bootstrap_count=3, validate_every=4, save_every=2, diagnostics_every=1)))


def assert_tree(test, a, b):
    if isinstance(a, torch.Tensor):
        test.assertTrue(torch.equal(a, b), "tensor differs")
    elif isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for k in a:
            assert_tree(test, a[k], b[k])
    elif isinstance(a, (tuple, list)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_tree(test, x, y)
    else:
        test.assertEqual(a, b)


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_four_variants_train_validate_and_complete_state(self):
        for variant in ("R0", "R1-A", "R1-B", "R1-C"):
            with self.subTest(variant=variant):
                config = small_config(variant)
                trainer = Trainer(config, self.manifest, self.root/variant)
                result = trainer.run(stop_after=1)
                checkpoint = load_checkpoint(result["checkpoint"])
                self.assertEqual(checkpoint["model_metadata"]["center_provenance"]["successful_commits"], 1)
                self.assertEqual(checkpoint["scheduler"]["completed"], 1)
                self.assertEqual(checkpoint["samples_presented"], 3)
                self.assertEqual(result["status"], "paused")
                evals = list((self.root/variant/"evaluations").rglob("evaluation.json"))
                self.assertEqual(len(evals), 2)
                self.assertTrue(all(json.loads(p.read_text())["failed_count"] == 0 for p in evals))

    def test_fresh_process_resume_matches_uninterrupted(self):
        config = small_config()
        whole = Trainer(config, self.manifest, self.root/"whole")
        whole_result = whole.run()
        split = Trainer(config, self.manifest, self.root/"split")
        split_result = split.run(stop_after=2)
        cfg = self.root/"config.json"
        cfg.write_text(json.dumps(config))
        command = [sys.executable, "-m", "training", "--threads", "1", "train",
                   "--config", str(cfg), "--manifest", str(self.manifest), "--output", str(self.root/"split"),
                   "--device", "cpu", "--resume", split_result["checkpoint"]]
        process = subprocess.run(command, text=True, capture_output=True)
        self.assertEqual(process.returncode, 0, process.stdout+process.stderr)
        full = load_checkpoint(whole_result["checkpoint"])
        resumed = load_checkpoint(self.root/"split/checkpoints/step_00000004.pt")
        for key in ("model", "model_metadata", "optimizer", "scheduler", "sampler_rng", "rng",
                    "successful_updates", "samples_presented", "shared_init_mapping"):
            assert_tree(self, full[key], resumed[key])
        a = [json.loads(line) for line in (self.root/"whole/train_steps.jsonl").read_text().splitlines()]
        b = [json.loads(line) for line in (self.root/"split/train_steps.jsonl").read_text().splitlines()]
        for left, right in zip(a, b):
            for key in ("samples", "loss", "lr", "next_lr", "grad_norm_l2", "update_norm_l2"):
                self.assertEqual(left[key], right[key])

    def test_microbatch_weighting_and_shared_global_depth_initialization(self):
        config = small_config()
        a = Trainer(config, self.manifest, self.root/"accum")
        other = copy.deepcopy(config)
        other["train"]["microbatch"] = 3
        b = Trainer(other, self.manifest, self.root/"batch")
        ra, rb = a.step(), b.step()
        self.assertEqual(ra["samples"], rb["samples"])
        self.assertAlmostEqual(ra["loss"], rb["loss"], places=6)
        for (name, x), (other_name, y) in zip(a.model.named_parameters(), b.model.named_parameters()):
            self.assertEqual(name, other_name)
            torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(a.model.centers, b.model.centers, atol=1e-6, rtol=1e-5)
        r0 = create_model(small_config("R0"), "cpu")
        r1 = create_model(small_config("R1-A"), "cpu")
        left = {v["role"]: v["sha256"] for v in r0.shared_init_mapping.values()}
        right = {v["role"]: v["sha256"] for v in r1.shared_init_mapping.values()}
        self.assertEqual(left, right)

    def test_nonfinite_gradient_cannot_commit_or_save_partial_step(self):
        trainer = Trainer(small_config(), self.manifest, self.root/"failure")
        before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        hook = next(trainer.model.parameters()).register_hook(lambda g: torch.full_like(g, float("inf")))
        with self.assertRaisesRegex(FloatingPointError, "nonfinite"):
            trainer.step()
        hook.remove()
        self.assertEqual(trainer.successful_updates, 0)
        self.assertEqual(trainer.model.center_provenance["successful_commits"], 0)
        self.assertIsNone(trainer.model.pending_statistics())
        self.assertEqual(len(trainer.optimizer.state), 0)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, trainer.model.state_dict()[key]))
        self.assertEqual(json.loads((self.root/"failure/run_manifest.json").read_text())["status"], "failed")
        with self.assertRaisesRegex(RuntimeError, "cannot be checkpointed"):
            trainer.checkpoint()
        with self.assertRaisesRegex(RuntimeError, "cannot continue"):
            trainer.step()

    def test_reject_protocol_change_missing_state_and_existing_output(self):
        config = small_config()
        trainer = Trainer(config, self.manifest, self.root/"origin")
        result = trainer.run(stop_after=1)
        changed = copy.deepcopy(config)
        changed["train"]["total_updates"] = 5
        with self.assertRaisesRegex(ValueError, "config_sha256 mismatch"):
            Trainer(changed, self.manifest, self.root/"mismatch", resume=result["checkpoint"])
        with self.assertRaisesRegex(ValueError, "output already"):
            Trainer(config, self.manifest, self.root/"origin")
        state = torch.load(result["checkpoint"], weights_only=True)
        del state["optimizer"]
        corrupt = self.root/"bad.pt"
        torch.save(state, corrupt)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            load_checkpoint(corrupt)
        state = torch.load(result["checkpoint"], weights_only=True)
        state["optimizer"]["state"] = {}
        torch.save(state, corrupt)
        with self.assertRaisesRegex(ValueError, "per-parameter state"):
            Trainer(config, self.manifest, self.root/"missing-moments", resume=corrupt)
        state = torch.load(result["checkpoint"], weights_only=True)
        state["optimizer"]["param_groups"][0]["lr"] *= 2
        torch.save(state, corrupt)
        with self.assertRaisesRegex(ValueError, "optimizer lr"):
            Trainer(config, self.manifest, self.root/"bad-lr", resume=corrupt)
        state = torch.load(result["checkpoint"], weights_only=True)
        state["model_metadata"]["bootstrap_rng"] = {}
        torch.save(state, corrupt)
        with self.assertRaisesRegex(ValueError, "RNG state"):
            Trainer(config, self.manifest, self.root/"missing-bootstrap-rng", resume=corrupt)
        state = torch.load(result["checkpoint"], weights_only=True)
        del state["model_metadata"]["center_provenance"]["bootstrap"]
        torch.save(state, corrupt)
        with self.assertRaisesRegex(ValueError, "center provenance"):
            Trainer(config, self.manifest, self.root/"missing-bootstrap", resume=corrupt)
        formal = copy.deepcopy(config)
        formal["purpose"] = "formal_candidate"
        with self.assertRaisesRegex(ValueError, "allow-formal"):
            Trainer(formal, self.manifest, self.root/"formal")

    def test_cached_incomplete_validation_cannot_be_bypassed(self):
        trainer = Trainer(small_config(), self.manifest, self.root/"cached")
        result = trainer.run(stop_after=1)
        path = self.root/"cached/evaluations/val/step_00000001/evaluation.json"
        report = json.loads(path.read_text())
        report.update(status="incomplete", failed_count=1)
        path.write_text(json.dumps(report))
        restored = Trainer(small_config(), self.manifest, self.root/"cached", resume=result["checkpoint"])
        with self.assertRaisesRegex(RuntimeError, "cached validation"):
            restored.run()

    def test_cli_evaluate_benchmark_diagnose_summary_and_cross_manifest_leak(self):
        trainer = Trainer(small_config(), self.manifest, self.root/"cli-run")
        trained = trainer.run(stop_after=1)
        base = [sys.executable, "-m", "training", "--threads", "1"]
        shared = ["--checkpoint", trained["checkpoint"], "--manifest", str(self.manifest), "--device", "cpu"]
        commands = [
            ["evaluate"]+shared+["--split", "test", "--save-images", "--output", str(self.root/"cli-run/evaluations/test")],
            ["benchmark"]+shared+["--split", "val", "--patch-size", "4", "--warmup", "1", "--iterations", "2",
                                  "--repeats", "1", "--output", str(self.root/"cli-run/benchmarks/tiny")],
            ["diagnose"]+shared+["--split", "val", "--patch-size", "4", "--output", str(self.root/"cli-run/diagnostics/tiny")],
            ["summarize", "--runs", str(self.root/"cli-run"), "--output", str(self.root/"summary")],
        ]
        for command in commands:
            process = subprocess.run(base+command, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout+process.stderr)
        self.assertTrue((self.root/"summary/quality_by_run.csv").exists())
        self.assertTrue((self.root/"summary/training_curves.csv").exists())
        benchmark_dir = self.root/"cli-run/benchmarks/tiny"
        benchmark_report = json.loads((benchmark_dir/"benchmark.json").read_text())
        saved_environment = json.loads((benchmark_dir/"environment.json").read_text())
        self.assertEqual(benchmark_report["identity"]["environment_sha256"], object_hash(saved_environment))
        # A separate manifest may contain renamed training pixels: checkpoint
        # carries source identity so the CLI must reject it across manifests.
        record = dict(trainer.train_records[0], dataset_id="fake-test", image_id="renamed", split="test")
        leaked = self.root/"leaked.csv"
        write_manifest([record], leaked)
        process = subprocess.run(base+["evaluate", "--checkpoint", trained["checkpoint"],
            "--manifest", str(leaked), "--device", "cpu", "--output", str(self.root/"leak-eval")],
            capture_output=True, text=True)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("overlaps checkpoint training", process.stderr)

    def test_declared_pilot_configs_keep_cosine_endpoints(self):
        configs = sorted((Path(__file__).resolve().parents[2] / "configs" / "pilot").glob("*.json"))
        self.assertEqual(len(configs), 4)
        for path in configs:
            config = resolve_config(path)
            self.assertEqual(lr_at(config, 0), config["train"]["lr"])
            self.assertEqual(lr_at(config, config["train"]["total_updates"]), config["train"]["min_lr"])
            self.assertEqual(config["train"]["effective_batch"], 16)
            self.assertEqual(config["train"]["patch_size"], 64)

    def test_small_fixed_training_pair_can_be_learned(self):
        config = small_config()
        config["train"].update(total_updates=30, lr=1e-3, min_lr=1e-3, augment=False,
                               patch_size=7, effective_batch=1, microbatch=1)
        trainer = Trainer(config, self.manifest, self.root/"learn")
        trainer.train_records = [trainer.train_records[0]]
        # Exact fixed input: crop sampler state is restored before each draw.
        sampling_state = trainer.generator.get_state()
        losses = []
        for _ in range(30):
            trainer.generator.set_state(sampling_state)
            losses.append(trainer.step()["loss"])
        self.assertLess(sum(losses[-5:])/5, 0.8*sum(losses[:5])/5)


if __name__ == "__main__":
    unittest.main()
