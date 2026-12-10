import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from thesis.training.config import resolve_config
from thesis.training.engine import Trainer, load_checkpoint
from thesis.training.scheduler import lr_at, scheduler_state
from thesis.training.tests.test_engine import assert_tree, fixture, small_config


def multistep_config():
    config = small_config()
    config["train"].update(total_updates=6, validate_every=1, save_every=3,
                           scheduler=dict(type="multistep", milestones=[2, 4], gamma=0.5),
                           checkpoint_retention="anchors_and_latest")
    return resolve_config(config)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_real_budget_milestone_boundaries_and_legacy_cosine(self):
        config = small_config()
        config["train"].update(total_updates=250000,
            scheduler=dict(type="multistep", milestones=[125000, 200000, 225000, 237500], gamma=0.5))
        expected = {0: 2e-4, 124999: 2e-4, 125000: 1e-4, 199999: 1e-4,
                    200000: 5e-5, 224999: 5e-5, 225000: 2.5e-5,
                    237499: 2.5e-5, 237500: 1.25e-5, 250000: 1.25e-5}
        for step, value in expected.items():
            self.assertEqual(lr_at(config, step), value)
        cosine = small_config()
        cosine["train"].pop("scheduler", None)
        self.assertEqual(lr_at(cosine, 0), cosine["train"]["lr"])
        self.assertEqual(lr_at(cosine, 4), cosine["train"]["min_lr"])
        self.assertEqual(scheduler_state(cosine, 0)["type"], "cosine-successful-update-v1")

    def test_invalid_schedule_and_completed_count_rejected(self):
        for schedule in [dict(type="bad"), dict(type="cosine", gamma=0.5),
                         dict(type="multistep", milestones=[2, 2], gamma=0.5),
                         dict(type="multistep", milestones=[4, 2], gamma=0.5),
                         dict(type="multistep", milestones=[6], gamma=0.5),
                         dict(type="multistep", milestones=[0], gamma=0.5),
                         dict(type="multistep", milestones=[True], gamma=0.5),
                         dict(type="multistep", milestones=[2], gamma=float("nan")),
                         dict(type="multistep", milestones=[2], gamma=1),
                         dict(type="multistep", milestones=[2])]:
            config = multistep_config()
            config["train"]["scheduler"] = schedule
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                lr_at(config, 0)
        for step in (-1, 7, True, 1.5):
            with self.subTest(step=step), self.assertRaises(ValueError):
                lr_at(multistep_config(), step)

    def test_new_process_resume_before_and_at_milestone_matches_continuous(self):
        config = multistep_config()
        whole = Trainer(config, self.manifest, self.root / "whole")
        final = whole.run()
        full = load_checkpoint(final["checkpoint"])
        config_file = self.root / "config.json"
        config_file.write_text(json.dumps(config))
        for pause in (1, 2):
            with self.subTest(pause=pause):
                output = self.root / f"split-{pause}"
                partial = Trainer(config, self.manifest, output).run(stop_after=pause)
                command = [sys.executable, "-m", "thesis.training", "--threads", "1", "train",
                           "--config", str(config_file), "--manifest", str(self.manifest),
                           "--output", str(output), "--device", "cpu", "--resume", partial["checkpoint"]]
                process = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                resumed = load_checkpoint(output / "checkpoints/step_00000006.pt")
                for key in ("model", "model_metadata", "optimizer", "scheduler", "sampler_rng", "rng",
                            "successful_updates", "samples_presented", "shared_init_mapping"):
                    assert_tree(self, full[key], resumed[key])
                rows = [json.loads(line) for line in (output / "train_steps.jsonl").read_text().splitlines()]
                self.assertEqual([r["lr"] for r in rows], [2e-4, 2e-4, 1e-4, 1e-4, 5e-5, 5e-5])
                # Resume must not retroactively prune the previous session's
                # last checkpoint, even when it is not a save_every anchor.
                self.assertTrue(Path(partial["checkpoint"]).exists())

    def test_checkpoint_schedule_tampering_and_protocol_change_rejected(self):
        config = multistep_config()
        result = Trainer(config, self.manifest, self.root / "state").run(stop_after=2)
        state = load_checkpoint(result["checkpoint"])
        self.assertEqual(state["scheduler"], dict(type="multistep-successful-update-v1", completed=2,
                         next_lr=1e-4, milestones=[2, 4], gamma=0.5))
        for field, value in (("completed", 1), ("next_lr", 2e-4), ("gamma", 0.25),
                             ("milestones", [3, 4]), ("type", "cosine-successful-update-v1")):
            bad = copy.deepcopy(state)
            bad["scheduler"][field] = value
            path = self.root / f"bad-{field}.pt"
            torch.save(bad, path)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "scheduler state"):
                load_checkpoint(path)
        changed = copy.deepcopy(config)
        changed["train"]["scheduler"]["milestones"] = [3, 4]
        with self.assertRaisesRegex(ValueError, "config_sha256 mismatch"):
            Trainer(changed, self.manifest, self.root / "changed", resume=result["checkpoint"])

    def test_failure_before_milestone_does_not_advance_lr_or_center(self):
        trainer = Trainer(multistep_config(), self.manifest, self.root / "failure")
        trainer.step()
        saved = trainer.checkpoint()
        old = scheduler_state(trainer.config, trainer.successful_updates)
        hook = next(trainer.model.parameters()).register_hook(lambda g: torch.full_like(g, float("inf")))
        with self.assertRaisesRegex(FloatingPointError, "nonfinite"):
            trainer.step()
        hook.remove()
        self.assertEqual(trainer.successful_updates, 1)
        self.assertEqual(trainer.model.center_provenance["successful_commits"], 1)
        self.assertEqual(trainer.optimizer.param_groups[0]["lr"], 2e-4)
        self.assertEqual(scheduler_state(trainer.config, trainer.successful_updates), old)
        self.assertEqual(load_checkpoint(saved)["scheduler"], old)
        failure = json.loads((self.root / "failure/failures.jsonl").read_text().splitlines()[-1])
        self.assertFalse(failure["scheduler_advanced"])
        self.assertFalse(failure["center_commit_applied"])

    def test_retention_keeps_anchors_and_latest_with_identity_audit(self):
        trainer = Trainer(multistep_config(), self.manifest, self.root / "retention")
        result = trainer.run()
        checkpoints = trainer.output / "checkpoints"
        self.assertEqual(sorted(p.name for p in checkpoints.glob("*.pt")),
                         ["step_00000000.pt", "step_00000003.pt", "step_00000006.pt"])
        self.assertTrue(Path(result["checkpoint"]).exists())
        rows = [json.loads(line) for line in (trainer.output / "checkpoint_retention.jsonl").read_text().splitlines()]
        self.assertEqual([r["successful_update"] for r in rows if r["status"] == "retired"], [1, 2, 4, 5])
        for row in rows:
            report = json.loads(Path(row["evaluation"]).read_text())
            self.assertEqual(report["identity"]["checkpoint_sha256"], row["checkpoint_sha256"])
        self.assertEqual(len(list((trainer.output / "evaluations/val").glob("*/evaluation.json"))), 7)

    def test_retention_preserves_unknown_nonvalidation_and_failed_validation(self):
        config = multistep_config()
        trainer = Trainer(config, self.manifest, self.root / "protected")
        initial = trainer.checkpoint()
        trainer.validate(initial)
        trainer._retain_checkpoints(initial)
        trainer.step()
        unvalidated = trainer.checkpoint()
        unknown = trainer.output / "checkpoints/user_saved.pt"
        unknown.write_bytes(b"not-owned-by-trainer")
        trainer.step()
        latest = trainer.checkpoint()
        trainer.validate(latest)
        trainer._retain_checkpoints(latest)
        self.assertTrue(unvalidated.exists())
        self.assertTrue(unknown.exists())
        original_validate = trainer.validate
        def fail_validation(checkpoint):
            if trainer.successful_updates == 3:
                raise RuntimeError("injected validation failure")
            return original_validate(checkpoint)
        trainer.validate = fail_validation
        with self.assertRaisesRegex(RuntimeError, "injected validation"):
            trainer.run()
        # A failed successor validation must not delete the last valid weights.
        self.assertTrue(latest.exists())
        self.assertTrue(unvalidated.exists())
        self.assertTrue(unknown.exists())

    def test_all_policy_preserves_every_validation_checkpoint(self):
        config = multistep_config()
        config["train"]["checkpoint_retention"] = "all"
        trainer = Trainer(config, self.manifest, self.root / "all")
        trainer.run()
        self.assertEqual(len(list((trainer.output / "checkpoints").glob("*.pt"))), 7)
        self.assertFalse((trainer.output / "checkpoint_retention.jsonl").exists())

    def test_branch_diagnostics_are_separate_from_nondiagnostic_steps(self):
        from thesis.training.tests.test_model_variants import spec
        for variant in ("R2", "FFN", "Fuse"):
            with self.subTest(variant=variant):
                config = multistep_config()
                config["model"] = spec(variant, lengths=(2, 2))
                config["train"]["diagnostics_every"] = 3
                trainer = Trainer(config, self.manifest, self.root / variant)
                first, second = trainer.step(), trainer.step()
                self.assertGreater(first["branch_gradient_norms_l2"]["ffn"], 0)
                if variant in ("R2", "Fuse"):
                    self.assertGreater(first["branch_gradient_norms_l2"]["coarse"], 0)
                    values = first["gate_sigmoids" if variant == "R2" else "fusion_sigmoids"]
                    self.assertTrue(values)
                    for value in values.values():
                        self.assertAlmostEqual(value, 0.1, places=7)
                else:
                    self.assertIsNone(first["branch_gradient_norms_l2"]["coarse"])
                self.assertEqual(first["branch_diagnostics_timing"], "before_optimizer_update")
                self.assertIsNone(second["branch_gradient_norms_l2"])
                self.assertIsNone(second["gate_sigmoids"])
                self.assertIsNone(second["fusion_sigmoids"])
                self.assertTrue(second["profiling_window"])


if __name__ == "__main__":
    unittest.main()
