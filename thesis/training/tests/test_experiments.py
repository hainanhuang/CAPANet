import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from thesis.training.config import resolve_config
from thesis.training.experiments import (PROTOCOL, FORMAL_TRAIN, catalog, build_config,
                                         prepare, validate_formal_config)


class ExperimentConfigTests(unittest.TestCase):
    def test_core_release_prespecifies_six_models_without_full_protocol_decisions(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, "-m", "thesis.training", "prepare-core",
                            "--output", directory], check=True, capture_output=True)
            root = Path(directory)
            queue = json.loads((root / "queue.json").read_text())
            self.assertEqual((queue["ready"], queue["blocked"]), (6, 0))
            self.assertEqual([r["run_id"] for r in queue["runs"]],
                             ["TR01", "TR02", "TR03", "TR05", "TR06", "TR07"])
            for item in queue["runs"]:
                config = resolve_config(root / item["config"])
                self.assertNotEqual(config["protocol_version"], PROTOCOL)
                self.assertEqual(config["train"], FORMAL_TRAIN)
                validate_formal_config(config)
            ffn = resolve_config(root / "TR06.json")
            self.assertEqual(ffn["model"]["base_variant"], "R1-B")
            self.assertEqual(ffn["model"]["overrides"]["ffn_dim"], 103)
            ffn["model"]["base_variant"] = "R1-C"
            with self.assertRaisesRegex(ValueError, "prespecified core"):
                validate_formal_config(ffn)

    def test_catalog_models_scales_seeds_and_mechanisms(self):
        rows = catalog()["runs"]
        configs = [build_config(row, selected_variant="R1-C", ffn_dim=103) for row in rows]
        self.assertEqual(len({c["run_id"] for c in configs}), 26)
        self.assertEqual(sum(c["model"]["scale"] == 4 for c in configs), 22)
        self.assertEqual(sum(c["seed"] == 3407 for c in configs), 14)
        self.assertEqual(configs[4]["model"]["variant"], "R2")
        self.assertEqual(configs[5]["model"]["overrides"]["ffn_dim"], 103)
        self.assertNotIn("ffn_dim", configs[4]["model"]["overrides"])
        self.assertEqual(configs[23]["model"]["overrides"]["stage_lengths"], [2]*6)
        self.assertEqual(configs[24]["model"]["overrides"]["stage_lengths"], [6]*2)
        self.assertEqual(configs[25]["model"]["variant"], "R1-fixed-ranking")
        for config in configs:
            self.assertEqual(config["train"], FORMAL_TRAIN)
            self.assertEqual(config["experiment"]["initialization"], "scratch")
            self.assertEqual(config["protocol_version"], PROTOCOL)

    def test_prepare_cli_has_no_guessed_dependencies_or_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/"release"
            process = subprocess.run([sys.executable, "-m", "thesis.training", "prepare",
                                      "--output", str(root), "--microbatch", "4"],
                                     text=True, capture_output=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads((root/"queue.json").read_text())
            self.assertEqual(report["ready"], 4)
            self.assertEqual(report["blocked"], 22)
            self.assertFalse((root/"TR05.json").exists())
            for row in report["runs"]:
                if row["status"] == "ready":
                    config = resolve_config(root/row["config"])
                    validate_formal_config(config)
                    self.assertEqual(config["train"]["microbatch"], 4)
            with self.assertRaises(FileExistsError):
                prepare(root)

    def test_conditional_runs_and_locked_formal_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            report = prepare(directory, include_mechanisms=True)
            self.assertEqual(report["ready"], 6)
            self.assertFalse((Path(directory)/"TR26.json").exists())
        config = build_config(catalog()["runs"][0])
        validate_formal_config(config)
        changed = copy.deepcopy(config)
        changed["train"]["total_updates"] = 500000
        with self.assertRaisesRegex(ValueError, "released experiment"):
            validate_formal_config(changed)
        changed = copy.deepcopy(config)
        changed["purpose"] = "formal_candidate"
        with self.assertRaisesRegex(ValueError, "purpose=formal"):
            validate_formal_config(changed)
        dependent = build_config(catalog()["runs"][4], selected_variant="R1-B")
        with self.assertRaisesRegex(ValueError, "dependency"):
            validate_formal_config(dependent)

    def test_ambiguous_or_invalid_scheduler_and_model_fields_rejected(self):
        base = build_config(catalog()["runs"][0])
        for schedule in (dict(type="multistep", milestones=[2, 2], gamma=.5),
                         dict(type="multistep", milestones=[250000], gamma=.5),
                         dict(type="multistep", milestones=[1], gamma=1),
                         dict(type="cosine", milestones=[1]), dict(type="unknown")):
            bad = copy.deepcopy(base)
            bad["train"]["scheduler"] = schedule
            with self.assertRaises(ValueError):
                resolve_config(bad)
        with self.assertRaisesRegex(ValueError, "base_variant"):
            resolve_config(dict(model=dict(variant="R2")))
        with self.assertRaisesRegex(ValueError, "microbatch"):
            build_config(catalog()["runs"][0], microbatch=3)


if __name__ == "__main__":
    unittest.main()
