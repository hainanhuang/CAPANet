import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch

from tools.prepare_core import ROOT, check_factory, write_launcher
from training.config import resolve_config
from training.engine import Trainer, configure_runtime, evaluation_model
from training.evaluation import benchmark, evaluate
from training.experiments import CORE_RUNS, catalog, build_config, validate_formal_config
from training.model import create_model, source_manifest
from training.tests.test_engine import fixture, small_config


class SharedWorkflowTests(unittest.TestCase):
    def exercise_variants(self, device):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pairs = fixture(root)
            for run in CORE_RUNS:
                with self.subTest(run=run, device=device):
                    formal = resolve_config(ROOT / "configs" / f"{run}.json")
                    validate_formal_config(formal)
                    configure_runtime(formal, device)
                    self.assertEqual(formal["model"]["factory"], "training.model:build_model")
                    check_factory(formal, device)
                    # Two centers and a low floor exercise actual thinning on
                    # tiny images across bootstrap, backwards and restoration.
                    cfg = small_config("R0" if run == "TR01" else "R1-B")
                    overrides = cfg["model"]["overrides"].copy()
                    overrides.update(formal["model"]["overrides"])
                    if run == "TR06":
                        overrides.update(base_ffn_dim=16, ffn_dim=23, delta_m=7)
                    cfg["model"] = dict(formal["model"], overrides=overrides)
                    trainer = Trainer(cfg, pairs, root / run, device=device)
                    paused = trainer.run(stop_after=1)
                    resumed = Trainer(cfg, pairs, root / run, device=device, resume=paused["checkpoint"])
                    complete = resumed.run()
                    model, _ = evaluation_model(complete["checkpoint"], device)
                    with torch.no_grad():
                        image = torch.zeros(1, 3, 7, 9, device=device)
                        self.assertEqual(model(image).shape, (1, 3, 28, 36))
                    identity = resumed.identity(complete["checkpoint"])
                    quality = evaluate(model, resumed.manifest.select("test"), root/run/"test", identity, device)
                    timing = benchmark(model, resumed.val_records, root/run/"bench", identity, device,
                                       patch_size=4, warmup=0, iterations=1, repeats=1)
                    self.assertEqual((quality["status"], timing["status"]), ("complete", "complete"))

    def test_cpu_six_runs(self):
        self.exercise_variants("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_cuda_six_runs(self):
        self.exercise_variants("cuda:0")

    def test_catalog_variants_and_scales_share_factory(self):
        torch.set_num_threads(1)
        hashes = set()
        for row in catalog()["runs"]:
            with self.subTest(run=row["run_id"]):
                cfg = build_config(row, selected_variant="R1-C", ffn_dim=103)
                with torch.no_grad():
                    model = create_model(cfg, "cpu")
                    x = torch.rand(1, 3, 5, 7)
                    self.assertEqual(model(x).shape, (1, 3, 5*row["scale"], 7*row["scale"]))
                hashes.add(json.dumps(source_manifest(model), sort_keys=True))
        self.assertEqual(len(hashes), 1)

    def test_launcher_dispatch(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            echo = root / "fake python"
            echo.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            echo.chmod(0o755)
            with patch("sys.executable", str(echo)):
                write_launcher(root, root, "cuda:0", False, CORE_RUNS)
            for run in CORE_RUNS:
                def args(action):
                    return subprocess.check_output([str(root/"run.sh"), run, action], text=True).splitlines()
                self.assertIn(str(root / "configs" / f"{run}.json"), args("train"))
                self.assertIn(str(root / "configs" / f"{run}-pilot.json"), args("pilot"))
                self.assertIn(str(root / "pairs.csv"), args("test"))
                self.assertIn(str(root / "timing_panel.csv"), args("benchmark"))
                self.assertIn(run, args("resume-check"))
                ckpt = root / "runs" / run / "attempt01/checkpoints/step_00250000.pt"
                self.assertIn(str(ckpt), args("test"))
            bad = subprocess.run([str(root/"run.sh"), "TR04", "train"], capture_output=True)
            self.assertEqual(bad.returncode, 2)
