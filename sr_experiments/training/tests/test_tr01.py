import tempfile
import unittest
from pathlib import Path

import torch

from tools.prepare_tr01 import CONFIG, check_factory
from training.config import resolve_config
from training.engine import Trainer, configure_runtime, evaluation_model, load_checkpoint
from training.model import create_model
from training.tests.test_engine import assert_tree, fixture, small_config


class StandaloneTR01Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = small_config("R0")
        self.config["model"]["factory"] = "training.r0:build_r0"

    def test_batched_routing_ties_zero_fallback_block_and_halo(self):
        model = create_model(self.config, "cpu")
        reference_config = small_config("R0")
        reference = create_model(reference_config, "cpu")
        direction = torch.zeros(2, 19, model.config.dim)
        direction[0, ::2, 0] = 1
        direction[1, :, 1] = -1  # Equal valid scores ordered by original ID.
        reference_route = reference._route(direction, reference.centers[0], True)
        route = model._route(direction, model.centers[0], True)
        for field in ("assignment", "candidates", "lengths", "valid_direction", "directions"):
            torch.testing.assert_close(getattr(route, field), getattr(reference_route, field))
        self.assertEqual(route.groups, reference_route.groups)

    def test_eval_chunk_boundary_uses_global_keys(self):
        model = create_model(self.config, "cpu").eval()
        generator = torch.Generator().manual_seed(16)
        q, k, v = [torch.randn((1, 2063, 2, 4), generator=generator) for _ in range(3)]
        ids = torch.arange(2063)
        candidates = torch.stack((ids, ids.flip(0)), dim=-1).unsqueeze(0)
        with torch.no_grad():
            layer = model.stages[0][0]
            chunked = layer.aggregate(q, k, v, candidates, diagnostics=False)[0]
            whole = layer.aggregate(q, k, v, candidates, diagnostics=True)[0]
        torch.testing.assert_close(chunked, whole, atol=0, rtol=0)

    def exercise_device(self, device):
        config = resolve_config(CONFIG)
        configure_runtime(config, device)
        self.assertEqual(config["experiment"]["initialization"], "scratch")
        self.assertEqual(config["model"]["scale"], 4)
        probe = check_factory(config, device)
        self.assertEqual(probe["routing_stages_checked"], 12)
        self.assertEqual(probe["trainable_parameters"], 269136)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pairs = fixture(root)
            continuous = Trainer(self.config, pairs, root / "continuous", device=device).run()
            part = Trainer(self.config, pairs, root / "split", device=device).run(stop_after=2)
            resumed = Trainer(self.config, pairs, root / "split", device=device, resume=part["checkpoint"]).run()
            left, right = (load_checkpoint(r["checkpoint"]) for r in (continuous, resumed))
            for key in ("model", "optimizer", "model_metadata", "scheduler", "sampler_rng", "rng"):
                assert_tree(self, left[key], right[key])
            model, _ = evaluation_model(resumed["checkpoint"], device)
            with torch.no_grad():
                self.assertEqual(model(torch.zeros(1, 3, 7, 9, device=device)).shape, (1, 3, 28, 36))

    def test_cpu_forward_backward_training_restore(self):
        self.exercise_device(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_cuda_forward_backward_training_restore(self):
        self.exercise_device(torch.device("cuda:0"))
