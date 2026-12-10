import importlib.util
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from thesis.training.model import build_r1, create_model, source_manifest
from thesis.training.variants import rank_first_candidates, first_ranked_prefix


def spec(variant, scale=4, base="R1-B", lengths=(3, 3)):
    overrides = dict(dim=8, heads=2, ffn_dim=16, num_centers=2, block_size=4,
                     halo=2, k_min=2, stage_lengths=list(lengths))
    value = dict(factory="thesis.training.model:build_r1", variant=variant, scale=scale,
                 overrides=overrides, shared_initialization="global-layer-v1")
    if variant in ("R2", "FFN", "Fuse", "R1-fixed-ranking"):
        value["base_variant"] = base
    if variant in ("R2", "Fuse"):
        overrides.update(coarse_scale=2, coarse_dim=4)
    if variant == "FFN":
        overrides.update(base_ffn_dim=16, delta_m=2, ffn_dim=18)
    return value


def bootstrap(model):
    g = torch.Generator().manual_seed(319)
    refs = [(f"fixture/train{i}/x{model.config.scale}/center", torch.rand(1, 3, 5, 7, generator=g))
            for i in range(2)]
    model.train().bootstrap_centers(refs, source="train-reference",
        manifest=dict(purpose="training", data_manifest_sha256="test-manifest"), seed=317)


class VariantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_common_layer_and_coarse_initialization_gate_values(self):
        models = {v: build_r1(spec(v), 17) for v in ("R1-B", "R2", "FFN", "Fuse", "R1-fixed-ranking")}
        baseline = dict(models["R1-B"].named_parameters())
        for variant, model in models.items():
            values = dict(model.named_parameters())
            for name, parameter in baseline.items():
                if variant == "FFN" and ("ffn1" in name or "ffn2" in name):
                    continue
                self.assertTrue(torch.equal(parameter, values[name]), (variant, name))
        r2, fuse = models["R2"], models["Fuse"]
        for name, parameter in r2.named_parameters():
            if name.startswith("coarse."):
                self.assertTrue(torch.equal(parameter, dict(fuse.named_parameters())[name]), name)
            if name.endswith("gate_logit"):
                self.assertAlmostEqual(float(parameter.detach().sigmoid()), 0.1, places=7)
        for coefficient in fuse.fusion_logits:
            self.assertAlmostEqual(float(coefficient.detach().sigmoid()), 0.1, places=7)
        # Stage lengths change names, but identical global layers retain weights.
        layouts = {n: build_r1(spec("R1-A", lengths=(n,)*(12//n)), 17) for n in (1, 2, 4, 6)}
        expected = {v["role"]: v["sha256"] for v in layouts[4].shared_init_mapping.values()}
        for model in layouts.values():
            self.assertEqual(expected, {v["role"]: v["sha256"] for v in model.shared_init_mapping.values()})

    def test_all_variants_bootstrap_gradient_commit_and_dense_reference(self):
        image = torch.rand(1, 3, 5, 7, generator=torch.Generator().manual_seed(2026))
        for variant in ("R2", "FFN", "Fuse", "R1-fixed-ranking"):
            for base in ("R1-B", "R1-C"):
                with self.subTest(variant=variant, base=base):
                    model = build_r1(spec(variant, base=base), 17)
                    duplicate = build_r1(spec(variant, base=base), 17)
                    bootstrap(model)
                    bootstrap(duplicate)
                    self.assertTrue(torch.equal(model.centers, duplicate.centers))
                    self.assertEqual(model.center_provenance, duplicate.center_provenance)
                    model.begin_update("update1")
                    output = model(image, collect_event="micro1")
                    self.assertEqual(tuple(output.shape), (1, 3, 20, 28))
                    output.square().mean().backward()
                    for name, parameter in model.named_parameters():
                        self.assertIsNotNone(parameter.grad, (variant, name))
                        self.assertTrue(torch.isfinite(parameter.grad).all(), (variant, name))
                    # Both branch designs have a real continuous learning path.
                    if variant in ("R2", "Fuse"):
                        self.assertGreater(sum(float(p.grad.abs().sum()) for n, p in model.named_parameters()
                                               if n.startswith("coarse.")), 0)
                    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
                    optimizer.step()
                    model.finish_update(success=True, backward_complete=True)
                    self.assertEqual(model.center_provenance["successful_commits"], 1)
                    self.assertIsNone(model.pending_statistics())
                    model.eval()
                    with torch.no_grad():
                        output, trace = model(image, diagnostics=True)
                        dense, _ = model(image, diagnostics=True, backend="dense",
                                         fixed_candidates=trace["layer_candidates"])
                    torch.testing.assert_close(output, dense, atol=2e-6, rtol=2e-5)

    def test_first_ranking_prefix_ties_and_stage_order(self):
        candidates = torch.tensor([[[8, 2, 7, 1, -1]]])
        attention = torch.tensor([[[[0.1, 0.3], [0.2, 0.2], [0.5, 0.1], [0.1, 0.5], [0., 0.]]]])
        rank = rank_first_candidates(candidates, attention)
        # Mean scores tie at .3 for IDs 1 and 7; original IDs break ties.
        self.assertEqual(rank.tolist(), [[[3, 2, 1, 0, -1]]])
        selected = first_ranked_prefix(candidates, rank, torch.tensor([[3]]))
        self.assertEqual(selected.tolist(), [[[2, 7, 1]]])
        self.assertEqual(first_ranked_prefix(candidates, rank, torch.tensor([[1]])).tolist(), [[[1]]])

    def test_fixed_ranking_does_not_use_later_scores(self):
        class ScriptedLayer(torch.nn.Module):
            def __init__(self, first):
                super().__init__()
                self.first = first
                self.calls = 0
            def forward(self, feature, candidates, *, backend="sparse", diagnostics=False):
                self.calls += 1
                if self.first:
                    attention = torch.tensor([.6, .3, .05, .05]).reshape(1, 1, 4, 1).expand(1, 4, 4, 2)
                else:
                    score = torch.where(candidates == 0, .9, .1)
                    attention = score[..., None].expand(*score.shape, 2)
                return feature+0.01, attention, {} if diagnostics else None

        candidates = torch.tensor([[[2, 0, 3, 1]]]).expand(1, 4, 4).clone()
        routing = SimpleNamespace(candidates=candidates, lengths=torch.full((1, 4), 4, dtype=torch.long))
        fixed_spec = spec("R1-fixed-ranking", base="R1-C", lengths=(3,))
        fixed_spec["overrides"]["k_min"] = 1
        regular_spec = spec("R1-C", lengths=(3,))
        regular_spec["overrides"]["k_min"] = 1
        fixed, regular = build_r1(fixed_spec, 17), build_r1(regular_spec, 17)
        feature = torch.ones(1, 8, 2, 2)
        records = []
        for model, module_name in ((fixed, "thesis.training.variants"), (regular, "r1_progressive")):
            model.stages[0] = torch.nn.ModuleList([ScriptedLayer(i == 0) for i in range(3)])
            with patch(module_name+".build_routing", return_value=routing):
                result, _, record = model._run_stage(feature.clone(), 0, diagnostics=True)
            self.assertTrue(all(layer.calls == 1 for layer in model.stages[0]))
            torch.testing.assert_close(result, feature+.03)
            records.append(record)
        self.assertEqual(records[0]["candidates"][1][0, 0].tolist(), [2, 0])
        self.assertEqual(records[0]["candidates"][2][0, 0].tolist(), [2])
        self.assertEqual(records[1]["candidates"][2][0, 0].tolist(), [0])

    def test_integration_checkpoint_restores_all_branch_state(self):
        from thesis.training.config import resolve_config
        from thesis.training.engine import Trainer, load_checkpoint, evaluation_model
        from thesis.training.tests.test_engine import fixture, assert_tree
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = fixture(root)
            for variant in ("R2", "FFN", "Fuse", "R1-fixed-ranking"):
                with self.subTest(variant=variant):
                    config = resolve_config(dict(run_id=variant, protocol_version="variant-fixture", seed=17,
                        model=spec(variant, lengths=(3, 3)),
                        train=dict(total_updates=2, effective_batch=2, microbatch=1, patch_size=4,
                                   bootstrap_count=3, validate_every=2, save_every=1, diagnostics_every=1)))
                    trainer = Trainer(config, manifest, root/variant)
                    first = trainer.run(stop_after=1)
                    before = load_checkpoint(first["checkpoint"])
                    restored = Trainer(config, manifest, root/variant, resume=first["checkpoint"])
                    assert_tree(self, trainer.model.state_dict(), restored.model.state_dict())
                    assert_tree(self, trainer.model.center_provenance, restored.model.center_provenance)
                    completed = restored.run()
                    model, checkpoint = evaluation_model(completed["checkpoint"], "cpu")
                    self.assertEqual(checkpoint["config"]["model"]["variant"], variant)
                    self.assertEqual(model.config.variant, "R1-B")
                    self.assertEqual(model.center_provenance["successful_commits"], 2)
                    self.assertEqual(before["successful_updates"], 1)
                    # Dedicated method identity survives factory restoration.
                    if variant == "R1-fixed-ranking":
                        self.assertEqual(model.config.method_version, "V1-R1-fixed-first-ranking-1")

    def test_sources_include_helpers_and_do_not_depend_on_import_order(self):
        r1 = build_r1(spec("R1-B"), 17)
        before = source_manifest(r1)
        r2 = build_r1(spec("R2"), 17)
        fuse = build_r1(spec("Fuse"), 17)
        self.assertEqual(before, source_manifest(r1))
        self.assertEqual(before, source_manifest(r2))
        self.assertEqual(before, source_manifest(fuse))
        for name in ("r1_reference.py", "r1_progressive.py", "r2_reference.py", "control_references.py"):
            self.assertIn("thesis/implementation/"+name, before)
        self.assertIn("thesis/training/variants.py", before)

    def test_external_factory_can_declare_one_complete_source_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = []
            models = []
            paths = []
            try:
                for name in ("test_external_r1", "test_external_r2"):
                    path = root / (name + ".py")
                    path.write_text("import torch\nclass Model(torch.nn.Module):\n    pass\n")
                    paths.append(path)
                    module_spec = importlib.util.spec_from_file_location(name, path)
                    module = importlib.util.module_from_spec(module_spec)
                    sys.modules[name] = module
                    names.append(name)
                    module_spec.loader.exec_module(module)
                    models.append(module.Model())
                helper = root / "attention_kernel.py"
                helper.write_text("VERSION = 1\n")
                paths.append(helper)
                self.assertNotEqual(source_manifest(models[0]), source_manifest(models[1]))
                for model in models:
                    model.experiment_source_files = paths
                initial = source_manifest(models[0])
                self.assertEqual(initial, source_manifest(models[1]))
                helper.write_text("VERSION = 2\n")
                self.assertNotEqual(initial, source_manifest(models[0]))
                models[0].experiment_source_files = [paths[1], helper]
                with self.assertRaisesRegex(ValueError, "omits custom"):
                    source_manifest(models[0])
                for bad in ([], [paths[0], paths[0]], [root / "missing.py"], "not-a-list"):
                    models[0].experiment_source_files = bad
                    with self.subTest(bundle=bad), self.assertRaises(ValueError):
                        source_manifest(models[0])
            finally:
                for name in names:
                    sys.modules.pop(name, None)

    def test_create_model_registers_separate_factory_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test_external_factory.py"
            path.write_text("from thesis.training.model import build_r1\n"
                            "def build(spec, seed):\n    return build_r1(spec, seed)\n")
            name = "test_external_factory"
            module_spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[name] = module
            try:
                module_spec.loader.exec_module(module)
                model_spec = spec("R1-B")
                model_spec["factory"] = name + ":build"
                model = create_model(dict(model=model_spec, seed=17), "cpu")
                self.assertIn(str(path.resolve()), source_manifest(model))
            finally:
                sys.modules.pop(name, None)

    def test_branch_training_gradients_frozen_diagnostics_and_benchmark(self):
        from thesis.training.config import resolve_config
        from thesis.training.engine import Trainer
        from thesis.training.evaluation import benchmark, diagnose_candidates
        from thesis.training.tests.test_engine import fixture
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = fixture(root)
            for variant in ("R2", "Fuse"):
                with self.subTest(variant=variant):
                    config = resolve_config(dict(run_id=variant, protocol_version="branch-fixture", seed=17,
                        model=spec(variant, lengths=(2, 2)),
                        train=dict(total_updates=2, effective_batch=2, microbatch=1, patch_size=4,
                                   bootstrap_count=3, validate_every=2, save_every=1, diagnostics_every=1)))
                    trainer = Trainer(config, manifest, root/variant)
                    row = trainer.step()
                    self.assertGreater(row["branch_gradient_norms_l2"]["coarse"], 0)
                    self.assertGreater(row["branch_gradient_norms_l2"]["ffn"], 0)
                    key = "gate_logit" if variant == "R2" else "fusion_logits"
                    self.assertGreater(row["branch_gradient_norms_l2"][key], 0)
                    self.assertEqual(row["branch_diagnostics_timing"], "before_optimizer_update")
                    checkpoint = trainer.checkpoint()
                    identity = trainer.identity(checkpoint)
                    centers = trainer.model.centers.clone()
                    diagnosis = trainer.output / "diagnostics/branches"
                    result = diagnose_candidates(trainer.model, trainer.val_records, diagnosis, identity,
                                                 "cpu", patch_size=4, queries=4)
                    self.assertEqual(result["branch_rows"], 4)
                    branches = [json.loads(line) for line in (diagnosis/"branch_diagnostics.jsonl").read_text().splitlines()]
                    for branch in branches:
                        self.assertEqual(branch["context_calls"], 1)
                        self.assertGreater(branch["contexts"]["rms"], 0)
                        if variant == "R2":
                            self.assertEqual(len(branch["gate_values"]), 2)
                            self.assertGreater(branch["entry_relations"]["rms"], 0)
                            self.assertTrue(all(0 < gate < 1 for gate in branch["gate_values"]))
                        else:
                            self.assertTrue(0 < branch["fusion_coefficient"] < 1)
                            self.assertIn("fused_exits", branch)
                    timing = trainer.output / "benchmarks/branches"
                    measured = benchmark(trainer.model, trainer.val_records, timing, identity, "cpu",
                                         patch_size=4, warmup=0, iterations=1, repeats=1)
                    self.assertEqual(measured["status"], "complete")
                    complexity = json.loads((timing/"complexity.json").read_text())
                    for panel in complexity["panels"]:
                        self.assertIsNone(panel["diagnostic_reason"])
                        self.assertGreater(panel["attention_effective_qk_av_macs"], 0)
                        self.assertTrue(any(name.startswith("coarse.") for name in panel["per_module_macs"]))
                    self.assertTrue(torch.equal(centers, trainer.model.centers))
                    self.assertIsNone(trainer.model.pending_statistics())


if __name__ == "__main__":
    unittest.main()
