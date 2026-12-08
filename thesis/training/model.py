"""Bind the existing model and its explicit center transaction API.

No attention/routing algorithm or device guard is changed here. A deployed GPU
version can keep the same module name/API, or supply a factory via configuration.
"""
import importlib
import inspect
import math
from pathlib import Path
import sys

import torch

from .common import object_hash, sha256, tensor_hash

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "implementation"
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))


def derived_seed(seed, role):
    import hashlib
    return int.from_bytes(hashlib.sha256(f"{seed}:{role}".encode()).digest()[:8], "big") % (2**63)


def build_r1(spec, seed):
    from r1_progressive import R1ProgressiveConfig, R1ProgressiveReference
    config = R1ProgressiveConfig.for_variant(
        spec["variant"], scale=spec["scale"], weight_seed=derived_seed(seed, "parameters"),
        center_seed=derived_seed(seed, "centers"), **spec["overrides"])
    model = R1ProgressiveReference(config, allow_debug_centers=True)
    # Apply the accepted common initialization across stage organizations.
    mapping = {}
    offsets = []
    offset = 0
    for length in config.stage_lengths:
        offsets.append(offset)
        offset += length
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                continue
            role = name
            if name.startswith("stages."):
                parts = name.split(".")
                role = f"layers.{offsets[int(parts[1])]+int(parts[2])}." + ".".join(parts[3:])
            generator = torch.Generator(device="cpu").manual_seed(derived_seed(config.weight_seed, role))
            bound = 1 / math.sqrt(math.prod(module.weight.shape[1:]))
            value = torch.empty(module.weight.shape, dtype=torch.float32).uniform_(-bound, bound, generator=generator)
            if name.startswith("stages.") and name.rsplit(".", 1)[-1] in ("local", "out", "ffn2"):
                value.mul_(config.residual_init_scale)
            module.weight.copy_(value.to(module.weight.device))
            if module.bias is not None:
                raise ValueError("the declared R1 protocol requires bias-free model")
            model.initialization_rng[f"weight:{name}"] = generator.get_state().clone()
            mapping[name] = dict(role=role, sha256=tensor_hash(module.weight))
    model.shared_init_mapping = mapping
    return model


def create_model(config, device):
    module_name, function = config["model"]["factory"].split(":", 1)
    factory = getattr(importlib.import_module(module_name), function)
    model = factory(config["model"], config["seed"])
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model factory must return torch.nn.Module")
    for name in ("bootstrap_centers", "begin_update", "finish_update", "abort_update", "pending_statistics"):
        if not callable(getattr(model, name, None)):
            raise TypeError(f"model factory is missing center API: {name}")
    for name in ("centers", "center_provenance", "bootstrap_rng", "initialization_rng", "shared_init_mapping"):
        if not hasattr(model, name):
            raise TypeError(f"model factory is missing state: {name}")
    return model.to(device)


def source_manifest(model):
    paths = set(Path(__file__).parent.glob("*.py"))
    for cls in type(model).__mro__:
        try:
            file = inspect.getsourcefile(cls)
            if file and "site-packages" not in file:
                paths.add(Path(file).resolve())
        except (TypeError, OSError):
            pass
    # Include helper modules imported by the supplied R1 reference.
    for name in ("r1_reference", "r1_progressive"):
        mod = sys.modules.get(name)
        if mod and getattr(mod, "__file__", None):
            paths.add(Path(mod.__file__).resolve())
    return {path.name: sha256(path) for path in sorted(paths)}
