"""Bind the experiment family and its explicit center transaction API.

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


def build_model(spec, seed):
    """One FP32 CPU/CUDA factory for core and catalog configurations."""
    options = dict(spec, overrides={**spec.get("overrides", {}), "precision": "float32"})
    return build_r1(options, seed)


def build_r1(spec, seed):
    """Stable factory for R1, controls and the fixed-first-ranking ablation.

    The name is retained for saved configurations. Branch variants explicitly
    require their selected R1 base; constructing a branch never chooses B/C.
    """
    from r1_progressive import R1ProgressiveConfig, R1ProgressiveReference
    from r2_reference import R2Config, R2Reference
    from control_references import R1FFNConfig, R1FFNReference, R1FuseConfig, R1FuseReference
    from .variants import R1FixedRankingConfig, R1FixedRankingReference

    variant = spec["variant"]
    common = ("R0", "R1-A", "R1-B", "R1-C")
    family = {
        "R2": (R2Config, R2Reference),
        "FFN": (R1FFNConfig, R1FFNReference),
        "Fuse": (R1FuseConfig, R1FuseReference),
        "R1-fixed-ranking": (R1FixedRankingConfig, R1FixedRankingReference),
    }
    if variant in common:
        if spec.get("base_variant") is not None:
            raise ValueError("ordinary R1 must not carry a separate base_variant")
        base = variant
        config_class, model_class = R1ProgressiveConfig, R1ProgressiveReference
    elif variant in family:
        base = spec.get("base_variant")
        if base not in ("R1-B", "R1-C"):
            raise ValueError("branch model requires resolved base_variant R1-B or R1-C")
        config_class, model_class = family[variant]
    else:
        raise ValueError("unsupported experiment model variant")
    overrides = dict(spec.get("overrides", {}))
    protected = {"scale", "variant", "weight_seed", "center_seed", "contraction", "rho", "method_version"}
    if protected.intersection(overrides):
        raise ValueError("model overrides cannot replace identity, seeds or selection rules")
    if "stage_lengths" in overrides:
        overrides["stage_lengths"] = tuple(overrides["stage_lengths"])
    config = config_class.for_variant(
        base, scale=spec["scale"], weight_seed=derived_seed(seed, "parameters"),
        center_seed=derived_seed(seed, "centers"), **overrides)
    model = model_class(config, allow_debug_centers=True)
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
        # Scalar gate/fusion initializers are deterministic logits, not random
        # weight matrices. Preserve them and make their source visible too.
        for name, parameter in model.named_parameters():
            if name.endswith("gate_logit") or name.startswith("fusion_logits."):
                role = name
                if name.startswith("stages."):
                    parts = name.split(".")
                    role = f"layers.{offsets[int(parts[1])]+int(parts[2])}." + ".".join(parts[3:])
                mapping[name] = dict(role=role, sha256=tensor_hash(parameter))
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
    factory_sources = set()
    factory_module = sys.modules.get(module_name)
    module_file = getattr(factory_module, "__file__", None)
    if module_file:
        factory_sources.add(str(Path(module_file).resolve()))
    try:
        function_file = inspect.getsourcefile(factory)
        if function_file:
            factory_sources.add(str(Path(function_file).resolve()))
    except (TypeError, OSError):
        pass
    if not factory_sources:
        raise ValueError("model factory must have a traceable source file")
    # Registered by this loader, not trusted as an external factory declaration.
    model._experiment_factory_source_files = tuple(sorted(factory_sources))
    return model.to(device)


def source_manifest(model):
    paths = {path.resolve() for path in Path(__file__).parent.glob("*.py")}
    # All branch dependencies are fixed irrespective of module import history.
    # This includes shared helper functions, not only the top-level model class.
    for name in ("r1_reference.py", "r1_progressive.py", "r2_reference.py", "control_references.py", "device_ops.py"):
        paths.add((REFERENCE_DIR / name).resolve())
    for source in getattr(model, "_experiment_factory_source_files", ()):
        path = Path(source).resolve()
        if not path.is_file():
            raise ValueError("registered model factory source is missing")
        paths.add(path)
    class_sources = set()
    for module in model.modules():
        for cls in type(module).__mro__:
            try:
                file = inspect.getsourcefile(cls)
                if file and "site-packages" not in file:
                    class_sources.add(Path(file).resolve())
            except (TypeError, OSError):
                pass
    declared = getattr(model, "experiment_source_files", None)
    if declared is not None:
        # A deployed factory with R1/R2/controls in different modules can expose
        # one fixed bundle on every variant. Class sources must be covered; add
        # all helpers/kernels in this bundle too (those cannot be inferred from
        # the nn.Module tree). Hashing the whole bundle avoids import-order or
        # variant-dependent provenance during calibration and continuation.
        if not isinstance(declared, (list, tuple)) or not declared:
            raise ValueError("experiment_source_files must be a nonempty path list")
        bundle = set()
        for value in declared:
            if not isinstance(value, (str, Path)):
                raise ValueError("experiment_source_files entries must be file paths")
            path = Path(value).resolve()
            if not path.is_file():
                raise ValueError("experiment_source_files contains a missing file")
            if path in bundle:
                raise ValueError("experiment_source_files contains duplicate files")
            bundle.add(path)
        missing = class_sources - paths - bundle
        if missing:
            raise ValueError("experiment_source_files omits custom model class source: "
                             + ", ".join(str(path) for path in sorted(missing)))
        paths.update(bundle)
    paths.update(class_sources)
    root = Path(__file__).resolve().parents[1]
    def key(path):
        try:
            return path.resolve().relative_to(root).as_posix()
        except ValueError:
            return str(path.resolve())
    return {key(path): sha256(path) for path in sorted(paths)}
