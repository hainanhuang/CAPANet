"""Explicit common protocol with four controlled model variants."""
import copy
import json
import math
from pathlib import Path

from .common import object_hash


DEFAULTS = {
    "schema": "r1-experiment-v1", "run_id": "TR03", "protocol_version": "P-3090-pilot-v1",
    "purpose": "pilot", "seed": 3407,
    "model": {"factory": "thesis.training.model:build_r1", "variant": "R1-B", "scale": 4,
              "overrides": {}, "shared_initialization": "global-layer-v1"},
    "train": {"total_updates": 2000, "patch_size": 64, "effective_batch": 16, "microbatch": 1,
              "augment": True, "loss": "l1", "lr": 2e-4, "min_lr": 1e-6,
              "betas": [0.9, 0.99], "eps": 1e-8, "weight_decay": 0.0,
              "validate_every": 1000, "save_every": 1000, "diagnostics_every": 100,
              "bootstrap_count": 32, "center_updates": True,
              "deterministic": True, "tf32": False},
}


def resolve_config(value):
    value = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else copy.deepcopy(value)
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError("unknown top-level configuration fields")
    result = copy.deepcopy(DEFAULTS)
    for key, item in value.items():
        if key in ("model", "train"):
            if not isinstance(item, dict) or set(item) - set(DEFAULTS[key]):
                raise ValueError(f"unknown {key} fields")
            result[key].update(item)
        else:
            result[key] = item
    if result["schema"] != DEFAULTS["schema"] or result["purpose"] not in ("pilot", "formal_candidate", "formal"):
        raise ValueError("unsupported configuration schema/purpose")
    for key in ("run_id", "protocol_version"):
        if not isinstance(result[key], str) or not result[key] or "/" in result[key] or "\\" in result[key]:
            raise ValueError(f"invalid {key}")
    if type(result["seed"]) is not int or not 0 <= result["seed"] < 2**32:
        raise ValueError("seed must fit NumPy seed range")
    m, t = result["model"], result["train"]
    if m["variant"] not in ("R0", "R1-A", "R1-B", "R1-C") or type(m["scale"]) is not int or m["scale"] not in (2, 3, 4):
        raise ValueError("expected R0/R1-A/B/C and scale 2/3/4")
    if not isinstance(m["factory"], str) or ":" not in m["factory"] or not isinstance(m["overrides"], dict):
        raise ValueError("invalid model factory/overrides")
    if m["shared_initialization"] != "global-layer-v1":
        raise ValueError("unsupported common initialization")
    if set(m["overrides"]) & {"scale", "variant", "weight_seed", "center_seed", "contraction", "rho", "method_version"}:
        raise ValueError("identity/seed fields cannot be model overrides")
    for key in ("total_updates", "patch_size", "effective_batch", "microbatch", "validate_every",
                "save_every", "diagnostics_every", "bootstrap_count"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"{key} must be positive integer")
    if t["microbatch"] > t["effective_batch"]:
        raise ValueError("microbatch exceeds effective batch")
    for key in ("augment", "center_updates", "deterministic", "tf32"):
        if type(t[key]) is not bool:
            raise ValueError(f"{key} must be bool")
    if t["loss"] != "l1":
        raise ValueError("this protocol implements mean RGB L1")
    for key in ("lr", "min_lr", "eps", "weight_decay"):
        if type(t[key]) not in (float, int) or not math.isfinite(t[key]) or t[key] < 0:
            raise ValueError(f"invalid {key}")
    if t["lr"] <= 0 or t["eps"] <= 0 or t["min_lr"] > t["lr"]:
        raise ValueError("invalid learning-rate range/epsilon")
    if len(t["betas"]) != 2 or any(type(b) not in (float, int) or not 0 <= b < 1 for b in t["betas"]):
        raise ValueError("invalid Adam betas")
    object_hash(result)
    return result


def comparison_hash(config, manifest_sha):
    # Model variant and seed vary intentionally; protocol and actual data cannot.
    return object_hash(dict(protocol_version=config["protocol_version"], purpose=config["purpose"],
                            train=config["train"], scale=config["model"]["scale"],
                            factory=config["model"]["factory"],
                            initialization=config["model"]["shared_initialization"],
                            data_manifest_sha256=manifest_sha))
