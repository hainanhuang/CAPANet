"""Compatibility entry for previously released TR01 configuration files."""
from .model import build_model


def build_r0(spec, seed):
    if spec["variant"] != "R0":
        raise ValueError("The TR01 model factory expects R0")
    return build_model(spec, seed)
