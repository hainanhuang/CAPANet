"""Paths recorded by the synthetic CPU checks, with optional thesis provenance."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PLAN = PROJECT.parent / "thesis" / "plan"
# In the paper checkout, retain repository-relative names for the cited sources.
# A standalone checkout records its own implementation and configuration sources.
ROOT = PROJECT.parent if PLAN.is_dir() else PROJECT


def plan_sources(*names):
    return [PLAN / name for name in names] if PLAN.is_dir() else []
