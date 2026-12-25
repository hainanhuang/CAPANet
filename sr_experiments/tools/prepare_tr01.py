"""Compatibility entry for the first run of the shared experiment project."""
from .prepare_core import ROOT, check_factory, main, prepare_data

CONFIG = ROOT / "configs/TR01.json"

if __name__ == "__main__":
    main(default_run="TR01")
