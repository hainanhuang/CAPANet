"""Read preparation directories produced by the original TR01-only launcher."""
import argparse
from pathlib import Path

from .check_resume import check_resume

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(check_resume(args.prepared / "TR01-pilot.json", args.prepared / "pairs.csv",
                       args.device, args.prepared / "resume-check"))
