"""Compare continuous and resumed pilot training for one prepared run."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from training.common import sha256, write_json
from training.engine import load_checkpoint


def check_state(left, right, key):
    if type(left) is not type(right):
        raise ValueError(f"Resume changed the type of {key}")
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=f"Resume mismatch at {key}")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"Resume changed the keys of {key}")
        for k in left:
            check_state(left[k], right[k], f"{key}.{k}")
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError(f"Resume changed the length of {key}")
        for i, (a, b) in enumerate(zip(left, right)):
            check_state(a, b, f"{key}[{i}]")
    elif left != right:
        raise ValueError(f"Resume mismatch at {key}")


def check_resume(config, manifest, device, output, steps=20):
    config, manifest, output = (Path(p).resolve() for p in (config, manifest, output))
    project = Path(__file__).resolve().parents[1]
    output.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(dir=output, prefix="attempt-"))
    train = [sys.executable, "-m", "training", "train", "--config", str(config),
             "--manifest", str(manifest), "--device", str(device)]
    midpoint = steps // 2
    continuous, split = attempt / "continuous", attempt / "resumed"
    subprocess.run([*train, "--output", str(continuous), "--stop-after", str(steps)], cwd=project, check=True)
    subprocess.run([*train, "--output", str(split), "--stop-after", str(midpoint)], cwd=project, check=True)
    subprocess.run([*train, "--output", str(split), "--stop-after", str(steps), "--resume",
                    str(split / "checkpoints" / f"step_{midpoint:08d}.pt")], cwd=project, check=True)
    filename = Path("checkpoints") / f"step_{steps:08d}.pt"
    left, right = (load_checkpoint(p / filename) for p in (continuous, split))
    keys = ("model", "model_metadata", "optimizer", "scheduler", "sampler_rng", "rng",
            "successful_updates", "attempted_steps", "samples_presented", "shared_init_mapping")
    for key in keys:
        check_state(left[key], right[key], key)
    report = attempt / "resume_comparison.json"
    write_json(report, dict(steps=steps, resume_step=midpoint, checked=keys,
                            exact_match=True, device=str(device), config_sha256=sha256(config),
                            manifest_file_sha256=sha256(manifest)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    from training.experiments import CORE_RUNS
    parser.add_argument("--run-id", choices=CORE_RUNS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(check_resume(args.prepared / "configs" / f"{args.run_id}-pilot.json", args.prepared / "pairs.csv",
                       args.device, args.prepared / "resume-check" / args.run_id))
