"""Prepare the six ×4 core experiments with one data manifest and timing panel."""
import argparse
from collections import Counter
from pathlib import Path
import shlex
import sys
import tempfile

import torch

from training.common import environment, object_hash, write_json
from training.config import resolve_config
from training.data import discover_pairs, load_manifest, write_manifest
from training.engine import configure_runtime
from training.experiments import CORE_RUNS, prepare_core, validate_formal_config
from training.model import create_model, source_manifest


ROOT = Path(__file__).resolve().parents[1]
TEST_COUNTS = {"Set5": 5, "Set14": 14, "BSD100": 100, "Urban100": 100, "Manga109": 109}


def find_dirs(root, dataset, split):
    if dataset == "DIV2K":
        stem = "DIV2K_train" if split == "train" else "DIV2K_valid"
        candidates = [(p / (stem + "_HR"), p / (stem + "_LR_bicubic") / "X4", "x4")
                      for p in (root, root / "DIV2K")]
    else:
        candidates = []
        for name in (("BSD100", "B100") if dataset == "BSD100" else (dataset,)):
            for parent in (root, root / "TestDataSR"):
                candidates.append((parent / "HR" / name / "x4",
                                   parent / "LR/LRBI" / name / "x4", ""))
            for parent in (root, root / "benchmark"):
                candidates.append((parent / name / "HR", parent / name / "LR_bicubic/X4", "x4"))
    found = [(hi, lo, suffix) for hi, lo, suffix in candidates if hi.is_dir() and lo.is_dir()]
    if len(found) != 1:
        raise ValueError(f"{dataset}/{split}: expected one HR/LR directory pair under {root}, "
                         f"found {len(found)}. Supply --manifest for a different layout.")
    return found[0]


def prepare_data(directory, root, supplied_manifest, train_only):
    counts = {("DIV2K", "train"): 800, ("DIV2K", "val"): 100}
    if not train_only:
        counts.update({(dataset, "test"): n for dataset, n in TEST_COUNTS.items()})
    output = directory / "pairs.csv"
    if supplied_manifest:
        manifest = load_manifest(supplied_manifest, data_root=root)
        rows = [r for r in manifest.records if r["scale"] == 4
                and (r["dataset_id"], r["split"]) in counts]
    else:
        rows = []
        for dataset, split in counts:
            hr, lr, suffix = find_dirs(root, dataset, split)
            rows.extend(discover_pairs(hr, lr, dataset, split, 4, lr_suffix=suffix))
    write_manifest(rows, output)  # Paths are absolute on this machine.
    checked = load_manifest(output)
    actual = Counter((r["dataset_id"], r["split"]) for r in checked.records)
    if actual != counts:
        raise ValueError(f"Expected split counts {counts}, got {dict(actual)}")
    for split, first, last in (("train", 1, 800), ("val", 801, 900)):
        records = checked.select(split, "DIV2K")
        # Official DIV2K uses four-digit stems. Alternative identifiers can come
        # from an existing manifest and still undergo identity/content checks.
        ids = {r["image_id"] for r in records}
        if all(s.isdecimal() for s in ids) and {int(s) for s in ids} != set(range(first, last+1)):
            raise ValueError(f"DIV2K/{split}: numeric IDs disagree with the official split")
    train = checked.select("train", "DIV2K")
    if any(min(r["lr_width"], r["lr_height"]) < 64 for r in train):
        raise ValueError("DIV2K train contains an image smaller than the 64×64 LR training crop")
    panel = [r for r in checked.select("val", "DIV2K")
             if min(r["lr_width"], r["lr_height"]) >= 256][:10]
    if not panel:
        raise ValueError("No DIV2K validation image fits the common 64/128/256 benchmark panel")
    write_manifest(panel, directory / "timing_panel.csv")
    return dict(data_manifest_sha256=checked.sha256, counts={f"{d}/{s}": n for (d,s), n in actual.items()},
                timing_panel_ids=[r["image_id"] for r in panel])


def check_factory(config, device):
    """Small initial-state parity check, separate from data-driven training."""
    model = create_model(config, device)
    reference_config = resolve_config(config)
    reference_config["model"]["factory"] = "training.model:build_r1"
    reference = create_model(reference_config, "cpu")
    cpu_input = torch.rand(1, 3, 5, 7, generator=torch.Generator().manual_seed(3407),
                           requires_grad=True)
    target_input = cpu_input.detach().to(device).clone().requires_grad_()
    target_sr, target_trace = model(target_input, diagnostics=True)
    reference_sr, reference_trace = reference(cpu_input, diagnostics=True)
    torch.testing.assert_close(target_sr.cpu(), reference_sr, atol=1e-5, rtol=1e-4)
    routes = reference_trace["routes"]
    if len(target_trace["routes"]) != len(routes):
        raise ValueError(f"{config['run_id']} routing stage count differs from the CPU reference")
    for target_route, reference_route in zip(target_trace["routes"], routes):
        for key in ("assignment", "valid_direction", "lengths", "candidates"):
            torch.testing.assert_close(getattr(target_route, key).cpu(), getattr(reference_route, key),
                                       rtol=0, atol=0)
    for target_stage, reference_stage in zip(target_trace["layer_candidates"], reference_trace["layer_candidates"]):
        for target_ids, reference_ids in zip(target_stage, reference_stage):
            torch.testing.assert_close(target_ids.cpu(), reference_ids, rtol=0, atol=0)
    target_sr.square().mean().backward()
    reference_sr.square().mean().backward()
    torch.testing.assert_close(target_input.grad.cpu(), cpu_input.grad, atol=1e-5, rtol=1e-3)
    if not all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad):
        raise ValueError(f"{config['run_id']} has a missing or nonfinite parameter gradient")
    target_params = dict(model.named_parameters())
    reference_params = dict(reference.named_parameters())
    if target_params.keys() != reference_params.keys():
        raise ValueError(f"{config['run_id']} parameter names differ from the CPU reference")
    for name, p in reference_params.items():
        torch.testing.assert_close(target_params[name].grad.cpu(), p.grad, atol=1e-5, rtol=1e-3)
    return dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                small_input_shape=list(cpu_input.shape), output_shape=list(target_sr.shape),
                routing_stages_checked=len(routes),
                max_output_error=float((target_sr.detach().cpu() - reference_sr.detach()).abs().max()),
                max_input_gradient_error=float((target_input.grad.cpu() - cpu_input.grad).abs().max()),
                source_sha256=source_manifest(model))


def write_launcher(directory, final, device, train_only, run_ids, default_run=None):
    # Freeze the interpreter, deployed checkout and preparation directory used in
    # the successful check. RUN_DIR may point to a fresh attempt on recovery.
    text = f"""#!/usr/bin/env bash
set -euo pipefail
cd {shlex.quote(str(ROOT))}
prep={shlex.quote(str(final))}
python={shlex.quote(sys.executable)}
device={shlex.quote(str(device))}
id=${{1:-}}
case "$id" in
  {"|".join(run_ids)}) shift ;;
  *) id={shlex.quote(default_run or "")} ;;
esac
if [[ -z "$id" ]]; then
  echo "usage: $0 {{{'|'.join(run_ids)}}} {{pilot|train|resume|test|benchmark|resume-check}}" >&2
  exit 2
fi
run=${{RUN_DIR:-"$prep/runs/$id/attempt01"}}
ckpt="$run/checkpoints/step_00250000.pt"
main=("$python" -m training)
training=(--config "$prep/configs/$id.json" --manifest "$prep/pairs.csv" --device "$device" --allow-formal)
case "${{1:-}}" in
  resume-check) exec "$python" -m tools.check_resume --prepared "$prep" --run-id "$id" --device "$device" ;;
  pilot) exec "${{main[@]}}" train --config "$prep/configs/$id-pilot.json" --manifest "$prep/pairs.csv" --device "$device" --output "$prep/pilot/$id/attempt01" ;;
  train) exec "${{main[@]}}" train "${{training[@]}}" --output "$run" ;;
  resume) exec "${{main[@]}}" train "${{training[@]}}" --output "$run" --resume "${{2:?supply checkpoint path}}" ;;
  test) """
    if train_only:
        text += 'echo "Training-only manifest; supply the checked five-set test manifest as argument 2." >&2\n    : "${2:?supply test manifest path}"\n    '
    text += """exec "${main[@]}" evaluate --checkpoint "$ckpt" --manifest "${2:-$prep/pairs.csv}" --device "$device" --split test --output "$run/five_sets" ;;
  benchmark) exec "${main[@]}" benchmark --checkpoint "$ckpt" --manifest "$prep/timing_panel.csv" --split val --dataset DIV2K --device "$device" --patch-size 128 --output "$run/timing_128" ;;
  *) echo "usage: $0 {resume-check|pilot|train|resume CHECKPOINT|test [TEST_MANIFEST]|benchmark}" >&2; exit 2 ;;
esac
"""
    path = directory / "run.sh"
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def main(default_run=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/TR01-prep" if default_run else "runs/core"))
    parser.add_argument("--factory", default="training.model:build_model", help="Shared model factory (module:function)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest", type=Path, help="Existing paired CSV for a different storage layout")
    parser.add_argument("--train-only", action="store_true", help="Prepare only DIV2K when final tests are stored separately")
    args = parser.parse_args()
    final = args.output.expanduser().resolve()
    if final.exists():
        parser.error(f"{final} already exists; reuse its run.sh or choose a new output directory")
    run_ids = (default_run,) if default_run else CORE_RUNS
    config = resolve_config(ROOT / "configs" / f"{run_ids[0]}.json")
    requested = torch.device(args.device)
    if requested.type != "cuda":
        parser.error("target preparation needs the CUDA training device")
    device = configure_runtime(config, f"cuda:{requested.index if requested.index is not None else 0}")
    machine = environment(device)
    if not machine["gpu_name"].upper().endswith("RTX 3090"):
        parser.error(f"expected RTX 3090 for the locked comparison, found {machine['gpu_name']}")
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".core-prep-") as temp:
        # Only publish a complete set of files; failed scans can be retried.
        stage = Path(temp) / "ready"
        stage.mkdir()
        prepare_core(stage / "configs", factory=args.factory)
        checks = {}
        for run_id in run_ids:
            config = resolve_config(stage / "configs" / f"{run_id}.json")
            validate_formal_config(config)
            print(f"Checking {run_id} ({config['model']['variant']}) on {machine['gpu_name']}", flush=True)
            checks[run_id] = dict(config_sha256=object_hash(config), gpu_smoke=check_factory(config, device))
            pilot = resolve_config(config)
            pilot.update(run_id=f"{run_id}-health", protocol_version="P-3090-core-health-v1",
                         purpose="pilot", experiment={"purpose": "2000-update real-data health check"})
            pilot["train"].update(total_updates=2000, scheduler={"type": "cosine"},
                                  min_lr=pilot["train"]["lr"], validate_every=1000, save_every=1000)
            write_json(stage / "configs" / f"{run_id}-pilot.json", resolve_config(pilot))
        print("Checking ×4 RGB pairs and fixing the validation timing panel", flush=True)
        data = prepare_data(stage, args.data_root.expanduser().resolve(), args.manifest, args.train_only)
        write_json(stage / "preparation.json", dict(environment=machine, runs=checks, data=data))
        write_launcher(stage, final, device, args.train_only, run_ids, default_run=default_run)
        stage.rename(final)
    print(f"Prepared {final}. Counts: {data['counts']}. Timing images: {len(data['timing_panel_ids'])}.")


if __name__ == "__main__":
    main()
