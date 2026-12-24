"""Run with python -m thesis.training --help from the repository root."""
import argparse
import json
from pathlib import Path
import sys

import torch

from .common import environment, object_hash, sha256, write_json
from .config import resolve_config, comparison_hash
from .data import discover_pairs, load_manifest, write_manifest


def parser():
    p = argparse.ArgumentParser(description="SR experiment configuration, training, evaluation and evidence")
    p.add_argument("--threads", type=int, default=None, help="CPU torch threads (optional)")
    sub = p.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="create/append a strict paired-image CSV")
    for key in ("hr-dir", "lr-dir", "dataset", "split", "output"):
        scan.add_argument("--"+key, required=True)
    scan.add_argument("--scale", type=int, required=True, choices=(2, 3, 4))
    scan.add_argument("--lr-suffix", default="", help="e.g. x4 for DIV2K 0001x4.png")
    scan.add_argument("--data-root", help="store relative paths under this root")
    scan.add_argument("--append", action="store_true")
    check = sub.add_parser("check-data", help="check hashes, pairing and cross-split leakage")
    check.add_argument("--manifest", required=True)
    check.add_argument("--data-root")
    check.add_argument("--output", required=True)
    train = sub.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--manifest", required=True)
    train.add_argument("--data-root")
    train.add_argument("--output", required=True)
    train.add_argument("--device", default="cuda")
    train.add_argument("--resume")
    train.add_argument("--stop-after", type=int, help="pause at this absolute successful update, keep original schedule")
    train.add_argument("--allow-formal", action="store_true", help="explicitly run a reviewed formal candidate")
    for name in ("evaluate", "benchmark", "diagnose"):
        c = sub.add_parser(name)
        c.add_argument("--checkpoint", required=True)
        c.add_argument("--manifest", required=True)
        c.add_argument("--data-root")
        c.add_argument("--split", choices=("val", "test"), default="test" if name == "evaluate" else "val")
        c.add_argument("--dataset")
        c.add_argument("--device", default="cuda")
        c.add_argument("--output", required=True)
        if name == "evaluate":
            c.add_argument("--save-images", action="store_true")
        else:
            c.add_argument("--patch-size", type=int, default=128 if name == "benchmark" else 32)
            if name == "benchmark":
                c.add_argument("--warmup", type=int, default=20)
                c.add_argument("--iterations", type=int, default=100)
                c.add_argument("--repeats", type=int, default=3)
    summary = sub.add_parser("summarize")
    summary.add_argument("--runs", nargs="+", required=True)
    summary.add_argument("--output", required=True)
    prepare = sub.add_parser("prepare", help="release resolved configs; list result-dependent runs as blocked")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--selection")
    prepare.add_argument("--calibration")
    prepare.add_argument("--microbatch", type=int, default=1)
    prepare.add_argument("--factory", default="thesis.training.model:build_r1")
    prepare.add_argument("--include-mechanisms", action="store_true")
    core = sub.add_parser("prepare-core", help="release six prespecified ×4 experiments")
    core.add_argument("--output", required=True)
    core.add_argument("--microbatch", type=int, default=1)
    core.add_argument("--factory", default="thesis.training.model:build_r1")
    select = sub.add_parser("select-r1", help="record R1-B/C choice from matched final validation and timing")
    select.add_argument("--evaluations", nargs=2, required=True)
    select.add_argument("--benchmarks", nargs=2, required=True)
    select.add_argument("--output", required=True)
    calibrate = sub.add_parser("calibrate-ffn", help="measure initialized R2/Fuse/FFN on one fixed validation panel")
    calibrate.add_argument("--selection", required=True)
    calibrate.add_argument("--config", required=True)
    calibrate.add_argument("--manifest", required=True)
    calibrate.add_argument("--data-root")
    calibrate.add_argument("--device", default="cuda")
    calibrate.add_argument("--output", required=True)
    calibrate.add_argument("--patch-size", type=int, default=128)
    calibrate.add_argument("--warmup", type=int, default=20)
    calibrate.add_argument("--iterations", type=int, default=100)
    calibrate.add_argument("--repeats", type=int, default=3)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
    if args.command == "prepare":
        from .experiments import prepare
        result = prepare(args.output, selection=args.selection, calibration=args.calibration,
                         microbatch=args.microbatch, factory=args.factory,
                         include_mechanisms=args.include_mechanisms)
    elif args.command == "prepare-core":
        from .experiments import prepare_core
        result = prepare_core(args.output, microbatch=args.microbatch, factory=args.factory)
    elif args.command == "select-r1":
        from .decisions import select_r1
        result = select_r1(args.evaluations, args.benchmarks, args.output)
    elif args.command == "calibrate-ffn":
        from .decisions import calibrate_ffn
        result = calibrate_ffn(args.selection, args.config, args.manifest, args.data_root,
                               args.device, args.output, patch_size=args.patch_size,
                               warmup=args.warmup, iterations=args.iterations, repeats=args.repeats)
    elif args.command == "scan":
        rows = discover_pairs(args.hr_dir, args.lr_dir, args.dataset, args.split, args.scale,
                              lr_suffix=args.lr_suffix, root=args.data_root)
        output = Path(args.output)
        if output.exists():
            if not args.append:
                raise ValueError("manifest exists; use --append or a new output")
            old = load_manifest(output, data_root=args.data_root)
            # Existing resolved paths remain valid if relative and absolute rows mix.
            rows = old.records + rows
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_name("." + output.name + ".scan")
        try:
            write_manifest(rows, temp)
            checked = load_manifest(temp, data_root=args.data_root)
            temp.replace(output)
        finally:
            if temp.exists():
                temp.unlink()
        result = dict(manifest=str(output), pairs=len(checked.records), sha256=checked.sha256)
    elif args.command == "check-data":
        manifest = load_manifest(args.manifest, data_root=args.data_root)
        counts = {}
        for row in manifest.records:
            key = f"{row['dataset_id']}/{row['split']}/x{row['scale']}"
            counts[key] = counts.get(key, 0) + 1
        result = dict(status="checked", sha256=manifest.sha256, counts=counts, records=manifest.records)
        write_json(args.output, result)
        result = {k: v for k, v in result.items() if k != "records"}
    elif args.command == "train":
        from .engine import Trainer
        trainer = Trainer(args.config, args.manifest, args.output, device=args.device,
                          data_root=args.data_root, resume=args.resume, allow_formal=args.allow_formal)
        result = trainer.run(stop_after=args.stop_after)
    elif args.command in ("evaluate", "benchmark", "diagnose"):
        from .engine import evaluation_model
        from .evaluation import evaluate, benchmark, diagnose_candidates
        model, ckpt = evaluation_model(args.checkpoint, args.device)
        manifest = load_manifest(args.manifest, data_root=args.data_root)
        records = [r for r in manifest.select(args.split, args.dataset)
                   if int(r["scale"]) == ckpt["config"]["model"]["scale"]]
        if not records:
            raise ValueError("no evaluation pairs at model scale")
        train_ids = {(r["dataset_id"], r["image_id"]) for r in ckpt["training_records"]}
        train_content = {r["hr_pixel_sha256"] for r in ckpt["training_records"]}
        if any((r["dataset_id"], r["image_id"]) in train_ids or r["hr_pixel_sha256"] in train_content for r in records):
            raise ValueError("evaluation manifest overlaps checkpoint training image identities/content")
        config = ckpt["config"]
        environment_snapshot = environment(args.device)
        identity = dict(run_id=config["run_id"], attempt_id=Path(args.checkpoint).parent.parent.name,
            protocol_version=config["protocol_version"], purpose=config["purpose"],
            model_variant=config["model"]["variant"], seed=config["seed"], scale=config["model"]["scale"],
            successful_update=ckpt["successful_updates"], checkpoint_sha256=sha256(args.checkpoint),
            checkpoint_file_bytes=Path(args.checkpoint).stat().st_size,
            config_sha256=ckpt["config_sha256"], data_manifest_sha256=manifest.sha256,
            dataset_manifest_sha256=manifest.sha256, model_configuration_sha256=object_hash(config["model"]),
            comparison_protocol_sha256=comparison_hash(config, ckpt["manifest_sha256"]),
            training_data_manifest_sha256=ckpt["manifest_sha256"], source_type="project_training",
            split=args.split, device=args.device, environment_sha256=object_hash(environment_snapshot))
        if args.command == "evaluate":
            result = evaluate(model, records, args.output, identity, args.device, save_images=args.save_images)
        elif args.command == "benchmark":
            result = benchmark(model, records, args.output, identity, args.device,
                               patch_size=args.patch_size, warmup=args.warmup,
                               iterations=args.iterations, repeats=args.repeats)
        else:
            result = diagnose_candidates(model, records, args.output, identity, args.device,
                                         patch_size=args.patch_size)
        write_json(Path(args.output) / "environment.json", environment_snapshot)
    else:
        from .summary import summarize
        result = summarize(args.runs, args.output)
    print(json.dumps(result, ensure_ascii=False, default=str, indent=2))
    if isinstance(result, dict) and (result.get("failed_count", 0) or result.get("status") == "incomplete"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
