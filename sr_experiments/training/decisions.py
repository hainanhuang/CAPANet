"""Evidence-backed configuration decisions; no implicit winner or FFN width.

Pilot/CPU artifacts may exercise the interface but cannot unlock formal runs.
Every decision records its input files and revalidates them when consumed.
"""
import copy
import csv
import json
import math
from pathlib import Path

import torch

from .common import environment, object_hash, sha256, state_hash, tensor_hash, write_json
from .config import resolve_config, comparison_hash
from .summary import _quality_file, _timing_tables


FFN_WIDTHS = (98, 100, 103, 104, 112)
ENVIRONMENT_FIELDS = ("gpu_name", "cuda_runtime", "torch", "platform", "threads", "precision",
                      "deterministic", "tf32_matmul", "tf32_cudnn")
SELECTION_RULE = "validation_y_psnr_desc_then_complete_wall_latency_asc_then_variant_asc"


def _read(path):
    return json.loads(Path(path).read_text())


def _source(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha256(path))


def _verify_sources(sources):
    if not isinstance(sources, list) or not sources:
        raise ValueError("decision needs source evidence files")
    for item in sources:
        if set(item) != {"path", "sha256"} or not Path(item["path"]).is_file():
            raise ValueError("decision source file missing")
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("decision source checksum changed: " + item["path"])


def _config_for(artifact):
    for root in Path(artifact).resolve().parents:
        path = root / "resolved_config.json"
        if path.is_file():
            return resolve_config(path), path, root
    raise ValueError("evaluation/benchmark needs its run resolved_config.json")


def _formal(config):
    return config["purpose"] == "formal" and config["train"]["total_updates"] == 250000


def _timing(path):
    """Recompute complete timings and common input/measurement conditions."""
    path = Path(path).resolve()
    report = _read(path)
    if report.get("status") != "complete" or report.get("failures") or not report.get("diagnostics_disabled"):
        raise ValueError("decision needs a complete benchmark without trace")
    tables = _timing_tables([path.parent])
    wall = [r for r in tables if r.get("scope") == "synchronized_model_wall"]
    if len(wall) != 1 or wall[0]["status"] != "complete":
        raise ValueError("decision benchmark needs one complete validation dataset")
    row = wall[0]
    if row["split"] != "val" or not math.isfinite(row["mean_ms"]) or row["mean_ms"] <= 0:
        raise ValueError("benchmark must contain positive validation wall times")
    raw_path = path.parent / "timing_raw.csv"
    with raw_path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    if any(r["status"] != "ok" or not math.isfinite(float(r["elapsed_ms"])) or float(r["elapsed_ms"]) <= 0 for r in raw):
        raise ValueError("invalid benchmark measurements")
    fields = ("device", "backend", "precision", "tf32", "cudnn_tf32", "batch", "input_height", "input_width",
              "warmup_count", "dataset_id", "split", "scale", "timing_panel_sha256")
    signature = {key: row[key] for key in fields}
    signature.update(iterations=report["iterations"], repeats=report["repeats"], timing_scopes=report["timing_scopes"])
    env_path = next((ancestor / "environment.json" for ancestor in (path.parent, *path.parents)
                     if (ancestor / "environment.json").is_file()), None)
    if env_path is None:
        raise ValueError("benchmark environment snapshot missing")
    env = _read(env_path)
    if report["identity"].get("environment_sha256") not in (object_hash(env), sha256(env_path)):
        raise ValueError("benchmark environment snapshot checksum differs")
    if str(env.get("device")) != row["device"] or env.get("precision") != row["precision"]:
        raise ValueError("benchmark environment disagrees with measurement identity")
    signature["environment"] = {key: env.get(key) for key in ENVIRONMENT_FIELDS}
    return report, row, signature, [_source(path), _source(raw_path), _source(env_path)]


def _formal_timing(signature):
    env = signature["environment"]
    return (signature["device"].startswith("cuda") and "3090" in str(env.get("gpu_name", ""))
        and signature["precision"] == "float32" and signature["batch"] == "1"
        and signature["input_height"] == signature["input_width"] == "128"
        and signature["warmup_count"] == "20" and signature["iterations"] == 100 and signature["repeats"] == 3
        and signature["tf32"] == signature["cudnn_tf32"] == "False"
        and env.get("tf32_matmul") is False and env.get("tf32_cudnn") is False
        and env.get("precision") == "float32" and bool(env.get("torch")) and bool(env.get("cuda_runtime")))


def _selection(evaluations, benchmarks):
    if len(evaluations) != 2 or len(benchmarks) != 2:
        raise ValueError("supply exactly one R1-B and one R1-C evaluation and benchmark")
    timing = {}
    sources = []
    for path in benchmarks:
        report, row, signature, inputs = _timing(path)
        variant = report["identity"]["model_variant"]
        if variant in timing:
            raise ValueError("duplicate benchmark variant")
        timing[variant] = (report, row, signature)
        sources += inputs
    candidates = []
    configs = {}
    for path in evaluations:
        path = Path(path).resolve()
        report = _read(path)
        rows = _quality_file(path)
        if len(rows) != 1 or rows[0]["status"] != "complete" or rows[0]["split"] != "val":
            raise ValueError("selection uses one complete validation dataset, never final tests")
        row = rows[0]
        variant = row["model_variant"]
        if variant not in ("R1-B", "R1-C") or variant in configs or variant not in timing:
            raise ValueError("selection requires distinct B/C with matching benchmarks")
        config, config_path, root = _config_for(path)
        if object_hash(config) != row["config_sha256"] or config["model"]["variant"] != variant:
            raise ValueError("evaluation config does not match run configuration")
        if int(row["successful_update"]) != config["train"]["total_updates"] or config["model"]["scale"] != 4:
            raise ValueError("select R1 only at the final x4 training budget")
        if _formal(config):
            from .experiments import validate_formal_config
            validate_formal_config(config)
        if _formal(config) and (row["dataset_id"] != "DIV2K" or row["expected_image_count"] != 100):
            raise ValueError("formal R1 selection requires all 100 DIV2K validation images")
        b_report, b_row, signature = timing[variant]
        for name in ("checkpoint_sha256", "config_sha256", "model_configuration_sha256", "seed", "successful_update",
                     "comparison_protocol_sha256", "protocol_version", "purpose", "dataset_manifest_sha256"):
            if str(b_report["identity"].get(name)) != str(report["identity"].get(name)):
                raise ValueError("quality/benchmark identity differs: " + name)
        if b_row["dataset_id"] != row["dataset_id"]:
            raise ValueError("quality/benchmark validation dataset differs")
        checkpoint = root / "checkpoints" / f"step_{config['train']['total_updates']:08d}.pt"
        if not checkpoint.is_file() or sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError("selection final checkpoint missing or checksum differs")
        from .engine import load_checkpoint
        checkpoint_data = load_checkpoint(checkpoint)
        if checkpoint_data["config"] != config or checkpoint_data["successful_updates"] != config["train"]["total_updates"]:
            raise ValueError("selection checkpoint configuration/update identity differs")
        configs[variant] = config
        sources += [_source(path), _source(path.parent / "per_image.csv"), _source(config_path), _source(checkpoint)]
        score = row["mean_psnr_db"]
        candidates.append(dict(variant=variant, mean_psnr_db="Infinity" if score == math.inf else score,
            mean_ssim=row["mean_ssim"], mean_wall_ms=b_row["mean_ms"], checkpoint_sha256=row["checkpoint_sha256"],
            panel_sha256=row["panel_sha256"], timing_signature=signature, seed=config["seed"],
            comparison_protocol_sha256=row["comparison_protocol_sha256"], protocol_version=config["protocol_version"],
            dataset_manifest_sha256=row["dataset_manifest_sha256"], scale=4, successful_update=row["successful_update"],
            source_sha256=checkpoint_data["source_sha256"], execution_signature=checkpoint_data["execution_signature"]))
    if set(configs) != {"R1-B", "R1-C"}:
        raise ValueError("missing B/C candidate")
    for field in ("panel_sha256", "timing_signature", "seed", "comparison_protocol_sha256", "protocol_version",
                  "dataset_manifest_sha256", "scale", "successful_update", "source_sha256", "execution_signature"):
        if not candidates[0][field] or candidates[0][field] != candidates[1][field]:
            raise ValueError("B/C selection comparison differs: " + field)
    a, b = configs["R1-B"], configs["R1-C"]
    if a["train"] != b["train"] or a["model"]["overrides"] != b["model"]["overrides"]:
        raise ValueError("B/C must share training and backbone configuration")
    candidates.sort(key=lambda c: (-float(c["mean_psnr_db"]), c["mean_wall_ms"], c["variant"]))
    winner = candidates[0]
    formal_ready = all(_formal(c) for c in configs.values())
    # Formal latency-based choices are tied to the declared CUDA panel.
    if formal_ready and not _formal_timing(winner["timing_signature"]):
        raise ValueError("formal selection needs RTX3090 FP32/TF32-off batch1 LR128 20/100/3 benchmark")
    return dict(schema="r1-selection-v1", status="complete", formal_ready=formal_ready,
        rule=SELECTION_RULE, selected_variant=winner["variant"], selected_checkpoint_sha256=winner["checkpoint_sha256"],
        source_config=configs[winner["variant"]], candidates=candidates,
        source_sha256=winner["source_sha256"], execution_signature=winner["execution_signature"],
        protocol_version=winner["protocol_version"], seed=winner["seed"], scale=4,
        comparison_protocol_sha256=winner["comparison_protocol_sha256"],
        evaluations=[str(Path(p).resolve()) for p in evaluations],
        benchmarks=[str(Path(p).resolve()) for p in benchmarks], sources=sources,
        note="Carrier selection is not a claim of Pareto dominance; retain both candidates and their costs.")


def select_r1(evaluations, benchmarks, output):
    result = _selection(evaluations, benchmarks)
    path = Path(output)
    if path.exists():
        raise FileExistsError("selection output exists")
    write_json(path, result)
    return result


def load_selection(path, require_formal=True):
    result = _read(path)
    if result.get("schema") != "r1-selection-v1" or result.get("status") != "complete":
        raise ValueError("invalid R1 selection record")
    _verify_sources(result.get("sources"))
    recomputed = _selection(result["evaluations"], result["benchmarks"])
    if result != recomputed:
        raise ValueError("selection decision disagrees with source evidence")
    if require_formal and not result["formal_ready"]:
        raise ValueError("pilot selection cannot unlock formal experiments")
    return result


def calibrate_ffn(selection, config, manifest, data_root, device, output,
                  patch_size=128, warmup=20, iterations=100, repeats=3):
    from .data import load_manifest, center_references
    from .engine import configure_runtime
    from .model import create_model, derived_seed, source_manifest
    from .evaluation import benchmark
    selected = load_selection(selection, require_formal=False)
    config = resolve_config(config)
    if config != selected["source_config"]:
        raise ValueError("calibration configuration must be the selected original R1 configuration")
    device = configure_runtime(config, device)
    environment_snapshot = environment(device)
    formal_ready = selected["formal_ready"]
    if formal_ready:
        if device.type != "cuda" or "3090" not in environment_snapshot.get("gpu_name", ""):
            raise ValueError("formal cost calibration requires the declared RTX 3090")
        if (patch_size, warmup, iterations, repeats) != (128, 20, 100, 3):
            raise ValueError("formal cost calibration uses LR128, warmup20, iterations100, repeats3")
    data = load_manifest(manifest, data_root=data_root, verify_hashes=True)
    base_variant = selected["selected_variant"]
    if comparison_hash(config, data.sha256) != selected["comparison_protocol_sha256"]:
        raise ValueError("calibration data/protocol differs from selected R1")
    train = [r for r in data.select("train") if int(r["scale"]) == 4]
    panel = sorted([r for r in data.select("val") if int(r["scale"]) == 4],
                   key=lambda r: (r["dataset_id"], r["image_id"]))[:8]
    if not train or not panel or (formal_ready and (len(panel) != 8 or any(r["dataset_id"] != "DIV2K" for r in panel))):
        raise ValueError("calibration needs training references and a fixed validation panel")
    root = Path(output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("calibration output must be empty")
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "environment.json", environment_snapshot)
    write_json(root / "data_manifest.json", dict(sha256=data.sha256, records=data.records))
    refs = center_references(train, config["train"]["bootstrap_count"], config["train"]["patch_size"], 4)
    reference_manifest = dict(purpose="training", data_manifest_sha256=data.sha256,
        selection="sorted training IDs; central LR crop; no augmentation", patch_size=config["train"]["patch_size"],
        requested_images=config["train"]["bootstrap_count"])
    sources = [_source(selection), _source(root / "environment.json"), _source(root / "data_manifest.json")]
    attempts = []
    common = copy.deepcopy(config["model"]["overrides"])
    base_ffn_dim = common.pop("ffn_dim", 96)
    trials = [("R2", None), ("Fuse", None)] + [("FFN", width) for width in FFN_WIDTHS]
    for variant, width in trials:
        trial = copy.deepcopy(config)
        label = variant if width is None else f"FFN-{width}"
        trial["run_id"] = "EX-C01-" + label
        overrides = dict(common)
        if variant == "FFN":
            overrides.update(base_ffn_dim=base_ffn_dim, delta_m=width-base_ffn_dim, ffn_dim=width)
        else:
            overrides.update(coarse_scale=2, coarse_dim=24)
            if "ffn_dim" in config["model"]["overrides"]:
                overrides["ffn_dim"] = base_ffn_dim
            overrides["gate_init" if variant == "R2" else "b_init"] = .1
        trial["model"].update(variant=variant, base_variant=base_variant, overrides=overrides)
        trial = resolve_config(trial)
        model = create_model(trial, device)
        current_sources = source_manifest(model)
        if current_sources != selected["source_sha256"]:
            raise ValueError("calibration model/pipeline source differs from selected R1; regenerate coherent experiment evidence")
        model.bootstrap_centers([(name, tensor.to(device)) for name, tensor in refs], source="train-reference",
            manifest=reference_manifest, seed=derived_seed(config["seed"], "bootstrap"))
        if any(s["retained"] for s in model.center_provenance["bootstrap"]["stages"]):
            raise ValueError("calibration retained temporary centers")
        state_sha = state_hash(model)
        trial_dir = root / label
        trial_dir.mkdir()
        write_json(trial_dir / "resolved_config.json", trial)
        state_path = trial_dir / "initialized_state.pt"
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "center_provenance": model.center_provenance}, state_path)
        bootstrap = dict(config_sha256=object_hash(trial), initialized_state_sha256=state_sha,
            initialized_state_file_sha256=sha256(state_path), centers_sha256=tensor_hash(model.centers),
            bootstrap=model.center_provenance, shared_init_mapping=model.shared_init_mapping,
            source_sha256=source_manifest(model))
        write_json(trial_dir / "bootstrap.json", bootstrap)
        identity = dict(run_id=trial["run_id"], attempt_id=root.name, protocol_version=config["protocol_version"],
            purpose=config["purpose"], model_variant=variant, seed=config["seed"], scale=4, successful_update=0,
            checkpoint_sha256=state_sha, checkpoint_hash_kind="initialized_state_digest_not_trained_checkpoint",
            config_sha256=object_hash(trial), model_configuration_sha256=object_hash(trial["model"]),
            dataset_manifest_sha256=data.sha256, comparison_protocol_sha256=selected["comparison_protocol_sha256"],
            source_type="initial_calibration", environment_sha256=object_hash(environment_snapshot), split="val")
        benchmark(model, panel, trial_dir / "benchmark", identity, device, patch_size=patch_size,
                  warmup=warmup, iterations=iterations, repeats=repeats)
        report, row, signature, evidence = _timing(trial_dir / "benchmark" / "benchmark.json")
        attempts.append(dict(variant=variant, ffn_dim=width, mean_wall_ms=row["mean_ms"],
            benchmark=str((trial_dir / "benchmark" / "benchmark.json").resolve()), timing_signature=signature,
            initialized_state_sha256=state_sha, centers_sha256=bootstrap["centers_sha256"]))
        sources += evidence + [_source(trial_dir / "resolved_config.json"), _source(trial_dir / "bootstrap.json"), _source(state_path)]
        del model
    if any(a["timing_signature"] != attempts[0]["timing_signature"] for a in attempts):
        raise ValueError("calibration timing panels or measurement conditions differ")
    target = attempts[0]["mean_wall_ms"]
    chosen = min((a for a in attempts if a["variant"] == "FFN"), key=lambda a: (abs(a["mean_wall_ms"]-target)/target, a["ffn_dim"]))
    result = dict(schema="ffn-calibration-v1", status="complete", formal_ready=formal_ready,
        selection=str(Path(selection).resolve()), selection_sha256=sha256(selection), base_variant=base_variant,
        ffn_dim=chosen["ffn_dim"], source_config=config, attempts=attempts, sources=sources,
        relative_latency_distance=abs(chosen["mean_wall_ms"]-target)/target,
        rule="minimum_absolute_relative_distance_to_R2_wall_latency_then_smaller_width",
        note="Untrained models, training-only center bootstrap; retest actual costs after training. CPU/pilot is not RTX3090 matching evidence.")
    write_json(root / "calibration.json", result)
    return result


def load_calibration(path, selection=None, require_formal=True):
    result = _read(path)
    if result.get("schema") != "ffn-calibration-v1" or result.get("status") != "complete":
        raise ValueError("invalid FFN calibration record")
    _verify_sources(result.get("sources"))
    selection_path = Path(selection or result["selection"])
    if sha256(selection_path) != result["selection_sha256"]:
        raise ValueError("calibration selection checksum differs")
    selected = load_selection(selection_path, require_formal=require_formal)
    if result["source_config"] != selected["source_config"] or result["base_variant"] != selected["selected_variant"]:
        raise ValueError("calibration base configuration differs from selection")
    sources = {item["path"]: item["sha256"] for item in result["sources"]}
    attempts = result["attempts"]
    if [(a["variant"], a["ffn_dim"]) for a in attempts] != [("R2", None), ("Fuse", None)] + [("FFN", w) for w in FFN_WIDTHS]:
        raise ValueError("calibration candidate widths are incomplete")
    for attempt in attempts:
        report, row, signature, evidence = _timing(attempt["benchmark"])
        trial_root = Path(attempt["benchmark"]).parent.parent
        config_path, bootstrap_path, state_path = (trial_root / name for name in
                                                  ("resolved_config.json", "bootstrap.json", "initialized_state.pt"))
        for item in evidence + [_source(config_path), _source(bootstrap_path), _source(state_path)]:
            if sources.get(item["path"]) != item["sha256"]:
                raise ValueError("calibration required source not checksum-bound")
        trial, bootstrap = resolve_config(config_path), _read(bootstrap_path)
        identity = report["identity"]
        if bootstrap["source_sha256"] != selected["source_sha256"]:
            raise ValueError("calibration source version differs from selected R1")
        if trial["train"] != selected["source_config"]["train"] or trial["seed"] != selected["seed"]:
            raise ValueError("calibration training protocol/seed differs")
        if (trial["model"]["variant"] != attempt["variant"] or trial["model"]["base_variant"] != result["base_variant"]
                or trial["model"]["scale"] != 4 or trial["model"]["factory"] != selected["source_config"]["model"]["factory"]):
            raise ValueError("calibration model family/base differs")
        if attempt["variant"] == "FFN" and trial["model"]["overrides"].get("ffn_dim") != attempt["ffn_dim"]:
            raise ValueError("calibration actual FFN width differs")
        if (identity["model_variant"] != attempt["variant"] or identity["config_sha256"] != object_hash(trial)
                or identity["model_configuration_sha256"] != object_hash(trial["model"])
                or bootstrap["config_sha256"] != object_hash(trial)):
            raise ValueError("calibration timing/config identity differs")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        digest = object_hash({name: tensor_hash(value) for name, value in state["state_dict"].items()})
        if (digest != attempt["initialized_state_sha256"] or digest != bootstrap["initialized_state_sha256"]
                or digest != identity["checkpoint_sha256"] or sha256(state_path) != bootstrap["initialized_state_file_sha256"]
                or tensor_hash(state["state_dict"]["centers"]) != attempt["centers_sha256"]
                or attempt["centers_sha256"] != bootstrap["centers_sha256"]
                or state["center_provenance"] != bootstrap["bootstrap"]
                or state["center_provenance"].get("source") != "train-reference"):
            raise ValueError("calibration initialized weights/centers provenance differs")
        if row["mean_ms"] != attempt["mean_wall_ms"] or signature != attempt["timing_signature"]:
            raise ValueError("calibration summary differs from raw timings")
        if signature != attempts[0]["timing_signature"]:
            raise ValueError("calibration conditions differ")
        if report["identity"]["source_type"] != "initial_calibration" or report["identity"]["successful_update"] != 0:
            raise ValueError("calibration must use initialized models, not trained checkpoints")
    target = attempts[0]["mean_wall_ms"]
    chosen = min(attempts[2:], key=lambda a: (abs(a["mean_wall_ms"]-target)/target, a["ffn_dim"]))
    if result["ffn_dim"] != chosen["ffn_dim"] or result["relative_latency_distance"] != abs(chosen["mean_wall_ms"]-target)/target:
        raise ValueError("calibration selected width disagrees with measurements")
    formal_ready = selected["formal_ready"] and _formal_timing(attempts[0]["timing_signature"])
    if result["formal_ready"] != formal_ready or (require_formal and not formal_ready):
        raise ValueError("pilot/CPU calibration cannot unlock formal experiments")
    return result
