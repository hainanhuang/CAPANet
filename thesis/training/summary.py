"""Recompute experiment tables from raw records, preserving comparison strata."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

import numpy as np

from .evaluation import IDENTITY_FIELDS, _csv, _json
from .metrics import METRICS_PROTOCOL, METRICS_SPEC


STRATA = ["protocol_version", "comparison_protocol_sha256", "dataset_manifest_sha256", "evaluation_protocol",
          "source_type", "purpose", "dataset_id", "split", "scale", "successful_update", "panel_sha256", "inference_mode"]
RUN_FIELDS = IDENTITY_FIELDS + ["dataset_id", "split", "scale", "panel_sha256", "inference_mode",
             "expected_image_count", "evaluated_count", "failed_count", "mean_psnr_db", "mean_ssim", "status", "source_file"]


def _number(value, allow_inf=False):
    if value is None or str(value) == "":
        raise ValueError("missing required metric")
    number = float(value)
    if math.isnan(number) or number == -math.inf or (math.isinf(number) and not allow_inf):
        raise ValueError("invalid metric: " + str(value))
    return number


def _key(row, names):
    return tuple(str(row.get(name, "")) for name in names)


def _image_key(row):
    return (str(row["dataset_id"]), str(row["split"]), int(row["scale"]), str(row["image_id"]))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _mean(values):
    return sum(values)/len(values) if values else None


def _std(values):
    if len(values) < 2 or any(not math.isfinite(v) for v in values):
        return None
    return statistics.stdev(values)


def _quality_file(path):
    manifest = json.loads(path.read_text())
    identity = manifest["identity"]
    if manifest["metrics_protocol"] != METRICS_SPEC:
        raise ValueError("unknown metric protocol: " + str(path))
    raw_path = path.parent / "per_image.csv"
    with raw_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = [_image_key(r) for r in manifest["expected_images"]]
    actual = [_image_key(r) for r in rows]
    if not expected or len(set(expected)) != len(expected) or len(set(actual)) != len(actual):
        raise ValueError("empty or duplicate evaluation image identity: " + str(raw_path))
    if set(expected) != set(actual) or len(expected) != manifest["expected_image_count"]:
        raise ValueError("per-image records missing or extra against evaluation manifest: " + str(raw_path))
    for row in rows:
        for name in IDENTITY_FIELDS:
            wanted = identity.get(name)
            if str(row.get(name, "")) != ("" if wanted is None else str(wanted)):
                raise ValueError(f"row identity mismatch for {name}: {raw_path}")
        if row["status"] == "ok":
            psnr, ssim = _number(row["psnr_db"], True), _number(row["ssim"])
            if math.isinf(psnr) and str(row.get("perfect_reconstruction", "")).lower() != "true":
                raise ValueError("infinite PSNR requires perfect_reconstruction flag")
            if not -1.000001 <= ssim <= 1.000001:
                raise ValueError("SSIM outside valid range")
        elif row["status"] not in ("failed", "invalidated"):
            raise ValueError("unknown image result status")
    good_count = sum(row["status"] == "ok" for row in rows)
    expected_status = "complete" if good_count == len(rows) else "incomplete"
    if (manifest["evaluated_count"] != good_count or manifest["failed_count"] != len(rows)-good_count
            or manifest["status"] != expected_status):
        raise ValueError("evaluation manifest status/counts disagree with raw records")
    if not manifest.get("state_isolation_verified", False) and good_count:
        raise ValueError("unverified model-state isolation cannot support valid quality rows")
    results = []
    for dataset, split, scale in sorted({k[:3] for k in expected}):
        selected = [r for r in rows if _image_key(r)[:3] == (dataset, split, scale)]
        modes = {r["inference_mode"] for r in selected if r["status"] == "ok"}
        if len(modes) > 1:
            raise ValueError("mixed inference modes in one dataset evaluation")
        panel = sorted((r["image_id"], r.get("lr_sha256"), r.get("hr_sha256")) for r in selected)
        good = [r for r in selected if r["status"] == "ok"]
        row = {k: identity.get(k) for k in IDENTITY_FIELDS}
        row.update(dataset_id=dataset, split=split, scale=scale, panel_sha256=_digest(panel),
                   inference_mode=next(iter(modes), "whole"), expected_image_count=len(selected), evaluated_count=len(good),
                   failed_count=len(selected)-len(good), mean_psnr_db=_mean([_number(r["psnr_db"], True) for r in good]),
                   mean_ssim=_mean([_number(r["ssim"]) for r in good]), status="complete" if len(good)==len(selected) else "incomplete",
                   source_file=str(raw_path.resolve()))
        results.append(row)
    return results


def summarize(run_dirs, output_dir):
    """Summarize selected run directories. Distinct checkpoints at same seed/step fail.

    All report metrics are recomputed from per_image.csv, never trusted from the
    convenience quality_summary.csv. Missing rows are errors, failed rows remain
    incomplete. Across-model pairing requires a nonempty shared protocol hash.
    """
    roots = [Path(root).resolve() for root in run_dirs]
    if not roots or len(set(roots)) != len(roots) or any(not root.is_dir() for root in roots):
        raise ValueError("provide unique existing run directories")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError("summary output must be empty")
    manifests = sorted({path for root in roots for path in root.rglob("evaluation.json")})
    if not manifests:
        raise ValueError("no evaluation.json/per_image.csv records found")
    quality_rows, fingerprints, duplicates = [], {}, []
    for path in manifests:
        for row in _quality_file(path):
            # Re-evaluations/copies of identical checkpoint and same panel are one result.
            fingerprint = _key(row, ["checkpoint_sha256", "run_id", "attempt_id", "model_variant", "seed"] + STRATA)
            comparable = {k: v for k, v in row.items() if k != "source_file"}
            if fingerprint in fingerprints:
                if fingerprints[fingerprint] != comparable:
                    raise ValueError("conflicting duplicate checkpoint evaluation: " + str(path))
                duplicates.append(str(path))
                continue
            fingerprints[fingerprint] = comparable
            quality_rows.append(row)
    # Never count retries/different checkpoints as extra random seeds.
    seed_seen = {}
    for row in quality_rows:
        key = _key(row, STRATA + ["model_variant", "model_configuration_sha256", "seed"])
        if key in seed_seen:
            raise ValueError("multiple run attempts/checkpoints for same model, seed and comparison step; select one explicitly")
        seed_seen[key] = row
    _csv(output_dir / "quality_by_run.csv", RUN_FIELDS, quality_rows)
    groups = {}
    for row in quality_rows:
        if row["status"] == "complete":
            groups.setdefault(_key(row, STRATA + ["model_variant", "model_configuration_sha256"]), []).append(row)
    seed_rows = []
    for key, group in sorted(groups.items()):
        row = {name: value for name, value in zip(STRATA + ["model_variant", "model_configuration_sha256"], key)}
        values, ssims = [r["mean_psnr_db"] for r in group], [r["mean_ssim"] for r in group]
        row.update(seed_count=len(group), seeds=";".join(str(r["seed"]) for r in sorted(group, key=lambda r: str(r["seed"]))),
                   mean_psnr_db=_mean(values), std_psnr_db=_std(values), mean_ssim=_mean(ssims), std_ssim=_std(ssims),
                   statistic_note="sample std ddof=1; no significance claim" if len(group)>1 else "single seed; std unavailable")
        if any(math.isinf(v) for v in values):
            row["statistic_note"] += "; perfect score Infinity retained, PSNR std undefined"
        seed_rows.append(row)
    _csv(output_dir / "quality_by_seed.csv", STRATA + ["model_variant", "model_configuration_sha256", "seed_count", "seeds", "mean_psnr_db", "std_psnr_db", "mean_ssim", "std_ssim", "statistic_note"], seed_rows)
    paired = []
    strata = {}
    for row in quality_rows:
        if row["status"] == "complete" and row.get("comparison_protocol_sha256"):
            label = (row["model_variant"], str(row.get("model_configuration_sha256", "")))
            strata.setdefault(_key(row, STRATA), {}).setdefault(label, {})[str(row["seed"])] = row
    for stratum, models in sorted(strata.items()):
        for left, right in itertools.combinations(sorted(models), 2):
            for seed in sorted(set(models[left]) & set(models[right])):
                a, b = models[left][seed], models[right][seed]
                delta = b["mean_psnr_db"]-a["mean_psnr_db"]
                paired.append(dict(zip(STRATA, stratum), model_a=left[0], model_b=right[0],
                    model_configuration_a=left[1], model_configuration_b=right[1], seed=seed,
                    psnr_b_minus_a=delta if math.isfinite(delta) else None,
                    ssim_b_minus_a=b["mean_ssim"]-a["mean_ssim"],
                    reason=None if math.isfinite(delta) else "nonfinite difference of perfect PSNR; raw values retained",
                    checkpoint_a=a["checkpoint_sha256"], checkpoint_b=b["checkpoint_sha256"]))
    _csv(output_dir / "paired_differences.csv", STRATA+["model_a", "model_b", "model_configuration_a", "model_configuration_b", "seed", "psnr_b_minus_a", "ssim_b_minus_a", "reason", "checkpoint_a", "checkpoint_b"], paired)
    curves, curve_seen = [], {}
    for path in sorted({path for root in roots for path in root.rglob("train_steps.jsonl")}):
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            key = (str(raw.get("run_id", path.parent)), str(raw.get("attempt_id", path.parent)), raw.get("attempted_step", raw.get("attempted_update")))
            if key[-1] is None:
                raise ValueError(f"missing attempted step identity: {path}:{line_number}")
            if key in curve_seen:
                if curve_seen[key] != raw:
                    raise ValueError("conflicting duplicate training step")
                continue
            curve_seen[key] = raw
            curves.append({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in raw.items()})
    curve_fields = sorted({key for row in curves for key in row}) or ["run_id", "attempted_step", "successful_update", "loss"]
    _csv(output_dir / "training_curves.csv", curve_fields, curves)
    timings = _timing_tables(roots)
    timing_fields = sorted({key for row in timings for key in row}) or ["status", "reason"]
    _csv(output_dir / "timing_by_run.csv", timing_fields, timings)
    report = dict(status="complete", source_evaluations=len(manifests), result_rows=len(quality_rows),
        complete_result_rows=sum(r["status"] == "complete" for r in quality_rows),
        incomplete_result_rows=sum(r["status"] != "complete" for r in quality_rows),
        duplicate_copies_ignored=len(duplicates), seed_groups=len(seed_rows), paired_rows=len(paired),
        training_rows=len(curves), timing_groups=len(timings), comparison_fields=STRATA,
        notes=["Incomplete evaluations retained by run but excluded from repeated-seed statistics.",
               "Different protocol/data/panels/steps/precision timing conditions are never pooled.",
               "No model superiority, convergence or statistical significance is inferred."])
    _json(output_dir / "summary.json", report)
    (output_dir / "README.md").write_text(
        "# Experiment result aggregation\n\n"
        f"Recomputed {len(quality_rows)} dataset results from {len(manifests)} evaluation manifests. "
        f"{report['incomplete_result_rows']} incomplete results remain visible and are excluded from seed statistics.\n\n"
        "- `quality_by_run.csv`: every selected checkpoint, dataset and seed.\n"
        "- `quality_by_seed.csv`: condition-matched means/sample standard deviations.\n"
        "- `paired_differences.csv`: model B minus model A for shared seeds and protocols.\n"
        "- `training_curves.csv`: raw attempted/successful-step records.\n"
        "- `timing_by_run.csv`: recomputed raw timing statistics, separately stratified.\n\n"
        "These files provide analysis inputs; they do not assert method superiority or convergence.\n")
    return report


def _timing_tables(roots):
    rows, seen, failed = [], {}, []
    fields = ["run_id", "attempt_id", "checkpoint_sha256", "protocol_version", "comparison_protocol_sha256",
              "model_variant", "seed", "purpose", "device", "environment_sha256", "backend", "precision", "tf32", "cudnn_tf32",
              "batch", "input_height", "input_width", "warmup_count", "timing_panel_sha256", "dataset_id", "split", "scale", "scope"]
    for path in sorted({path for root in roots for path in root.rglob("timing_raw.csv")}):
        manifest_path = path.parent / "benchmark.json"
        if not manifest_path.exists():
            raise ValueError("timing records require benchmark.json: " + str(path))
        manifest = json.loads(manifest_path.read_text())
        with path.open(newline="", encoding="utf-8") as stream:
            raw = list(csv.DictReader(stream))
        if not raw:
            raise ValueError("empty timing records")
        panel_signature = _digest(sorted({(_image_key(r), r.get("input_sha256", ""),
                                          r.get("crop_top", ""), r.get("crop_left", "")) for r in raw}))
        # A complete benchmark must have all declared image/window/iteration/scope rows.
        expected_panel = {_image_key(r) for r in manifest["expected_panel"]}
        counts = {}
        for row in raw:
            for name in IDENTITY_FIELDS:
                expected_identity = manifest["identity"].get(name)
                if row.get(name, "") != ("" if expected_identity is None else str(expected_identity)):
                    raise ValueError("benchmark row/manifest identity mismatch: " + name)
            row["timing_panel_sha256"] = panel_signature
            if _image_key(row) not in expected_panel:
                raise ValueError("unexpected image in benchmark raw records")
            if row["status"] == "ok":
                coordinate = (_image_key(row), int(row["window"]), int(row["iteration"]), row["scope"])
                if coordinate in counts:
                    raise ValueError("duplicate measurement inside benchmark artifact")
                counts[coordinate] = row
        if manifest["status"] == "complete":
            expected_coordinates = set(itertools.product(expected_panel, range(manifest["repeats"]),
                                                        range(manifest["iterations"]), manifest["timing_scopes"]))
            if set(counts) != expected_coordinates or any(r["status"] != "ok" for r in raw):
                raise ValueError("incomplete raw timings for declared complete benchmark")
        for row in raw:
            if row["status"] == "ok":
                _number(row["elapsed_ms"])
                key = _key(row, fields + ["image_id", "input_sha256", "window", "iteration"])
                if key in seen:
                    if seen[key] != row:
                        raise ValueError("conflicting duplicate timing measurement")
                    continue
                seen[key] = dict(row)
                row["benchmark_status"] = manifest["status"]
                rows.append(row)
            else:
                failed.append(dict(row, source_file=str(path), benchmark_status=manifest["status"]))
    groups = {}
    for row in rows:
        groups.setdefault(_key(row, fields), []).append(row)
    result = []
    for key, group in groups.items():
        values = [_number(row["elapsed_ms"]) for row in group]
        row = dict(zip(fields, key))
        row.update(sample_count=len(values), image_count=len({r["image_id"] for r in group}),
                   input_panel_sha256=_digest(sorted({(r["image_id"], r["input_sha256"]) for r in group})),
                   mean_ms=float(np.mean(values)), p50_ms=float(np.percentile(values, 50)),
                   p95_ms=float(np.percentile(values, 95)),
                   status="complete" if all(r["benchmark_status"] == "complete" for r in group) else "incomplete")
        result.append(row)
    for row in failed:
        record = {name: row.get(name) for name in fields}
        record.update(status="failed", reason=row.get("reason"), image_id=row.get("image_id"),
                      sample_count=0, image_count=0, mean_ms=None, p50_ms=None, p95_ms=None,
                      source_file=row["source_file"])
        result.append(record)
    return result
