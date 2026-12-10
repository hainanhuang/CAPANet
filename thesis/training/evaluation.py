"""Frozen whole-image quality evaluation, separate timing and diagnostics."""
import copy
import csv
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from .data import load_pair
from .metrics import METRICS_PROTOCOL, METRICS_SPEC, quality, rgb_uint8


IDENTITY_FIELDS = ["run_id", "attempt_id", "protocol_version", "comparison_protocol_sha256",
                   "config_sha256", "model_configuration_sha256", "dataset_manifest_sha256", "model_variant", "seed",
                   "successful_update", "checkpoint_sha256", "source_type", "purpose", "evaluation_protocol"]
IMAGE_FIELDS = IDENTITY_FIELDS + ["dataset_id", "split", "scale", "image_id", "lr_sha256", "hr_sha256",
    "sr_sha256", "sr_image_path", "inference_mode", "quantization", "color_space", "shave",
    "psnr_db", "ssim", "perfect_reconstruction", "status", "reason"]


def _safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        if value == math.inf:
            return "Infinity"
        raise ValueError("NaN/-Infinity cannot be serialized as a metric")
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _json(path, value):
    path.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: _safe(row.get(key)) for key in fields} for row in rows)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_state(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.detach().cpu().contiguous()
        digest.update((name + str(array.dtype) + str(tuple(array.shape))).encode())
        digest.update(array.reshape(-1).view(torch.uint8).numpy().tobytes())
    digest.update(json.dumps(_safe(getattr(model, "center_provenance", None)), sort_keys=True).encode())
    return digest.hexdigest()


class FrozenModel:
    """Check evaluation isolation and restore exact per-module training flags."""
    def __init__(self, model):
        self.model = model

    def __enter__(self):
        if getattr(self.model, "_pending", None) is not None:
            raise RuntimeError("evaluation requires a completed center transaction")
        self.modes = [(module, module.training) for module in self.model.modules()]
        self.before = _hash_state(self.model)
        # Keep isolation snapshot off accelerator so it cannot inflate forward peak memory.
        self.state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.provenance = copy.deepcopy(getattr(self.model, "center_provenance", None))
        self.model.eval()
        return self.model

    def __exit__(self, exc_type, exc, traceback):
        changed = _hash_state(self.model) != self.before or getattr(self.model, "_pending", None) is not None
        if changed:
            self.model.load_state_dict(self.state)
            if hasattr(self.model, "center_provenance"):
                self.model.center_provenance = self.provenance
            if getattr(self.model, "_pending", None) is not None and hasattr(self.model, "abort_update"):
                self.model.abort_update()
        for module, mode in self.modes:
            module.training = mode
        if changed:
            raise RuntimeError("evaluation mutated model/center state; state restored") from exc


def _identity(identity):
    result = dict(identity)
    for key in ("run_id", "attempt_id", "protocol_version", "model_variant", "seed", "checkpoint_sha256"):
        if key not in result or result[key] is None or str(result[key]) == "":
            raise ValueError("missing evaluation identity: " + key)
    if result.get("evaluation_protocol", METRICS_PROTOCOL) != METRICS_PROTOCOL:
        raise ValueError("unsupported evaluation protocol")
    result["evaluation_protocol"] = METRICS_PROTOCOL
    result.setdefault("source_type", "project_training")
    return result


def _records(records):
    records = list(records)
    if not records:
        raise ValueError("empty evaluation panel")
    keys = [(r["dataset_id"], r["split"], int(r["scale"]), r["image_id"]) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate evaluation image identity")
    return records


def _output(output_dir, required_filename):
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    if (path / required_filename).exists():
        raise FileExistsError("refusing to overwrite evaluation artifacts: " + str(path))
    return path


def _forward(model, image):
    result = model(image)
    if not isinstance(result, torch.Tensor) or result.ndim != 4 or result.shape[0] != 1:
        raise ValueError("model must return single-image NCHW tensor")
    if not bool(torch.isfinite(result).all()):
        raise ValueError("non-finite model output")
    return result


def evaluate(model, records, output_dir, identity, device, save_images=False):
    records, identity = _records(records), _identity(identity)
    if "scale" in identity and any(int(r["scale"]) != int(identity["scale"]) for r in records):
        raise ValueError("evaluation records do not match checkpoint scale")
    output_dir = _output(output_dir, "per_image.csv")
    rows, failures = [], []
    expected = [{k: r[k] for k in ("dataset_id", "split", "scale", "image_id")} for r in records]
    try:
        with FrozenModel(model), torch.no_grad():
            for index, record in enumerate(records):
                row = {key: identity.get(key) for key in IDENTITY_FIELDS}
                row.update({key: record[key] for key in ("dataset_id", "split", "scale", "image_id")})
                row.update(inference_mode="whole", quantization=METRICS_SPEC["quantization"], color_space="Y",
                           shave=int(record["scale"]), status="failed", reason=None)
                try:
                    lr, hr = load_pair(record)
                    row["lr_sha256"] = record.get("lr_sha256") or _sha(record["lr_path"])
                    row["hr_sha256"] = record.get("hr_sha256") or _sha(record["hr_path"])
                    sr = _forward(model, lr.unsqueeze(0).to(device))[0]
                    row.update(quality(sr, hr, int(record["scale"])))
                    pixels = rgb_uint8(sr)
                    row["sr_sha256"] = hashlib.sha256(pixels.tobytes()).hexdigest()
                    if save_images:
                        image_dir = output_dir / "images"
                        image_dir.mkdir(exist_ok=True)
                        # Image IDs are arbitrary user strings, never filesystem paths.
                        filename = f"{index:06d}_{hashlib.sha256(str(record['image_id']).encode()).hexdigest()[:12]}.png"
                        image_path = image_dir / filename
                        Image.fromarray(pixels).save(image_path)
                        row["sr_image_path"] = str(image_path.resolve())
                    row["status"] = "ok"
                except (OSError, ValueError, RuntimeError, TypeError) as error:
                    row["reason"] = f"{type(error).__name__}: {error}"
                    failures.append(dict(image_id=record["image_id"], dataset_id=record["dataset_id"], reason=row["reason"]))
                rows.append(row)
    except RuntimeError as error:
        failures.append(dict(reason=str(error), scope="model_state_isolation"))
        for row in rows:
            row.update(status="invalidated", reason=str(error))
        # Preserve records that were not reached after a state/transaction error.
        seen = {(r["dataset_id"], r["split"], int(r["scale"]), r["image_id"]) for r in rows}
        for r in records:
            if (r["dataset_id"], r["split"], int(r["scale"]), r["image_id"]) not in seen:
                row = {key: identity.get(key) for key in IDENTITY_FIELDS}
                row.update({key: r[key] for key in ("dataset_id", "split", "scale", "image_id")})
                row.update(status="invalidated", reason=str(error))
                rows.append(row)
    summaries = []
    groups = sorted({(r["dataset_id"], r["split"], int(r["scale"])) for r in rows})
    for dataset, split, scale in groups:
        selected = [r for r in rows if (r["dataset_id"], r["split"], int(r["scale"])) == (dataset, split, scale)]
        good = [r for r in selected if r["status"] == "ok"]
        summaries.append(dict(dataset_id=dataset, split=split, scale=scale, expected_image_count=len(selected),
            evaluated_count=len(good), failed_count=len(selected)-len(good),
            mean_psnr_db=float(np.mean([r["psnr_db"] for r in good])) if good else None,
            mean_ssim=float(np.mean([r["ssim"] for r in good])) if good else None,
            status="complete" if len(good) == len(selected) else "incomplete"))
    report = dict(identity=identity, metrics_protocol=METRICS_SPEC, expected_images=expected,
                  expected_image_count=len(records), evaluated_count=sum(r["status"] == "ok" for r in rows),
                  failed_count=sum(r["status"] != "ok" for r in rows), datasets=summaries,
                  status="complete" if all(r["status"] == "ok" for r in rows) else "incomplete",
                  sr_hash_encoding="SHA256 over HWC uint8 RGB pixel bytes; not PNG container bytes",
                  state_isolation_verified=not any(r.get("scope") == "model_state_isolation" for r in failures))
    _csv(output_dir / "per_image.csv", IMAGE_FIELDS, rows)
    _csv(output_dir / "quality_summary.csv", list(summaries[0]), summaries)
    with (output_dir / "failures.jsonl").open("w") as stream:
        for row in failures:
            stream.write(json.dumps(_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
    _json(output_dir / "evaluation.json", report)
    return _safe(report)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device):
    if torch.device(device).type == "cuda":
        return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return dict(peak_allocated_bytes=None, peak_reserved_bytes=None)


def _complexity(model, image):
    counts, handles = {}, []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            def hook(layer, inputs, output, name=name):
                if isinstance(layer, torch.nn.Conv2d):
                    operations = output.numel() * (layer.in_channels // layer.groups) * math.prod(layer.kernel_size)
                else:
                    operations = output.numel() * layer.in_features
                counts[name] = counts.get(name, 0) + int(operations)
            handles.append(module.register_forward_hook(hook))
    try:
        _forward(model, image)
    finally:
        for handle in handles:
            handle.remove()
    result = dict(known_conv_linear_macs=sum(counts.values()), per_module_macs=counts,
                  attention_effective_qk_av_macs=None, attention_padded_qk_av_macs=None,
                  routing_direction_center_macs=None, conv_linear_plus_effective_attention_macs=None,
                  conv_linear_plus_padded_attention_macs=None,
                  conv_linear_effective_attention_routing_macs=None,
                  conv_linear_padded_attention_routing_macs=None,
                  attention_scope="two matmuls QK and AV: 2*feature_dim per query-key pair",
                  routing_scope="one direction@centers per stage: batch*N*P*feature_dim",
                  full_model_macs_available=False,
                  scope="declared MAC components; excludes non-MAC execution costs",
                  excluded_operations=["sorting", "top-k", "gather/padding movement", "normalization",
                                       "activation", "softmax", "elementwise", "data transfer"],
                  diagnostic_reason=None)
    signature = inspect.signature(model.forward)
    if "diagnostics" not in signature.parameters or not hasattr(model, "config") or not hasattr(model, "centers"):
        result["diagnostic_reason"] = "model does not expose R1 candidate/route diagnostics"
        return result
    try:
        _, trace = model(image, diagnostics=True)
        dim = int(model.config.dim)
        effective_pairs = padded_pairs = routing = 0
        layers = []
        for stage, matrices in enumerate(trace["layer_candidates"]):
            route = trace["routes"][stage]
            b, n = route.assignment.shape
            p = model.centers.shape[1]
            routing += b*n*p*dim
            for layer, candidates in enumerate(matrices):
                effective, padded = int((candidates >= 0).sum()), candidates.numel()
                effective_pairs += effective
                padded_pairs += padded
                layers.append(dict(stage=stage, layer=layer, effective_pairs=effective, padded_slots=padded,
                                   qk_av_effective_macs=2*dim*effective, qk_av_padded_macs=2*dim*padded))
        efficient, padded = 2*dim*effective_pairs, 2*dim*padded_pairs
        result.update(attention_effective_qk_av_macs=efficient, attention_padded_qk_av_macs=padded,
            routing_direction_center_macs=routing, effective_query_key_pairs=effective_pairs,
            padded_query_key_slots=padded_pairs, per_layer_attention=layers,
            conv_linear_plus_effective_attention_macs=sum(counts.values())+efficient,
            conv_linear_plus_padded_attention_macs=sum(counts.values())+padded,
            conv_linear_effective_attention_routing_macs=sum(counts.values())+efficient+routing,
            conv_linear_padded_attention_routing_macs=sum(counts.values())+padded+routing)
    except (TypeError, ValueError, RuntimeError, KeyError, AttributeError) as error:
        result["diagnostic_reason"] = f"candidate diagnostics unavailable: {type(error).__name__}: {error}"
    return result


def benchmark(model, records, output_dir, identity, device, patch_size=128, warmup=20, iterations=100, repeats=3):
    records, identity = _records(records), _identity(identity)
    if "scale" in identity and any(int(r["scale"]) != int(identity["scale"]) for r in records):
        raise ValueError("benchmark records do not match checkpoint scale")
    if any(type(v) is not int or v < 1 for v in (patch_size, iterations, repeats)) or type(warmup) is not int or warmup < 0:
        raise ValueError("invalid benchmark counts/patch size")
    output_dir = _output(output_dir, "timing_raw.csv")
    raw, complexities, failures = [], [], []
    device = torch.device(device)
    base = {k: identity.get(k) for k in IDENTITY_FIELDS}
    base.update(device=str(device), environment_sha256=identity.get("environment_sha256"),
                backend="pytorch", precision="float32", tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
                batch=1, input_height=patch_size, input_width=patch_size, warmup_count=warmup,
                temperature=None, clock=None)
    try:
        with FrozenModel(model), torch.no_grad():
            for record in records:
                content = dict(dataset_id=record["dataset_id"], split=record["split"], image_id=record["image_id"],
                               scale=int(record["scale"]))
                try:
                    lr, _ = load_pair(record)
                    height, width = lr.shape[-2:]
                    if min(height, width) < patch_size:
                        raise ValueError("input too small for fixed benchmark crop; resizing is forbidden")
                    top, left = (height-patch_size)//2, (width-patch_size)//2
                    x = lr[:, top:top+patch_size, left:left+patch_size].unsqueeze(0).to(device)
                    content.update(crop_top=top, crop_left=left,
                                   input_sha256=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest())
                    if any(p.dtype != torch.float32 for p in model.parameters()):
                        raise ValueError("benchmark implementation currently requires FP32 model")
                    for window in range(repeats):
                        for _ in range(warmup):
                            _forward(model, x)
                        _sync(device)
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)
                        for iteration in range(iterations):
                            _sync(device)
                            start_event = end_event = None
                            if device.type == "cuda":
                                start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            start = time.perf_counter()
                            if start_event is not None:
                                start_event.record(torch.cuda.current_stream(device))
                            # Ordinary model call: no trace, logging, state hashing or CPU finite checks in timer.
                            output = model(x)
                            if end_event is not None:
                                end_event.record(torch.cuda.current_stream(device))
                            _sync(device)
                            elapsed = (time.perf_counter()-start)*1000
                            if not isinstance(output, torch.Tensor) or not bool(torch.isfinite(output).all()):
                                raise ValueError("invalid/nonfinite benchmark output")
                            row = dict(base, **content, window=window, iteration=iteration, scope="synchronized_model_wall",
                                       elapsed_ms=elapsed, status="ok", reason=None, **_memory(device))
                            raw.append(row)
                            if start_event is not None:
                                raw.append(dict(row, scope="model_cuda_event", elapsed_ms=start_event.elapsed_time(end_event)))
                            del output
                    complexities.append(dict(content, **_complexity(model, x)))
                except (ValueError, RuntimeError, OSError, TypeError) as error:
                    failure = dict(base, **content, status="failed", reason=f"{type(error).__name__}: {error}")
                    raw.append(failure)
                    failures.append(failure)
    except RuntimeError as error:
        failures.append(dict(scope="model_state_isolation", reason=str(error)))
        for row in raw:
            row.update(status="invalidated", reason=str(error))
    timing = []
    for scope in sorted({r.get("scope") for r in raw if r.get("scope") and r["status"] == "ok"}):
        for dataset, scale in sorted({(r["dataset_id"], r["scale"]) for r in raw if r.get("scope") == scope}):
            valid = [r for r in raw if r.get("scope") == scope and r["status"] == "ok" and r["dataset_id"] == dataset and r["scale"] == scale]
            values = [r["elapsed_ms"] for r in valid]
            timing.append(dict(base, dataset_id=dataset, scale=scale, scope=scope, sample_count=len(values),
                mean_ms=float(np.mean(values)), p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)),
                peak_allocated_bytes=max((r["peak_allocated_bytes"] or 0 for r in valid), default=0) if device.type == "cuda" else None,
                peak_reserved_bytes=max((r["peak_reserved_bytes"] or 0 for r in valid), default=0) if device.type == "cuda" else None,
                status="complete" if not failures else "incomplete"))
    parameters = list(model.parameters())
    buffers = list(model.named_buffers())
    complexity = dict(trainable_parameters=sum(p.numel() for p in parameters if p.requires_grad),
        nontrainable_parameters=sum(p.numel() for p in parameters if not p.requires_grad),
        center_elements=sum(v.numel() for n, v in buffers if n == "centers" or n.endswith(".centers")),
        center_bytes=sum(v.numel()*v.element_size() for n, v in buffers if n == "centers" or n.endswith(".centers")),
        all_buffer_bytes=sum(v.numel()*v.element_size() for _, v in buffers),
        checkpoint_file_bytes=identity.get("checkpoint_file_bytes"), panels=complexities,
        full_model_macs_available=False,
        note="Panels separate Conv/Linear, effective/padded QK+AV and routing matmul MACs; non-MAC operations excluded. Never label as full FLOPs.")
    fields = list(dict.fromkeys(list(base) + [k for r in raw for k in r]))
    _csv(output_dir / "timing_raw.csv", fields, raw)
    _csv(output_dir / "timing_summary.csv", list(timing[0]) if timing else ["status", "reason"], timing)
    _json(output_dir / "complexity.json", complexity)
    report = dict(identity=identity, status="complete" if not failures else "incomplete", failures=failures,
                  expected_images=len(records), completed_images=len(complexities), timing=timing,
                  expected_panel=[{k: r[k] for k in ("dataset_id", "split", "image_id", "scale")} for r in records],
                  timing_scopes=["synchronized_model_wall", "model_cuda_event"] if device.type == "cuda" else ["synchronized_model_wall"],
                  patch_size=patch_size, warmup=warmup, iterations=iterations, repeats=repeats,
                  memory_scope="model resident buffers/parameters plus forward peak; optimizer excluded only if not resident",
                  excluded_wall_time=["file loading", "host-device transfer", "image conversion", "metric calculation"],
                  diagnostics_disabled=True)
    _json(output_dir / "benchmark.json", report)
    return _safe(report)


def diagnose_candidates(model, records, output_dir, identity, device, patch_size=32, queries=64):
    """Sample ordinary candidate identities outside all performance timers."""
    records, identity = _records(records), _identity(identity)
    if any(type(v) is not int or v < 1 for v in (patch_size, queries)):
        raise ValueError("diagnostic patch size and query count must be positive integers")
    output_dir = _output(output_dir, "candidate_samples.jsonl")
    rows, branches = [], []
    with FrozenModel(model), torch.no_grad():
        for record in records:
            lr, _ = load_pair(record)
            height, width = lr.shape[-2:]
            if min(height, width) < patch_size:
                raise ValueError("diagnostic input smaller than fixed crop")
            y, x = (height-patch_size)//2, (width-patch_size)//2
            image = lr[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)
            _, trace = model(image, diagnostics=True)
            def amplitude(value):
                if isinstance(value, torch.Tensor):
                    x = value.detach().double()
                    return dict(rms=float(x.square().mean().sqrt()), abs_max=float(x.abs().max()))
                return None
            for stage in range(len(trace["layer_candidates"])):
                record_branch = dict(identity, dataset_id=record["dataset_id"], image_id=record["image_id"],
                    stage=stage, crop_top=y, crop_left=x, patch_size=patch_size, intervention=False,
                    diagnostic_scope="frozen validation; no gradients or center collection")
                for key in ("contexts", "entry_relations", "entry_features", "unfused_exits", "fused_exits"):
                    if key in trace:
                        record_branch[key] = amplitude(trace[key][stage])
                if "layer_gates" in trace:
                    record_branch["gate_values"] = [float(g) if g is not None else None for g in trace["layer_gates"][stage]]
                    context = trace["contexts"][stage].flatten(2).transpose(1, 2)
                    gates = trace["layer_gates"][stage]
                    relations = trace["layer_relations"][stage]
                    record_branch["layer_G"] = [amplitude(g) for g in relations]
                    record_branch["layer_U"] = [amplitude(g - gate*context)
                                                for g, gate in zip(relations, gates)]
                if "fusion_coefficients" in trace:
                    record_branch["fusion_coefficient"] = float(trace["fusion_coefficients"][stage])
                if "context_call_counts" in trace:
                    record_branch["context_calls"] = trace["context_call_counts"][stage]
                if any(key in trace for key in ("contexts", "layer_gates", "fusion_coefficients")):
                    branches.append(record_branch)
            n = patch_size**2
            selected = np.unique(np.linspace(0, n-1, min(queries, n), dtype=int)).tolist()
            for stage, candidates in enumerate(trace["layer_candidates"]):
                route = trace["routes"][stage]
                for layer, matrix in enumerate(candidates):
                    real = (matrix >= 0).sum(-1)
                    for query in selected:
                        rows.append(dict(identity, dataset_id=record["dataset_id"], image_id=record["image_id"],
                            stage=stage, layer=layer, query_original_id=query, crop_top=y, crop_left=x, patch_size=patch_size,
                            sample_rule="evenly-spaced original row-major identities", intervention=False,
                            center_id=int(route.assignment[0, query]), valid_direction=bool(route.valid_direction[0, query]),
                            initial_M=int(route.lengths[0, query]), actual_k=int(real[0, query]),
                            candidate_ids=matrix[0, query][matrix[0, query] >= 0].cpu().tolist(),
                            layer_effective_pairs=int(real.sum()), layer_padded_slots=matrix.numel()))
    with (output_dir / "candidate_samples.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
    with (output_dir / "branch_diagnostics.jsonl").open("w") as stream:
        for row in branches:
            stream.write(json.dumps(_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
    return {"status": "complete", "sample_rows": len(rows), "branch_rows": len(branches), "intervention": False}
