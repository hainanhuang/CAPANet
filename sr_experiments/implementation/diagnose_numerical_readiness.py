#!/usr/bin/env python3
"""Measured synthetic CPU/FP32 diagnostics, not SR quality or formal training.

Leaves model definitions, centers and existing verification artifacts unchanged.
All norms are accumulated in float64; differentiable computation remains FP32.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

from verification_paths import ROOT, plan_sources
import platform
import sys

import torch
import torch.nn.functional as F

from r1_reference import rms
from r1_progressive import R1ProgressiveConfig, R1ProgressiveReference
from r2_reference import R2Config, R2Reference
from control_references import (
    R1FFNConfig, R1FFNReference, R1FuseConfig, R1FuseReference,
)

HERE = Path(__file__).resolve().parent
KINDS = ("R1", "R2", "FFN-d2", "FFN-d7", "Fuse")
SEEDS = (610601, 610611, 610621)
SHAPES = ((1, 1), (5, 7))
MODES = ("normal", "fixed_anchor")
LOSSES = ("matched_nearest", "stress_half")
INPUT_SEED = 610607


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def tensors_sha(items):
    digest = hashlib.sha256()
    for name, value in items:
        digest.update(name.encode())
        digest.update(tensor_sha(value).encode())
    return digest.hexdigest()


def stats(value):
    if value is None:
        return {"unused": True}
    x = value.detach().double()
    finite = bool(torch.isfinite(x).all())
    return dict(finite=finite, l2=float(x.norm()) if finite else None,
                max_abs=float(x.abs().max()) if finite else None,
                rms=float(x.square().mean().sqrt()) if finite else None,
                nonzero=int(torch.count_nonzero(x)), elements=x.numel())


def finite_scalar(value):
    number = float(value.detach())
    return number if math.isfinite(number) else None


def combined(items):
    rows = [(name, stats(value)) for name, value in items]
    used = [(name, row) for name, row in rows if not row.get("unused")]
    finite = all(row["finite"] for _, row in used)
    top = max(used, key=lambda item: item[1]["l2"] or 0) if used else (None, {})
    return dict(finite=finite,
                l2=math.sqrt(sum(row["l2"]**2 for _, row in used)) if finite else None,
                max_abs=max((row["max_abs"] for _, row in used), default=0) if finite else None,
                nonzero=sum(row["nonzero"] for _, row in used),
                unused=[name for name, row in rows if row.get("unused")],
                largest_l2_parameter=top[0])


def build(kind, seed):
    values = dict(weight_seed=seed)
    if kind == "R1":
        cls, config = R1ProgressiveReference, R1ProgressiveConfig.for_variant("R1-B", **values)
    elif kind == "R2":
        cls, config = R2Reference, R2Config.for_variant("R1-B", **values)
    elif kind.startswith("FFN"):
        cls = R1FFNReference
        config = R1FFNConfig.for_variant("R1-B", delta_m=int(kind[-1]), **values)
    else:
        cls, config = R1FuseReference, R1FuseConfig.for_variant("R1-B", **values)
    return cls(config, allow_debug_centers=True)


def panel(height, width):
    generator = torch.Generator().manual_seed(INPUT_SEED + height * 100 + width)
    pattern = torch.rand(1, 3, height, width, generator=generator)
    result = {"black": torch.zeros_like(pattern)}
    for amplitude in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
        result[f"near_{amplitude:.0e}"] = amplitude * pattern
    result.update(constant_half=torch.full_like(pattern, 0.5),
                  low_variance=0.5 + (pattern - 0.5) * 2e-4,
                  normal=pattern)
    return result


def target_for(image, scale, name):
    target = F.interpolate(image.detach(), scale_factor=scale, mode="nearest")
    return target if name == "matched_nearest" else torch.full_like(target, 0.5)


def candidate_sha(candidates):
    return tensors_sha((f"{s}.{l}", value) for s, stage in enumerate(candidates)
                       for l, value in enumerate(stage))


def path_stats(trace):
    return dict(candidate_sha256=candidate_sha(trace["layer_candidates"]),
                counts=[[(int(count.min()), float(count.double().mean()), int(count.max()))
                         for count in stage] for stage in trace["layer_lengths"]],
                selection_calls=trace["selection_calls"],
                route_valid_fractions=[float(route.valid_direction.float().mean())
                                       for route in trace["routes"]])


def candidate_changed_fraction(left, right):
    different = total = 0
    for ls, rs in zip(left, right):
        for lc, rc in zip(ls, rs):
            for lrow, rrow in zip(lc.reshape(-1, lc.shape[-1]), rc.reshape(-1, rc.shape[-1])):
                different += not torch.equal(lrow[lrow >= 0], rrow[rrow >= 0])
                total += 1
    return different / total


def layer_hooks(model):
    values = {}
    handles = []
    for s, stage in enumerate(model.stages):
        for l, layer in enumerate(stage):
            def capture(_module, _inputs, output, name=f"{s}.{l}"):
                values[name] = output[0]
            handles.append(layer.register_forward_hook(capture))
    return values, handles


def static_case(model, image, anchor):
    x = image.clone().requires_grad_(True)
    values, hooks = layer_hooks(model)
    try:
        normal, trace = model(x, diagnostics=True)
    finally:
        for hook in hooks:
            hook.remove()
    # Match autograd execution context; CPU linear kernels can round differently
    # under no_grad, especially after repeated near-zero normalization.
    replay, replay_trace = model(x, diagnostics=True, fixed_candidates=trace["layer_candidates"])
    ordinary = model(x)
    require(torch.equal(normal.detach(), replay.detach()), "own-path replay differs")
    require(torch.equal(normal.detach(), ordinary.detach()), "diagnostic/ordinary forward differs")
    require(candidate_sha(trace["layer_candidates"]) == candidate_sha(replay_trace["layer_candidates"]),
            "replay candidate identity differs")
    del replay, replay_trace, ordinary
    params = list(model.named_parameters())
    out = []
    for mode in MODES:
        if mode == "normal":
            y, current_trace, layer_values = normal, trace, values
        else:
            layer_values, hooks = layer_hooks(model)
            try:
                y, current_trace = model(x, diagnostics=True, fixed_candidates=anchor)
            finally:
                for hook in hooks:
                    hook.remove()
        layer_items = list(layer_values.items())
        for loss_name in LOSSES:
            loss = F.mse_loss(y, target_for(image, model.config.scale, loss_name), reduction="mean")
            variables = [x] + [p for _, p in params] + [v for _, v in layer_items]
            grads = torch.autograd.grad(loss, variables, retain_graph=loss_name != LOSSES[-1],
                                        allow_unused=True)
            parameter_grads = list(zip([name for name, _ in params], grads[1:1+len(params)]))
            row = dict(mode=mode, loss_name=loss_name, loss=finite_scalar(loss),
                       output=stats(y), input_gradient=stats(grads[0]),
                       parameter_gradient=combined(parameter_grads),
                       parameter_gradients={name: stats(g) for name, g in parameter_grads},
                       layer_adjoint={name: stats(g) for (name, _), g in
                                      zip(layer_items, grads[1+len(params):])},
                       layer_amplitudes=current_trace["layers"], path=path_stats(current_trace),
                       normal_vs_anchor_changed_fraction=candidate_changed_fraction(trace["layer_candidates"], anchor),
                       output_vs_normal_max_abs=float((y.detach()-normal.detach()).abs().max()),
                       own_path_output_replay_exact=True)
            row["status"] = ("measured" if row["loss"] is not None and row["output"]["finite"]
                             and row["input_gradient"]["finite"] and row["parameter_gradient"]["finite"]
                             else "nonfinite")
            out.append(row)
    return out


def optimizer_finite(optimizer):
    tensors = [value for state in optimizer.state.values() for value in state.values()
               if isinstance(value, torch.Tensor)]
    return all(bool(torch.isfinite(value).all()) for value in tensors)


def short_trajectory(kind, image, case, loss_name, mode, lr, steps):
    # Fresh model AND optimizer for every trajectory; no carry-over momentum.
    model = build(kind, SEEDS[0]).train()
    center_hash = tensor_sha(model.centers)
    _, anchor_trace = model(panel(*image.shape[-2:])["normal"], diagnostics=True)
    anchor = anchor_trace["layer_candidates"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8,
                                 weight_decay=0, amsgrad=False, foreach=False)
    params = list(model.named_parameters())
    baseline = [p.detach().clone() for _, p in params]
    target = target_for(image, model.config.scale, loss_name)
    result = dict(model=kind, seed=SEEDS[0], case=case, mode=mode, loss_name=loss_name,
                  lr=lr, requested_steps=steps, steps=[], status="completed", center_frozen=True)
    previous_candidates = None
    try:
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            x = image.clone().requires_grad_(True)
            y, trace = model(x, diagnostics=True, fixed_candidates=anchor if mode == "fixed_anchor" else None)
            loss = F.mse_loss(y, target, reduction="mean")
            loss.backward()
            param_grads = [(name, p.grad) for name, p in params]
            grad = combined(param_grads)
            row = dict(step=step, loss_before=finite_scalar(loss), input_gradient=stats(x.grad),
                       parameter_gradient=grad, path=path_stats(trace))
            row["changed_query_fraction_from_previous_step"] = (
                None if previous_candidates is None else
                candidate_changed_fraction(previous_candidates, trace["layer_candidates"]))
            previous_candidates = trace["layer_candidates"]
            result["steps"].append(row)
            if not grad["finite"] or not row["input_gradient"]["finite"] or row["loss_before"] is None:
                result["status"] = "nonfinite_before_update"
                break
            before = [p.detach().clone() for _, p in params]
            parameter_norm = combined((name, value) for (name, _), value in zip(params, before))["l2"]
            optimizer.step()
            update = combined((name, p.detach()-old) for (name, p), old in zip(params, before))
            row.update(update=update, update_to_parameter_l2=update["l2"]/parameter_norm if update["finite"] else None,
                       parameters_finite=all(bool(torch.isfinite(p).all()) for _, p in params),
                       optimizer_state_finite=optimizer_finite(optimizer))
            if not row["parameters_finite"] or not row["optimizer_state_finite"]:
                result["status"] = "nonfinite_after_update"
                break
            # Same autograd-enabled execution as loss_before, without backward.
            after, after_trace = model(image, diagnostics=True, fixed_candidates=anchor if mode == "fixed_anchor" else None)
            row["loss_after"] = finite_scalar(F.mse_loss(after, target))
            del after, after_trace
            if row["loss_after"] is None:
                result["status"] = "nonfinite_post_update_loss"
                break
    except (ValueError, RuntimeError) as error:
        result.update(status="runtime_failure", error=f"{type(error).__name__}: {error}")
    result["total_parameter_change"] = combined((name, p.detach()-initial)
                                                for (name, p), initial in zip(params, baseline))
    require(tensor_sha(model.centers) == center_hash and model._pending is None
            and model.center_provenance["successful_commits"] == 0, "center state polluted")
    return result


def summarize(report):
    rows, trajectories = report["static"], report["trajectories"]
    measured = [row for row in rows if row["status"] == "measured"]
    summary = dict(static_rows=len(rows), trajectories=len(trajectories),
                   completed_trajectories=sum(row["status"] == "completed" for row in trajectories),
                   static_all_finite=len(measured) == len(rows),
                   static_failed_rows=len(rows)-len(measured),
                   trajectory_failures=[{k: row[k] for k in ("model", "case", "mode", "loss_name", "lr", "status")}
                                        for row in trajectories if row["status"] != "completed"],
                   models={})
    for kind in KINDS:
        normal = [row for row in measured if row["model"] == kind and row["mode"] == "normal"]
        black = [row for row in normal if row["case"] == "black" and row["loss_name"] == "stress_half"]
        nonblack = [row for row in normal if row["case"] != "black"]
        top = max(nonblack, key=lambda row: row["parameter_gradient"]["l2"] or 0) if nonblack else None
        summary["models"][kind] = dict(
            black_input_grad_max=max((row["input_gradient"]["max_abs"] for row in black), default=None),
            black_parameter_grad_max=max((row["parameter_gradient"]["max_abs"] for row in black), default=None),
            nonblack_parameter_grad_l2_max=top["parameter_gradient"]["l2"] if top else None,
            nonblack_max_condition={key: top[key] for key in ("seed", "shape", "case", "loss_name")} if top else None,
            nonblack_input_grad_max=max((row["input_gradient"]["max_abs"] for row in nonblack), default=None),
        )
    return summary


def write_csv(rows, path):
    columns = ["model", "seed", "shape", "case", "mode", "loss_name", "status", "loss",
               "input_gradient_max_abs", "parameter_gradient_l2", "parameter_gradient_max_abs",
               "output_max_abs", "normal_vs_anchor_changed_fraction", "output_vs_normal_max_abs"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            item = {key: row[key] for key in columns if key in row}
            if "output" in row:
                item.update(input_gradient_max_abs=row["input_gradient"]["max_abs"],
                        parameter_gradient_l2=row["parameter_gradient"]["l2"],
                        parameter_gradient_max_abs=row["parameter_gradient"]["max_abs"],
                            output_max_abs=row["output"]["max_abs"])
            writer.writerow(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts")
    parser.add_argument("--static-only", action="store_true", help="Exploratory run; not the full acceptance matrix")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs = {f"{h}x{w}": panel(h, w) for h, w in SHAPES}
    source_paths = [HERE / name for name in ("device_ops.py", "r1_reference.py", "r1_progressive.py", "r2_reference.py",
                    "control_references.py", "diagnose_numerical_readiness.py")]
    source_paths += plan_sources("方法方案V1.md")
    source_hashes = {str(path.relative_to(ROOT)): sha(path) for path in source_paths}
    report = dict(schema="synthetic-numerical-readiness-1", date="2026-12-07",
                  evidence_type="measured synthetic inputs; NOT fabricated/planning values; NOT SR quality",
                  environment=dict(python=sys.version, torch=str(torch.__version__), platform=platform.platform(),
                                   device="cpu", dtype="float32", threads=1, deterministic_algorithms=True),
                  source_sha256=source_hashes, seeds=list(SEEDS), input_seed=INPUT_SEED,
                  input_manifest={shape: {case: dict(sha256=tensor_sha(x), stats=stats(x))
                                         for case, x in cases.items()} for shape, cases in inputs.items()},
                  configuration={}, static=[], trajectories=[],
                  protocol=dict(reduction="MSE mean across batch/channel/spatial dimensions",
                                targets={"matched_nearest": "nearest-neighbor upsample of same synthetic LR, not BI/HR truth",
                                         "stress_half": "constant 0.5 output target; deliberately mismatched black/near-black stress"},
                                fixed_anchor="same model/seed/shape normal-amplitude input; fixed per-layer identities from initialization",
                                center_source="temporary unit vectors; center_seed=610602; frozen, zero commits",
                                short_run=dict(shape=[5,7], seed=SEEDS[0], steps=6, lr=[1e-4,1e-3],
                                               optimizer="Adam", betas=[0.9,0.999], epsilon=1e-8,
                                               weight_decay=0, clip_grad=None, fresh_model_and_optimizer=True,
                                               foreach=False, losses=list(LOSSES), modes=list(MODES)),
                                scope="full R1-B configs; no selected winner, no budget match, no AMP/DDP, no real data",
                                gradient_scope="local derivative through continuous paths; discrete routing/selection has no derivative"))
    # Analytic local RMS derivative; does not claim a global network bound.
    zero = torch.zeros(1, 48, requires_grad=True)
    grad = torch.autograd.grad(rms(zero, 1e-6).sum(), zero)[0]
    require(torch.allclose(grad, torch.full_like(grad, 1000.0), rtol=1e-6), "RMS zero derivative")
    report["rms_zero_derivative"] = dict(expected=1000.0, observed=stats(grad))
    for seed in SEEDS:
        shared_state = None
        for kind in KINDS:
            model = build(kind, seed).eval()
            config = model.config.to_dict()
            state_hash = tensors_sha(model.state_dict().items())
            if shared_state is None:
                shared_state = copy.deepcopy(model.state_dict())
            shared_count = 0
            for name, value in shared_state.items():
                current = model.state_dict()[name]
                if current.shape == value.shape:
                    require(torch.equal(value, current), f"shared role initialization differs: {kind}/{name}")
                    shared_count += 1
            report["configuration"][f"{kind}/{seed}"] = dict(config=config,
                config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                initial_state_sha256=state_hash, parameter_count=sum(p.numel() for p in model.parameters()),
                identical_shared_state_tensors=shared_count)
            for shape, cases in inputs.items():
                _, anchor_trace = model(cases["normal"], diagnostics=True)
                anchor = anchor_trace["layer_candidates"]
                for case, image in cases.items():
                    try:
                        case_rows = static_case(model, image, anchor)
                    except (ValueError, RuntimeError) as error:
                        case_rows = [dict(mode=mode, loss_name=loss_name, status="runtime_failure",
                                          error=f"{type(error).__name__}: {error}")
                                     for mode in MODES for loss_name in LOSSES]
                    for row in case_rows:
                        row.update(model=kind, seed=seed, shape=shape, case=case,
                                   input_sha256=tensor_sha(image))
                        report["static"].append(row)
                print(f"MEASURED static {kind} seed={seed} shape={shape}", flush=True)
            require(tensors_sha(model.state_dict().items()) == state_hash and model._pending is None,
                    "static diagnostic mutated model state")
    if not args.static_only:
        for kind in KINDS:
            for case, image in inputs["5x7"].items():
                for loss_name in LOSSES:
                    for mode in MODES:
                        for lr in (1e-4, 1e-3):
                            report["trajectories"].append(short_trajectory(kind, image, case, loss_name, mode, lr, 6))
                print(f"MEASURED short Adam {kind} {case}", flush=True)
    report["summary"] = summarize(report)
    require(report["summary"]["static_rows"] == len(KINDS)*len(SEEDS)*len(SHAPES)*9*len(MODES)*len(LOSSES),
            "incomplete static matrix")
    if not args.static_only:
        require(len(report["trajectories"]) == len(KINDS)*9*len(MODES)*len(LOSSES)*2, "incomplete short-run matrix")
    require(all(sha(ROOT / name) == expected for name, expected in source_hashes.items()), "source changed during run")
    report["audit"] = dict(matrix_complete=not args.static_only,
                           own_path_replay_exact=all(row.get("own_path_output_replay_exact", False) for row in report["static"]),
                           shared_initialization_verified=True, state_isolation_verified=True,
                           source_hashes_unchanged=True, all_attempts_retained=True,
                           model_or_formal_protocol_modified=False, training_stability_established=False)
    suffix = "_static_only" if args.static_only else ""
    path = args.output_dir / f"synthetic_numerical_readiness{suffix}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_csv(report["static"], args.output_dir / f"synthetic_numerical_readiness{suffix}.csv")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"SAVED {path}; matrix audited, measurements do not establish training stability", flush=True)


if __name__ == "__main__":
    main()
