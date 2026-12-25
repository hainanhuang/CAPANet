#!/usr/bin/env python3
"""Run synthetic R1-A correctness checks and save an auditable JSON report."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

from verification_paths import ROOT, plan_sources
import platform
import sys
import tempfile

import torch

from r1_reference import (
    R1AReference, R1Config, build_routing, candidate_attention,
    dense_masked_attention, role_seed, rms,
)


HERE = Path(__file__).resolve().parent
INPUT_SEED = 610603


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def must_fail(action, message):
    try:
        action()
    except (ValueError, RuntimeError, TypeError):
        return
    raise AssertionError(message)


def close(actual, expected, *, atol=2e-6, rtol=2e-5):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return float((actual.detach() - expected.detach()).abs().max())


def validate_routes(route, config):
    batch, count = route.lengths.shape
    require(not route.directions.requires_grad and route.candidates.dtype == torch.long, "routing must be discrete/detached")
    for b in range(batch):
        flat = [identity for group in route.groups[b] for identity in group]
        require(sorted(flat) == list(range(count)), "each original identity must appear once")
        for group in route.groups[b]:
            for position, query in enumerate(group):
                start = position // config.block_size * config.block_size
                end = min(len(group), start + config.block_size)
                expected = list(group[max(0, start-config.halo):min(len(group), end+config.halo)])
                row = route.candidates[b, query]
                identities = row[row >= 0].tolist()
                require(identities == expected, "wrong original identity/block boundary")
                require(len(identities) == len(set(identities)) == int(route.lengths[b, query]), "duplicate/padded capacity")
                require(query in identities and 1 <= len(identities) <= config.block_size + 2*config.halo, "invalid initial capacity")
                require(all(int(route.assignment[b, key]) == int(route.assignment[b, query]) for key in identities), "cross-center access")
                require((row[len(identities):] == -1).all(), "padding must follow valid identities")


def test_handcrafted_routes(config):
    c = replace(config, dim=4, heads=2, num_centers=3, block_size=2, halo=1)
    centers = torch.tensor([[1.,0,0,0], [1.,0,0,0], [-1.,0,0,0]])
    # Id 3 is fallback-to-U; id 4 is directionless; exact score ties are intentional.
    g = torch.tensor([[[1.,0,0,0], [0.,1,0,0], [-1.,0,0,0], [0.,0,0,0],
                       [0.,0,0,0], [1.,0,0,0], [0.,1,0,0]]], requires_grad=True)
    u = g.detach().clone()
    u[0,3,0] = 1
    route = build_routing(g, u, centers, c)
    require(route.groups == (((0,3,5,1,6), (4,), (2,)),), "tie/fallback group order")
    require(route.assignment.tolist() == [[0,0,2,0,1,0,0]], "center tie or directionless assignment")
    require(route.valid_direction.tolist() == [[True,True,True,True,False,True,True]], "direction validity")
    close(route.directions[0,3], torch.tensor([1.,0,0,0]), atol=0, rtol=0)
    validate_routes(route, c)
    # A real directionless position comes after even a negative-score valid token.
    c2 = replace(c, num_centers=1)
    values = torch.tensor([[[-1.,0,0,0], [0.,0,0,0], [1.,0,0,0]]])
    route2 = build_routing(values, values, centers[:1], c2)
    require(route2.groups == (((2,0,1),),), "negative score or directionless-tail ordering")
    validate_routes(route2, c2)
    zeros = torch.zeros(2, 9, 4)
    route3 = build_routing(zeros, zeros, centers, c)
    require(route3.assignment.tolist() == [list(i % 3 for i in range(9))]*2, "directionless modulo rule")
    validate_routes(route3, c)
    # Threshold is strictly greater than tau, and normalization uses true norm.
    threshold = torch.tensor([[[c.direction_tau,0,0,0], [2*c.direction_tau,0,0,0]]])
    boundary = build_routing(threshold, torch.zeros_like(threshold), centers, c)
    require(boundary.valid_direction.tolist() == [[False,True]], "threshold boundary")
    close(boundary.directions[0,1], centers[0], atol=0, rtol=0)
    invalid = zeros.clone()
    invalid[0,0,0] = float("nan")
    must_fail(lambda: build_routing(invalid, zeros, centers, c), "NaN accepted as fallback")
    invalid[0,0,0] = float("inf")
    must_fail(lambda: build_routing(invalid, zeros, centers, c), "Inf accepted as fallback")
    return {"manual_group_order": route.groups, "checked": ["exact ties", "negative scores", "G-to-U fallback", "directionless", "tau boundary", "padding", "NaN/Inf rejection"]}


def test_attention_oracle(generator):
    tensors = [torch.randn(2, 9, 2, 3, generator=generator).requires_grad_() for _ in range(3)]
    candidates = torch.full((2,9,5), -1, dtype=torch.long)
    for b in range(2):
        for i in range(9):
            # Unsorted original identities, repeated key use across queries, ragged lengths.
            keys = [(i*2 + j*4 + b) % 9 for j in range(1 + (i+b) % 5)]
            candidates[b,i,:len(keys)] = torch.tensor(keys)
    sparse, weights, _ = candidate_attention(*tensors, candidates)
    dense = dense_masked_attention(*tensors, candidates)
    output_error = close(sparse, dense)
    require((weights[candidates < 0] == 0).all(), "padding contributes attention")
    close(weights.sum(dim=2), torch.ones(2,9,2))
    probe = torch.randn(sparse.shape, generator=generator)
    sparse_grads = torch.autograd.grad((sparse * probe).sum(), tensors)
    dense_grads = torch.autograd.grad((dense * probe).sum(), tensors)
    gradient_errors = {name: close(a,b) for name,a,b in zip(("Q","K","V"), sparse_grads, dense_grads)}
    # Singleton softmax: Q/K have zero relation gradient, V remains differentiable.
    singleton = torch.arange(9).reshape(1,9,1).expand(2,-1,-1)
    result, _, _ = candidate_attention(*tensors, singleton)
    grads = torch.autograd.grad(result.sum(), tensors)
    require(torch.count_nonzero(grads[0]) == 0 and torch.count_nonzero(grads[1]) == 0, "singleton Q/K gradients")
    close(grads[2], torch.ones_like(grads[2]), atol=0, rtol=0)
    return {"max_output_abs_error": output_error, "max_gradient_abs_errors": gradient_errors, "singleton_boundary": "passed"}


def test_shapes_and_batch(model, generator):
    cases = [(1,3,1,1), (1,3,1,7), (1,3,5,1), (1,3,3,5), (2,3,7,9), (1,3,1,70), (1,3,33,35)]
    observations = []
    model.eval()
    with torch.no_grad():
        for shape in cases:
            image = torch.rand(shape, generator=generator)
            output, trace = model(image, diagnostics=True)
            require(tuple(output.shape) == (shape[0],3,shape[2]*model.config.scale,shape[3]*model.config.scale), "wrong SR shape")
            for route in trace["routes"]:
                validate_routes(route, model.config)
            observations.append({"input": shape, "output": list(output.shape),
                                 "stage_actual_M_ranges": [[int(r.lengths.min()),int(r.lengths.max())] for r in trace["routes"]]})
        image = torch.rand(2,3,7,9, generator=generator)
        batched, batch_trace = model(image, diagnostics=True)
        batch_errors = []
        for b in range(2):
            single, trace = model(image[b:b+1], diagnostics=True)
            batch_errors.append(close(batched[b:b+1], single))
            for both, one in zip(batch_trace["routes"], trace["routes"]):
                require(both.groups[b] == one.groups[0], "batch membership changes candidate routing")
                for i in range(63):
                    row_b, row_s = both.candidates[b,i], one.candidates[0,i]
                    require(torch.equal(row_b[row_b >= 0], row_s[row_s >= 0]), "cross-image candidate identities")
        # Identical centers guarantee lowest-center tie; 80 tokens reach real M=48.
        controlled = R1AReference(model.config, allow_debug_centers=True)
        controlled.centers.copy_(controlled.centers[:, :1].expand_as(controlled.centers))
        _, trace = controlled(torch.full((1,3,1,80), 0.5), diagnostics=True)
        require(int(trace["routes"][0].lengths.max()) == 48, "default budget not exercised")
        for route in trace["routes"]:
            validate_routes(route, model.config)
    return {"shapes": observations, "batch_vs_individual_max_abs_errors": batch_errors, "actual_M_48_exercised": True}


def test_initialization(model):
    require(sum(p.numel() for p in model.parameters()) == 269136, "V1 parameter formula mismatch")
    require(model.centers.numel() == 2304, "wrong number of center state scalars")
    require("centers" not in dict(model.named_parameters()), "centers became trainable")
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            require(module.bias is None, "unexpected bias")
            fan_in = math.prod(module.weight.shape[1:])
            bound = 1/math.sqrt(fan_in)
            if name.startswith("stages.") and name.rsplit(".",1)[1] in ("local","out","ffn2"):
                bound *= model.config.residual_init_scale
            require(float(module.weight.detach().abs().max()) <= bound, "wrong fan-in or residual initialization")
            require(torch.count_nonzero(module.weight) > 0, "zero initialization")
            if isinstance(module, torch.nn.Conv2d):
                require(module.padding_mode == "replicate", "wrong convolution boundary")
    pointers = [p.data_ptr() for p in model.parameters()]
    require(len(pointers) == len(set(pointers)), "unexpected shared layer parameters")
    original_global_rng = torch.get_rng_state().clone()
    other = R1AReference(model.config, allow_debug_centers=True)
    require(torch.equal(torch.get_rng_state(), original_global_rng), "constructor changed global RNG")
    require(all(torch.equal(v, other.state_dict()[k]) for k,v in model.state_dict().items()), "initialization is not repeatable")
    require(all(torch.equal(v,other.initialization_rng[k]) for k,v in model.initialization_rng.items()), "role RNG replay differs")
    return {"trainable_parameters":269136, "center_float_scalars":2304, "independent_weight_tensors":len(pointers), "exact_initialization_replay":True}


def test_full_forward_backward(model, generator):
    image = torch.rand(1,3,5,7,generator=generator).requires_grad_()
    before = {k:v.clone() for k,v in model.state_dict().items()}
    model.train()
    sparse, trace = model(image, diagnostics=True)
    # Fixed same-stage identities isolate continuous arithmetic equivalence.
    dense, _ = model(image, diagnostics=True, backend="dense", fixed_routes=trace["routes"])
    output_error = close(sparse,dense)
    target = torch.rand(sparse.shape,generator=generator)
    parameters = list(model.named_parameters())
    variables = [image] + [p for _,p in parameters]
    gs = torch.autograd.grad((sparse-target).square().mean(), variables)
    gd = torch.autograd.grad((dense-target).square().mean(), variables)
    comparisons = {name:close(a,b,atol=3e-7,rtol=3e-4) for name,a,b in zip(["input"]+[n for n,_ in parameters],gs,gd)}
    gradients = {name:{"l2":float(g.norm()),"max_abs":float(g.abs().max())} for (name,_),g in zip(parameters,gs[1:])}
    require(all(torch.isfinite(g).all() for g in gs), "nonfinite gradient")
    require(all(row["l2"] > 0 for row in gradients.values()), "missing continuous path on multicandidate input")
    require(all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()), "forward/backward mutated state")
    require(len(trace["layers"]) == 12 and len(trace["routes"]) == 3, "wrong stage/layer count")
    return {"max_output_abs_error":output_error, "max_gradient_abs_error":max(comparisons.values()),
            "input_gradient_l2":float(gs[0].norm()), "parameter_gradients":gradients,
            "layer_magnitudes":trace["layers"], "fixed_route_gradient_comparison":True}


def test_state_and_failures(model, generator, output_dir):
    image = torch.rand(1,3,5,7,generator=generator)
    original = {k:v.clone() for k,v in model.state_dict().items()}
    with torch.no_grad():
        model.eval()
        output = model(image)
        diagnostic, _ = model(image, diagnostics=True)
        close(output, diagnostic, atol=0, rtol=0)
        model.train()
        close(output, model(image), atol=0, rtol=0)
        require(all(torch.equal(v,model.state_dict()[k]) for k,v in original.items()), "diagnostic/eval/train changed buffers")
        checkpoint = output_dir / "r1_a_debug.pt"
        model.save_checkpoint(checkpoint)
        loaded = R1AReference.load_checkpoint(checkpoint, allow_debug_centers=True)
        require(loaded.config == model.config, "config did not round trip")
        require(all(torch.equal(v,loaded.state_dict()[k]) for k,v in original.items()), "weights/centers did not round trip")
        checkpoint_error = close(output, loaded(image), atol=0, rtol=0)
    must_fail(lambda:R1AReference.load_checkpoint(checkpoint), "debug centers loaded without explicit opt-in")
    with tempfile.TemporaryDirectory(prefix="r1-checkpoint-") as directory:
        for missing in ("centers", "centers_reference_initialized"):
            data = torch.load(checkpoint, weights_only=True)
            del data["state_dict"][missing]
            broken = Path(directory)/"missing.pt"
            torch.save(data,broken)
            must_fail(lambda:R1AReference.load_checkpoint(broken,allow_debug_centers=True), "missing center state accepted")
        data = torch.load(checkpoint,weights_only=True)
        del data["config"]["rms_epsilon"]
        broken = Path(directory)/"config.pt"
        torch.save(data,broken)
        must_fail(lambda:R1AReference.load_checkpoint(broken,allow_debug_centers=True), "incomplete config accepted")
    for bad in (torch.empty(0,3,2,2),torch.empty(1,3,0,2),torch.ones(1,1,2,2),image.double(),image+2):
        must_fail(lambda:model(bad),"invalid input accepted")
    for value in (float("nan"),float("inf")):
        bad=image.clone()
        bad[0,0,0,0]=value
        must_fail(lambda:model(bad),"nonfinite input accepted")
    with torch.autocast("cpu",dtype=torch.bfloat16):
        must_fail(lambda:model(image),"autocast silently accepted")
    must_fail(lambda:rms(torch.full((1,4),1e30),model.config.rms_epsilon),"overflow hidden by RMS denominator")
    with torch.no_grad():
        model.centers[0,0].zero_()
    must_fail(lambda:model(image),"zero center accepted")
    model.load_state_dict(original)
    # Zero RGB is legal. Repeated RMS has a large derivative at zero; record it
    # explicitly instead of equating finite random-sample gradients with stability.
    zero = torch.zeros(1,3,1,1,requires_grad=True)
    zero_output = model(zero)
    zero_grads = torch.autograd.grad((zero_output-0.5).square().mean(), [zero]+list(model.parameters()))
    require(torch.isfinite(zero_output).all() and all(torch.isfinite(g).all() for g in zero_grads), "nonfinite zero-input backward")
    return {"diagnostic_mode_output_exact":True,"train_eval_output_exact":True,"checkpoint_output_max_abs_error":checkpoint_error,
            "missing_state_config_rejected":True,"invalid_inputs_rejected":True,
            "zero_input_output_max_abs":float(zero_output.detach().abs().max()),
            "zero_input_gradient_max_abs":float(zero_grads[0].abs().max()),
            "zero_input_boundary":"finite but potentially large RMS derivative; no training stability claim",
            "checkpoint":str(checkpoint.relative_to(HERE)) if checkpoint.is_relative_to(HERE) else str(checkpoint)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"r1_a_debug.json")
    parser.add_argument("--output-dir",type=Path,default=HERE/"artifacts")
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config=R1Config.read(args.config)
    require(config == R1Config(), "this acceptance suite targets the declared default R1-A configuration")
    generator=torch.Generator(device="cpu").manual_seed(INPUT_SEED)
    model=R1AReference(config,allow_debug_centers=True)
    checks={}
    jobs=[("initialization",lambda:test_initialization(model)),
          ("handcrafted_routing",lambda:test_handcrafted_routes(config)),
          ("attention_oracle",lambda:test_attention_oracle(generator)),
          ("shapes_and_batch",lambda:test_shapes_and_batch(model,generator)),
          ("full_forward_backward",lambda:test_full_forward_backward(model,generator)),
          ("state_and_failures",lambda:test_state_and_failures(model,generator,args.output_dir))]
    for name,action in jobs:
        checks[name]=action()
        print(f"PASS {name}",flush=True)
    files=[HERE/"r1_reference.py",HERE/"verify_r1_reference.py",args.config,HERE/"requirements.txt",
           *plan_sources("方法方案V1.md", "review/初始化与中心状态衔接分析.md")]
    report={"status":"passed", "scope":"V1 R1-A synthetic CPU FP32 correctness only; untrained, temporary centers",
            "excluded":["B/C contraction","formal center bootstrap/EMA","R2","training quality","performance","deployment"],
            "environment":{"python":sys.version,"executable":sys.executable,"torch":str(torch.__version__),
                           "platform":platform.platform(),"machine":platform.machine(),"device":"cpu","dtype":"float32",
                           "num_threads":torch.get_num_threads(),"deterministic_algorithms":True,"tf32":False},
            "config":config.to_dict(),"synthetic_input_seed":INPUT_SEED,
            "synthetic_input_rng":"torch.Generator(cpu); fixed verifier check order; final state saved below",
            "synthetic_input_rng_final_state":generator.get_state().tolist(),
            "initialization_role_seeds":{name:role_seed(config.weight_seed,name[7:]) if name.startswith("weight:")
                                        else role_seed(config.center_seed,name) for name in model.initialization_rng},
            "checks":checks,
            "source_sha256":{str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
            "checkpoint_sha256":hashlib.sha256((args.output_dir/"r1_a_debug.pt").read_bytes()).hexdigest()}
    report_path=args.output_dir/"r1_a_verification.json"
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(f"PASS R1-A correctness; report: {report_path}")
    print("No training, quality, speed or deployment claims.")


if __name__=="__main__":
    main()
