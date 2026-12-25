#!/usr/bin/env python3
"""Independent synthetic acceptance checks for R1 contraction and center state."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from verification_paths import ROOT, plan_sources
import platform
import sys
import tempfile

import torch

from r1_reference import R1AReference, R1Config, rms
from r1_progressive import (
    R1ProgressiveConfig, R1ProgressiveReference,
    target_candidate_count, select_next_candidates, ema_center_update,
)
from verify_r1_reference import close, must_fail, require, validate_routes


HERE = Path(__file__).resolve().parent
SEED = 610604


def configuration(variant="R1-B", tiny=False):
    values = {"variant":variant, "contraction":variant in ("R1-B","R1-C"),
              "rho":0.75 if variant=="R1-B" else 0.5 if variant=="R1-C" else None,
              "stage_lengths":(1,)*12 if variant=="R0" else (4,4,4)}
    if tiny:
        values.update(dim=8,heads=2,ffn_dim=16,num_centers=4,block_size=4,halo=2,k_min=2,
                      stage_lengths=(1,)*4 if variant=="R0" else (2,2))
    return R1ProgressiveConfig(**values)


def clone_state(model):
    return {k:v.clone() for k,v in model.state_dict().items()}


def equal_state(model, state):
    require(all(torch.equal(v,model.state_dict()[k]) for k,v in state.items()),"model state unexpectedly changed")


def test_selection():
    initial=torch.tensor([[1,11,12,13,48]])
    schedules={}
    for rho, expected in ((0.75,[48,36,27,21]),(0.5,[48,24,12,12])):
        counts=[target_candidate_count(initial,l,rho,12) for l in range(4)]
        require([int(c[0,-1]) for c in counts]==expected,"M48 schedule")
        require(all(torch.equal(c[0,:3],initial[0,:3]) for c in counts),"below-floor capacity changed")
        require([int(c[0,3]) for c in counts]==[13,12,12,12],"true M13 schedule")
        schedules[str(rho)]=expected
    candidates=torch.tensor([[[7,3,5,1,-1]]]).expand(1,8,-1).clone()
    scores=torch.full((1,8,5,2),0.25,requires_grad=True)
    # Invalid padded score is intentionally large: it must never enter selection.
    with torch.no_grad():
        scores[:,:,4]=100
    selected=select_next_candidates(candidates,scores,torch.full((1,8),2,dtype=torch.long))
    require(selected[0,0].tolist()==[3,1],"ties must select smallest IDs, then store in stage order")
    require(not selected.requires_grad and selected.dtype==torch.long,"hard selection must be detached integer identities")
    # Mean of heads selects 5 then 3, stored as 3,5. Max-head selection would differ.
    with torch.no_grad():
        scores[:,:,:4]=torch.tensor([[0.8,0.0],[0.1,0.8],[0.1,0.9],[0.0,0.0]])
    selected2=select_next_candidates(candidates,scores,torch.full((1,8),2,dtype=torch.long))
    require(selected2[0,0].tolist()==[3,5],"selection is not using across-head mean")
    require(select_next_candidates(candidates,scores,torch.full((1,8),4,dtype=torch.long)) is candidates,
            "unchanged capacity should reuse identities directly")
    require(7 not in selected2[0,7].tolist(),"self identity is being forcibly retained")
    return {"M48_schedules":schedules,"ties_stage_storage":selected[0,0].tolist(),"head_mean_selection":selected2[0,0].tolist()}


def test_a_regression(generator):
    original=R1AReference(R1Config(),allow_debug_centers=True)
    progressive=R1ProgressiveReference(configuration("R1-A"),allow_debug_centers=True)
    for name,value in original.state_dict().items():
        require(torch.equal(value,progressive.state_dict()[name]),f"shared initial value differs: {name}")
    image=torch.rand(1,3,5,7,generator=generator,requires_grad=True)
    old=original(image)
    new,trace=progressive(image,diagnostics=True)
    error=close(new,old,atol=0,rtol=0)
    ga=torch.autograd.grad(old.square().mean(),image)[0]
    gb=torch.autograd.grad(new.square().mean(),image)[0]
    gradient_error=close(ga,gb,atol=0,rtol=0)
    require(sum(trace["selection_calls"])==0,"A performs useless selection")
    return {"output_max_abs_error":error,"input_gradient_max_abs_error":gradient_error}


def test_model_contraction(generator):
    reports={}
    for variant,expected in (("R1-B",[48,36,27,21]),("R1-C",[48,24,12,12])):
        config=configuration(variant)
        model=R1ProgressiveReference(config,allow_debug_centers=True)
        with torch.no_grad():
            model.centers.copy_(model.centers[:,:1].expand_as(model.centers))
        image=torch.rand(1,3,1,80,generator=generator,requires_grad=True)
        output,trace=model(image,diagnostics=True)
        require(output.shape==(1,3,4,320),"wrong SR shape")
        require(len(trace["routes"])==3,"wrong number of refreshes")
        actual=[]
        for s,route in enumerate(trace["routes"]):
            validate_routes(route,config)
            query=int((route.lengths[0]==48).nonzero()[0])
            stages=trace["layer_candidates"][s]
            count=[int((item[0,query]>=0).sum()) for item in stages]
            require(count==expected,"model does not really shrink M48 candidates")
            require(torch.equal(stages[0],route.candidates),"stage did not reset initial candidates")
            for l,item in enumerate(stages):
                target=target_candidate_count(route.lengths,l,config.rho,config.k_min)
                require(torch.equal((item>=0).sum(-1),target),"per-query actual capacity differs")
                for q in range(80):
                    ids=item[0,q][item[0,q]>=0].tolist()
                    initial=route.candidates[0,q][route.candidates[0,q]>=0].tolist()
                    require(len(ids)==len(set(ids)),"duplicate candidate")
                    require(ids==[i for i in initial if i in set(ids)],"stage storage order changed")
                    if l:
                        previous=set(stages[l-1][0,q].tolist())
                        require(set(ids)<=previous,"candidates are not nested")
            actual.append(count)
        dense,_=model(image,diagnostics=True,backend="dense",fixed_candidates=trace["layer_candidates"])
        output_error=close(output,dense)
        target=torch.rand(output.shape,generator=generator)
        variables=[image]+list(model.parameters())
        gs=torch.autograd.grad((output-target).square().mean(),variables)
        gd=torch.autograd.grad((dense-target).square().mean(),variables)
        grad_error=max(close(a,b,atol=4e-7,rtol=4e-4) for a,b in zip(gs,gd))
        require(all(torch.isfinite(g).all() for g in gs),"nonfinite contraction gradients")
        require(all(float(g.norm())>0 for g in gs),"lost continuous gradient path")
        reports[variant]={"stage_M48_schedules":actual,"selection_calls":trace["selection_calls"],
                          "output_max_abs_error":output_error,"gradient_max_abs_error":grad_error}
    # Same weights and input: a new next-layer choice cannot change current AV.
    a=R1ProgressiveReference(configuration("R1-A",tiny=True),allow_debug_centers=True)
    c=R1ProgressiveReference(configuration("R1-C",tiny=True),allow_debug_centers=True)
    current_outputs={}
    hooks=[]
    for name,model in (("A",a),("C",c)):
        def capture(_module,_inputs,result,key=name):
            current_outputs[key]=result[0].detach().clone() if isinstance(result,tuple) else result.detach().clone()
        hooks.append(model.stages[0][0].register_forward_hook(capture))
    image=torch.rand(1,3,3,5,generator=generator)
    a(image); c(image)
    for hook in hooks:
        hook.remove()
    reports["current_AV_max_abs_error"]=close(current_outputs["A"],current_outputs["C"],atol=0,rtol=0)
    r0=R1ProgressiveReference(configuration("R0",tiny=True),allow_debug_centers=True)
    _,trace=r0(image,diagnostics=True)
    require(len(trace["routes"])==4 and all(len(s)==1 for s in trace["layer_candidates"]),"R0 must refresh every layer")
    require(sum(trace["selection_calls"])==0,"R0 performs useless selection")
    reports["R0_refresh_count"]=len(trace["routes"])
    return reports


def test_ema_guards():
    centers=torch.tensor([[1.,0],[1.,0],[1.,0],[1.,0]])
    sums=torch.tensor([[0.,0],[0.,0],[-2.,0],[0.,1]])
    counts=torch.tensor([0,2,2,2])
    saved=centers.clone()
    updated,report=ema_center_update(centers,sums,counts,0.5,1e-6)
    close(updated[:3],saved[:3],atol=0,rtol=0)
    expected=torch.tensor([0.5,0.25]); expected/=expected.norm()
    close(updated[3],expected,atol=1e-7,rtol=0)
    require(report["reasons"]==dict(updated=1,empty=1,near_zero_mean=1,near_zero_combination=1),"EMA guards")
    require(torch.equal(centers,saved),"EMA helper mutated input")
    require(not torch.allclose(updated[3],torch.tensor([2**-0.5,2**-0.5])),"mean incorrectly normalized before EMA")
    invalid=sums.clone(); invalid[3,1]=float("nan")
    must_fail(lambda:ema_center_update(centers,invalid,counts,0.5,1e-6),"EMA accepted NaN")
    return {"guard_counts":report["reasons"],"unnormalized_mean_result":updated[3].tolist()}


def pending_equal(a,b):
    require(a["events"]==b["events"] and a["attempt_id"]==b["attempt_id"],"pending identity changed")
    for key in ("snapshot","sums","counts"):
        require(torch.equal(a[key],b[key]),f"pending {key} changed")


def test_transactions(generator):
    model=R1ProgressiveReference(configuration(tiny=True),allow_debug_centers=True)
    image=torch.rand(2,3,3,5,generator=generator)
    before=clone_state(model)
    model.begin_update("step-1")
    output=model(image,collect_event="micro-0")
    first=model.pending_statistics()
    require(len(first["events"])==1 and first["counts"].sum()==2*30,"image slots/token multiplicity lost")
    # Check sums/counts directly from original actual route observations.
    _,trace=model(image,diagnostics=True)
    for s,route in enumerate(trace["routes"]):
        expected_sum=torch.zeros_like(model.centers[s]); expected_count=torch.zeros_like(first["counts"][s])
        for b in range(2):
            for i in range(15):
                if route.valid_direction[b,i]:
                    p=int(route.assignment[b,i]); expected_sum[p]+=route.directions[b,i]; expected_count[p]+=1
        close(first["sums"][s],expected_sum,atol=2e-6,rtol=2e-6)
        require(torch.equal(first["counts"][s],expected_count),"true-event statistics mismatch")
    # Same event recomputation: no double counting; a new event repeats all observations.
    model(image,collect_event="micro-0")
    pending_equal(first,model.pending_statistics())
    model(image,collect_event="micro-1")
    second=model.pending_statistics()
    close(second["sums"],first["sums"]*2,atol=0,rtol=0)
    require(torch.equal(second["counts"],first["counts"]*2),"different events wrongly deduplicated")
    model.eval()
    model(image); model(image,diagnostics=True)
    pending_equal(second,model.pending_statistics())
    model.train()
    output.square().mean().backward()
    equal_state(model,before)
    must_fail(lambda:model.finish_update(success=True),"commit allowed without completed-backward declaration")
    expected,_=ema_center_update(before["centers"],second["sums"],second["counts"],model.config.center_beta,model.config.direction_tau)
    # Exercise one real optimizer step solely as a transaction integration check.
    optimizer=torch.optim.SGD(model.parameters(),lr=1e-5)
    optimizer.step()
    committed=model.finish_update(success=True,backward_complete=True)
    close(model.centers,expected,atol=0,rtol=0)
    require(model.pending_statistics() is None,"successful commit did not clear statistics")
    must_fail(lambda:model.finish_update(success=True,backward_complete=True),"double commit allowed")
    after=clone_state(model)
    model.begin_update("step-fail")
    model(image,collect_event="micro-0")
    model.finish_update(success=False)
    equal_state(model,after)
    require(model.pending_statistics() is None,"failed step retained observations")
    model.begin_update("retry")
    require(not model.pending_statistics()["events"] and model.pending_statistics()["counts"].sum()==0,"retry is not clean")
    model(image,collect_event="micro-0")
    must_fail(lambda:model(image[:1],collect_event="micro-0"),"same event accepted different slots")
    require(model.pending_statistics() is None,"failed event retained attempt")
    model.begin_update("diagnostic-error")
    model(image,collect_event="valid")
    pending=model.pending_statistics()
    bad=image.clone(); bad[0,0,0,0]=float("nan")
    must_fail(lambda:model(bad,diagnostics=True),"NaN diagnostic accepted")
    pending_equal(pending,model.pending_statistics())
    must_fail(lambda:model(bad,collect_event="bad"),"NaN collection accepted")
    require(model.pending_statistics() is None,"forward failure did not abort")
    # Accumulating two real backward microbatches agrees with one batched event.
    full=R1ProgressiveReference(configuration(tiny=True),allow_debug_centers=True)
    split=R1ProgressiveReference(configuration(tiny=True),allow_debug_centers=True)
    full.begin_update("batch"); split.begin_update("microbatches")
    accumulated_image=torch.cat((image,torch.rand(1,3,3,5,generator=generator)),dim=0)
    full(accumulated_image,collect_event="all").square().mean().backward()
    for index,(start,end) in enumerate(((0,2),(2,3))):
        (split(accumulated_image[start:end],collect_event=f"micro-{index}").square().mean()*((end-start)/3)).backward()
    pf,ps=full.pending_statistics(),split.pending_statistics()
    require(torch.equal(pf["counts"],ps["counts"]),"microbatch counts differ")
    accumulation_error=close(pf["sums"],ps["sums"],atol=3e-6,rtol=3e-6)
    gradient_error=max(close(a.grad,b.grad,atol=2e-7,rtol=3e-4) for a,b in zip(full.parameters(),split.parameters()))
    full.abort_update(); split.abort_update()
    # Activation-checkpoint replay may run forward again; event identity counts once.
    from torch.utils.checkpoint import checkpoint
    recompute=R1ProgressiveReference(configuration(tiny=True),allow_debug_centers=True)
    recompute.begin_update("checkpoint-replay")
    replay_input=image[:1].clone().requires_grad_()
    calls=[]
    def forward_event(x):
        calls.append(1)
        return recompute(x,collect_event="replayed")
    replay_output=checkpoint(forward_event,replay_input,use_reentrant=True)
    snapshot=recompute.pending_statistics()
    replay_output.square().mean().backward()
    require(len(calls)==2,"activation checkpoint did not replay")
    pending_equal(snapshot,recompute.pending_statistics())
    recompute.abort_update()
    return {"events_committed":committed["events"],"total_observations":int(second["counts"].sum()),
            "center_update_max_abs_error":float((model.centers-expected).abs().max()),
            "actual_SGD_steps":1,"scope":"one synthetic SGD step, explicit success attestation; no scheduler/DDP/AMP integration",
            "microbatch_sum_max_abs_error":accumulation_error,"microbatch_gradient_max_abs_error":gradient_error,
            "microbatch_sizes":[2,1],
            "activation_checkpoint_forward_calls":len(calls),
            "recomputation_and_failure_checks":"passed"}


def test_bootstrap(generator):
    config=configuration("R1-C",tiny=True)
    model=R1ProgressiveReference(config,allow_debug_centers=True)
    refs=[("synthetic:A/crop=full/transform=identity",torch.rand(1,3,3,5,generator=generator)),
          ("synthetic:B/crop=full/transform=identity",torch.rand(1,3,1,3,generator=generator))]
    original=clone_state(model)
    metadata=model.bootstrap_centers(refs,source="debug-synthetic",manifest={"purpose":"synthetic correctness","preprocessing":"RGB [0,1]; no crop"},seed=610605)
    require(model.center_provenance["source"]=="debug-synthetic","synthetic data promoted to training source")
    require(all(v["replaced"]==4 for v in metadata["stages"]),"valid references not sampled")
    # Reconstruct each selected direction from the established shallower path.
    # Forward pre-hook on first current-stage Q sees RMS(F_entry) before routing use.
    captured={}
    hooks=[]
    for s,stage in enumerate(model.stages):
        def capture(_m,inputs,key=s): captured[key]=inputs[0].detach().clone()
        hooks.append(stage[0].q.register_forward_pre_hook(capture))
    per_sample={}
    with torch.no_grad():
        for sample_id,image in refs:
            model(image)
            per_sample[sample_id]={s:value.clone() for s,value in captured.items()}
    for hook in hooks: hook.remove()
    max_error=0.0
    for s,record in enumerate(metadata["stages"]):
        identities=record["selected_identities"]
        require(len({tuple(x) for x in identities})==len(identities),"bootstrap duplicates identity")
        for p,(sample_id,token) in enumerate(identities):
            direction=per_sample[sample_id][s][0,token]; direction=direction/direction.norm()
            max_error=max(max_error,close(model.centers[s,p],direction,atol=1e-7,rtol=1e-6))
    replay=R1ProgressiveReference(config,allow_debug_centers=True)
    metadata2=replay.bootstrap_centers(refs,source="debug-synthetic",manifest={"purpose":"synthetic correctness","preprocessing":"RGB [0,1]; no crop"},seed=610605)
    close(replay.centers,model.centers,atol=0,rtol=0)
    require(metadata==metadata2,"bootstrap provenance is not reproducible")
    for name,value in model.named_parameters():
        require(torch.equal(value,original[name]),"bootstrap changed parameters")
    model.eval()
    must_fail(lambda:model.bootstrap_centers(refs,source="debug-synthetic",manifest={"x":1},seed=1),"inference bootstrap allowed")
    model.train()
    must_fail(lambda:model.bootstrap_centers(refs,source="debug-synthetic",manifest={"x":1},seed=1),"established centers reinitialized")
    # One nonzero identity: retain P-1 temporary centers and state the reason.
    tiny=R1ProgressiveReference(config,allow_debug_centers=True)
    temporary=tiny.centers.clone()
    shortage=tiny.bootstrap_centers([("one",torch.full((1,3,1,1),0.5))],source="debug-synthetic",manifest={"purpose":"shortage"},seed=1)
    require(all(x["replaced"]==1 and x["retained"]==3 for x in shortage["stages"]),"shortage replacement count")
    close(tiny.centers[:,1:],temporary[:,1:],atol=0,rtol=0)
    empty=R1ProgressiveReference(config,allow_debug_centers=True)
    initial=empty.centers.clone()
    empty_meta=empty.bootstrap_centers([("zero",torch.zeros(1,3,1,1))],source="debug-synthetic",manifest={"purpose":"no valid directions"},seed=1)
    require(all(r["eligible"]==0 and r["replaced"]==0 for r in empty_meta["stages"]),"directionless bootstrap sampled fake directions")
    close(empty.centers,initial,atol=0,rtol=0)
    # Whole bootstrap is atomic if a later stage fails after shallow replacement.
    failure=R1ProgressiveReference(config,allow_debug_centers=True)
    prior=clone_state(failure)
    def fail_layer(*_): raise RuntimeError("injected deeper-stage bootstrap failure")
    hook=failure.stages[0][0].q.register_forward_pre_hook(fail_layer)
    must_fail(lambda:failure.bootstrap_centers(refs,source="debug-synthetic",manifest={"x":1},seed=1),"injected failure ignored")
    hook.remove()
    equal_state(failure,prior)
    require(failure.center_provenance["bootstrap"] is None and not failure.bootstrap_rng,"bootstrap failure kept partial metadata")
    return {"selected_direction_max_abs_error":max_error,"metadata":metadata,"shortage":shortage,
            "replay_exact":True,"deeper_failure_rollback":True,"zero_eligible_retains_centers":True},model


def test_checkpoints(model,generator,output_dir):
    image=torch.rand(1,3,3,5,generator=generator)
    model.eval()
    with torch.no_grad(): before=model(image)
    checkpoint=output_dir/"r1_progressive_debug.pt"
    model.save_checkpoint(checkpoint)
    restored=R1ProgressiveReference.load_checkpoint(checkpoint,allow_debug_centers=True).eval()
    with torch.no_grad(): error=close(restored(image),before,atol=0,rtol=0)
    require(restored.config==model.config and restored.center_provenance==model.center_provenance,"checkpoint lost provenance/config")
    must_fail(lambda:R1ProgressiveReference.load_checkpoint(checkpoint),"synthetic centers accepted silently")
    model.train(); model.begin_update("pending")
    model(image,collect_event="micro")
    must_fail(lambda:model.save_checkpoint(output_dir/"invalid.pt"),"pending transaction checkpoint accepted")
    model.abort_update()
    with tempfile.TemporaryDirectory(prefix="r1-progressive-check-") as directory:
        for missing in ("centers","centers_reference_initialized"):
            data=torch.load(checkpoint,weights_only=True); del data["state_dict"][missing]
            path=Path(directory)/"broken.pt"; torch.save(data,path)
            must_fail(lambda:R1ProgressiveReference.load_checkpoint(path,allow_debug_centers=True),"missing center state accepted")
        for missing in ("center_provenance","bootstrap_rng"):
            data=torch.load(checkpoint,weights_only=True); del data[missing]
            path=Path(directory)/"broken.pt"; torch.save(data,path)
            must_fail(lambda:R1ProgressiveReference.load_checkpoint(path,allow_debug_centers=True),"missing provenance accepted")
        data=torch.load(checkpoint,weights_only=True)
        del data["center_provenance"]["bootstrap"]["stages"][0]["selected_identities"]
        path=Path(directory)/"missing-identities.pt"; torch.save(data,path)
        must_fail(lambda:R1ProgressiveReference.load_checkpoint(path,allow_debug_centers=True),"missing sampled identities accepted")
    return {"output_max_abs_error":error,"pending_checkpoint_rejected":True,"synthetic_source_guard":True,
            "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


def test_sizes_batch_and_zero(generator):
    result=[]
    for variant in ("R1-B","R1-C"):
        for scale in (2,3,4):
            model=R1ProgressiveReference(replace(configuration(variant,tiny=True),scale=scale),allow_debug_centers=True).eval()
            with torch.no_grad():
                for height,width in ((1,1),(1,7),(5,1),(3,5)):
                    image=torch.rand(2,3,height,width,generator=generator)
                    output,trace=model(image,diagnostics=True)
                    require(output.shape==(2,3,scale*height,scale*width),"incorrect scale/size output")
                    for b in range(2):
                        single,one=model(image[b:b+1],diagnostics=True)
                        close(output[b:b+1],single)
                        for s in range(2):
                            for l in range(2):
                                rows=trace["layer_candidates"][s][l][b]
                                solo=one["layer_candidates"][s][l][0]
                                for i in range(height*width):
                                    require(torch.equal(rows[i][rows[i]>=0],solo[i][solo[i]>=0]),"batch-dependent candidate selection")
            result.append({"variant":variant,"scale":scale,"shapes_checked":4})
    zero_results={}
    for variant in ("R1-B","R1-C"):
        model=R1ProgressiveReference(configuration(variant),allow_debug_centers=True)
        x=torch.zeros(1,3,1,1,requires_grad=True)
        y=model(x)
        grads=torch.autograd.grad((y-0.5).square().mean(),[x]+list(model.parameters()))
        require(all(torch.isfinite(g).all() for g in grads),"nonfinite zero-input gradient")
        zero_results[variant]=float(grads[0].abs().max())
    return {"shape_matrix":result,"zero_input_gradient_max_abs":zero_results,"stability_claim":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=HERE/"artifacts")
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    generator=torch.Generator(device="cpu").manual_seed(SEED)
    checks={}
    jobs=[("selection_rules",test_selection),
          ("A_regression",lambda:test_a_regression(generator)),
          ("model_contraction",lambda:test_model_contraction(generator)),
          ("ema_guards",test_ema_guards),
          ("center_transactions",lambda:test_transactions(generator)),
          ("sizes_batch_and_zero",lambda:test_sizes_batch_and_zero(generator))]
    for name,action in jobs:
        checks[name]=action()
        print(f"PASS {name}",flush=True)
    checks["bootstrap"],model=test_bootstrap(generator)
    print("PASS bootstrap",flush=True)
    checks["checkpoints"]=test_checkpoints(model,generator,args.output_dir)
    print("PASS checkpoints",flush=True)
    for variant in ("R0","R1-A","R1-B","R1-C"):
        path=HERE/(variant.lower().replace("-","_")+"_progressive_debug.json")
        path.write_text(json.dumps(configuration(variant).to_dict(),indent=2)+"\n")
    report={"status":"passed","scope":"R1 progressive synthetic CPU FP32 correctness; no quality/performance claims",
            "environment":{"python":sys.version,"torch":str(torch.__version__),"platform":platform.platform(),
                           "executable":sys.executable,"device":"cpu","dtype":"float32","threads":1},
            "synthetic_seed":SEED,"synthetic_rng_final_state":generator.get_state().tolist(),"checks":checks,
            "limitations":["synthetic inputs and bootstrap only", "one SGD integration check is not formal training",
                           "no AMP/DDP/optimizer-resume integration", "R2 not implemented", "near-zero stability not established"],
            "source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             (HERE/"device_ops.py",HERE/"r1_reference.py",HERE/"r1_progressive.py",HERE/"verify_r1_reference.py",Path(__file__).resolve(),
                              *plan_sources("方法方案V1.md", "review/初始化与中心状态衔接分析.md"),
                              *sorted(HERE.glob("*_progressive_debug.json")))}}
    path=args.output_dir/"r1_progressive_verification.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(f"PASS R1 progressive correctness; report: {path}")


if __name__=="__main__":
    main()
