#!/usr/bin/env python3
"""Synthetic CPU/FP32 R2 geometry, information-flow, gradient and state checks."""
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
import torch.nn.functional as F

from r1_reference import rms
from r1_progressive import R1ProgressiveConfig, R1ProgressiveReference, ema_center_update
from r2_reference import R2Config, R2Reference, CoarseContext
from verify_r1_reference import close, must_fail, require
from verify_r1_progressive import clone_state, equal_state, pending_equal


HERE=Path(__file__).resolve().parent
SEED=610606


def config(variant="R1-B",tiny=False):
    overrides={}
    if tiny:
        overrides=dict(dim=8,heads=2,ffn_dim=16,num_centers=4,block_size=4,halo=2,k_min=2,
                       coarse_dim=4,stage_lengths=(1,)*4 if variant=="R0" else (2,2))
    return R2Config.for_variant(variant,**overrides)


def r1_config(c):
    values=c.to_dict()
    wanted=set(R1ProgressiveConfig().to_dict())
    values={key:value for key,value in values.items() if key in wanted}
    values["method_version"]="V1-R1-progressive-reference-1"
    return R1ProgressiveConfig.from_dict(values)


def manual_pool(feature,r):
    """Independent explicit cells: replicated boundary values participate in mean."""
    b,d,h,w=feature.shape
    hp,wp=math.ceil(h/r)*r,math.ceil(w/r)*r
    result=feature.new_empty(b,d,hp//r,wp//r)
    for y in range(hp//r):
        for x in range(wp//r):
            values=[feature[:,:,min(y*r+dy,h-1),min(x*r+dx,w-1)] for dy in range(r) for dx in range(r)]
            result[:,:,y,x]=torch.stack(values).mean(0)
    return result


def manual_bilinear(coarse,height,width,r):
    """Half-pixel coordinate oracle at original positions, edge-center extension."""
    b,d,hc,wc=coarse.shape
    output=coarse.new_empty(b,d,height,width)
    for y in range(height):
        uy=(y+0.5)/r-0.5; lo_y=math.floor(uy); fy=uy-lo_y
        y0=max(0,min(hc-1,lo_y)); y1=max(0,min(hc-1,lo_y+1))
        for x in range(width):
            ux=(x+0.5)/r-0.5; lo_x=math.floor(ux); fx=ux-lo_x
            x0=max(0,min(wc-1,lo_x)); x1=max(0,min(wc-1,lo_x+1))
            output[:,:,y,x]=(1-fy)*((1-fx)*coarse[:,:,y0,x0]+fx*coarse[:,:,y0,x1])+fy*((1-fx)*coarse[:,:,y1,x0]+fx*coarse[:,:,y1,x1])
    return output


def test_geometry(generator):
    records=[]
    for r in (2,3):
        c=replace(config(tiny=True),coarse_scale=r)
        module=CoarseContext(c)
        # Module construction alone may use framework init; explicitly seed values for this oracle.
        with torch.no_grad():
            for p in module.parameters(): p.copy_(torch.rand(p.shape,generator=generator)*0.4-0.2)
        for h,w in ((1,1),(1,5),(5,1),(3,5),(4,6),(7,8)):
            feature=torch.randn(1,c.dim,h,w,generator=generator,requires_grad=True)
            actual,trace=module(feature,diagnostics=True)
            pooled=manual_pool(feature,r)
            close(trace["pooled"],pooled,atol=1e-7,rtol=1e-6)
            compressed=F.conv2d(pooled,module.down.weight)
            spatial=F.conv2d(F.pad(compressed,(1,1,1,1),mode="replicate"),module.dw.weight,groups=c.coarse_dim)
            coarse=F.conv2d(F.gelu(spatial,approximate="none"),module.up.weight)
            aligned=manual_bilinear(coarse,h,w,r)
            expected=aligned/torch.sqrt(aligned.square().mean(dim=1,keepdim=True)+c.rms_epsilon)
            err=close(actual,expected,atol=3e-6,rtol=3e-5)
            close(trace["aligned"],aligned,atol=1e-7,rtol=1e-5)
            require(actual.shape==feature.shape,"coarse alignment added/dropped fine queries")
            if h%r or w%r:
                wrong=F.interpolate(coarse,size=(h,w),mode="bilinear",align_corners=False)
                wrong_difference=float((aligned.detach()-wrong.detach()).abs().max())
            else: wrong_difference=0.0
            probe=torch.randn(actual.shape,generator=generator)
            ga=torch.autograd.grad((actual*probe).sum(),feature,retain_graph=True)[0]
            ge=torch.autograd.grad((expected*probe).sum(),feature)[0]
            gradient_error=close(ga,ge,atol=1e-5,rtol=5e-5)
            records.append(dict(r=r,size=[h,w],output_error=err,gradient_error=gradient_error,
                                direct_to_HW_alignment_difference=wrong_difference))
    require(any(row["direct_to_HW_alignment_difference"]>1e-4 for row in records),"nondivisible interpolation error not exercised")
    return records


def test_shared_weights_and_parameters(generator):
    c=config(); model=R2Reference(c,allow_debug_centers=True)
    base=R1ProgressiveReference(r1_config(c),allow_debug_centers=True)
    for name,value in base.state_dict().items():
        require(torch.equal(value,model.state_dict()[name]),f"shared role initialization drift: {name}")
    added=sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters())
    expected=len(c.stage_lengths)*(2*c.dim*c.coarse_dim+9*c.coarse_dim)+sum(c.stage_lengths)
    require(added==expected==7572,"incorrect R2 added parameter count")
    for s,stage in enumerate(model.stages):
        for layer in stage:
            close(layer.gate_logit.sigmoid(),torch.tensor(c.gate_init),atol=1e-7,rtol=0)
            require(layer.gate_logit.numel()==1,"gate is not scalar")
    for coarse in model.coarse:
        for module in (coarse.down,coarse.dw,coarse.up):
            bound=1/math.sqrt(math.prod(module.weight.shape[1:]))
            require(module.bias is None and module.weight.detach().abs().max()<=bound,"coarse fan-in/bias differs")
        require(coarse.up.weight.detach().abs().max()>0.1/math.sqrt(c.coarse_dim),"coarse output incorrectly residual-scaled")
    global_rng=torch.get_rng_state().clone()
    duplicate=R2Reference(c,allow_debug_centers=True)
    require(torch.equal(global_rng,torch.get_rng_state()),"R2 constructor consumes global RNG")
    equal_state(duplicate,clone_state(model))
    image=torch.rand(1,3,5,7,generator=generator,requires_grad=True)
    base_output=base(image)
    disabled,trace=model(image,diagnostics=True,disable_context=True)
    error=close(disabled,base_output,atol=0,rtol=0)
    ga=torch.autograd.grad(disabled.square().mean(),image)[0]
    gb=torch.autograd.grad(base_output.square().mean(),image)[0]
    gradient_error=close(ga,gb,atol=2e-8,rtol=2e-5)
    require(sum(trace["context_call_counts"])==0,"disabled path still generates context")
    must_fail(lambda:model(image,disable_context=True),"context bypass allowed as silent ordinary inference")
    return dict(total_parameters=sum(p.numel() for p in model.parameters()),added_parameters=added,
                disabled_output_error=error,disabled_input_gradient_max_abs_error=gradient_error,common_initialization_exact=True)


def test_information_flow_and_gradients(generator):
    c=config("R1-C",tiny=True)
    model=R2Reference(c,allow_debug_centers=True)
    seen={}; coarse_calls=[0]*len(model.stages); handles=[]
    for s,coarse in enumerate(model.coarse):
        def coarse_hook(_m,_i,_o,s=s): coarse_calls[s]+=1
        handles.append(coarse.register_forward_hook(coarse_hook))
        for l,layer in enumerate(model.stages[s]):
            def layer_input(_m,inputs,s=s,l=l): seen[(s,l,"F")]=inputs[0]
            handles.append(layer.register_forward_pre_hook(layer_input))
            for role in ("q","k","v"):
                def projection_input(_m,inputs,s=s,l=l,role=role): seen[(s,l,role)]=inputs[0]
                handles.append(getattr(layer,role).register_forward_pre_hook(projection_input))
    image=torch.rand(1,3,5,7,generator=generator,requires_grad=True)
    output,trace=model(image,diagnostics=True)
    for handle in handles: handle.remove()
    require(coarse_calls==[1]*len(model.stages),"context not generated exactly once per stage")
    require(trace["context_call_counts"]==coarse_calls,"trace generation counts incorrect")
    for s,stage in enumerate(model.stages):
        context=trace["contexts"][s]
        require(context.requires_grad,"stage context detached")
        for l,layer in enumerate(stage):
            tokens=seen[(s,l,"F")].flatten(2).transpose(1,2)
            g=layer.gate_logit.sigmoid()
            expected=rms(tokens,c.rms_epsilon)+g*context.flatten(2).transpose(1,2)
            close(seen[(s,l,"q")],expected,atol=0,rtol=0)
            close(seen[(s,l,"k")],expected,atol=0,rtol=0)
            close(seen[(s,l,"v")],tokens,atol=0,rtol=0)
        close(trace["entry_relations"][s],seen[(s,0,"q")],atol=0,rtol=0)
    dense,_=model(image,diagnostics=True,backend="dense",fixed_candidates=trace["layer_candidates"])
    output_error=close(output,dense)
    target=torch.rand(output.shape,generator=generator)
    parameters=list(model.named_parameters())
    variables=[image]+[p for _,p in parameters]
    loss=(output-target).square().mean()
    sparse_grads=torch.autograd.grad(loss,variables,retain_graph=True)
    dense_grads=torch.autograd.grad((dense-target).square().mean(),variables)
    gradient_error=max(close(a,b,atol=5e-7,rtol=5e-4) for a,b in zip(sparse_grads,dense_grads))
    gradients={name:float(g.norm()) for (name,_),g in zip(parameters,sparse_grads[1:])}
    require(all(torch.isfinite(g).all() for g in sparse_grads),"nonfinite R2 gradient")
    require(all(value>0 for name,value in gradients.items() if name.startswith("coarse.") or name.endswith("gate_logit")),"coarse/gate continuous path lost")
    context_grads=torch.autograd.grad(loss,trace["contexts"],retain_graph=True)
    require(all(torch.isfinite(g).all() and g.norm()>0 for g in context_grads),"shared T gradient lost")
    # Verify manuscript equation (4-9): total adjoints at direct G uses sum at T.
    flat_relations=[g for stage in trace["layer_relations"] for g in stage]
    relation_grads=torch.autograd.grad(loss,flat_relations,retain_graph=True)
    cursor=0; context_adjoint_error=0.0; gate_adjoint_error=0.0
    for s,stage in enumerate(model.stages):
        accumulated=torch.zeros_like(trace["contexts"][s])
        t=trace["contexts"][s].flatten(2).transpose(1,2)
        for l,layer in enumerate(stage):
            adjoint=relation_grads[cursor];cursor+=1
            gate=layer.gate_logit.sigmoid()
            accumulated+=gate*adjoint.transpose(1,2).reshape_as(accumulated)
            expected_gate=gate*(1-gate)*(adjoint*t).sum()
            actual_gate=sparse_grads[1+[name for name,_ in parameters].index(f"stages.{s}.{l}.gate_logit")]
            gate_adjoint_error=max(gate_adjoint_error,close(actual_gate,expected_gate,atol=1e-9,rtol=1e-4))
        context_adjoint_error=max(context_adjoint_error,close(context_grads[s],accumulated,atol=1e-9,rtol=1e-4))
    # With zero scalar diagnostic all paths multiplying T vanish; no bogus learning via hard routing.
    zero,ztrace=model(image,diagnostics=True,gate_override=0.0)
    base=R1ProgressiveReference(r1_config(c),allow_debug_centers=True)
    close(zero,base(image),atol=0,rtol=0)
    zero_coarse=torch.autograd.grad(zero.square().mean(),list(model.coarse.parameters()),allow_unused=True)
    require(all(g is None or torch.count_nonzero(g)==0 for g in zero_coarse),"zero multiplier leaves unexpected coarse gradient")
    return dict(output_max_abs_error=output_error,gradient_max_abs_error=gradient_error,coarse_calls=coarse_calls,
                gradient_l2=gradients,context_gradient_l2=[float(g.norm()) for g in context_grads],
                context_adjoint_formula_max_abs_error=context_adjoint_error,gate_adjoint_formula_max_abs_error=gate_adjoint_error,
                zero_gate_R1_output_exact=True,zero_gate_coarse_gradient_zero=True,
                layer_magnitudes=trace["layers"])


def test_routing_fallback(generator):
    # Inject exact cancellation using a diagnostic gate=1: G=U+(-U)=0.
    c=replace(config(tiny=True),stage_lengths=(2,))
    model=R2Reference(c,allow_debug_centers=True)
    def cancel(_m,inputs,_output):
        fine=inputs[0]
        return -rms(fine.flatten(2).transpose(1,2),c.rms_epsilon).transpose(1,2).reshape_as(fine)
    hook=model.coarse[0].register_forward_hook(cancel)
    image=torch.rand(1,3,3,5,generator=generator)
    output,trace=model(image,diagnostics=True,gate_override=1.0)
    hook.remove()
    require(torch.count_nonzero(trace["entry_relations"][0])==0,"cancellation not exercised")
    require(torch.count_nonzero(trace["layer_relations"][0][0])==0,"Q/K quietly use fallback U")
    with torch.no_grad():
        u=rms(model.shallow(image).flatten(2).transpose(1,2),c.rms_epsilon)
        expected=u/u.norm(dim=-1,keepdim=True)
    close(trace["routes"][0].directions,expected,atol=0,rtol=0)
    require(trace["routes"][0].valid_direction.all(),"valid U fallback discarded")
    require(torch.isfinite(output).all(),"fallback output nonfinite")
    # Also exercise fallback during ordinary bootstrap/collection, not just diagnostic override.
    fallback_model=R2Reference(c,allow_debug_centers=True)
    with torch.no_grad(): fallback_model.stages[0][0].gate_logit.zero_()  # sigmoid=0.5 exactly
    def cancel_half(_m,inputs,_output):
        fine=inputs[0]
        return -2*rms(fine.flatten(2).transpose(1,2),c.rms_epsilon).transpose(1,2).reshape_as(fine)
    handle=fallback_model.coarse[0].register_forward_hook(cancel_half)
    metadata=fallback_model.bootstrap_centers([("fallback",image)],source="debug-synthetic",manifest={"purpose":"fallback injection"},seed=1)
    with torch.no_grad():
        u=rms(fallback_model.shallow(image).flatten(2).transpose(1,2),c.rms_epsilon)
        directions=u/u.norm(dim=-1,keepdim=True)
    for p,(_,i) in enumerate(metadata["stages"][0]["selected_identities"]): close(fallback_model.centers[0,p],directions[0,i],atol=0,rtol=0)
    fallback_model.begin_update("fallback")
    fallback_model(image,collect_event="actual")
    pending=fallback_model.pending_statistics()
    _,ordinary_trace=fallback_model(image,diagnostics=True)
    sums=torch.zeros_like(fallback_model.centers[0])
    assignments=ordinary_trace["routes"][0].assignment[0]
    for i in range(15): sums[int(assignments[i])]+=directions[0,i]
    close(pending["sums"][0],sums,atol=1e-6,rtol=1e-6)
    require(pending["counts"].sum()==15,"fallback valid observations not collected")
    fallback_model.abort_update(); handle.remove()
    return {"exact_G_cancellation":True,"QK_stays_G":True,"routing_uses_U":True,
            "ordinary_bootstrap_and_statistics_use_fallback":True}


def test_shapes_batches_full_models(generator):
    shapes=[]
    for scale in (2,3,4):
        model=R2Reference(replace(config(tiny=True),scale=scale),allow_debug_centers=True).eval()
        with torch.no_grad():
            for h,w in ((1,1),(1,7),(5,1),(3,5),(4,6)):
                image=torch.rand(2,3,h,w,generator=generator)
                y,trace=model(image,diagnostics=True)
                require(y.shape==(2,3,h*scale,w*scale),"shape mismatch")
                for b in range(2):
                    one,ot=model(image[b:b+1],diagnostics=True)
                    close(y[b:b+1],one)
                    for s in range(len(model.stages)):
                        require(trace["routes"][s].groups[b]==ot["routes"][s].groups[0],"cross-image routing dependence")
                shapes.append([scale,h,w])
    full={}
    for variant in ("R1-A","R1-B","R1-C"):
        model=R2Reference(config(variant),allow_debug_centers=True)
        image=torch.rand(1,3,5,7,generator=generator,requires_grad=True)
        y,trace=model(image,diagnostics=True)
        (y-0.5).square().mean().backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()),"full R2 missing/nonfinite gradients")
        full[variant]={"output_shape":list(y.shape),"parameters":sum(p.numel() for p in model.parameters()),
                       "gate_gradient_l2":[float(layer.gate_logit.grad.norm()) for stage in model.stages for layer in stage],
                       "coarse_gradient_l2":{name:float(p.grad.norm()) for name,p in model.coarse.named_parameters()}}
    # Shared stage logic must also work with a fresh coarse generator every layer.
    r0=R2Reference(config("R0",tiny=True),allow_debug_centers=True)
    _,trace=r0(torch.rand(1,3,3,5,generator=generator),diagnostics=True)
    require(trace["context_call_counts"]==[1]*4 and sum(trace["selection_calls"])==0,"R2/R0 stage frequency incorrect")
    return dict(shape_matrix=shapes,full_models=full)


def test_bootstrap_and_transactions(generator):
    c=config(tiny=True); model=R2Reference(c,allow_debug_centers=True)
    refs=[("synthetic:r2-A/full/identity",torch.rand(1,3,5,7,generator=generator)),
          ("synthetic:r2-B/full/identity",torch.rand(1,3,3,5,generator=generator))]
    source_meta=model.bootstrap_centers(refs,source="debug-synthetic",
                                       manifest={"purpose":"synthetic correctness","input":"RGB [0,1]"},seed=610607)
    require(model.center_provenance["source"]=="debug-synthetic","synthetic bootstrap source drift")
    traces={}
    with torch.no_grad():
        for sample_id,x in refs: _,traces[sample_id]=model(x,diagnostics=True)
    sampled_error=0.0
    for s,record in enumerate(source_meta["stages"]):
        for p,(sample_id,token) in enumerate(record["selected_identities"]):
            expected=traces[sample_id]["routes"][s].directions[0,token]
            sampled_error=max(sampled_error,close(model.centers[s,p],expected,atol=2e-7,rtol=2e-6))
    replay=R2Reference(c,allow_debug_centers=True)
    meta2=replay.bootstrap_centers(refs,source="debug-synthetic",
                                  manifest={"purpose":"synthetic correctness","input":"RGB [0,1]"},seed=610607)
    require(source_meta==meta2,"R2 bootstrap metadata not reproducible")
    close(model.centers,replay.centers,atol=0,rtol=0)
    image=torch.cat((refs[0][1],refs[0][1]),dim=0)
    model.begin_update("r2-step")
    original=clone_state(model)
    y=model(image,collect_event="event-0")
    pending=model.pending_statistics()
    _,trace=model(image,diagnostics=True)
    for s,route in enumerate(trace["routes"]):
        sums=torch.zeros_like(model.centers[s]); counts=torch.zeros_like(pending["counts"][s])
        for b in range(image.shape[0]):
            for i in range(image.shape[-1]*image.shape[-2]):
                if route.valid_direction[b,i]:
                    p=int(route.assignment[b,i]); sums[p]+=route.directions[b,i]; counts[p]+=1
        close(pending["sums"][s],sums,atol=3e-6,rtol=3e-6)
        require(torch.equal(pending["counts"][s],counts),"R2 actual route statistics mismatch")
    model(image,collect_event="event-0"); pending_equal(pending,model.pending_statistics())
    model(image,diagnostics=True,disable_context=True)
    model(image,diagnostics=True,gate_override=0.0)
    pending_equal(pending,model.pending_statistics())
    must_fail(lambda:model(image,diagnostics=True,collect_event="bad",disable_context=True),"diagnostic context bypass pollutes collection")
    pending_equal(pending,model.pending_statistics())
    y.square().mean().backward(); equal_state(model,original)
    expected,_=ema_center_update(model.centers,pending["sums"],pending["counts"],c.center_beta,c.direction_tau)
    optimizer=torch.optim.SGD(model.parameters(),lr=1e-5); optimizer.step()
    committed=model.finish_update(success=True,backward_complete=True)
    close(model.centers,expected,atol=0,rtol=0)
    require(model.pending_statistics() is None,"R2 successful commit left statistics")
    centers=model.centers.clone()
    model.begin_update("failure"); model(image,collect_event="retry"); model.finish_update(success=False)
    close(model.centers,centers,atol=0,rtol=0)
    # Failed later-stage bootstrap must roll back coarse-guided shallower replacements.
    fresh=R2Reference(c,allow_debug_centers=True); before=clone_state(fresh)
    def fail(*_): raise RuntimeError("injected coarse stage failure")
    handle=fresh.coarse[1].register_forward_pre_hook(fail)
    must_fail(lambda:fresh.bootstrap_centers(refs,source="debug-synthetic",manifest={"purpose":"failure"},seed=1),"bootstrap failure ignored")
    handle.remove(); equal_state(fresh,before)
    require(fresh.center_provenance["bootstrap"] is None,"failed bootstrap kept provenance")
    return dict(selected_G_direction_max_abs_error=sampled_error,bootstrap_metadata=source_meta,
                replay_exact=True,route_statistics_correct=True,diagnostics_preserve_pending=True,
                successful_commits=committed["events"],actual_SGD_steps=1,bootstrap_rollback=True),model


def test_checkpoint_and_zero(model,generator,output_dir):
    image=torch.rand(1,3,3,5,generator=generator)
    model.eval()
    with torch.no_grad(): before=model(image)
    checkpoint=output_dir/"r2_debug.pt"; model.save_checkpoint(checkpoint)
    restored=R2Reference.load_checkpoint(checkpoint,allow_debug_centers=True).eval()
    with torch.no_grad(): error=close(restored(image),before,atol=0,rtol=0)
    require(model.config==restored.config and model.center_provenance==restored.center_provenance,"R2 config/provenance lost")
    must_fail(lambda:R2Reference.load_checkpoint(checkpoint),"debug checkpoint silently accepted")
    # Test corruption without depending on envelope nesting: locate state_dict recursively.
    def state_payload(data):
        if "state_dict" in data and any(str(k).startswith("coarse.") for k in data["state_dict"]): return data
        for value in data.values():
            if isinstance(value,dict):
                found=state_payload(value)
                if found is not None:return found
        return None
    with tempfile.TemporaryDirectory(prefix="r2-corrupt-") as directory:
        for kind in ("coarse","gate","center"):
            data=torch.load(checkpoint,weights_only=True); payload=state_payload(data)
            require(payload is not None,"R2 checkpoint does not expose full state dictionary")
            key=next(name for name in payload["state_dict"] if name.startswith("coarse.") if kind=="coarse") if kind=="coarse" else (
                next(name for name in payload["state_dict"] if name.endswith("gate_logit")) if kind=="gate" else "centers")
            del payload["state_dict"][key]
            path=Path(directory)/f"missing-{kind}.pt"; torch.save(data,path)
            must_fail(lambda:R2Reference.load_checkpoint(path,allow_debug_centers=True),f"missing {kind} accepted")
    model.train(); model.begin_update("no-mid-save"); model(image,collect_event="e")
    must_fail(lambda:model.save_checkpoint(output_dir/"invalid-r2.pt"),"mid-cycle checkpoint accepted")
    model.abort_update()
    full=R2Reference(config(),allow_debug_centers=True)
    x=torch.zeros(1,3,1,1,requires_grad=True); y=full(x)
    grads=torch.autograd.grad((y-0.5).square().mean(),[x]+list(full.parameters()))
    require(all(torch.isfinite(g).all() for g in grads),"zero-input R2 gradient nonfinite")
    return dict(checkpoint_output_max_abs_error=error,missing_coarse_gate_center_rejected=True,
                zero_input_gradient_max_abs=float(grads[0].abs().max()),stability_claim=False,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=HERE/"artifacts")
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    generator=torch.Generator(device="cpu").manual_seed(SEED)
    checks={}
    jobs=[("geometry",lambda:test_geometry(generator)),
          ("shared_weights_parameters",lambda:test_shared_weights_and_parameters(generator)),
          ("information_flow_gradients",lambda:test_information_flow_and_gradients(generator)),
          ("routing_fallback",lambda:test_routing_fallback(generator)),
          ("shapes_full_models",lambda:test_shapes_batches_full_models(generator))]
    for name,action in jobs:
        checks[name]=action(); print(f"PASS {name}",flush=True)
    checks["bootstrap_transactions"],model=test_bootstrap_and_transactions(generator)
    print("PASS bootstrap_transactions",flush=True)
    checks["checkpoint_zero"]=test_checkpoint_and_zero(model,generator,args.output_dir)
    print("PASS checkpoint_zero",flush=True)
    for variant in ("R1-A","R1-B","R1-C"):
        (HERE/("r2_"+variant[-1].lower()+"_debug.json")).write_text(json.dumps(config(variant).to_dict(),indent=2)+"\n")
    report={"status":"passed","scope":"R2 synthetic CPU FP32 reference correctness; no trained quality, stability or speed claims",
            "environment":{"python":sys.version,"torch":str(torch.__version__),"platform":platform.platform(),
                           "executable":sys.executable,"device":"cpu","dtype":"float32","threads":1},
            "seed":SEED,"rng_final_state":generator.get_state().tolist(),"checks":checks,
            "limitations":["synthetic sources only","one SGD step tests explicit commit interface, not formal training",
                           "no AMP/DDP/optimizer-resume integration","FFN/Fuse comparisons not implemented","near-zero stability not established"],
            "source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             (HERE/"device_ops.py",HERE/"r1_reference.py",HERE/"r1_progressive.py",HERE/"r2_reference.py",Path(__file__).resolve(),
                              HERE/"verify_r1_reference.py",HERE/"verify_r1_progressive.py",
                              *plan_sources("方法方案V1.md", "review/初始化与中心状态衔接分析.md"),
                              *sorted(HERE.glob("r2_*_debug.json")))}}
    path=args.output_dir/"r2_verification.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(f"PASS R2 synthetic correctness; report: {path}")


if __name__=="__main__": main()
