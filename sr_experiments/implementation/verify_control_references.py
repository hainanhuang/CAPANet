#!/usr/bin/env python3
"""Synthetic independent acceptance for FFN-width and stage-end fusion controls."""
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

from r1_reference import rms,role_seed
from r1_progressive import R1ProgressiveReference,ema_center_update
from r2_reference import R2Reference,R2Config
from control_references import R1FFNConfig,R1FFNReference,R1FuseConfig,R1FuseReference
from verify_r1_reference import close,must_fail,require
from verify_r1_progressive import clone_state,equal_state,pending_equal


HERE=Path(__file__).resolve().parent
SEED=610608


def tiny_values():
    return dict(dim=8,heads=2,num_centers=4,block_size=4,halo=2,k_min=2,stage_lengths=(2,2))


def ffn_config(delta=2,tiny=False,variant="R1-B"):
    values=tiny_values() if tiny else {}
    if tiny: values["base_ffn_dim"]=16
    if variant=="R0" and tiny: values["stage_lengths"]=(1,)*4
    return R1FFNConfig.for_variant(variant,delta_m=delta,**values)


def fuse_config(tiny=False,variant="R1-B"):
    values=tiny_values() if tiny else {}
    if tiny: values.update(ffn_dim=16,coarse_dim=4)
    if variant=="R0" and tiny: values["stage_lengths"]=(1,)*4
    return R1FuseConfig.for_variant(variant,**values)


def test_ffn_parameter_and_initialization(generator):
    rows=[]
    for delta in (2,7):
        c=ffn_config(delta); model=R1FFNReference(c,allow_debug_centers=True)
        base=R1ProgressiveReference(c.base_r1_config(),allow_debug_centers=True)
        effective=R1ProgressiveReference(c.r1_config(),allow_debug_centers=True)
        require(c.ffn_dim==c.base_ffn_dim+delta,"ambiguous FFN width metadata")
        require(not hasattr(model,"coarse") and not any("logit" in n for n,_ in model.named_parameters()),"FFN adds another mechanism")
        actual=sum(p.numel() for p in model.parameters())
        base_count=sum(p.numel() for p in base.parameters())
        require(actual-base_count==2*c.dim*sum(c.stage_lengths)*delta,"FFN parameter increment")
        equal_state(model,clone_state(effective))
        for name,value in base.state_dict().items():
            if ".ffn1." not in name and ".ffn2." not in name:
                require(torch.equal(value,model.state_dict()[name]),f"unchanged role differs: {name}")
        for s,stage in enumerate(model.stages):
            for l,layer in enumerate(stage):
                require(layer.ffn1.weight.shape==(c.ffn_dim,c.dim),"ffn1 shape")
                require(layer.ffn2.weight.shape==(c.dim,c.ffn_dim),"ffn2 shape")
                for role,fan_in,scale in (("ffn1",c.dim,1.0),("ffn2",c.ffn_dim,c.residual_init_scale)):
                    weight=getattr(layer,role).weight
                    stream=torch.Generator(device="cpu").manual_seed(role_seed(c.weight_seed,f"stages.{s}.{l}.{role}"))
                    expected=torch.empty_like(weight).uniform_(-1/math.sqrt(fan_in),1/math.sqrt(fan_in),generator=stream)*scale
                    close(weight,expected,atol=0,rtol=0)
        image=torch.rand(1,3,3,5,generator=generator,requires_grad=True)
        y,trace=model(image,diagnostics=True); reference=effective(image)
        err=close(y,reference,atol=0,rtol=0)
        g1=torch.autograd.grad(y.square().mean(),image)[0]
        g2=torch.autograd.grad(reference.square().mean(),image)[0]
        close(g1,g2,atol=0,rtol=0)
        rows.append(dict(delta=delta,width=c.ffn_dim,parameters=actual,increment=actual-base_count,output_error=err))
    must_fail(lambda:R1FFNConfig.for_variant("R1-B",delta_m=0),"zero delta accepted")
    must_fail(lambda:R1FFNConfig.for_variant("R1-B",delta_m=2,ffn_dim=103),"inconsistent width metadata accepted")
    return rows


def test_fuse_initialization_and_timing(generator):
    c=fuse_config(); full=R1FuseReference(c,allow_debug_centers=True)
    base=R1ProgressiveReference(c.r1_config(),allow_debug_centers=True)
    for name,value in base.state_dict().items(): require(torch.equal(value,full.state_dict()[name]),f"common Fuse role changed: {name}")
    added=sum(p.numel() for p in full.parameters())-sum(p.numel() for p in base.parameters())
    require(added==len(c.stage_lengths)*(2*c.dim*c.coarse_dim+9*c.coarse_dim+1)==7563,"Fuse parameter increment")
    require(not any(name.endswith("gate_logit") for name,_ in full.named_parameters()),"Fuse accidentally retains layer gates")
    for b in full.fusion_logits: close(b.sigmoid(),torch.tensor(c.b_init),atol=1e-7,rtol=0)
    r2=R2Reference(R2Config.for_variant("R1-B"),allow_debug_centers=True)
    for name,value in r2.coarse.state_dict().items(): require(torch.equal(value,full.coarse.state_dict()[name]),"coarse common role init differs")
    c=fuse_config(tiny=True);model=R1FuseReference(c,allow_debug_centers=True)
    seen={};calls=[0]*len(model.stages);hooks=[]
    for s,stage in enumerate(model.stages):
        def coarse_hook(_m,inputs,_o,s=s): seen[(s,"coarse_input")]=inputs[0];calls[s]+=1
        hooks.append(model.coarse[s].register_forward_hook(coarse_hook))
        for l,layer in enumerate(stage):
            def layer_pre(_m,inputs,s=s,l=l): seen[(s,l,"F")]=inputs[0]
            def layer_post(_m,_i,o,s=s,l=l): seen[(s,l,"out")]=o[0]
            hooks.append(layer.register_forward_pre_hook(layer_pre));hooks.append(layer.register_forward_hook(layer_post))
            for role in ("q","k","v"):
                def projection(_m,inputs,s=s,l=l,role=role): seen[(s,l,role)]=inputs[0]
                hooks.append(getattr(layer,role).register_forward_pre_hook(projection))
    def fusion_input(_m,inputs): seen["final_input"]=inputs[0]
    hooks.append(model.fusion.register_forward_pre_hook(fusion_input))
    image=torch.rand(1,3,5,7,generator=generator,requires_grad=True)
    output,trace=model(image,diagnostics=True)
    for hook in hooks: hook.remove()
    require(calls==[1,1] and trace["context_call_counts"]==calls,"Fuse context count")
    for s,stage in enumerate(model.stages):
        close(trace["entry_features"][s],seen[(s,"coarse_input")],atol=0,rtol=0)
        close(trace["entry_features"][s],seen[(s,0,"F")],atol=0,rtol=0)
        close(trace["unfused_exits"][s],seen[(s,len(stage)-1,"out")],atol=0,rtol=0)
        expected=trace["unfused_exits"][s]+model.fusion_logits[s].sigmoid()*trace["contexts"][s]
        close(trace["fused_exits"][s],expected,atol=0,rtol=0)
        if s: close(trace["entry_features"][s],trace["fused_exits"][s-1],atol=0,rtol=0)
        for l in range(len(stage)):
            tokens=seen[(s,l,"F")].flatten(2).transpose(1,2)
            u=rms(tokens,c.rms_epsilon)
            close(seen[(s,l,"q")],u,atol=0,rtol=0);close(seen[(s,l,"k")],u,atol=0,rtol=0)
            close(seen[(s,l,"v")],tokens,atol=0,rtol=0)
    close(seen["final_input"],trace["fused_exits"][-1],atol=0,rtol=0)
    # Independent scalar recurrence through baseline stages and explicit coarse addition.
    reference=R1ProgressiveReference(c.r1_config(),allow_debug_centers=True)
    shallow=reference.shallow(image);feature=shallow
    for s in range(len(reference.stages)):
        context=model.coarse[s](feature)
        feature,_,_=reference._run_stage(feature,s)
        feature=feature+model.fusion_logits[s].sigmoid()*context
    expected=F.pixel_shuffle(reference.head(shallow+reference.fusion(feature)),c.scale)
    recurrence_error=close(output,expected,atol=0,rtol=0)
    disabled,dt=model(image,diagnostics=True,disable_fusion=True)
    close(disabled,reference(image),atol=0,rtol=0)
    require(sum(dt["context_call_counts"])==0,"disabled fusion still generates context")
    must_fail(lambda:model(image,disable_fusion=True),"diagnostic fusion bypass allowed normally")
    # Change only current-stage T: its own completed stage must remain identical.
    def perturb_context(_m,_i,o): return o+0.25
    handle=model.coarse[0].register_forward_hook(perturb_context)
    _,perturbed=model(image,diagnostics=True);handle.remove()
    close(perturbed["unfused_exits"][0],trace["unfused_exits"][0],atol=0,rtol=0)
    require(perturbed["routes"][0].groups==trace["routes"][0].groups,"current T changes same-stage route")
    require(not torch.equal(perturbed["entry_features"][1],trace["entry_features"][1]),"stage-end injection did not reach next entrance")
    close(perturbed["entry_features"][1],perturbed["fused_exits"][0],atol=0,rtol=0)
    return dict(added_parameters=added,total_parameters=sum(p.numel() for p in full.parameters()),
                context_calls=calls,independent_recurrence_error=recurrence_error,last_stage_fusion_verified=True,
                QK_fine_only=True,disabled_R1_output_exact=True,current_T_does_not_change_own_stage=True)


def test_continuous_oracles(generator):
    report={}
    for kind,c,cls in (("FFN",ffn_config(2,tiny=True),R1FFNReference),("Fuse",fuse_config(tiny=True),R1FuseReference)):
        model=cls(c,allow_debug_centers=True)
        image=torch.rand(1,3,5,7,generator=generator,requires_grad=True)
        output,trace=model(image,diagnostics=True)
        dense,_=model(image,diagnostics=True,backend="dense",fixed_candidates=trace["layer_candidates"])
        err=close(output,dense)
        target=torch.rand(output.shape,generator=generator)
        params=list(model.named_parameters());variables=[image]+[p for _,p in params]
        loss=(output-target).square().mean()
        gs=torch.autograd.grad(loss,variables,retain_graph=True)
        gd=torch.autograd.grad((dense-target).square().mean(),variables)
        grad_error=max(close(a,b,atol=5e-7,rtol=5e-4) for a,b in zip(gs,gd))
        require(all(torch.isfinite(g).all() and g.norm()>0 for g in gs),"lost/nonfinite continuous gradient")
        row=dict(output_max_abs_error=err,gradient_max_abs_error=grad_error,
                 parameter_gradients={name:float(g.norm()) for (name,_),g in zip(params,gs[1:])})
        if kind=="Fuse":
            gt=torch.autograd.grad(loss,trace["contexts"],retain_graph=True)
            gf=torch.autograd.grad(loss,trace["fused_exits"],retain_graph=True)
            t_error=0.0;b_error=0.0
            for s in range(len(model.stages)):
                b=model.fusion_logits[s].sigmoid()
                t_error=max(t_error,close(gt[s],b*gf[s],atol=1e-8,rtol=2e-5))
                predicted=b*(1-b)*(gf[s]*trace["contexts"][s]).sum()
                actual=gs[1+[n for n,_ in params].index(f"fusion_logits.{s}")]
                b_error=max(b_error,close(actual,predicted,atol=1e-8,rtol=2e-5))
            zero,_=model(image,diagnostics=True,b_override=0.0)
            base=R1ProgressiveReference(c.r1_config(),allow_debug_centers=True)
            close(zero,base(image),atol=0,rtol=0)
            zg=torch.autograd.grad(zero.square().mean(),list(model.coarse.parameters()),allow_unused=True)
            require(all(g is None or torch.count_nonzero(g)==0 for g in zg),"zero-b coarse gradient is nonzero")
            row.update(context_adjoint_error=t_error,b_adjoint_error=b_error,zero_b_R1_exact=True,zero_b_coarse_gradient_zero=True)
        report[kind]=row
    return report


def test_bootstrap_state_and_restore(generator,output_dir):
    reports={}
    for kind,c,cls in (("FFN",ffn_config(7,tiny=True),R1FFNReference),("Fuse",fuse_config(tiny=True),R1FuseReference)):
        model=cls(c,allow_debug_centers=True)
        refs=[("synthetic:controls/full/identity",torch.rand(1,3,5,7,generator=generator))]
        metadata=model.bootstrap_centers(refs,source="debug-synthetic",manifest={"purpose":"synthetic correctness"},seed=610609)
        require(model.center_provenance["source"]=="debug-synthetic","bootstrap source drift")
        seen={};hooks=[]
        for s,stage in enumerate(model.stages):
            def capture(_m,inputs,s=s):seen[s]=inputs[0].detach().clone()
            hooks.append(stage[0].q.register_forward_pre_hook(capture))
        model(refs[0][1])
        for h in hooks:h.remove()
        error=0.0
        for s,record in enumerate(metadata["stages"]):
            for p,(_,i) in enumerate(record["selected_identities"]):
                direction=seen[s][0,i];direction=direction/direction.norm()
                error=max(error,close(model.centers[s,p],direction,atol=2e-7,rtol=2e-6))
        image=torch.cat([refs[0][1],refs[0][1]],dim=0)
        state=clone_state(model);model.begin_update("step")
        y=model(image,collect_event="micro");pending=model.pending_statistics()
        _,trace=model(image,diagnostics=True)
        for s,route in enumerate(trace["routes"]):
            sums=torch.zeros_like(model.centers[s]);counts=torch.zeros_like(pending["counts"][s])
            for batch in range(2):
                for i in range(35):
                    if route.valid_direction[batch,i]:
                        p=int(route.assignment[batch,i]);sums[p]+=route.directions[batch,i];counts[p]+=1
            close(sums,pending["sums"][s],atol=3e-6,rtol=3e-6)
            require(torch.equal(counts,pending["counts"][s]),"event counts mismatch")
        model(image,collect_event="micro");pending_equal(pending,model.pending_statistics())
        if kind=="Fuse":
            model(image,diagnostics=True,b_override=0.0);model(image,diagnostics=True,disable_fusion=True)
            pending_equal(pending,model.pending_statistics())
        must_fail(lambda:model.save_checkpoint(output_dir/"invalid-control.pt"),"mid-step checkpoint accepted")
        y.square().mean().backward();equal_state(model,state)
        expected,_=ema_center_update(model.centers,pending["sums"],pending["counts"],c.center_beta,c.direction_tau)
        torch.optim.SGD(model.parameters(),lr=1e-5).step()
        model.finish_update(success=True,backward_complete=True)
        close(model.centers,expected,atol=0,rtol=0)
        model.begin_update("failure");model(image,collect_event="e");model.finish_update(success=False)
        close(model.centers,expected,atol=0,rtol=0)
        model.eval()
        with torch.no_grad():before=model(image)
        checkpoint=output_dir/("control_"+kind.lower()+"_debug.pt");model.save_checkpoint(checkpoint)
        restored=cls.load_checkpoint(checkpoint,allow_debug_centers=True).eval()
        with torch.no_grad():checkpoint_error=close(restored(image),before,atol=0,rtol=0)
        require(restored.config==model.config and restored.center_provenance==model.center_provenance,"config/provenance lost")
        must_fail(lambda:cls.load_checkpoint(checkpoint),"synthetic source silently loaded")
        with tempfile.TemporaryDirectory(prefix="controls-corrupt-") as directory:
            missing=["centers"]+(["fusion_logits.0","coarse.0.up.weight"] if kind=="Fuse" else ["stages.0.0.ffn2.weight"])
            for key in missing:
                data=torch.load(checkpoint,weights_only=True);del data["state_dict"][key]
                path=Path(directory)/"bad.pt";torch.save(data,path)
                must_fail(lambda:cls.load_checkpoint(path,allow_debug_centers=True),"missing control state accepted")
            data=torch.load(checkpoint,weights_only=True)
            del data["config"]["delta_m" if kind=="FFN" else "b_init"]
            path=Path(directory)/"bad-config.pt";torch.save(data,path)
            must_fail(lambda:cls.load_checkpoint(path,allow_debug_centers=True),"missing control configuration accepted")
        fresh=cls(c,allow_debug_centers=True);prior=clone_state(fresh)
        if kind=="Fuse":
            # Current stage coarse cannot be needed to establish its own center.
            own=cls(replace(c,stage_lengths=(2,)),allow_debug_centers=True)
            def fail_coarse(*_): raise RuntimeError("current coarse must not run during own bootstrap")
            hook=own.coarse[0].register_forward_pre_hook(fail_coarse)
            own.bootstrap_centers(refs,source="debug-synthetic",manifest={"purpose":"current-stage independence"},seed=1)
            hook.remove()
            require(own.centers_reference_initialized.all(),"own-stage bootstrap failed")
        # Failure while evaluating established shallower layers is rolled back.
        def fail_projection(*_): raise RuntimeError("injected deeper-bootstrap failure")
        hook=fresh.stages[0][0].q.register_forward_pre_hook(fail_projection)
        must_fail(lambda:fresh.bootstrap_centers(refs,source="debug-synthetic",manifest={"purpose":"rollback"},seed=1),"bootstrap failure ignored")
        hook.remove();equal_state(fresh,prior)
        require(fresh.center_provenance["bootstrap"] is None,"bootstrap rollback lost metadata boundary")
        reports[kind]=dict(bootstrap_metadata=metadata,selected_direction_error=error,actual_SGD_steps=1,
                           checkpoint_error=checkpoint_error,diagnostics_preserve_pending=True,bootstrap_failure_rollback=True,
                           checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    return reports


def test_shapes_full_and_zero(generator):
    results={}
    for kind,make,cls in (("FFN",lambda:ffn_config(2,tiny=True),R1FFNReference),("Fuse",lambda:fuse_config(tiny=True),R1FuseReference)):
        shapes=[]
        for scale in (2,3,4):
            model=cls(replace(make(),scale=scale),allow_debug_centers=True)
            with torch.no_grad():
                for height,width in ((1,1),(1,7),(5,1),(3,5)):
                    image=torch.rand(2,3,height,width,generator=generator)
                    y,trace=model(image,diagnostics=True)
                    require(y.shape==(2,3,scale*height,scale*width),"wrong control output shape")
                    for b in range(2):
                        one,ot=model(image[b:b+1],diagnostics=True);close(y[b:b+1],one)
                        for s in range(len(model.stages)):
                            for l in range(len(model.stages[s])):
                                rows=trace["layer_candidates"][s][l][b];solo=ot["layer_candidates"][s][l][0]
                                for i in range(height*width): require(torch.equal(rows[i][rows[i]>=0],solo[i][solo[i]>=0]),"cross-image control candidate influence")
                    shapes.append([scale,height,width])
        full_config=ffn_config(2) if kind=="FFN" else fuse_config()
        full=cls(full_config,allow_debug_centers=True)
        output=full(torch.rand(1,3,5,7,generator=generator));(output-0.5).square().mean().backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in full.parameters()),"full control gradient not finite")
        x=torch.zeros(1,3,1,1,requires_grad=True);zero=full(x)
        grads=torch.autograd.grad((zero-0.5).square().mean(),[x]+list(full.parameters()))
        require(all(torch.isfinite(g).all() for g in grads),"zero control gradient nonfinite")
        results[kind]=dict(shape_matrix=shapes,full_parameters=sum(p.numel() for p in full.parameters()),
                          zero_input_gradient_max_abs=float(grads[0].abs().max()),stability_claim=False)
        for variant in ("R0","R1-A","R1-C"):
            c=ffn_config(2,tiny=True,variant=variant) if kind=="FFN" else fuse_config(tiny=True,variant=variant)
            sample_model=cls(c,allow_debug_centers=True)
            y,trace=sample_model(torch.rand(1,3,3,5,generator=generator),diagnostics=True)
            require(torch.isfinite(y).all(),"control variant failed")
            if variant in ("R0","R1-A"):require(sum(trace["selection_calls"])==0,"noncontracting control selects")
        results[kind]["other_variants_checked"]=["R0","R1-A","R1-C"]
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output-dir",type=Path,default=HERE/"artifacts")
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    generator=torch.Generator(device="cpu").manual_seed(SEED)
    checks={}
    jobs=[("ffn_parameters_initialization",lambda:test_ffn_parameter_and_initialization(generator)),
          ("fuse_timing_initialization",lambda:test_fuse_initialization_and_timing(generator)),
          ("continuous_oracles",lambda:test_continuous_oracles(generator)),
          ("bootstrap_state_restore",lambda:test_bootstrap_state_and_restore(generator,args.output_dir)),
          ("shapes_full_zero",lambda:test_shapes_full_and_zero(generator))]
    for name,action in jobs:checks[name]=action();print(f"PASS {name}",flush=True)
    for delta in (2,7):
        (HERE/f"control_ffn_d{delta}_debug.json").write_text(json.dumps(ffn_config(delta).to_dict(),indent=2)+"\n")
    (HERE/"control_fuse_debug.json").write_text(json.dumps(fuse_config().to_dict(),indent=2)+"\n")
    sources=[HERE/name for name in ("device_ops.py","r1_reference.py","r1_progressive.py","r2_reference.py","control_references.py",
                                   "verify_r1_reference.py","verify_r1_progressive.py","verify_control_references.py")]
    sources += [*plan_sources("review/R2最小对照与可比条件.md", "方法方案V1.md"),*sorted(HERE.glob("control_*_debug.json"))]
    report=dict(status="passed",scope="synthetic CPU/FP32 control correctness; no budget-matching or performance conclusions",
                environment=dict(python=sys.version,torch=str(torch.__version__),executable=sys.executable,platform=platform.platform(),device="cpu",dtype="float32",threads=1),
                seed=SEED,rng_final_state=generator.get_state().tolist(),checks=checks,
                limitations=["synthetic bootstrap only","one SGD interface step per control is not formal training","no AMP/DDP/optimizer resume",
                             "FFN widths are debug choices, not calibrated budgets","near-zero stability not established"],
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    path=args.output_dir/"control_verification.json";path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(f"PASS control reference correctness; report: {path}")


if __name__=="__main__":main()
