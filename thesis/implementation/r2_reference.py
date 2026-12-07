"""Method V1 R2 CPU/FP32 correctness reference with explicit center state.

R1 files stay unchanged. Diagnostic context controls never collect statistics,
and disabling trained context is not an independently trained R1 comparison.
"""
from dataclasses import dataclass, fields
import copy
import io
import json
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from r1_reference import (
    conv3, rms, ensure_finite, role_seed, tensor_rms, build_routing,
    candidate_attention, dense_masked_attention,
)
from r1_progressive import (
    R1ProgressiveConfig, R1ProgressiveReference, ProgressiveInteractionLayer,
    target_candidate_count, select_next_candidates, _tensor_sha, _weights_sha,
    _validate_candidates,
)


@dataclass(frozen=True)
class R2Config(R1ProgressiveConfig):
    method_version: str = "V1-R2-reference-1"
    coarse_scale: int = 2
    coarse_dim: int = 24
    gate_init: float = 0.1

    def __post_init__(self):
        values = {field.name:getattr(self,field.name) for field in fields(R1ProgressiveConfig)}
        values["method_version"] = "V1-R1-progressive-reference-1"
        R1ProgressiveConfig(**values)
        if self.method_version != "V1-R2-reference-1":
            raise ValueError("unsupported R2 method version")
        if type(self.coarse_scale) is not int or self.coarse_scale < 2:
            raise ValueError("coarse_scale must be an integer at least two")
        if type(self.coarse_dim) is not int or self.coarse_dim < 1:
            raise ValueError("coarse_dim must be a positive integer")
        if type(self.gate_init) not in (int,float) or not math.isfinite(self.gate_init) or not 0 < self.gate_init < 1:
            raise ValueError("gate_init must be finite and strictly between zero and one")

    def r1_config(self):
        values = {field.name:getattr(self,field.name) for field in fields(R1ProgressiveConfig)}
        values["method_version"] = "V1-R1-progressive-reference-1"
        return R1ProgressiveConfig(**values)


class CoarseContext(nn.Module):
    """Replicate pad -> pool -> down/DW/GELU/up -> padded resize -> crop -> RMS."""
    def __init__(self,config: R2Config):
        super().__init__()
        self.config = config
        self.down = nn.Conv2d(config.dim,config.coarse_dim,1,bias=False)
        self.dw = conv3(config.coarse_dim,config.coarse_dim,groups=config.coarse_dim)
        self.up = nn.Conv2d(config.coarse_dim,config.dim,1,bias=False)

    def forward(self,feature,*,diagnostics=False):
        if feature.ndim != 4 or feature.shape[1] != self.config.dim or min(feature.shape[0],*feature.shape[2:]) < 1:
            raise ValueError("invalid coarse feature shape")
        if feature.dtype != torch.float32 or feature.device.type != "cpu" or torch.is_autocast_enabled("cpu"):
            raise ValueError("coarse reference requires CPU float32 without autocast")
        ensure_finite(feature,"coarse input")
        height,width=feature.shape[2:]
        r=self.config.coarse_scale
        hp,wp=r*math.ceil(height/r),r*math.ceil(width/r)
        padded=F.pad(feature,(0,wp-width,0,hp-height),mode="replicate")
        pooled=F.avg_pool2d(padded,kernel_size=r,stride=r)
        ensure_finite(pooled,"coarse pooled feature")
        compressed=self.down(pooled)
        ensure_finite(compressed,"coarse down projection")
        spatial=self.dw(compressed)
        ensure_finite(spatial,"coarse depthwise feature")
        coarse=self.up(F.gelu(spatial,approximate="none"))
        ensure_finite(coarse,"coarse output")
        restored=F.interpolate(coarse,size=(hp,wp),mode="bilinear",align_corners=False)
        aligned=restored[:,:,:height,:width]
        context=rms(aligned.permute(0,2,3,1),self.config.rms_epsilon).permute(0,3,1,2)
        if diagnostics:
            return context,dict(padded=padded,pooled=pooled,coarse=coarse,restored=restored,
                                aligned=aligned,context=context,padded_size=(hp,wp))
        return context


def routing_directions(g,u,tau):
    """Actual V1 routing direction, independent of current-center assignments."""
    if g.shape != u.shape or g.ndim != 3:
        raise ValueError("incompatible relation tensors")
    ensure_finite(g,"routing G"); ensure_finite(u,"routing U")
    gn,un=g.norm(dim=-1),u.norm(dim=-1)
    ensure_finite(gn,"routing G norm"); ensure_finite(un,"routing U norm")
    use_g,use_u=gn>tau,un>tau
    valid=use_g|use_u
    directions=torch.zeros_like(g)
    directions[use_g]=g[use_g]/gn[use_g].unsqueeze(-1)
    fallback=~use_g&use_u
    directions[fallback]=u[fallback]/un[fallback].unsqueeze(-1)
    return directions,valid


class R2InteractionLayer(ProgressiveInteractionLayer):
    def __init__(self,config):
        super().__init__(config)
        self.gate_logit=nn.Parameter(torch.tensor(math.log(config.gate_init/(1-config.gate_init)),dtype=torch.float32))

    def relation_input(self,feature,context,gate_override=None):
        tokens=feature.flatten(2).transpose(1,2)
        u=rms(tokens,self.config.rms_epsilon)
        if context is None:
            return u,u,None
        if context.shape != feature.shape:
            raise ValueError("context and fine feature shape disagree")
        gate=self.gate_logit.sigmoid() if gate_override is None else feature.new_tensor(gate_override)
        g=u+gate*context.flatten(2).transpose(1,2)
        ensure_finite(g,"guided relation")
        return u,g,gate

    def forward(self,feature,candidates,*,context=None,gate_override=None,backend="sparse",diagnostics=False):
        batch,dim,height,width=feature.shape
        tokens=feature.flatten(2).transpose(1,2)
        u,relation,gate=self.relation_input(feature,context,gate_override)
        shape=(batch,height*width,self.config.heads,dim//self.config.heads)
        q,k,v=self.q(relation).reshape(shape),self.k(relation).reshape(shape),self.v(tokens).reshape(shape)
        for name,value in (("Q",q),("K",k),("V",v)):
            ensure_finite(value,name)
        if backend=="sparse":
            aggregate,attention,logits=candidate_attention(q,k,v,candidates)
        elif backend=="dense":
            aggregate=dense_masked_attention(q,k,v,candidates)
            attention=logits=None
        else:
            raise ValueError("unknown layer backend")
        content=self.out(aggregate).transpose(1,2).reshape_as(feature)
        local=self.local(feature)
        ensure_finite(content,"content branch"); ensure_finite(local,"local branch")
        merged=feature+local+content
        merged_tokens=merged.flatten(2).transpose(1,2)
        ffn=self.ffn2(F.gelu(self.ffn1(rms(merged_tokens,self.config.rms_epsilon)),approximate="none"))
        result=merged+ffn.transpose(1,2).reshape_as(feature)
        ensure_finite(result,"layer output")
        stats=None
        if diagnostics:
            stats=dict(feature_rms=tensor_rms(feature),local_rms=tensor_rms(local),content_rms=tensor_rms(content),
                       ffn_rms=tensor_rms(ffn),output_rms=tensor_rms(result),relation_rms=tensor_rms(relation),
                       context_rms=None if context is None else tensor_rms(context),
                       gate=None if gate is None else float(gate.detach()))
            if logits is not None:
                actual=logits.detach()[candidates>=0]
                stats.update(logits_min=float(actual.min()),logits_max=float(actual.max()))
        # Live relation is returned only to permit verification of continuous use.
        return result,attention,stats,relation,gate


class R2Reference(R1ProgressiveReference):
    def __init__(self,config: R2Config,*,allow_debug_centers=False):
        if not isinstance(config,R2Config):
            raise TypeError("expected R2Config")
        nn.Module.__init__(self)
        if not allow_debug_centers:
            raise ValueError("new models need explicit temporary-center opt-in")
        self.config=config
        with torch.random.fork_rng(devices=[]):
            self.shallow=conv3(3,config.dim)
            self.stages=nn.ModuleList([
                nn.ModuleList([R2InteractionLayer(config) for _ in range(length)])
                for length in config.stage_lengths
            ])
            self.fusion=conv3(config.dim,config.dim)
            self.head=conv3(config.dim,3*config.scale**2)
            self.coarse=nn.ModuleList([CoarseContext(config) for _ in config.stage_lengths])
        self.register_buffer("centers",torch.empty(len(config.stage_lengths),config.num_centers,config.dim))
        self.register_buffer("centers_reference_initialized",torch.zeros(len(config.stage_lengths),dtype=torch.bool))
        self.initialization_rng={}
        # Base initializer uses independent stable module names. New coarse roles
        # do not change common weights or center streams; no coarse residual scale.
        self._initialize()
        self.center_provenance={"source":"debug-temporary-unit-vectors","bootstrap":None,"successful_commits":0}
        self.bootstrap_rng={}
        self._pending=None
        self.last_update_report=None

    def _run_stage(self,feature,stage_index,*,diagnostics=False,backend="sparse",fixed_candidates=None,
                   disable_context=False,gate_override=None):
        context=None if disable_context else self.coarse[stage_index](feature)
        stage=self.stages[stage_index]
        entry_u,entry_g,_=stage[0].relation_input(feature,context,gate_override)
        routing=build_routing(entry_g,entry_u,self.centers[stage_index].detach().clone(),self.config)
        current=routing.candidates
        records,candidates_used,attentions,counts,relations,gates=[],[],[],[],[],[]
        selections=0
        if fixed_candidates is not None and len(fixed_candidates)!=len(stage):
            raise ValueError("one fixed candidate tensor per layer is required")
        for l,layer in enumerate(stage):
            if fixed_candidates is not None:
                current=fixed_candidates[l]
                _validate_candidates(current,feature.shape[0],feature.shape[2]*feature.shape[3])
            if diagnostics:
                candidates_used.append(current.detach().clone()); counts.append((current>=0).sum(-1))
            feature,attention,stats,relation,gate=layer(feature,current,context=context,gate_override=gate_override,
                                                       backend=backend,diagnostics=diagnostics)
            if diagnostics:
                records.append(dict(stage=stage_index,layer=l,**stats))
                attentions.append(None if attention is None else attention.detach().clone())
                relations.append(relation); gates.append(gate)
            if fixed_candidates is None and l+1<len(stage) and self.config.contraction:
                targets=target_candidate_count(routing.lengths,l+1,self.config.rho,self.config.k_min)
                if (targets<(current>=0).sum(-1)).any():
                    current=select_next_candidates(current,attention,targets); selections+=1
        return feature,routing,dict(layers=records,candidates=candidates_used,attention=attentions,lengths=counts,
                                    selection_calls=selections,context=context,entry_relation=entry_g,
                                    relations=relations,gates=gates,context_calls=int(not disable_context))

    def forward(self,image,*,diagnostics=False,backend="sparse",fixed_candidates=None,collect_event=None,
                disable_context=False,gate_override=None):
        if type(disable_context) is not bool:
            raise ValueError("disable_context must be boolean")
        if gate_override is not None and (type(gate_override) not in (int,float) or not math.isfinite(gate_override) or not 0<=gate_override<=1):
            raise ValueError("diagnostic gate override must be finite in [0,1]")
        if (disable_context or gate_override is not None) and (not diagnostics or collect_event is not None):
            raise ValueError("context overrides are diagnostic only; statistics are forbidden")
        if disable_context and gate_override is not None:
            raise ValueError("choose disable_context or gate_override, not both")
        if collect_event is not None:
            if diagnostics or backend!="sparse" or fixed_candidates is not None or not self.training:
                raise ValueError("statistics require ordinary training forward")
            if self._pending is None or not isinstance(collect_event,str) or not collect_event:
                raise ValueError("collection requires active update and nonempty event ID")
        try:
            self.validate_state(); self._validate_image(image)
            if backend not in ("sparse","dense"):
                raise ValueError("unknown backend")
            if backend=="dense" and (not diagnostics or fixed_candidates is None):
                raise ValueError("dense oracle requires diagnostics and fixed candidates")
            if fixed_candidates is not None and (not diagnostics or len(fixed_candidates)!=len(self.stages)):
                raise ValueError("fixed candidates require diagnostic per-stage sequences")
            fingerprint=_tensor_sha(image) if collect_event is not None else None
            if collect_event is not None and collect_event in self._pending["events"] and self._pending["events"][collect_event]!=fingerprint:
                raise ValueError("recomputed event changed input/slots")
            shallow=self.shallow(image); ensure_finite(shallow,"shallow feature")
            feature=shallow
            routes,layers,layer_candidates,layer_attention,layer_lengths,selections=[],[],[],[],[],[]
            contexts,entry_relations,layer_relations,layer_gates,context_calls=[],[],[],[],[]
            for s in range(len(self.stages)):
                fixed=None if fixed_candidates is None else fixed_candidates[s]
                feature,route,record=self._run_stage(feature,s,diagnostics=diagnostics,backend=backend,
                    fixed_candidates=fixed,disable_context=disable_context,gate_override=gate_override)
                routes.append(route)
                if diagnostics:
                    layers.extend(record["layers"]); layer_candidates.append(record["candidates"])
                    layer_attention.append(record["attention"]); layer_lengths.append(record["lengths"])
                    selections.append(record["selection_calls"]); contexts.append(record["context"])
                    entry_relations.append(record["entry_relation"]); layer_relations.append(record["relations"])
                    layer_gates.append(record["gates"]); context_calls.append(record["context_calls"])
            fused=shallow+self.fusion(feature); ensure_finite(fused,"fused features")
            result=F.pixel_shuffle(self.head(fused),self.config.scale); ensure_finite(result,"model output")
            if collect_event is not None:
                self._collect_routes(collect_event,fingerprint,routes)
            if diagnostics:
                return result,dict(routes=tuple(routes),layers=layers,layer_candidates=tuple(layer_candidates),
                    layer_attention=tuple(layer_attention),layer_lengths=tuple(layer_lengths),selection_calls=selections,
                    contexts=tuple(contexts),entry_relations=tuple(entry_relations),layer_relations=tuple(layer_relations),
                    layer_gates=tuple(layer_gates),context_call_counts=context_calls)
            return result
        except Exception:
            if collect_event is not None: self.abort_update()
            raise

    @torch.no_grad()
    def bootstrap_centers(self,references,*,source,manifest,seed):
        if not self.training or self._pending is not None:
            raise RuntimeError("bootstrap requires training mode outside a transaction")
        if self.center_provenance["bootstrap"] is not None or self.center_provenance["successful_commits"]:
            raise RuntimeError("refusing to replace established/updated centers")
        if source not in ("debug-synthetic","train-reference"):
            raise ValueError("explicit bootstrap source required")
        if not isinstance(manifest,dict) or not manifest or (source=="train-reference" and manifest.get("purpose")!="training"):
            raise ValueError("source manifest required; train-reference requires training purpose")
        if type(seed) is not int or not 0<=seed<2**63:
            raise ValueError("invalid bootstrap seed")
        self.validate_state()
        samples=list(references)
        if not samples: raise ValueError("nonempty finite reference list required")
        identifiers=set()
        for item in samples:
            if not isinstance(item,(tuple,list)) or len(item)!=2 or not isinstance(item[0],str) or not item[0]:
                raise ValueError("reference must contain stable ID and one image")
            sample_id,image=item; self._validate_image(image)
            if image.shape[0]!=1 or sample_id in identifiers:
                raise ValueError("unique reference IDs and single-image tensors required")
            identifiers.add(sample_id)
        clean_manifest=json.loads(json.dumps(manifest,allow_nan=False))
        snapshot=self.centers.clone(); flags=self.centers_reference_initialized.clone()
        provenance=copy.deepcopy(self.center_provenance); rng_before=copy.deepcopy(self.bootstrap_rng)
        weights_sha=_weights_sha(self); records=[]; generated_rng={}
        try:
            for target_stage in range(len(self.stages)):
                eligible=[]; identities=[]
                for sample_id,image in samples:
                    feature=self.shallow(image); ensure_finite(feature,"bootstrap shallow feature")
                    for s in range(target_stage):
                        feature,_,_=self._run_stage(feature,s)
                    # Current-stage coarse/gate affects G, but no current-center
                    # matching occurs before these initialization directions exist.
                    context=self.coarse[target_stage](feature)
                    u,g,_=self.stages[target_stage][0].relation_input(feature,context)
                    directions,valid=routing_directions(g,u,self.config.direction_tau)
                    for token in valid[0].nonzero().flatten().tolist():
                        eligible.append(directions[0,token]); identities.append([sample_id,token])
                stage_seed=role_seed(seed,f"bootstrap:{target_stage}")
                generator=torch.Generator(device="cpu").manual_seed(stage_seed)
                chosen=torch.randperm(len(eligible),generator=generator)[:self.config.num_centers].tolist()
                for p,position in enumerate(chosen): self.centers[target_stage,p].copy_(eligible[position])
                generated_rng[f"bootstrap:{target_stage}"]=generator.get_state().clone()
                records.append(dict(stage=target_stage,eligible=len(eligible),replaced=len(chosen),
                    retained=self.config.num_centers-len(chosen),
                    retained_reason="insufficient_valid_reference_identities" if len(chosen)<self.config.num_centers else None,
                    selected_identities=[identities[i] for i in chosen],derived_seed=stage_seed))
            metadata=dict(source=source,manifest=clean_manifest,seed=seed,weight_sha256=weights_sha,
                reference_inputs=[dict(sample_id=sid,shape=list(image.shape),sha256=_tensor_sha(image)) for sid,image in samples],stages=records)
            self.centers_reference_initialized.fill_(True)
            self.center_provenance=dict(source=source,bootstrap=metadata,successful_commits=0)
            self.bootstrap_rng=generated_rng; self.validate_state()
            return copy.deepcopy(metadata)
        except Exception:
            self.centers.copy_(snapshot); self.centers_reference_initialized.copy_(flags)
            self.center_provenance=provenance; self.bootstrap_rng=rng_before
            raise

    def save_checkpoint(self,path):
        if self._pending is not None:
            raise RuntimeError("checkpoint only at completed transaction boundaries")
        self.validate_state()
        torch.save(dict(format="r2-reference-checkpoint-1",config=self.config.to_dict(),state_dict=self.state_dict(),
            center_provenance=copy.deepcopy(self.center_provenance),initialization_rng=self.initialization_rng,
            bootstrap_rng=self.bootstrap_rng,last_update_report=self.last_update_report,
            torch_version=str(torch.__version__),optimizer_state_included=False),path)

    @classmethod
    def load_checkpoint(cls,path,*,allow_debug_centers=False):
        data=torch.load(path,map_location="cpu",weights_only=True)
        expected={"format","config","state_dict","center_provenance","initialization_rng","bootstrap_rng","last_update_report","torch_version","optimizer_state_included"}
        if set(data)!=expected or data["format"]!="r2-reference-checkpoint-1" or data["optimizer_state_included"] is not False:
            raise ValueError("incomplete or unsupported R2 checkpoint")
        config=R2Config.from_dict(data["config"])
        model=cls(config,allow_debug_centers=True)
        expected_state=model.state_dict()
        if set(data["state_dict"])!=set(expected_state): raise ValueError("incomplete R2/center state")
        for name,value in data["state_dict"].items():
            if not isinstance(value,Tensor) or value.shape!=expected_state[name].shape or value.dtype!=expected_state[name].dtype:
                raise ValueError(f"checkpoint state shape/dtype mismatch: {name}")
        if set(data["initialization_rng"])!=set(model.initialization_rng):
            raise ValueError("incomplete R2 initialization RNG state")
        for state in data["initialization_rng"].values(): torch.Generator(device="cpu").set_state(state)
        # Reuse the complete R1 provenance/identity/source validator through an
        # in-memory common-state envelope, not a lossy on-disk checkpoint rewrite.
        base_config=config.r1_config()
        base=R1ProgressiveReference(base_config,allow_debug_centers=True)
        envelope=dict(data)
        envelope["format"]="r1-progressive-checkpoint-1"
        envelope["config"]=base_config.to_dict()
        envelope["state_dict"]={name:data["state_dict"][name] for name in base.state_dict()}
        envelope["initialization_rng"]={name:data["initialization_rng"][name] for name in base.initialization_rng}
        buffer=io.BytesIO(); torch.save(envelope,buffer); buffer.seek(0)
        validated=R1ProgressiveReference.load_checkpoint(buffer,allow_debug_centers=allow_debug_centers)
        model.load_state_dict(data["state_dict"],strict=True)
        model.initialization_rng=copy.deepcopy(data["initialization_rng"])
        model.bootstrap_rng=copy.deepcopy(validated.bootstrap_rng)
        model.center_provenance=copy.deepcopy(validated.center_provenance)
        model.last_update_report=copy.deepcopy(validated.last_update_report)
        model.validate_state()
        return model
