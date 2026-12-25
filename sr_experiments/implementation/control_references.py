"""CPU/FP32 references for the declared FFN-width and stage-exit controls.

These controls implement method definitions, not matched-cost or trained-quality
comparisons. Existing R1/R2 files are reused without modification.
"""
from dataclasses import dataclass, fields
import copy
import io
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from r1_reference import ensure_finite
from r1_progressive import R1ProgressiveConfig, R1ProgressiveReference, _tensor_sha
from r2_reference import CoarseContext


def _r1_values(config):
    values={field.name:getattr(config,field.name) for field in fields(R1ProgressiveConfig)}
    values["method_version"]="V1-R1-progressive-reference-1"
    return values


@dataclass(frozen=True)
class R1FFNConfig(R1ProgressiveConfig):
    method_version: str = "V1-R1-FFN-reference-1"
    base_ffn_dim: int = 96
    delta_m: int = 2
    ffn_dim: int = 98

    def __post_init__(self):
        R1ProgressiveConfig(**_r1_values(self))
        if self.method_version!="V1-R1-FFN-reference-1":
            raise ValueError("unsupported FFN-control method version")
        if type(self.base_ffn_dim) is not int or self.base_ffn_dim<1:
            raise ValueError("base_ffn_dim must be a positive integer")
        if type(self.delta_m) is not int or self.delta_m<1:
            raise ValueError("delta_m must be a positive integer")
        if self.ffn_dim!=self.base_ffn_dim+self.delta_m:
            raise ValueError("ffn_dim must equal base_ffn_dim + delta_m")

    @classmethod
    def for_variant(cls,variant,**overrides):
        values=dict(variant=variant,contraction=variant in ("R1-B","R1-C"),
                    rho={"R0":None,"R1-A":None,"R1-B":0.75,"R1-C":0.5}[variant],
                    stage_lengths=(1,)*12 if variant=="R0" else (4,4,4))
        values.update(overrides)
        final_width=values.get("base_ffn_dim",96)+values.get("delta_m",2)
        values.setdefault("ffn_dim",final_width)
        return cls(**values)

    def r1_config(self):
        """Equivalent ordinary R1 with the actual, widened FFN shape."""
        return R1ProgressiveConfig(**_r1_values(self))

    def base_r1_config(self):
        values=_r1_values(self)
        values["ffn_dim"]=self.base_ffn_dim
        return R1ProgressiveConfig(**values)


@dataclass(frozen=True)
class R1FuseConfig(R1ProgressiveConfig):
    method_version: str = "V1-R1-Fuse-reference-1"
    coarse_scale: int = 2
    coarse_dim: int = 24
    b_init: float = 0.1

    def __post_init__(self):
        R1ProgressiveConfig(**_r1_values(self))
        if self.method_version!="V1-R1-Fuse-reference-1":
            raise ValueError("unsupported fusion-control method version")
        if type(self.coarse_scale) is not int or self.coarse_scale<2:
            raise ValueError("coarse_scale must be an integer at least two")
        if type(self.coarse_dim) is not int or self.coarse_dim<1:
            raise ValueError("coarse_dim must be a positive integer")
        if type(self.b_init) not in (int,float) or not math.isfinite(self.b_init) or not 0<self.b_init<1:
            raise ValueError("b_init must be finite and strictly between zero and one")

    def r1_config(self):
        return R1ProgressiveConfig(**_r1_values(self))


class _ControlCheckpoint:
    """Strict full-control envelope plus the existing R1 provenance validator."""
    CONFIG_CLASS=None
    CHECKPOINT_FORMAT=None

    def save_checkpoint(self,path):
        if self._pending is not None:
            raise RuntimeError("checkpoint only at completed center transaction boundaries")
        self.validate_state()
        torch.save(dict(format=self.CHECKPOINT_FORMAT,config=self.config.to_dict(),state_dict=self.state_dict(),
            center_provenance=copy.deepcopy(self.center_provenance),initialization_rng=self.initialization_rng,
            bootstrap_rng=self.bootstrap_rng,last_update_report=self.last_update_report,
            torch_version=str(torch.__version__),optimizer_state_included=False),path)

    @classmethod
    def load_checkpoint(cls,path,*,allow_debug_centers=False):
        data=torch.load(path,map_location="cpu",weights_only=True)
        expected={"format","config","state_dict","center_provenance","initialization_rng","bootstrap_rng",
                  "last_update_report","torch_version","optimizer_state_included"}
        if set(data)!=expected or data["format"]!=cls.CHECKPOINT_FORMAT or data["optimizer_state_included"] is not False:
            raise ValueError("incomplete or unsupported control checkpoint")
        config=cls.CONFIG_CLASS.from_dict(data["config"])
        model=cls(config,allow_debug_centers=True)
        expected_state=model.state_dict()
        if set(data["state_dict"])!=set(expected_state):
            raise ValueError("incomplete control/center state")
        for name,value in data["state_dict"].items():
            if not isinstance(value,Tensor) or value.shape!=expected_state[name].shape or value.dtype!=expected_state[name].dtype:
                raise ValueError(f"checkpoint state shape/dtype mismatch: {name}")
        if set(data["initialization_rng"])!=set(model.initialization_rng):
            raise ValueError("incomplete control initialization RNG states")
        for state in data["initialization_rng"].values():
            torch.Generator(device="cpu").set_state(state)
        # Validate shared center/source/sample metadata at the actual layer shape.
        # The original full config remains validated and is retained on the result.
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


class R1FFNReference(_ControlCheckpoint,R1ProgressiveReference):
    """Only FFN matrix shapes change; all R1 continuous/discrete rules are reused."""
    CONFIG_CLASS=R1FFNConfig
    CHECKPOINT_FORMAT="r1-ffn-reference-checkpoint-1"

    def __init__(self,config:R1FFNConfig,*,allow_debug_centers=False):
        if not isinstance(config,R1FFNConfig):
            raise TypeError("expected R1FFNConfig")
        super().__init__(config,allow_debug_centers=allow_debug_centers)


class R1FuseReference(_ControlCheckpoint,R1ProgressiveReference):
    """One entrance context, one additive injection after each full R1 stage.

    Inherited bootstrap runs completed shallower stages through this class's
    _run_stage, including their fusion; it samples U at the current entrance
    without consulting the current stage's coarse generator or assignments.
    """
    CONFIG_CLASS=R1FuseConfig
    CHECKPOINT_FORMAT="r1-fuse-reference-checkpoint-1"

    def __init__(self,config:R1FuseConfig,*,allow_debug_centers=False):
        if not isinstance(config,R1FuseConfig):
            raise TypeError("expected R1FuseConfig")
        super().__init__(config,allow_debug_centers=allow_debug_centers)
        with torch.random.fork_rng(devices=[]):
            self.coarse=nn.ModuleList([CoarseContext(config) for _ in config.stage_lengths])
            logit=math.log(config.b_init/(1-config.b_init))
            self.fusion_logits=nn.ParameterList([
                nn.Parameter(torch.tensor(logit,dtype=torch.float32)) for _ in config.stage_lengths
            ])
        # Reinitialize by stable roles so adding coarse modules leaves all common
        # values identical and coarse roles use exactly the R2 initialization rule.
        self.initialization_rng={}
        self._initialize()

    def _run_stage(self,feature,stage_index,*,diagnostics=False,backend="sparse",fixed_candidates=None,
                   disable_fusion=False,b_override=None):
        entry=feature
        context=None if disable_fusion else self.coarse[stage_index](entry)
        unfused,route,record=super()._run_stage(entry,stage_index,diagnostics=diagnostics,
                                              backend=backend,fixed_candidates=fixed_candidates)
        if context is None:
            coefficient=None
            fused=unfused
        else:
            coefficient=self.fusion_logits[stage_index].sigmoid() if b_override is None else feature.new_tensor(b_override)
            fused=unfused+coefficient*context
            ensure_finite(fused,"stage fusion output")
        record.update(entry_feature=entry,context=context,unfused_exit=unfused,fused_exit=fused,
                      fusion_coefficient=coefficient,context_calls=int(not disable_fusion))
        return fused,route,record

    def forward(self,image,*,diagnostics=False,backend="sparse",fixed_candidates=None,collect_event=None,
                disable_fusion=False,b_override=None):
        if type(disable_fusion) is not bool:
            raise ValueError("disable_fusion must be boolean")
        if b_override is not None and (type(b_override) not in (int,float) or not math.isfinite(b_override) or not 0<=b_override<=1):
            raise ValueError("diagnostic b override must be finite in [0,1]")
        if (disable_fusion or b_override is not None) and (not diagnostics or collect_event is not None):
            raise ValueError("fusion overrides require diagnostics and cannot collect statistics")
        if disable_fusion and b_override is not None:
            raise ValueError("choose disabling fusion or coefficient override, not both")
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
                raise ValueError("dense oracle requires diagnostic mode and fixed layer candidates")
            if fixed_candidates is not None and (not diagnostics or len(fixed_candidates)!=len(self.stages)):
                raise ValueError("fixed candidates require diagnostic per-stage sequences")
            fingerprint=_tensor_sha(image) if collect_event is not None else None
            if collect_event is not None and collect_event in self._pending["events"] and self._pending["events"][collect_event]!=fingerprint:
                raise ValueError("recomputed event changed input/slots")
            shallow=self.shallow(image); ensure_finite(shallow,"shallow features")
            feature=shallow
            routes,layers,layer_candidates,layer_attention,layer_lengths,selections=[],[],[],[],[],[]
            entries,contexts,unfused_exits,fused_exits,coefficients,context_calls=[],[],[],[],[],[]
            for s in range(len(self.stages)):
                fixed=None if fixed_candidates is None else fixed_candidates[s]
                feature,route,record=self._run_stage(feature,s,diagnostics=diagnostics,backend=backend,
                    fixed_candidates=fixed,disable_fusion=disable_fusion,b_override=b_override)
                if diagnostics or collect_event is not None:
                    routes.append(route)
                if diagnostics:
                    layers.extend(record["layers"]); layer_candidates.append(record["candidates"])
                    layer_attention.append(record["attention"]); layer_lengths.append(record["lengths"])
                    selections.append(record["selection_calls"]); entries.append(record["entry_feature"])
                    contexts.append(record["context"]); unfused_exits.append(record["unfused_exit"])
                    fused_exits.append(record["fused_exit"]); coefficients.append(record["fusion_coefficient"])
                    context_calls.append(record["context_calls"])
            fused=shallow+self.fusion(feature); ensure_finite(fused,"fused features")
            result=F.pixel_shuffle(self.head(fused),self.config.scale); ensure_finite(result,"model output")
            if collect_event is not None:
                self._collect_routes(collect_event,fingerprint,routes)
            if diagnostics:
                return result,dict(routes=tuple(routes),layers=layers,layer_candidates=tuple(layer_candidates),
                    layer_attention=tuple(layer_attention),layer_lengths=tuple(layer_lengths),selection_calls=selections,
                    entry_features=tuple(entries),contexts=tuple(contexts),unfused_exits=tuple(unfused_exits),
                    fused_exits=tuple(fused_exits),fusion_coefficients=tuple(coefficients),context_call_counts=context_calls)
            return result
        except Exception:
            if collect_event is not None: self.abort_update()
            raise
