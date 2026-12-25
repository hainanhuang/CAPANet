"""V1 R0/R1-A/B/C CPU-FP32 reference, including explicit center transactions.

No optimizer or distributed integration is hidden here. The caller declares a
successful completed optimization step before committing collected directions.
Bootstrap is explicit, training-mode only, and never runs from inference input.
"""
from dataclasses import dataclass, fields
import copy
import hashlib
import math
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import device_ops

from r1_reference import (
    R1Config, R1AReference, InteractionLayer, conv3, Routing, build_routing, candidate_attention,
    dense_masked_attention, ensure_finite, rms, role_seed, tensor_rms,
)


@dataclass(frozen=True)
class R1ProgressiveConfig(R1Config):
    method_version: str = "V1-R1-progressive-reference-1"
    contraction: bool = True
    variant: str = "R1-B"
    rho: object = 0.75

    def __post_init__(self):
        # Reuse base validation without treating the new version as the old one.
        values = {field.name: getattr(self, field.name) for field in fields(R1Config)}
        values.update(method_version="V1-R1-A-reference-1", contraction=False)
        R1Config(**values)
        if self.method_version != "V1-R1-progressive-reference-1":
            raise ValueError("unsupported progressive method version")
        if self.variant not in ("R0", "R1-A", "R1-B", "R1-C"):
            raise ValueError("unknown variant")
        if type(self.contraction) is not bool:
            raise ValueError("contraction must be a boolean")
        if self.variant in ("R0", "R1-A"):
            if self.contraction or self.rho is not None:
                raise ValueError("R0 and R1-A require contraction=False, rho=None")
        elif not self.contraction or type(self.rho) not in (int, float) or not math.isfinite(self.rho) or not 0 < self.rho < 1:
            raise ValueError("B/C require explicit contraction with 0 < rho < 1")
        if self.variant == "R0" and any(length != 1 for length in self.stage_lengths):
            raise ValueError("R0 must refresh every layer")

    @classmethod
    def for_variant(cls, variant, **overrides):
        values = dict(variant=variant, contraction=variant in ("R1-B", "R1-C"),
                      rho={"R0":None, "R1-A":None, "R1-B":0.75, "R1-C":0.5}[variant],
                      stage_lengths=(1,)*12 if variant == "R0" else (4,4,4))
        values.update(overrides)
        return cls(**values)


def target_candidate_count(initial_lengths: Tensor, layer_index: int, rho, k_min: int):
    """Count is based on initial M, never recursively rounded current counts."""
    if initial_lengths.dtype != torch.long or not (initial_lengths >= 1).all():
        raise ValueError("initial lengths must be positive int64")
    if type(layer_index) is not int or layer_index < 0 or type(k_min) is not int or k_min < 1:
        raise ValueError("invalid layer index or lower bound")
    if rho is None:
        return initial_lengths.clone()
    if not math.isfinite(rho) or not 0 < rho < 1:
        raise ValueError("invalid contraction rate")
    geometric = (initial_lengths.double() * (rho**layer_index)).ceil().long()
    return torch.minimum(initial_lengths, geometric.clamp_min(k_min))


@torch.no_grad()
def select_next_candidates(candidates: Tensor, attention: Tensor, target_lengths: Tensor):
    """Average heads; rank by score then original ID; store in prior stage order.

    Returns the SAME tensor if every row keeps its current length. This lets a
    verifier check the no-selection boundary without requiring useless Top-k.
    """
    if attention.ndim != 4 or attention.shape[:3] != candidates.shape or target_lengths.shape != candidates.shape[:2]:
        raise ValueError("incompatible selection shapes")
    if candidates.dtype != torch.long or target_lengths.dtype != torch.long:
        raise ValueError("candidate identities/counts must be int64")
    ensure_finite(attention, "selection attention")
    current = (candidates >= 0).sum(dim=-1)
    if not ((target_lengths >= 1) & (target_lengths <= current)).all():
        raise ValueError("selection must be nonempty and nested")
    if torch.equal(current, target_lengths):
        return candidates
    result = torch.full((*candidates.shape[:2], int(target_lengths.max())), -1, dtype=torch.long)
    scores = attention.detach().mean(dim=-1)
    for b in range(candidates.shape[0]):
        for query in range(candidates.shape[1]):
            valid_columns = (candidates[b,query] >= 0).nonzero().flatten().tolist()
            if len({int(candidates[b,query,j]) for j in valid_columns}) != len(valid_columns):
                raise ValueError("duplicate candidate identity")
            count = int(target_lengths[b,query])
            if count < len(valid_columns):
                ranked = sorted(valid_columns, key=lambda j: (-float(scores[b,query,j]), int(candidates[b,query,j])))
                selected = set(ranked[:count])
                columns = [j for j in valid_columns if j in selected]
            else:
                columns = valid_columns
            result[b,query,:count] = candidates[b,query,columns]
    return result


@torch.no_grad()
def ema_center_update(centers: Tensor, sums: Tensor, counts: Tensor, beta: float, tau: float):
    """Pure guarded EMA; returns (new_centers, report), never mutates inputs."""
    if centers.shape != sums.shape or counts.shape != centers.shape[:-1] or counts.dtype != torch.long:
        raise ValueError("invalid center statistics shapes/types")
    if centers.dtype != torch.float32 or sums.dtype != torch.float32 or centers.device.type!="cpu" or sums.device.type!="cpu":
        raise ValueError("center EMA requires CPU FP32")
    if not math.isfinite(beta) or not 0<=beta<1 or not math.isfinite(tau) or tau<=0 or (counts<0).any():
        raise ValueError("invalid EMA constants or counts")
    ensure_finite(centers,"EMA centers")
    ensure_finite(sums,"EMA direction sums")
    if not torch.allclose(centers.norm(dim=-1),torch.ones_like(counts,dtype=torch.float32),atol=2e-6,rtol=0):
        raise ValueError("EMA centers must be unit vectors")
    updated=centers.clone()
    reasons={"updated":0,"empty":0,"near_zero_mean":0,"near_zero_combination":0}
    mean_norms=torch.zeros_like(counts,dtype=torch.float32)
    old_rows, sum_rows, new_rows = (value.reshape(-1,centers.shape[-1]) for value in (centers,sums,updated))
    for index,count in enumerate(counts.flatten().tolist()):
        if count==0:
            reasons["empty"]+=1
            continue
        mean=sum_rows[index]/count  # Its length is intentionally retained.
        norm=mean.norm()
        ensure_finite(norm,"center mean norm")
        mean_norms.flatten()[index]=norm
        if norm<=tau:
            reasons["near_zero_mean"]+=1
            continue
        combined=beta*old_rows[index]+(1-beta)*mean
        norm=combined.norm()
        ensure_finite(norm,"combined center norm")
        if norm<=tau:
            reasons["near_zero_combination"]+=1
            continue
        new_rows[index]=combined/norm
        reasons["updated"]+=1
    ensure_finite(updated,"updated centers")
    return updated,dict(reasons=reasons,counts=counts.tolist(),mean_norms=mean_norms.tolist())


def _tensor_sha(value):
    digest = hashlib.sha256()
    digest.update(str((str(value.dtype), tuple(value.shape))).encode())
    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _weights_sha(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(_tensor_sha(parameter).encode())
    return digest.hexdigest()


def _validate_candidates(candidates, batch, count):
    if candidates.dtype != torch.long or candidates.ndim != 3 or candidates.shape[:2] != (batch,count):
        raise ValueError("invalid candidate tensor")
    if not ((candidates >= -1) & (candidates < count)).all() or not (candidates >= 0).any(-1).all():
        raise ValueError("invalid identity or empty candidate row")
    for row in candidates.flatten(0,1):
        valid = row[row >= 0]
        if valid.unique().numel() != valid.numel() or not (row[valid.numel():] == -1).all():
            raise ValueError("duplicate or non-tail padding")


class ProgressiveInteractionLayer(InteractionLayer):
    def aggregate(self, q, k, v, candidates, diagnostics):
        if self.config.precision == "float32":
            return device_ops.aggregate(q, k, v, candidates, diagnostics, self.config.contraction)
        return candidate_attention(q, k, v, candidates)

    def forward(self, feature, candidates, *, backend="sparse", diagnostics=False):
        batch, dim, height, width = feature.shape
        tokens = feature.flatten(2).transpose(1,2)
        relation = rms(tokens, self.config.rms_epsilon)
        shape = (batch,height*width,self.config.heads,dim//self.config.heads)
        q, k, v = self.q(relation).reshape(shape), self.k(relation).reshape(shape), self.v(tokens).reshape(shape)
        for name, tensor in (("Q",q),("K",k),("V",v)):
            ensure_finite(tensor,name)
        if backend == "sparse":
            aggregate, attention, logits = self.aggregate(q, k, v, candidates, diagnostics)
        else:
            aggregate = dense_masked_attention(q,k,v,candidates)
            attention = None  # Dense diagnostic uses fixed identities at every layer.
            logits = None
        content = self.out(aggregate).transpose(1,2).reshape_as(feature)
        local = self.local(feature)
        ensure_finite(content,"content branch")
        ensure_finite(local,"local branch")
        merged = feature+local+content
        merged_tokens = merged.flatten(2).transpose(1,2)
        ffn = self.ffn2(F.gelu(self.ffn1(rms(merged_tokens,self.config.rms_epsilon)),approximate="none"))
        result = merged+ffn.transpose(1,2).reshape_as(feature)
        ensure_finite(result,"layer output")
        stats = None
        if diagnostics:
            stats = dict(feature_rms=tensor_rms(feature),local_rms=tensor_rms(local),content_rms=tensor_rms(content),
                         ffn_rms=tensor_rms(ffn),output_rms=tensor_rms(result))
            if logits is not None:
                actual = logits.detach()[candidates>=0]
                stats.update(logits_min=float(actual.min()),logits_max=float(actual.max()))
        return result, attention, stats


class R1ProgressiveReference(R1AReference):
    """A/B/C with isolated state collection and all-or-nothing EMA commit.

    Temporary/synthetic centers require explicit debug opt-in. A checkpoint
    carrying a completed train-reference bootstrap can load without that opt-in,
    but this does not assert training quality or optimizer-state resumability.
    """
    @property
    def supported_devices(self):
        return ("cpu", "cuda") if self.config.precision == "float32" else ("cpu",)
    layer_type = ProgressiveInteractionLayer

    def __init__(self, config: R1ProgressiveConfig, *, allow_debug_centers=False):
        if not isinstance(config, R1ProgressiveConfig):
            raise TypeError("expected R1ProgressiveConfig")
        nn.Module.__init__(self)
        if not allow_debug_centers:
            raise ValueError("new models start with temporary centers; explicit debug opt-in is required")
        self.config = config
        with torch.random.fork_rng(devices=[]):
            self.shallow = conv3(3, config.dim)
            self.stages = nn.ModuleList([
                nn.ModuleList([self.layer_type(config) for _ in range(length)])
                for length in config.stage_lengths
            ])
            self.fusion = conv3(config.dim, config.dim)
            self.head = conv3(config.dim, 3*config.scale**2)
        self.register_buffer("centers", torch.empty(len(config.stage_lengths), config.num_centers, config.dim))
        self.register_buffer("centers_reference_initialized", torch.zeros(len(config.stage_lengths), dtype=torch.bool))
        self.initialization_rng = {}
        self._initialize()
        self.center_provenance = {"source":"debug-temporary-unit-vectors", "bootstrap":None, "successful_commits":0}
        self.bootstrap_rng = {}
        self._pending = None
        self.last_update_report = None

    def validate_state(self):
        for name, value in self.state_dict().items():
            if value.is_floating_point():
                if value.device.type not in self.supported_devices or value.dtype != torch.float32:
                    raise ValueError(f"expected float32 on {self.supported_devices}")
                ensure_finite(value, name)
        norms = self.centers.norm(dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=2e-6, rtol=0):
            raise ValueError("centers must be unit vectors")
        if self.centers_reference_initialized.dtype != torch.bool:
            raise ValueError("invalid bootstrap flags")
        if hasattr(self, "center_provenance"):
            source = self.center_provenance["source"]
            expected_flag = source in ("debug-synthetic", "train-reference")
            if not (self.centers_reference_initialized == expected_flag).all():
                raise ValueError("center source/initialization flags disagree")
        if getattr(self, "_pending", None) is not None and not torch.equal(self.centers, self._pending["snapshot"]):
            raise RuntimeError("center snapshot changed during active update")

    def _validate_image(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[0], *image.shape[2:]) < 1:
            raise ValueError("expected nonempty NCHW RGB input")
        if (image.dtype != torch.float32 or image.device != self.centers.device
                or image.device.type not in self.supported_devices or torch.is_autocast_enabled(image.device.type)):
            raise ValueError(f"expected model-device FP32 without autocast on {self.supported_devices}")
        ensure_finite(image, "input")
        if image.min() < 0 or image.max() > 1:
            raise ValueError("input must be RGB [0,1]")

    def _route(self, entry, centers, diagnostics, fallback=None):
        if self.config.precision == "float32":
            return device_ops.route(entry, fallback, centers, self.config, diagnostics)
        return build_routing(entry, entry if fallback is None else fallback, centers, self.config)

    def _select(self, candidates, attention, targets):
        if self.config.precision == "float32":
            return device_ops.ranked_prefix(candidates, device_ops.rank_columns(candidates, attention), targets)
        return select_next_candidates(candidates, attention, targets)

    def _run_stage(self, feature, stage_index, *, diagnostics=False, backend="sparse", fixed_candidates=None):
        entry = rms(feature.flatten(2).transpose(1,2),self.config.rms_epsilon)
        routing = self._route(entry, self.centers[stage_index].detach(), diagnostics)
        current = routing.candidates
        records, candidates_used, attentions, counts = [], [], [], []
        selections = 0
        stage = self.stages[stage_index]
        if fixed_candidates is not None and len(fixed_candidates) != len(stage):
            raise ValueError("one fixed candidate tensor per layer is required")
        for layer_index, layer in enumerate(stage):
            if fixed_candidates is not None:
                current = fixed_candidates[layer_index]
                _validate_candidates(current, feature.shape[0], feature.shape[2]*feature.shape[3])
            if diagnostics:
                candidates_used.append(current.detach().clone())
                counts.append((current>=0).sum(-1))
            feature, attention, stats = layer(feature,current,backend=backend,diagnostics=diagnostics)
            if diagnostics:
                records.append(dict(stage=stage_index,layer=layer_index,**stats))
                attentions.append(attention.detach().clone() if attention is not None else None)
            if fixed_candidates is None and layer_index+1 < len(stage) and self.config.contraction:
                targets = target_candidate_count(routing.lengths,layer_index+1,self.config.rho,self.config.k_min)
                if (targets < (current>=0).sum(-1)).any():
                    current = self._select(current,attention,targets)
                    selections += 1
        return feature,routing,dict(layers=records,candidates=candidates_used,attention=attentions,lengths=counts,selection_calls=selections)

    def forward(self,image,*,diagnostics=False,backend="sparse",fixed_candidates=None,collect_event=None):
        if collect_event is not None:
            if diagnostics or backend != "sparse" or fixed_candidates is not None or not self.training:
                raise ValueError("statistics require ordinary training forward, not diagnostics/eval")
            if self._pending is None or not isinstance(collect_event,str) or not collect_event:
                raise ValueError("collection requires active update and nonempty event ID")
        try:
            self.validate_state()
            self._validate_image(image)
            if backend not in ("sparse","dense"):
                raise ValueError("unknown backend")
            if backend == "dense" and (not diagnostics or fixed_candidates is None):
                raise ValueError("dense oracle requires diagnostic mode and fixed layer candidates")
            if fixed_candidates is not None and (not diagnostics or len(fixed_candidates)!=len(self.stages)):
                raise ValueError("fixed candidates require diagnostic mode and one sequence per stage")
            fingerprint = _tensor_sha(image) if collect_event is not None else None
            if collect_event is not None and collect_event in self._pending["events"] and self._pending["events"][collect_event] != fingerprint:
                raise ValueError("recomputed event uses different image slots/input")
            shallow = self.shallow(image)
            ensure_finite(shallow,"shallow features")
            feature = shallow
            routes, layers, layer_candidates, layer_attention, layer_lengths, selection_calls = [],[],[],[],[],[]
            for s in range(len(self.stages)):
                fixed = None if fixed_candidates is None else fixed_candidates[s]
                feature,route,record = self._run_stage(feature,s,diagnostics=diagnostics,backend=backend,fixed_candidates=fixed)
                if diagnostics or collect_event is not None:
                    routes.append(route)
                if diagnostics:
                    layers.extend(record["layers"])
                    layer_candidates.append(record["candidates"])
                    layer_attention.append(record["attention"])
                    layer_lengths.append(record["lengths"])
                    selection_calls.append(record["selection_calls"])
            fused = shallow+self.fusion(feature)
            ensure_finite(fused,"fused features")
            result = F.pixel_shuffle(self.head(fused),self.config.scale)
            ensure_finite(result,"model output")
            if collect_event is not None:
                self._collect_routes(collect_event,fingerprint,routes)
            if diagnostics:
                return result,dict(routes=tuple(routes),layers=layers,layer_candidates=tuple(layer_candidates),
                                   layer_attention=tuple(layer_attention),layer_lengths=tuple(layer_lengths),selection_calls=selection_calls)
            return result
        except Exception:
            # A failing true training event invalidates the whole optimization attempt.
            # Diagnostic errors do not touch a pending training transaction.
            if collect_event is not None:
                self.abort_update()
            raise

    def begin_update(self,attempt_id):
        if not self.training or self._pending is not None:
            raise RuntimeError("begin_update requires training mode and no active transaction")
        if not isinstance(attempt_id,str) or not attempt_id:
            raise ValueError("attempt ID must be a nonempty string")
        self.validate_state()
        self._pending = dict(attempt_id=attempt_id,snapshot=self.centers.detach().clone(),
                             sums=torch.zeros_like(self.centers),counts=self.centers.new_zeros(self.centers.shape[:2],dtype=torch.long),events={})

    @torch.no_grad()
    def _collect_routes(self,event,fingerprint,routes):
        if event in self._pending["events"]:
            return
        sums, counts = torch.zeros_like(self.centers),torch.zeros_like(self._pending["counts"])
        for s,route in enumerate(routes):
            valid = route.valid_direction
            assignments = route.assignment[valid]
            directions = route.directions[valid]
            sums[s].index_add_(0,assignments,directions)
            counts[s].index_add_(0,assignments,torch.ones_like(assignments,dtype=torch.long))
        new_sums = self._pending["sums"]+sums
        new_counts = self._pending["counts"]+counts
        ensure_finite(new_sums,"center direction sums")
        if (new_counts < self._pending["counts"]).any():
            raise OverflowError("center count overflow")
        self._pending["sums"] = new_sums
        self._pending["counts"] = new_counts
        self._pending["events"][event] = fingerprint

    def pending_statistics(self):
        """Detached copies for auditing, never writable references to live state."""
        return copy.deepcopy(self._pending)

    def abort_update(self):
        report = dict(status="discarded",attempt_id=None if self._pending is None else self._pending["attempt_id"])
        self._pending = None
        self.last_update_report = report
        return copy.deepcopy(report)

    @torch.no_grad()
    def finish_update(self,*,success,backward_complete=False):
        if type(success) is not bool or type(backward_complete) is not bool:
            raise ValueError("success/backward_complete must be explicit booleans")
        if self._pending is None:
            raise RuntimeError("no active transaction")
        if not self.training:
            raise RuntimeError("cannot commit in evaluation mode")
        if not success:
            return self.abort_update()
        if not backward_complete:
            raise RuntimeError("caller must attest backward and successful optimizer update completed")
        try:
            self.validate_state()
            state = self._pending
            # One small table per successful update; use the reference EMA
            # reduction and its exact fallback/metadata semantics on the host.
            updated,ema_report=ema_center_update(state["snapshot"].cpu(),state["sums"].cpu(),state["counts"].cpu(),self.config.center_beta,self.config.direction_tau)
            report = dict(status="committed",attempt_id=state["attempt_id"],events=len(state["events"]),
                          **ema_report)
            # No live center mutation occurs before all stages have passed guards.
            self.centers.copy_(updated)
            self.center_provenance["successful_commits"] += 1
            self._pending = None
            self.last_update_report = report
            return copy.deepcopy(report)
        except Exception:
            self.abort_update()
            raise

    def _bootstrap_vectors(self, feature, stage_index):
        direction = rms(feature.flatten(2).transpose(1, 2), self.config.rms_epsilon)[0]
        norms = direction.norm(dim=-1)
        ensure_finite(norms, "bootstrap direction norms")
        ids = (norms > self.config.direction_tau).nonzero().flatten()
        return direction[ids] / norms[ids, None], ids

    @torch.no_grad()
    def bootstrap_centers(self,references,*,source,manifest,seed):
        if not self.training or self._pending is not None:
            raise RuntimeError("bootstrap requires training mode outside an update transaction")
        if self.center_provenance["bootstrap"] is not None or self.center_provenance["successful_commits"]:
            raise RuntimeError("refusing to bootstrap established/updated centers")
        if source not in ("debug-synthetic","train-reference"):
            raise ValueError("bootstrap source must be explicitly tagged")
        if not isinstance(manifest,dict) or not manifest or (source=="train-reference" and manifest.get("purpose")!="training"):
            raise ValueError("provide source manifest; train-reference requires purpose=training")
        if type(seed) is not int or not 0<=seed<2**63:
            raise ValueError("invalid bootstrap seed")
        self.validate_state()
        samples = list(references)
        if not samples:
            raise ValueError("reference list must be finite and nonempty")
        identifiers = []
        for item in samples:
            if not isinstance(item,(tuple,list)) or len(item)!=2 or not isinstance(item[0],str) or not item[0]:
                raise ValueError("each reference is a stable sample_id and a single image tensor")
            sample_id,image = item
            self._validate_image(image)
            if image.shape[0]!=1 or sample_id in identifiers:
                raise ValueError("reference sample identities must be unique; batch size must be one")
            identifiers.append(sample_id)
        # Ensure metadata can be represented by safe primitive checkpoint data.
        import json
        clean_manifest = json.loads(json.dumps(manifest,allow_nan=False))
        snapshot = self.centers.clone()
        flags = self.centers_reference_initialized.clone()
        provenance = copy.deepcopy(self.center_provenance)
        rng_before = copy.deepcopy(self.bootstrap_rng)
        weights_sha = _weights_sha(self)
        records, generated_rng = [], {}
        try:
            for target_stage in range(len(self.stages)):
                directions, image_indices, token_ids = [], [], []
                for sample_index, (sample_id,image) in enumerate(samples):
                    feature = self.shallow(image)
                    ensure_finite(feature,"bootstrap shallow feature")
                    # Only already-established shallower stages run. Current-stage
                    # directions do not depend on current-center assignment.
                    for s in range(target_stage):
                        feature,_,_ = self._run_stage(feature,s)
                    unit, valid_ids = self._bootstrap_vectors(feature, target_stage)
                    directions.append(unit)
                    token_ids.append(valid_ids.cpu())
                    image_indices.append(torch.full((valid_ids.numel(),), sample_index, dtype=torch.long))
                eligible = torch.cat(directions)
                source_image, source_token = torch.cat(image_indices), torch.cat(token_ids)
                stage_seed = role_seed(seed,f"bootstrap:{target_stage}")
                generator = torch.Generator(device="cpu").manual_seed(stage_seed)
                chosen = torch.randperm(len(eligible),generator=generator)[:self.config.num_centers].tolist()
                for center,position in enumerate(chosen):
                    self.centers[target_stage,center].copy_(eligible[position])
                generated_rng[f"bootstrap:{target_stage}"] = generator.get_state().clone()
                records.append(dict(stage=target_stage,eligible=len(eligible),replaced=len(chosen),
                                    retained=self.config.num_centers-len(chosen),
                                    retained_reason="insufficient_valid_reference_identities" if len(chosen)<self.config.num_centers else None,
                                    selected_identities=[[samples[int(source_image[i])][0], int(source_token[i])] for i in chosen],
                                    derived_seed=stage_seed))
            metadata = dict(source=source,manifest=clean_manifest,seed=seed,weight_sha256=weights_sha,
                            reference_inputs=[dict(sample_id=sample_id,shape=list(image.shape),sha256=_tensor_sha(image)) for sample_id,image in samples],
                            stages=records)
            self.centers_reference_initialized.fill_(True)
            self.center_provenance = dict(source=source,bootstrap=metadata,successful_commits=0)
            self.bootstrap_rng = generated_rng
            self.validate_state()
            return copy.deepcopy(metadata)
        except Exception:
            self.centers.copy_(snapshot)
            self.centers_reference_initialized.copy_(flags)
            self.center_provenance = provenance
            self.bootstrap_rng = rng_before
            raise

    def save_checkpoint(self,path):
        if self._pending is not None:
            raise RuntimeError("checkpoint only at completed center transaction boundaries")
        self.validate_state()
        torch.save(dict(format="r1-progressive-checkpoint-1",config=self.config.to_dict(),
                        state_dict=self.state_dict(),center_provenance=copy.deepcopy(self.center_provenance),
                        initialization_rng=self.initialization_rng,bootstrap_rng=self.bootstrap_rng,
                        last_update_report=self.last_update_report,torch_version=str(torch.__version__),
                        optimizer_state_included=False),path)

    @classmethod
    def load_checkpoint(cls,path,*,allow_debug_centers=False):
        data = torch.load(path,map_location="cpu",weights_only=True)
        expected = {"format","config","state_dict","center_provenance","initialization_rng","bootstrap_rng","last_update_report","torch_version","optimizer_state_included"}
        if set(data)!=expected or data["format"]!="r1-progressive-checkpoint-1" or data["optimizer_state_included"] is not False:
            raise ValueError("incomplete or unsupported progressive checkpoint")
        provenance=data["center_provenance"]
        if set(provenance)!={"source","bootstrap","successful_commits"} or provenance["source"] not in ("debug-temporary-unit-vectors","debug-synthetic","train-reference"):
            raise ValueError("invalid center provenance")
        if provenance["source"]!="train-reference" and not allow_debug_centers:
            raise ValueError("temporary/synthetic centers require explicit debug opt-in")
        if type(provenance["successful_commits"]) is not int or provenance["successful_commits"]<0:
            raise ValueError("invalid commit count")
        config=R1ProgressiveConfig.from_dict(data["config"])
        model=cls(config,allow_debug_centers=True)
        expected_state=model.state_dict()
        if set(data["state_dict"])!=set(expected_state):
            raise ValueError("incomplete model/center state")
        for name,value in data["state_dict"].items():
            if not isinstance(value,Tensor) or value.shape!=expected_state[name].shape or value.dtype!=expected_state[name].dtype:
                raise ValueError(f"checkpoint state shape/dtype mismatch: {name}")
        model.load_state_dict(data["state_dict"],strict=True)
        if set(data["initialization_rng"])!=set(model.initialization_rng):
            raise ValueError("incomplete initialization RNG state")
        expected_bootstrap = {f"bootstrap:{s}" for s in range(len(model.stages))} if provenance["bootstrap"] is not None else set()
        if set(data["bootstrap_rng"])!=expected_bootstrap:
            raise ValueError("incomplete bootstrap RNG state")
        if provenance["source"]=="debug-temporary-unit-vectors":
            if provenance["bootstrap"] is not None:
                raise ValueError("temporary center source cannot have bootstrap metadata")
        else:
            meta=provenance["bootstrap"]
            if not isinstance(meta,dict) or set(meta)!={"source","manifest","seed","weight_sha256","reference_inputs","stages"} or meta["source"]!=provenance["source"]:
                raise ValueError("incomplete bootstrap provenance")
            if len(meta["stages"])!=len(model.stages) or not meta["reference_inputs"] or not meta["manifest"]:
                raise ValueError("incomplete bootstrap manifest/stages")
            if provenance["source"]=="train-reference" and meta["manifest"].get("purpose")!="training":
                raise ValueError("missing training-purpose source")
            if type(meta["seed"]) is not int or not 0<=meta["seed"]<2**63 or not isinstance(meta["weight_sha256"],str) or len(meta["weight_sha256"])!=64:
                raise ValueError("invalid bootstrap weight/seed provenance")
            sample_sizes={}
            for reference in meta["reference_inputs"]:
                if not isinstance(reference,dict) or set(reference)!={"sample_id","shape","sha256"}:
                    raise ValueError("incomplete reference input provenance")
                shape=reference["shape"]
                if not isinstance(reference["sample_id"],str) or not reference["sample_id"] or reference["sample_id"] in sample_sizes:
                    raise ValueError("invalid reference identity")
                if len(shape)!=4 or shape[:2]!=[1,3] or any(type(n) is not int or n<1 for n in shape):
                    raise ValueError("invalid reference shape")
                if not isinstance(reference["sha256"],str) or len(reference["sha256"])!=64:
                    raise ValueError("missing input fingerprint")
                sample_sizes[reference["sample_id"]]=shape[2]*shape[3]
            required_stage={"stage","eligible","replaced","retained","retained_reason","selected_identities","derived_seed"}
            for stage,record in enumerate(meta["stages"]):
                if not isinstance(record,dict) or set(record)!=required_stage or record["stage"]!=stage:
                    raise ValueError("incomplete stage bootstrap provenance")
                if any(type(record[key]) is not int or record[key]<0 for key in ("eligible","replaced","retained","derived_seed")):
                    raise ValueError("invalid bootstrap counts/seed")
                if record["replaced"]!=min(config.num_centers,record["eligible"]) or record["retained"]!=config.num_centers-record["replaced"]:
                    raise ValueError("inconsistent bootstrap counts")
                expected_reason="insufficient_valid_reference_identities" if record["retained"] else None
                if record["retained_reason"]!=expected_reason or record["derived_seed"]!=role_seed(meta["seed"],f"bootstrap:{stage}"):
                    raise ValueError("inconsistent bootstrap seed/retention reason")
                identities=record["selected_identities"]
                if not isinstance(identities,list) or len(identities)!=record["replaced"]:
                    raise ValueError("missing selected identities")
                normalized=[]
                for identity in identities:
                    if not isinstance(identity,list) or len(identity)!=2 or identity[0] not in sample_sizes or type(identity[1]) is not int or not 0<=identity[1]<sample_sizes[identity[0]]:
                        raise ValueError("invalid selected sample/token identity")
                    normalized.append(tuple(identity))
                if len(normalized)!=len(set(normalized)):
                    raise ValueError("duplicate sampled identity")
        for state in list(data["initialization_rng"].values())+list(data["bootstrap_rng"].values()):
            torch.Generator(device="cpu").set_state(state)
        model.initialization_rng=data["initialization_rng"]
        model.bootstrap_rng=data["bootstrap_rng"]
        model.center_provenance=copy.deepcopy(provenance)
        model.last_update_report=data["last_update_report"]
        model.validate_state()
        return model
