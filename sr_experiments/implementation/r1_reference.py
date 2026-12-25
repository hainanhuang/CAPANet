"""CPU/FP32 correctness reference for method V1, R1-A (no contraction).

This deliberately uses Python routing loops and padded gathers. It is not a
deployment kernel or a training implementation. Centers are debug-only buffers;
ordinary forwards never collect statistics or commit center updates.
"""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class R1Config:
    method_version: str = "V1-R1-A-reference-1"
    scale: int = 4
    dim: int = 48
    stage_lengths: tuple = (4, 4, 4)
    heads: int = 4
    ffn_dim: int = 96
    num_centers: int = 16
    block_size: int = 32
    halo: int = 8
    k_min: int = 12  # Recorded for the method family; unused in R1-A.
    contraction: bool = False
    rms_epsilon: float = 1e-6
    direction_tau: float = 1e-6
    center_beta: float = 0.99  # Reserved; this reference never commits EMA.
    residual_init_scale: float = 0.1
    weight_seed: int = 610601
    center_seed: int = 610602
    input_convention: str = "NCHW RGB float32 [0,1]; no mean subtraction"
    precision: str = "cpu-float32"
    activation: str = "gelu-exact"
    conv_boundary: str = "replicate"
    bias: bool = False
    dropout: float = 0.0
    position_embedding: str = "none"
    initialization: str = "uniform[-1/sqrt(fan_in),1/sqrt(fan_in)]"
    rng_scheme: str = "torch.Generator(cpu); SHA256(seed:role), first 8 bytes big-endian mod 2**63"
    center_status: str = "debug-temporary-unit-vectors"

    def __post_init__(self):
        for name in ("scale", "dim", "heads", "ffn_dim", "num_centers", "block_size", "k_min"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.stage_lengths or any(type(n) is not int or n < 1 for n in self.stage_lengths):
            raise ValueError("stage_lengths must contain positive integers")
        if type(self.halo) is not int or self.halo < 0 or self.dim % self.heads:
            raise ValueError("invalid halo or head dimension")
        for name in ("weight_seed", "center_seed"):
            if type(getattr(self, name)) is not int or not 0 <= getattr(self, name) < 2**63:
                raise ValueError(f"invalid {name}")
        for name in ("rms_epsilon", "direction_tau", "residual_init_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.center_beta) or not 0 <= self.center_beta < 1:
            raise ValueError("invalid center_beta")
        fixed = {
            "method_version": "V1-R1-A-reference-1", "contraction": False,
            "input_convention": "NCHW RGB float32 [0,1]; no mean subtraction",
            "activation": "gelu-exact",
            "conv_boundary": "replicate", "bias": False, "dropout": 0.0,
            "position_embedding": "none", "center_status": "debug-temporary-unit-vectors",
            "initialization": "uniform[-1/sqrt(fan_in),1/sqrt(fan_in)]",
            "rng_scheme": "torch.Generator(cpu); SHA256(seed:role), first 8 bytes big-endian mod 2**63",
        }
        if self.precision not in ("cpu-float32", "float32"):
            raise ValueError("expected FP32 execution")
        for key, value in fixed.items():
            if getattr(self, key) != value:
                raise ValueError(f"unsupported reference setting: {key}")

    def to_dict(self):
        data = asdict(self)
        data["stage_lengths"] = list(self.stage_lengths)
        return data

    @classmethod
    def from_dict(cls, data):
        if set(data) != {f.name for f in fields(cls)}:
            raise ValueError("configuration must contain exactly all reference fields")
        values = dict(data)
        values["stage_lengths"] = tuple(values["stage_lengths"])
        return cls(**values)

    @classmethod
    def read(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def ensure_finite(value: Tensor, name: str):
    if not torch.isfinite(value).all():
        raise ValueError(f"non-finite {name}")


def rms(value: Tensor, epsilon: float):
    """Last-axis, non-affine RMS; all callers use real image positions."""
    ensure_finite(value, "RMS input")
    energy = value.square().mean(dim=-1, keepdim=True)
    ensure_finite(energy, "RMS mean square")
    result = value / torch.sqrt(energy + epsilon)
    ensure_finite(result, "RMS output")
    return result


def role_seed(seed: int, role: str):
    return int.from_bytes(hashlib.sha256(f"{seed}:{role}".encode()).digest()[:8], "big") % (2**63)


@dataclass
class Routing:
    # Original row-major token identities, padded with -1; never group-local columns.
    candidates: Tensor  # batch, N, max actual candidate count
    lengths: Tensor  # batch, N
    assignment: Tensor  # batch, N
    valid_direction: Tensor
    directions: Tensor
    groups: tuple  # per-image tuples of per-center original identities


@torch.no_grad()
def build_routing(g: Tensor, u: Tensor, centers: Tensor, config: R1Config):
    """V1 sections 5.1--5.3. Discrete decisions never carry gradients."""
    if g.ndim != 3 or g.shape != u.shape or centers.shape != (config.num_centers, g.shape[-1]):
        raise ValueError("invalid routing shapes")
    for name, tensor in (("G", g), ("U", u), ("centers", centers)):
        if tensor.dtype != torch.float32 or tensor.device.type != "cpu":
            raise ValueError("routing reference requires CPU float32")
        ensure_finite(tensor, name)
    if not torch.allclose(centers.norm(dim=-1), torch.ones(config.num_centers), atol=2e-6, rtol=0):
        raise ValueError("centers must be unit vectors")
    gn, un = g.norm(dim=-1), u.norm(dim=-1)
    ensure_finite(gn, "G norm")
    ensure_finite(un, "U norm")
    use_g, use_u = gn > config.direction_tau, un > config.direction_tau
    valid = use_g | use_u
    direction = torch.zeros_like(g)
    direction[use_g] = g[use_g] / gn[use_g].unsqueeze(-1)
    fallback = ~use_g & use_u
    direction[fallback] = u[fallback] / un[fallback].unsqueeze(-1)
    scores = direction @ centers.T
    best, assignment = scores.max(dim=-1)  # torch.max chooses the first exact tie.
    batch, count, _ = g.shape
    if batch < 1 or count < 1:
        raise ValueError("routing requires nonempty images")
    identities = torch.arange(count).expand(batch, -1)
    assignment = torch.where(valid, assignment, identities % config.num_centers)
    groups, rows, lengths = [], [], torch.zeros(batch, count, dtype=torch.long)
    for b in range(batch):
        image_groups, image_rows = [], [None] * count
        for p in range(config.num_centers):
            members = (assignment[b] == p).nonzero().flatten().tolist()
            order = sorted(members, key=lambda i: (not bool(valid[b, i]), -float(best[b, i]) if valid[b, i] else 0.0, i))
            image_groups.append(tuple(order))
            for start in range(0, len(order), config.block_size):
                end = min(start + config.block_size, len(order))
                keys = order[max(0, start - config.halo):min(len(order), end + config.halo)]
                for query in order[start:end]:
                    image_rows[query] = keys
                    lengths[b, query] = len(keys)
        groups.append(tuple(image_groups))
        rows.append(image_rows)
    candidates = torch.full((batch, count, int(lengths.max())), -1, dtype=torch.long)
    for b in range(batch):
        for query, keys in enumerate(rows[b]):
            candidates[b, query, :len(keys)] = torch.tensor(keys)
    return Routing(candidates, lengths, assignment, valid, direction, tuple(groups))


def candidate_attention(q: Tensor, k: Tensor, v: Tensor, candidates: Tensor):
    """Padded sparse gather. Inputs B,N,heads,head_dim; output B,N,d."""
    mask = candidates >= 0
    if not mask.any(dim=-1).all():
        raise ValueError("empty candidate row")
    batch_index = torch.arange(q.shape[0], device=q.device)[:, None, None]
    indices = candidates.clamp_min(0)  # Only storage; invalid columns are masked.
    keys, values = k[batch_index, indices], v[batch_index, indices]
    logits = (q[:, :, None] * keys).sum(dim=-1) / math.sqrt(q.shape[-1])
    ensure_finite(logits, "attention logits")
    attention = logits.masked_fill(~mask[..., None], -torch.inf).softmax(dim=2)
    output = (attention[..., None] * values).sum(dim=2).flatten(2)
    ensure_finite(output, "attention output")
    return output, attention, logits


def dense_masked_attention(q: Tensor, k: Tensor, v: Tensor, candidates: Tensor):
    """Independent small-N oracle with exactly the supplied candidate identities.

    This full NxN calculation is for verification only, never the normal path.
    """
    batch, count = q.shape[:2]
    mask = torch.zeros(batch, count, count, dtype=torch.bool, device=q.device)
    for b in range(batch):
        for i in range(count):
            keys = candidates[b, i]
            mask[b, i, keys[keys >= 0]] = True
    if not mask.any(dim=-1).all():
        raise ValueError("empty candidate row")
    qh, kh, vh = (x.permute(0, 2, 1, 3) for x in (q, k, v))
    logits = qh @ kh.transpose(-1, -2) / math.sqrt(q.shape[-1])
    ensure_finite(logits, "dense logits")
    attention = logits.masked_fill(~mask[:, None], -torch.inf).softmax(dim=-1)
    output = (attention @ vh).permute(0, 2, 1, 3).flatten(2)
    return output


class ReplicateConv2d(nn.Conv2d):
    def forward(self, image):
        if not image.is_cuda:
            return super().forward(image)
        # Slice/concatenate implements the same one-pixel replicate border while
        # avoiding a nondeterministic CUDA replication_pad2d backward kernel.
        wide = torch.cat((image[..., :1], image, image[..., -1:]), dim=-1)
        padded = torch.cat((wide[:, :, :1], wide, wide[:, :, -1:]), dim=-2)
        return F.conv2d(padded, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


def conv3(in_channels, out_channels, groups=1):
    return ReplicateConv2d(in_channels, out_channels, 3, padding=1, padding_mode="replicate", groups=groups, bias=False)


def tensor_rms(x):
    return float(x.detach().square().mean().sqrt())


class InteractionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.dim
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.local = conv3(d, d, groups=d)
        self.ffn1 = nn.Linear(d, config.ffn_dim, bias=False)
        self.ffn2 = nn.Linear(config.ffn_dim, d, bias=False)

    def forward(self, feature, routing, *, backend="sparse", diagnostics=False):
        b, d, height, width = feature.shape
        tokens = feature.flatten(2).transpose(1, 2)
        relation = rms(tokens, self.config.rms_epsilon)
        shape = (b, height * width, self.config.heads, d // self.config.heads)
        q, k, v = self.q(relation).reshape(shape), self.k(relation).reshape(shape), self.v(tokens).reshape(shape)
        for name, value in (("Q", q), ("K", k), ("V", v)):
            ensure_finite(value, name)
        if backend == "sparse":
            aggregate, attention, logits = candidate_attention(q, k, v, routing.candidates)
        elif backend == "dense":
            aggregate = dense_masked_attention(q, k, v, routing.candidates)
        else:
            raise ValueError("unknown attention backend")
        content = self.out(aggregate).transpose(1, 2).reshape(b, d, height, width)
        local = self.local(feature)
        ensure_finite(content, "content branch")
        ensure_finite(local, "local branch")
        merged = feature + local + content
        merged_tokens = merged.flatten(2).transpose(1, 2)
        ffn = self.ffn2(F.gelu(self.ffn1(rms(merged_tokens, self.config.rms_epsilon)), approximate="none"))
        result = merged + ffn.transpose(1, 2).reshape_as(feature)
        ensure_finite(result, "layer output")
        metrics = None
        if diagnostics:
            metrics = {"feature_rms": tensor_rms(feature), "local_rms": tensor_rms(local),
                       "content_rms": tensor_rms(content), "ffn_rms": tensor_rms(ffn),
                       "output_rms": tensor_rms(result), "relation_rms": tensor_rms(relation),
                       "pre_rms_mean_square_min": float(tokens.detach().square().mean(-1).min())}
            if backend == "sparse":
                actual_logits = logits.detach()[routing.candidates >= 0]
                metrics.update(logits_min=float(actual_logits.min()), logits_max=float(actual_logits.max()),
                               padding_attention_max=float(attention.detach()[routing.candidates < 0].abs().max())
                               if (routing.candidates < 0).any() else 0.0)
        return result, metrics


class R1AReference(nn.Module):
    def __init__(self, config: R1Config, *, allow_debug_centers=False):
        super().__init__()
        if not allow_debug_centers:
            raise ValueError("This implementation only supports temporary debug centers; opt in explicitly")
        self.config = config
        # Constructors use framework defaults briefly, then all weights are replaced.
        # Preserve the caller's global RNG; each final tensor gets its own stable stream.
        with torch.random.fork_rng(devices=[]):
            self.shallow = conv3(3, config.dim)
            self.stages = nn.ModuleList([
                nn.ModuleList([InteractionLayer(config) for _ in range(length)])
                for length in config.stage_lengths
            ])
            self.fusion = conv3(config.dim, config.dim)
            self.head = conv3(config.dim, 3 * config.scale**2)
        self.register_buffer("centers", torch.empty(len(config.stage_lengths), config.num_centers, config.dim))
        self.register_buffer("centers_reference_initialized", torch.zeros(len(config.stage_lengths), dtype=torch.bool))
        self.initialization_rng = {}
        self._initialize()

    @torch.no_grad()
    def _initialize(self):
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                generator = torch.Generator(device="cpu").manual_seed(role_seed(self.config.weight_seed, name))
                fan_in = math.prod(module.weight.shape[1:])
                bound = 1 / math.sqrt(fan_in)
                module.weight.uniform_(-bound, bound, generator=generator)
                if name.startswith("stages.") and name.rsplit(".", 1)[1] in ("local", "out", "ffn2"):
                    module.weight.mul_(self.config.residual_init_scale)
                self.initialization_rng[f"weight:{name}"] = generator.get_state().clone()
        for s in range(len(self.stages)):
            generator = torch.Generator(device="cpu").manual_seed(role_seed(self.config.center_seed, f"center:{s}"))
            for p in range(self.config.num_centers):
                while True:
                    value = torch.randn(self.config.dim, generator=generator)
                    norm = value.norm()
                    if torch.isfinite(value).all() and torch.isfinite(norm) and norm > 0:
                        self.centers[s, p].copy_(value / norm)
                        break
            self.initialization_rng[f"center:{s}"] = generator.get_state().clone()

    def validate_state(self):
        for name, value in self.state_dict().items():
            if value.is_floating_point():
                if value.device.type != "cpu" or value.dtype != torch.float32:
                    raise ValueError("reference model requires CPU float32")
                ensure_finite(value, name)
        expected = torch.ones(self.centers.shape[:2])
        if not torch.allclose(self.centers.norm(dim=-1), expected, atol=2e-6, rtol=0):
            raise ValueError("centers must be unit vectors")
        if self.centers_reference_initialized.any():
            raise ValueError("formal center initialization is not implemented by this debug reference")

    def forward(self, image, *, diagnostics=False, backend="sparse", fixed_routes: Optional[tuple] = None):
        """fixed_routes/dense are explicit diagnostics; normal forwards rebuild per stage."""
        self.validate_state()
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[0], *image.shape[2:]) < 1:
            raise ValueError("expected nonempty NCHW RGB input")
        if image.dtype != torch.float32 or image.device.type != "cpu" or torch.is_autocast_enabled("cpu"):
            raise ValueError("reference input must be CPU float32 without autocast")
        ensure_finite(image, "input")
        if image.min() < 0 or image.max() > 1:
            raise ValueError("reference input must be RGB [0,1]")
        if fixed_routes is not None and (not diagnostics or len(fixed_routes) != len(self.stages)):
            raise ValueError("fixed routes require diagnostic mode and one routing per stage")
        if backend != "sparse" and not diagnostics:
            raise ValueError("dense oracle requires diagnostic mode")
        shallow = self.shallow(image)
        ensure_finite(shallow, "shallow features")
        feature = shallow
        routes, metrics = [], []
        for s, stage in enumerate(self.stages):
            if fixed_routes is None:
                entry = rms(feature.flatten(2).transpose(1, 2), self.config.rms_epsilon)
                routing = build_routing(entry, entry, self.centers[s].detach().clone(), self.config)
            else:
                routing = fixed_routes[s]
            routes.append(routing)
            for l, layer in enumerate(stage):
                feature, stats = layer(feature, routing, backend=backend, diagnostics=diagnostics)
                if stats is not None:
                    metrics.append(dict(stage=s, layer=l, **stats))
        fused = shallow + self.fusion(feature)
        ensure_finite(fused, "fused features")
        result = F.pixel_shuffle(self.head(fused), self.config.scale)
        ensure_finite(result, "model output")
        return (result, {"routes": tuple(routes), "layers": metrics}) if diagnostics else result

    def save_checkpoint(self, path):
        self.validate_state()
        torch.save({"format": "r1-reference-checkpoint-1", "config": self.config.to_dict(),
                    "center_status": self.config.center_status, "training_completed": False,
                    "state_dict": self.state_dict(), "initialization_rng": self.initialization_rng,
                    "torch_version": str(torch.__version__)}, path)

    @classmethod
    def load_checkpoint(cls, path, *, allow_debug_centers=False):
        data = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"format", "config", "center_status", "training_completed", "state_dict", "initialization_rng", "torch_version"}
        if set(data) != expected or data["format"] != "r1-reference-checkpoint-1":
            raise ValueError("incomplete or unsupported reference checkpoint")
        config = R1Config.from_dict(data["config"])
        if data["center_status"] != config.center_status or data["training_completed"] is not False:
            raise ValueError("reference checkpoint must be explicitly untrained/debug-only")
        model = cls(config, allow_debug_centers=allow_debug_centers)
        model.load_state_dict(data["state_dict"], strict=True)
        if set(data["initialization_rng"]) != set(model.initialization_rng):
            raise ValueError("incomplete initialization RNG states")
        for state in data["initialization_rng"].values():
            torch.Generator(device="cpu").set_state(state)
        model.initialization_rng = data["initialization_rng"]
        model.validate_state()
        return model
