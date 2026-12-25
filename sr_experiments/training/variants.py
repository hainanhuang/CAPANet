"""Training-only experiment adapters; the original CPU references stay intact."""
from dataclasses import dataclass, fields
from pathlib import Path
import sys

import torch

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "implementation"
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))

from r1_reference import ensure_finite, rms
import device_ops
from r1_progressive import R1ProgressiveConfig, R1ProgressiveReference, target_candidate_count, _validate_candidates


@dataclass(frozen=True)
class R1FixedRankingConfig(R1ProgressiveConfig):
    method_version: str = "V1-R1-fixed-first-ranking-1"

    def __post_init__(self):
        values = {field.name: getattr(self, field.name) for field in fields(R1ProgressiveConfig)}
        values["method_version"] = "V1-R1-progressive-reference-1"
        R1ProgressiveConfig(**values)
        if self.method_version != "V1-R1-fixed-first-ranking-1":
            raise ValueError("unsupported fixed-ranking version")
        if self.variant not in ("R1-B", "R1-C"):
            raise ValueError("fixed-first-ranking requires a contracting R1-B/C base")


@torch.no_grad()
def rank_first_candidates(candidates, attention):
    """Rank initial candidate columns once: head mean, then original token ID."""
    if candidates.dtype != torch.long or attention.ndim != 4 or attention.shape[:3] != candidates.shape:
        raise ValueError("incompatible first-ranking candidate/attention shapes")
    ensure_finite(attention, "first-ranking attention")
    ranked = torch.full_like(candidates, -1)
    scores = attention.detach().mean(-1)
    for b in range(candidates.shape[0]):
        for q in range(candidates.shape[1]):
            columns = (candidates[b, q] >= 0).nonzero().flatten().tolist()
            if not columns or len({int(candidates[b, q, j]) for j in columns}) != len(columns):
                raise ValueError("first-ranking candidates must be nonempty and unique")
            order = sorted(columns, key=lambda j: (-float(scores[b, q, j]), int(candidates[b, q, j])))
            ranked[b, q, :len(order)] = torch.tensor(order, dtype=torch.long, device=candidates.device)
    return ranked


@torch.no_grad()
def first_ranked_prefix(initial_candidates, ranked_columns, target_lengths):
    """Take a ranking prefix, then restore the original stage storage order."""
    if (ranked_columns.shape != initial_candidates.shape or ranked_columns.dtype != torch.long
            or target_lengths.shape != initial_candidates.shape[:2] or target_lengths.dtype != torch.long):
        raise ValueError("incompatible fixed-ranking prefix shapes")
    lengths = (initial_candidates >= 0).sum(-1)
    if not ((target_lengths >= 1) & (target_lengths <= lengths)).all():
        raise ValueError("fixed-ranking prefix must be nonempty and within initial candidates")
    if torch.equal(target_lengths, lengths):
        return initial_candidates
    result = torch.full((*initial_candidates.shape[:2], int(target_lengths.max())), -1,
                        dtype=torch.long, device=initial_candidates.device)
    for b in range(initial_candidates.shape[0]):
        for q in range(initial_candidates.shape[1]):
            count = int(target_lengths[b, q])
            columns = ranked_columns[b, q, :count].tolist()
            if len(set(columns)) != count or min(columns) < 0 or max(columns) >= int(lengths[b, q]):
                raise ValueError("invalid first-ranking prefix indices")
            # Sorting columns restores stage order, never changes score ranking.
            result[b, q, :count] = initial_candidates[b, q, sorted(columns)]
    return result


class R1FixedRankingReference(R1ProgressiveReference):
    """TR26: retain first-layer rankings, recompute each layer's current weights.

    Ranking state is local to one forward and one stage. It is neither a learned
    parameter nor a persistent center state and cannot leak between inputs.
    """
    def _run_stage(self, feature, stage_index, *, diagnostics=False, backend="sparse", fixed_candidates=None):
        entry = rms(feature.flatten(2).transpose(1, 2), self.config.rms_epsilon)
        routing = self._route(entry, self.centers[stage_index].detach(), diagnostics)
        initial = current = routing.candidates
        ranked = None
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
                counts.append((current >= 0).sum(-1))
            feature, attention, stats = layer(feature, current, backend=backend, diagnostics=diagnostics)
            if diagnostics:
                records.append(dict(stage=stage_index, layer=layer_index, **stats))
                attentions.append(None if attention is None else attention.detach().clone())
            if fixed_candidates is None and layer_index+1 < len(stage):
                targets = target_candidate_count(routing.lengths, layer_index+1, self.config.rho, self.config.k_min)
                # All layers use the first layer's score order. Even if the first
                # transition keeps all slots, a later contraction uses that order.
                if layer_index == 0:
                    rank = device_ops.rank_columns if self.config.precision == "float32" else rank_first_candidates
                    ranked = rank(initial, attention)
                if (targets < (current >= 0).sum(-1)).any():
                    prefix = device_ops.ranked_prefix if self.config.precision == "float32" else first_ranked_prefix
                    current = prefix(initial, ranked, targets)
                    selections += 1
        return feature, routing, dict(layers=records, candidates=candidates_used, attention=attentions,
                                      lengths=counts, selection_calls=selections)
