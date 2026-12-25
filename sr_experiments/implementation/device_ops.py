"""FP32 device operations shared by the SR experiment family."""
import torch

from r1_reference import Routing, candidate_attention, ensure_finite


def aggregate(q, k, v, candidates, diagnostics, contraction):
    if diagnostics or torch.is_grad_enabled() or q.shape[1] <= 2048:
        return candidate_attention(q, k, v, candidates)
    # Each query still sees its full original candidate set. Contracting stages
    # need the current scores to select the next layer's keys, even in eval mode.
    outputs, weights = [], []
    for start in range(0, q.shape[1], 2048):
        part = slice(start, start + 2048)
        output, attention, _ = candidate_attention(q[:, part], k, v, candidates[:, part])
        outputs.append(output)
        if contraction:
            weights.append(attention)
    return torch.cat(outputs, dim=1), torch.cat(weights, dim=1) if weights else None, None


@torch.no_grad()
def rank_columns(candidates, attention):
    scores = attention.mean(dim=-1).masked_fill(candidates < 0, -torch.inf)
    ensure_finite(attention, "selection attention")
    by_id = candidates.argsort(dim=-1, stable=True)
    by_score = scores.gather(-1, by_id).argsort(dim=-1, descending=True, stable=True)
    return by_id.gather(-1, by_score)


@torch.no_grad()
def ranked_prefix(candidates, ranked, lengths):
    width = int(lengths.max())
    columns = ranked[..., :width]
    keep = torch.arange(width, device=candidates.device) < lengths.unsqueeze(-1)
    # Restore stage order among *each query's own* retained IDs before padding.
    ordered = columns.masked_fill(~keep, candidates.shape[-1]).sort(dim=-1).values
    return candidates.gather(-1, ordered.clamp_max(candidates.shape[-1]-1)).masked_fill(~keep, -1)


def resize_axis(feature, axis, size):
    """Separable half-pixel bilinear resize using deterministic CUDA index_select."""
    extent = feature.shape[axis]
    coordinates = (torch.arange(size, device=feature.device, dtype=feature.dtype)+0.5) * (extent/size) - 0.5
    lower = coordinates.floor()
    weight_shape = [1] * feature.ndim
    weight_shape[axis] = size
    weight = (coordinates-lower).reshape(weight_shape)
    left = feature.index_select(axis, lower.long().clamp(0, extent-1))
    right = feature.index_select(axis, (lower.long()+1).clamp(0, extent-1))
    return left + (right-left)*weight


@torch.no_grad()
def route(entry, fallback, centers, config, diagnostics):
    batch, count, _ = entry.shape
    ids = torch.arange(count, device=entry.device).expand(batch, -1)
    norms = entry.norm(dim=-1)
    ensure_finite(norms, "routing norms")
    valid = norms > config.direction_tau
    directions = entry / norms.clamp_min(config.direction_tau).unsqueeze(-1)
    directions = directions.masked_fill(~valid.unsqueeze(-1), 0)
    if fallback is not None:
        fallback_norm = fallback.norm(dim=-1)
        ensure_finite(fallback_norm, "fallback routing norms")
        use_fallback = ~valid & (fallback_norm > config.direction_tau)
        normalized = fallback / fallback_norm.clamp_min(config.direction_tau).unsqueeze(-1)
        directions = torch.where(use_fallback.unsqueeze(-1), normalized, directions)
        valid = valid | use_fallback
    scores, assignment = (directions @ centers.T).max(dim=-1)
    assignment = torch.where(valid, assignment, ids % config.num_centers)

    # Stable sorts implement (center, valid first, score descending, ID).
    score_order = scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
    center_order = assignment.gather(1, score_order).argsort(dim=1, stable=True)
    order = score_order.gather(1, center_order)
    grouped = assignment.gather(1, order).contiguous()
    labels = torch.arange(config.num_centers+1, device=entry.device).expand(batch, -1).contiguous()
    bounds = torch.searchsorted(grouped, labels)
    group_start = bounds.gather(1, assignment)
    group_stop = bounds.gather(1, assignment+1)
    position = order.argsort(dim=1)
    block_start = group_start + ((position-group_start) // config.block_size) * config.block_size
    first = torch.maximum(group_start, block_start-config.halo)
    stop = torch.minimum(group_stop, block_start+config.block_size+config.halo)
    lengths = stop-first
    columns = torch.arange(int(lengths.max()), device=entry.device)
    positions = first.unsqueeze(-1) + columns
    batch_ids = torch.arange(batch, device=entry.device)[:, None, None]
    candidates = order[batch_ids, positions.clamp_max(count-1)]
    candidates.masked_fill_(columns >= lengths.unsqueeze(-1), -1)

    groups = ()
    if diagnostics:
        boundaries = bounds.cpu().tolist()
        identities = order.cpu().tolist()
        groups = tuple(tuple(tuple(row[a:b]) for a, b in zip(edges, edges[1:]))
                       for row, edges in zip(identities, boundaries))
    return Routing(candidates, lengths, assignment, valid, directions, groups)
