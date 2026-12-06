#!/usr/bin/env python3
"""Check the V1 document's finite rule examples; no model or experiment is run.

Run from any directory: python3 thesis/plan/checks/verify_method_v1.py
Example epsilon/tau/beta values below are verification inputs, not model defaults.
"""

import math
import random
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm(x):
    return math.sqrt(dot(x, x))


def unit(x):
    length = norm(x)
    assert length > 0 and math.isfinite(length)
    return tuple(v / length for v in x)


def route_direction(g, u, tau):
    if not all(math.isfinite(x) for v in (g, u) for x in v):
        raise ValueError("non-finite features are not directionless tokens")
    if norm(g) > tau:
        return unit(g)
    if norm(u) > tau:
        return unit(u)
    return None


def organize(g_vectors, u_vectors, centers, tau):
    groups = [[] for _ in centers]
    directions = {}
    for token_id, (g, u) in enumerate(zip(g_vectors, u_vectors)):
        direction = route_direction(g, u, tau)
        directions[token_id] = direction
        if direction is None:
            p = token_id % len(centers)
            key = (1, 0.0, token_id)
        else:
            scores = [dot(direction, center) for center in centers]
            p = min(range(len(centers)), key=lambda j: (-scores[j], j))
            key = (0, -scores[p], token_id)
        groups[p].append((key, token_id))
    return [[i for _, i in sorted(group)] for group in groups], directions


def initial_candidates(groups, block_size, halo):
    result = {}
    for group in groups:
        for a in range(0, len(group), block_size):
            e = min(a + block_size, len(group))
            keys = group[max(0, a - halo):min(len(group), e + halo)]
            for q in group[a:e]:
                assert q not in result
                result[q] = keys.copy()
    return result


def capacity(initial_m, layer, minimum, rho):
    if rho is None:
        return initial_m
    return min(initial_m, max(minimum, math.ceil(initial_m * rho**layer)))


def shrink(identities, head_weights, keep, stage_rank):
    assert 1 <= keep <= len(identities)
    assert all(len(weights) == len(identities) for weights in head_weights)
    means = [sum(head[j] for head in head_weights) / len(head_weights)
             for j in range(len(identities))]
    chosen = sorted(range(len(identities)), key=lambda j: (-means[j], identities[j]))[:keep]
    # Selection tie uses original identity; storage uses fixed stage order.
    return sorted((identities[j] for j in chosen), key=stage_rank.__getitem__)


def update_center(center, directions, beta, tau):
    if not directions:
        return center
    mean = tuple(sum(v[c] for v in directions) / len(directions)
                 for c in range(len(center)))
    combined = tuple(beta * c + (1 - beta) * m for c, m in zip(center, mean))
    if norm(mean) <= tau or norm(combined) <= tau:
        return center
    return unit(combined)


def check_candidates():
    rng = random.Random(17)
    cases = 0
    for n in range(1, 66):
        for centers in (1, 3, 16):
            groups = [[] for _ in range(centers)]
            for i in range(n):
                groups[rng.randrange(centers)].append(i)
            for group in groups:
                rng.shuffle(group)
            membership = {i: p for p, group in enumerate(groups) for i in group}
            for block in (1, 4, 32):
                for halo in (0, 1, 8):
                    candidates = initial_candidates(groups, block, halo)
                    assert set(candidates) == set(range(n))
                    total = 0
                    for q, keys in candidates.items():
                        assert q in keys and len(keys) == len(set(keys))
                        assert 1 <= len(keys) <= block + 2 * halo
                        assert all(membership[q] == membership[j] for j in keys)
                        total += len(keys)
                    assert total <= n * (block + 2 * halo)
                    reversed_groups = [group[::-1] for group in groups]
                    alternate = initial_candidates(reversed_groups, block, halo)
                    assert total == sum(map(len, alternate.values()))
                    cases += 1
    print(f"PASS candidate rules: {cases} group/block/halo cases, unique queries, no cross-center or duplicate keys")


def check_layers():
    cases = 0
    for initial_m in range(1, 66):
        for minimum in (1, 12, 80):
            for rho in (None, 0.5, 0.75):
                for layers in (1, 4, 6):
                    values = [capacity(initial_m, l, minimum, rho) for l in range(layers)]
                    assert values[0] == initial_m
                    assert all(1 <= b <= a <= initial_m for a, b in zip(values, values[1:]))
                    if initial_m <= minimum or rho is None:
                        assert values == [initial_m] * layers
                    selections = [l for l in range(layers - 1) if values[l + 1] < values[l]]
                    assert all(l < layers - 1 for l in selections)
                    cases += 1
    assert [capacity(48, l, 12, 0.75) for l in range(4)] == [48, 36, 27, 21]
    assert [capacity(48, l, 12, 0.5) for l in range(4)] == [48, 24, 12, 12]
    ids = [7, 2, 5]
    rank = {i: j for j, i in enumerate(ids)}
    # Binary-exact fractions create a true floating-point tie.
    heads = [[0.25, 0.5, 0.25], [0.75, 0.0, 0.25]]
    snapshot = (ids.copy(), [head.copy() for head in heads])
    selected = shrink(ids, heads, 2, rank)
    assert selected == [7, 2]  # Means .5/.25/.25: tie chooses original id=2.
    assert (ids, heads) == snapshot  # Next-layer selection cannot truncate current aggregation.
    current_v = {7: 10.0, 2: 20.0, 5: 30.0}
    next_v = {j: v + 100 for j, v in current_v.items()}
    current_aggregate = sum(w * current_v[j] for w, j in zip(heads[0], ids))
    assert math.isclose(current_aggregate, 20.0)
    assert [next_v[j] for j in selected] == [110.0, 120.0]
    print(f"PASS layer rules: {cases} schedules; next identities vs unchanged current aggregation; fresh-value example")


def check_direction_state():
    # These numerical constants are test fixtures only.
    tau = 1e-8
    centers = [(1.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    g = [(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-1.0, 0.0)]
    u = [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (-1.0, 0.0)]
    original_g = g.copy()
    groups, directions = organize(g, u, centers, tau)
    assert groups == [[0], [], [1, 3, 2]]
    assert directions[1] == (0.0, 1.0) and directions[2] is None
    assert g == original_g and g[1] == (0.0, 0.0)  # Routing fallback does not rewrite Q/K source G.
    try:
        route_direction((float("nan"), 0.0), (1.0, 0.0), tau)
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite source silently accepted")
    c = (1.0, 0.0)
    assert update_center(c, [], 0.5, tau) == c
    assert update_center(c, [(1.0, 0.0), (-1.0, 0.0)], 0.5, tau) == c
    assert update_center(c, [(-1.0, 0.0)], 0.5, tau) == c
    result = update_center(c, [(0.0, 1.0)], 0.5, tau)
    assert math.isclose(norm(result), 1.0) and result != c
    # Distinct observations with equal directions must retain their multiplicity.
    observed = update_center(c, [(0.0, 1.0), (0.0, 1.0), (1.0, 0.0)], 0.0, tau)
    incorrectly_deduplicated = update_center(c, [(0.0, 1.0), (1.0, 0.0)], 0.0, tau)
    assert observed != incorrectly_deduplicated
    assert all(math.isclose(a, b) for a, b in zip(observed, unit((1.0, 2.0))))
    # A singleton candidate carries V but softmax is identically 1.
    for logit in (-100.0, 0.0, 100.0):
        assert math.exp(logit - logit) / math.exp(logit - logit) == 1.0
    print("PASS routing/state: ties, fallback, NaN rejection, EMA guards, observation multiplicity, singleton weights")


def check_geometry_budget():
    for h, w in ((1, 1), (5, 7), (8, 12), (127, 129)):
        for r in (2, 4):
            hp, wp = r * math.ceil(h / r), r * math.ceil(w / r)
            assert hp >= h and wp >= w and hp % r == wp % r == 0
            for i in range(h):
                u = (i + 0.5) * (hp // r) / hp - 0.5
                assert math.isclose(u, (i + 0.5) / r - 0.5, abs_tol=1e-12)
            for scale in (2, 3, 4):
                assert h * w * 3 * scale**2 == (scale * h) * (scale * w) * 3
    n, d, m, depth, p, scale = 128**2, 48, 96, 12, 16, 4
    fixed = depth * (4*d*d + 2*d*m + 9*d) + 27*d + 9*d*d + 27*scale*scale*d
    assert fixed == 269136
    totals = [n * (fixed + stages*p*d + 2*d*stages*sum(seq))
              for stages, seq in [(12, [48]), (3, [48]*4), (3, [48, 36, 27, 21]), (3, [48, 24, 12, 12])]]
    assert totals == [5466488832, 5353242624, 5070127104, 4900257792]
    assert 3 * (2*d*24 + 9*24) + depth == 7572
    assert math.isclose((totals[1] - totals[3]) / totals[1], 192/2269)
    print("PASS geometry/budget: padded-grid coordinates, SR elements, parsed main-term identities (not speed evidence)")


def check_docs():
    files = [ROOT / "方法方案V1.md", ROOT / "review/方法方案V1逻辑审查.md",
             ROOT / "task-packets/method-v1.md"]
    links = 0
    for path in files:
        text = path.read_text()
        assert text.count(r"\[") == text.count(r"\]"), path
        assert text.count("```") % 2 == 0, path
        for dest in re.findall(r"\]\(([^)]+)\)", text):
            if "://" in dest or dest.startswith("#"):
                continue
            assert (path.parent / dest.split("#")[0]).exists(), (path, dest)
            links += 1
    checklist = (ROOT / "毕业论文计划清单.md").read_text()
    for i in range(1, 9):
        assert re.search(r"- \[ \] H0" + str(i) + r"\b", checklist)
    print(f"PASS artifacts: {len(files)} documents, {links} links, math/code fences, H01-H08 unchanged")


if __name__ == "__main__":
    check_candidates()
    check_layers()
    check_direction_state()
    check_geometry_budget()
    check_docs()
    print("PASS V1 rule checks. No model, training, metric implementation, or performance validation was executed.")
