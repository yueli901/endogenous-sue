"""Deterministic user equilibrium by Frank-Wolfe, the anchor every model is measured against.

The theory's thresholds are stated at the deterministic equilibrium: a strict endogenous-support
equilibrium exists above a sensitivity that depends on the smallest potential gap at the deterministic
cost (strict regime), and the free-flow support is inconsistent exactly when the deterministic flow uses
a link that support excludes (the exclusion error of the free-flow support). Both need a deterministic
equilibrium to a tight gap.

Conjugate-direction Frank-Wolfe (Mitradjieva and Lindberg, 2013) with an exact line search: the target
point is a convex combination of the all-or-nothing solution and the previous target, with the weight
that makes the new direction conjugate to the previous one under the diagonal Hessian of the Beckmann
objective. The all-or-nothing direction is a flow on the shortest-path subgraph of each destination,
obtained by the package's own loading with zero costs on that subgraph, which splits among equally short
continuations rather than tracing one path per origin. Any flow on that subgraph minimises the linearised
objective, so the direction is exact. The destination rule is the one the supports use: no transit
through a foreign centroid where the data forbid it.

Where the data permit transit and connectors are zero-cost, the shortest-path subgraph can contain a
zero-cost two-cycle through a zone. The direction then drops the links entering foreign zones, which is
the no-transit deterministic equilibrium, and the record says so.

Given a support per destination, the same solver computes the user equilibrium restricted to it: the
potentials are shortest-path costs within each destination's support, an acyclic graph, and the
direction stays inside it. The restricted equilibrium of the free-flow support is the sharp limit of the
fixed-support equilibrium there, and its relative gap at its own cost is positive exactly when no
user-equilibrium flow is feasible on that support (the proposition on the relative gap).
"""
from __future__ import annotations

import time

import numpy as np

from endogenous_sue._compat import njit
from endogenous_sue.config import (
    COST_MINIMAL_TOLERANCE,
    UE_LINE_SEARCH_STEPS,
    UE_MAX_ITERATIONS,
    UE_RELATIVE_GAP,
)
from endogenous_sue.loading import absorbing, load_destination
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import cycle_links, kahn_order
from reproduction.exhibits.comparator import destination_rule

__all__ = ["shortest_path_direction", "restricted_potentials", "solve_ue", "cached_ue"]

#: Largest weight the previous target may carry in the conjugate combination. Mitradjieva and Lindberg
#: bound it away from one so that the all-or-nothing solution always enters the direction.
CONJUGATE_CAP = 0.01


@njit(nogil=True)
def _support_distance(out_ptr, out_links, head, cost, active, order, d, n_nodes):
    """Shortest-path cost to ``d`` within an acyclic support, by one pass in reverse topological order."""
    distance = np.full(n_nodes, np.inf)
    distance[d] = 0.0
    for position in range(n_nodes - 1, -1, -1):
        node = order[position]
        if node == d:
            continue
        best = np.inf
        for index in range(out_ptr[node], out_ptr[node + 1]):
            e = out_links[index]
            if active[e]:
                candidate = cost[e] + distance[head[e]]
                if candidate < best:
                    best = candidate
        distance[node] = best
    return distance


def restricted_potentials(topo, cost: np.ndarray, support: np.ndarray, od: np.ndarray) -> np.ndarray:
    """Cost-to-destination potentials within each destination's support, shaped like ``potentials``.

    ``support`` holds one acyclic link mask per zone. A node from which the support does not reach the
    destination has potential infinity, and a destination without demand is left at infinity.
    """
    cost = np.ascontiguousarray(cost, dtype=np.float64)
    result = np.full((topo.n_nodes, topo.n_zones), np.inf)
    for d in range(topo.n_zones):
        if od[:, d].sum() <= 0.0:
            continue
        active = absorbing(topo, support[d], d)
        order = kahn_order(topo, active)
        result[:, d] = _support_distance(topo.out_ptr, topo.out_links, topo.head, cost, active, order,
                                         d, topo.n_nodes)
    return result


def shortest_path_direction(arrays: NetworkArrays, topo, od: np.ndarray, cost: np.ndarray,
                            potential: np.ndarray, support: np.ndarray | None = None):
    """Per-destination flows on the shortest-path subgraph at ``cost``, and whether transit was cut.

    With ``support``, the subgraph of each destination is taken inside its support, and ``potential``
    must then be the potentials within the supports (:func:`restricted_potentials`).
    """
    rule = destination_rule(topo)
    tail, head = arrays.tail, arrays.head
    zero_cost = np.zeros(arrays.n_links)
    direction = np.zeros((arrays.n_zones, arrays.n_links))
    cut_transit = False
    for d in range(arrays.n_zones):
        if od[:, d].sum() <= 0.0:
            continue
        column = potential[:, d]
        finite = np.isfinite(column[tail]) & np.isfinite(column[head])
        slack = np.full(arrays.n_links, np.inf)
        np.subtract(column[tail], cost + column[head], out=slack, where=finite)
        on_path = finite & (np.abs(slack) <= COST_MINIMAL_TOLERANCE * np.maximum(1.0, np.abs(column[tail])))
        if support is not None:
            on_path &= support[d]
        mask = absorbing(topo, on_path & rule.allowed(d), d)
        if cycle_links(topo, mask).size:
            mask &= ~((head < arrays.n_zones) & (head != d))
            cut_transit = True
        order = kahn_order(topo, mask)
        direction[d] = load_destination(topo, od, 1.0, zero_cost, d, mask, order)
    return direction, cut_transit


def _line_search(arrays: NetworkArrays, x: np.ndarray, step: np.ndarray, rounds: int) -> float:
    """The step minimising the Beckmann objective along ``step``, by bisection on its derivative."""
    def slope(alpha):
        return float(np.dot(arrays.cost(x + alpha * step), step))
    if slope(1.0) <= 0.0:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(rounds):
        middle = 0.5 * (low + high)
        if slope(middle) > 0.0:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)


def solve_ue(net: dict, od: np.ndarray, relative_gap: float = UE_RELATIVE_GAP,
             max_iterations: int = UE_MAX_ITERATIONS, progress=None,
             support: np.ndarray | None = None) -> dict:
    """Deterministic user equilibrium to the declared relative gap, with per-destination flows.

    Returns the link flow, the per-destination flows, the cost, the potentials at that cost, the relative
    gap reached, the iteration count, the wall time, and whether the direction ever had to cut transit.
    The gap reported is the last one measured, so a run that stops on the iteration limit says so by its
    number rather than by claiming the target.

    With ``support``, one acyclic link mask per zone, the equilibrium is restricted to the paths of the
    supports, and its gap is measured within them. The returned potentials are then the unrestricted
    ones at the returned cost, and ``unrestricted_relative_gap`` is the flow's relative gap against the
    shortest paths of the destination graphs.
    """
    arrays = NetworkArrays.from_dict(net)
    topo = arrays.topology()
    started = time.perf_counter()
    cut_ever = False

    def potential_at(cost):
        if support is None:
            return potentials(topo, cost)
        return restricted_potentials(topo, cost, support, od)

    potential = potential_at(arrays.fft)
    by_destination, cut = shortest_path_direction(arrays, topo, od, arrays.fft, potential,
                                                  support=support)
    cut_ever |= cut
    x = by_destination.sum(axis=0)
    conjugate = None
    gap = float("inf")
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        cost = arrays.cost(x)
        potential = potential_at(cost)
        target, cut = shortest_path_direction(arrays, topo, od, cost, potential, support=support)
        cut_ever |= cut
        y = target.sum(axis=0)
        total = float(np.dot(cost, x))
        gap = (total - float(np.dot(cost, y))) / max(total, 1e-30)
        if progress is not None and iterations % 200 == 0:
            progress(f"conjugate frank-wolfe iteration {iterations} relative gap {gap:.3e}")
        if gap <= relative_gap:
            break
        if conjugate is not None:
            # Conjugacy under the diagonal Hessian: the new direction (1 - a) s + a p, with s the
            # all-or-nothing step and p the previous target's step, is H-orthogonal to p when
            # a = p'Hs / p'H(s - p). Outside [0, 1 - CONJUGATE_CAP] the combination is not a descent
            # direction that improves on plain Frank-Wolfe, and the step falls back to it.
            hessian = arrays.cost_prime(x)
            previous = conjugate.sum(axis=0) - x
            step = y - x
            denominator = float(np.dot(previous, hessian * (step - previous)))
            weight = float(np.dot(previous, hessian * step)) / denominator if denominator != 0.0 else 0.0
            if not (0.0 <= weight <= 1.0 - CONJUGATE_CAP):
                weight = 0.0 if weight < 0.0 else 1.0 - CONJUGATE_CAP
            target = weight * conjugate + (1.0 - weight) * target
            y = target.sum(axis=0)
        conjugate = target
        alpha = _line_search(arrays, x, y - x, UE_LINE_SEARCH_STEPS)
        by_destination += alpha * (target - by_destination)
        x = by_destination.sum(axis=0)
    cost = arrays.cost(x)
    potential = potentials(topo, cost)
    result = dict(x=x, by_destination=by_destination, cost=cost, potential=potential,
                  relative_gap=float(gap), iterations=iterations,
                  seconds=time.perf_counter() - started, cut_transit=cut_ever,
                  converged=bool(gap <= relative_gap))
    if support is not None:
        n = topo.n_zones
        demanded = od > 0.0
        shortest = float(np.sum(od[demanded] * potential[:n, :n][demanded]))
        total = float(np.dot(cost, x))
        result["unrestricted_relative_gap"] = 1.0 - shortest / max(total, 1e-30)
    return result


def _digest(net: dict, od: np.ndarray) -> str:
    import hashlib
    h = hashlib.sha256()
    for key in ("tail", "head", "fft", "capacity", "b", "power"):
        h.update(np.ascontiguousarray(net[key]).tobytes())
    h.update(np.ascontiguousarray(od).tobytes())
    return h.hexdigest()[:16]


def cached_ue(net: dict, od: np.ndarray, network: str, root, relative_gap: float = UE_RELATIVE_GAP,
              progress=None) -> dict:
    """The deterministic equilibrium of a network, solved once and kept beside the results.

    The regime table and the consistency comparison both need it. The sidecar
    ``<root>/ue/<network>.npz`` carries the flow, the per-destination flows and a digest of the data it
    was solved on, and is reused only when the digest matches and the stored gap meets the target.
    Returns the same dictionary as :func:`solve_ue`, plus ``source``.
    """
    from pathlib import Path
    directory = Path(root) / "ue"
    path = directory / f"{network}.npz"
    digest = _digest(net, od)
    arrays = NetworkArrays.from_dict(net)
    topo = arrays.topology()
    if path.is_file():
        with np.load(path) as stored:
            if (str(stored["network_digest"]) == digest
                    and float(stored["relative_gap"]) <= relative_gap):
                x = stored["x"]
                cost = arrays.cost(x)
                return dict(x=x, by_destination=stored["by_destination"], cost=cost,
                            potential=potentials(topo, cost),
                            relative_gap=float(stored["relative_gap"]),
                            iterations=int(stored["iterations"]), seconds=float(stored["seconds"]),
                            cut_transit=bool(stored["cut_transit"]),
                            converged=bool(stored["converged"]), source=str(path.name))
    result = solve_ue(net, od, relative_gap=relative_gap, progress=progress)
    directory.mkdir(parents=True, exist_ok=True)
    # Written beside the target and renamed into place, so a concurrent task never reads half a file.
    import os
    partial = directory / f".{network}.{os.getpid()}.partial.npz"
    np.savez_compressed(partial, x=result["x"], by_destination=result["by_destination"],
                        relative_gap=result["relative_gap"], iterations=result["iterations"],
                        seconds=result["seconds"], cut_transit=result["cut_transit"],
                        converged=result["converged"], network_digest=np.array(digest))
    os.replace(partial, path)
    return dict(result, source="solved here")
