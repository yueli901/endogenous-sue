"""Path-based logit SUE with a k-shortest-path choice set: the field's other practice model.

A choice set of the k shortest simple paths per demanded pair, generated once at free-flow cost under the
destination rule, and Fisk's path-logit equilibrium on that set. The set is a restriction of the same
kind as the efficient subnetwork (paths it never generated carry no flow), so the model is a comparator.

The same module runs the arm whose route set responds to congestion, by column generation
(:func:`solve_pathbased_cg`): from each pair's free-flow shortest path, each round solves the logit
equilibrium on the set and adds each pair's shortest path at the round's cost when it is new, until a
round adds none.

Generation uses Yen's algorithm as networkx implements it, on a simple directed graph. Where the data
carry parallel links between one pair of nodes the cheapest at free flow represents the pair and the
others are reported as dropped, because the k-shortest-paths routine works on node sequences.

The equilibrium is solved as a fixed point of the logit loading on the set, by the reference solver the
full graph uses (`comparator.solve_fixed_point`), and where that stops short of the gap from the given
start it is reached from the same model at a lower sharpness. The own gap of the returned flow, the
Beckmann divergence between it and its own reloading, is the accuracy measure shared with every other
arm of the consistency comparison.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix

from endogenous_sue.config import (
    COST_MINIMAL_TOLERANCE,
    PATHBASED_CG_MAX_ROUNDS,
    PATHBASED_CONTINUATION_HALVINGS,
    PATHBASED_K,
    PATHBASED_MAX_ITERATIONS,
    PATHBASED_RELATIVE_GAP,
    PATHBASED_STEP,
)
from endogenous_sue.costs import bpr_integral
from endogenous_sue.network import NetworkArrays, Topology
from endogenous_sue.shortestpath import potentials
from reproduction.exhibits.comparator import destination_rule

__all__ = ["PathSet", "generate_paths", "load_paths", "save_paths", "cached_paths",
           "solve_pathbased", "beckmann_divergence", "network_digest", "demanded_pairs",
           "shortest_path_set", "solve_pathbased_cg"]


@dataclass(frozen=True)
class PathSet:
    """A choice set: paths stored as concatenated link indices with offsets, grouped by pair."""

    k: int
    pairs: np.ndarray        # (n_pairs, 2): origin zone, destination zone
    demand: np.ndarray       # (n_pairs,)
    path_pair: np.ndarray    # (n_paths,): index into pairs
    offsets: np.ndarray      # (n_paths + 1,): slices into links
    links: np.ndarray        # concatenated link indices
    dropped_parallel: int    # links not representable because a cheaper parallel link exists
    generation_seconds: float

    @property
    def n_paths(self) -> int:
        return int(self.path_pair.shape[0])

    def incidence(self, n_links: int) -> csr_matrix:
        """Sparse (n_paths x n_links) path-link incidence."""
        rows = np.repeat(np.arange(self.n_paths), np.diff(self.offsets))
        data = np.ones(self.links.shape[0])
        return csr_matrix((data, (rows, self.links)), shape=(self.n_paths, n_links))

    def paths_per_pair(self) -> np.ndarray:
        return np.bincount(self.path_pair, minlength=self.pairs.shape[0])


def _simple_graph(arrays: NetworkArrays, cost: np.ndarray, keep: np.ndarray):
    """A simple digraph over the kept links, the cheapest link representing each node pair."""
    graph = nx.DiGraph()
    representative: dict = {}
    dropped = 0
    for e in np.flatnonzero(keep):
        pair = (int(arrays.tail[e]), int(arrays.head[e]))
        if pair in representative:
            dropped += 1
            if cost[e] < cost[representative[pair]]:
                representative[pair] = int(e)
                graph[pair[0]][pair[1]]["weight"] = float(cost[e])
            continue
        representative[pair] = int(e)
        graph.add_edge(pair[0], pair[1], weight=float(cost[e]))
    return graph, representative, dropped


def generate_paths(arrays: NetworkArrays, topo: Topology, od: np.ndarray, k: int = PATHBASED_K,
                   cost: np.ndarray | None = None) -> PathSet:
    """The k shortest simple paths per demanded pair at ``cost`` (free flow by default).

    Under the destination rule a path toward ``d`` may not enter a centroid other than ``d``. The base
    graph therefore omits every link into a centroid where transit is blocked, and the links into the
    current destination are added for its pairs and removed afterwards. Where transit is permitted the
    base graph is the whole network.
    """
    started = time.perf_counter()
    cost = arrays.fft if cost is None else np.asarray(cost, dtype=float)
    rule = destination_rule(topo)
    base_keep = ~rule.blocked
    graph, representative, dropped = _simple_graph(arrays, cost, base_keep)
    pairs, demand, path_pair, offsets, links = [], [], [], [0], []
    for d in range(arrays.n_zones):
        origins = np.flatnonzero(od[:, d] > 0.0)
        if origins.size == 0:
            continue
        added = []
        for e in np.flatnonzero(rule.blocked & (arrays.head == d)):
            pair = (int(arrays.tail[e]), int(arrays.head[e]))
            if pair not in representative or not graph.has_edge(*pair):
                graph.add_edge(pair[0], pair[1], weight=float(cost[e]))
                representative.setdefault(pair, int(e))
                added.append(pair)
        for o in origins:
            index = len(pairs)
            pairs.append((int(o), int(d)))
            demand.append(float(od[o, d]))
            try:
                found = list(islice(nx.shortest_simple_paths(graph, int(o), int(d), weight="weight"),
                                    k))
            except nx.NetworkXNoPath:
                found = []
            for nodes in found:
                path_links = [representative[(nodes[i], nodes[i + 1])] for i in range(len(nodes) - 1)]
                path_pair.append(index)
                links.extend(path_links)
                offsets.append(len(links))
        for pair in added:
            graph.remove_edge(*pair)
            representative.pop(pair, None)
    return PathSet(k=int(k), pairs=np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
                   demand=np.asarray(demand, dtype=float),
                   path_pair=np.asarray(path_pair, dtype=np.int64),
                   offsets=np.asarray(offsets, dtype=np.int64),
                   links=np.asarray(links, dtype=np.int64), dropped_parallel=dropped,
                   generation_seconds=time.perf_counter() - started)


def save_paths(paths: PathSet, path: Path, network_digest: str) -> None:
    """Written beside the target and renamed into place, so a concurrent task never reads half a file."""
    import os
    path = Path(path)
    partial = path.parent / f".{path.stem}.{os.getpid()}.partial.npz"
    np.savez_compressed(partial, k=paths.k, pairs=paths.pairs, demand=paths.demand,
                        path_pair=paths.path_pair, offsets=paths.offsets, links=paths.links,
                        dropped_parallel=paths.dropped_parallel,
                        generation_seconds=paths.generation_seconds,
                        network_digest=np.array(network_digest))
    os.replace(partial, path)


def load_paths(path: Path, network_digest: str, k: int) -> PathSet | None:
    """A cached set, or ``None`` when absent or generated for different data or a different k."""
    if not Path(path).is_file():
        return None
    with np.load(path) as stored:
        if str(stored["network_digest"]) != network_digest or int(stored["k"]) != int(k):
            return None
        return PathSet(k=int(stored["k"]), pairs=stored["pairs"], demand=stored["demand"],
                       path_pair=stored["path_pair"], offsets=stored["offsets"],
                       links=stored["links"], dropped_parallel=int(stored["dropped_parallel"]),
                       generation_seconds=float(stored["generation_seconds"]))


def network_digest(net: dict, od: np.ndarray) -> str:
    """A digest of the arrays a path set depends on, so a cached set is tied to its data."""
    h = hashlib.sha256()
    for key in ("tail", "head", "fft", "capacity", "b", "power"):
        h.update(np.ascontiguousarray(net[key]).tobytes())
    h.update(np.ascontiguousarray(od).tobytes())
    return h.hexdigest()[:16]


def cached_paths(net: dict, od: np.ndarray, arrays: NetworkArrays, topo: Topology, network: str,
                 root, k: int = PATHBASED_K) -> PathSet:
    """The network's path set, generated once at free-flow cost and kept at ``<root>/paths/``."""
    directory = Path(root) / "paths"
    path = directory / f"{network}_k{k}.npz"
    digest = network_digest(net, od)
    found = load_paths(path, digest, k)
    if found is not None:
        return found
    paths = generate_paths(arrays, topo, od, k=k)
    directory.mkdir(parents=True, exist_ok=True)
    save_paths(paths, path, digest)
    return paths


def beckmann_divergence(arrays: NetworkArrays, x: np.ndarray, w: np.ndarray) -> float:
    """``sum_e integral from x_e to w_e of (t_e(z) - t_e(x_e)) dz``, the own gap of ``x`` against ``w``."""
    cost = arrays.cost(x)
    return float(np.sum(bpr_integral(w, arrays.fft, arrays.cap, arrays.b, arrays.power)
                        - bpr_integral(x, arrays.fft, arrays.cap, arrays.b, arrays.power)
                        - cost * (w - x)))


def _logit_loading(paths: PathSet, incidence: csr_matrix, cost: np.ndarray, mu: float):
    """Path flows of the logit model on the fixed set at ``cost``, and the link flow they induce."""
    path_cost = incidence @ cost
    n_pairs = paths.pairs.shape[0]
    shift = np.full(n_pairs, np.inf)
    np.minimum.at(shift, paths.path_pair, path_cost)
    weight = np.exp(-mu * (path_cost - shift[paths.path_pair]))
    total = np.bincount(paths.path_pair, weights=weight, minlength=n_pairs)
    h = paths.demand[paths.path_pair] * weight / total[paths.path_pair]
    return h, incidence.T @ h


def _path_surplus(paths: PathSet, incidence: csr_matrix, cost: np.ndarray, mu: float) -> float:
    """``sum over pairs of q (1/mu) ln sum over the pair's paths of exp(-mu C_p)``."""
    path_cost = incidence @ cost
    n_pairs = paths.pairs.shape[0]
    shift = np.full(n_pairs, np.inf)
    np.minimum.at(shift, paths.path_pair, path_cost)
    weight = np.exp(-mu * (path_cost - shift[paths.path_pair]))
    total = np.bincount(paths.path_pair, weights=weight, minlength=n_pairs)
    present = total > 0.0
    return float(np.dot(paths.demand[present], np.log(total[present]) - mu * shift[present])) / mu


def _continued(solve_at, mu: float, x0: np.ndarray, direct: dict,
               halvings: int = PATHBASED_CONTINUATION_HALVINGS) -> dict:
    """Reach a sharpness the direct solve stopped short at, from the same model at a lower one.

    The logit map steepens with the sharpness, and from a start that is far in cost terms the
    accelerated iteration and the Newton stage can both stall outside the basin they need. The
    equilibrium of the same model at half the sharpness is a start inside it. The sharpness is halved
    until a solve from the given start converges, then doubled back up, each solve started at the one
    below. The equilibrium sought at ``mu`` and its tolerance are unchanged: the program is strictly
    convex, so every start that reaches the tolerance reaches the same point. The direct result is
    returned where the ladder does no better.
    """
    for level in range(1, halvings + 1):
        lower = solve_at(mu / 2.0 ** level, x0)
        if lower["status"] == "converged":
            break
    else:
        return direct
    climbed = lower
    for step in range(level - 1, -1, -1):
        if not np.all(np.isfinite(climbed["x"])):
            return direct
        climbed = solve_at(mu / 2.0 ** step, climbed["x"])
    if climbed["status"] != "converged" and not climbed["gap"] < direct["gap"]:
        return direct
    return dict(climbed, stage=f"{climbed['stage']} from 1/{2 ** level} of the sharpness")


def solve_pathbased(arrays: NetworkArrays, od: np.ndarray, mu: float, paths: PathSet,
                    relative_gap: float = PATHBASED_RELATIVE_GAP,
                    max_iterations: int = PATHBASED_MAX_ITERATIONS, step: float = PATHBASED_STEP,
                    x0: np.ndarray | None = None) -> dict:
    """Fisk's path-logit equilibrium on the fixed set, by its cost-space dual program.

    The program is the cost-space program of the full graph with the path log-sum-exp as the surplus;
    its gradient is ``t^{-1}(c)`` minus the logit loading on the set, so its minimiser is the equilibrium
    cost. Returns the link flow, the path flows, the per-destination link
    flows (for the entropy gap), the own gap of the returned flow, a status judged by the relative flow
    residual at the returned point, the iteration count, the final relative residual and the wall
    time. The fixed point is found by ``comparator.solve_fixed_point``, and by :func:`_continued`
    where that stops short from the given start. The wall time covers both. ``step`` is kept for
    the signature.
    """
    from reproduction.exhibits.comparator import solve_fixed_point
    started = time.perf_counter()
    incidence = paths.incidence(arrays.n_links)
    variable = (arrays.b > 0.0) & (arrays.fft > 0.0)

    def solve_at(sharpness, start):
        def loading(cost):
            _, y = _logit_loading(paths, incidence, cost, sharpness)
            return y, _path_surplus(paths, incidence, cost, sharpness)
        return solve_fixed_point(arrays, loading, variable, start, relative_gap,
                                 polish_iterations=max_iterations)

    if x0 is None:
        _, x0 = _logit_loading(paths, incidence, arrays.fft, mu)
    solved = solve_at(mu, x0)
    if solved["status"] != "converged":
        solved = _continued(solve_at, mu, x0, solved)
    x = solved["x"]
    h, y = _logit_loading(paths, incidence, arrays.cost(x), mu)
    destinations = paths.pairs[paths.path_pair, 1]
    by_destination = np.zeros((arrays.n_zones, arrays.n_links))
    for d in np.unique(destinations):
        mask = destinations == d
        by_destination[d] = incidence[np.flatnonzero(mask)].T @ h[mask]
    return dict(x=x, h=h, by_destination=by_destination,
                own_gap=beckmann_divergence(arrays, x, y), status=solved["status"],
                stage=solved["stage"], iterations=solved["iterations"], gap=solved["gap"],
                seconds=time.perf_counter() - started)


def demanded_pairs(od: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The demanded origin-destination pairs and their demand, destination by destination."""
    pairs, demand = [], []
    for d in range(od.shape[1]):
        for o in np.flatnonzero(od[:, d] > 0.0):
            pairs.append((int(o), int(d)))
            demand.append(float(od[o, d]))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), np.asarray(demand, dtype=float)


def _successors(arrays: NetworkArrays, column: np.ndarray, cost: np.ndarray,
                allowed: np.ndarray) -> np.ndarray:
    """For each node, one link that starts a shortest path to the destination, or -1.

    Among the links on a shortest path from a node (zero slack against the potentials, to the tolerance
    the deterministic anchor uses), the one of smallest slack, the lowest index breaking a tie, so that
    the path a round adds does not depend on the order of the data.
    """
    tail, head = arrays.tail, arrays.head
    at_tail, at_head = column[tail], column[head]
    finite = allowed & np.isfinite(at_tail) & np.isfinite(at_head)
    slack = np.full(arrays.n_links, np.inf)
    np.subtract(at_tail, cost + at_head, out=slack, where=finite)
    tight = finite & (np.abs(slack) <= COST_MINIMAL_TOLERANCE * np.maximum(1.0, np.abs(at_tail)))
    links = np.flatnonzero(tight)
    links = links[np.lexsort((links, np.abs(slack[links]), tail[links]))]
    first = np.ones(links.size, dtype=bool)
    first[1:] = tail[links][1:] != tail[links][:-1]
    successor = np.full(arrays.n_nodes, -1, dtype=np.int64)
    successor[tail[links[first]]] = links[first]
    return successor


def _follow(successor: np.ndarray, head: np.ndarray, origin: int, d: int) -> np.ndarray | None:
    """The links from ``origin`` to ``d`` along the successor links, or ``None`` if they never reach it."""
    path, node = [], origin
    for _ in range(successor.shape[0]):
        if node == d:
            return np.asarray(path, dtype=np.int64)
        e = successor[node]
        if e < 0:
            return None
        path.append(int(e))
        node = int(head[e])
    return None


def shortest_path_set(arrays: NetworkArrays, topo: Topology, cost: np.ndarray,
                      pairs: np.ndarray) -> list:
    """One shortest path per pair at ``cost`` under the destination rule, as arrays of link indices."""
    potential = potentials(topo, np.asarray(cost, dtype=float))
    rule = destination_rule(topo)
    found = [None] * pairs.shape[0]
    for d in np.unique(pairs[:, 1]):
        successor = _successors(arrays, potential[:, d], cost, rule.allowed(int(d)))
        for index in np.flatnonzero(pairs[:, 1] == d):
            found[index] = _follow(successor, arrays.head, int(pairs[index, 0]), int(d))
    return found


def _path_set(pairs: np.ndarray, demand: np.ndarray, routes: list) -> PathSet:
    """A path set from the routes of each pair, in the order they were found."""
    path_pair, offsets, links = [], [0], []
    for index, found in enumerate(routes):
        for route in found:
            path_pair.append(index)
            links.extend(route)
            offsets.append(len(links))
    return PathSet(k=0, pairs=pairs, demand=demand, path_pair=np.asarray(path_pair, dtype=np.int64),
                   offsets=np.asarray(offsets, dtype=np.int64), links=np.asarray(links, dtype=np.int64),
                   dropped_parallel=0, generation_seconds=0.0)


def solve_pathbased_cg(arrays: NetworkArrays, topo: Topology, od: np.ndarray, mu: float,
                       max_rounds: int = PATHBASED_CG_MAX_ROUNDS,
                       relative_gap: float = PATHBASED_RELATIVE_GAP, progress=None) -> dict:
    """Path-based logit whose route set grows by column generation, to the fixed-set arm's tolerance.

    The set starts with each demanded pair's free-flow shortest path under the destination rule. Each
    round solves the logit equilibrium on the set with :func:`solve_pathbased`, started at the previous
    round's flow, and adds each pair's shortest path at the round's cost when the set does not hold it.
    The arm stops at the first round that adds no path, the column-generation fixed point, where the set
    holds a shortest path of every pair at the equilibrium cost. At the round limit it stops short, and
    its status says so. No path is removed. Returns what :func:`solve_pathbased` returns for the last
    round, the round count and history, the size of the set and the total wall time.
    """
    started = time.perf_counter()
    pairs, demand = demanded_pairs(od)
    first = shortest_path_set(arrays, topo, arrays.fft, pairs)
    if any(route is None for route in first):
        raise RuntimeError("a demanded pair has no route under the destination rule")
    routes = [[tuple(route)] for route in first]
    held = [{tuple(route)} for route in first]
    history, x, stopped_on = [], None, "round limit"
    for count in range(1, max_rounds + 1):
        paths = _path_set(pairs, demand, routes)
        solved = solve_pathbased(arrays, od, mu, paths, relative_gap=relative_gap, x0=x)
        x = solved["x"]
        added = 0
        for index, route in enumerate(shortest_path_set(arrays, topo, arrays.cost(x), pairs)):
            if route is None:
                continue
            key = tuple(route)
            if key not in held[index]:
                held[index].add(key)
                routes[index].append(key)
                added += 1
        history.append(dict(round=count, paths=paths.n_paths, added=added, status=solved["status"],
                            gap=solved["gap"], seconds=solved["seconds"]))
        if progress is not None:
            progress(f"column generation round {count}: {paths.n_paths} paths, {added} added, "
                     f"solve {solved['status']} at relative gap {solved['gap']:.2e}")
        if added == 0:
            stopped_on = "no new path"
            break
    per_pair = paths.paths_per_pair()
    status = solved["status"] if stopped_on == "no new path" else "limit"
    return dict(solved, status=status, rounds=len(history), stopped_on=stopped_on,
                n_paths=paths.n_paths, paths_per_pair_mean=float(per_pair.mean()),
                paths_per_pair_max=int(per_pair.max()), history=history,
                seconds=time.perf_counter() - started)
