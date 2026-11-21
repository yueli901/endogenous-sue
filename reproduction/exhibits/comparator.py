"""The full-graph recursive-logit reference: the model without an efficient-support restriction.

It is defined on the cyclic graph, so its value function exists only while the spectral radius of the
exponential weight matrix stays below one.

The comparator uses the destination rule the supports use, read from the same topology. Where the data
forbid transit through a foreign centroid, the walk sums, the value function, the loading and the
spectral screen all exclude the links that enter one, except into the destination itself. The global
radius, over every link, is recorded as well, under its own name.

Walk sums, values, choice probabilities and flows are computed exactly, by one sparse LU factorisation
of ``I - W_d`` per demanded destination: the walk sums from the forward solve, the node visits of the
demand from the transposed solve of the same factorisation, because the transition matrix is a diagonal
similarity of ``W_d``. Value iteration serves as the screen's divergence diagnostic.

The equilibrium is a fixed point ``x = L(t(x))``, found by Anderson acceleration of the fixed-point map
with a safeguard, and polished where needed by L-BFGS-B on the cost-space dual program, whose gradient is
``t^{-1}(c) - L(c)``. Convergence is judged by the relative flow residual of the returned flow, after one
re-cost and reload.

Two further quantities serve the consistency comparison. The full-graph gap of a flow is the Beckmann
divergence between the flow and its own full-graph reloading, which bounds the flow's distance to the
full-graph equilibrium in the dual metric without any slope constant. The entropy gap is the
flow-weighted divergence of a restricted loading's link choices from the full-graph ones, the quantity of
the paper's certificate against the full-graph model. The tilted walk-sum constant is the prefactor of
the a priori exponential bound.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, identity
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigs, splu

from endogenous_sue.config import (
    FULL_GRAPH_OUTER,
    FULL_GRAPH_STEP,
    FULL_GRAPH_TOLERANCE,
    SCREEN_EXACT_MAX_ZONES,
    VALUE_ITERATIONS,
)
from endogenous_sue.costs import bpr_conjugate, bpr_integral, bpr_inverse
from endogenous_sue.loading import absorbing, load_destination
from endogenous_sue.network import NetworkArrays, Topology
from endogenous_sue.subnetwork import active_for_dest, kahn_order

__all__ = ["DestinationRule", "destination_rule", "spectral_radius", "screen",
           "well_posed_threshold", "value_residuals", "full_graph_loading", "exact_loading",
           "solve_msa", "solve_dual", "solve_fixed_point", "solve_full_graph", "full_graph_gap",
           "entropy_gap", "entropy_gap_flows", "flow_distances", "tilted_constant"]


@dataclass(frozen=True)
class DestinationRule:
    """Which links a walk toward a destination may use, read from the topology.

    ``blocked`` marks the links entering a centroid when the data forbid transit. Such a link is admitted
    only toward the centroid it enters, which is then the destination and absorbs. Where transit is
    permitted nothing is blocked and the full graph is the whole graph, as the supports treat it.
    """

    tail: np.ndarray
    head: np.ndarray
    n_zones: int
    no_thru: bool
    blocked: np.ndarray

    @property
    def blocked_index(self) -> np.ndarray:
        return np.flatnonzero(self.blocked)

    def allowed(self, d: int) -> np.ndarray:
        """Links a walk toward ``d`` may traverse: not into a foreign centroid, never out of ``d``."""
        keep = ~self.blocked
        keep[self.head == d] = True
        keep[self.tail == d] = False
        return keep


def destination_rule(topo: Topology) -> DestinationRule:
    blocked = np.zeros(topo.n_links, dtype=bool)
    if topo.no_thru:
        blocked[topo.head < topo.n_zones] = True
    return DestinationRule(topo.tail, topo.head, topo.n_zones, bool(topo.no_thru), blocked)


# ---------------------------------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------------------------------


def spectral_radius(tail, head, cost, mu, n_nodes, keep=None, max_iterations: int = 3000) -> float:
    """Largest eigenvalue in modulus of the exponential weight matrix over the kept links."""
    if keep is not None:
        tail, head, cost = tail[keep], head[keep], cost[keep]
    if tail.size == 0:
        return 0.0
    with np.errstate(over="ignore", under="ignore"):
        weight = np.exp(-mu * cost)
    matrix = coo_matrix((weight, (tail, head)), shape=(n_nodes, n_nodes)).tocsr()
    try:
        return float(np.abs(eigs(matrix, k=1, which="LM", return_eigenvectors=False,
                                 maxiter=max_iterations, tol=1e-6)[0]))
    except Exception:
        # Power iteration, for the matrices the sparse eigensolver declines. It converges to the same
        # quantity and is only slower.
        vector = np.random.default_rng(0).random(n_nodes)
        vector /= np.linalg.norm(vector)
        radius = 0.0
        for _ in range(2000):
            product = matrix @ vector
            norm = np.linalg.norm(product)
            if norm < 1e-300 or not np.isfinite(norm):
                return float("inf") if not np.isfinite(norm) else 0.0
            vector = product / norm
            radius = norm
        return float(radius)


def screen(arrays: NetworkArrays, topo: Topology, od: np.ndarray, cost: np.ndarray,
           mu: float) -> dict:
    """The full-graph well-posedness screen at one cost, under the destination rule.

    Three radii. ``radius_global`` is over every link and is an upper bound on the others.
    ``radius_rule`` is the one the theory is stated with: where transit is blocked
    it is the radius over the links not entering any centroid, which is the radius of every
    destination's matrix at once, because a cycle cannot pass through a centroid that nothing may enter
    and the destination absorbs. Where transit is permitted it is the largest radius over the demanded
    destinations with that destination's outgoing links removed, computed exactly up to the declared
    zone count and otherwise replaced by the global bound, which the record says. ``radius_no_transit``
    is the blocked-transit radius evaluated regardless of what the data say, as a sensitivity for
    networks whose header permits transit through zero-cost connectors, and is absent on a network whose
    nodes are all zones, where it would be the radius of an empty matrix.
    """
    rule = destination_rule(topo)
    tail, head, n_nodes, n_zones = arrays.tail, arrays.head, arrays.n_nodes, arrays.n_zones
    radius_global = spectral_radius(tail, head, cost, mu, n_nodes)
    through = head >= n_zones
    if rule.no_thru:
        radius_rule = spectral_radius(tail, head, cost, mu, n_nodes, keep=through)
        screen_rule, exact = "transit blocked", True
    else:
        demanded = [d for d in range(n_zones) if od[:, d].sum() > 0.0]
        if n_zones <= SCREEN_EXACT_MAX_ZONES:
            radius_rule = max((spectral_radius(tail, head, cost, mu, n_nodes, keep=tail != d)
                               for d in demanded), default=0.0)
            screen_rule, exact = "transit permitted, largest over destinations", True
        else:
            radius_rule = radius_global
            screen_rule, exact = "transit permitted, global bound", False
    radius_no_transit = (spectral_radius(tail, head, cost, mu, n_nodes, keep=through)
                         if n_zones < n_nodes else None)
    well_posed = bool(np.isfinite(radius_rule) and radius_rule < 1.0)
    return dict(radius_global=float(radius_global), radius_rule=float(radius_rule),
                radius_no_transit=None if radius_no_transit is None else float(radius_no_transit),
                screen_rule=screen_rule, screen_exact=exact, well_posed=well_posed)


def well_posed_threshold(arrays, topo, od, cost, high: float, low: float = 1e-3,
                         rounds: int = 30) -> float:
    """Smallest dispersion in ``(low, high]`` at which the rule radius is below one, by bisection.

    The radius is nonincreasing in the dispersion, so the set where it is below one is an interval
    ending at ``high`` when it is nonempty. Returns infinity when the screen fails at ``high`` itself.
    """
    if not screen(arrays, topo, od, cost, high)["well_posed"]:
        return float("inf")
    if screen(arrays, topo, od, cost, low)["well_posed"]:
        return float(low)
    bad, good = float(low), float(high)
    for _ in range(rounds):
        middle = 0.5 * (bad + good)
        if screen(arrays, topo, od, cost, middle)["well_posed"]:
            good = middle
        else:
            bad = middle
    return good


# ---------------------------------------------------------------------------------------------------
# Exact per-destination solves
# ---------------------------------------------------------------------------------------------------


def _cheapest_parallel(tail, head, cost) -> np.ndarray:
    """One link per ordered node pair, the cheapest, as a mask over the links.

    A shortest cost sees only that one, and a sparse matrix built from parallel links would add their
    costs together.
    """
    order = np.lexsort((cost, tail, head))
    first = np.ones(order.size, dtype=bool)
    first[1:] = (head[order][1:] != head[order][:-1]) | (tail[order][1:] != tail[order][:-1])
    mask = np.zeros(order.size, dtype=bool)
    mask[order[first]] = True
    return mask


def _cost_to(tail, head, cost, d: int, n: int) -> np.ndarray:
    """Shortest cost from every node to ``d`` over the given links, infinite where there is no path.

    The links are stored reversed, so one search out of ``d`` reaches every node that can reach it. A
    zero-cost link is stored explicitly, which the search reads as a link of cost zero and not as an
    absent one. The links must hold at most one per ordered node pair.
    """
    return dijkstra(csr_matrix((cost, (head, tail)), shape=(n, n)), directed=True, indices=d)


def _scaled_weight(cost, pi, tail, head, mu: float) -> np.ndarray:
    """``exp(-mu (c_ij + pi_j - pi_i))``: the link weight with the shortest-path weight divided out.

    With ``D = diag(exp(-mu pi))`` the matrix of these weights is ``D^-1 W D``, a similarity of the
    weight matrix ``W``. Its walk sums are the unscaled ones times ``exp(mu pi)``, and the choice
    probabilities and node visits the loading is built from are ratios in which that factor cancels, so
    the loading is the same one. What changes is the range: the reduced cost is nonnegative, so no
    weight exceeds one, and the scaled walk sum from a node is at least one, the shortest path's own
    term. Unscaled, that sum is at most of the order of ``exp(-mu pi)``, which leaves double precision
    once ``mu`` times a trip cost passes about seven hundred, and a well-posed cell then reads as
    undefined. A link at a node with no path to the destination carries no walk to it and weighs zero.
    """
    reachable = np.isfinite(pi[tail]) & np.isfinite(pi[head])
    reduced = np.zeros(cost.shape[0])
    reduced[reachable] = cost[reachable] + pi[head[reachable]] - pi[tail[reachable]]
    with np.errstate(over="ignore", under="ignore"):
        return np.where(reachable, np.exp(-mu * reduced), 0.0)


class _Destination:
    """Walk sums, choice probabilities and the demand's flow toward one destination, by sparse LU.

    The walk sum kept in ``z`` is the scaled one, ``exp(mu pi)`` times the walk sum of the model, with
    ``pi`` the shortest cost to the destination over the links the rule allows.
    """

    __slots__ = ("d", "keep", "tail", "head", "pi", "z", "choice", "flow", "surplus")

    def __init__(self, arrays, rule, cost, mu, od, d, n, identity_matrix, single):
        self.d = d
        self.keep = rule.allowed(d)
        index = np.flatnonzero(self.keep)
        self.tail, self.head = arrays.tail[index], arrays.head[index]
        kept, nearest = cost[index], single[index]
        self.pi = _cost_to(self.tail[nearest], self.head[nearest], kept[nearest], d, n)
        w = _scaled_weight(kept, self.pi, self.tail, self.head, mu)
        matrix = csc_matrix((w, (self.tail, self.head)), shape=(n, n))
        factor = splu(csc_matrix(identity_matrix - matrix))
        unit = np.zeros(n)
        unit[d] = 1.0
        z = factor.solve(unit)
        demand = od[:, d]
        origins = np.flatnonzero(demand > 0.0)
        if not (np.all(np.isfinite(z)) and np.all(z[origins] > 0.0) and z[d] > 0.0):
            raise FloatingPointError("walk sum not finite and positive")
        self.z = z
        self.surplus = float(np.dot(demand[origins], np.log(z[origins]) - mu * self.pi[origins]))
        rhs = np.zeros(n)
        rhs[origins] = demand[origins] / z[origins]
        visits = z * factor.solve(rhs, trans="T")
        with np.errstate(invalid="ignore", divide="ignore"):
            self.choice = np.where(z[self.tail] > 0.0, w * z[self.head] / z[self.tail], 0.0)
        self.flow = visits[self.tail] * self.choice


def _destinations(arrays, topo, od, mu, cost):
    """Every demanded destination's exact solve at a cost, or ``None`` where one is ill posed."""
    rule = destination_rule(topo)
    n = arrays.n_nodes
    if not (np.all(np.isfinite(cost)) and np.all(cost >= 0.0)):
        return None
    single = _cheapest_parallel(arrays.tail, arrays.head, cost)
    identity_matrix = identity(n, format="csc")
    solved = []
    for d in range(arrays.n_zones):
        if od[:, d].sum() <= 0.0:
            continue
        try:
            solved.append(_Destination(arrays, rule, cost, mu, od, d, n, identity_matrix, single))
        except (RuntimeError, FloatingPointError):
            return None
    return solved


def exact_loading(arrays: NetworkArrays, topo: Topology, od: np.ndarray, mu: float,
                  cost: np.ndarray):
    """The full-graph loading at a cost and the surplus ``sum q (1/mu) ln Z``.

    Returns ``(None, inf)`` where the cost lies outside the well-posedness domain.
    """
    solved = _destinations(arrays, topo, od, mu, cost)
    if solved is None:
        return None, float("inf")
    flow = np.zeros(arrays.n_links)
    surplus = 0.0
    for item in solved:
        flow[item.keep] += item.flow
        surplus += item.surplus
    return flow, surplus / mu


# ---------------------------------------------------------------------------------------------------
# The iterative loading, kept for the screen's divergence diagnostic and as the averaging fallback
# ---------------------------------------------------------------------------------------------------


def _value_iteration(tail, head, cost, mu, n_nodes, n_zones, iterations, rule, track=False):
    value = np.zeros((n_nodes, n_zones))
    link_cost = (-mu * cost)[:, None]
    blocked = rule.blocked_index
    blocked_head = head[blocked]
    residuals = []
    for _ in range(iterations):
        contribution = link_cost + value[head, :]
        if blocked.size:
            # A link into a foreign centroid contributes to no destination but the centroid it enters,
            # whose own value is zero, so the contribution there is the link cost alone.
            contribution[blocked, :] = -np.inf
            contribution[blocked, blocked_head] = link_cost[blocked, 0]
        largest = np.full((n_nodes, n_zones), -np.inf)
        np.maximum.at(largest, tail, contribution)
        finite = np.isfinite(largest[tail, :])
        shift = np.where(finite, largest[tail, :], 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            terms = np.where(finite & np.isfinite(contribution),
                             np.exp(np.clip(contribution - shift, -500, 50)), 0.0)
        total = np.zeros((n_nodes, n_zones))
        np.add.at(total, tail, terms)
        # A node with no admissible continuation toward a destination has no value there, which is
        # minus infinity and not zero: zero is the destination's own value, and giving it to a dead end
        # pulls flow into the dead end and loses it.
        following = np.where(np.isfinite(largest), largest + np.log(np.maximum(total, 1e-300)),
                             -np.inf)
        following[np.arange(n_zones), np.arange(n_zones)] = 0.0
        if track:
            delta = (following - value)[np.isfinite(following) & np.isfinite(value)]
            change = float(np.max(np.abs(delta))) if delta.size else float("inf")
            residuals.append(change if np.isfinite(change) else 1e300)
        value = following
        if track and (np.any(np.isnan(value)) or np.any(value == np.inf)):
            residuals.append(1e300)
            break
    return value, residuals


def value_residuals(tail, head, cost, mu, n_nodes, n_zones, rule, iterations=200) -> list[float]:
    """Per-iteration sup-norm change of the value iteration.

    Above a unit spectral radius the iteration does not overflow: the value grows without bound at an
    asymptotically constant rate, so this settles at the logarithm of the radius instead of decaying.
    Divergence is therefore visible as a residual that never reaches zero.
    """
    return _value_iteration(tail, head, cost, mu, n_nodes, n_zones, iterations, rule, track=True)[1]


def _choice(tail, head, cost, value, mu, rule):
    with np.errstate(over="ignore", invalid="ignore"):
        choice = np.exp(np.clip(-mu * cost[:, None] + value[head, :] - value[tail, :], -500, 50))
    choice = np.where(np.isfinite(choice), choice, 0.0)
    blocked = rule.blocked_index
    if blocked.size:
        blocked_head = head[blocked]
        choice[blocked, :] = 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            own = np.exp(np.clip(-mu * cost[blocked] - value[tail[blocked], blocked_head], -500, 50))
        choice[blocked, blocked_head] = np.where(np.isfinite(own), own, 0.0)
    return choice


def _propagate(tail, head, choice, od, n_nodes, n_zones, n_links, iterations):
    """Push demand forward along the choice probabilities, destination by destination.

    Returns the link flow and the demand still in circulation when the iteration limit was reached,
    which is zero up to the tolerance on a well-posed cell and is recorded rather than dropped.
    """
    y = np.zeros(n_links)
    lost = 0.0
    for d in range(n_zones):
        column = od[:, d]
        if column.sum() <= 0.0:
            continue
        at_node = np.zeros(n_nodes)
        at_node[:n_zones] = column
        for _ in range(iterations):
            at_node[d] = 0.0
            if at_node.sum() <= 1e-10:
                break
            flow = at_node[tail] * choice[:, d]
            y += flow
            at_node = np.zeros(n_nodes)
            np.add.at(at_node, head, flow)
        at_node[d] = 0.0
        lost += float(at_node.sum())
    return y, lost


def full_graph_loading(arrays: NetworkArrays, topo: Topology, od: np.ndarray, mu: float,
                       cost: np.ndarray, iterations: int = VALUE_ITERATIONS):
    """One full-graph loading at a cost by value iteration: the flow, the demand not absorbed, the values.

    The exact solve of :func:`exact_loading` is what the comparator uses; this is kept so the two can be
    checked against each other where both converge.
    """
    rule = destination_rule(topo)
    value, _ = _value_iteration(arrays.tail, arrays.head, cost, mu, arrays.n_nodes, arrays.n_zones,
                                iterations, rule)
    if np.any(np.isnan(value)) or np.any(value == np.inf):
        return None, float("nan"), value
    choice = _choice(arrays.tail, arrays.head, cost, value, mu, rule)
    y, lost = _propagate(arrays.tail, arrays.head, choice, od, arrays.n_nodes, arrays.n_zones,
                         arrays.n_links, iterations)
    return y, lost, value


def solve_msa(net: dict, od: np.ndarray, mu: float, value_iterations: int = VALUE_ITERATIONS,
              outer: int = FULL_GRAPH_OUTER, tolerance: float = FULL_GRAPH_TOLERANCE,
              step: float = FULL_GRAPH_STEP, x0: np.ndarray | None = None) -> dict:
    """Full-graph equilibrium by averaging over the exact loading, the fallback solver.

    The step is ``max(1 / k, step)``: harmonic at first, then constant, the rule of Baillon and
    Cominetti (2008, Section 5). It stalls at sharp dispersions, which is why
    :func:`solve_full_graph` does not use it. Returns the flow, a status of ``converged``, ``limit`` or
    ``overflow``, the wall time, the iteration count and the final relative gap.
    """
    arrays = NetworkArrays.from_dict(net)
    topo = arrays.topology()
    ceiling = float(od.sum()) * 10.0 + 1.0
    started = time.perf_counter()
    x = np.zeros(arrays.n_links) if x0 is None else np.maximum(np.asarray(x0, dtype=float), 0.0)
    gap = float("nan")
    for iteration in range(1, outer + 1):
        y, _ = exact_loading(arrays, topo, od, mu, arrays.cost(x))
        if y is None or (not np.all(np.isfinite(y))) or float(np.max(np.abs(y))) > ceiling:
            return dict(x=np.full(arrays.n_links, np.nan), status="overflow",
                        seconds=time.perf_counter() - started, iterations=iteration, gap=gap)
        gap = float(np.linalg.norm(y - x) / max(np.linalg.norm(x), 1e-30))
        x = x + max(1.0 / iteration, step) * (y - x)
        if iteration > 5 and gap < tolerance:
            return dict(x=x, status="converged", seconds=time.perf_counter() - started,
                        iterations=iteration, gap=gap)
    return dict(x=x, status="limit", seconds=time.perf_counter() - started, iterations=outer,
                gap=gap)


# ---------------------------------------------------------------------------------------------------
# Solvers for a logit fixed point x = L(t(x))
# ---------------------------------------------------------------------------------------------------


def solve_dual(arrays: NetworkArrays, loading, variable: np.ndarray, c0: np.ndarray,
               tolerance: float, max_iterations: int = 2000) -> dict:
    """Minimise the cost-space program ``conjugate(c) + surplus(c)`` of a logit model by L-BFGS-B.

    ``loading(cost)`` returns the model's link flow at a cost and the surplus ``sum q (1/mu) ln Z``, or
    ``(None, inf)`` outside the model's domain. The surplus is minus the expected cost, so its gradient
    is minus the loading and the program's gradient is ``t^{-1}(c) - L(c)`` on the variable links
    (constant-cost links are held at their cost): a zero is the model's equilibrium cost. The objective
    is centred at the starting point, because the optimiser's
    relative-reduction stop is taken against ``|f|`` and a value of order 1e7 would stop it at an
    absolute change of 1e-9. The returned flow is the loading at the final cost, not the inverse cost
    map of it, because on a lightly loaded link the cost excess sits below double precision.
    Convergence is judged by the fixed-point residual in flow space after one re-cost and reload.
    """
    from scipy.optimize import minimize
    fft, cap, b, power = arrays.fft, arrays.cap, arrays.b, arrays.power
    fixed = np.array(c0, dtype=float)
    index = np.flatnonzero(variable)
    started = time.perf_counter()
    evaluations = [0]
    offset = [None]

    def objective(cv):
        evaluations[0] += 1
        cost = fixed.copy()
        cost[index] = cv
        flow, surplus = loading(cost)
        if flow is None:
            return float("inf"), np.zeros(index.shape[0])
        value = float(np.sum(bpr_conjugate(cost, fft, cap, b, power)[index])) + surplus
        if offset[0] is None:
            offset[0] = value
        gradient = bpr_inverse(cost, fft, cap, b, power)[index] - flow[index]
        return value - offset[0], gradient

    scale = float(np.max(np.abs(bpr_inverse(fixed, fft, cap, b, power)[index]), initial=1.0))
    bounds = [(float(fft[e]), None) for e in index]
    result = minimize(objective, fixed[index], jac=True, method="L-BFGS-B", bounds=bounds,
                      options=dict(maxiter=max_iterations, maxfun=4 * max_iterations,
                                   ftol=1e-18, gtol=max(0.01 * tolerance * scale, 1e-14),
                                   maxcor=30))
    cost = fixed.copy()
    cost[index] = result.x
    x, _ = loading(cost)
    if x is None:
        return dict(x=np.full(fixed.shape[0], np.nan), cost=cost, status="overflow",
                    gap=float("inf"), iterations=int(result.nit), evaluations=evaluations[0],
                    seconds=time.perf_counter() - started, message=str(result.message))
    reloaded, _ = loading(arrays.cost(np.maximum(x, 0.0)))
    gap = (float("inf") if reloaded is None
           else float(np.linalg.norm(x - reloaded) / max(np.linalg.norm(x), 1e-30)))
    return dict(x=x, cost=arrays.cost(np.maximum(x, 0.0)),
                status="converged" if gap <= tolerance else "limit",
                gap=gap, iterations=int(result.nit), evaluations=evaluations[0],
                seconds=time.perf_counter() - started, message=str(result.message))


class _Undefined(Exception):
    """The loading is undefined at a point the Newton stage asked for."""


def _newton_finish(apply, x0: np.ndarray, tolerance: float, max_iterations: int = 60):
    """Newton-Krylov on ``x - L(t(x))`` from ``x0``: the best point reached, its relative gap, the steps.

    Matrix-free, the Jacobian applied by differences of the loading, with the line search of the
    library routine. The target is half the tolerance in the norm the gap is graded in, so that the
    point returned grades inside it. Whatever stops the iteration, the best point seen is returned,
    graded by a fresh evaluation, and the caller decides whether it is good enough.
    """
    from scipy.optimize import NoConvergence, newton_krylov

    seen = dict(x=np.array(x0, dtype=float), gap=float("inf"), steps=0)

    def residual(x):
        y = apply(x)
        if y is None or not np.all(np.isfinite(y)):
            raise _Undefined
        value = x - y
        gap = float(np.linalg.norm(value) / max(np.linalg.norm(x), 1e-30))
        if gap < seen["gap"]:
            seen["x"], seen["gap"] = np.array(x, dtype=float), gap
        return value

    def count(x, f):
        seen["steps"] += 1

    try:
        newton_krylov(residual, np.array(x0, dtype=float), method="lgmres",
                      f_tol=0.5 * tolerance * max(float(np.linalg.norm(x0)), 1e-30),
                      tol_norm=np.linalg.norm, maxiter=max_iterations, callback=count)
    except (NoConvergence, _Undefined, ValueError, FloatingPointError):
        pass
    return seen["x"], seen["gap"], seen["steps"]


def solve_fixed_point(arrays: NetworkArrays, loading, variable: np.ndarray, x0: np.ndarray,
                      tolerance: float, max_iterations: int = 400, memory: int = 10,
                      polish_iterations: int = 2000) -> dict:
    """``x = L(t(x))`` by Anderson acceleration with a safeguard, then Newton-Krylov, then the dual.

    Anderson acceleration (type II, the last ``memory`` residual differences, unregularised least
    squares) is a quasi-Newton method on the residual ``L(t(x)) - x``. Where the accelerated step would
    not reduce the residual the iteration takes the plain damped step instead, and where the map is
    undefined at the trial point it halves the step toward the last good iterate. If the accelerated
    iteration stops short of the tolerance, Newton-Krylov on the same residual starts from its best
    point, and if that stops short as well, L-BFGS-B on the dual program starts from the best point
    so far. The returned dictionary names which stage produced the answer.

    The Newton stage makes the reference robust to rounding: the unregularised least squares of the
    accelerated iteration is sensitive to it, and near-linear surpluses at high sharpness slow the dual
    program. The same solver serves the path-based arm.
    """
    started = time.perf_counter()

    def apply(x):
        y, _ = loading(arrays.cost(np.maximum(x, 0.0)))
        return y

    x = np.maximum(np.asarray(x0, dtype=float), 0.0)
    fx = apply(x)
    if fx is None:
        return dict(x=np.full(x.shape, np.nan), cost=arrays.cost(x), status="overflow",
                    gap=float("inf"), iterations=0, polish_iterations=0, stage="start",
                    seconds=time.perf_counter() - started, message="undefined at x0")
    residual = fx - x
    gap = float(np.linalg.norm(residual) / max(np.linalg.norm(x), 1e-30))
    history_x, history_r = [], []
    best_x, best_gap = x.copy(), gap
    iterations = 0
    for _ in range(max_iterations):
        if gap <= tolerance:
            break
        iterations += 1
        history_x.append(x.copy())
        history_r.append(residual.copy())
        if len(history_x) > memory + 1:
            history_x.pop(0)
            history_r.pop(0)
        trial = x + residual
        if len(history_r) > 1:
            dr = np.column_stack([history_r[i + 1] - history_r[i] for i in range(len(history_r) - 1)])
            dx = np.column_stack([history_x[i + 1] - history_x[i] for i in range(len(history_x) - 1)])
            gamma, *_ = np.linalg.lstsq(dr, residual, rcond=None)
            trial = x + residual - (dx + dr) @ gamma
        f_trial = apply(trial)
        halvings = 0
        while (f_trial is None or not np.all(np.isfinite(f_trial))) and halvings < 10:
            trial = 0.5 * (trial + x)
            f_trial = apply(trial)
            halvings += 1
        if f_trial is None or not np.all(np.isfinite(f_trial)):
            break
        trial_residual = f_trial - trial
        trial_gap = float(np.linalg.norm(trial_residual) / max(np.linalg.norm(trial), 1e-30))
        if trial_gap > gap and len(history_r) > 1:
            # The accelerated step did not help: take the plain damped step and drop the memory.
            trial = x + 0.5 * residual
            f_trial = apply(trial)
            if f_trial is None:
                break
            trial_residual = f_trial - trial
            trial_gap = float(np.linalg.norm(trial_residual) / max(np.linalg.norm(trial), 1e-30))
            history_x, history_r = [], []
        x, residual, gap = trial, trial_residual, trial_gap
        if gap < best_gap:
            best_x, best_gap = x.copy(), gap
    stage, message, polish_iterations_done, newton_iterations = "anderson", "", 0, 0
    if best_gap > tolerance:
        newton_x, newton_gap, newton_iterations = _newton_finish(apply, best_x, tolerance)
        if newton_gap < best_gap:
            best_x, best_gap, stage = np.maximum(newton_x, 0.0), newton_gap, "anderson+newton"
            if not np.array_equal(best_x, newton_x):
                # The clip moved the point, so its gap is taken again where it now is.
                reloaded = apply(best_x)
                best_gap = (float("inf") if reloaded is None else
                            float(np.linalg.norm(reloaded - best_x) / max(np.linalg.norm(best_x), 1e-30)))
    if best_gap > tolerance:
        polished = solve_dual(arrays, loading, variable, arrays.cost(best_x), tolerance,
                              max_iterations=polish_iterations)
        polish_iterations_done = polished["iterations"]
        message = polished["message"]
        if np.all(np.isfinite(polished["x"])) and polished["gap"] < best_gap:
            best_x, best_gap, stage = polished["x"], polished["gap"], f"{stage}+dual"
    return dict(x=best_x, cost=arrays.cost(np.maximum(best_x, 0.0)),
                status="converged" if best_gap <= tolerance else "limit", gap=best_gap,
                iterations=iterations, polish_iterations=polish_iterations_done,
                newton_iterations=newton_iterations, stage=stage,
                seconds=time.perf_counter() - started, message=message)


def solve_full_graph(net: dict, od: np.ndarray, mu: float, x0: np.ndarray | None = None,
                     tolerance: float = FULL_GRAPH_TOLERANCE) -> dict:
    """The full-graph equilibrium, started at ``x0`` or at the free-flow loading."""
    arrays = NetworkArrays.from_dict(net)
    topo = arrays.topology()
    variable = (arrays.b > 0.0) & (arrays.fft > 0.0)

    def loading(cost):
        return exact_loading(arrays, topo, od, mu, cost)

    if x0 is None:
        x0, _ = loading(arrays.fft)
        if x0 is None:
            return dict(x=np.full(arrays.n_links, np.nan), status="overflow", gap=float("inf"),
                        iterations=0, polish_iterations=0, stage="start", seconds=0.0,
                        message="ill posed at free flow")
    return solve_fixed_point(arrays, loading, variable, x0, tolerance)


# ---------------------------------------------------------------------------------------------------
# Gaps and distances
# ---------------------------------------------------------------------------------------------------


def full_graph_gap(arrays: NetworkArrays, topo: Topology, od: np.ndarray, mu: float,
                   x: np.ndarray, iterations: int = VALUE_ITERATIONS) -> dict:
    """The full-graph gap of a flow and the residual it is built from.

    One exact loading at the flow's own cost. The gap is the Beckmann divergence between the flow and
    that reloading, ``sum_e integral from x_e to w_e of (t_e(z) - t_e(x_e)) dz``, nonnegative, zero
    exactly at the full-graph equilibrium, and an upper bound on the flow's dual suboptimality in the
    full-graph program. The residual ``x - w`` is what the exponential bound controls. The local slope is
    the largest cost derivative between the two flows, which the certificate against the full-graph model
    needs and which is a quantity of the two computed flows and not of the flow box.
    """
    cost = arrays.cost(x)
    w, _ = exact_loading(arrays, topo, od, mu, cost)
    if w is None:
        return dict(gap=None, residual_1=None, residual_2=None, local_slope=None, w=None)
    divergence = (bpr_integral(w, arrays.fft, arrays.cap, arrays.b, arrays.power)
                  - bpr_integral(x, arrays.fft, arrays.cap, arrays.b, arrays.power)
                  - cost * (w - x))
    residual = x - w
    slope = arrays.cost_prime(np.maximum(x, w))
    return dict(gap=float(np.sum(divergence)), residual_1=float(np.abs(residual).sum()),
                residual_2=float(np.linalg.norm(residual)), local_slope=float(slope.max()), w=w)


def entropy_gap(arrays: NetworkArrays, topo: Topology, od: np.ndarray, mu: float,
                x: np.ndarray, support_potential: np.ndarray,
                iterations: int = VALUE_ITERATIONS) -> dict:
    """The entropy gap of a restricted loading against the full-graph model at its own cost.

    ``x`` must be the recursive-logit loading at cost ``t(x)`` on the supports that
    ``support_potential`` induces (the equilibrium potential for the endogenous flow, the free-flow
    potential for the fixed-support one). The gap is ``(1/mu) sum over destinations and nodes of the
    node inflow times the Kullback-Leibler divergence of the restricted link-choice probabilities from
    the full-graph ones``. It bounds the Beckmann divergence of ``x`` from the full-graph equilibrium
    flow, and together with the full-graph gap the product distance between the two equilibria (the
    certificate against the full-graph model).

    Returns the gap, the number of links on which the restricted model places flow where the full-graph
    model places none (which must be zero under one destination rule, and is recorded so that a
    mismatch is visible rather than an infinite gap), and the largest single-node contribution.
    """
    cost = arrays.cost(x)
    solved = _destinations(arrays, topo, od, mu, cost)
    if solved is None:
        return dict(gap=None, unsupported=None, worst_node=None)

    def flows_of(item):
        d = item.d
        active = absorbing(topo, active_for_dest(topo, support_potential[:, d], d), d)
        order = kahn_order(topo, active)
        return load_destination(topo, od, mu, cost, d, active, order)

    return _divergence_sum(arrays, solved, flows_of, mu)


def entropy_gap_flows(arrays: NetworkArrays, topo: Topology, od: np.ndarray, mu: float,
                      x: np.ndarray, by_destination: np.ndarray) -> dict:
    """The entropy gap of any flow, in its divergence form, from the flow's split by destination.

    The certificate against the full-graph model holds for any flow whose destination flows deliver
    the demand at its own cost (the corollary on the certificate for any flow, Section S4), with the
    gap ``(1/mu)`` times the flow-weighted Kullback-Leibler divergence of the flow's link shares at each
    node from the full-graph link-choice probabilities at its cost. ``by_destination`` holds those flows,
    one row per zone, as the path-based solver returns them. For a loading on acyclic supports this is
    :func:`entropy_gap`. Same returns as that function.
    """
    cost = arrays.cost(x)
    solved = _destinations(arrays, topo, od, mu, cost)
    if solved is None:
        return dict(gap=None, unsupported=None, worst_node=None)
    return _divergence_sum(arrays, solved, lambda item: np.asarray(by_destination[item.d], dtype=float),
                           mu)


def _divergence_sum(arrays: NetworkArrays, solved, flows_of, mu: float) -> dict:
    """``(1/mu)`` times the sum over destinations and links of ``v_a ln(share_a / P_FG(a))``.

    ``flows_of`` gives the flow towards each solved destination. Each term weighs a link's share of the
    flow leaving its tail against the full-graph probability of that link there, so the sum over a node
    is that node's outflow times a divergence.
    """
    total, unsupported, worst = 0.0, 0, 0.0
    for item in solved:
        reference = np.zeros(arrays.n_links)
        reference[item.keep] = item.choice
        v = flows_of(item)
        inflow = np.bincount(arrays.tail, weights=v, minlength=arrays.n_nodes)
        carrying = v > 0.0
        share = v[carrying] / inflow[arrays.tail[carrying]]
        ref = reference[carrying]
        missing = ref <= 0.0
        unsupported += int(missing.sum())
        with np.errstate(divide="ignore"):
            term = v[carrying] * (np.log(share) - np.log(np.where(missing, np.nan, ref)))
        term = term[~missing]
        total += float(term.sum())
        if term.size:
            per_node = np.bincount(arrays.tail[carrying][~missing], weights=term,
                                   minlength=arrays.n_nodes)
            worst = max(worst, float(per_node.max()))
    return dict(gap=total / mu, unsupported=unsupported, worst_node=worst / mu)


def flow_distances(arrays: NetworkArrays, x: np.ndarray, x_ref: np.ndarray) -> dict:
    """Distances between two flows in flow and in cost, with the reference second.

    ``flow_rel`` is the relative flow difference. The cost distances are the quantities the theory
    bounds. The product gap is the sum of cost increment times flow increment, the left side of the
    certificate against the full-graph model, reported absolutely and relative to the reference total
    cost.
    """
    c, c_ref = arrays.cost(x), arrays.cost(x_ref)
    dc, dx = c - c_ref, x - x_ref
    total = float(np.dot(c_ref, x_ref))
    product = float(np.sum(np.abs(dc) * np.abs(dx)))
    return dict(flow_rel=float(np.linalg.norm(dx) / max(np.linalg.norm(x_ref), 1e-30)),
                flow_linf=float(np.max(np.abs(dx))),
                cost_l2=float(np.linalg.norm(dc)), cost_linf=float(np.max(np.abs(dc))),
                cost_rel=float(np.linalg.norm(dc) / max(np.linalg.norm(c_ref), 1e-30)),
                product_gap=product, total_cost_ref=total,
                product_rel=product / max(total, 1e-30))


def tilted_constant(arrays: NetworkArrays, topo: Topology, od: np.ndarray, cost: np.ndarray,
                    nu0: float) -> float:
    """The walk-sum constant ``K(c, nu0)`` of the a priori bound, at a cost and a lower dispersion.

    For each demanded destination the walk sum ``z`` and the length-weighted walk sum ``z~`` from every
    node are two sparse solves with ``I - W_d(c, nu0)``, where ``W_d`` is built over the links the
    destination rule allows. They are normalised by the shortest-path weight ``exp(nu0 pi)`` and the
    largest ``z~' + (|N| - 1) z'`` over demanded origin-destination pairs is returned. Infinity when the
    rule radius at ``nu0`` is not below one, where the sums diverge.

    The solves are done on the scaled matrix of `_scaled_weight`, whose walk sums are the normalised
    ones directly. Solving unscaled and multiplying by ``exp(nu0 pi)`` afterwards is the same number
    while both factors are in range, and a zero times an infinity once they are not.
    """
    if not screen(arrays, topo, od, cost, nu0)["well_posed"]:
        return float("inf")
    rule = destination_rule(topo)
    n = arrays.n_nodes
    single = _cheapest_parallel(arrays.tail, arrays.head, cost)
    best = 0.0
    for d in range(arrays.n_zones):
        origins = np.flatnonzero(od[:, d] > 0.0)
        if origins.size == 0:
            continue
        keep = rule.allowed(d)
        tail, head, kept, nearest = arrays.tail[keep], arrays.head[keep], cost[keep], single[keep]
        pi = _cost_to(tail[nearest], head[nearest], kept[nearest], d, n)
        matrix = csc_matrix((_scaled_weight(kept, pi, tail, head, nu0), (tail, head)), shape=(n, n))
        system = csc_matrix(identity(n, format="csc") - matrix)
        unit = np.zeros(n)
        unit[d] = 1.0
        try:
            factor = splu(system)
            z = factor.solve(unit)
            z_length = matrix @ factor.solve(z)
        except RuntimeError:
            return float("inf")
        if not (np.all(np.isfinite(z)) and np.all(z >= -1e-12)):
            return float("inf")
        best = max(best, float(np.max(z_length[origins] + (n - 1) * z[origins])))
    return best
