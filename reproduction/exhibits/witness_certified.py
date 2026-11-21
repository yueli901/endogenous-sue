r"""The five-node witness, certified: every candidate support solved in high precision and its verdict
proved with an error bound.

The enumeration of ``witness.py`` decides each candidate in double precision. Here each candidate's
fixed-support equilibrium is refined by Newton's method in ``WITNESS_DIGITS`` digits, and the residual,
the potentials and the gaps of the refined flow are evaluated in interval arithmetic. The a posteriori
lemma of Section S2.2 of the Supplementary Material then bounds how far the cost of the refined flow lies
from the cost of the exact equilibrium of its support, and so how far each eligibility gap can lie from
its value there:

    |t(x) - t(x_A)|_2 <= tmax rho,      |g_e(t(x)) - g_e(t(x_A))| <= 2 lbar tmax rho,
    |x - x_A|_2 <= (1 + mu Q lbar tmax) rho,

where rho is the residual |x - L(A, t(x))|_2, Q the demand, lbar the largest number of links on a route
and tmax the largest slope of a link cost on [0, Q]. A candidate is rejected with a certificate when some
link on which it and its rebuilt support disagree has a gap whose distance from zero, a lower bound read
from the intervals, exceeds the bound: that link disagrees at the exact equilibrium cost too. A candidate
reproduces itself with a certificate when every gap is signed beyond the bound and the signs rebuild it.
Any other candidate is undecided, and is reported as such.

The candidates are those of the subset enumeration: every link subset that holds each link into the
destination and has no directed cycle. On such a support every route is a path, so the loading is
computed over the routes of the support from the origin, which on five nodes are few. The tests hold this
loading against the package's own, and the candidate counts against the enumeration's.
"""
from __future__ import annotations

import sys
from pathlib import Path

from mpmath import iv, mp, mpf

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import witness
from endogenous_sue.config import (
    WITNESS_DIGITS,
    WITNESS_DISPERSIONS,
    WITNESS_NEWTON_ITERATIONS,
    WITNESS_NEWTON_TOLERANCE,
)
from reproduction.exhibits.records import Exhibit

TAIL = witness.TAIL - 1
HEAD = witness.HEAD - 1
N_NODES = 5
N_LINKS = len(TAIL)
ORIGIN = 0
DESTINATION = witness.DESTINATION
#: The largest number of links on a route, bounded by the node count: a route of an acyclic support
#: visits no node twice.
LONGEST = N_NODES - 1
#: The network's parameters as the decimals the paper prints, so that interval arithmetic encloses the
#: network as stated rather than its nearest binary numbers.
PARAMETERS = [dict(fft=repr(float(witness.FFT[e])), capacity=repr(float(witness.CAPACITY[e])),
                   b=repr(float(witness.B[e])), power=int(witness.POWER[e])) for e in range(N_LINKS)]
ARRIVALS = [e for e in range(N_LINKS) if HEAD[e] == DESTINATION]


def candidates():
    """The candidate supports with the count of the subsets set aside, in the enumeration's order.

    A support rebuilt from a cost holds every link into the destination and has no directed cycle, so
    a subset failing either cannot reproduce itself. The counts of both kinds are returned, so that the
    candidates and the subsets set aside add up to every non-empty subset.
    """
    forced = sum(1 << e for e in ARRIVALS)
    kept, missing, cyclic = [], 0, 0
    for bits in range(1, 1 << N_LINKS):
        if bits & forced != forced:
            missing += 1
            continue
        mask = [bool((bits >> e) & 1) for e in range(N_LINKS)]
        if _has_cycle(mask):
            cyclic += 1
            continue
        kept.append((bits, mask))
    return kept, missing, cyclic


def _has_cycle(mask) -> bool:
    """Whether the links of a mask contain a directed cycle, by removing nodes with no incoming link."""
    inbound = [0] * N_NODES
    for e in range(N_LINKS):
        if mask[e]:
            inbound[HEAD[e]] += 1
    ready = [node for node in range(N_NODES) if inbound[node] == 0]
    removed = 0
    while ready:
        node = ready.pop()
        removed += 1
        for e in range(N_LINKS):
            if mask[e] and TAIL[e] == node:
                inbound[HEAD[e]] -= 1
                if inbound[HEAD[e]] == 0:
                    ready.append(HEAD[e])
    return removed < N_NODES


def routes(mask) -> list[list[int]]:
    """The routes of an acyclic support from the origin to the destination, as lists of links."""
    found, stack = [], [(ORIGIN, [])]
    while stack:
        node, route = stack.pop()
        if node == DESTINATION:
            found.append(route)
            continue
        for e in range(N_LINKS):
            if mask[e] and TAIL[e] == node:
                stack.append((HEAD[e], route + [e]))
    return sorted(found)


def cost(ctx, flow):
    """The link costs of a flow, in the arithmetic of ``ctx`` (``mp`` or ``iv``)."""
    out = []
    for e in range(N_LINKS):
        p = PARAMETERS[e]
        ratio = flow[e] / ctx.mpf(p["capacity"])
        out.append(ctx.mpf(p["fft"]) * (1 + ctx.mpf(p["b"]) * ratio ** p["power"]))
    return out


def slope(ctx, flow):
    """The derivative of each link cost at a flow."""
    out = []
    for e in range(N_LINKS):
        p = PARAMETERS[e]
        capacity = ctx.mpf(p["capacity"])
        out.append(ctx.mpf(p["fft"]) * ctx.mpf(p["b"]) * p["power"] * flow[e] ** (p["power"] - 1)
                   / capacity ** p["power"])
    return out


def shares(ctx, mu, paths, costs):
    """The logit share of each route at a cost. A route's own term is exactly one, written so, since an
    interval minus itself is not zero."""
    totals = [sum((costs[e] for e in route), ctx.mpf(0)) for route in paths]
    return [1 / sum((ctx.mpf(1) if other == index else ctx.exp(-mu * (totals[other] - totals[index]))
                     for other in range(len(paths))), ctx.mpf(0))
            for index in range(len(paths))]


def loading(ctx, mu, paths, costs):
    """The fixed-support loading at a cost: the demand on the routes in their logit shares."""
    flows = [ctx.mpf(0) for _ in range(N_LINKS)]
    demand = ctx.mpf(repr(float(witness.DEMAND)))
    for share, route in zip(shares(ctx, mu, paths, costs), paths):
        for e in route:
            flows[e] += demand * share
    return flows


def newton(mu, paths, digits=WITNESS_DIGITS, iterations=WITNESS_NEWTON_ITERATIONS,
           tolerance=WITNESS_NEWTON_TOLERANCE):
    """The fixed-support equilibrium on the routes, by Newton's method on x - L(A, t(x)) in ``digits``.

    Started from the loading at free-flow cost and damped by halving the step until the residual falls.
    The Jacobian is I + M D, with M minus the derivative of the loading in the cost, which is symmetric
    and positive semidefinite, and D the diagonal of cost slopes, so it is nonsingular and every Newton
    step is a descent direction for the residual. Returns the flow, the iterations used and whether the
    residual reached ``tolerance`` times the demand.
    """
    saved = mp.dps
    mp.dps = digits
    try:
        m = mp.mpf(mu)
        demand = mp.mpf(repr(float(witness.DEMAND)))
        x = loading(mp, m, paths, cost(mp, [mp.mpf(0)] * N_LINKS))

        def residual(flow):
            loaded = loading(mp, m, paths, cost(mp, flow))
            return [flow[e] - loaded[e] for e in range(N_LINKS)]

        def size(vector):
            return mp.sqrt(sum(value ** 2 for value in vector))
        r = residual(x)
        for step in range(iterations + 1):
            if size(r) <= tolerance * demand:
                return x, step, True
            if step == iterations:
                break
            p = shares(mp, m, paths, cost(mp, x))
            use = [[mp.mpf(1) if e in route else mp.mpf(0) for e in range(N_LINKS)] for route in paths]
            mean = [sum((p[k] * use[k][e] for k in range(len(paths))), mp.mpf(0)) for e in range(N_LINKS)]
            rates = slope(mp, x)
            jacobian = mp.matrix(N_LINKS, N_LINKS)
            for e in range(N_LINKS):
                for f in range(N_LINKS):
                    covariance = sum((p[k] * use[k][e] * use[k][f] for k in range(len(paths))),
                                     mp.mpf(0)) - mean[e] * mean[f]
                    jacobian[e, f] = (1 if e == f else 0) + m * demand * covariance * rates[f]
            direction = mp.lu_solve(jacobian, mp.matrix([-value for value in r]))
            length, current = mp.mpf(1), size(r)
            while True:
                trial = [x[e] + length * direction[e] for e in range(N_LINKS)]
                trial_r = residual(trial)
                if size(trial_r) < current or length < mp.mpf(2) ** -60:
                    break
                length /= 2
            x, r = trial, trial_r
        return x, iterations, False
    finally:
        mp.dps = saved


def _interval_min(a, b):
    return iv.mpf([min(mpf(a.a), mpf(b.a)), min(mpf(a.b), mpf(b.b))])


def potentials(costs):
    """Interval enclosures of the shortest-path cost to the destination from each node, over every
    link of the network, as the support rule reads them. Positive costs make a shortest route a path,
    which relaxing every link once per node finds."""
    values = [None] * N_NODES
    values[DESTINATION] = iv.mpf(0)
    for _ in range(N_NODES):
        for e in range(N_LINKS):
            if values[HEAD[e]] is None or TAIL[e] == DESTINATION:
                continue
            reached = costs[e] + values[HEAD[e]]
            known = values[TAIL[e]]
            values[TAIL[e]] = reached if known is None else _interval_min(known, reached)
    return values


def certify(mu, mask, paths, flow, digits=WITNESS_DIGITS):
    """The verdict on one candidate from its refined flow, with the quantities that prove it.

    Every quantity is evaluated in interval arithmetic at ``digits``, so each bound is an upper end and
    each margin a lower end. The support rule is the package's (``subnetwork.active_for_dest``): a link
    into the destination always, a link out of it never, any other link when the potential strictly
    decreases along it.
    """
    saved = iv.dps
    iv.dps = digits
    try:
        m = iv.mpf(mu)
        demand = iv.mpf(repr(float(witness.DEMAND)))
        x = [iv.mpf(value) for value in flow]
        in_range = all(mpf(value.a) >= 0 and mpf(value.b) <= mpf(demand.a) for value in x)
        loaded = loading(iv, m, paths, cost(iv, x))
        rho = mpf(iv.sqrt(sum((x[e] - loaded[e]) ** 2 for e in range(N_LINKS))).b)
        steepest = max(mpf(rate.b) for rate in slope(iv, [demand] * N_LINKS))
        cost_bound = mpf((iv.mpf(steepest) * rho).b)
        gap_bound = mpf((2 * LONGEST * iv.mpf(cost_bound)).b)
        flow_bound = mpf(((1 + m * demand * LONGEST * steepest) * rho).b)
        values = potentials(cost(iv, x))
        gaps = [values[TAIL[e]] - values[HEAD[e]] for e in range(N_LINKS)]
    finally:
        iv.dps = saved

    rejecting, settled, double_margin = [], True, None
    for e in range(N_LINKS):
        if HEAD[e] == DESTINATION or TAIL[e] == DESTINATION:
            continue
        low, high = mpf(gaps[e].a), mpf(gaps[e].b)
        middle = (low + high) / 2
        if (middle > 0) != mask[e]:
            double_margin = abs(middle) if double_margin is None else max(double_margin, abs(middle))
        if mask[e] and high < -gap_bound:
            rejecting.append(-high)
        elif not mask[e] and low > gap_bound:
            rejecting.append(low)
        if not ((mask[e] and low > gap_bound) or (not mask[e] and high < -gap_bound)):
            settled = False
    if not in_range:
        verdict = "undecided"
    elif rejecting:
        verdict = "rejected"
    elif settled:
        verdict = "reproduces itself"
    else:
        verdict = "undecided"
    return dict(verdict=verdict, flow_in_range=in_range, residual_bound=float(rho),
                cost_bound=float(cost_bound), gap_bound=float(gap_bound), flow_bound=float(flow_bound),
                slope_bound=float(steepest),
                certified_margin=(float(max(rejecting)) if rejecting else None),
                margin=(None if double_margin is None else float(double_margin)))


def run(mu):
    """Every candidate at one dispersion: its record, and the summary of the dispersion."""
    kept, missing, cyclic = candidates()
    records = []
    for bits, mask in kept:
        paths = routes(mask)
        flow, steps, converged = newton(mu, paths)
        verdict = certify(mu, mask, paths, flow)
        if not converged:
            verdict["verdict"] = "undecided"
        records.append(dict(exhibit="witness_certified", mu=mu, subset=bits,
                            links=[witness.ARC_LABELS[e] for e in range(N_LINKS) if mask[e]],
                            n_routes=len(paths), newton_iterations=steps, newton_converged=converged,
                            flow=[float(value) for value in flow], **verdict))
    by_verdict = {name: [r for r in records if r["verdict"] == name]
                  for name in ("rejected", "reproduces itself", "undecided")}
    summary = dict(
        exhibit="witness_certified", mu=mu, digits=WITNESS_DIGITS, n_subsets=(1 << N_LINKS) - 1,
        n_subsets_missing_arrival=missing, n_subsets_cyclic=cyclic, n_candidates=len(records),
        n_rejected=len(by_verdict["rejected"]), n_reproducing=len(by_verdict["reproduces itself"]),
        n_undecided=len(by_verdict["undecided"]),
        reproducing=[r["links"] for r in by_verdict["reproduces itself"]],
        smallest_certified_margin=min((r["certified_margin"] for r in by_verdict["rejected"]),
                                      default=None),
        largest_gap_bound=max(r["gap_bound"] for r in records),
        largest_residual_bound=max(r["residual_bound"] for r in records),
        largest_flow_bound=max(r["flow_bound"] for r in records),
        largest_newton_iterations=max(r["newton_iterations"] for r in records),
        slope_bound=records[0]["slope_bound"], longest_route=LONGEST)
    return summary, records


def main(argv=None):
    exhibit = Exhibit("witness_certified", __doc__.splitlines()[0], networks=False)
    exhibit.parser.set_defaults(dispersions=",".join(str(mu) for mu in WITNESS_DISPERSIONS))
    exhibit.parse(argv)
    exhibit.sink.write_text("")
    written = 0
    for mu in exhibit.dispersions:
        summary, records = run(mu)
        exhibit.emit(summary)
        for record in records:
            exhibit.emit(record)
        written += len(records) + 1
        print(f"mu={mu:<5} candidates={summary['n_candidates']} rejected={summary['n_rejected']} "
              f"reproducing={summary['n_reproducing']} undecided={summary['n_undecided']} "
              f"smallest certified margin={summary['smallest_certified_margin']} "
              f"largest gap bound={summary['largest_gap_bound']:.3e}", flush=True)
    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
