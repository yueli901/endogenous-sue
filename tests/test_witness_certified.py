"""The certified five-node witness: its candidates are the enumeration's, its loading is the package's,
and its bounds hold where the answer is known."""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from endogenous_sue import witness
from endogenous_sue.loading import load_prepared, prepare_masks

# The suite also runs without pytest (tests/run_tests.py), as on the cluster, so the skip is unittest's.
if importlib.util.find_spec("mpmath") is None:
    raise unittest.SkipTest("mpmath is not installed")
else:
    from mpmath import iv, mp

    from reproduction.exhibits import witness_certified as wc


def _mask(*labels):
    return [label in labels for label in witness.ARC_LABELS]


def test_the_candidates_are_the_subset_enumeration_s():
    kept, missing, cyclic = wc.candidates()
    assert (len(kept), missing, cyclic) == (200, 3583, 312)
    assert len(kept) + missing + cyclic == 2 ** 12 - 1
    topo, od = witness.topology(), witness.demand()
    kept_bits = {bits for bits, _ in kept}
    forced = sum(1 << e for e in wc.ARRIVALS)
    for bits in range(1, 1 << 12):
        if bits & forced != forced:
            continue
        mask = np.array([(bits >> e) & 1 for e in range(12)], dtype=bool)
        try:
            prepare_masks(topo, od, {witness.DESTINATION: mask})
            accepted = True
        except RuntimeError:
            accepted = False
        assert accepted == (bits in kept_bits), bits


def test_the_loading_over_routes_is_the_package_s():
    rng = np.random.default_rng(7)
    kept, _, _ = wc.candidates()
    topo, od = witness.topology(), witness.demand()
    mp.dps = 30
    for _ in range(25):
        _, mask = kept[rng.integers(len(kept))]
        costs = rng.uniform(0.5, 3.0, 12)
        mu = float(rng.choice([0.5, 2.0, 10.0]))
        ours = [float(v) for v in wc.loading(mp, mp.mpf(mu), wc.routes(mask), [mp.mpf(v) for v in costs])]
        theirs = load_prepared(topo, od, mu, costs,
                               prepare_masks(topo, od, {witness.DESTINATION: np.array(mask)}))
        assert np.max(np.abs(np.array(ours) - theirs)) <= 1e-9 * witness.DEMAND


def test_a_single_route_support_is_solved_exactly_and_rejected_on_its_own_cost():
    # One route O->A->D carries all the demand whatever the cost, so its equilibrium is known.
    mask = _mask("O->A", "A->D", "B->D", "C->D")
    paths = wc.routes(mask)
    assert paths == [[0, 3]]
    flow, steps, converged = wc.newton(1.0, paths)
    assert converged
    assert [float(v) for v in flow] == [5000.0, 0, 0, 5000.0] + [0.0] * 8
    verdict = wc.certify(1.0, mask, paths, flow)
    assert verdict["residual_bound"] == 0.0 and verdict["gap_bound"] == 0.0
    # At that flow A->D costs 1 + 0.15 (5000/700)^4 and the other exits 1, so the potential is 1 at B
    # and C, 1.5 at A and 2 at O. O->B is strictly efficient and outside the support, with a gap of 1.
    assert verdict["verdict"] == "rejected"
    assert abs(verdict["certified_margin"] - 1.0) <= 1e-40


def test_the_bounds_hold_against_a_perturbed_flow():
    # A support with three routes, refined to the arithmetic's resolution, is the equilibrium to within
    # far less than the perturbation. The lemma's bounds, evaluated at the perturbed flow, must cover the
    # distance to it, in the flow, in the cost and in every gap.
    mask = _mask("O->A", "O->B", "O->C", "A->D", "B->D", "C->D")
    paths = wc.routes(mask)
    mu = 2.0
    exact, _, converged = wc.newton(mu, paths)
    assert converged
    mp.dps = wc.WITNESS_DIGITS
    shift = [mp.mpf(0)] * 12
    shift[0], shift[1], shift[2] = mp.mpf(3), mp.mpf(-1), mp.mpf(-2)
    shift[3], shift[4], shift[5] = mp.mpf(3), mp.mpf(-1), mp.mpf(-2)
    perturbed = [exact[e] + shift[e] for e in range(12)]
    verdict = wc.certify(mu, mask, paths, perturbed)
    distance = float(mp.sqrt(sum(value ** 2 for value in shift)))
    assert verdict["flow_bound"] >= distance
    exact_cost, perturbed_cost = wc.cost(mp, exact), wc.cost(mp, perturbed)
    cost_change = float(mp.sqrt(sum((a - b) ** 2 for a, b in zip(exact_cost, perturbed_cost))))
    assert verdict["cost_bound"] >= cost_change
    iv.dps = wc.WITNESS_DIGITS
    at_exact = wc.potentials([iv.mpf(v) for v in exact_cost])
    at_perturbed = wc.potentials([iv.mpf(v) for v in perturbed_cost])
    for e in range(12):
        if wc.TAIL[e] == wc.DESTINATION:
            continue
        before = at_exact[wc.TAIL[e]] - at_exact[wc.HEAD[e]]
        after = at_perturbed[wc.TAIL[e]] - at_perturbed[wc.HEAD[e]]
        assert abs(float((before - after).mid)) <= verdict["gap_bound"]


def test_newton_reaches_the_tolerance_and_its_flow_meets_the_double_precision_solve():
    from reproduction.exhibits.witness import _solve_on_masks

    mask = _mask("O->A", "O->B", "O->C", "A->D", "B->D", "C->D", "A->B", "B->C")
    paths = wc.routes(mask)
    topo, od = witness.topology(), witness.demand()
    for mu in (0.5, 10.0):
        flow, steps, converged = wc.newton(mu, paths)
        assert converged and steps <= wc.WITNESS_NEWTON_ITERATIONS
        verdict = wc.certify(mu, mask, paths, flow)
        assert verdict["flow_in_range"] and verdict["gap_bound"] < 1e-30
        double = _solve_on_masks(prepare_masks(topo, od, {witness.DESTINATION: np.array(mask)}), mu, 4000)
        assert np.max(np.abs(np.array([float(v) for v in flow]) - double)) <= 1e-6 * witness.DEMAND
