"""The full-graph comparator under the destination rule.

Each test fixes something the first submission got wrong or never checked: the screen counted walks
through centroids that no support admits, the value recursion let them in while the propagation threw
their flow away, and the gap of a flow against the full-graph model was never a reported quantity.
"""
from __future__ import annotations

import unittest

import numpy as np
from helpers import transit_network

from endogenous_sue.config import FULL_GRAPH_TOLERANCE
from endogenous_sue.costs import bpr_cost, bpr_integral
from endogenous_sue.equilibrium import SupportRule, solve
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import excess_margin, exclusion_margin
from reproduction.exhibits.comparator import (
    entropy_gap,
    flow_distances,
    full_graph_gap,
    full_graph_loading,
    screen,
    solve_msa,
    spectral_radius,
    tilted_constant,
    well_posed_threshold,
)


def _ring_through_zone():
    """Two through nodes joined both ways, each with a zero-cost connector pair to zone one.

    With transit permitted, zone one sits on a zero-cost two-cycle with each through node and the
    radius is at least one at every dispersion. With transit blocked, the only cycle is the through
    pair, whose radius is ``exp(-mu)``.
    """
    tail = np.array([1, 3, 1, 4, 3, 4, 3, 4])
    head = np.array([3, 1, 4, 1, 4, 3, 2, 2])
    fft = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    net = dict(tail=tail, head=head, fft=fft, capacity=np.full(8, 1e6), b=np.full(8, 0.15),
               power=np.full(8, 4.0), n_nodes=4, n_zones=2, first_thru=3)
    od = np.zeros((2, 2))
    od[0, 1] = 5.0
    return net, od


class ScreenTest(unittest.TestCase):
    def test_blocked_transit_removes_the_centroid_cycle(self):
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        self.assertTrue(topo.no_thru)
        result = screen(arrays, topo, od, arrays.fft, 1.0)
        self.assertGreaterEqual(result["radius_global"], 1.0 - 1e-9)
        self.assertAlmostEqual(result["radius_rule"], np.exp(-1.0), places=6)
        self.assertEqual(result["screen_rule"], "transit blocked")
        self.assertTrue(result["well_posed"])

    def test_permitted_transit_keeps_the_cycle(self):
        net, od = _ring_through_zone()
        net = dict(net, first_thru=1)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        self.assertFalse(topo.no_thru)
        result = screen(arrays, topo, od, arrays.fft, 1.0)
        self.assertGreaterEqual(result["radius_rule"], 1.0 - 1e-9)
        self.assertFalse(result["well_posed"])
        self.assertTrue(result["screen_exact"])
        # The no-transit sensitivity is the blocked value regardless of the header.
        self.assertAlmostEqual(result["radius_no_transit"], np.exp(-1.0), places=6)

    def test_threshold_is_where_the_rule_radius_crosses_one(self):
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        # exp(-mu) < 1 for every positive mu, so the threshold is the lower end of the search.
        self.assertAlmostEqual(well_posed_threshold(arrays, topo, od, arrays.fft, 5.0, low=0.01), 0.01)

    def test_keep_mask_restricts_the_matrix(self):
        tail = np.array([0, 1, 1, 2])
        head = np.array([1, 0, 2, 1])
        cost = np.array([1.0, 1.0, 2.0, 2.0])
        full = spectral_radius(tail, head, cost, 1.0, 3)
        only_first = spectral_radius(tail, head, cost, 1.0, 3, keep=np.array([True, True, False, False]))
        self.assertAlmostEqual(only_first, np.exp(-1.0), places=6)
        self.assertGreater(full, only_first)


class LoadingTest(unittest.TestCase):
    def test_no_flow_enters_a_foreign_centroid_when_transit_is_blocked(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        y, lost, _ = full_graph_loading(arrays, topo, od, 1.0, arrays.fft)
        self.assertIsNotNone(y)
        # Link index 0 enters zone one, a foreign centroid for the demand to zone two.
        self.assertEqual(y[0], 0.0)
        self.assertAlmostEqual(lost, 0.0, places=8)
        # Every unit of demand arrives: the legal route carries all of it.
        self.assertAlmostEqual(y[2], 10.0, places=8)

    def test_gap_vanishes_at_the_full_graph_equilibrium(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        solved = solve_msa(net, od, 1.0)
        self.assertEqual(solved["status"], "converged")
        report = full_graph_gap(arrays, topo, od, 1.0, solved["x"])
        self.assertLess(report["gap"], 1e-12)
        self.assertLess(report["residual_2"], 1e-6)

    def test_gap_is_the_beckmann_divergence_and_nonnegative(self):
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        x = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0])
        report = full_graph_gap(arrays, topo, od, 2.0, x)
        w = report["w"]
        expected = float(np.sum(bpr_integral(w, arrays.fft, arrays.cap, arrays.b, arrays.power)
                                - bpr_integral(x, arrays.fft, arrays.cap, arrays.b, arrays.power)
                                - arrays.cost(x) * (w - x)))
        self.assertAlmostEqual(report["gap"], expected, places=12)
        self.assertGreaterEqual(report["gap"], 0.0)

    def test_bpr_integral_differentiates_to_the_cost(self):
        fft, cap, b, power = np.array([2.0]), np.array([100.0]), np.array([0.15]), np.array([4.0])
        x = np.array([37.0])
        h = 1e-4
        numeric = (bpr_integral(x + h, fft, cap, b, power)
                   - bpr_integral(x - h, fft, cap, b, power)) / (2 * h)
        self.assertAlmostEqual(float(numeric[0]), float(bpr_cost(x, fft, cap, b, power)[0]), places=6)


class EntropyGapTest(unittest.TestCase):
    def test_entropy_gap_is_nonnegative_and_falls_with_dispersion(self):
        # The ring: both through nodes sit at equal potential, so the ring links are tied, excluded from
        # the strict support and present in the full graph. The restricted and full-graph choices then
        # differ at both through nodes by an amount that vanishes as the dispersion grows.
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        gaps = {}
        for mu in (1.0, 4.0):
            fixed = solve(net, od, mu, rule=SupportRule.FIXED)
            self.assertTrue(fixed.converged)
            report = entropy_gap(arrays, topo, od, mu, fixed.x, potentials(topo, arrays.fft))
            self.assertIsNotNone(report["gap"])
            self.assertGreaterEqual(report["gap"], 0.0)
            self.assertEqual(report["unsupported"], 0)
            gaps[mu] = report["gap"]
        self.assertGreater(gaps[1.0], 0.0)
        self.assertLess(gaps[4.0], gaps[1.0])

    def test_entropy_gap_vanishes_where_the_restriction_excludes_nothing(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        fixed = solve(net, od, 1.0, rule=SupportRule.FIXED)
        report = entropy_gap(arrays, topo, od, 1.0, fixed.x, potentials(topo, arrays.fft))
        self.assertAlmostEqual(report["gap"], 0.0, places=12)


def _tied_detour():
    """Two equal routes to the destination, a link between them, and a link that leads away.

    Zones one and two, through nodes three to five. Nodes three and four are each one link from the
    destination at cost one, so the link from three to four is tied: its gap is zero and its cost is
    one half. The link from three to five leads to a node three away from the destination, so it is
    strictly excluded, with gap minus two and cost one.
    """
    net = dict(tail=np.array([1, 1, 3, 4, 3, 3, 5]), head=np.array([3, 4, 2, 2, 4, 5, 3]),
               fft=np.array([1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 2.0]), capacity=np.full(7, 1e6),
               b=np.full(7, 0.15), power=np.full(7, 4.0), n_nodes=5, n_zones=2, first_thru=3)
    od = np.zeros((2, 2))
    od[0, 1] = 10.0
    return net, od


#: A band below zero restricts the margin to links with a negative gap, the set it ran over until
#: 2026-11-16.
STRICTLY_EXCLUDED_ONLY = -np.finfo(float).tiny


class MarginTest(unittest.TestCase):
    def test_the_strictly_excluded_part_dominates_the_exclusion_margin_and_the_smallest_cost(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        cost = arrays.fft
        pot = potentials(topo, cost)
        excess = excess_margin(topo, pot, cost, od, tolerance=STRICTLY_EXCLUDED_ONLY)
        exclusion = exclusion_margin(topo, pot, od)
        if np.isfinite(excess):
            self.assertGreaterEqual(excess, exclusion - 1e-12)
            self.assertGreaterEqual(excess, cost[cost > 0].min() - 1e-12)
        else:
            self.assertFalse(np.isfinite(exclusion))

    def test_a_tied_link_counts_with_its_own_cost_as_its_excess(self):
        net, od = _tied_detour()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        cost = arrays.fft
        pot = potentials(topo, cost)
        # The walk through the tied link costs one half more than the shortest path. The walk through
        # the strictly excluded link costs its own cost plus the two it climbs: three.
        self.assertAlmostEqual(excess_margin(topo, pot, cost, od, tolerance=STRICTLY_EXCLUDED_ONLY), 3.0)
        self.assertAlmostEqual(excess_margin(topo, pot, cost, od), 0.5)

    def test_the_margin_never_exceeds_its_strictly_excluded_part_nor_falls_below_the_smallest_cost(self):
        for net, od in (transit_network(), _tied_detour(), _ring_through_zone()):
            arrays = NetworkArrays.from_dict(net)
            topo = arrays.topology()
            cost = arrays.fft
            pot = potentials(topo, cost)
            margin = excess_margin(topo, pot, cost, od)
            self.assertLessEqual(margin, excess_margin(topo, pot, cost, od,
                                                       tolerance=STRICTLY_EXCLUDED_ONLY))
            if np.isfinite(margin):
                self.assertGreaterEqual(margin, cost[cost > 0].min() - 1e-9)


class ConstantTest(unittest.TestCase):
    def test_tilted_constant_is_at_least_the_node_count_and_infinite_past_the_screen(self):
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        k = tilted_constant(arrays, topo, od, arrays.fft, 1.0)
        # Z' is at least one (the shortest path alone), so K is at least (|N| - 1).
        self.assertGreaterEqual(k, arrays.n_nodes - 1)
        permitted = dict(net, first_thru=1)
        arrays_p = NetworkArrays.from_dict(permitted)
        self.assertEqual(tilted_constant(arrays_p, arrays_p.topology(), od, arrays_p.fft, 1.0),
                         float("inf"))

    def test_flow_distances_are_symmetric_in_the_product_term(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        x = np.array([0.0, 0.0, 10.0, 10.0, 10.0])
        y = np.array([0.0, 0.0, 9.0, 9.0, 9.0])
        forward, backward = flow_distances(arrays, x, y), flow_distances(arrays, y, x)
        self.assertAlmostEqual(forward["product_gap"], backward["product_gap"])
        self.assertAlmostEqual(forward["cost_l2"], backward["cost_l2"])


if __name__ == "__main__":
    unittest.main()


class DualSolverTest(unittest.TestCase):
    def test_exact_loading_matches_the_iterative_one_where_both_converge(self):
        from reproduction.exhibits.comparator import exact_loading
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        y_iterative, lost, _ = full_graph_loading(arrays, topo, od, 2.0, arrays.fft)
        y_exact, surplus = exact_loading(arrays, topo, od, 2.0, arrays.fft)
        np.testing.assert_allclose(y_exact, y_iterative, atol=1e-9)
        self.assertTrue(np.isfinite(surplus))

    def test_dual_solver_reaches_the_full_graph_equilibrium_with_a_vanishing_own_gap(self):
        from reproduction.exhibits.comparator import solve_full_graph
        net, od = _ring_through_zone()
        net = dict(net, capacity=np.full(8, 10.0))
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        solved = solve_full_graph(net, od, 2.0)
        self.assertEqual(solved["status"], "converged", solved["message"])
        self.assertLessEqual(solved["gap"], FULL_GRAPH_TOLERANCE)
        report = full_graph_gap(arrays, topo, od, 2.0, solved["x"])
        self.assertLess(report["gap"], 1e-6)
        self.assertLess(report["residual_2"],
                        FULL_GRAPH_TOLERANCE * max(np.linalg.norm(solved["x"]), 1.0))

    def test_exact_loading_refuses_an_ill_posed_cost(self):
        from reproduction.exhibits.comparator import exact_loading
        net, od = _ring_through_zone()
        net = dict(net, first_thru=1)
        arrays = NetworkArrays.from_dict(net)
        flow, surplus = exact_loading(arrays, arrays.topology(), od, 1.0, arrays.fft)
        self.assertTrue(flow is None or not np.all(np.isfinite(flow)) or not np.isfinite(surplus))


def _detour_network():
    """A unique cheapest route of cost two, a detour of cost six, a dearer parallel link and a cycle.

    Zone one enters at node three, zone two is reached from node four. The link from three to four
    exists twice, at costs two and five, and four leads back to three, so the full graph is cyclic and
    a matrix built naively from the link list would add the two parallel costs together.
    """
    tail = np.array([1, 3, 3, 4, 3, 5, 4])
    head = np.array([3, 4, 4, 2, 5, 4, 3])
    fft = np.array([0.0, 2.0, 5.0, 0.0, 3.0, 3.0, 2.0])
    net = dict(tail=tail, head=head, fft=fft, capacity=np.full(7, 1e6), b=np.full(7, 0.15),
               power=np.full(7, 4.0), n_nodes=5, n_zones=2, first_thru=3)
    od = np.zeros((2, 2))
    od[0, 1] = 5.0
    return net, od


def _unscaled_loading(arrays, topo, od, mu, cost):
    """The loading by dense solves on the weight matrix itself, with nothing divided out."""
    from reproduction.exhibits.comparator import destination_rule
    rule, n = destination_rule(topo), arrays.n_nodes
    flow, surplus = np.zeros(arrays.n_links), 0.0
    for d in range(arrays.n_zones):
        demand = od[:, d]
        if demand.sum() <= 0.0:
            continue
        keep = np.flatnonzero(rule.allowed(d))
        tail, head, weight = arrays.tail[keep], arrays.head[keep], np.exp(-mu * cost[keep])
        matrix = np.zeros((n, n))
        np.add.at(matrix, (tail, head), weight)
        system = np.eye(n) - matrix
        z = np.linalg.solve(system, np.eye(n)[d])
        origins = np.flatnonzero(demand > 0.0)
        rhs = np.zeros(n)
        rhs[origins] = demand[origins] / z[origins]
        visits = z * np.linalg.solve(system.T, rhs)
        flow[keep] += visits[tail] * weight * z[head] / z[tail]
        surplus += float(np.dot(demand[origins], np.log(z[origins])))
    return flow, surplus / mu


class ScalingTest(unittest.TestCase):
    """The walk sums are solved with the shortest-path weight divided out (2026-11-13).

    Undivided, the sum from an origin is of the order of ``exp(-mu pi)`` and is zero in double
    precision once ``mu pi`` passes about seven hundred, so a sharp, well-posed cell was reported as
    undefined. The division is a similarity, so it may change the range and nothing else.
    """

    def test_the_scaled_solve_returns_the_unscaled_loading_where_that_is_in_range(self):
        from reproduction.exhibits.comparator import exact_loading
        for net, od in (_detour_network(), _ring_through_zone(), transit_network()):
            arrays = NetworkArrays.from_dict(net)
            topo = arrays.topology()
            for mu in (0.5, 1.0, 3.0):
                if not screen(arrays, topo, od, arrays.fft, mu)["well_posed"]:
                    continue
                flow, surplus = exact_loading(arrays, topo, od, mu, arrays.fft)
                reference, reference_surplus = _unscaled_loading(arrays, topo, od, mu, arrays.fft)
                np.testing.assert_allclose(flow, reference, rtol=1e-12, atol=1e-12)
                self.assertAlmostEqual(surplus, reference_surplus, places=10)

    def test_a_sharp_cell_whose_walk_sum_underflows_is_loaded_onto_its_cheapest_route(self):
        from reproduction.exhibits.comparator import exact_loading
        net, od = _detour_network()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        mu = 500.0
        self.assertEqual(np.exp(-mu * 2.0), 0.0, "the unscaled walk sum is still in range")
        self.assertTrue(screen(arrays, topo, od, arrays.fft, mu)["well_posed"])
        flow, surplus = exact_loading(arrays, topo, od, mu, arrays.fft)
        self.assertIsNotNone(flow)
        self.assertTrue(np.all(np.isfinite(flow)))
        # All five units take the cheap link and arrive, and nothing measurable takes the detour, the
        # dear parallel link or the way back.
        np.testing.assert_allclose(flow, [5.0, 5.0, 0.0, 5.0, 0.0, 0.0, 0.0], atol=1e-12)
        # The surplus tends to minus the demand times the cheapest cost.
        self.assertAlmostEqual(surplus, -10.0, places=9)

    def test_the_scaling_cost_takes_the_cheaper_parallel_link_and_crosses_zero_cost_links(self):
        from reproduction.exhibits.comparator import _cheapest_parallel, _cost_to
        net, _ = _detour_network()
        arrays = NetworkArrays.from_dict(net)
        single = _cheapest_parallel(arrays.tail, arrays.head, arrays.fft)
        self.assertEqual(single.tolist(), [True, True, False, True, True, True, True])
        cost_to = _cost_to(arrays.tail[single], arrays.head[single], arrays.fft[single], 1,
                           arrays.n_nodes)
        np.testing.assert_array_equal(cost_to, potentials(arrays.topology(), arrays.fft)[:, 1])
        np.testing.assert_array_equal(cost_to, [2.0, 0.0, 2.0, 0.0, 3.0])

    def test_the_tilted_constant_is_finite_where_the_unscaled_product_was_zero_times_infinity(self):
        net, od = _detour_network()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        moderate = tilted_constant(arrays, topo, od, arrays.fft, 3.0)
        sharp = tilted_constant(arrays, topo, od, arrays.fft, 500.0)
        self.assertTrue(np.isfinite(moderate) and np.isfinite(sharp))
        # As the dispersion grows only the cheapest route remains: its walk sum is one, its
        # length-weighted sum is its three links, and the constant tends to 3 + (|N| - 1).
        self.assertAlmostEqual(sharp, 3.0 + (arrays.n_nodes - 1), places=9)
        self.assertGreaterEqual(moderate, sharp)


class NewtonStageTest(unittest.TestCase):
    """The reference solver finishes by Newton-Krylov where its accelerated iteration stops short.

    Added 2026-11-13. On Berlin-Friedrichshain at tau 100 the accelerated iteration converged on one
    loading and stalled on another that differed from it in the sixteenth digit, and the dual program
    did not recover it.
    """

    def _problem(self):
        # The detour network with tight capacities: the cheap link congests, so the loading moves
        # with the flow and the free-flow loading is not the fixed point.
        from reproduction.exhibits.comparator import exact_loading
        net, od = _detour_network()
        net = dict(net, capacity=np.full(7, 3.0))
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()

        def loading(cost):
            return exact_loading(arrays, topo, od, 0.5, cost)

        variable = (arrays.b > 0.0) & (arrays.fft > 0.0)
        start, _ = loading(arrays.fft)
        return arrays, loading, variable, start

    def test_a_run_given_no_accelerated_step_is_finished_by_the_newton_stage(self):
        from reproduction.exhibits.comparator import solve_fixed_point
        arrays, loading, variable, start = self._problem()
        full = solve_fixed_point(arrays, loading, variable, start, FULL_GRAPH_TOLERANCE)
        self.assertEqual((full["status"], full["stage"]), ("converged", "anderson"))
        self.assertEqual(full["newton_iterations"], 0)
        short = solve_fixed_point(arrays, loading, variable, start, FULL_GRAPH_TOLERANCE,
                                  max_iterations=0)
        self.assertEqual((short["status"], short["stage"]), ("converged", "anderson+newton"))
        self.assertLessEqual(short["gap"], FULL_GRAPH_TOLERANCE)
        self.assertGreater(short["newton_iterations"], 0)
        self.assertEqual(short["polish_iterations"], 0, "the dual program ran although Newton converged")
        np.testing.assert_allclose(short["x"], full["x"], rtol=1e-5, atol=1e-5)

    def test_the_newton_stage_returns_its_best_point_when_the_map_stops_being_defined(self):
        from reproduction.exhibits.comparator import _newton_finish
        arrays, loading, _, start = self._problem()
        calls = [0]

        def apply(x):
            calls[0] += 1
            if calls[0] > 3:
                return None
            return loading(arrays.cost(np.maximum(x, 0.0)))[0]

        x, gap, _ = _newton_finish(apply, start, FULL_GRAPH_TOLERANCE)
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertTrue(np.isfinite(gap))
        reference = loading(arrays.cost(np.maximum(x, 0.0)))[0]
        self.assertAlmostEqual(gap, float(np.linalg.norm(x - reference) / np.linalg.norm(x)), places=12)
