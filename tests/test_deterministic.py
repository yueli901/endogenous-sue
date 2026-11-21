"""The Frank-Wolfe deterministic equilibrium, the anchor of the comparison."""
from __future__ import annotations

import unittest

import numpy as np
from helpers import require_networks, transit_network

from endogenous_sue.config import COST_MINIMAL_TOLERANCE
from endogenous_sue.network import NetworkArrays
from reproduction.exhibits.deterministic import shortest_path_direction, solve_ue

require_networks()

from endogenous_sue import corpus  # noqa: E402


class DirectionTest(unittest.TestCase):
    def test_direction_conserves_demand_and_respects_the_transit_rule(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        from endogenous_sue.shortestpath import potentials
        direction, cut = shortest_path_direction(arrays, topo, od, arrays.fft,
                                                 potentials(topo, arrays.fft))
        self.assertFalse(cut)
        into_destination = direction[2][arrays.head == 2].sum()
        self.assertAlmostEqual(into_destination, 10.0, places=9)
        # Link 0 enters zone one, a foreign centroid: no deterministic flow may use it.
        self.assertEqual(direction[2][0], 0.0)


class EquilibriumTest(unittest.TestCase):
    def test_wardrop_holds_to_the_gap_on_sioux_falls(self):
        net, od = corpus.load("SiouxFalls")
        arrays = NetworkArrays.from_dict(net)
        result = solve_ue(net, od, relative_gap=1e-5, max_iterations=4000)
        self.assertLessEqual(result["relative_gap"], 1e-5)
        self.assertTrue(result["converged"])
        self.assertFalse(result["cut_transit"])
        # Flow conservation: every destination receives its demand.
        for d in range(arrays.n_zones):
            arriving = result["by_destination"][d][arrays.head == d].sum()
            self.assertAlmostEqual(arriving, float(od[:, d].sum()), places=6)
        # Wardrop: flow off the shortest-path subgraph is small relative to the demand, at the scale
        # the gap allows (the gap bounds the cost-weighted mass off the shortest paths).
        potential = result["potential"]
        cost = result["cost"]
        off_path_cost = 0.0
        for d in range(arrays.n_zones):
            column = potential[:, d]
            slack = column[arrays.tail] - cost - column[arrays.head]
            off = np.abs(slack) > 1e-6 * np.maximum(1.0, np.abs(column[arrays.tail]))
            off_path_cost += float(np.dot(np.abs(slack[off]), result["by_destination"][d][off]))
        self.assertLessEqual(off_path_cost, 1e-5 * result["x"].dot(cost) * 1.01 + COST_MINIMAL_TOLERANCE)

    def test_single_route_network_loads_everything_on_it(self):
        net, od = transit_network()
        result = solve_ue(net, od, relative_gap=1e-9, max_iterations=50)
        np.testing.assert_allclose(result["x"], [0.0, 0.0, 10.0, 10.0, 10.0], atol=1e-9)
        self.assertEqual(result["iterations"], 1)


if __name__ == "__main__":
    unittest.main()
