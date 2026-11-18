"""The tie split the regime table reports at the deterministic equilibrium."""
from __future__ import annotations

import unittest

import numpy as np
from helpers import transit_network

from endogenous_sue.config import TIE_TOLERANCE
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from reproduction.exhibits.certificate_sweep import tie_inventory
from reproduction.exhibits.regimes import _strict, _strict_tie_free, deterministic_ties, ties_at_flow


def doorstep_network():
    """One tie that no cost can resolve and one that only equal free-flow times produce.

    Nodes one and two are zones, three to seven are road nodes. Nodes four and five each carry a
    zero-cost arrival connector into zone two, so both sit at potential zero toward it at every cost,
    and the road link from four to five is tied persistently. Nodes six and seven reach those two
    along links of equal free-flow time, so the link from six to seven is tied at free flow and would
    resolve as soon as either of those links carried flow.
    """
    net = dict(tail=np.array([1, 3, 3, 4, 4, 5, 6, 7, 6]), head=np.array([3, 4, 5, 5, 2, 2, 4, 5, 7]),
               fft=np.array([0.0, 2.0, 3.0, 1.0, 0.0, 0.0, 4.0, 4.0, 1.0]),
               capacity=np.full(9, 1e6), b=np.full(9, 0.15), power=np.full(9, 4.0),
               n_nodes=7, n_zones=2, first_thru=3)
    od = np.zeros((2, 2))
    od[0, 1] = 10.0
    return net, od


def _ties(net, od):
    arrays = NetworkArrays.from_dict(net)
    topo = arrays.topology()
    potential = potentials(topo, arrays.fft)
    return (deterministic_ties(topo, od, potential, arrays.fft, TIE_TOLERANCE),
            tie_inventory(topo, od, potential, arrays.fft, TIE_TOLERANCE))


class DeterministicTiesTest(unittest.TestCase):
    def test_a_doorstep_tie_is_persistent_and_an_equal_time_tie_is_not(self):
        ties, inventory = _ties(*doorstep_network())
        self.assertEqual(ties["ue_tied_pairs"], 2)
        self.assertEqual(ties["ue_persistent_tied_pairs"], 1)
        # The untied pairs are the four links into the two doorstep nodes, at gaps 2, 2, 4 and 4.
        self.assertEqual(ties["ue_untied_margin"], 2.0)
        self.assertEqual(ties["ue_tied_min_free_flow_cost"], 1.0)
        # Same gating as the inventory every certified cell is counted with.
        self.assertEqual(ties["ue_tied_pairs"], inventory["n_tied_pairs"])

    def test_no_tie_is_recorded_as_absence_and_not_as_a_zero_cost(self):
        ties, inventory = _ties(*transit_network())
        self.assertEqual(ties["ue_tied_pairs"], 0)
        self.assertEqual(ties["ue_persistent_tied_pairs"], 0)
        self.assertIsNone(ties["ue_tied_min_free_flow_cost"])
        self.assertEqual(ties["ue_untied_margin"], 3.0)
        self.assertEqual(inventory["n_tied_pairs"], 0)

    def test_a_destination_without_demand_contributes_nothing(self):
        net, od = doorstep_network()
        ties, _ = _ties(net, np.zeros_like(od))
        self.assertEqual(ties["ue_tied_pairs"], 0)
        self.assertEqual(ties["ue_persistent_tied_pairs"], 0)
        self.assertIsNone(ties["ue_untied_margin"])
        self.assertIsNone(ties["ue_tied_min_free_flow_cost"])


class CellTiesTest(unittest.TestCase):
    def test_the_split_at_a_cell_is_taken_at_that_cells_own_cost(self):
        net, od = doorstep_network()
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        # No flow: the cost is free flow, so both ties stand and one of them is persistent.
        self.assertEqual(ties_at_flow(arrays, topo, od, np.zeros(arrays.n_links)), (2, 1))
        # Flow on one of the two equal-time links breaks the tie between them and leaves the
        # doorstep tie, which no cost can break.
        loaded = np.zeros(arrays.n_links)
        loaded[6] = 1e6
        self.assertEqual(ties_at_flow(arrays, topo, od, loaded), (1, 1))

    def test_a_strict_cell_with_ties_is_strict_and_is_not_tie_free(self):
        strict = dict(certified=True, kind="strict")
        self.assertTrue(_strict(strict))
        self.assertTrue(_strict_tie_free(strict, 0))
        self.assertFalse(_strict_tie_free(strict, 57))
        self.assertFalse(_strict(dict(certified=True, kind="relaxed")))
        self.assertFalse(_strict(dict(certified=False, kind="strict")))
        self.assertFalse(_strict({}))


if __name__ == "__main__":
    unittest.main()
