"""Path-based logit SUE on a k-shortest-path set: generation under the rule, and the equilibrium."""
from __future__ import annotations

import unittest

import numpy as np
from helpers import transit_network

from endogenous_sue.network import NetworkArrays
from reproduction.exhibits.pathbased import (
    _continued,
    beckmann_divergence,
    generate_paths,
    solve_pathbased,
)
from tests.test_comparator import _ring_through_zone


class GenerationTest(unittest.TestCase):
    def test_transit_rule_leaves_one_legal_path(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        paths = generate_paths(arrays, arrays.topology(), od, k=32)
        self.assertEqual(paths.n_paths, 1)
        self.assertEqual(list(paths.links), [2, 3, 4])
        self.assertEqual(paths.dropped_parallel, 0)

    def test_ring_has_four_simple_paths_and_no_more(self):
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        paths = generate_paths(arrays, arrays.topology(), od, k=32)
        self.assertEqual(paths.n_paths, 4)
        lengths = sorted(np.diff(paths.offsets).tolist())
        self.assertEqual(lengths, [2, 2, 3, 3])
        # No path enters the origin zone again, which the rule forbids.
        self.assertFalse(np.any(arrays.head[paths.links] == 0))

    def test_k_limits_the_set(self):
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        paths = generate_paths(arrays, arrays.topology(), od, k=2)
        self.assertEqual(paths.n_paths, 2)
        self.assertEqual(sorted(np.diff(paths.offsets).tolist()), [2, 2])


class EquilibriumTest(unittest.TestCase):
    def test_single_path_carries_the_demand(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        paths = generate_paths(arrays, arrays.topology(), od, k=32)
        result = solve_pathbased(arrays, od, 1.0, paths)
        np.testing.assert_allclose(result["x"], [0.0, 0.0, 10.0, 10.0, 10.0], atol=1e-9)
        self.assertEqual(result["status"], "converged")
        self.assertLess(result["own_gap"], 1e-12)

    def test_ring_splits_symmetrically_and_conserves(self):
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        paths = generate_paths(arrays, arrays.topology(), od, k=32)
        result = solve_pathbased(arrays, od, 2.0, paths)
        self.assertEqual(result["status"], "converged")
        x = result["x"]
        # Links 6 and 7 enter the destination from the two symmetric through nodes.
        self.assertAlmostEqual(x[6] + x[7], 5.0, places=9)
        self.assertAlmostEqual(x[6], x[7], places=9)
        self.assertAlmostEqual(result["by_destination"][1].sum(), x.sum(), places=9)
        # The own gap vanishes at the fixed point of the path model.
        self.assertLess(result["own_gap"], 1e-10)

    def test_beckmann_divergence_is_zero_on_the_diagonal_and_positive_off_it(self):
        # The ring's capacities are 1e6, which makes its costs flat at these flows and the divergence
        # zero to machine precision; a congested copy is what the property is about.
        net, od = _ring_through_zone()
        net = dict(net, capacity=np.full(8, 10.0))
        arrays = NetworkArrays.from_dict(net)
        x = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0])
        self.assertEqual(beckmann_divergence(arrays, x, x), 0.0)
        y = np.array([2.5, 0.0, 2.5, 0.0, 0.0, 0.0, 2.5, 2.5])
        self.assertGreater(beckmann_divergence(arrays, x, y), 0.0)


def _stiff_solver(reachable_from_afar, calls):
    """A stand-in for the fixed-point solve: from the far start it converges only at or below
    ``reachable_from_afar``, and from the solution one halving below it always does."""
    def solve_at(sharpness, start):
        calls.append(sharpness)
        near = start[0] == sharpness / 2.0
        converged = sharpness <= reachable_from_afar or near
        return dict(x=np.array([sharpness]), status="converged" if converged else "limit",
                    gap=0.0 if converged else 1e-3, stage="anderson", iterations=1)
    return solve_at


class ContinuationTest(unittest.TestCase):
    """What the path-based solve does where the direct solve stops short of its gap."""

    def test_the_sharpness_is_halved_until_a_solve_converges_and_doubled_back_from_it(self):
        calls = []
        solve_at = _stiff_solver(2.0, calls)
        far = np.array([0.0])
        direct = solve_at(8.0, far)
        result = _continued(solve_at, 8.0, far, direct)
        self.assertEqual(calls, [8.0, 4.0, 2.0, 4.0, 8.0])
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["x"][0], 8.0)
        self.assertEqual(result["stage"], "anderson from 1/4 of the sharpness")

    def test_the_direct_result_stands_where_no_lower_sharpness_converges(self):
        calls = []
        solve_at = _stiff_solver(0.0, calls)
        far = np.array([0.0])
        direct = solve_at(8.0, far)
        self.assertIs(_continued(solve_at, 8.0, far, direct, halvings=2), direct)
        self.assertEqual(calls, [8.0, 4.0, 2.0])

    def test_a_climb_that_ends_no_better_than_the_direct_solve_is_not_returned(self):
        def solve_at(sharpness, start):
            converged = sharpness < 8.0
            return dict(x=np.array([sharpness]), status="converged" if converged else "limit",
                        gap=0.0 if converged else 1e-3, stage="anderson", iterations=1)
        far = np.array([0.0])
        direct = solve_at(8.0, far)
        self.assertIs(_continued(solve_at, 8.0, far, direct), direct)

    def test_a_solve_that_converges_directly_never_enters_the_ladder(self):
        net, od = _ring_through_zone()
        arrays = NetworkArrays.from_dict(net)
        paths = generate_paths(arrays, arrays.topology(), od, k=32)
        result = solve_pathbased(arrays, od, 2.0, paths)
        self.assertEqual(result["status"], "converged")
        self.assertNotIn("of the sharpness", result["stage"])


if __name__ == "__main__":
    unittest.main()
