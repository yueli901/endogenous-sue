"""The sharpness scale and the tau-keyed exhibit plumbing."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from helpers import require_networks, transit_network

from endogenous_sue.config import TAU_EXHIBITS, TAU_GRID
from endogenous_sue.network import NetworkArrays
from endogenous_sue.sharpness import cbar, mu_for, tau_of
from reproduction.exhibits.records import Exhibit

require_networks()


class ScaleTest(unittest.TestCase):
    def test_cbar_is_the_legal_free_flow_trip_cost_on_the_transit_network(self):
        net, od = transit_network()
        arrays = NetworkArrays.from_dict(net)
        # The only legal free-flow route from zone 0 to zone 2 is 0 -> 3 -> 4 -> 2, costing 3 + 3 + 3.
        self.assertAlmostEqual(cbar(arrays.topology(), arrays.fft, od), 9.0, places=12)
        self.assertAlmostEqual(mu_for(18.0, 9.0), 2.0)
        self.assertAlmostEqual(tau_of(2.0, 9.0), 18.0)

    def test_sioux_falls_scale_is_the_declared_value(self):
        from endogenous_sue import corpus
        net, od = corpus.load("SiouxFalls")
        arrays = NetworkArrays.from_dict(net)
        self.assertAlmostEqual(cbar(arrays.topology(), arrays.fft, od), 8.808, places=2)


class TauKeyedExhibitTest(unittest.TestCase):
    def test_tau_exhibit_resolves_declared_sharpness_and_keys_completion_on_it(self):
        self.assertIn("consistency", TAU_EXHIBITS)
        with tempfile.TemporaryDirectory() as directory:
            sink = Path(directory) / "consistency.jsonl"
            exhibit = Exhibit("consistency", "test")
            exhibit.parse(["--networks", "SiouxFalls", "--dispersions", "10", "--out", str(sink)])
            self.assertEqual(exhibit.grid, "tau")
            self.assertEqual(exhibit.cells, [("SiouxFalls", 10.0)])
            resolved = exhibit.dispersions_for("SiouxFalls")
            self.assertEqual(len(resolved), 1)
            self.assertAlmostEqual(resolved[0] * exhibit.sharpness("SiouxFalls"), 10.0, places=9)
            self.assertAlmostEqual(exhibit.grid_value("SiouxFalls", resolved[0]), 10.0)
            self.assertEqual(exhibit.cell_label("SiouxFalls", resolved[0]), "SiouxFalls_tau10")
            exhibit.emit(dict(exhibit="consistency", network="SiouxFalls", mu=resolved[0]))
            row = json.loads(sink.read_text().splitlines()[-1])
            self.assertAlmostEqual(row["tau"], 10.0)
            self.assertAlmostEqual(row["cbar"], exhibit.sharpness("SiouxFalls"))
            self.assertEqual(exhibit.completed, {("SiouxFalls", 10.0)})
            self.assertEqual(exhibit.pending, [])

    def test_the_grid_covers_every_tier_network_in_full(self):
        from endogenous_sue.config import CERTIFICATE_TIER, CONSISTENCY_CELLS
        for network in CERTIFICATE_TIER:
            declared = sorted(tau for name, tau in CONSISTENCY_CELLS if name == network)
            self.assertEqual(declared, sorted(TAU_GRID))


if __name__ == "__main__":
    unittest.main()
