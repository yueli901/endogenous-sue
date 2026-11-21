"""The user equilibrium restricted to the free-flow support, the test of the exclusion error's hypothesis.

The theorem on the exclusion error of the free-flow support says that its fixed-support equilibrium
converges, as the sensitivity grows, to the user equilibrium restricted to the paths of that support,
and that this differs from the user equilibrium when no user-equilibrium flow is feasible on the
support. A flow's split by destination is not unique, so the test is the restricted equilibrium itself:
its relative gap at its own cost, measured against the shortest paths of the destination graphs, is
positive if and only if no user-equilibrium flow is feasible on the support (the proposition on the
relative gap).

Per network, one restricted equilibrium by the conjugate Frank-Wolfe of the deterministic anchor, with
the direction kept inside each destination's free-flow support and the gap measured within it, to the
anchor's relative gap. Its relative gap against the unrestricted shortest paths is the quantity tested,
and its total cost is read beside the anchor's. Nothing depends on the sharpness. The cell is filed under
the sharpest grid value, the end of the grid the restricted equilibrium is the limit of. The scale
network is read under its data convention, which leaves every tier network unchanged.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import corpus
from endogenous_sue.config import UE_RELATIVE_GAP
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import active_for_dest
from reproduction.exhibits.comparator import flow_distances
from reproduction.exhibits.deterministic import cached_ue, solve_ue
from reproduction.exhibits.records import Exhibit


def free_flow_supports(topo, od, fft) -> np.ndarray:
    """The free-flow support of every demanded destination, one link mask per zone."""
    potential = potentials(topo, fft)
    support = np.zeros((topo.n_zones, topo.n_links), dtype=bool)
    for d in range(topo.n_zones):
        if od[:, d].sum() > 0.0:
            support[d] = active_for_dest(topo, potential[:, d], d)
    return support


def main(argv=None):
    exhibit = Exhibit("restricted_ue", __doc__.splitlines()[0], loader=corpus.load_with_through_cost)
    exhibit.parse(argv)
    exhibit.preflight()
    written = 0

    for name in exhibit.networks:
        net, od = corpus.load_with_through_cost(name)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        print(f"\n{name}  links={arrays.n_links} zones={arrays.n_zones}", flush=True)
        for mu in exhibit.dispersions_for(name):
            report = exhibit.progress_for(name, mu)
            started = time.perf_counter()
            report("deterministic anchor")
            ue = cached_ue(net, od, name, exhibit.cache_root, progress=report)
            ue_total = float(np.dot(ue["cost"], ue["x"]))
            support = free_flow_supports(topo, od, arrays.fft)
            report("the equilibrium restricted to the free-flow support")
            restricted = solve_ue(net, od, relative_gap=UE_RELATIVE_GAP, progress=report,
                                  support=support)
            restricted_total = float(np.dot(restricted["cost"], restricted["x"]))
            record = dict(exhibit="restricted_ue", network=name, mu=mu, n_nodes=arrays.n_nodes,
                          n_zones=arrays.n_zones, n_links=arrays.n_links,
                          support_links=int(support.sum()),
                          ue_relative_gap=ue["relative_gap"], ue_source=ue["source"],
                          ue_total_cost=ue_total,
                          restricted_relative_gap=restricted["relative_gap"],
                          restricted_converged=restricted["converged"],
                          restricted_iterations=restricted["iterations"],
                          restricted_seconds=restricted["seconds"],
                          restricted_cut_transit=restricted["cut_transit"],
                          restricted_gap_to_ue=restricted["unrestricted_relative_gap"],
                          restricted_total_cost=restricted_total,
                          restricted_total_over_ue=restricted_total / max(ue_total, 1e-30) - 1.0)
            record.update({f"restricted_vs_ue_{key}": value
                           for key, value in flow_distances(arrays, restricted["x"], ue["x"]).items()})
            record["seconds"] = time.perf_counter() - started
            exhibit.emit(record)
            written += 1
            print(f"  restricted equilibrium: own gap {restricted['relative_gap']:.2e} in "
                  f"{restricted['iterations']} iterations, relative gap against the destination graphs "
                  f"{record['restricted_gap_to_ue']:.4e}, total cost over the anchor "
                  f"{record['restricted_total_over_ue']:.4e}", flush=True)

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
