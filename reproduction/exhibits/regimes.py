"""The regime table: where each network sits in the phase picture.

Per network of the certificate tier, one deterministic user equilibrium (Frank-Wolfe to the declared
gap) and three quantities read off it. The smallest potential gap over eligible links at its cost,
which is the isolation margin whose positivity is the hypothesis of the strict-existence theorem
(proof14, Theorem C): zero means a tie at the deterministic limit, where that theorem is silent. The
share of the deterministic flow on links the free-flow support excludes, which is nonzero exactly when
the free-flow support is asymptotically inconsistent (Theorem D). And the excess margin at the
deterministic cost, the limiting decay rate of the consistency bound.

Where the deterministic equilibrium is tied, the ties are counted and split: a tie whose two ends
sit at potential zero holds at every cost, and the theorem that replaces Theorem C there (proof14,
Corollary H2) says different things about such ties and about the others.

Per dispersion of the corpus grid, two verdicts already deposited elsewhere are set beside those:
whether the certificate sweep returned a strict, tie-free equilibrium at that cell, and whether the
free-flow screen admits the full-graph model there. The smallest dispersion of the first kind is the
empirical strict threshold, the smallest of the second the full-graph threshold, and the table reports
which comes first on each network.

A network whose deterministic equilibrium carries persistent ties can never be tie-free, and
Corollary H2 says its sharp cells are strict all the same. So each cell also records how many of the
ties at its certified cost are persistent, and each network the sharpness values at which a strict
equilibrium was certified whatever ties its cost carries, beside the tie-free threshold and not in
place of it.

The deterministic quantities are computed once per network and repeated on each of its rows, so that
every row is self-contained.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import corpus
from endogenous_sue.config import COMPARATOR_REVISION, MARGIN_REVISION, TIE_TOLERANCE
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import (active_for_dest, eligible_links, excess_margin,
                                       isolation_margin, structural_ties)
from reproduction.exhibits.certificate_sweep import tie_inventory
from reproduction.exhibits.consistency import certified_flow
from reproduction.exhibits.deterministic import cached_ue
from reproduction.exhibits.records import Exhibit, load_records


def _verdicts(name: str):
    """What the tau-keyed certificate and screen sinks say about one network, keyed by sharpness."""
    certificate = {}
    for record in load_records("certificate_tau"):
        if record.get("network") == name and record.get("tau") is not None:
            certificate[float(record["tau"])] = record
    screen = {}
    for record in load_records("screen"):
        if record.get("network") == name and record.get("tau") is not None:
            screen[float(record["tau"])] = record
    return certificate, screen


def ties_at_flow(arrays, topo, od, x):
    """Tied pairs at a flow's own cost and how many of them are persistent.

    The first count is the inventory's, under the package's eligibility rule. The second is the split
    the deterministic equilibrium is reported with, taken at this cost instead.
    """
    cost = arrays.cost(x)
    potential = potentials(topo, cost)
    tied = tie_inventory(topo, od, potential, cost, TIE_TOLERANCE)["n_tied_pairs"]
    split = deterministic_ties(topo, od, potential, arrays.fft, TIE_TOLERANCE)
    return tied, split["ue_persistent_tied_pairs"]


def _ties_at(name, tau, arrays, topo, od):
    """The tie counts at the deposited certified flow of one cell. The deposited `n_tied_pairs` is
    vacuous on all-zone networks and is not read. None where no certified flow is deposited for this
    sharpness."""
    x, _ = certified_flow(name, tau, sink="certificate_tau", grid="tau")
    if x is None:
        return None
    return ties_at_flow(arrays, topo, od, x)


def deterministic_ties(topo, od, potential, free_flow_cost, tolerance):
    """Ties at one cost, split by whether a change of cost can resolve them.

    A tie is persistent when its gap is zero at every cost. One case can be read off a single
    potential, and it is the one counted: both ends at potential exactly zero. Such a node reaches the
    destination along links of zero cost. Assumption 1 gives every road link a positive cost, so those
    links are connectors of constant cost, the node stays at zero whatever the road links cost, and the
    gap of a link joining two such nodes never moves. A tie that is persistent for another reason is
    not recognised, so the count is a lower bound.

    The gating is the tie inventory's (`certificate_sweep.tie_inventory`): eligible links, structural
    ties left out, destinations with demand. The untied margin is the smallest gap over the eligible
    pairs that are not tied, and the tied cost is the smallest free-flow cost of a tied link. These are
    the two constants the tied-limit statement is written with. Both are None where there is nothing
    to minimise over, which is not the same as zero.
    """
    tail, head = topo.tail, topo.head
    tied_pairs, persistent = 0, 0
    untied_margin, tied_cost = np.inf, np.inf
    for d in range(topo.n_zones):
        if od[:, d].sum() <= 0.0:
            continue
        column = potential[:, d]
        eligible = eligible_links(topo, column, d) & ~structural_ties(topo, column, d, tolerance)
        gap = np.zeros(topo.n_links)
        np.subtract(column[tail], column[head], out=gap, where=eligible)
        tied = eligible & (np.abs(gap) <= tolerance)
        tied_pairs += int(tied.sum())
        persistent += int((tied & (column[tail] == 0.0) & (column[head] == 0.0)).sum())
        untied = eligible & ~tied
        if untied.any():
            untied_margin = min(untied_margin, float(np.abs(gap[untied]).min()))
        if tied.any():
            tied_cost = min(tied_cost, float(free_flow_cost[tied].min()))
    return dict(ue_tied_pairs=tied_pairs, ue_persistent_tied_pairs=persistent,
                ue_untied_margin=float(untied_margin) if np.isfinite(untied_margin) else None,
                ue_tied_min_free_flow_cost=float(tied_cost) if np.isfinite(tied_cost) else None)


def _strict_tie_free(record, tied):
    """A certified strict equilibrium whose returned cost carries no tie.

    Strictness says the strict support reproduces the flow. Tie-freeness is a property of the cost
    and is what the isolation theorem needs.
    """
    return _strict(record) and tied == 0


def _strict(record) -> bool:
    """A certified strict equilibrium, whatever ties its cost carries."""
    return bool(record and record.get("certified") and record.get("kind") == "strict")


def main(argv=None):
    exhibit = Exhibit("regimes", __doc__.splitlines()[0])
    exhibit.parse(argv)
    exhibit.preflight()
    written = 0

    for name in exhibit.networks:
        net, od = corpus.load(name)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        total = float(od.sum())
        def report(message: str, network: str = name) -> None:
            print(f"    [{network} UE anchor] {message}", flush=True)
        print(f"\n{name}", flush=True)
        ue = cached_ue(net, od, name, exhibit.cache_root, progress=report)
        ue_potential = ue["potential"]
        isolation = isolation_margin(topo, ue_potential)
        excess = excess_margin(topo, ue_potential, ue["cost"], od)
        ties = deterministic_ties(topo, od, ue_potential, arrays.fft, TIE_TOLERANCE)

        free_flow_potential = potentials(topo, arrays.fft)
        excluded_mass, used_pairs, excluded_used_pairs = 0.0, 0, 0
        for d in range(arrays.n_zones):
            if od[:, d].sum() <= 0.0:
                continue
            support = active_for_dest(topo, free_flow_potential[:, d], d)
            flow = ue["by_destination"][d]
            used = flow > 1e-9 * max(total, 1.0)
            used_pairs += int(used.sum())
            excluded_used_pairs += int((used & ~support).sum())
            excluded_mass += float(flow[~support].sum())

        deterministic = dict(
            ue_relative_gap=ue["relative_gap"], ue_iterations=ue["iterations"],
            ue_seconds=ue["seconds"], ue_converged=ue["converged"],
            ue_cut_transit=ue["cut_transit"],
            ue_isolation_margin=None if not np.isfinite(isolation) else float(isolation),
            ue_excess_margin=None if not np.isfinite(excess) else float(excess),
            margin_revision=MARGIN_REVISION,
            ue_total_cost=float(np.dot(ue["cost"], ue["x"])),
            free_flow_excluded_share=excluded_mass / max(total, 1e-30),
            ue_used_pairs=used_pairs, ue_used_pairs_excluded_by_free_flow=excluded_used_pairs,
            **ties)
        print(f"  UE gap {ue['relative_gap']:.2e} in {ue['iterations']} iterations, "
              f"isolation margin {deterministic['ue_isolation_margin']}, excluded share "
              f"{deterministic['free_flow_excluded_share']:.3e}", flush=True)
        print(f"  tied pairs at the UE cost {ties['ue_tied_pairs']}, persistent "
              f"{ties['ue_persistent_tied_pairs']}, untied margin {ties['ue_untied_margin']}, "
              f"cheapest tied link {ties['ue_tied_min_free_flow_cost']}", flush=True)

        certificate, screen = _verdicts(name)
        ties_at = {float(tau): _ties_at(name, tau, arrays, topo, od) for tau in certificate}
        tied_pairs = {tau: None if counts is None else counts[0] for tau, counts in ties_at.items()}
        persistent_pairs = {tau: None if counts is None else counts[1]
                            for tau, counts in ties_at.items()}
        strict_threshold = min((tau for tau, record in certificate.items()
                                if _strict_tie_free(record, tied_pairs.get(float(tau)))),
                               default=None)
        strict_certified_taus = sorted(float(tau) for tau, record in certificate.items()
                                       if _strict(record))
        full_graph_threshold = min((tau for tau, record in screen.items()
                                    if record.get("well_posed")), default=None)

        for mu in exhibit.dispersions_for(name):
            tau = exhibit.grid_value(name, mu)
            cell = certificate.get(float(tau), {})
            seen = screen.get(float(tau), {})
            exhibit.emit(dict(
                exhibit="regimes", network=name, mu=mu,
                n_nodes=arrays.n_nodes, n_zones=arrays.n_zones, n_links=arrays.n_links,
                comparator_revision=COMPARATOR_REVISION,
                certified=cell.get("certified"), certificate_kind=cell.get("kind"),
                n_contested=cell.get("n_contested"), n_tied_pairs=tied_pairs.get(float(tau)),
                n_persistent_tied_pairs=persistent_pairs.get(float(tau)),
                strict_tie_free=(_strict_tie_free(cell, tied_pairs.get(float(tau)))
                                 if cell else None),
                screen_well_posed=seen.get("well_posed"),
                screen_radius_rule=seen.get("radius_rule"),
                strict_threshold=strict_threshold, strict_certified_taus=strict_certified_taus,
                full_graph_threshold=full_graph_threshold,
                **deterministic))
            written += 1

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
