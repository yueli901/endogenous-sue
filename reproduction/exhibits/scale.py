"""The scale exhibit: the practical route and the fixed support on one large network, against its anchor.

One cell, Berlin-Center at the sharp end of the grid (`config.SCALE_CELLS`), read with the stated data
convention for its zero-cost through links (`config.ZERO_COST_THROUGH_LINK_COST`). Two arms on the same
node: the fixed free-flow support of common practice, and the practical endogenous route, support
identification plus one polish. Both are measured against the deterministic equilibrium of the same
instance, which the endogenous support approaches as the sharpness grows and the fixed support misses
wherever that equilibrium uses a link the free-flow support excludes.

It measures support identification at this size, and how far each arm's flow is from the anchor. The
record carries the strict certificate's verdict and the tie counts at the returned cost.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import corpus
from endogenous_sue.certificate import certify, conservation_error, exactness_certificate
from endogenous_sue.config import ZERO_COST_THROUGH_LINK_COST, DeadlineReached
from endogenous_sue.equilibrium import SupportRule, solve
from endogenous_sue.loading import load
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import exclusion_margin, isolation_margin
from reproduction.exhibits.comparator import flow_distances
from reproduction.exhibits.deterministic import cached_ue
from reproduction.exhibits.records import RESULTS, Exhibit, warm_kernels
from reproduction.exhibits.regimes import ties_at_flow

FLOWS = RESULTS / "flows"


def _prefixed(prefix: str, result: dict) -> dict:
    return {f"{prefix}_{key}": value for key, value in result.items() if key != "w"}


def _finite(value) -> float | None:
    return None if value is None or not np.isfinite(value) else float(value)


def gap_to_ue(arrays, topo, od, x) -> tuple[float, float]:
    """The relative gap of a flow read as a deterministic equilibrium, and its total cost.

    Total cost less the cost of sending every trip on a shortest route at that flow's own cost, over the
    total cost: the gap the anchor is solved to, so the arms and the anchor are read by one measure.
    """
    cost = arrays.cost(x)
    potential = potentials(topo, cost)
    origins, destinations = np.nonzero(od)
    total = float(np.dot(cost, x))
    shortest = float(np.dot(od[origins, destinations], potential[origins, destinations]))
    return (total - shortest) / max(total, 1e-30), total


def _keep(exhibit, name, mu, arm, x) -> dict:
    """Write one arm's flow beside the deposited flows, named so no certified-flow reader picks it up."""
    FLOWS.mkdir(parents=True, exist_ok=True)
    path = FLOWS / f"scale_{exhibit.cell_label(name, mu)}_{arm}.npz"
    np.savez_compressed(path, x=x)
    blob = path.read_bytes()
    return {f"{arm}_flow_file": path.name, f"{arm}_flow_sha256": hashlib.sha256(blob).hexdigest()[:16]}


def main(argv=None):
    exhibit = Exhibit("scale", __doc__.splitlines()[0], loader=corpus.load_with_through_cost)
    exhibit.parse(argv)
    exhibit.preflight()
    written = 0

    for name in exhibit.networks:
        changed = int(np.count_nonzero(corpus.zero_cost_through_links(corpus.load(name)[0])))
        net, od = corpus.load_with_through_cost(name)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        demand = float(od.sum())
        demanded_pairs = int((od > 0.0).sum())
        print(f"\n{name}  cbar={exhibit.sharpness(name):.4g} pairs={demanded_pairs} zero-cost through "
              f"links given cost {ZERO_COST_THROUGH_LINK_COST:g}: {changed}", flush=True)
        pending = exhibit.dispersions_for(name)
        warmed = bool(pending) and warm_kernels(net, od, pending[0], exhibit.settings,
                                                deadline=exhibit.deadline)

        for mu in pending:
            if exhibit.out_of_time():
                exhibit.to_be_continued(name, mu)
                continue
            report = exhibit.progress_for(name, mu)
            started = time.perf_counter()
            record = dict(exhibit="scale", network=name, mu=mu, n_nodes=arrays.n_nodes,
                          n_zones=arrays.n_zones, n_links=arrays.n_links,
                          demanded_pairs=demanded_pairs, demand=demand,
                          zero_cost_through_links=changed,
                          zero_cost_through_link_cost=ZERO_COST_THROUGH_LINK_COST, kernels_warmed=warmed)

            # The anchor first. It keeps no state and checks no deadline, so it is solved while the
            # whole budget is still ahead, and a later round reads it from its cache.
            report("deterministic anchor")
            ue = cached_ue(net, od, name, exhibit.cache_root, progress=report)
            _, ue_total = gap_to_ue(arrays, topo, od, ue["x"])
            record.update(ue_relative_gap=ue["relative_gap"], ue_iterations=ue["iterations"],
                          ue_seconds=ue["seconds"], ue_converged=ue["converged"],
                          ue_cut_transit=ue["cut_transit"], ue_source=ue["source"],
                          ue_total_cost=ue_total)

            cell_deadline = exhibit.cell_deadline()
            try:
                report("fixed support")
                fixed_started = time.perf_counter()
                fixed = solve(net, od, mu, exhibit.settings, rule=SupportRule.FIXED,
                              checkpoint=exhibit.checkpoint_for(name, mu, "fixed"),
                              deadline=cell_deadline, progress=report)
                fixed_seconds = time.perf_counter() - fixed_started
            except DeadlineReached as reached:
                exhibit.to_be_continued(name, mu, str(reached))
                continue
            if not fixed.converged:
                exhibit.to_be_continued(name, mu, f"fixed {fixed.stopped_on}")
                continue
            x0 = fixed.x
            record.update(fixed_seconds=fixed_seconds, fixed_residual=float(fixed.residual),
                          fixed_iterations=fixed.phase1.iterations,
                          fixed_stopped_on=fixed.stopped_on)

            try:
                report("practical route: support identification and polish")
                practical_started = time.perf_counter()
                practical = solve(net, od, mu, exhibit.settings, rule=SupportRule.DAMPED,
                                  checkpoint=exhibit.checkpoint_for(name, mu, "practical"),
                                  deadline=cell_deadline, progress=report)
                practical_seconds = time.perf_counter() - practical_started
            except DeadlineReached as reached:
                exhibit.to_be_continued(name, mu, str(reached))
                continue
            if not practical.converged:
                exhibit.to_be_continued(name, mu, f"practical {practical.stopped_on}")
                continue
            x1 = practical.x
            record.update(practical_seconds=practical_seconds,
                          practical_residual=float(practical.residual),
                          practical_iterations=practical.phase1.iterations,
                          practical_stopped_on=practical.stopped_on,
                          practical_polish=practical.polish_method)

            for arm, x in (("fixed", x0), ("practical", x1)):
                gap, total = gap_to_ue(arrays, topo, od, x)
                largest, total_error, _ = conservation_error(net, od, x)
                arrivals = float(np.bincount(arrays.head, weights=x,
                                             minlength=arrays.n_nodes)[:arrays.n_zones].sum())
                record.update({f"{arm}_gap_to_ue": gap, f"{arm}_total_cost": total,
                               f"{arm}_total_cost_over_ue": total / ue_total - 1.0,
                               f"{arm}_conservation_max": largest,
                               f"{arm}_conservation_l1": total_error,
                               f"{arm}_conserves": bool(largest <= exhibit.settings.conservation_tolerance
                                                        * max(demand, 1.0)),
                               f"{arm}_arrivals": arrivals})
                record.update(_prefixed(f"{arm}_vs_ue", flow_distances(arrays, x, ue["x"])))
                record.update(_keep(exhibit, name, mu, arm, x))
            record.update(_prefixed("practical_vs_fixed", flow_distances(arrays, x1, x0)))

            cost1 = arrays.cost(x1)
            potential1 = potentials(topo, cost1)
            report("certificate and ties at the returned cost")
            certificate_started = time.perf_counter()
            verdict = certify(net, od, mu, x1, settings=exhibit.settings)
            exact = exactness_certificate(arrays, topo, od, mu, x1, potential1)
            tied, persistent = ties_at_flow(arrays, topo, od, x1)
            record.update(
                practical_strict_certified=bool(getattr(verdict, "certified", False)),
                practical_certificate_kind=getattr(verdict, "kind", None),
                practical_certificate_reason=getattr(verdict, "reason", None),
                practical_certificate_seconds=time.perf_counter() - certificate_started,
                **{f"practical_exact_{key}": value for key, value in exact.items() if key != "loading"},
                practical_reload_defect=float(np.linalg.norm(x1 - load(topo, od, mu, cost1, potential1))
                                              / max(np.linalg.norm(x1), 1e-30)),
                practical_n_tied_pairs=tied, practical_n_persistent_tied_pairs=persistent,
                isolation_margin=_finite(isolation_margin(topo, potential1)),
                exclusion_margin=_finite(exclusion_margin(topo, potential1, od)))

            record["seconds"] = time.perf_counter() - started
            exhibit.emit(record)
            exhibit.clear_checkpoint(name, mu)
            written += 1
            print(f"  tau={exhibit.grid_value(name, mu):<5g} mu={mu:<9.4g} gap to the anchor "
                  f"practical {record['practical_gap_to_ue']:.3e} fixed {record['fixed_gap_to_ue']:.3e}, "
                  f"total cost over the anchor practical {record['practical_total_cost_over_ue']:.3e} "
                  f"fixed {record['fixed_total_cost_over_ue']:.3e}, "
                  f"t(anchor,fixed,practical)={ue['seconds']:.0f},{fixed_seconds:.0f},"
                  f"{practical_seconds:.0f}s, strict={record['practical_strict_certified']}",
                  flush=True)

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
