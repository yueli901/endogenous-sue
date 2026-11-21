"""The consistency comparison: every model on one cell, measured against the same two anchors.

Five arms per cell, each timed on the same machine. The fixed-support equilibrium of common practice,
built once from free-flow costs. The endogenous support's practical route, support identification plus
one polish, with the strict certificate test and the margins at its cost. The endogenous support's exact
route, read from the tau-keyed certificate sink. Path-based logit on a fixed set of k shortest paths,
where the pair count admits generating one. And the full-graph recursive-logit equilibrium, where the
destination-rule screen admits it at the practical route's cost.

Two anchors. The full-graph equilibrium, to which the endogenous support converges exponentially in the
sharpness (exponential consistency) while the free-flow support need not (the exclusion error of the
free-flow support). And the deterministic equilibrium, which the endogenous support approaches as the
sharpness grows and the free-flow support misses when it excludes a link the deterministic flow uses,
solved once per network and kept beside the results.

Every arm reports its own gap, the Beckmann divergence between its flow and its own reloading on its
own choice structure, zero at that model's equilibrium, so that the arms are compared at one accuracy.
Every arm's full-graph gap and entropy gap (the certificate against the full-graph model) are reported
where the full graph is defined, with the product gap they bound once the full graph has been solved.

Where the full-graph model is ill posed at a cell, that is recorded, and the arms are compared with each
other and with the deterministic anchor.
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
from endogenous_sue.certificate import certify, exactness_certificate
from endogenous_sue.config import (
    BOUND_NU0_POINTS,
    COMPARATOR_REVISION,
    MARGIN_REVISION,
    PATHBASED_K,
    PATHBASED_MAX_PAIRS,
    TIE_TOLERANCE,
    DeadlineReached,
)
from endogenous_sue.equilibrium import SupportRule, solve
from endogenous_sue.loading import load
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import (
    active_for_dest,
    excess_margin,
    exclusion_margin,
    isolation_margin,
    path_excess_margin,
)
from reproduction.exhibits.certificate_sweep import tie_inventory
from reproduction.exhibits.comparator import (
    entropy_gap,
    flow_distances,
    full_graph_gap,
    screen,
    solve_full_graph,
    tilted_constant,
    well_posed_threshold,
)
from reproduction.exhibits.deterministic import cached_ue
from reproduction.exhibits.pathbased import beckmann_divergence, cached_paths, solve_pathbased
from reproduction.exhibits.records import RESULTS, Exhibit, load_records, warm_kernels

FLOWS = RESULTS / "flows"


def certified_flow(network: str, value: float, sink: str = "certificate_sweep", grid: str = "mu"):
    """The deposited certified flow of a cell and its certificate record, or ``None``.

    ``value`` is the cell's declared grid value in the named sink: a raw dispersion for the deposited
    certificate sweep, a sharpness for the tau-keyed one. The flow is used only where its record says
    the certificate passed. A flow that was deposited and then failed certification is not an endogenous
    equilibrium.
    """
    path = FLOWS / f"{network}_{grid}{value:g}.npz"
    if not path.is_file():
        return None, None
    matches = [record for record in load_records(sink)
               if record.get("network") == network and record.get(grid) is not None
               and float(record[grid]) == float(value)]
    if not matches or not matches[-1].get("certified"):
        return None, None
    with np.load(path) as stored:
        key = "x" if "x" in stored.files else stored.files[0]
        return np.asarray(stored[key], dtype=float), matches[-1]


def support_of(topo, od, potential):
    """The whole family of per-destination supports, as one boolean array."""
    demanded = [d for d in range(topo.n_zones) if od[:, d].sum() > 0.0]
    return np.array([active_for_dest(topo, potential[:, d], d) for d in demanded])


def _prefixed(prefix: str, result: dict) -> dict:
    return {f"{prefix}_{key}": value for key, value in result.items() if key != "w"}


def _finite(value) -> float | None:
    return None if value is None or not np.isfinite(value) else float(value)


def a_priori_bound(arrays, topo, od, cost, mu, excess, threshold):
    """The smallest value of ``Q K(c, nu0) exp(-(mu - nu0) Delta_ex)`` over a grid of ``nu0``.

    The bound holds at every ``nu0`` strictly between the screen threshold and ``mu``, so the smallest
    is reported with the ``nu0`` that gave it. Absent when the threshold is not below ``mu`` or the
    excess margin is infinite (the support excludes nothing, and there is nothing to bound).
    """
    if not (np.isfinite(threshold) and threshold < mu and np.isfinite(excess)):
        return None, None, None
    total = float(od.sum())
    best, best_nu0, best_k = None, None, None
    for nu0 in np.linspace(threshold, mu, BOUND_NU0_POINTS + 2)[1:-1]:
        k = tilted_constant(arrays, topo, od, cost, float(nu0))
        if not np.isfinite(k):
            continue
        value = total * k * np.exp(-(mu - nu0) * excess)
        if best is None or value < best:
            best, best_nu0, best_k = float(value), float(nu0), float(k)
    return best, best_nu0, best_k


def _own_gap_on_support(arrays, topo, od, mu, x, potential) -> float:
    """Beckmann divergence between a flow and its reloading on the supports a potential induces."""
    return beckmann_divergence(arrays, x, load(topo, od, mu, arrays.cost(x), potential))


def main(argv=None):
    exhibit = Exhibit("consistency", __doc__.splitlines()[0])
    exhibit.add_argument("--pathbased-k", type=int, default=PATHBASED_K,
                         help="paths per pair for the path-based arm (default: the declared k)")
    exhibit.parse(argv)
    exhibit.preflight()
    written = 0
    k = int(exhibit.args.pathbased_k)

    for name in exhibit.networks:
        net, od = corpus.load(name)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        demanded_pairs = int((od > 0.0).sum())
        free_flow_potential = potentials(topo, arrays.fft)
        free_flow_support = support_of(topo, od, free_flow_potential)
        print(f"\n{name}  cbar={exhibit.sharpness(name):.4g} pairs={demanded_pairs}", flush=True)

        report_network = exhibit.progress_for(name, exhibit.dispersions_for(name)[0]) \
            if exhibit.dispersions_for(name) else print
        report_network("deterministic anchor")
        ue = cached_ue(net, od, name, exhibit.cache_root, progress=report_network)
        paths = None
        if demanded_pairs <= PATHBASED_MAX_PAIRS:
            report_network(f"path set, k={k}")
            paths = cached_paths(net, od, arrays, topo, name, exhibit.cache_root, k=k)
            report_network(f"{paths.n_paths} paths for {paths.pairs.shape[0]} pairs, "
                           f"generated in {paths.generation_seconds:.1f} s")
        pending = exhibit.dispersions_for(name)
        warmed = bool(pending) and warm_kernels(net, od, pending[0], exhibit.settings,
                                                deadline=exhibit.deadline)

        for mu in pending:
            if exhibit.out_of_time():
                exhibit.to_be_continued(name, mu)
                continue
            tau = exhibit.grid_value(name, mu)
            report = exhibit.progress_for(name, mu)
            cell_deadline = exhibit.cell_deadline()
            started = time.perf_counter()
            record = dict(
                exhibit="consistency", network=name, mu=mu,
                n_nodes=arrays.n_nodes, n_zones=arrays.n_zones, n_links=arrays.n_links,
                demanded_pairs=demanded_pairs, comparator_revision=COMPARATOR_REVISION,
                ue_relative_gap=ue["relative_gap"], ue_source=ue["source"],
                ue_cut_transit=ue["cut_transit"], kernels_warmed=warmed)

            # The fixed free-flow support.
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
            record.update(fixed_seconds=fixed_seconds,
                          fixed_residual=float(fixed.residual),
                          fixed_iterations=fixed.phase1.iterations,
                          fixed_stopped_on=fixed.stopped_on,
                          fixed_own_gap=_own_gap_on_support(arrays, topo, od, mu, x0,
                                                            free_flow_potential))

            # The practical endogenous route.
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
            cost1 = arrays.cost(x1)
            potential1 = potentials(topo, cost1)
            strict_support = support_of(topo, od, potential1)
            certificate_started = time.perf_counter()
            verdict = certify(net, od, mu, x1, settings=exhibit.settings)
            exact = exactness_certificate(arrays, topo, od, mu, x1, potential1)
            certificate_seconds = time.perf_counter() - certificate_started
            reload_defect = float(np.linalg.norm(x1 - load(topo, od, mu, cost1, potential1))
                                  / max(np.linalg.norm(x1), 1e-30))
            inventory = tie_inventory(topo, od, potential1, cost1, TIE_TOLERANCE)
            record.update(
                practical_seconds=practical_seconds, practical_residual=float(practical.residual),
                practical_iterations=practical.phase1.iterations,
                practical_stopped_on=practical.stopped_on,
                practical_polish=practical.polish_method,
                practical_own_gap=_own_gap_on_support(arrays, topo, od, mu, x1,
                                                      practical.phase1.potential),
                practical_strict_certified=bool(getattr(verdict, "certified", False)),
                practical_certificate_kind=getattr(verdict, "kind", None),
                practical_certificate_reason=getattr(verdict, "reason", None),
                practical_certificate_seconds=certificate_seconds,
                **{f"practical_exact_{key}": value for key, value in exact.items()
                   if key != "loading"},
                practical_reload_defect=reload_defect,
                practical_local_slope=float(arrays.cost_prime(x1).max()),
                support_moved=int(np.count_nonzero(strict_support != free_flow_support)),
                support_size=int(np.count_nonzero(free_flow_support)),
                isolation_margin=_finite(isolation_margin(topo, potential1)),
                exclusion_margin=_finite(exclusion_margin(topo, potential1, od)),
                excess_margin=_finite(excess_margin(topo, potential1, cost1, od)),
                margin_revision=MARGIN_REVISION,
                path_excess_margin=_finite(path_excess_margin(topo, potential1, od)),
                **{f"practical_{key}": value for key, value in inventory.items()
                   if key in ("n_tied_pairs", "n_tied_links", "n_excluded")})
            record.update(_prefixed("practical_vs_fixed", flow_distances(arrays, x1, x0)))

            # The exact route, from the tau-keyed certificate sweep.
            x2, certificate = certified_flow(name, tau, sink="certificate_tau", grid="tau")
            if x2 is not None:
                record.update(exact_available=True, exact_kind=certificate.get("kind"),
                              exact_n_contested=certificate.get("n_contested"),
                              exact_seconds=certificate.get("seconds"),
                              exact_route=certificate.get("route"),
                              exact_flow_residual=certificate.get("flow_residual"))
                record.update(_prefixed("exact_vs_practical", flow_distances(arrays, x2, x1)))
            else:
                record.update(exact_available=False)

            # Path-based logit on the fixed k-shortest set.
            x3 = None
            if paths is not None:
                report(f"path-based logit, k={k}")
                pathbased = solve_pathbased(arrays, od, mu, paths, x0=x0)
                x3 = pathbased["x"]
                record.update(pathbased_k=k, pathbased_n_paths=paths.n_paths,
                              pathbased_generation_seconds=paths.generation_seconds,
                              pathbased_dropped_parallel=paths.dropped_parallel,
                              pathbased_seconds=pathbased["seconds"],
                              pathbased_status=pathbased["status"],
                              pathbased_stage=pathbased.get("stage"),
                              pathbased_iterations=pathbased["iterations"],
                              pathbased_gap=pathbased["gap"], pathbased_own_gap=pathbased["own_gap"])
                record.update(_prefixed("pathbased_vs_practical", flow_distances(arrays, x3, x1)))
            else:
                record.update(pathbased_skipped=f"demanded pairs above {PATHBASED_MAX_PAIRS}")

            # Anchors. The deterministic equilibrium always, the full graph where it is defined.
            for arm, x in (("fixed", x0), ("practical", x1), ("exact", x2), ("pathbased", x3)):
                if x is not None:
                    record.update(_prefixed(f"{arm}_vs_ue", flow_distances(arrays, x, ue["x"])))

            at_practical = screen(arrays, topo, od, cost1, mu)
            record.update(radius_rule=at_practical["radius_rule"],
                          radius_global=at_practical["radius_global"],
                          radius_no_transit=at_practical["radius_no_transit"],
                          screen_rule=at_practical["screen_rule"],
                          screen_exact=at_practical["screen_exact"],
                          well_posed=at_practical["well_posed"],
                          radius_free_flow=screen(arrays, topo, od, arrays.fft, mu)["radius_rule"])
            if at_practical["well_posed"]:
                record.update(_prefixed("fixed_gap", full_graph_gap(arrays, topo, od, mu, x0)))
                record.update(_prefixed("fixed_entropy",
                                        entropy_gap(arrays, topo, od, mu, x0, free_flow_potential)))
                record.update(_prefixed("practical_gap", full_graph_gap(arrays, topo, od, mu, x1)))
                record.update(_prefixed("practical_entropy",
                                        entropy_gap(arrays, topo, od, mu, x1, potential1)))
                if x2 is not None:
                    record.update(_prefixed("exact_gap", full_graph_gap(arrays, topo, od, mu, x2)))
                if x3 is not None:
                    record.update(_prefixed("pathbased_gap", full_graph_gap(arrays, topo, od, mu, x3)))
                threshold = well_posed_threshold(arrays, topo, od, cost1, mu)
                bound, nu0, constant = a_priori_bound(arrays, topo, od, cost1, mu,
                                                      record["excess_margin"] or np.inf, threshold)
                record.update(screen_threshold_practical=threshold, a_priori_bound=bound,
                              a_priori_nu0=nu0, a_priori_constant=constant)
                report("full graph")
                solved = solve_full_graph(net, od, mu, x0=x1)
                record.update(full_status=solved["status"], full_seconds=solved["seconds"],
                              full_iterations=solved["iterations"],
                              full_polish_iterations=solved["polish_iterations"],
                              full_newton_iterations=solved.get("newton_iterations"),
                              full_stage=solved["stage"],
                              full_final_gap=solved["gap"], full_message=solved["message"])
                if np.all(np.isfinite(solved["x"])):
                    x_full = solved["x"]
                    record.update(full_own_gap=full_graph_gap(arrays, topo, od, mu, x_full)["gap"])
                    for arm, x in (("fixed", x0), ("practical", x1), ("exact", x2),
                                   ("pathbased", x3)):
                        if x is not None:
                            record.update(_prefixed(f"{arm}_vs_full",
                                                    flow_distances(arrays, x, x_full)))
                    record.update(_prefixed("full_vs_ue", flow_distances(arrays, x_full, ue["x"])))
            else:
                record.update(full_status="ill-posed")

            record["seconds"] = time.perf_counter() - started
            exhibit.emit(record)
            exhibit.clear_checkpoint(name, mu)
            written += 1
            full = record.get("practical_vs_full_cost_rel")
            against_full = (f"full {record.get('full_status')}" if full is None
                            else "practical-full below tolerance" if full == 0
                            else f"practical-full {full:.3e}")
            path_seconds = record.get("pathbased_seconds")
            # One measure on the line, the one the tables print: relative distance in cost.
            print(f"  tau={tau:<5g} mu={mu:<9.4g} cost distance "
                  f"practical-fixed {record['practical_vs_fixed_cost_rel']:.3e} "
                  f"practical-ue {record['practical_vs_ue_cost_rel']:.3e} "
                  f"fixed-ue {record['fixed_vs_ue_cost_rel']:.3e} "
                  f"{against_full} "
                  f"strict={record['practical_strict_certified']} "
                  f"t(fixed,practical,path)={fixed_seconds:.1f},{practical_seconds:.1f},"
                  f"{'n.r.' if path_seconds is None else f'{path_seconds:.1f}'}", flush=True)

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
