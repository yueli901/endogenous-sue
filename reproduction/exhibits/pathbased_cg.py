"""Path-based logit with a route set that responds to congestion, on every cell of the design.

A route set generated once at free-flow cost misses the routes congestion brings into use, and path SUE
at scale is run by column generation. From each pair's free-flow shortest path, each round solves the
logit equilibrium on the set to the fixed-set model's relative gap and adds each pair's shortest path at
the round's cost, until a round adds none (`pathbased.solve_pathbased_cg`).

The free-flow support is solved first in the same task, so that the arm's time can be read against it.
The arm is measured against the deterministic equilibrium on every cell, and, where the full-graph model
is well posed at its cost, against the full-graph equilibrium, solved from the arm's flow, with the
certificate of that model in its divergence form, which holds for any flow that delivers the demand.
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
from endogenous_sue.certificate import conservation_error
from endogenous_sue.config import COMPARATOR_REVISION, PATHBASED_CG_MAX_ROUNDS, DeadlineReached
from endogenous_sue.equilibrium import SupportRule, solve
from endogenous_sue.network import NetworkArrays
from reproduction.exhibits.comparator import entropy_gap_flows, flow_distances, screen, solve_full_graph
from reproduction.exhibits.deterministic import cached_ue
from reproduction.exhibits.pathbased import solve_pathbased_cg
from reproduction.exhibits.records import Exhibit, warm_kernels
from reproduction.exhibits.scale import gap_to_ue


def _prefixed(prefix: str, values: dict) -> dict:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def main(argv=None):
    exhibit = Exhibit("pathbased_cg", __doc__.splitlines()[0])
    exhibit.parse(argv)
    exhibit.preflight()
    written = 0

    for name in exhibit.networks:
        net, od = corpus.load(name)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        demanded_pairs = int((od > 0.0).sum())
        tolerance = exhibit.settings.conservation_tolerance
        print(f"\n{name}  cbar={exhibit.sharpness(name):.4g} pairs={demanded_pairs}", flush=True)
        pending = exhibit.dispersions_for(name)
        warmed = bool(pending) and warm_kernels(net, od, pending[0], exhibit.settings,
                                                deadline=exhibit.deadline)

        for mu in pending:
            if exhibit.out_of_time():
                exhibit.to_be_continued(name, mu)
                continue
            report = exhibit.progress_for(name, mu)
            started = time.perf_counter()
            record = dict(exhibit="pathbased_cg", network=name, mu=mu, n_nodes=arrays.n_nodes,
                          n_zones=arrays.n_zones, n_links=arrays.n_links,
                          demanded_pairs=demanded_pairs, comparator_revision=COMPARATOR_REVISION,
                          cg_max_rounds=PATHBASED_CG_MAX_ROUNDS, kernels_warmed=warmed)
            report("deterministic anchor")
            ue = cached_ue(net, od, name, exhibit.cache_root, progress=report)
            record.update(ue_relative_gap=ue["relative_gap"], ue_source=ue["source"])

            try:
                report("fixed support")
                fixed_started = time.perf_counter()
                fixed = solve(net, od, mu, exhibit.settings, rule=SupportRule.FIXED,
                              deadline=exhibit.cell_deadline(), progress=report)
                fixed_seconds = time.perf_counter() - fixed_started
            except DeadlineReached as reached:
                exhibit.to_be_continued(name, mu, str(reached))
                continue
            if not fixed.converged:
                exhibit.to_be_continued(name, mu, f"fixed {fixed.stopped_on}")
                continue
            record.update(fixed_seconds=fixed_seconds, fixed_stopped_on=fixed.stopped_on,
                          fixed_gap_to_ue=gap_to_ue(arrays, topo, od, fixed.x)[0],
                          **_prefixed("fixed_vs_ue", flow_distances(arrays, fixed.x, ue["x"])))

            report("path-based logit by column generation")
            cg = solve_pathbased_cg(arrays, topo, od, mu, progress=report)
            x = cg["x"]
            largest, _, _ = conservation_error(net, od, x)
            record.update(cg_seconds=cg["seconds"], cg_rounds=cg["rounds"],
                          cg_stopped_on=cg["stopped_on"], cg_status=cg["status"],
                          cg_stage=cg.get("stage"), cg_gap=cg["gap"], cg_own_gap=cg["own_gap"],
                          cg_iterations=cg["iterations"], cg_n_paths=cg["n_paths"],
                          cg_paths_per_pair_mean=cg["paths_per_pair_mean"],
                          cg_paths_per_pair_max=cg["paths_per_pair_max"], cg_history=cg["history"],
                          cg_conservation_max=largest,
                          cg_conserves=bool(largest <= tolerance * max(float(od.sum()), 1.0)),
                          cg_gap_to_ue=gap_to_ue(arrays, topo, od, x)[0],
                          **_prefixed("cg_vs_ue", flow_distances(arrays, x, ue["x"])),
                          **_prefixed("cg_vs_fixed", flow_distances(arrays, x, fixed.x)))

            posed = bool(screen(arrays, topo, od, arrays.cost(x), mu)["well_posed"])
            record["full_well_posed"] = posed
            if posed:
                record.update(_prefixed("cg_entropy",
                                        entropy_gap_flows(arrays, topo, od, mu, x, cg["by_destination"])))
                report("full graph, from the arm's flow")
                solved = solve_full_graph(net, od, mu, x0=x)
                record.update(full_status=solved["status"], full_seconds=solved["seconds"],
                              full_final_gap=solved["gap"], full_stage=solved["stage"])
                if np.all(np.isfinite(solved["x"])):
                    record.update(_prefixed("cg_vs_full", flow_distances(arrays, x, solved["x"])))
                    record.update(_prefixed("fixed_vs_full",
                                            flow_distances(arrays, fixed.x, solved["x"])))
            else:
                record.update(full_status="ill-posed")

            record["seconds"] = time.perf_counter() - started
            exhibit.emit(record)
            written += 1
            print(f"  tau={exhibit.grid_value(name, mu):<5g} mu={mu:<9.4g} {cg['rounds']} rounds, "
                  f"{cg['n_paths']} paths ({cg['stopped_on']}), {cg['seconds']:.1f}s against the fixed "
                  f"support's {fixed_seconds:.1f}s, cost distance to the anchor "
                  f"{record['cg_vs_ue_cost_rel']:.3e}, to the full graph "
                  f"{record.get('cg_vs_full_cost_rel')}", flush=True)

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
