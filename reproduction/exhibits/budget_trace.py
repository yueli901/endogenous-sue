"""Accuracy against wall time on every cell of the design, under two stopping rules.

The exhibit reads the support-identification loop on every consistency cell, so that the speed of the
practical route is the output of a rule rather than of a chosen state of the loop. The free-flow support
is solved first in the same task, after one untimed solve that compiles the kernels
(`records.warm_kernels`), and its time is the unit of the budgets. The loop is stopped by its own
iteration limit at each count of `config.TRACE_ITERATIONS` and continued from the state it saved, and
at each stage the support it holds is frozen and the flow is polished on it, on a copy, as in the trace
of the scale cell. A stage at which the loop stops by its own test is the practical route's result and
ends the pass.

Each stage records the loop's time so far and its own polish time, its relative gap (shortest paths at
its own cost, which needs no deterministic equilibrium), its distances to the deterministic equilibrium,
and, where the full-graph model is well posed at its cost, the entropy gap of the certificate against
that model. Where the full-graph model is well posed at the last stage's cost, its equilibrium is solved
once and every stage and the free-flow support are measured against it. The time spent measuring is not
in the stage times.

The two rules are read off the stages by the table builder, with the parameters `config.BUDGET_MULTIPLES`
and `config.PLATEAU_RATIO`: at each budget, the last stage whose loop time plus its own polish time fits,
and the first stage whose relative gap is more than the ratio of the previous stage's, with every polish
up to it counted in its time.
"""
from __future__ import annotations

import functools
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import corpus
from endogenous_sue.config import (
    BUDGET_MULTIPLES,
    COMPARATOR_REVISION,
    PLATEAU_RATIO,
    TRACE_ITERATIONS,
    DeadlineReached,
)
from endogenous_sue.equilibrium import SupportRule, polish, solve
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from reproduction.exhibits.comparator import entropy_gap, flow_distances, screen, solve_full_graph
from reproduction.exhibits.deterministic import cached_ue
from reproduction.exhibits.records import Exhibit, warm_kernels
from reproduction.exhibits.scale import gap_to_ue
from reproduction.exhibits.scale_trace import MEMORY_BACKED, read_against_anchor, staged


def against_anchors(arrays, topo, od, mu, x, support_potential, ue_x):
    """A flow's distances to the deterministic equilibrium, and its certificate where the model is posed."""
    measured = {f"vs_ue_{key}": value for key, value in flow_distances(arrays, x, ue_x).items()
                if key in ("cost_rel", "flow_rel", "product_rel")}
    posed = bool(screen(arrays, topo, od, arrays.cost(x), mu)["well_posed"])
    measured["full_well_posed"] = posed
    measured["entropy_gap"] = (entropy_gap(arrays, topo, od, mu, x, support_potential)["gap"]
                               if posed else None)
    return measured


def main(argv=None):
    exhibit = Exhibit("budget_trace", __doc__.splitlines()[0])
    exhibit.parse(argv)
    exhibit.preflight()
    written = 0

    for name in exhibit.networks:
        net, od = corpus.load(name)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        demand = float(od.sum())
        demanded_pairs = int((od > 0.0).sum())
        tolerance = exhibit.settings.conservation_tolerance
        free_flow_potential = potentials(topo, arrays.fft)
        print(f"\n{name}  cbar={exhibit.sharpness(name):.4g} pairs={demanded_pairs}", flush=True)
        pending = exhibit.dispersions_for(name)
        # The free-flow solve's time is the unit of every budget, so it must not carry the compilation.
        warmed = bool(pending) and warm_kernels(net, od, pending[0], exhibit.settings,
                                                deadline=exhibit.deadline)

        for mu in pending:
            if exhibit.out_of_time():
                exhibit.to_be_continued(name, mu)
                continue
            report = exhibit.progress_for(name, mu)
            started = time.perf_counter()
            label = exhibit.cell_label(name, mu)
            record = dict(exhibit="budget_trace", network=name, mu=mu, n_nodes=arrays.n_nodes,
                          n_zones=arrays.n_zones, n_links=arrays.n_links,
                          demanded_pairs=demanded_pairs, demand=demand,
                          comparator_revision=COMPARATOR_REVISION,
                          trace_iterations=list(TRACE_ITERATIONS),
                          budget_multiples=list(BUDGET_MULTIPLES), plateau_ratio=PLATEAU_RATIO,
                          kernels_warmed=warmed)

            report("deterministic anchor")
            ue = cached_ue(net, od, name, exhibit.cache_root, progress=report)
            _, ue_total = gap_to_ue(arrays, topo, od, ue["x"])
            record.update(ue_relative_gap=ue["relative_gap"], ue_iterations=ue["iterations"],
                          ue_converged=ue["converged"], ue_source=ue["source"], ue_total_cost=ue_total)

            read = functools.partial(read_against_anchor, net, od, arrays, topo, ue_total=ue_total,
                                     demand=demand, tolerance=tolerance)

            cell_deadline = exhibit.cell_deadline()
            try:
                report("fixed support")
                fixed_started = time.perf_counter()
                fixed = solve(net, od, mu, exhibit.settings, rule=SupportRule.FIXED,
                              deadline=cell_deadline, progress=report)
                fixed_seconds = time.perf_counter() - fixed_started
            except DeadlineReached as reached:
                exhibit.to_be_continued(name, mu, str(reached))
                continue
            if not fixed.converged:
                exhibit.to_be_continued(name, mu, f"fixed {fixed.stopped_on}")
                continue
            record.update(fixed_seconds=fixed_seconds, fixed_residual=float(fixed.residual),
                          fixed_iterations=fixed.phase1.iterations, fixed_stopped_on=fixed.stopped_on,
                          **{f"fixed_{key}": value for key, value in read(fixed.x).items()},
                          **{f"fixed_{key}": value for key, value in
                             against_anchors(arrays, topo, od, mu, fixed.x, free_flow_potential,
                                             ue["x"]).items()})
            print(f"  fixed support  {fixed_seconds:8.1f}s  gap to the anchor "
                  f"{record['fixed_gap_to_ue']:.4e}", flush=True)

            stages, flows, out_of_budget = [], [], None
            scratch = (MEMORY_BACKED if MEMORY_BACKED.is_dir() and os.access(MEMORY_BACKED, os.W_OK)
                       else None)
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                state = Path(directory) / f"{label}.npz"
                for phase1, loop_seconds in staged(net, od, mu, exhibit.settings, TRACE_ITERATIONS,
                                                   state, deadline=cell_deadline, progress=report):
                    if phase1.stopped_on == "time budget":
                        out_of_budget = "the time budget in support identification"
                        break
                    report(f"polish on the support held at iteration {phase1.iterations}")
                    polish_started = time.perf_counter()
                    polished = polish(net, od, mu, phase1.x, phase1.potential, exhibit.settings,
                                      deadline=cell_deadline, progress=report)
                    polish_seconds = time.perf_counter() - polish_started
                    if polished.method == "time budget":
                        out_of_budget = "the time budget in a polish"
                        break
                    stage = dict(iterations=phase1.iterations, stop=phase1.stopped_on,
                                 loop_seconds=loop_seconds, polish_seconds=polish_seconds,
                                 polish_residual=float(polished.residual),
                                 polish_method=polished.method,
                                 polish_converged=bool(polished.converged), **read(polished.x),
                                 **against_anchors(arrays, topo, od, mu, polished.x, phase1.potential,
                                                   ue["x"]))
                    stages.append(stage)
                    flows.append(np.array(polished.x, dtype=float))
                    print(f"  stage {stage['iterations']:>6d}  loop {loop_seconds:8.1f}s  polish "
                          f"{polish_seconds:6.1f}s  gap to the anchor {stage['gap_to_ue']:.4e}  cost "
                          f"distance {stage['vs_ue_cost_rel']:.3e}  stop: {stage['stop']}", flush=True)
            if out_of_budget is not None:
                exhibit.to_be_continued(name, mu, out_of_budget)
                continue

            if stages and stages[-1]["full_well_posed"]:
                report("full graph, from the last stage")
                solved = solve_full_graph(net, od, mu, x0=flows[-1])
                record.update(full_status=solved["status"], full_seconds=solved["seconds"],
                              full_final_gap=solved["gap"], full_stage=solved["stage"])
                if np.all(np.isfinite(solved["x"])):
                    x_full = solved["x"]
                    record["fixed_vs_full_cost_rel"] = flow_distances(arrays, fixed.x,
                                                                      x_full)["cost_rel"]
                    for stage, x in zip(stages, flows):
                        stage["vs_full_cost_rel"] = flow_distances(arrays, x, x_full)["cost_rel"]
            else:
                record.update(full_status="ill-posed")

            record.update({f"stage_{key}": [stage.get(key) for stage in stages]
                           for key in sorted({key for stage in stages for key in stage})})
            # Two scalars beside the per-stage lists, under the names the validator reads, as in the
            # trace of the scale cell: one stage whose polish stopped above tolerance, or whose flow lost
            # demand, marks the whole row.
            record.update(polish_converged=all(stage["polish_converged"] for stage in stages),
                          conserves=all(stage["conserves"] for stage in stages),
                          loop_stopped_by_its_own_test=stages[-1]["stop"] != "iteration limit")
            record["seconds"] = time.perf_counter() - started
            exhibit.emit(record)
            written += 1
            print(f"  tau={exhibit.grid_value(name, mu):<5g} mu={mu:<9.4g} {len(stages)} stages, "
                  f"fixed {fixed_seconds:.1f}s gap {record['fixed_gap_to_ue']:.3e}, last stage "
                  f"{stages[-1]['loop_seconds'] + stages[-1]['polish_seconds']:.1f}s gap "
                  f"{stages[-1]['gap_to_ue']:.3e}", flush=True)

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
