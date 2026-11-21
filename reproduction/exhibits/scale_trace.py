"""The trace of the scale cell: how early the loop holds a support as good as the one it returns.

The scale exhibit reports the practical route on one large network once its support-identification loop
has stopped by its own test. This exhibit reads the same loop on the way there. The loop is stopped by
its own iteration limit at each count of `config.TRACE_ITERATIONS` and continued from the state it saved,
so the stages are one pass through the loop the scale exhibit ran. At each stage the support the loop
holds is frozen and the flow is polished on it, on a copy, and the polished flow is read against the
deterministic equilibrium of the instance by the scale exhibit's own measure. The fixed free-flow support
is solved first, in the same task, so that its time is taken on the same node.

It is a measurement of the loop, not a stopping rule: the practical route polishes a settled support,
so its result on this cell is the scale exhibit's row. A stage at which the loop stops by its own test is
the route's result, is recorded as such, and ends the trace.

The state between stages lives in a temporary directory, memory-backed where the system has one, and not
in the run's checkpoint directory. A stage's time then carries one write of the loop's state, small beside
the stage, and a trace is never resumed across two jobs, so its time axis is measured on one node. A task
stopped by its budget writes nothing and starts again from the first stage.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import corpus
from endogenous_sue.certificate import conservation_error
from endogenous_sue.config import TRACE_ITERATIONS, ZERO_COST_THROUGH_LINK_COST, DeadlineReached
from endogenous_sue.equilibrium import SupportRule, polish, solve, solve_phase1
from endogenous_sue.network import NetworkArrays
from reproduction.exhibits.comparator import flow_distances
from reproduction.exhibits.deterministic import cached_ue
from reproduction.exhibits.records import RESULTS, Exhibit, warm_kernels
from reproduction.exhibits.scale import gap_to_ue

FLOWS = RESULTS / "flows"

#: Where the loop's state is kept between stages when the system offers memory-backed storage.
MEMORY_BACKED = Path("/dev/shm")


def staged(net, od, mu, settings, counts, state, deadline=None, progress=None):
    """Run the shipped loop once, pausing at each count. Yields the loop's result and its seconds so far.

    Each call of the loop is given its own iteration limit and the state file of the call before, so it
    resumes at the next iteration with the flow, the averaged cost and the potentials it stopped with.
    The pass ends at the first stage the loop stops for any reason but its limit: its own test, which
    is the route's result, or the time budget.
    """
    seconds = 0.0
    for count in counts:
        phase1 = solve_phase1(net, od, mu, replace(settings, max_phase1_iterations=count),
                              rule=SupportRule.DAMPED, checkpoint=state, deadline=deadline,
                              progress=progress)
        seconds += phase1.wall_seconds
        yield phase1, seconds
        if phase1.stopped_on != "iteration limit":
            return


def read_against_anchor(net, od, arrays, topo, x, ue_total, demand, tolerance) -> dict:
    """One flow by the scale exhibit's measures: the gap, the total cost over the anchor's, conservation."""
    gap, total = gap_to_ue(arrays, topo, od, x)
    largest, _, _ = conservation_error(net, od, x)
    arrivals = float(np.bincount(arrays.head, weights=x,
                                 minlength=arrays.n_nodes)[:arrays.n_zones].sum())
    return dict(gap_to_ue=gap, total_cost_over_ue=total / ue_total - 1.0, conservation_max=largest,
                conserves=bool(largest <= tolerance * max(demand, 1.0)), arrivals=arrivals)


def settled_flow(label: str):
    """The flow the scale exhibit deposited for this cell, with its file name and digest, or nothing.

    The digest is taken as the scale exhibit takes it, so it can be held against the one in that
    exhibit's row. Where no such flow is deposited the distance to it is recorded as absent.
    """
    path = FLOWS / f"scale_{label}_practical.npz"
    if not path.is_file():
        return None, dict(settled_flow_file=None, settled_flow_sha256=None)
    with np.load(path) as stored:
        x = stored["x"]
    return x, dict(settled_flow_file=path.name,
                   settled_flow_sha256=hashlib.sha256(path.read_bytes()).hexdigest()[:16])


def main(argv=None):
    exhibit = Exhibit("scale_trace", __doc__.splitlines()[0], loader=corpus.load_with_through_cost)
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
        tolerance = exhibit.settings.conservation_tolerance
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
            label = exhibit.cell_label(name, mu)
            record = dict(exhibit="scale_trace", network=name, mu=mu, n_nodes=arrays.n_nodes,
                          n_zones=arrays.n_zones, n_links=arrays.n_links,
                          demanded_pairs=demanded_pairs, demand=demand,
                          zero_cost_through_links=changed,
                          zero_cost_through_link_cost=ZERO_COST_THROUGH_LINK_COST,
                          trace_iterations=list(TRACE_ITERATIONS), kernels_warmed=warmed)

            report("deterministic anchor")
            ue = cached_ue(net, od, name, exhibit.cache_root, progress=report)
            _, ue_total = gap_to_ue(arrays, topo, od, ue["x"])
            record.update(ue_relative_gap=ue["relative_gap"], ue_iterations=ue["iterations"],
                          ue_converged=ue["converged"], ue_source=ue["source"], ue_total_cost=ue_total)

            settled, deposited = settled_flow(label)
            record.update(deposited)

            read = partial(read_against_anchor, net, od, arrays, topo, ue_total=ue_total,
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
                          **{f"fixed_{key}": value for key, value in read(fixed.x).items()})
            print(f"  fixed support  {fixed_seconds:8.1f}s  gap to the anchor "
                  f"{record['fixed_gap_to_ue']:.4e}", flush=True)

            stages, out_of_budget = [], None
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
                                 polish_converged=bool(polished.converged), **read(polished.x))
                    stage["vs_settled_flow_rel"] = (
                        None if settled is None
                        else flow_distances(arrays, polished.x, settled)["flow_rel"])
                    stages.append(stage)
                    print(f"  stage {stage['iterations']:>6d}  loop {loop_seconds:8.1f}s  polish "
                          f"{polish_seconds:6.1f}s ({polished.method}, residual "
                          f"{polished.residual:.1e})  gap to the anchor {stage['gap_to_ue']:.4e}  "
                          f"total cost over the anchor {stage['total_cost_over_ue']:.3e}  "
                          f"conserves {stage['conserves']}  stop: {stage['stop']}", flush=True)
            if out_of_budget is not None:
                exhibit.to_be_continued(name, mu, out_of_budget)
                continue

            record.update({f"stage_{key}": [stage[key] for stage in stages] for key in stages[0]})
            # Two scalars beside the per-stage lists, under the names the validator reads: one stage
            # whose polish stopped above tolerance, or whose flow lost demand, marks the whole row.
            record.update(polish_converged=all(stage["polish_converged"] for stage in stages),
                          conserves=all(stage["conserves"] for stage in stages),
                          loop_stopped_by_its_own_test=stages[-1]["stop"] != "iteration limit")
            record["seconds"] = time.perf_counter() - started
            exhibit.emit(record)
            written += 1
            print(f"  tau={exhibit.grid_value(name, mu):<5g} mu={mu:<9.4g} {len(stages)} stages, "
                  f"gap to the anchor {stages[0]['gap_to_ue']:.3e} at {stages[0]['iterations']} "
                  f"iterations and {stages[-1]['gap_to_ue']:.3e} at {stages[-1]['iterations']}, "
                  f"fixed {record['fixed_gap_to_ue']:.3e}", flush=True)

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
