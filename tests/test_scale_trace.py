"""The trace of the scale cell: its declaration, its single pass through the loop, and its record."""
from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from helpers import require_networks

from endogenous_sue import corpus
from endogenous_sue.config import (
    DEFAULTS,
    EXHIBIT_CELLS,
    SCALE_CELLS,
    SCALE_TRACE_CELLS,
    TAU_EXHIBITS,
    TRACE_ITERATIONS,
)
from endogenous_sue.equilibrium import SupportRule, polish, solve, solve_phase1
from endogenous_sue.network import NetworkArrays


def test_the_trace_is_declared_on_the_scale_cell_and_starts_on_the_free_flow_support():
    assert EXHIBIT_CELLS["scale_trace"] == SCALE_TRACE_CELLS
    assert SCALE_TRACE_CELLS[:len(SCALE_CELLS)] == SCALE_CELLS
    assert "scale_trace" in TAU_EXHIBITS
    assert list(TRACE_ITERATIONS) == sorted(set(TRACE_ITERATIONS)) and TRACE_ITERATIONS[0] >= 1
    # The loop builds its support at the first iteration, from the free-flow cost, and next at the
    # first iteration past the rebuild interval. A first count beyond that would read a rebuilt
    # support, and the trace would no longer start where the fixed-support model stands.
    assert TRACE_ITERATIONS[0] <= DEFAULTS.support_rebuild_interval


def test_a_traced_tier_cell_is_the_instance_the_consistency_exhibit_solved():
    """Beyond the scale cell the trace reads the loop whose result the consistency exhibit reports. The
    trace loads every network under the scale exhibit's convention for zero-cost through links, so on
    such a cell the convention must change nothing, or the trace would read a different instance."""
    require_networks()
    extra = [cell for cell in SCALE_TRACE_CELLS if cell not in SCALE_CELLS]
    assert extra, "no tier cell is traced"
    for name, _ in extra:
        net, od = corpus.load(name)
        assert not corpus.zero_cost_through_links(net).any(), f"{name} has a zero-cost through link"
        converted, converted_od = corpus.load_with_through_cost(name)
        assert np.array_equal(np.asarray(converted["fft"], dtype=float),
                              np.asarray(net["fft"], dtype=float))
        assert np.array_equal(converted_od, od)


def test_the_stages_are_one_pass_through_the_loop():
    """Each stage resumes the stage before it, and holds the state an uninterrupted loop holds there."""
    require_networks()
    import reproduction.exhibits.scale_trace as scale_trace

    net, od = corpus.load("SiouxFalls")
    counts = (3, 7, 12, 25)
    with tempfile.TemporaryDirectory() as scratch:
        passes = list(scale_trace.staged(net, od, 0.5, DEFAULTS, counts, Path(scratch) / "state.npz"))

    assert [phase1.iterations for phase1, _ in passes] == list(counts)
    assert all(phase1.stopped_on == "iteration limit" for phase1, _ in passes)
    assert [phase1.resumed_from for phase1, _ in passes] == [None, 3, 7, 12], \
        "a stage started the loop again instead of continuing it"
    seconds = [elapsed for _, elapsed in passes]
    assert seconds == sorted(seconds) and seconds[0] > 0.0, "the loop's seconds are not cumulative"
    for (phase1, _), count in zip(passes, counts):
        direct = solve_phase1(net, od, 0.5, replace(DEFAULTS, max_phase1_iterations=count),
                              rule=SupportRule.DAMPED)
        assert np.allclose(phase1.x, direct.x, rtol=1e-10, atol=1e-10), \
            f"the staged flow at {count} iterations is not the uninterrupted loop's"
        finite = np.isfinite(direct.potential)
        assert np.array_equal(finite, np.isfinite(phase1.potential))
        assert np.allclose(phase1.potential[finite], direct.potential[finite], rtol=1e-10, atol=1e-10), \
            f"the staged support at {count} iterations is not the uninterrupted loop's"


def test_a_state_read_before_the_first_rebuild_polishes_to_the_fixed_support_flow():
    """Where the trace starts: on a congested network, and not only on one whose every gap is zero."""
    require_networks()
    import reproduction.exhibits.scale_trace as scale_trace

    net, od = corpus.load("SiouxFalls")
    with tempfile.TemporaryDirectory() as scratch:
        first, _ = next(scale_trace.staged(net, od, 0.5, DEFAULTS, (DEFAULTS.support_rebuild_interval,),
                                           Path(scratch) / "state.npz"))
    early = polish(net, od, 0.5, first.x, first.potential, DEFAULTS)
    fixed = solve(net, od, 0.5, DEFAULTS, rule=SupportRule.FIXED)
    endogenous = solve(net, od, 0.5, DEFAULTS, rule=SupportRule.DAMPED)
    scale = float(np.linalg.norm(fixed.x))
    assert early.converged and fixed.converged
    assert float(np.linalg.norm(early.x - fixed.x)) <= 1e-8 * scale
    assert float(np.linalg.norm(endogenous.x - fixed.x)) > 1e-3 * scale, \
        "the two supports give one flow here, so the comparison above shows nothing"


def test_a_stage_stopped_by_the_limit_is_not_read_as_a_failed_result_and_a_failed_polish_is():
    from reproduction.tools import validate_results

    assert "scale_trace" in validate_results.SINKS
    assert validate_results.RERUN_KEYS["scale_trace"] == ("network", "tau")
    row = dict(network="any", tau=200.0, stage_stop=["iteration limit", "iteration limit"],
               stage_polish_converged=[True, True], polish_converged=True, conserves=True,
               fixed_stopped_on="support settled", ue_converged=True)
    assert validate_results.check_convergence("scale_trace", [row]) == ([], [])
    _, reported = validate_results.check_convergence("scale_trace", [dict(row, polish_converged=False)])
    assert reported, "a stage whose polish stopped above tolerance passed as a result"


def test_the_exhibit_writes_one_record_whose_stages_start_at_the_fixed_support_and_end_at_the_route():
    require_networks()
    import reproduction.exhibits.records as records
    import reproduction.exhibits.scale as scale
    import reproduction.exhibits.scale_trace as scale_trace

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        sink = scratch / "scale_trace" / "SiouxFalls_tau10.jsonl"
        with mock.patch.dict(records.EXHIBIT_CELLS, {"scale_trace": (("SiouxFalls", 10.0),)}), \
                mock.patch.object(scale_trace, "FLOWS", scratch / "flows"):
            status = scale_trace.main(["--networks", "SiouxFalls", "--dispersions", "10",
                                       "--out", str(sink), "--checkpoint-dir", str(scratch / "ckpt")])
        assert status == 0
        rows = [json.loads(line) for line in sink.read_text().splitlines() if line.strip()]
        assert len(rows) == 1
        row = rows[0]
        assert (scratch / "ue" / "SiouxFalls.npz").is_file(), "the anchor was not cached beside the sink"
        assert not (scratch / "ckpt").exists() or not any((scratch / "ckpt").iterdir()), \
            "the trace left state in the run's checkpoint directory"

    assert row["tau"] == 10.0 and abs(row["mu"] * row["cbar"] - 10.0) < 1e-9
    assert row["trace_iterations"] == list(TRACE_ITERATIONS)
    stages = len(row["stage_iterations"])
    assert stages >= 2
    for key in ("stop", "loop_seconds", "polish_seconds", "polish_residual", "polish_method",
                "polish_converged", "gap_to_ue", "total_cost_over_ue", "conserves", "arrivals",
                "vs_settled_flow_rel"):
        assert len(row[f"stage_{key}"]) == stages, f"stage_{key} does not have one entry per stage"
    assert row["stage_iterations"] == sorted(set(row["stage_iterations"]))
    assert all(read <= declared for read, declared in zip(row["stage_iterations"], TRACE_ITERATIONS))
    assert row["stage_loop_seconds"] == sorted(row["stage_loop_seconds"])
    assert row["polish_converged"] and row["conserves"] and row["fixed_conserves"]

    # No settled flow is deposited for this network, and the record says so instead of a distance.
    assert row["settled_flow_file"] is None and row["settled_flow_sha256"] is None
    assert row["stage_vs_settled_flow_rel"] == [None] * stages

    # The first stage is read before the loop's first rebuild, on the free-flow support, so it is
    # the fixed-support model's flow. The network is congested, so that flow has a gap to speak of.
    assert row["stage_iterations"][0] == TRACE_ITERATIONS[0] and row["stage_stop"][0] == "iteration limit"
    assert row["fixed_gap_to_ue"] > 1e-3
    assert abs(row["stage_gap_to_ue"][0] - row["fixed_gap_to_ue"]) <= 1e-8 * row["fixed_gap_to_ue"]

    # The loop stops by its own test on this network, and that stage is the practical route's flow.
    assert row["loop_stopped_by_its_own_test"] and row["stage_stop"][-1] != "iteration limit"
    assert all(stop == "iteration limit" for stop in row["stage_stop"][:-1])
    net, od = corpus.load_with_through_cost("SiouxFalls")
    arrays = NetworkArrays.from_dict(net)
    route = solve(net, od, row["mu"], DEFAULTS, rule=SupportRule.DAMPED)
    assert route.converged and route.phase1.iterations == row["stage_iterations"][-1]
    gap, _ = scale.gap_to_ue(arrays, arrays.topology(), od, route.x)
    assert abs(row["stage_gap_to_ue"][-1] - gap) <= 1e-9
    assert abs(gap - row["fixed_gap_to_ue"]) > 1e-4, \
        "the route and the fixed support have one gap here, so the two comparisons above show nothing"
