"""The exhibits run on every cell of the design: the equilibrium restricted to the free-flow support,
path-based logit by column generation, the entropy gap, the reading of Chicago-Sketch, accuracy against
wall time, and the exact route's timing."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
from helpers import require_networks

from endogenous_sue import corpus
from endogenous_sue.config import (
    BUDGET_MULTIPLES,
    CERTIFICATE_TIER,
    CONSISTENCY_CELLS,
    DEDICATED_CENTROID_NETWORKS,
    DEFAULTS,
    EXHIBIT_CELLS,
    PLATEAU_RATIO,
    SCALE_CELLS,
    TAU_EXHIBITS,
    TAU_GRID,
    TRACE_ITERATIONS,
)
from endogenous_sue.equilibrium import SupportRule, solve
from endogenous_sue.loading import absorbing, load_destination
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import active_for_dest, kahn_order
from endogenous_sue.tntp import read_network


def bypass_network():
    """Origin 1 to destination 2 through A (node 3), with a bypass A to B (node 4) that the free-flow
    support leaves out.

    At free flow the cost to the destination is 1 from A and 3 from B, so the bypass A to B runs the
    wrong way and O to B is no better than O to A. The exit A to D has capacity 2, so under a demand of
    10 the user equilibrium sends most of it along A to B to D, which the free-flow support excludes.
    All links cost more than zero and the graph is acyclic, so the full-graph model is well posed at
    every sensitivity.
    """
    net = dict(tail=np.array([1, 3, 1, 4, 3]), head=np.array([3, 2, 4, 2, 4]),
               fft=np.array([1.0, 1.0, 5.0, 3.0, 0.5]), capacity=np.array([1e6, 2.0, 1e6, 1e6, 1e6]),
               b=np.full(5, 0.15), power=np.full(5, 4.0), n_nodes=4, n_zones=2, first_thru=3)
    od = np.zeros((2, 2))
    od[0, 1] = 10.0
    return net, od


def test_the_new_exhibits_are_declared_on_the_design_and_keyed_by_sharpness():
    assert EXHIBIT_CELLS["budget_trace"] == CONSISTENCY_CELLS
    assert EXHIBIT_CELLS["pathbased_cg"] == CONSISTENCY_CELLS
    expected = tuple((name, TAU_GRID[-1]) for name in CERTIFICATE_TIER) + tuple(
        (name, TAU_GRID[-1]) for name, _ in SCALE_CELLS)
    assert EXHIBIT_CELLS["restricted_ue"] == expected
    for name in ("budget_trace", "pathbased_cg", "restricted_ue"):
        assert name in TAU_EXHIBITS
    assert list(BUDGET_MULTIPLES) == sorted(BUDGET_MULTIPLES) and BUDGET_MULTIPLES[0] == 1.0
    assert 0.0 < PLATEAU_RATIO < 1.0


def test_the_restricted_equilibrium_keeps_to_its_support_and_shows_the_exclusion_error():
    from reproduction.exhibits.deterministic import restricted_potentials, solve_ue
    from reproduction.exhibits.restricted_ue import free_flow_supports

    net, od = bypass_network()
    arrays = NetworkArrays.from_dict(net)
    topo = arrays.topology()
    support = free_flow_supports(topo, od, arrays.fft)
    assert support[1].tolist() == [True, True, False, True, False]
    pi = restricted_potentials(topo, arrays.fft, support, od)
    assert pi[0, 1] == 2.0 and pi[2, 1] == 1.0 and pi[3, 1] == 3.0

    restricted = solve_ue(net, od, support=support)
    assert restricted["converged"]
    x = restricted["x"]
    assert x[2] == 0.0 and x[4] == 0.0 and abs(x[1] - 10.0) < 1e-9
    # All ten on A to D cost 1 + 94.75 each, against 4.5 by the bypass at that cost.
    assert abs(restricted["unrestricted_relative_gap"] - (1.0 - 45.0 / 957.5)) < 1e-9

    free = solve_ue(net, od)
    assert free["converged"] and free["x"][4] > 5.0
    assert "unrestricted_relative_gap" not in free


def test_column_generation_stops_at_a_set_that_holds_a_shortest_path_at_its_own_cost():
    from reproduction.exhibits.pathbased import demanded_pairs, shortest_path_set, solve_pathbased_cg

    net, od = bypass_network()
    arrays = NetworkArrays.from_dict(net)
    topo = arrays.topology()
    pairs, _ = demanded_pairs(od)
    assert [tuple(route) for route in shortest_path_set(arrays, topo, arrays.fft, pairs)] == [(0, 1)]
    cg = solve_pathbased_cg(arrays, topo, od, 1.0)
    assert cg["stopped_on"] == "no new path" and cg["status"] == "converged"
    assert cg["rounds"] >= 2 and cg["n_paths"] == 2
    assert [entry["added"] for entry in cg["history"]][-1] == 0
    assert cg["x"][4] > 0.0, "the bypass that congestion brings into use is not in the set"
    held = {tuple(route) for route in shortest_path_set(arrays, topo, arrays.cost(cg["x"]), pairs)}
    assert held <= {(0, 1), (0, 4, 3)}


def test_the_two_forms_of_the_entropy_gap_agree_and_bound_the_product_gap_of_any_flow():
    from reproduction.exhibits.comparator import (
        entropy_gap,
        entropy_gap_flows,
        flow_distances,
        solve_full_graph,
    )
    from reproduction.exhibits.pathbased import solve_pathbased_cg

    net, od = bypass_network()
    arrays = NetworkArrays.from_dict(net)
    topo = arrays.topology()
    mu = 1.0
    fixed = solve(net, od, mu, DEFAULTS, rule=SupportRule.FIXED)
    assert fixed.converged
    free_flow = potentials(topo, arrays.fft)
    active = absorbing(topo, active_for_dest(topo, free_flow[:, 1], 1), 1)
    by_destination = np.zeros((2, arrays.n_links))
    by_destination[1] = load_destination(topo, od, mu, arrays.cost(fixed.x), 1, active,
                                         kahn_order(topo, active))
    loaded = entropy_gap(arrays, topo, od, mu, fixed.x, free_flow)["gap"]
    divergence = entropy_gap_flows(arrays, topo, od, mu, fixed.x, by_destination)["gap"]
    assert loaded > 0.0 and abs(loaded - divergence) <= 1e-12 * loaded

    reference = solve_full_graph(net, od, mu)
    assert reference["status"] == "converged"
    cg = solve_pathbased_cg(arrays, topo, od, mu)
    bound = entropy_gap_flows(arrays, topo, od, mu, cg["x"], cg["by_destination"])["gap"]
    product = flow_distances(arrays, cg["x"], reference["x"])["product_gap"]
    assert 0.0 <= product <= bound * (1.0 + 1e-6) + 1e-9


def test_a_declared_network_has_dedicated_centroids_and_is_read_with_transit_blocked():
    require_networks()
    for name in DEDICATED_CENTROID_NETWORKS:
        network_path, trips_path = corpus.paths(name)
        header, _ = read_network(network_path, trips_path)
        assert int(header["first_thru"]) <= 1, f"{name}'s header already blocks transit"
        net, _ = corpus.load(name)
        assert int(net["first_thru"]) == int(net["n_zones"]) + 1
        assert NetworkArrays.from_dict(net).topology().no_thru
        n_zones = int(net["n_zones"])
        tail, head = np.asarray(net["tail"]), np.asarray(net["head"])
        for zone in range(1, n_zones + 1):
            into, out = tail[head == zone], head[tail == zone]
            assert into.size == 1 and out.size == 1 and into[0] == out[0] and into[0] > n_zones, \
                f"zone {zone} of {name} is not joined to one road node by one connector each way"


def _run(module, name, scratch, tau):
    import reproduction.exhibits.records as records
    sink = scratch / name / f"SiouxFalls_tau{tau:g}.jsonl"
    with mock.patch.dict(records.EXHIBIT_CELLS, {name: (("SiouxFalls", float(tau)),)}):
        status = module.main(["--networks", "SiouxFalls", "--dispersions", f"{tau:g}", "--out", str(sink),
                              "--checkpoint-dir", str(scratch / "ckpt")])
    assert status == 0
    rows = [json.loads(line) for line in sink.read_text().splitlines() if line.strip()]
    assert len(rows) == 1
    return rows[0]


def test_the_budget_trace_writes_every_stage_with_its_anchors():
    """And times its free-flow solve, the unit of every budget, only after one untimed solve has
    compiled the kernels: the first call of a process carries the compilation, which on Sioux Falls is
    most of the solve's time."""
    require_networks()
    import reproduction.exhibits.budget_trace as budget_trace
    import reproduction.exhibits.records as records

    calls = []

    def logged(source, real):
        def wrapper(*args, **kwargs):
            calls.append((source, kwargs.get("rule")))
            return real(*args, **kwargs)
        return wrapper

    with mock.patch.object(records, "solve", logged("warm-up", records.solve)), \
            mock.patch.object(budget_trace, "solve", logged("timed", budget_trace.solve)), \
            tempfile.TemporaryDirectory() as scratch:
        row = _run(budget_trace, "budget_trace", Path(scratch), 10.0)
    assert calls[:2] == [("warm-up", SupportRule.FIXED), ("timed", SupportRule.FIXED)]
    assert row["kernels_warmed"] is True
    stages = len(row["stage_iterations"])
    assert stages >= 2 and row["trace_iterations"] == list(TRACE_ITERATIONS)
    for key in ("loop_seconds", "polish_seconds", "gap_to_ue", "vs_ue_cost_rel", "entropy_gap",
                "full_well_posed", "vs_full_cost_rel", "conserves"):
        assert len(row[f"stage_{key}"]) == stages, key
    assert all(row["stage_full_well_posed"]) and row["full_status"] == "converged"
    assert row["fixed_full_well_posed"] and row["fixed_entropy_gap"] > 0.0
    assert row["loop_stopped_by_its_own_test"] and row["polish_converged"] and row["conserves"]
    assert abs(row["stage_gap_to_ue"][0] - row["fixed_gap_to_ue"]) <= 1e-8 * row["fixed_gap_to_ue"]
    # The route's flow is closer to the deterministic equilibrium than the free-flow support's here.
    assert row["stage_vs_ue_cost_rel"][-1] < row["fixed_vs_ue_cost_rel"]


def test_the_column_generation_exhibit_measures_the_arm_against_both_anchors():
    require_networks()
    import reproduction.exhibits.pathbased_cg as pathbased_cg

    with tempfile.TemporaryDirectory() as scratch:
        row = _run(pathbased_cg, "pathbased_cg", Path(scratch), 10.0)
    assert row["cg_stopped_on"] == "no new path" and row["cg_status"] == "converged"
    assert row["cg_conserves"] and row["cg_n_paths"] >= 528
    assert row["full_well_posed"] and row["full_status"] == "converged"
    assert 0.0 <= row["cg_vs_full_product_gap"] <= row["cg_entropy_gap"] * (1.0 + 1e-6) + 1e-9
    assert row["cg_vs_ue_cost_rel"] > 0.0 and row["fixed_seconds"] > 0.0


def test_the_two_stopping_rules_read_the_stages_as_declared():
    """A hand-made trace row whose answers can be read off by hand. The budget rule takes the last
    stage whose loop and polish time fit the budget, and the free-flow support before any does. The
    plateau rule stops at the first stage whose gap is more than nine tenths of the one before, keeps
    the smallest gap up to there, and is charged every polish up to its stop."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction" / "tools"))
    from reproduction.tools.build_tables import budget_answer, plateau_answer

    record = dict(fixed_seconds=1.0, fixed_vs_ue_cost_rel=0.1, loop_stopped_by_its_own_test=True,
                  stage_iterations=[10, 20, 30, 50], stage_loop_seconds=[0.1, 0.5, 1.5, 3.0],
                  stage_polish_seconds=[0.5, 0.4, 0.4, 0.4], stage_gap_to_ue=[0.05, 0.02, 0.019, 0.0185],
                  stage_vs_ue_cost_rel=[0.1, 0.03, 0.028, 0.027])
    assert budget_answer(record, 0.5) == (0.1, None)
    assert budget_answer(record, 1.0) == (0.03, 1)
    assert budget_answer(record, 2.0) == (0.028, 2)
    assert budget_answer(record, 10.0) == (0.027, 3)
    answer = plateau_answer(record, ratio=PLATEAU_RATIO)
    assert answer["stop"] == 2 and answer["kept"] == 2
    assert abs(answer["seconds"] - (1.5 + 0.5 + 0.4 + 0.4)) < 1e-12
    assert answer["distance"] == 0.028 and answer["route_distance"] == 0.027


def test_the_budget_figure_draws_the_budget_rule_and_only_rows_timed_after_compilation():
    """The figure's step curve is the budget rule at every budget from the first flow in hand: when a
    later stage's solve is fast enough to be in hand before an earlier one, and when no stage is in hand
    before the free-flow solve ends. A cell whose latest row timed the free-flow solve with the
    compilation inside is not drawn."""
    import contextlib
    import importlib.util
    import io
    import sys
    import unittest
    if importlib.util.find_spec("matplotlib") is None:
        raise unittest.SkipTest("matplotlib is not installed")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction" / "tools"))
    from reproduction.tools import build_figures
    from reproduction.tools.build_tables import budget_answer

    early = dict(network=CERTIFICATE_TIER[0], tau=20.0, kernels_warmed=True, fixed_seconds=1.0,
                 fixed_vs_ue_cost_rel=0.1, loop_stopped_by_its_own_test=True,
                 stage_iterations=[10, 20, 30, 50], stage_loop_seconds=[0.1, 0.5, 1.5, 3.0],
                 stage_polish_seconds=[1.5, 0.4, 0.4, 0.4], stage_gap_to_ue=[0.05, 0.02, 0.019, 0.0185],
                 stage_vs_ue_cost_rel=[0.1, 0.03, 0.028, 0.027])
    late = dict(early, stage_loop_seconds=[1.2, 1.4, 2.0, 3.0], stage_polish_seconds=[0.4] * 4)
    for record in (early, late):
        xs, ys = build_figures._budget_steps(record)
        assert xs[0] == (0.9 if record is early else 1.0)
        for multiple in (0.95, 1.0, 1.5, 1.6, 1.7, 2.0, 2.5, 3.4, 5.0, 10.0):
            if multiple < xs[0]:
                continue
            drawn = ys[max(i for i, x in enumerate(xs) if x <= multiple)]
            value, _ = budget_answer(record, multiple)
            assert abs(drawn - value / record["fixed_vs_ue_cost_rel"]) < 1e-12, (multiple, drawn, value)

    cold = dict(early, kernels_warmed=False, fixed_seconds=0.6)
    for rows, drawn_expected in (([cold, early], True), ([early, cold], False)):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "budget_trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            saved = build_figures.RESULTS, build_figures.FIGURES
            build_figures.RESULTS = build_figures.FIGURES = Path(root)
            try:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    drawn = build_figures.fig7_budget()
                written = Path(root, "fig7_budget.pdf").is_file()
            finally:
                build_figures.RESULTS, build_figures.FIGURES = saved
        assert drawn is drawn_expected and written is drawn_expected
        if drawn_expected:
            assert "1 panel(s), 1 cell(s)" in out.getvalue()
        else:
            assert "1 cell(s) whose latest row timed the free-flow solve" in out.getvalue()


def test_the_count_figure_counts_the_cells_the_budget_rule_puts_closer():
    """At each marked budget the count figure gives the number of cells whose flow in hand under the
    budget rule is closer to the user equilibrium than the free-flow support's, which is the count the
    text reports. A stage in hand exactly at the budget counts, and a cell whose every stage is farther
    is never counted."""
    import contextlib
    import importlib.util
    import io
    import sys
    import unittest
    if importlib.util.find_spec("matplotlib") is None:
        raise unittest.SkipTest("matplotlib is not installed")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction" / "tools"))
    from reproduction.tools import build_figures

    base = dict(network=CERTIFICATE_TIER[0], kernels_warmed=True, fixed_seconds=1.0,
                fixed_vs_ue_cost_rel=0.1, loop_stopped_by_its_own_test=True, stage_iterations=[10, 20],
                stage_gap_to_ue=[0.05, 0.02])
    fast = dict(base, tau=20.0, stage_loop_seconds=[0.2, 0.5], stage_polish_seconds=[0.3, 0.3],
                stage_vs_ue_cost_rel=[0.2, 0.03])
    slow = dict(base, tau=50.0, stage_loop_seconds=[1.5, 3.0], stage_polish_seconds=[0.5, 0.5],
                stage_vs_ue_cost_rel=[0.05, 0.04])
    never = dict(base, tau=100.0, stage_loop_seconds=[0.5, 1.0], stage_polish_seconds=[0.1, 0.1],
                 stage_vs_ue_cost_rel=[0.3, 0.2])
    with tempfile.TemporaryDirectory() as root:
        Path(root, "budget_trace.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in (fast, slow, never)))
        saved = build_figures.RESULTS, build_figures.FIGURES
        build_figures.RESULTS = build_figures.FIGURES = Path(root)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                drawn = build_figures.fig8_budget_count()
            written = Path(root, "fig8_budget_count.pdf").is_file()
        finally:
            build_figures.RESULTS, build_figures.FIGURES = saved
    assert drawn and written
    assert "3 cell(s), closer at 1 times on 1, 2 times on 2, 5 times on 2" in out.getvalue()


def test_the_exact_timing_run_is_the_sweep_on_its_declared_cells_and_keeps_no_flows():
    """The exact route timed after the kernels are compiled: the same code as the
    tau-keyed sweep, on short cells of the seven smaller networks, leaving the flows the other exhibits
    read untouched."""
    from endogenous_sue.config import EXACT_TIMING_CELLS
    cells = EXHIBIT_CELLS["exact_timing"]
    assert cells == EXACT_TIMING_CELLS and len(cells) == 36 and len(set(cells)) == 36
    assert "exact_timing" in TAU_EXHIBITS
    assert set(cells) <= set(CONSISTENCY_CELLS)
    assert not any(name == "Chicago-Sketch" for name, _ in cells)
    exhibits = Path(__file__).resolve().parents[1] / "reproduction" / "exhibits"
    source = (exhibits / "exact_timing.py").read_text()
    assert 'main(exhibit_name="exact_timing", keep_flows=False)' in source

    require_networks()
    import reproduction.exhibits.certificate_sweep as sweep
    import reproduction.exhibits.records as records
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        sink = scratch / "exact_timing" / "SiouxFalls_tau20.jsonl"
        with mock.patch.dict(records.EXHIBIT_CELLS, {"exact_timing": (("SiouxFalls", 20.0),)}), \
                mock.patch.object(sweep, "FLOWS", scratch / "flows"):
            status = sweep.main(["--networks", "SiouxFalls", "--dispersions", "20", "--out", str(sink),
                                 "--checkpoint-dir", str(scratch / "ckpt")],
                                exhibit_name="exact_timing", keep_flows=False)
        assert status == 0
        rows = [json.loads(line) for line in sink.read_text().splitlines() if line.strip()]
        assert len(rows) == 1 and rows[0]["exhibit"] == "exact_timing"
        assert rows[0]["kernels_warmed"] is True and rows[0]["certified"] and rows[0]["kind"] == "strict"
        assert rows[0]["flow_file"] is None
        assert not any((scratch / "flows").glob("*.npz"))


def test_the_validator_refuses_a_budget_or_timing_row_timed_with_the_compilation_inside():
    from reproduction.tools.validate_results import WARM_TIMED_SINKS, check_warm

    assert set(WARM_TIMED_SINKS) == {"budget_trace", "exact_timing"}
    warm = dict(network="SiouxFalls", tau=10.0, kernels_warmed=True)
    cold = dict(network="SiouxFalls", tau=20.0)
    for name in WARM_TIMED_SINKS:
        assert check_warm(name, [warm]) == ([], [])
        problems, _ = check_warm(name, [warm, cold])
        assert len(problems) == 1 and "SiouxFalls tau=20.0" in problems[0]
    assert check_warm("consistency", [cold]) == ([], [])


def test_the_tables_read_each_time_after_the_compilation():
    """The free-flow time from the budget trace's warm rows only, the exact route's from the timing run
    where it holds the cell with the same verdict, and the traced cell from the budget trace where that
    row is warm."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction" / "tools"))
    from reproduction.exhibits.records import traced_rows
    from reproduction.tools.build_tables import exact_time, free_flow_time

    swept = dict(network="SiouxFalls", tau=20.0, certified=True, kind="strict", seconds=0.82)
    timed = dict(swept, seconds=0.31, kernels_warmed=True)
    key = ("SiouxFalls", 20.0)
    assert exact_time(swept, {key: timed}) == 0.31
    assert exact_time(swept, {}) == 0.82
    assert exact_time(swept, {key: dict(timed, kind="relaxed")}) == 0.82
    assert exact_time(swept, {key: dict(timed, kernels_warmed=None)}) == 0.82
    assert exact_time(None, {}) is None

    traces = {key: dict(fixed_seconds=0.05, kernels_warmed=True),
              ("SiouxFalls", 50.0): dict(fixed_seconds=0.58)}
    assert free_flow_time("SiouxFalls", 20, traces) == 0.05
    assert free_flow_time("SiouxFalls", 50, traces) is None
    assert free_flow_time("SiouxFalls", 100, traces) is None

    trace = [dict(network="Chicago-Sketch", tau=200.0, fixed_seconds=5.55, source="trace"),
             dict(network="Berlin-Center", tau=200.0, fixed_seconds=30.4, source="trace")]
    budget = [dict(network="Chicago-Sketch", tau=200.0, fixed_seconds=4.6, source="budget, cold"),
              dict(network="Chicago-Sketch", tau=200.0, fixed_seconds=4.1, source="budget",
                   kernels_warmed=True),
              dict(network="SiouxFalls", tau=200.0, kernels_warmed=True, source="budget")]
    rows = traced_rows(trace, budget)
    assert set(rows) == {("Chicago-Sketch", 200.0), ("Berlin-Center", 200.0)}
    assert rows[("Chicago-Sketch", 200.0)]["source"] == "budget"
    assert rows[("Berlin-Center", 200.0)]["source"] == "trace"
    assert traced_rows(trace, budget[:1])[("Chicago-Sketch", 200.0)]["source"] == "trace"
