"""The sharpness tables say what a cell is when it is not a plain measurement.

Three kinds of cell are not one: a distance of exactly zero (the reference solve returned the flow it
was started at), an arm that stopped before its tolerance, and a threshold read off a grid on which
some cell carries no verdict.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from endogenous_sue.config import CERTIFICATE_TIER, MARGIN_REVISION, TAU_DEFAULT, TAU_GRID
from reproduction.tools import build_tables
from reproduction.tools.build_tables import ARM_NAME, AT_REFERENCE, REFERENCE_SHORT, STOPPED_SHORT
from reproduction.tools.validate_results import check_convergence, check_coverage

NETWORK = CERTIFICATE_TIER[0]
SHARPEST = float(max(TAU_GRID))
STAR = r"\textsuperscript{*}"


def _printed(table, **sinks) -> str:
    """What one table function prints over sinks written to a scratch root."""
    with tempfile.TemporaryDirectory() as root:
        for name, records in sinks.items():
            Path(root, f"{name}.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records))
        saved, build_tables.RESULTS = build_tables.RESULTS, Path(root)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                table()
        finally:
            build_tables.RESULTS = saved
    return out.getvalue()


def _line(text: str, *needles: str) -> str:
    found = [line for line in text.splitlines() if all(needle in line for needle in needles)]
    assert len(found) == 1, (needles, found)
    return found[0]


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.rstrip("\\ ").split("&")]


def _consistency(tau=SHARPEST, **fields):
    record = dict(network=NETWORK, tau=tau, mu=1.0, full_status="converged", full_final_gap=4.5e-11,
                  fixed_vs_full_cost_rel=0.2, practical_vs_full_cost_rel=3e-4)
    record.update(fields)
    return record


class DistanceTableTest(unittest.TestCase):
    def test_the_table_has_one_column_per_grid_value_and_an_absent_cell_is_not_a_number(self):
        text = _printed(build_tables.dichotomy, consistency=[_consistency()])
        header = _cells(text.splitlines()[0])
        self.assertEqual(len(header), 2 + len(TAU_GRID))
        fixed = _cells(_line(text, ARM_NAME["fixed"]))
        self.assertEqual(fixed[2:-1], ["n.d."] * (len(TAU_GRID) - 1))
        self.assertEqual(fixed[-1], "$0.2$")

    def test_the_exact_route_has_a_row_only_where_its_flow_was_deposited(self):
        self.assertNotIn(ARM_NAME["exact"],
                         _printed(build_tables.dichotomy, consistency=[_consistency()]))
        text = _printed(build_tables.dichotomy,
                        consistency=[_consistency(exact_vs_full_cost_rel=2e-4)])
        self.assertEqual(_cells(_line(text, ARM_NAME["exact"], "&"))[-1], r"$2.00\times10^{-4}$")

    def test_a_distance_of_exactly_zero_is_printed_as_below_tolerance_and_named_under_the_table(self):
        text = _printed(build_tables.dichotomy,
                        consistency=[_consistency(practical_vs_full_cost_rel=0.0)])
        practical = _cells(_line(text, ARM_NAME["practical"], "&"))
        self.assertEqual(practical[-1], AT_REFERENCE)
        self.assertNotIn("$0$", text)
        note = _line(text, "% " + AT_REFERENCE)
        self.assertIn(f"tau={SHARPEST:g} (4.5e-11)", note)
        self.assertIn(r"\newcommand{\NFULLBELOWTOL}{1}", text)

    def test_an_arm_that_stopped_short_keeps_its_number_and_carries_the_mark(self):
        text = _printed(build_tables.dichotomy, consistency=[_consistency(
            pathbased_vs_full_cost_rel=9.8e-5, pathbased_status="limit", pathbased_gap=5.3e-5)])
        pathbased = _cells(_line(text, ARM_NAME["pathbased"], "&"))[-1]
        self.assertTrue(pathbased.endswith(STOPPED_SHORT), pathbased)
        self.assertIn("9.80", pathbased)
        self.assertNotIn(STOPPED_SHORT, _line(text, ARM_NAME["fixed"]))
        self.assertIn("(5.3e-05)", _line(text, "% " + STOPPED_SHORT))
        self.assertIn(r"\newcommand{\NPATHSHORT}{1}", text)

    def test_every_arm_is_marked_where_the_reference_stopped_short_and_the_cell_is_named_once(self):
        text = _printed(build_tables.dichotomy, consistency=[_consistency(
            full_status="limit", full_final_gap=1.1e-6)])
        for arm in (ARM_NAME["fixed"], ARM_NAME["practical"]):
            self.assertTrue(_cells(_line(text, arm, "&"))[-1].endswith(REFERENCE_SHORT))
        note = _line(text, "% " + REFERENCE_SHORT)
        self.assertEqual(note.count(f"tau={SHARPEST:g}"), 1)
        self.assertIn("(1.1e-06)", note)
        self.assertIn(r"\newcommand{\NFULLDEFINED}{0}", text)


class BoundCountTest(unittest.TestCase):
    """The bound of Theorem A' is counted only where a measured product gap stands against it."""

    def _bound(self, arm, g, e, product, distance):
        return {f"{arm}_gap_gap": g, f"{arm}_entropy_gap": e, f"{arm}_vs_full_product_gap": product,
                f"{arm}_vs_full_cost_rel": distance}

    def test_a_flow_the_reference_returned_is_set_aside_and_cannot_read_as_a_failed_bound(self):
        record = dict(network=NETWORK, tau=SHARPEST, mu=1.0, full_status="converged")
        record.update(self._bound("fixed", 1.0, 1.0, 1.0, 0.2))
        # Rounding of either sign on both gaps, and a product gap that is zero by construction.
        record.update(self._bound("practical", -5.3e-11, 3.1e-14, 0.0, 0.0))
        text = _printed(build_tables.gap_certificate, consistency=[record])
        self.assertIn(r"\newcommand{\NAPRIMECELLS}{1}", text)
        self.assertIn(r"\newcommand{\NAPRIMEHOLDS}{1}", text)
        self.assertIn(r"\newcommand{\NAPRIMEATREF}{1}", text)

    def test_the_bound_is_the_entropy_gap_alone(self):
        record = dict(network=NETWORK, tau=SHARPEST, mu=1.0, full_status="converged")
        # Below twice the two gaps together and above the entropy gap: the bound is the entropy gap
        # alone, so it fails here and is counted as failing.
        record.update(self._bound("fixed", 1.0, 0.5, 0.8, 0.2))
        record.update(self._bound("practical", 1.0, 0.5, 0.4, 0.1))
        text = _printed(build_tables.gap_certificate, consistency=[record])
        self.assertIn(r"\newcommand{\NAPRIMECELLS}{2}", text)
        self.assertIn(r"\newcommand{\NAPRIMEHOLDS}{1}", text)
        ratio = _cells(_line(text, ARM_NAME["practical"], "&"))[-1].rstrip("\\ ").strip("$ ")
        self.assertAlmostEqual(float(ratio), 0.5 / 0.4, places=1)

    def test_networks_print_in_the_order_of_the_corpus_table(self):
        first, last = CERTIFICATE_TIER[0], CERTIFICATE_TIER[-1]
        records = []
        for network in (last, first):
            record = dict(network=network, tau=SHARPEST, mu=1.0, full_status="converged")
            record.update(self._bound("fixed", 1.0, 1.0, 1.0, 0.2))
            records.append(record)
        text = _printed(build_tables.gap_certificate, consistency=records)
        self.assertLess(text.index(build_tables.display(first)), text.index(build_tables.display(last)))

    def test_a_reference_that_stopped_short_tests_no_bound(self):
        record = dict(network=NETWORK, tau=SHARPEST, mu=1.0, full_status="limit")
        record.update(self._bound("fixed", 1.0, 1.0, 1.0, 0.2))
        text = _printed(build_tables.gap_certificate, consistency=[record])
        self.assertIn(r"\newcommand{\NAPRIMECELLS}{0}", text)


class TimingTableTest(unittest.TestCase):
    def test_a_time_that_ends_in_a_stop_short_of_the_tolerance_is_marked(self):
        record = dict(network=NETWORK, tau=float(TAU_DEFAULT), mu=1.0, fixed_seconds=1.0,
                      practical_seconds=2.0, pathbased_seconds=3.0, pathbased_status="limit",
                      pathbased_gap=5.3e-5, full_seconds=4.0, full_status="converged")
        generated = dict(network=NETWORK, tau=float(TAU_DEFAULT), mu=1.0, cg_seconds=6.0, cg_status="limit")
        cells = _cells(_line(_printed(build_tables.timing_arms, consistency=[record],
                                      pathbased_cg=[generated]),
                             build_tables.display(NETWORK), "&"))
        self.assertTrue(cells[5].endswith(STOPPED_SHORT), cells)
        self.assertTrue(cells[6].startswith("$6$") and cells[6].endswith(STOPPED_SHORT), cells)
        self.assertEqual(cells[7], "$4$")

    def test_the_free_flow_time_is_the_budget_traces_after_the_compilation(self):
        """The consistency task timed the free-flow solve first, with the compilation of the kernels
        inside it, so the timing tables read that time from the budget trace's warm row, and print
        n.r. where there is none."""
        record = dict(network=NETWORK, tau=float(TAU_DEFAULT), mu=1.0, fixed_seconds=0.655,
                      practical_seconds=2.0)
        warm = dict(network=NETWORK, tau=float(TAU_DEFAULT), mu=1.0, fixed_seconds=0.05,
                    kernels_warmed=True)
        table = build_tables.timing_arms
        cells = _cells(_line(_printed(table, consistency=[record], budget_trace=[warm]),
                             build_tables.display(NETWORK), "&"))
        self.assertEqual(cells[1], "$0.05$")
        cold = dict(warm, kernels_warmed=None)
        cells = _cells(_line(_printed(table, consistency=[record], budget_trace=[cold]),
                             build_tables.display(NETWORK), "&"))
        self.assertEqual(cells[1], "n.r.")

    def test_an_exact_cell_that_ran_out_its_budget_reads_unresolved_and_not_unrun(self):
        record = dict(network=NETWORK, tau=float(TAU_DEFAULT), mu=1.0, fixed_seconds=1.0,
                      practical_seconds=2.0)
        certificate = dict(network=NETWORK, tau=float(TAU_DEFAULT), mu=1.0, unresolved=True)
        ran = _printed(build_tables.timing_arms, consistency=[record], certificate_tau=[certificate])
        unrun = _printed(build_tables.timing_arms, consistency=[record])
        self.assertEqual(_cells(_line(ran, build_tables.display(NETWORK), "&"))[3], "unres.")
        self.assertEqual(_cells(_line(unrun, build_tables.display(NETWORK), "&"))[3], "n.r.")


def _regimes(verdicts, strict_threshold, strict_certified_taus="absent"):
    """One network's regime rows. ``verdicts`` maps a sharpness to (certified, kind, tied, persistent);
    a sharpness left out carries no certificate row at all."""
    rows = []
    for tau in TAU_GRID:
        certified, kind, tied, persistent = verdicts.get(float(tau), (None, None, None, None))
        row = dict(network=NETWORK, tau=float(tau), mu=1.0, certified=certified,
                   certificate_kind=kind, n_tied_pairs=tied, n_persistent_tied_pairs=persistent,
                   strict_threshold=strict_threshold, full_graph_threshold=5.0,
                   ue_isolation_margin=0.0, ue_excess_margin=0.5, margin_revision=MARGIN_REVISION,
                   ue_tied_pairs=87,
                   ue_persistent_tied_pairs=87, free_flow_excluded_share=0.05,
                   ue_relative_gap=9e-7)
        if strict_certified_taus != "absent":
            row["strict_certified_taus"] = strict_certified_taus
        rows.append(row)
    return rows


def _all(kind, tied=5, persistent=0):
    return {float(tau): (True, kind, tied, persistent) for tau in TAU_GRID}


class RegimeTableTest(unittest.TestCase):
    """Columns 7 to 10 of a row: strict at, tied there, persistent there, strict and tie-free from.
    Column 6 is the floor of the free-flow support's gap."""

    def _row(self, rows):
        text = _printed(build_tables.regime_table, regimes=rows)
        return _cells(_line(text, build_tables.display(NETWORK), "&"))[7:11], text

    def test_a_strict_cell_with_ties_is_shown_as_strict_with_its_counts_and_is_not_tie_free(self):
        verdicts = _all("relaxed")
        verdicts[SHARPEST] = (True, "strict", 87, 87)
        cells, text = self._row(_regimes(verdicts, None, [SHARPEST]))
        self.assertEqual(cells, [f"{SHARPEST:g}", "87", "87", f"$>{SHARPEST:g}$"])
        self.assertIn(r"\newcommand{\NSTRICTNETS}{1}", text)
        self.assertNotIn("no certified verdict", text)

    def test_the_margin_at_the_user_equilibrium_prints_only_from_a_row_of_the_current_revision(self):
        rows = _regimes(_all("strict", 0, 0), float(TAU_GRID[0]), [float(tau) for tau in TAU_GRID])
        text = _printed(build_tables.regime_table, regimes=rows)
        self.assertEqual(float(_cells(_line(text, build_tables.display(NETWORK), "&"))[4].strip("$")), 0.5)
        for row in rows:
            del row["margin_revision"]
        text = _printed(build_tables.regime_table, regimes=rows)
        self.assertEqual(_cells(_line(text, build_tables.display(NETWORK), "&"))[4], "n.r.")

    def test_no_strict_cell_reads_beyond_the_grid_only_when_every_cell_carries_a_verdict(self):
        cells, _ = self._row(_regimes(_all("relaxed"), None, []))
        self.assertEqual(cells, [f"$>{SHARPEST:g}$", "---", "---", f"$>{SHARPEST:g}$"])
        verdicts = _all("relaxed")
        verdicts[float(TAU_GRID[0])] = (False, "not certified", None, None)
        cells, text = self._row(_regimes(verdicts, None, []))
        self.assertEqual(cells, ["n.r.", "---", "---", "n.r."])
        self.assertIn(f"no certified verdict at tau = {TAU_GRID[0]:g}", text)

    def test_a_threshold_is_starred_when_a_cell_below_it_carries_no_verdict(self):
        second = float(TAU_GRID[-2])
        verdicts = _all("relaxed")
        verdicts[second] = verdicts[SHARPEST] = (True, "strict", 0, 0)
        del verdicts[float(TAU_GRID[0])]
        cells, _ = self._row(_regimes(verdicts, second, [second, SHARPEST]))
        self.assertEqual(cells[0], f"{second:g}, {SHARPEST:g}{STAR}")
        self.assertEqual(cells[1:3], ["0", "0"])
        self.assertEqual(cells[3], f"{second:g}{STAR}")

    def test_an_open_cell_above_the_tie_free_threshold_does_not_star_it(self):
        second = float(TAU_GRID[-2])
        verdicts = _all("relaxed")
        verdicts[second] = (True, "strict", 0, 0)
        del verdicts[SHARPEST]
        cells, _ = self._row(_regimes(verdicts, second, [second]))
        self.assertEqual(cells[0], f"{second:g}{STAR}")
        self.assertEqual(cells[3], f"{second:g}")

    def test_rows_written_before_the_fields_existed_print_not_recorded_and_emit_no_count(self):
        cells, text = self._row(_regimes(_all("relaxed"), None))
        self.assertEqual(cells[:3], ["n.r.", "n.r.", "n.r."])
        self.assertNotIn("NSTRICTNETS", text)


class ValidatorTest(unittest.TestCase):
    def test_a_short_comparison_arm_is_listed_and_the_row_stays_a_result(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            verdict = check_convergence("consistency", [dict(
                network=NETWORK, tau=SHARPEST, mu=1.0, pathbased_status="limit",
                full_status="converged")])
        self.assertEqual(verdict, ([], []))
        self.assertIn(f"{NETWORK} tau={SHARPEST} (pathbased limit)", out.getvalue())

    def test_where_no_table_marks_the_arm_a_record_whose_arm_stopped_short_did_not_converge(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            _, notes = check_convergence("convergence", [dict(network=NETWORK, mu=1.0,
                                                              pathbased_status="limit")])
        self.assertEqual(len(notes), 1)
        self.assertIn(f"{NETWORK} mu=1.0 (pathbased limit)", notes[0])
        self.assertNotIn("comparison arm", out.getvalue())

    def test_a_cell_is_named_by_the_grid_its_sink_is_declared_on(self):
        _, notes = check_convergence("consistency", [dict(network=NETWORK, tau=5.0, mu=0.3,
                                                          converged=False)])
        self.assertIn(f"{NETWORK} tau=5.0", notes[0])
        problems, _ = check_coverage("consistency", [])
        self.assertIn(" tau=", problems[0])
        self.assertNotIn(" mu=", problems[0])
        problems, _ = check_coverage("certificate_sweep", [])
        self.assertIn(" mu=", problems[0])


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
class DichotomyFigureTest(unittest.TestCase):
    def test_the_figure_draws_a_panel_that_holds_a_cell_below_tolerance_and_a_short_arm(self):
        from reproduction.tools import build_figures

        records = [_consistency(tau=float(TAU_GRID[-2]), pathbased_vs_full_cost_rel=2e-3,
                                pathbased_status="converged", exact_vs_full_cost_rel=2e-4),
                   _consistency(practical_vs_full_cost_rel=0.0, pathbased_vs_full_cost_rel=1e-3,
                                pathbased_status="limit", exact_vs_full_cost_rel=1e-7)]
        with tempfile.TemporaryDirectory() as root:
            Path(root, "consistency.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records))
            saved = build_figures.RESULTS, build_figures.FIGURES
            build_figures.RESULTS = build_figures.FIGURES = Path(root)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    drawn = build_figures.fig4_dichotomy()
                written = Path(root, "fig4_dichotomy.pdf").stat().st_size
            finally:
                build_figures.RESULTS, build_figures.FIGURES = saved
        self.assertTrue(drawn)
        self.assertGreater(written, 0)


if __name__ == "__main__":
    unittest.main()


class ExactCellsTest(unittest.TestCase):
    """The exact route on every cell: each verdict prints as itself, and an unresolved cell is a
    result with the stage it reached, never a blank."""

    def test_each_verdict_prints_as_its_letter_and_an_unresolved_cell_names_its_stage(self):
        rows = [dict(network=NETWORK, tau=float(TAU_GRID[0]), mu=1.0, converged=False, unresolved=True,
                     stopped_on="inclusion: time budget"),
                dict(network=NETWORK, tau=float(TAU_GRID[1]), mu=1.0, certified=True, kind="relaxed",
                     n_contested=87, seconds=7200.0),
                dict(network=NETWORK, tau=float(TAU_GRID[2]), mu=1.0, certified=False,
                     kind="not certified", seconds=30.0),
                dict(network=NETWORK, tau=SHARPEST, mu=1.0, certified=True, kind="strict", seconds=3.14)]
        text = _printed(build_tables.exact_cells, certificate_tau=rows)
        cells = _cells(_line(text, build_tables.display(NETWORK), "&"))
        self.assertEqual(cells[1], "U")
        self.assertEqual(cells[2], r"R[87], 2.0\,h")
        self.assertEqual(cells[3], "N")
        self.assertEqual(cells[4], "n.r.")
        self.assertEqual(cells[-1], r"S, 3.1\,s")
        self.assertIn("inclusion: time budget", _line(text, "% unresolved"))


class PathBasedCountsTest(unittest.TestCase):
    """Both sides of the comparison with path-based logit are counted, and a tie is on neither."""

    def test_closer_and_behind_are_counted_apart_and_a_stopped_arm_is_left_out(self):
        def cell(tau, practical, pathbased, status="converged"):
            return _consistency(tau=float(tau), practical_vs_ue_cost_rel=practical,
                                fixed_vs_ue_cost_rel=0.5, pathbased_vs_ue_cost_rel=pathbased,
                                pathbased_vs_full_cost_rel=pathbased, practical_vs_full_cost_rel=practical,
                                pathbased_status=status)
        rows = [cell(TAU_GRID[0], 0.01, 0.02), cell(TAU_GRID[1], 0.03, 0.02),
                cell(TAU_GRID[2], 0.02, 0.02), cell(TAU_GRID[3], 0.01, 0.9, status="limit")]
        text = _printed(build_tables.headlines, consistency=rows)
        for name, value in (("NUEPATHCELLS", 3), ("NUEPATHCLOSER", 1), ("NUEPATHBEHIND", 1),
                            ("NFGPATHCELLS", 3), ("NFGPATHCLOSER", 1), ("NFGPATHBEHIND", 1)):
            self.assertIn(rf"\newcommand{{\{name}}}{{{value}}}", text)


class CertifiedCountsTest(unittest.TestCase):
    """The certified counts take the certified equilibrium only where the exact route certified one."""

    def test_a_cell_without_a_certified_flow_is_left_out_and_not_stood_in_for(self):
        def cell(tau, exact, fixed=0.5, practical=0.01, full_status="converged"):
            values = dict(tau=float(tau), practical_vs_ue_cost_rel=practical, fixed_vs_ue_cost_rel=fixed,
                          practical_vs_full_cost_rel=practical, fixed_vs_full_cost_rel=fixed,
                          full_status=full_status, exact_available=exact is not None)
            if exact is not None:
                values.update(exact_vs_ue_cost_rel=exact, exact_vs_full_cost_rel=exact)
            return _consistency(**values)
        rows = [cell(TAU_GRID[0], 0.1), cell(TAU_GRID[1], 0.7), cell(TAU_GRID[2], None),
                cell(TAU_GRID[3], 0.2, full_status="limit")]
        text = _printed(build_tables.headlines, consistency=rows)
        for name, value in (("NUEEXACTCELLS", 3), ("NUEEXACTCLOSER", 2), ("NFGEXACTCELLS", 2),
                            ("NFGEXACTCLOSER", 1), ("NUECERTCLOSER", 3), ("NUECERTFLOWS", 3)):
            self.assertIn(rf"\newcommand{{\{name}}}{{{value}}}", text)


class MainTextTablesTest(unittest.TestCase):
    """The main text's regime table reads the rows of the full one."""

    def test_the_gap_floor_is_the_restricted_equilibriums_gap_where_its_solve_converged(self):
        """The floor of the free-flow support's relative gap, read from the restricted solve's row
        filed under the sharpest grid value, in both regime tables, and n.r. where that solve did not
        converge."""
        rows = [dict(network=NETWORK, tau=float(tau), mu=1.0, ue_isolation_margin=0.0, ue_tied_pairs=0,
                     ue_persistent_tied_pairs=0, free_flow_excluded_share=0.05,
                     strict_certified_taus=[float(TAU_GRID[-1])], certified=True)
                for tau in TAU_GRID]
        restricted = dict(network=NETWORK, tau=float(TAU_GRID[-1]), mu=1.0, restricted_converged=True,
                          restricted_gap_to_ue=0.077, restricted_relative_gap=9e-7)
        main = _cells(_line(_printed(build_tables.regimes_main, regimes=rows, restricted_ue=[restricted]),
                            build_tables.display(NETWORK), "&"))
        full = _cells(_line(_printed(build_tables.regime_table, regimes=rows, restricted_ue=[restricted]),
                            build_tables.display(NETWORK), "&"))
        self.assertEqual(main[5], r"7.70\%")
        self.assertEqual(full[6], r"7.70\%")
        unsolved = dict(restricted, restricted_converged=False)
        main = _cells(_line(_printed(build_tables.regimes_main, regimes=rows, restricted_ue=[unsolved]),
                            build_tables.display(NETWORK), "&"))
        self.assertEqual(main[5], "n.r.")

    def test_the_strict_column_is_the_start_of_an_unbroken_run_to_the_sharp_end(self):
        def rows(strict, certified=None):
            certified = set(TAU_GRID) if certified is None else certified
            return [dict(network=NETWORK, tau=float(tau), mu=1.0, ue_isolation_margin=0.0,
                         ue_tied_pairs=9, ue_persistent_tied_pairs=9, free_flow_excluded_share=0.05,
                         strict_certified_taus=list(strict), certified=tau in certified,
                         n_tied_pairs=9, n_persistent_tied_pairs=9) for tau in TAU_GRID]
        top, below, low = float(TAU_GRID[-1]), float(TAU_GRID[-2]), float(TAU_GRID[0])
        cells = _cells(_line(_printed(build_tables.regimes_main, regimes=rows([below, top])),
                             build_tables.display(NETWORK), "&"))
        self.assertEqual(cells[1:6], ["$0$", "9", "9", r"5.00\%", "n.r."])
        self.assertEqual(cells[6:], [f"{below:g}", "9", "9"])
        # A strict cell under a relaxed one does not start the regime.
        cells = _cells(_line(_printed(build_tables.regimes_main, regimes=rows([low, top])),
                             build_tables.display(NETWORK), "&"))
        self.assertEqual(cells[6], f"{top:g}")
        # No strict cell at the sharp end: the regime starts beyond the grid.
        cells = _cells(_line(_printed(build_tables.regimes_main, regimes=rows([low])),
                             build_tables.display(NETWORK), "&"))
        self.assertEqual(cells[6:], [f"$>{top:g}$", "---", "---"])
        # A cell without a verdict below the first strict one puts a star on it.
        cells = _cells(_line(_printed(build_tables.regimes_main,
                                      regimes=rows([top], certified=set(TAU_GRID[1:]))),
                             build_tables.display(NETWORK), "&"))
        self.assertEqual(cells[6], f"{top:g}" + STAR)


class ScaleTableTest(unittest.TestCase):
    def test_counts_are_grouped_by_thousands_as_the_text_prints_them(self):
        record = dict(network=NETWORK, tau=SHARPEST, mu=1.0, n_links=28376, n_nodes=12981, n_zones=865,
                      fixed_seconds=32.7, fixed_iterations=3, fixed_gap_to_ue=0.119,
                      fixed_total_cost_over_ue=0.139, practical_seconds=22593.0,
                      practical_iterations=52011, practical_gap_to_ue=8.26e-4,
                      practical_total_cost_over_ue=4.6e-4, practical_n_tied_pairs=60368,
                      zero_cost_through_link_cost=1e-6, zero_cost_through_links=160)
        text = _printed(build_tables.scale_table, scale=[record])
        self.assertEqual(_cells(_line(text, build_tables.display(NETWORK), "&"))[1], "28{,}376")
        self.assertIn("52{,}011", _line(text, ARM_NAME["practical"]))


class TraceTableTest(unittest.TestCase):
    """The trace of the scale cell names its stages by rules fixed before the run."""

    @staticmethod
    def _rows(gaps, digest="aaaa", polish=None):
        count = len(gaps)
        trace = dict(network=NETWORK, tau=SHARPEST, mu=1.0, fixed_seconds=30.0, fixed_iterations=3,
                     fixed_gap_to_ue=0.1, fixed_total_cost_over_ue=0.12,
                     settled_flow_sha256=digest, loop_stopped_by_its_own_test=False,
                     stage_iterations=[10 * 2 ** index for index in range(count)],
                     stage_stop=["iteration limit"] * count,
                     stage_loop_seconds=[5.0 * 2 ** index for index in range(count)],
                     stage_polish_seconds=[20.0] * count,
                     stage_polish_converged=polish or [True] * count, stage_conserves=[True] * count,
                     stage_gap_to_ue=list(gaps), stage_total_cost_over_ue=[0.01] * count,
                     stage_vs_settled_flow_rel=[0.05] * count)
        scale = dict(network=NETWORK, tau=SHARPEST, mu=1.0, practical_flow_sha256="aaaa",
                     fixed_gap_to_ue=0.1, practical_gap_to_ue=0.001, practical_iterations=52011,
                     practical_seconds=22593.0, practical_total_cost_over_ue=0.0005)
        return dict(scale_trace=[trace], scale=[scale])

    def test_the_stage_on_the_free_flow_support_is_not_counted_as_below_the_fixed_support(self):
        # The first stage sits a rounding error under the fixed support's gap, as it does when both
        # are solved on one support. The second is the first below it, and the third the first
        # within a fifth of the settled gap of 0.001.
        text = _printed(build_tables.trace_table,
                        **self._rows([0.1 * (1 - 1e-9), 0.05, 0.0011, 0.00095]))
        self.assertIn(r"\newcommand{\TRACEBELOWITER}{20}", text)
        self.assertIn(r"\newcommand{\TRACEBELOWSEC}{30}", text)
        self.assertIn(r"\newcommand{\TRACENEARITER}{40}", text)
        self.assertIn(r"\newcommand{\TRACELATERLO}{0.095}", text)
        self.assertIn(r"\newcommand{\TRACELATERHI}{0.11}", text)
        lines = text.splitlines()
        # Each state is named once, across the table, and its rows follow without the name.
        for name in (ARM_NAME["fixed"], build_tables.TRACE_STOPPED, build_tables.TRACE_RETURNED):
            self.assertEqual(sum(name in line for line in lines), 1)
            self.assertTrue(_line(text, name).startswith(r"\multicolumn{7}{l}{"))
        returned = lines[lines.index(_line(text, build_tables.TRACE_RETURNED)) + 1]
        self.assertEqual(_cells(returned)[0], "52{,}011")
        self.assertEqual(len(_cells(returned)), 7)

    def test_a_stage_as_far_below_the_settled_gap_as_above_it_is_not_near_it(self):
        text = _printed(build_tables.trace_table, **self._rows([0.1, 0.0005, 0.0009]))
        self.assertIn(r"\newcommand{\TRACENEARITER}{40}", text)

    def test_a_trace_read_against_another_settled_flow_emits_no_macro(self):
        text = _printed(build_tables.trace_table, **self._rows([0.1, 0.05, 0.001], digest="bbbb"))
        self.assertIn("DIFFERENT", text)
        self.assertNotIn("newcommand", text)

    def test_a_stage_whose_solve_stopped_above_tolerance_is_marked_and_named(self):
        text = _printed(build_tables.trace_table,
                        **self._rows([0.1, 0.05, 0.001], polish=[True, False, True]))
        marked = [line for line in text.splitlines() if line.startswith("20" + STOPPED_SHORT + " &")]
        self.assertEqual(len(marked), 1)
        self.assertEqual(text.count(STOPPED_SHORT + " &"), 1)
        self.assertIn("at iteration(s) [20]", text)

    def test_no_stage_near_the_settled_gap_emits_no_near_macro(self):
        text = _printed(build_tables.trace_table, **self._rows([0.1, 0.05, 0.03]))
        self.assertNotIn("TRACENEARITER", text)

    @staticmethod
    def _own_stop(gaps):
        """A trace of a declared tier cell with no scale row, run to the loop's own stop."""
        trace = dict(TraceTableTest._rows(gaps)["scale_trace"][0], network="Chicago-Sketch",
                     loop_stopped_by_its_own_test=True,
                     stage_stop=["iteration limit"] * (len(gaps) - 1) + ["support settled"],
                     stage_vs_settled_flow_rel=[None] * len(gaps), settled_flow_sha256=None)
        return trace

    def test_a_cell_traced_to_its_own_stop_is_read_against_its_last_stage_under_its_own_names(self):
        text = _printed(build_tables.trace_table,
                        scale_trace=[self._own_stop([0.1, 0.05, 0.0011, 0.00095])], scale=[])
        self.assertIn(r"\newcommand{\TRACECHIBELOWITER}{20}", text)
        self.assertIn(r"\newcommand{\TRACECHINEARITER}{40}", text)
        self.assertIn(r"\newcommand{\TRACECHISETTLEDITER}{80}", text)
        self.assertIn(r"\newcommand{\TRACECHIFIXEDGAP}{10}", text)
        # The scale cell's names are left to the scale cell.
        self.assertNotIn(r"\newcommand{\TRACENEARITER}", text)
        self.assertNotIn(r"\newcommand{\NTRACESTAGES}", text)
        # The last stage is the returned flow, named once as such. No stage has a distance, so the
        # distance column is left out rather than printed as n.r. on every row.
        self.assertEqual(sum(build_tables.TRACE_RETURNED in line for line in text.splitlines()), 1)
        self.assertNotIn("n.r.", text)
        self.assertNotIn("distance", text)
        self.assertTrue(_line(text, build_tables.TRACE_RETURNED).startswith(r"\multicolumn{6}{l}{"))
        self.assertEqual({len(_cells(line)) for line in text.splitlines() if " & " in line}, {6})

    def test_each_traced_cell_is_a_table_of_its_own(self):
        scale_cell = self._rows([0.1, 0.05, 0.001])
        own = self._own_stop([0.1, 0.05, 0.0011, 0.00095])
        sinks = dict(scale_trace=scale_cell["scale_trace"] + [own], scale=scale_cell["scale"])
        one = _printed(lambda: build_tables.trace_table(NETWORK), **sinks)
        other = _printed(lambda: build_tables.trace_table("Chicago-Sketch"), **sinks)
        both = _printed(build_tables.trace_table, **sinks)
        self.assertNotIn("TRACECHI", one)
        self.assertIn(r"\newcommand{\TRACEBELOWITER}{20}", one)
        self.assertIn(r"\newcommand{\TRACECHIBELOWITER}{20}", other)
        self.assertNotIn(r"\newcommand{\TRACEBELOWITER}", other)
        # Alone, a cell is not named across its own table: the caption names it.
        self.assertNotIn(" at $\\tau=", one + other)
        # Each body opens with its own header, after which the splice takes the rows.
        for text, width in ((one, 7), (other, 6)):
            self.assertTrue(text.startswith("iterations & "))
            self.assertEqual(len(_cells(text.splitlines()[0])), width)
        # Printed together, each cell has its header and its name.
        self.assertEqual(sum(line.startswith("iterations & ") for line in both.splitlines()), 2)
        self.assertIn(r"\multicolumn{6}{l}{Chicago-Sketch at $\tau=200$}", both)
        self.assertEqual(build_tables.TRACE_TABLES, {"trace": build_tables.SCALE_CELLS[0][0],
                                                     "trace_chi": "Chicago-Sketch"})
        for name in build_tables.TRACE_TABLES:
            self.assertIn(name, build_tables.TABLES)

    def test_a_cell_without_a_declared_prefix_emits_no_macro(self):
        trace = dict(self._own_stop([0.1, 0.05, 0.001]), network="Anaheim")
        text = _printed(build_tables.trace_table, scale_trace=[trace], scale=[])
        self.assertNotIn("newcommand", text)


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
class TraceFigureTest(unittest.TestCase):
    """The figure joins the trace to the scale row only where the two describe one instance."""

    @staticmethod
    def _drawn(**sinks):
        from reproduction.tools import build_figures

        with tempfile.TemporaryDirectory() as root:
            for name, records in sinks.items():
                Path(root, f"{name}.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records))
            saved = build_figures.RESULTS, build_figures.FIGURES
            build_figures.RESULTS = build_figures.FIGURES = Path(root)
            try:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    drawn = build_figures.fig6_trace()
                written = Path(root, "fig6_trace.pdf").is_file()
            finally:
                build_figures.RESULTS, build_figures.FIGURES = saved
        return drawn, written, out.getvalue()

    def test_the_returned_flow_is_drawn_with_the_stages_of_its_own_instance(self):
        drawn, written, said = self._drawn(**TraceTableTest._rows([0.1, 0.05, 0.0011, 0.00095]))
        self.assertTrue(drawn and written)
        self.assertIn("4 stage(s)", said)
        self.assertIn("with the returned flow of the scale row", said)

    def test_a_scale_row_of_another_instance_is_left_out_and_said(self):
        drawn, written, said = self._drawn(**TraceTableTest._rows([0.1, 0.05, 0.001], digest="bbbb"))
        self.assertTrue(drawn and written)
        self.assertIn("not of the instance the trace was read on", said)
        self.assertNotIn("with the returned flow", said)

    def test_a_count_is_set_on_the_side_clear_of_the_marks_around_its_marker(self):
        from reproduction.tools import build_figures
        plt = build_figures.plt

        fig, ax = plt.subplots(figsize=(3.9, 2.75))
        try:
            ax.set_xlim(0.0, 10.0)
            ax.set_ylim(0.0, 10.0)
            at, above, below, right = (5.0, 5.0), (5.0, 9.0), (5.0, 4.7), (9.5, 5.0)
            # The next marker sits just under this one, as the early stages of the trace do, and the
            # curve arrives from above: the count goes to a side, never onto the marker below.
            side, _ = build_figures._clearest_side(ax, at, "20", [above, at, below],
                                                   [(above, at), (at, below)], [])
            self.assertIn(side[:2], ((5, 0), (-5, 0)))
            # The curve arrives from above and leaves to the right: the count goes below.
            side, _ = build_figures._clearest_side(ax, at, "100", [above, at, right],
                                                   [(above, at), (at, right)], [])
            self.assertEqual(side[:2], (0, -5))
            # On a level run the first side of the declared order is taken, above the marker.
            left = (0.5, 5.0)
            side, box = build_figures._clearest_side(ax, at, "1,000", [left, at, right],
                                                     [(left, at), (at, right)], [])
            self.assertEqual(side[:2], (0, 5))
            # A count already placed there sends the next one to the other side.
            side, _ = build_figures._clearest_side(ax, at, "1,000", [left, at, right],
                                                   [(left, at), (at, right)], box)
            self.assertEqual(side[:2], (0, -5))
        finally:
            plt.close(fig)

    def test_two_traced_cells_draw_one_panel_each(self):
        rows = TraceTableTest._rows([0.1, 0.05, 0.0011, 0.00095])
        other = TraceTableTest._own_stop([0.1, 0.05, 0.0011, 0.00095])
        drawn, written, said = self._drawn(scale_trace=rows["scale_trace"] + [other],
                                           scale=rows["scale"])
        self.assertTrue(drawn and written)
        self.assertIn("with the returned flow of the scale row", said)
        self.assertIn("on Chicago-Sketch at tau 200, the last of them the returned flow", said)

    def test_no_trace_draws_nothing(self):
        drawn, written, said = self._drawn(scale=TraceTableTest._rows([0.1])["scale"])
        self.assertFalse(drawn or written)
        self.assertIn("nothing drawn", said)


class RateTableTest(unittest.TestCase):
    """The rate is fitted on distances the full-graph solve resolves, and is held against a margin
    only where every fitted row records the margin under the current definition."""

    @staticmethod
    def _rows(distances, residual=1e-9, stamp=MARGIN_REVISION, margin=0.5):
        rows = []
        for tau, distance in zip(TAU_GRID, distances):
            row = dict(network=NETWORK, tau=float(tau), mu=float(tau), full_status="converged",
                       practical_vs_full_cost_rel=distance, full_final_gap=residual,
                       excess_margin=margin)
            if stamp is not None:
                row["margin_revision"] = stamp
            rows.append(row)
        return rows

    @staticmethod
    def _decay(count, rate=1.0):
        import math

        return [math.exp(-rate * float(tau)) for tau in TAU_GRID[:count]]

    def test_a_resolved_decay_is_fitted_and_held_against_its_margin(self):
        text = _printed(build_tables.rates, consistency=self._rows(self._decay(4), residual=1e-300))
        cells = _cells(_line(text, build_tables.display(NETWORK), "&"))
        self.assertEqual(cells[1], "4")
        self.assertAlmostEqual(float(cells[2].strip("$")), 1.0, places=2)
        self.assertEqual(float(cells[3].strip("$")), 0.5)
        for name, value in (("NRATENETS", 1), ("NRATEABOVE", 1), ("NRATEPOINTS", 4),
                            ("NRATEUNFITTED", 0)):
            self.assertIn(rf"\newcommand{{\{name}}}{{{value}}}", text)
        self.assertNotIn("RATEUNFITSOLVED", text)

    def test_a_distance_below_ten_times_the_residual_of_its_solve_is_left_out(self):
        distances = self._decay(4)
        rows = self._rows(distances, residual=1e-300)
        rows[3]["full_final_gap"] = distances[3] / (build_tables.RATE_RESOLUTION - 1.0)
        text = _printed(build_tables.rates, consistency=rows)
        self.assertEqual(_cells(_line(text, build_tables.display(NETWORK), "&"))[1], "3")
        self.assertIn("1 of 4 solved cell(s) below", text)
        self.assertIn(r"\newcommand{\NRATEPOINTS}{3}", text)

    def test_a_distance_at_ten_times_the_residual_is_kept(self):
        distances = self._decay(3)
        rows = self._rows(distances, residual=1e-300)
        rows[2]["full_final_gap"] = distances[2] / (build_tables.RATE_RESOLUTION + 1.0)
        text = _printed(build_tables.rates, consistency=rows)
        self.assertEqual(_cells(_line(text, build_tables.display(NETWORK), "&"))[1], "3")

    def test_a_network_left_with_too_few_points_is_not_fitted_and_is_named(self):
        distances = self._decay(4)
        rows = self._rows(distances, residual=1e-300)
        rows[2]["practical_vs_full_cost_rel"] = 0.0
        rows[3]["full_final_gap"] = distances[3]
        text = _printed(build_tables.rates, consistency=rows)
        self.assertNotIn(build_tables.display(NETWORK) + " &", text)
        self.assertIn(f"% not fitted: {build_tables.display(NETWORK)}", text)
        for name, value in (("NRATENETS", 0), ("NRATEUNFITTED", 1), ("RATEUNFITSOLVED", 4),
                            ("RATEUNFITBELOW", 2)):
            self.assertIn(rf"\newcommand{{\{name}}}{{{value}}}", text)

    def test_a_margin_of_an_earlier_revision_prints_as_not_recorded_and_counts_for_nothing(self):
        for stamp in (None, "an_earlier_revision"):
            text = _printed(build_tables.rates,
                            consistency=self._rows(self._decay(4), residual=1e-300, stamp=stamp))
            cells = _cells(_line(text, build_tables.display(NETWORK), "&"))
            self.assertEqual(cells[3:5], ["n.r.", "n.r."])
            self.assertIn("is not recorded under", text)
            self.assertIn(r"\newcommand{\NRATENETS}{0}", text)

    def test_one_row_of_an_earlier_revision_withholds_the_margin_of_the_network(self):
        rows = self._rows(self._decay(4), residual=1e-300)
        del rows[1]["margin_revision"]
        text = _printed(build_tables.rates, consistency=rows)
        self.assertEqual(_cells(_line(text, build_tables.display(NETWORK), "&"))[3], "n.r.")
        self.assertIn("the margin of 1 of 4 fitted cell(s)", text)


class ExactAgainstPracticalTest(unittest.TestCase):
    """The two routes are compared by the largest difference on strict cells and by the median on
    relaxed ones, each with its own count."""

    def test_each_kind_is_summarised_over_its_own_cells(self):
        values = (("relaxed", 0.07), ("relaxed", 0.003), ("relaxed", 0.001), ("strict", 1e-6),
                  ("strict", 2e-4))
        rows = [dict(network=NETWORK, tau=float(tau), mu=1.0, exact_kind=kind,
                     exact_vs_practical_cost_rel=value)
                for tau, (kind, value) in zip(TAU_GRID, values)]
        text = _printed(build_tables.headlines, consistency=rows)
        self.assertIn(r"\newcommand{\NEXACTPAIREDSTRICT}{2}", text)
        self.assertIn(r"\newcommand{\NEXACTPAIREDRELAXED}{3}", text)
        self.assertIn(r"\newcommand{\EXACTPRACTSTRICTMAX}{" + build_tables._bare(2e-4) + "}", text)
        self.assertIn(r"\newcommand{\EXACTPRACTRELAXEDMED}{" + build_tables._bare(0.003) + "}", text)


class CertifiedWitnessTest(unittest.TestCase):
    """The witness table and its margins read the certified enumeration where it ran."""

    @staticmethod
    def _sinks(certified_rejections=200):
        double = [dict(exhibit="witness", mu=mu, n_orderings=24, n_serving_all_demand=18, n_subsets=4095,
                       n_fixed_points=0, smallest_violation_margin=margin)
                  for mu, margin in ((0.5, 0.342), (1.0, 0.0965), (2.0, 0.023))]
        proved = [dict(exhibit="witness_certified", mu=mu, digits=50, n_candidates=200,
                       n_rejected=(certified_rejections if mu == 2.0 else 200), n_reproducing=0,
                       smallest_certified_margin=margin, largest_gap_bound=bound)
                  for mu, margin, bound in ((0.5, 0.3421, 2e-44), (1.0, 0.09646, 4e-43),
                                            (2.0, 0.02296, 3e-42))]
        return dict(witness=double, witness_certified=proved)

    def test_the_certified_columns_and_margins_are_read_where_every_candidate_is_rejected(self):
        table = _printed(build_tables.witness, **self._sinks())
        self.assertEqual(_cells(_line(table, "0.5 & "))[5:], ["200 of 200", r"$2\times10^{-44}$"])
        text = _printed(build_tables.witness_margins, **self._sinks())
        self.assertIn(r"\newcommand{\WITNESSGAPHI}{0.023}", text)
        self.assertIn(r"\newcommand{\NWITNESSCERTIFIED}{600}", text)
        self.assertIn(r"\newcommand{\WITNESSBOUNDHI}{3\times10^{-42}}", text)

    def test_a_dispersion_with_an_undecided_candidate_keeps_the_double_precision_margin(self):
        text = _printed(build_tables.witness_margins, **self._sinks(certified_rejections=199))
        self.assertIn("199 of 200 candidates rejected with a certificate", text)
        self.assertIn(r"\newcommand{\NWITNESSCERTIFIED}{599}", text)

    def test_without_the_certified_enumeration_its_columns_read_not_recorded(self):
        sinks = self._sinks()
        sinks.pop("witness_certified")
        table = _printed(build_tables.witness, **sinks)
        self.assertEqual(_cells(_line(table, "1 & "))[5:], ["n.r.", "n.r."])
        margins = _printed(build_tables.witness_margins, **sinks)
        self.assertNotIn("NWITNESSCERTIFIED", margins)
        self.assertIn(r"\newcommand{\WITNESSDIGITS}{50}", margins)


class ConservationTest(unittest.TestCase):
    """Section S5.11 states the conservation diagnostic over every certified cell."""

    @staticmethod
    def _cells(*fields):
        return [dict(network=NETWORK, tau=float(tau), mu=1.0, kind="strict", **values)
                for tau, values in zip(TAU_GRID, fields)]

    def test_the_largest_values_are_over_the_certified_cells_alone(self):
        rows = self._cells(dict(certified=True, conservation_max=3e-10, conservation_relative=7e-15),
                           dict(certified=True, conservation_max=2e-9, conservation_relative=1e-15),
                           dict(certified=False, conservation_max=5.0, conservation_relative=0.01))
        text = _printed(build_tables.headlines, certificate_tau=rows)
        self.assertIn(r"\newcommand{\CONSMAXHI}{2.0\times10^{-9}}", text)
        self.assertIn(r"\newcommand{\CONSRELHI}{7.0\times10^{-15}}", text)

    def test_a_certified_row_without_the_diagnostic_leaves_both_unstated(self):
        rows = self._cells(dict(certified=True, conservation_max=3e-10, conservation_relative=7e-15),
                           dict(certified=True, conservation_max=None, conservation_relative=None))
        text = _printed(build_tables.headlines, certificate_tau=rows)
        self.assertNotIn("CONSMAXHI", text)
        self.assertNotIn("CONSRELHI", text)
        self.assertIn("1 certified row(s) without the diagnostic", text)


class PathSetTest(unittest.TestCase):
    """The route-set sizes of the sensitivity exhibit print beside the declared one, in order."""

    def test_the_declared_size_and_the_sensitivity_sizes_print_together(self):
        def arm(k):
            return dict(network=NETWORK, tau=float(TAU_DEFAULT), mu=1.0, full_status="converged",
                        practical_vs_ue_cost_rel=0.01, pathbased_k=k, pathbased_n_paths=10 * k,
                        pathbased_generation_seconds=2.0, pathbased_seconds=1.0,
                        pathbased_status="converged", pathbased_vs_ue_cost_rel=0.1 / k,
                        pathbased_vs_full_cost_rel=0.05 / k)
        text = _printed(build_tables.pathset, consistency=[arm(build_tables.PATHBASED_K)],
                        sensitivity=[arm(16), arm(64)])
        lines = [line for line in text.splitlines() if line.startswith(build_tables.display(NETWORK))]
        self.assertEqual([_cells(line)[2] for line in lines], ["16", str(build_tables.PATHBASED_K), "64"])

    def test_a_cell_without_a_sensitivity_row_is_not_printed(self):
        record = dict(network=NETWORK, tau=float(TAU_DEFAULT), mu=1.0, pathbased_k=build_tables.PATHBASED_K)
        text = _printed(build_tables.pathset, consistency=[record])
        self.assertNotIn(build_tables.display(NETWORK) + " &", text)
