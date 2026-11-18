"""Build the manuscript's table bodies and generated macros from the stored results.

Every number the manuscript states about the corpus is produced here and spliced in, so that no value is
typed by hand. A count that lives in prose drifts from the data it describes; a count that lives in a
macro emitted by this script cannot, because the validator compares the two.

Run with no arguments to print every table and macro. Pass names to print a subset.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "tools"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from style import ARM_NAME, display, num, sci, span

from endogenous_sue.config import (
    ACCURACY_NETWORKS,
    BUDGET_SENSITIVE,
    CERTIFICATE_TIER,
    DISPERSIONS,
    EXCLUDED_NETWORKS,
    FACE_CELL,
    MARGIN_REVISION,
    PATHBASED_K,
    RECOVERY_DISPERSIONS,
    RECOVERY_NETWORKS,
    SCREEN_NETWORKS,
    SCREEN_TAU_GRID,
    SOLVED_BELOW,
    SUPPORT_COMPARISON_DISPERSIONS,
    TAU_DEFAULT,
    TAU_GRID,
    WALK_CELLS,
)
from reproduction.exhibits.records import at_reference, load_records, stopped_short, trace_stages

RESULTS = REPO_ROOT / "results" / "reproduce"

#: Networks shown in the main text's abridged radius table. The supplement carries all of them.
RHO_EXAMPLES = ("SiouxFalls", "Eastern-Massachusetts", "Anaheim", "Winnipeg-Asymmetric",
                "Chicago-Sketch", "Sydney")

#: Emitted between groups of rows. The splicer keeps these, so a table typeset with an internal rule
#: keeps it when its body is regenerated.
RULE = r"\midrule"


def load(name: str) -> list[dict]:
    """Records for one exhibit, across its shards, with the excluded networks filtered out once, here."""
    return [record for record in load_records(name, RESULTS)
            if record.get("network") not in EXCLUDED_NETWORKS]


def latest(records):
    """One record per cell, the last written winning, so a re-run supersedes rather than duplicates."""
    cells = {}
    for record in records:
        if "network" in record and "mu" in record:
            cells[(record["network"], float(record["mu"]))] = record
    return cells


def row(cells) -> str:
    return " & ".join(cells) + r" \\"


def spelled(n: int) -> str:
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
             "eleven", "twelve"]
    return words[n] if n < len(words) else str(n)


def macro(name: str, value) -> None:
    print(f"\\newcommand{{\\{name}}}{{{value}}}")


# ---------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------

def corpus():
    """Network sizes and the evidence tier each is in.

    The tiers are the ones declared in :mod:`endogenous_sue.config` before the sweep ran. Reading them
    back from whichever cells happen to be in the sink would make the tier a description of the run
    rather than a commitment the run is judged against.
    """
    sweep = latest(load("corpus_sweep"))
    if not sweep:
        return
    by_network = {}
    for (network, _), record in sweep.items():
        by_network.setdefault(network, record)

    def tier(network):
        if network in BUDGET_SENSITIVE:
            return "budget-sensitive diagnostic"
        return "certificate" if network in CERTIFICATE_TIER else "diagnostic"

    for index, group in enumerate((
            [item for item in by_network.items() if item[0] not in BUDGET_SENSITIVE],
            [item for item in by_network.items() if item[0] in BUDGET_SENSITIVE])):
        if index and group:
            print(RULE)
        for network, record in sorted(group, key=lambda item: item[1]["n_links"]):
            print(row([f"{display(network):<32}", f"{record['n_nodes']}", f"{record['n_zones']}",
                       f"{record['n_links']}", tier(network)]))


def solved():
    """The headline count, which requires the residual *and* conservation."""
    sweep = latest(load("corpus_sweep"))
    if not sweep:
        return
    # The corpus size includes terminal unresolved rows. Residual-based counts below deliberately do not:
    # a budget-stopped row has no phase-two residual and is neither solved nor unsolved.
    residuals = [record["residual"] for record in sweep.values() if record.get("residual") is not None]
    passing_records = [record for record in sweep.values()
                       if record.get("residual") is not None and record["residual"] < SOLVED_BELOW
                       and record.get("conserves") is True]
    print("% --- the solved headline ---")
    macro("NRHOCELLS", len(sweep))
    macro("NNETS", len({network for network, _ in sweep}))
    macro("NDISP", spelled(len({mu for _, mu in sweep})))
    macro("NSOLVED", len(passing_records))
    macro("NUNSOLVED", spelled(len(residuals) - len(passing_records)))
    # Cells that reached the end of a declared budget without the support settling. They carry no
    # residual, so they are not in the counts above and cannot be read as solved or as unsolved: the
    # quantity those two divide was never measured for them. Counted here so the text can say how many
    # there are rather than leaving the difference between NRHOCELLS and the corpus unexplained.
    unresolved = [key for key, record in sweep.items() if record.get("unresolved") is True]
    macro("NUNRESOLVED", len(unresolved))
    macro("NUNRESOLVEDNETS", len({network for network, _ in unresolved}))
    reload_measured = [record for record in passing_records
                       if record.get("strict_reload_defect") is not None]
    macro("NRELOADCELLS", len(reload_measured))
    macro("NRELOADBIGGER", sum(record["strict_reload_defect"] >= SOLVED_BELOW
                                for record in reload_measured))
    if passing_records:
        macro("NSOLVEDWORST", sci(max(record["residual"] for record in passing_records)))


def edsp():
    """What the congestion-adaptive support changes against the free-flow one."""
    records = latest(load("support_comparison"))
    if not records:
        return
    by_network = {}
    for (network, mu), record in sorted(records.items()):
        if mu in SUPPORT_COMPARISON_DISPERSIONS:
            by_network.setdefault(network, []).append(record)
    for network, cells in sorted(by_network.items(), key=lambda item: item[1][0]["n_links"]):
        moved = [record["support_moved"] for record in cells]
        shares = [100.0 * record["moved_share"] for record in cells]
        differences = [record["flow_difference"] for record in cells]
        moved_cell = span(moved, digits=0, tol=0.5)
        share_cell = span(shares, digits=1, tol=0.05).replace("$", "") + r"\%"
        print(row([f"{display(network):<28}", moved_cell, share_cell, span(differences)]))


def rho():
    """The spectral radius at equilibrium, one column per dispersion.

    A value at or above one means the full-graph value function does not exist, so the comparator has
    nothing to offer at that cell. Those entries are set in bold.
    """
    records = latest(load("full_graph"))
    if not records:
        return
    # The declared grid, not whatever the sink holds. The accuracy comparison adds dispersions to the
    # same sink and they would otherwise widen this table past the columns it is typeset with.
    grid = sorted(DISPERSIONS)
    by_network = {}
    for (network, mu), record in records.items():
        by_network.setdefault(network, {})[mu] = record
    for network, cells in sorted(by_network.items(),
                                 key=lambda item: min(r["n_links"] for r in item[1].values())):
        columns = []
        for mu in grid:
            record = cells.get(mu)
            if record is None:
                columns.append("---")
                continue
            radius = record.get("radius_equilibrium")
            if radius is None:
                columns.append("n.r.")
                continue
            text = f"{radius:.2f}" if radius == radius else "---"
            columns.append(f"\\(\\mathbf{{{text}}}\\)" if record.get("well_posed") is False else text)
        print(row([f"{display(network):<32}"] + columns))
    # Counted over the declared corpus grid only. The accuracy comparison adds dispersions to this same
    # sink, and counting those too would report a fraction whose denominator is not the one the sentence
    # beside it states.
    on_grid = {cell: record for cell, record in records.items()
               if cell[1] in set(DISPERSIONS) and record.get("radius_equilibrium") is not None}
    failing_cells = sum(1 for record in on_grid.values() if record.get("well_posed") is False)
    failing_networks = len({network for (network, _), record in on_grid.items()
                            if record.get("well_posed") is False})
    print("% --- full-graph feasibility ---")
    macro("NRHONETS", len({network for network, _ in on_grid}))
    macro("NRHORESOLVED", len(on_grid))
    macro("NRHOFAILNETS", failing_networks)
    macro("NRHOFAILCELLS", failing_cells)


def rho_examples():
    """The abridged global radius screen in the main text."""
    records = latest(load("full_graph"))
    for network in RHO_EXAMPLES:
        record = records.get((network, 1.0))
        if record is None:
            continue
        radius = record.get("radius_equilibrium")
        if radius is None:
            print(row([f"{display(network):<28}", "n.r.", "not resolved"]))
            continue
        status = "well defined" if record["well_posed"] else "global screen fails"
        print(row([f"{display(network):<28}", f"{radius:.2f}", status]))


def _log_fit(mus, differences):
    """Descriptive log-log slope and coefficient of determination for the observed differences."""
    import numpy as np

    pairs = [(mu, value) for mu, value in zip(mus, differences)
             if value is not None and value > 0.0 and mu > 0.0]
    if len(pairs) < 3:
        return None, None
    x = np.log(np.array([mu for mu, _ in pairs]))
    y = np.log(np.array([value for _, value in pairs]))
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    total = float(((y - y.mean()) ** 2).sum())
    residual = float(((y - predicted) ** 2).sum())
    return float(-slope), (1.0 - residual / total if total > 0 else None)


def comparison():
    """Restricted/full-graph differences where the declared global screen passes."""
    records = latest(load("full_graph"))
    margins = latest(load("solution_set"))
    if not records:
        return
    by_network = {}
    for (network, mu), record in records.items():
        if record.get("flow_difference") is not None:
            by_network.setdefault(network, []).append((mu, record))
    for network, cells in sorted(by_network.items(),
                                 key=lambda item: item[1][0][1]["n_links"]):
        cells.sort()
        mus = [mu for mu, _ in cells]
        differences = [record["flow_difference"] for _, record in cells]
        slope, fit = _log_fit(mus, differences)
        # The path-excess margin, which is what the column is headed with. The isolation margin is a
        # different quantity: it admits tied links and is zero wherever a tie exists, so printing it here
        # would report one margin under another's name.
        reported = [margins[(network, mu)]["path_excess_margin"] for mu in mus
                    if margins.get((network, mu), {}).get("path_excess_margin") is not None]
        print(row([f"{display(network):<28}",
                   f"{mus[0]:g}--{mus[-1]:g}", f"{len(cells)}",
                   sci(differences[0]), sci(differences[-1]),
                   f"{slope:.2f}" if slope is not None else "---",
                   f"{fit:.3f}" if fit is not None else "---",
                   span(reported, digits=2)]))


def accuracy():
    """Descriptive fit on the one network where the comparator runs across a finer grid."""
    records = latest(load("full_graph"))
    cells = sorted((mu, record) for (network, mu), record in records.items()
                   if network in ACCURACY_NETWORKS and record.get("flow_difference") is not None)
    if len(cells) < 3:
        return
    mus = [mu for mu, _ in cells]
    differences = [record["flow_difference"] for _, record in cells]
    print("% --- the restricted/full-graph comparison ---")
    macro("ACCNET", display(ACCURACY_NETWORKS[0]))
    macro("ACCLO", sci(differences[0]).strip("$"))
    macro("ACCHI", sci(differences[-1]).strip("$"))
    macro("ACCMULO", f"{mus[0]:g}")
    macro("ACCMUHI", f"{mus[-1]:g}")
    macro("ACCPOINTS", len(cells))


def recovery():
    """Whether the dispersion parameter can be recovered from the flows it produced."""
    records = latest(load("full_graph"))
    rows = [records[(network, mu)] for network in RECOVERY_NETWORKS for mu in RECOVERY_DISPERSIONS
            if records.get((network, mu), {}).get("recovered_mu") is not None]
    for record in rows:
        print(row([f"{display(record['network']):<28}", f"${record['mu']:g}$",
                   f"${record['recovered_mu']:.8f}$", sci(record["recovery_error"]),
                   f"{record['recovery_solves']}", f"{record['recovery_seconds']:.1f}"]))


def witness():
    """Independent exhaustive checks of the five-node strict non-existence witness."""
    summaries = sorted((record for record in load("witness") if "n_orderings" in record),
                       key=lambda record: float(record["mu"]))
    for record in summaries:
        print(row([f"{float(record['mu']):g}", f"{record['n_orderings']}",
                   f"{record['n_serving_all_demand']}", f"{record['n_subsets']}",
                   f"{record['n_fixed_points']}"]))


def certificate_records():
    """Certificate-sweep cells on the declared tier.

    A cell from a network outside the tier is a probe, not a reported row: the tier is what the counts in
    the text are stated over, and admitting whatever else was swept would make those counts a description
    of the run.
    """
    return {cell: record for cell, record in latest(load("certificate_sweep")).items()
            if cell[0] in CERTIFICATE_TIER}


def _tie_rows(networks):
    records = certificate_records()
    by_network = {}
    for (network, mu), record in records.items():
        if network in networks:
            by_network.setdefault(network, []).append((mu, record))
    for position, network in enumerate(sorted(by_network,
                                              key=lambda name: by_network[name][0][1]["n_links"])):
        cells = sorted(by_network[network])
        if position:
            print(RULE)
        for index, (mu, record) in enumerate(cells):
            label = display(network) if index == 0 else ""
            pairs, links = record["n_tied_pairs"], record["n_tied_links"]
            overcount = f"{pairs / links:.1f}" if links else "---"
            print(row([f"{label:<28}", f"${mu:g}$", f"${pairs}$", overcount,
                       num(record.get("smallest_tie_cost")), num(record.get("exclusion_margin"))]))


def _certificate_networks():
    """The tier's networks that the sink actually holds, smallest first."""
    records = certificate_records()
    return sorted({network for network, _ in records},
                  key=lambda name: min(record["n_links"] for (other, _), record in records.items()
                                       if other == name))


def ties_a():
    """The first half of the tie inventory, by network size."""
    networks = _certificate_networks()
    _tie_rows(set(networks[:len(networks) // 2 + len(networks) % 2]))


def ties_b():
    """The second half of the tie inventory, and the certificate counts."""
    networks = _certificate_networks()
    _tie_rows(set(networks[len(networks) // 2 + len(networks) % 2:]))
    records = certificate_records()
    if not records:
        return
    print("% --- the certificate tier ---")
    macro("NCERTTOTAL", len(records))
    macro("NCERTPASS", sum(1 for record in records.values() if record["certified"]))
    macro("NCERTNETS", len(networks))


#: Phase-one stopping criteria that establish the support is final. On any other criterion the run
#: stopped for a reason that says nothing about the support, and no iteration count can be quoted as the
#: one it froze at.
SUPPORT_FROZEN_ON = ("support settled", "exactness bound")


def _fixed_at(record) -> str:
    """The iteration the support froze at, or why no such iteration can be quoted.

    ``n.r.`` is not zero and not "never": it is the diagnostic having gone unrecorded, which is what a
    record produced before the criterion existed looks like. Printing a number there would report a
    measurement that was never taken.
    """
    stopped_on = record.get("phase1_stopped_on")
    if stopped_on is None or record.get("phase1_iterations") is None:
        return "n.r."
    if stopped_on in SUPPORT_FROZEN_ON:
        return f"${record['phase1_iterations']}$"
    return "not fixed"


def timing():
    """What the two phases cost on an idle machine."""
    records = latest(load("convergence"))
    if not records:
        return
    cells = [record for (network, mu), record in records.items() if mu == 1.0]
    for record in sorted(cells, key=lambda item: item["n_links"]):
        print(row([f"{display(record['network']):<32}", f"${record['n_links']}$", _fixed_at(record),
                   num(record["phase1_seconds"], digits=2), num(record["phase2_seconds"], digits=2),
                   sci(record["residual"])]))
    print("% --- timing conditions ---")
    macro("NCLOCKCELLS", len(records))
    cores = {record.get("cores") for record in records.values() if record.get("cores")}
    if len(cores) == 1:
        macro("TCORES", cores.pop())
    loads = [record.get("load_average") for record in records.values()
             if record.get("load_average") is not None]
    if loads:
        macro("TLOAD", f"{max(loads):.2f}")


def certification():
    """What a certificate costs to check, against what a certifiable flow costs to reach.

    The two are separate quantities and the paragraph that quotes them says so. Checking is timed on the
    timing cells, where the machine is known to be idle; reaching is the certificate sweep's own wall
    time, which is not comparable across machines and is reported as a range.
    """
    timings = latest(load("convergence"))
    certificates = certificate_records()
    if not timings and not certificates:
        return
    print("% --- certification cost ---")
    # Named ``strict_certify_seconds`` from 2026-09-20; rows written before that carry the older
    # name. Both are the same measurement -- the strict check on the timed flow -- so both are read.
    checks = [(record.get("strict_certify_seconds") or record.get("certify_seconds")) * 1e3
              for record in timings.values()
              if (record.get("strict_certify_seconds") or record.get("certify_seconds"))
              is not None]
    if checks:
        low, high = min(checks), max(checks)
        macro("TCHECKLO", f"{low:.2g}")
        macro("TCHECKHI", (sci(high).strip("$") if high >= 100.0 else f"{high:.2g}"))
    if not certificates:
        return
    feasible = [record for record in certificates.values() if record.get("certified")]
    if feasible:
        macro("TFEASLO", f"{min(record['seconds'] for record in feasible):.2g}")
        upper = max(record["seconds"] for record in feasible)
        macro("TFEASHI", sci(upper).strip("$"))
        macro("NFEASCELLS", len(feasible))
    macro("NANSCELLS", sum(1 for record in certificates.values() if record.get("kind") == "strict"))
    macro("NTIEFREE", sum(1 for record in certificates.values()
                          if record.get("n_tied_pairs") == 0))
    slowest = max(certificates.values(), key=lambda record: record.get("seconds", 0.0))
    macro("TFACEHI", f"{slowest['seconds'] / 3600.0:.1f}")
    macro("TFACENET", display(slowest["network"]))
    macro("TFACEMU", f"{slowest['mu']:g}")


def walk():
    """What the instrumented active-set walks did, against the bound that counts the same events.

    Two cells, declared in the configuration rather than chosen from whichever ran, because a count
    quoted as evidence about the mechanics has to be about a cell someone decided on beforehand.
    """
    records = latest(load("certificate_sweep"))
    instrumented = [(network, mu) for network, mu in WALK_CELLS
                    if ((records.get((network, mu), {}).get("tied") or {}).get("walk"))]
    if not instrumented:
        return
    print("% --- walk instrumentation ---")
    for index, (network, mu) in enumerate(instrumented, start=1):
        counters = records[(network, mu)]["tied"]["walk"]
        suffix = "A" if index == 1 else "B"
        macro(f"WALKNET{suffix}", display(network))
        macro(f"WALKMU{suffix}", f"{mu:g}")
        macro(f"WALKLIVE{suffix}", counters["live_initial"])
        macro(f"WALKPIVOTS{suffix}", counters["pivots"])
        macro(f"WALKCROSS{suffix}", counters["crossings"])
        macro(f"WALKSET{suffix}", counters["working_set"])
        macro(f"WALKWEIGHTS{suffix}", counters["interior"])
        record = records[(network, mu)]
        macro(f"WALKBOUND{suffix}", 2 * record["n_zones"] * record["n_links"])


def face():
    """The local dimension of the equilibrium manifold on the one cell it is measured on."""
    record = latest(load("certificate_sweep")).get(FACE_CELL)
    tied = (record or {}).get("tied") or {}
    if tied.get("manifold_dimension") is None:
        return
    print("% --- the certified face ---")
    macro("FACENET", display(FACE_CELL[0]))
    macro("FACEMU", f"{FACE_CELL[1]:g}")
    macro("FACEGROUPS", tied["n_interior"])
    macro("FACERANK", tied["gap_rank"])
    macro("FACEDIM", tied["manifold_dimension"])


def uniqueness():
    """How large the equilibrium set is, and where a flow is provably alone."""
    records = latest(load("solution_set"))
    if not records:
        return
    certified = [record for record in records.values() if record.get("unique")]
    print("% --- the solution set ---")
    macro("NUNIQUECELLS", len(certified))
    macro("NDIAMCELLS", len(records))
    widths = [record["diameter_flow_relative"] for record in records.values()]
    if widths:
        macro("SETWIDTH", sci(max(widths)).strip("$"))


# ---------------------------------------------------------------------------------------------------
# Revision 0: the sharpness-keyed exhibits (manuscript/revision0/PLAN.md, section 2)
# ---------------------------------------------------------------------------------------------------

ARMS = tuple((arm, ARM_NAME[arm]) for arm in ("fixed", "practical", "exact", "pathbased"))


def latest_tau(records):
    """One record per (network, tau), the last written winning."""
    cells = {}
    for record in records:
        if "network" in record and record.get("tau") is not None:
            cells[(record["network"], float(record["tau"]))] = record
    return cells


def _cell(value, digits=2, missing="n.d."):
    """A table cell: scientific where the value is small, dashed where it is absent."""
    if value is None:
        return missing
    try:
        if not (value == value):
            return missing
    except TypeError:
        return missing
    return sci(value, digits) if abs(float(value)) < 1e-2 else num(value, digits)


def _tau_columns(grid=TAU_GRID):
    return [f"$\\tau={value:g}$" for value in grid]


#: Marks on a cell of the sharpness tables. The number stays, because a marked number says more than
#: a blank, and the comment lines under a table name every marked cell with the gap it stopped at,
#: which is what its caption is written from.
STOPPED_SHORT = r"\textsuperscript{\textdagger}"
REFERENCE_SHORT = r"\textsuperscript{\textdaggerdbl}"
AT_REFERENCE = r"$<$tol"

MARK_MEANING = {
    AT_REFERENCE: "the reference solve was started at this flow and met its tolerance without a step, "
                  "so the distance is below what the reference resolves (its gap at the flow)",
    STOPPED_SHORT: "this arm stopped before its tolerance (the gap it reached), and no comparison is "
                   "drawn on the cell",
    REFERENCE_SHORT: "the reference stopped before its tolerance (the gap it reached)",
}


def _marked_notes(marked):
    for mark, cells in marked.items():
        if cells:
            listed = ", ".join(f"{where} ({'n.r.' if gap is None else f'{gap:.1e}'})"
                               for where, gap in cells.items())
            print(f"% {mark}: {MARK_MEANING[mark]}: {listed}")


def screen_table():
    """The full-graph threshold per network: the smallest sharpness at which the rule screen passes.

    Beside it, the sharpness at which the first submission's global screen would have passed, so the
    reader sees what the transit rule changes, and the blocked-transit sensitivity where it differs
    from the data's own rule.
    """
    cells = latest_tau(load("screen"))
    print(row(["network", r"$\bar c$", r"$\tau_{\mathrm{FG}}$ (rule)", r"$\tau$ (global screen)",
               r"$\tau$ (no transit)", "rule"]))
    print(RULE)
    threshold = {}
    for network in SCREEN_NETWORKS:
        rows = sorted((tau, record) for (name, tau), record in cells.items() if name == network)
        if not rows:
            continue
        cbar = rows[0][1].get("cbar")
        passing = [tau for tau, record in rows if record.get("well_posed")]
        global_passing = [tau for tau, record in rows
                          if record.get("radius_global") is not None and record["radius_global"] < 1]
        blocked_passing = [tau for tau, record in rows
                           if record.get("radius_no_transit") is not None
                           and record["radius_no_transit"] < 1]
        threshold[network] = min(passing) if passing else None
        print(row([display(network), num(cbar, 2) if cbar is not None else "n.r.",
                   f"{min(passing):g}" if passing else f"none up to {max(SCREEN_TAU_GRID):g}",
                   f"{min(global_passing):g}" if global_passing else "none",
                   (f"{min(blocked_passing):g}" if blocked_passing else "none")
                   if rows[0][1].get("radius_no_transit") is not None else "same",
                   rows[0][1].get("screen_rule", "")]))
    macro("NFGNETS", sum(1 for value in threshold.values() if value is not None))
    macro("NSCREENNETS", len(threshold))


def _distance_table(reference: str, label: str):
    cells = latest_tau(load("consistency"))
    print(row(["network", "model"] + _tau_columns()))
    print(RULE)
    marked = {AT_REFERENCE: {}, STOPPED_SHORT: {}, REFERENCE_SHORT: {}}
    for network in CERTIFICATE_TIER:
        for arm, name in ARMS:
            values = []
            for tau in TAU_GRID:
                record = cells.get((network, float(tau))) or {}
                text = _cell(record.get(f"{arm}_vs_{reference}_cost_rel"))
                where = f"{display(network)} tau={tau:g}"
                if at_reference(record, arm, reference):
                    text = AT_REFERENCE
                    marked[AT_REFERENCE][where] = record.get(f"{reference}_final_gap")
                elif text != "n.d.":
                    if stopped_short(record, arm):
                        text += STOPPED_SHORT
                        marked[STOPPED_SHORT][f"{where}, {name}"] = record.get(f"{arm}_gap")
                    if stopped_short(record, reference):
                        text += REFERENCE_SHORT
                        marked[REFERENCE_SHORT][where] = record.get(f"{reference}_final_gap")
                values.append(text)
            if all(value == "n.d." for value in values):
                continue
            print(row([display(network), name] + values))
    print(f"% {label}")
    _marked_notes(marked)


def dichotomy():
    """Relative cost distance of each model to the full-graph equilibrium, by sharpness.

    The theory predicts a fall for the endogenous support (Theorem A) and a floor for the fixed one
    (Theorem D). A cell reads n.d. where the full graph is ill posed at that sharpness.
    """
    _distance_table("full", "distance to the full-graph equilibrium, relative l2 in cost")
    cells = latest_tau(load("consistency"))
    defined = [record for record in cells.values() if record.get("full_status") == "converged"]
    macro("NCONSISTENCYCELLS", len(cells))
    macro("NFULLDEFINED", len(defined))
    macro("NFULLNETS", len({record["network"] for record in defined}))
    macro("NFULLBELOWTOL", sum(1 for record in defined if at_reference(record, "practical")))
    macro("NPATHSHORT", sum(1 for record in cells.values() if stopped_short(record, "pathbased")))


def anchor():
    """Relative cost distance of each model to the deterministic equilibrium, by sharpness.

    Defined at every cell. The endogenous support's distance should fall (Theorem C), the fixed
    support's should not where the deterministic flow uses a link it excludes (Theorem D).
    """
    _distance_table("ue", "distance to the deterministic equilibrium, relative l2 in cost")


def timing_arms():
    """Wall time of every arm at the default sharpness, and the practical route's worst over the grid.

    All arms of a cell ran in one task on one node with the same core count. The exact route's time is
    the certificate sweep's own record of its cell. A cell that ran out its budget without a verdict
    prints unres., because n.r. would say it was never run.
    """
    cells = latest_tau(load("consistency"))
    certificates = latest_tau(load("certificate_tau"))
    print(row(["network", f"{ARM_NAME['fixed']} (s)", "ours, practical route (s)", "ours, exact route (s)",
               "path set (s)", f"{ARM_NAME['pathbased']} (s)", f"{ARM_NAME['full']} (s)",
               r"ours, practical route, worst over $\tau$ (s)"]))
    print(RULE)
    marked = {STOPPED_SHORT: {}}

    def timed(record, arm, name, missing):
        seconds = record.get(f"{arm}_seconds")
        if seconds is None:
            return missing
        if not stopped_short(record, arm):
            return num(seconds, 1)
        # A time that ends in a stop short of the tolerance is not the time of a solve.
        marked[STOPPED_SHORT][f"{display(record['network'])}, {name}"] = record.get(
            "full_final_gap" if arm == "full" else f"{arm}_gap")
        return num(seconds, 1) + STOPPED_SHORT

    for network in CERTIFICATE_TIER:
        record = cells.get((network, float(TAU_DEFAULT)))
        if record is None:
            continue
        worst = max((cells[key].get("practical_seconds") or 0.0) for key in cells if key[0] == network)
        if record.get("exact_seconds"):
            exact = num(record["exact_seconds"], 1)
        elif (certificates.get((network, float(TAU_DEFAULT))) or {}).get("unresolved"):
            exact = "unres."
        else:
            exact = "n.r."
        print(row([display(network), num(record.get("fixed_seconds"), 1),
                   num(record.get("practical_seconds"), 1), exact,
                   num(record.get("pathbased_generation_seconds"), 1)
                   if record.get("pathbased_generation_seconds") is not None else "n.r.",
                   timed(record, "pathbased", ARM_NAME["pathbased"], "n.r."),
                   timed(record, "full", ARM_NAME["full"], "n.d."), num(worst, 1)]))
    _marked_notes(marked)


def cost_table():
    """The main text's wall times at the default sharpness: every model but the exact route.

    The exact route's time depends on the regime of the cell and not on its size, from seconds on a
    strict cell to hours on a relaxed one, so one column at one sharpness describes it badly. The
    text gives it by regime, `exact_cells` gives it for every cell, and `timing_arms` keeps the column
    for the supplement. The rows and the other columns are those of `timing_arms`, with the practical
    route's two times side by side and the two times of path-based logit side by side.
    """
    cells = latest_tau(load("consistency"))
    print(row(["network", f"{ARM_NAME['fixed']} (s)", "ours, practical route (s)",
               r"ours, practical route, worst over $\tau$ (s)", "path set (s)",
               f"{ARM_NAME['pathbased']} (s)", f"{ARM_NAME['full']} (s)"]))
    print(RULE)
    marked = {STOPPED_SHORT: {}}

    def timed(record, arm, missing):
        seconds = record.get(f"{arm}_seconds")
        if seconds is None:
            return missing
        if not stopped_short(record, arm):
            return num(seconds, 1)
        marked[STOPPED_SHORT][f"{display(record['network'])}, {ARM_NAME[arm]}"] = record.get(
            "full_final_gap" if arm == "full" else f"{arm}_gap")
        return num(seconds, 1) + STOPPED_SHORT

    for network in CERTIFICATE_TIER:
        record = cells.get((network, float(TAU_DEFAULT)))
        if record is None:
            continue
        worst = max((cells[key].get("practical_seconds") or 0.0) for key in cells if key[0] == network)
        print(row([display(network), num(record.get("fixed_seconds"), 1),
                   num(record.get("practical_seconds"), 1), num(worst, 1),
                   num(record.get("pathbased_generation_seconds"), 1)
                   if record.get("pathbased_generation_seconds") is not None else "n.r.",
                   timed(record, "pathbased", "n.r."), timed(record, "full", "n.d.")]))
    _marked_notes(marked)


def gap_certificate():
    """The slope-free certificate in use, on each network at the smallest grid sharpness at which the
    full graph is solved there.

    For the fixed and the practical arm: the entropy gap E, which is the bound of Theorem A' as the
    paper states it from 2026-11-16, and the product gap measured after solving the full graph. The
    last column is the bound's looseness. Until that date the bound was 2(G + E) with the full-graph
    gap G, under convex costs. The product gap is at most E alone, with no convexity, and G is no
    longer read. The printed sharpness is chosen by where the full graph is solved and not by the
    bound, and the counts cover every cell. At the default sharpness the full graph is solved on one
    network only, which is why the table is not printed there.
    """
    cells = latest_tau(load("consistency"))
    print(row(["network", r"$\tau$", "model", "$E$", r"$\sum|\Delta c||\Delta x|$", "ratio"]))
    print(RULE)
    shown = {}
    for (network, tau), record in sorted(cells.items()):
        if record.get("full_status") == "converged":
            shown.setdefault(network, tau)
    holds = total = set_aside = 0
    rank = {network: index for index, network in enumerate(CERTIFICATE_TIER)}
    for (network, tau), record in sorted(cells.items(),
                                         key=lambda item: (rank.get(item[0][0], len(rank)), item[0])):
        if record.get("full_status") != "converged":
            continue
        for arm in ("fixed", "practical"):
            e, product = record.get(f"{arm}_entropy_gap"), record.get(f"{arm}_vs_full_product_gap")
            if e is None or product is None:
                continue
            if at_reference(record, arm):
                # The measured product gap is zero by construction, and E is rounding of either
                # sign, so comparing them tests nothing and can read as a failed bound.
                set_aside += 1
                continue
            total += 1
            holds += int(product <= e)
            if shown.get(network) == tau:
                print(row([display(network), f"{tau:g}", dict(ARMS)[arm], sci(e, 2), sci(product, 2),
                           num(e / max(product, 1e-300), 1)]))
    macro("NAPRIMECELLS", total)
    macro("NAPRIMEHOLDS", holds)
    macro("NAPRIMEATREF", set_aside)


#: A distance enters the rate fit when it is at least this many times the final residual of the
#: full-graph solve it is measured against. Below that the solve cannot tell the two flows apart, and
#: the point reports the solve's resolution and not the model's distance. Fixed in the plan
#: (section 2.5, 2026-11-16) on a finding logged on 2026-11-15, before the rows it is applied to.
RATE_RESOLUTION = 10.0

#: Points a rate is fitted on at the least.
RATE_POINTS = 3


def _margin(record, field="excess_margin"):
    """The exclusion margin a row records, or nothing where the row predates the current definition.

    A row without the current stamp holds the minimum over links with a negative gap only
    (``config.MARGIN_REVISION``). Printed beside a corrected value it would be one quantity under
    another's heading, so it reads as not recorded.
    """
    return record.get(field) if record.get("margin_revision") == MARGIN_REVISION else None


def _resolved(record) -> bool:
    """Whether the practical route's distance to the full-graph equilibrium is one the solve resolves."""
    distance, residual = record.get("practical_vs_full_cost_rel"), record.get("full_final_gap")
    return bool(distance) and residual is not None and distance >= RATE_RESOLUTION * residual


def rates():
    """The fitted decay rate of the practical route's distance to the full graph against the excess
    margin, per network, over the cells where the full graph is solved and the distance is resolved.

    Theorem A predicts ln d <= const - (mu - nu0) Delta_ex, so the slope of ln d against mu should be at
    least as steep as minus the smallest excess margin over the cells. Three points make a fit. A cell
    whose distance is below ``RATE_RESOLUTION`` times the final residual of its full-graph solve is
    left out: the solve was started at the practical flow, and such a distance is its own rounding.
    A network that has the solved cells for a fit and loses it to that rule is named in a comment,
    and in two macros when it is the only one, so the text can say where the fit is missing and why.
    """
    cells = latest_tau(load("consistency"))
    print(row(["network", "points", r"fitted rate (per unit $\mu$)", r"$\min \Delta_{\mathrm{ex}}$",
               "ratio"]))
    print(RULE)
    fitted = above = points = 0
    unfitted, notes = [], []
    for network in CERTIFICATE_TIER:
        solved = [record for (name, tau), record in cells.items()
                  if name == network and record.get("full_status") == "converged"]
        rows = [record for record in solved if _resolved(record)]
        if len(rows) < len(solved):
            notes.append(f"% {display(network)}: {len(solved) - len(rows)} of {len(solved)} solved cell(s) "
                         f"below {RATE_RESOLUTION:g} times the residual of the full-graph solve, "
                         f"{len(rows)} in the fit")
        if len(rows) < RATE_POINTS:
            if len(solved) >= RATE_POINTS:
                unfitted.append((network, len(solved), len(solved) - len(rows)))
            continue
        mus = [record["mu"] for record in rows]
        distances = [record["practical_vs_full_cost_rel"] for record in rows]
        slope = _semilog_rate(mus, distances)
        margins = [_margin(record) for record in rows]
        stale = sum(margin is None for margin in margins)
        if stale:
            notes.append(f"% {display(network)}: the margin of {stale} of {len(rows)} fitted cell(s) is "
                         f"not recorded under {MARGIN_REVISION}, so no margin is printed")
        smallest = None if stale else min(margins)
        print(row([display(network), str(len(rows)), num(slope, 3),
                   num(smallest, 3) if smallest is not None else "n.r.",
                   num(slope / smallest, 2) if smallest else "n.r."]))
        if smallest and slope == slope:
            fitted += 1
            points += len(rows)
            above += int(slope >= smallest)
    for note in notes:
        print(note)
    macro("NRATENETS", fitted)
    macro("NRATEABOVE", above)
    macro("NRATEPOINTS", points)
    macro("NRATEUNFITTED", len(unfitted))
    if len(unfitted) == 1:
        network, solved_cells, below = unfitted[0]
        print(f"% not fitted: {display(network)}")
        macro("RATEUNFITSOLVED", solved_cells)
        macro("RATEUNFITBELOW", below)


def _semilog_rate(mus, distances):
    """The decay rate: minus the slope of ln(distance) against mu, which is what Theorem A bounds."""
    import numpy as np

    pairs = [(mu, value) for mu, value in zip(mus, distances) if value and value > 0.0]
    if len(pairs) < 3:
        return float("nan")
    x = np.array([mu for mu, _ in pairs])
    y = np.log(np.array([value for _, value in pairs]))
    slope, _ = np.polyfit(x, y, 1)
    return float(-slope)


def regime_table():
    """Where each network sits in the phase picture.

    The deterministic equilibrium's isolation margin (zero is a tie at the deterministic limit, where
    Theorem C is silent), the tied pairs behind a zero margin and how many of them are persistent (the
    split the tied-limit theorem is stated with), the share of the deterministic flow on pairs the
    free-flow support excludes (nonzero is the hypothesis of Theorem D), the sharpness values of the
    grid at which a strict equilibrium was certified, with the ties its cost carries at the first of
    them, the smallest sharpness with a strict tie-free certificate, and the smallest at which the
    full graph is well posed at free flow.

    A row written before a field existed prints ``n.r.`` in its column. It does not print zero: a
    zero there says the deterministic equilibrium was looked at and found tie-free.

    A threshold is a statement about the cells that carry a certified verdict. Where every cell of a
    network's grid carries one and none is strict, the entry says the regime starts beyond the grid.
    Where some cell carries none (unread, not certified, or stopped on its budget), an empty column
    prints ``n.r.`` and a filled one is starred, because the cell without a verdict could be strict.
    """
    cells = latest_tau(load("regimes"))
    beyond = f"$>{max(TAU_GRID):g}$"
    star = r"\textsuperscript{*}"
    print(row(["network", r"$\Delta_{\mathrm{iso}}(c^{\mathrm{UE}})$",
               r"tied pairs at $c^{\mathrm{UE}}$", "of which persistent",
               r"$\Delta_{\mathrm{ex}}(c^{\mathrm{UE}})$", "UE flow excluded by free-flow support",
               r"certified strict at $\tau$", "tied pairs at the first", "of which persistent",
               r"strict and tie-free from $\tau$", r"full graph from $\tau$", "UE gap"]))
    print(RULE)
    without_verdict = {}
    excluded = []
    for network in CERTIFICATE_TIER:
        rows = {tau: record for (name, tau), record in cells.items() if name == network}
        if not rows:
            continue
        record = next(iter(rows.values()))
        excluded.append((record.get("free_flow_excluded_share"),
                         record.get("ue_used_pairs_excluded_by_free_flow")))
        tied, persistent = record.get("ue_tied_pairs"), record.get("ue_persistent_tied_pairs")
        open_cells = [tau for tau in TAU_GRID
                      if (rows.get(float(tau)) or {}).get("certified") is not True]
        if open_cells:
            without_verdict[display(network)] = open_cells

        strict_at = record.get("strict_certified_taus")
        if strict_at is None:
            strict_text, first = "n.r.", None
        elif strict_at:
            first = min(strict_at)
            strict_text = ", ".join(f"{tau:g}" for tau in sorted(strict_at)) + (star if open_cells
                                                                                else "")
        else:
            strict_text, first = ("n.r." if open_cells else beyond), None
        if first is None:
            counts = ["n.r." if strict_at is None else "---"] * 2
        else:
            at_first = rows.get(float(first), {})
            counts = ["n.r." if at_first.get(field) is None else f"{at_first[field]}"
                      for field in ("n_tied_pairs", "n_persistent_tied_pairs")]

        tie_free = record.get("strict_threshold")
        if tie_free is None:
            tie_free_text = "n.r." if open_cells else beyond
        else:
            tie_free_text = f"{tie_free:g}" + (star if any(tau < tie_free for tau in open_cells)
                                               else "")
        print(row([display(network), _cell(record.get("ue_isolation_margin"), 2),
                   "n.r." if tied is None else f"{tied}",
                   "n.r." if persistent is None else f"{persistent}",
                   _cell(_margin(record, "ue_excess_margin"), 2, missing="n.r."),
                   f"{100 * record.get('free_flow_excluded_share', 0):.2f}\\%",
                   strict_text, *counts, tie_free_text,
                   f"{record['full_graph_threshold']:g}" if record.get("full_graph_threshold")
                   else "none", sci(record.get("ue_relative_gap"), 1)]))
    for network, taus in without_verdict.items():
        print(f"% {network}: no certified verdict at tau = {', '.join(f'{tau:g}' for tau in taus)}")
    # The hypothesis of Theorem D, network by network: user-equilibrium flow on pairs the free-flow
    # support excludes. A row without the field is not counted as a network without such flow.
    measured = [(share, pairs) for share, pairs in excluded if share is not None and pairs is not None]
    if measured:
        macro("NEXCLNETS", sum(1 for _, pairs in measured if pairs > 0))
        macro("NEXCLMEASURED", len(measured))
        macro("EXCLSHAREMIN", _bare(100 * min(share for share, _ in measured)))
        macro("EXCLSHAREMAX", _bare(100 * max(share for share, _ in measured)))
    if cells and all("strict_certified_taus" in record for record in cells.values()):
        # Emitted only from rows that carry the field: a count over rows written before it existed
        # would be a zero that nobody measured.
        macro("NSTRICTNETS", len({name for (name, _), record in cells.items()
                                  if record["strict_certified_taus"]}))


def regimes_main():
    """The main text's regime table: eight of the twelve columns of `regime_table`.

    What the two regime theorems are stated with, and what the grid shows of them. At the user
    equilibrium cost: the isolation margin, the tied pairs behind a zero margin, how many of them are
    persistent, and the share of the flow on pairs the free-flow support excludes. On the grid: the
    smallest value from which every cell to the sharp end carries a certified strict equilibrium, with
    the ties its cost carries there and how many are persistent. The excess margin, the tie-free
    threshold, the full-graph threshold and the gap of the deterministic solve stay in the full table.

    The strict column is a threshold and not a list, which it can be because the strict verdicts of
    every network reach the sharp end without a break. Where the sharpest cell is not strict the entry
    says the regime starts beyond the grid, and a star marks a value below which some cell carries
    no certified verdict. No macro is emitted here: `regime_table` emits them once.
    """
    cells = latest_tau(load("regimes"))
    grid = sorted(float(tau) for tau in TAU_GRID)
    beyond = f"$>{max(grid):g}$"
    star = r"\textsuperscript{*}"
    print(row(["network", r"$\Delta_{\mathrm{iso}}(c^{\mathrm{UE}})$", "tied pairs", "persistent",
               "UE flow excluded", r"strict from $\tau$", "tied pairs", "persistent"]))
    print(RULE)
    for network in CERTIFICATE_TIER:
        rows = {tau: record for (name, tau), record in cells.items() if name == network}
        if not rows:
            continue
        record = next(iter(rows.values()))
        tied, persistent = record.get("ue_tied_pairs"), record.get("ue_persistent_tied_pairs")
        open_cells = [tau for tau in grid if (rows.get(tau) or {}).get("certified") is not True]
        strict_at = record.get("strict_certified_taus")
        first = None
        if strict_at is not None:
            strict = {float(tau) for tau in strict_at}
            for tau in reversed(grid):
                if tau not in strict:
                    break
                first = tau
        if strict_at is None:
            strict_text, counts = "n.r.", ["n.r."] * 2
        elif first is None:
            strict_text, counts = ("n.r." if max(grid) in open_cells else beyond), ["---"] * 2
        else:
            strict_text = f"{first:g}" + (star if any(tau < first for tau in open_cells) else "")
            at_first = rows.get(first, {})
            counts = ["n.r." if at_first.get(field) is None else f"{at_first[field]}"
                      for field in ("n_tied_pairs", "n_persistent_tied_pairs")]
        print(row([display(network), _cell(record.get("ue_isolation_margin"), 2),
                   "n.r." if tied is None else f"{tied}",
                   "n.r." if persistent is None else f"{persistent}",
                   "n.r." if record.get("free_flow_excluded_share") is None
                   else f"{100 * record['free_flow_excluded_share']:.2f}\\%",
                   strict_text, *counts]))


def inventory_table():
    """The tie inventory of every deposited certified flow, recomputed from the flow. Replaces the counts
    the certificate rows carry. The recomputed count is the record's: the count deposited with a flow
    stays in that flow's row and is not printed beside it."""
    records = latest(load("inventory"))
    print(row(["network"] + [f"$\\mu={value:g}$" for value in DISPERSIONS]))
    print(RULE)
    tie_free = 0
    for network in CERTIFICATE_TIER:
        cells = []
        for value in DISPERSIONS:
            record = records.get((network, float(value)))
            if record is None:
                cells.append("n.r.")
                continue
            tied = record.get("n_tied_pairs")
            tie_free += int(tied == 0)
            cells.append(f"{tied}")
        print(row([display(network)] + cells))
    macro("NTIEFREECORRECTED", tie_free)
    macro("NINVENTORY", len(records))


def _bare(value, digits: int = 2) -> str:
    """A number for use inside math the text already opens, so the macro carries no dollar signs."""
    return num(value, digits).strip("$")


def tier_table():
    """The benchmark networks of the revision: sizes and the scale that resolves sharpness to dispersion.

    The scale is read from the comparison rows, which record it, so the table and the cells agree.
    """
    cells = latest_tau(load("consistency"))
    for network in CERTIFICATE_TIER:
        rows = [record for (name, _), record in cells.items() if name == network]
        if not rows:
            continue
        record = rows[0]
        print(row([display(network), f"{record['n_nodes']:,}".replace(",", "{,}"),
                   str(record["n_zones"]), f"{record['n_links']:,}".replace(",", "{,}"),
                   f"{record['demanded_pairs']:,}".replace(",", "{,}"), num(record.get("cbar"), 3)]))


#: The four networks whose deterministic equilibrium is tied, and the letters their macros carry.
BERLIN_MACRO_NAMES = (("Berlin-Friedrichshain", "FRIED"), ("Berlin-Prenzlauerberg-Center", "PRENZ"),
                      ("Berlin-Tiergarten", "TIER"), ("Berlin-Mitte-Center", "MITTE"))


def berlin_ties():
    """What the tied-limit theorem is checked against on the four networks whose user equilibrium ties.

    The tied and persistent pairs at the deterministic cost (regimes rows), the smallest grid sharpness
    with a certified strict equilibrium, and the smallest off-grid one among the deposited certified
    flows (inventory rows, at the dispersion times the network's scale) with the ties its cost carries.
    """
    regimes = latest_tau(load("regimes"))
    inventory = latest(load("inventory"))
    for network, name in BERLIN_MACRO_NAMES:
        rows = [record for (net, _), record in regimes.items() if net == network]
        if not rows:
            continue
        record = rows[0]
        if record.get("ue_tied_pairs") is not None:
            macro(f"UETIED{name}", record["ue_tied_pairs"])
            macro(f"UEPERS{name}", record["ue_persistent_tied_pairs"])
        if record.get("strict_certified_taus"):
            macro(f"GRIDSTRICT{name}", f"{min(record['strict_certified_taus']):g}")
        cbar = record.get("cbar")
        strict = sorted((float(mu), cell) for (net, mu), cell in inventory.items()
                        if net == network and cell.get("kind") == "strict")
        if strict and cbar:
            mu, cell = strict[0]
            macro(f"OFFSTRICT{name}", f"{mu * cbar:.0f}")
            macro(f"OFFTIED{name}", cell.get("n_tied_pairs"))


def headlines():
    """The counts and extremes the abstract, the introduction and the conclusion quote.

    Each count is taken over the cells where both of the distances it compares were measured, and the
    number of such cells is emitted beside it, so an unread cell neither helps nor hurts a count.
    """
    cells = latest_tau(load("consistency"))
    both = [record for record in cells.values()
            if record.get("practical_vs_ue_cost_rel") is not None
            and record.get("fixed_vs_ue_cost_rel") is not None]
    macro("NUECELLS", len(both))
    macro("NUECLOSER", sum(1 for record in both
                           if record["practical_vs_ue_cost_rel"] < record["fixed_vs_ue_cost_rel"]))
    defined = [record for record in cells.values() if record.get("full_status") == "converged"
               and record.get("practical_vs_full_cost_rel") is not None
               and record.get("fixed_vs_full_cost_rel") is not None]
    macro("NFGCELLS", len(defined))
    macro("NFGCLOSER", sum(1 for record in defined
                           if record["practical_vs_full_cost_rel"] < record["fixed_vs_full_cost_rel"]))
    paired = [record for record in defined if record.get("pathbased_vs_full_cost_rel") is not None
              and not stopped_short(record, "pathbased")]
    macro("NFGPATHCELLS", len(paired))
    macro("NFGPATHCLOSER", sum(1 for record in paired if record["practical_vs_full_cost_rel"]
                               < record["pathbased_vs_full_cost_rel"]))
    # The other side of the same two comparisons, for the supplement, which states the cells on which
    # path-based logit is the closer of the two. A count of the cells where it is not would leave a
    # reader to subtract, and a tie would vanish in the subtraction.
    macro("NFGPATHBEHIND", sum(1 for record in paired if record["pathbased_vs_full_cost_rel"]
                               < record["practical_vs_full_cost_rel"]))
    against_ue = [record for record in both if record.get("pathbased_vs_ue_cost_rel") is not None
                  and not stopped_short(record, "pathbased")]
    macro("NUEPATHCELLS", len(against_ue))
    macro("NUEPATHCLOSER", sum(1 for record in against_ue if record["practical_vs_ue_cost_rel"]
                               < record["pathbased_vs_ue_cost_rel"]))
    macro("NUEPATHBEHIND", sum(1 for record in against_ue if record["pathbased_vs_ue_cost_rel"]
                               < record["practical_vs_ue_cost_rel"]))
    sharpest = max(TAU_GRID)
    quarter = sharpest / 4
    sharp_paired = [record for record in paired if float(record["tau"]) >= sharpest / 2]
    macro("NFGPATHCELLSSHARP", len(sharp_paired))
    macro("NFGPATHCLOSERSHARP", sum(1 for record in sharp_paired if record["practical_vs_full_cost_rel"]
                                    < record["pathbased_vs_full_cost_rel"]))
    sharp_fg = [record for record in defined if float(record["tau"]) == float(sharpest)]
    if sharp_fg:
        macro("PRACTFGSHARPMAX", _bare(max(record["practical_vs_full_cost_rel"] for record in sharp_fg)))
        macro("FIXEDFGSHARPMIN", _bare(min(record["fixed_vs_full_cost_rel"] for record in sharp_fg)))
        macro("FIXEDFGSHARPMAX", _bare(max(record["fixed_vs_full_cost_rel"] for record in sharp_fg)))
    # The two shapes at the sharp end, network by network: each support's distance to the deterministic
    # equilibrium at the sharpest value as a multiple of its distance a fourfold sharpness earlier, and
    # the ratio of the two distances at the sharpest value. Only networks with both cells enter.
    ratios = {"practical": [], "fixed": []}
    apart = []
    for network in CERTIFICATE_TIER:
        start = cells.get((network, float(quarter))) or {}
        end = cells.get((network, float(sharpest))) or {}
        for arm in ratios:
            before, after = start.get(f"{arm}_vs_ue_cost_rel"), end.get(f"{arm}_vs_ue_cost_rel")
            if before and after:
                ratios[arm].append(after / before)
        fixed, practical = end.get("fixed_vs_ue_cost_rel"), end.get("practical_vs_ue_cost_rel")
        if fixed and practical:
            apart.append(fixed / practical)
    for arm, name in (("practical", "PRACTUERATIO"), ("fixed", "FIXEDUERATIO")):
        if ratios[arm]:
            macro(f"N{name}NETS", len(ratios[arm]))
            macro(f"{name}LO", _bare(min(ratios[arm])))
            macro(f"{name}HI", _bare(max(ratios[arm])))
    if apart:
        macro("FIXEDOVERPRACTLO", _bare(min(apart)))
        macro("FIXEDOVERPRACTHI", _bare(max(apart)))
    sharp = [record for (name, tau), record in cells.items() if tau == float(sharpest)
             and record.get("practical_vs_ue_cost_rel") is not None
             and record.get("fixed_vs_ue_cost_rel") is not None]
    if sharp:
        macro("PRACTUESHARPMAX", _bare(max(record["practical_vs_ue_cost_rel"] for record in sharp)))
        macro("FIXEDUESHARPMIN", _bare(min(record["fixed_vs_ue_cost_rel"] for record in sharp)))
    exact = [record for record in cells.values() if record.get("exact_vs_practical_cost_rel") is not None]
    macro("NEXACTPAIRED", len(exact))
    if exact:
        macro("EXACTPRACTMAX", _bare(max(record["exact_vs_practical_cost_rel"] for record in exact)))
    # Where the equilibrium is strict the two routes find one point, and where it is relaxed each returns
    # a member of a set, so a maximum over both kinds describes neither.
    by_kind = {kind: [record["exact_vs_practical_cost_rel"] for record in exact
                      if record.get("exact_kind") == kind] for kind in ("strict", "relaxed")}
    macro("NEXACTPAIREDSTRICT", len(by_kind["strict"]))
    macro("NEXACTPAIREDRELAXED", len(by_kind["relaxed"]))
    if by_kind["strict"]:
        macro("EXACTPRACTSTRICTMAX", _bare(max(by_kind["strict"])))
    if by_kind["relaxed"]:
        macro("EXACTPRACTRELAXEDMED", _bare(statistics.median(by_kind["relaxed"])))
    small = [record for record in cells.values() if record["network"] != "Chicago-Sketch"
             and record.get("practical_seconds") is not None]
    large = [record for record in cells.values() if record["network"] == "Chicago-Sketch"
             and record.get("practical_seconds") is not None]
    if small:
        macro("PRACTSECSMALLMAX", _bare(max(record["practical_seconds"] for record in small), 1))
    if large:
        macro("PRACTMINCHILO", _bare(min(record["practical_seconds"] for record in large) / 60.0, 1))
        macro("PRACTMINCHIHI", _bare(max(record["practical_seconds"] for record in large) / 60.0, 1))
    # The local-slope test of the practical route's own flow (Theorem G), and what it costs. The
    # route's time excludes it, so the timing caption quotes it separately.
    tested = [record for record in cells.values() if record.get("practical_exact_certified") is not None]
    macro("NPRACTTESTED", len(tested))
    macro("NPRACTEXACT", sum(1 for record in tested if record["practical_exact_certified"]))
    checks = [record["practical_certificate_seconds"] for record in cells.values()
              if record.get("practical_certificate_seconds") is not None]
    if checks:
        macro("PRACTCERTSECMAX", _bare(max(checks), 2))

    certificates = latest_tau(load("certificate_tau"))
    kinds = [record.get("kind") for record in certificates.values()]
    macro("NEXACTCELLS", len(certificates))
    macro("NEXACTSTRICT", sum(1 for kind in kinds if kind == "strict"))
    macro("NEXACTRELAXED", sum(1 for kind in kinds if kind == "relaxed"))
    macro("NEXACTCERTIFIED", sum(1 for record in certificates.values() if record.get("certified")))
    macro("NEXACTUNRESOLVED", sum(1 for record in certificates.values() if record.get("unresolved")))
    macro("NEXACTNOTCERT", sum(1 for kind in kinds if kind == "not certified"))
    # The time of the round that returned the certificate, which understates a cell that resumed from
    # saved state. The rounds of each cell are read from the job logs before the number is quoted.
    strict = [record for record in certificates.values()
              if record.get("kind") == "strict" and record.get("certified")
              and record.get("seconds") is not None]
    if strict:
        macro("EXACTSTRICTSECMAX", _bare(max(record["seconds"] for record in strict), 1))
    small = [record["seconds"] for record in strict if record["network"] != "Chicago-Sketch"]
    large = [record["seconds"] for record in strict if record["network"] == "Chicago-Sketch"]
    if small:
        macro("EXACTSTRICTSECSMALLMAX", _bare(max(small), 1))
    if large:
        macro("EXACTSTRICTMINCHIMAX", _bare(max(large) / 60.0, 1))


def witness_margins():
    """The smallest strictly signed violating gap of the five-node witness at the three sensitivities
    where no candidate support reproduces itself, the hypothesis of the robust non-existence theorem."""
    rows = [record for record in load("witness") if record.get("smallest_violation_margin") is not None]
    last = {}
    for record in rows:
        last[float(record["mu"])] = record
    for value, name in ((0.5, "WITNESSGAPLO"), (1.0, "WITNESSGAPMID"), (2.0, "WITNESSGAPHI")):
        record = last.get(value)
        if record is None:
            continue
        if record.get("n_fixed_points"):
            print(f"% witness mu={value:g}: {record['n_fixed_points']} self-consistent support(s), "
                  f"so the margin is not the hypothesis of the theorem there")
            continue
        macro(name, _bare(record["smallest_violation_margin"], 3))


def scale_table():
    """The large network: each arm against the deterministic equilibrium of the same instance."""
    records = latest_tau(load("scale"))
    print(row(["network", "links", r"$\tau$", "model", "wall time (s)", "iterations",
               "relative gap to UE", "total cost over UE"]))
    print(RULE)
    for (network, tau), record in sorted(records.items()):
        if record.get("unresolved"):
            print(row([display(network), f"{record['n_links']:,}".replace(",", "{,}"), f"{tau:g}",
                       "practical", "unresolved", "n.r.", "n.r.", "n.r."]))
            continue
        for arm, name in (("fixed", ARM_NAME["fixed"]), ("practical", ARM_NAME["practical"])):
            iterations = record.get(f"{arm}_iterations")
            print(row([display(network) if arm == "fixed" else "",
                       f"{record['n_links']:,}".replace(",", "{,}") if arm == "fixed" else "",
                       f"{tau:g}" if arm == "fixed" else "", name,
                       num(record.get(f"{arm}_seconds"), 1),
                       "n.r." if iterations is None else f"{iterations:,}".replace(",", "{,}"),
                       sci(record.get(f"{arm}_gap_to_ue"), 2),
                       sci(record.get(f"{arm}_total_cost_over_ue"), 2)]))
        macro("SCALELINKS", f"{record['n_links']:,}".replace(",", "{,}"))
        macro("SCALENODES", f"{record['n_nodes']:,}".replace(",", "{,}"))
        macro("SCALEZONES", record["n_zones"])
        macro("SCALEGAPOURS", _bare(100 * record["practical_gap_to_ue"], 2))
        macro("SCALEGAPFIXED", _bare(100 * record["fixed_gap_to_ue"], 2))
        macro("SCALECOSTOURS", _bare(100 * record["practical_total_cost_over_ue"], 2))
        macro("SCALECOSTFIXED", _bare(100 * record["fixed_total_cost_over_ue"], 2))
        macro("SCALEHOURS", _bare(record["practical_seconds"] / 3600.0, 2))
        macro("SCALEITERATIONS", f"{record['practical_iterations']:,}".replace(",", "{,}"))
        macro("SCALETIED", f"{record['practical_n_tied_pairs']:,}".replace(",", "{,}"))
        macro("SCALECONVENTION", sci(record["zero_cost_through_link_cost"], 0).strip("$"))
        macro("SCALEZEROLINKS", record["zero_cost_through_links"])


#: A stage's gap counts as below the fixed support's only by more than this fraction of it. The first
#: stage is read on the free-flow support and reproduces that gap to the solver's tolerance, on either
#: side of it, so a bare comparison would be decided by the last digits of two solves.
TRACE_BELOW_MARGIN = 1e-6

#: The thresholds of the trace's sentences, fixed before the run (PLAN section 2.6, R8). A stage is
#: near the settled gap when it is within this fraction of it. The figure stays in the main text only
#: if some stage up to this many iterations is within this factor of the settled gap.
TRACE_NEAR = 0.2
TRACE_MAIN_TEXT_ITERATIONS = 1000
TRACE_MAIN_TEXT_FACTOR = 2.0

#: The two states of the endogenous support a trace table holds, in the words of the figure's legend.
TRACE_STOPPED = "endogenous support (ours), loop stopped at this count"
TRACE_RETURNED = "endogenous support (ours), loop run to its own stop test"

#: The macro prefix of a traced cell other than the scale cell (added 2026-11-18, PLAN 2.6, R8b). Such a
#: cell has no scale row: its settled state is the trace's own last stage, where the loop stopped by its
#: own test. The scale cell keeps the unprefixed names and is read against the scale row as before.
TRACE_MACRO_PREFIX = {"Chicago-Sketch": "CHI"}


def _grouped(count) -> str:
    """A whole number with the thousands separator the text prints."""
    return f"{int(count):,}".replace(",", "{,}")


def _wall(seconds) -> str:
    """A wall time for a table cell: one decimal below a hundred seconds, whole seconds above."""
    return "n.r." if seconds is None else (f"${seconds:.1f}$" if seconds < 100.0
                                           else f"${_grouped(round(seconds))}$")


def trace_table():
    """The trace of the scale cell: the support the loop holds at each declared count, against the anchor.

    One row for the fixed support, one per stage, and one for the flow the practical route returns,
    which is the scale exhibit's row and is read from its sink. The seconds of a stage are the loop's
    from its first iteration plus that stage's own fixed-support solve, the time at which its flow is
    in hand. The macros name the first stage below the fixed support's gap, the first within a fifth of
    the settled gap, and the range of the gap from there to the last stage.

    Each of the three states is named once, on a line across the table, with its rows under it. A
    name repeated on every one of sixteen stages made the first column the widest and the table,
    scaled to the page, too small to read.

    The settled flow's digest in the trace row is held against the one in the scale row, and the fixed
    support's gap against the scale row's. A mismatch is printed and no macro is emitted for the cell:
    the two rows would then describe different instances.
    """
    traces = latest_tau(load("scale_trace"))
    scales = latest_tau(load("scale"))
    columns = ["iterations", "loop (s)", "solve (s)", "to this flow (s)", "relative gap to UE (\\%)",
               "total cost over UE (\\%)", "flow distance to the returned flow"]
    print(row(columns))
    print(RULE)

    def state(name: str) -> str:
        return f"\\multicolumn{{{len(columns)}}}{{l}}{{{name}}} \\\\"
    for position, (cell, record) in enumerate(sorted(traces.items())):
        stages = trace_stages(record)
        settled = scales.get(cell)
        if settled is not None and settled.get("unresolved"):
            settled = None
        # Each traced cell opens with its network, so that two cells in one table cannot be confused.
        if position:
            print(RULE)
        print(state(f"{display(cell[0])} at $\\tau={cell[1]:g}$"))
        # No iteration count for the fixed support: the column counts iterations of support
        # identification, and that model has none.
        print(state(ARM_NAME["fixed"]))
        print(row(["", "", "", _wall(record.get("fixed_seconds")), num(100 * record["fixed_gap_to_ue"]),
                   num(100 * record["fixed_total_cost_over_ue"]), ""]))
        named = None
        for stage in stages:
            name = TRACE_STOPPED if stage["stop"] == "iteration limit" else TRACE_RETURNED
            if name != named:
                print(RULE)
                print(state(name))
                named = name
            marks = "" if stage["polish_converged"] and stage["conserves"] else STOPPED_SHORT
            print(row([_grouped(stage["iterations"]) + marks, _wall(stage["loop_seconds"]),
                       _wall(stage["polish_seconds"]), _wall(stage["seconds"]),
                       num(100 * stage["gap_to_ue"]), num(100 * stage["total_cost_over_ue"]),
                       _cell(stage.get("vs_settled_flow_rel"), missing="n.r.")]))
        if settled is not None and not record.get("loop_stopped_by_its_own_test"):
            # Where the trace itself ran to the loop's own stop, its last stage is this row already.
            print(RULE)
            print(state(TRACE_RETURNED))
            print(row([_grouped(settled["practical_iterations"]), "", "",
                       _wall(settled["practical_seconds"]), num(100 * settled["practical_gap_to_ue"]),
                       num(100 * settled["practical_total_cost_over_ue"]), "$0$"]))

        where = f"{display(cell[0])} tau={cell[1]:g}"
        failed = [stage["iterations"] for stage in stages
                  if not (stage["polish_converged"] and stage["conserves"])]
        if failed:
            print(f"% {where}: the fixed-support solve stopped above tolerance or the flow lost demand "
                  f"at iteration(s) {failed}")
        prefix = ""
        if settled is None:
            prefix = TRACE_MACRO_PREFIX.get(cell[0])
            if prefix is None or not record.get("loop_stopped_by_its_own_test"):
                print(f"% {where}: no settled row in the scale sink, and no trace of a declared cell "
                      "that ran to the loop's own stop, so no macro is emitted")
                continue
            settled_gap = stages[-1]["gap_to_ue"]
            print(f"% {where}: the settled state is the trace's own last stage, where the loop stopped "
                  f"by its own test at {stages[-1]['iterations']} iterations; macros prefixed {prefix}")
        else:
            same_flow = record.get("settled_flow_sha256") == settled.get("practical_flow_sha256")
            same_fixed = abs(record["fixed_gap_to_ue"] - settled["fixed_gap_to_ue"]) <= (
                1e-6 * settled["fixed_gap_to_ue"])
            print(f"% {where}: settled flow digest {record.get('settled_flow_sha256')} against the "
                  f"scale row's {settled.get('practical_flow_sha256')}: "
                  f"{'same' if same_flow else 'DIFFERENT'}. fixed gap {record['fixed_gap_to_ue']:.6e} "
                  f"against {settled['fixed_gap_to_ue']:.6e}: {'same' if same_fixed else 'DIFFERENT'}")
            if not (same_flow and same_fixed):
                continue
            settled_gap = settled["practical_gap_to_ue"]

        fixed_gap = record["fixed_gap_to_ue"]
        below = next((stage for stage in stages
                      if stage["gap_to_ue"] < fixed_gap * (1.0 - TRACE_BELOW_MARGIN)), None)
        near = next((index for index, stage in enumerate(stages)
                     if abs(stage["gap_to_ue"] - settled_gap) <= TRACE_NEAR * settled_gap), None)
        in_main_text = any(stage["iterations"] <= TRACE_MAIN_TEXT_ITERATIONS
                           and stage["gap_to_ue"] <= TRACE_MAIN_TEXT_FACTOR * settled_gap
                           for stage in stages)
        print(f"% {where}: a stage up to {TRACE_MAIN_TEXT_ITERATIONS} iterations within a factor of "
              f"{TRACE_MAIN_TEXT_FACTOR:g} of the settled gap: {'yes' if in_main_text else 'NO'}")

        def put(key, value):
            macro(f"TRACE{prefix}{key}", value)
        if not prefix:
            macro("NTRACESTAGES", len(stages))
            macro("TRACELASTITER", _grouped(stages[-1]["iterations"]))
        put("FIXEDSEC", _bare(record["fixed_seconds"], 1))
        if prefix:
            put("FIXEDGAP", _bare(100 * fixed_gap, 2))
            put("SETTLEDITER", _grouped(stages[-1]["iterations"]))
            put("SETTLEDSEC", _bare(stages[-1]["seconds"], 1))
            put("SETTLEDGAP", _bare(100 * settled_gap, 2))
        if below is not None:
            put("BELOWITER", _grouped(below["iterations"]))
            put("BELOWSEC", _bare(below["seconds"], 1))
            put("BELOWGAP", _bare(100 * below["gap_to_ue"], 2))
        if near is not None:
            later = [stage["gap_to_ue"] for stage in stages[near:]]
            put("NEARITER", _grouped(stages[near]["iterations"]))
            put("NEARSEC", _bare(stages[near]["seconds"], 1))
            put("NEARGAP", _bare(100 * stages[near]["gap_to_ue"], 2))
            put("LATERLO", _bare(100 * min(later), 2))
            put("LATERHI", _bare(100 * max(later), 2))


def _verdict(record) -> str:
    """One exact-route cell: S strict, R[n] relaxed over n contested pairs, U unresolved within the
    budget, N run to the end without a certificate, with the time of the round that returned it."""
    if record.get("unresolved"):
        return "U"
    if not record.get("certified"):
        return "N"
    seconds = record.get("seconds")
    when = "" if seconds is None else (f", {seconds / 3600:.1f}\\,h" if seconds >= 3600
                                       else f", {seconds:.0f}\\,s" if seconds >= 10
                                       else f", {seconds:.1f}\\,s")
    if record.get("kind") == "strict":
        return "S" + when
    return f"R[{record.get('n_contested')}]" + when


def exact_cells():
    """The exact route on every cell of the grid: its verdict, the contested pairs a relaxed
    certificate resolved, and the time of the job round that returned the row.

    An unresolved cell is named in a note with the stage it reached, which the row records.
    """
    cells = latest_tau(load("certificate_tau"))
    print(row(["network"] + _tau_columns()))
    print(RULE)
    stages = []
    for network in CERTIFICATE_TIER:
        texts = []
        for tau in TAU_GRID:
            record = cells.get((network, float(tau)))
            texts.append("n.r." if record is None else _verdict(record))
            if record is not None and record.get("unresolved"):
                stages.append(f"{display(network)} tau={tau:g}: {record.get('stopped_on')}")
        print(row([display(network)] + texts))
    for stage in stages:
        print(f"% unresolved: {stage}")


def pathset():
    """The path-based arm against its route-set size at one sharpness: the declared k beside the two
    of the sensitivity exhibit, with its distances to both arbiters and the practical route's beside it."""
    rows = [record for record in load("consistency") + load("sensitivity")
            if record.get("pathbased_k") is not None and record.get("tau") is not None]
    picked = {}
    for record in rows:
        picked[(record["network"], float(record["tau"]), int(record["pathbased_k"]))] = record
    cases = sorted({(network, tau) for (network, tau, k) in picked
                    if any(other != PATHBASED_K for (n, t, other) in picked if (n, t) == (network, tau))})
    print(row(["network", r"$\tau$", "$k$", "paths", "generation (s)", "solve (s)",
               "path-based to UE", "path-based to full graph", "practical to UE"]))
    print(RULE)
    for network, tau in cases:
        for (n, t, k), record in sorted(picked.items()):
            if (n, t) != (network, tau):
                continue
            to_full = record.get("pathbased_vs_full_cost_rel")
            print(row([display(network), f"{tau:g}", str(k), str(record.get("pathbased_n_paths")),
                       num(record.get("pathbased_generation_seconds"), 1),
                       num(record.get("pathbased_seconds"), 1)
                       + (STOPPED_SHORT if stopped_short(record, "pathbased") else ""),
                       _cell(record.get("pathbased_vs_ue_cost_rel")),
                       _cell(to_full) if record.get("full_status") == "converged" else "n.d.",
                       _cell(record.get("practical_vs_ue_cost_rel"))]))


TABLES = dict(corpus=corpus, solved=solved, edsp=edsp, rho=rho, rho_examples=rho_examples,
              comparison=comparison, accuracy=accuracy, witness=witness, ties_a=ties_a, ties_b=ties_b,
              timing=timing,
              certification=certification, walk=walk, face=face, uniqueness=uniqueness,
              screen=screen_table, dichotomy=dichotomy, anchor=anchor, timing_arms=timing_arms,
              gap_certificate=gap_certificate, rates=rates, regimes=regime_table,
              inventory=inventory_table, headlines=headlines, tier=tier_table,
              witness_margins=witness_margins, scale=scale_table, berlin=berlin_ties,
              exact_cells=exact_cells, pathset=pathset, trace=trace_table, cost=cost_table,
              regimes_main=regimes_main)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help=f"subset of {', '.join(TABLES)}")
    parser.add_argument("--root", type=Path, default=None,
                        help="read the sinks from this directory instead of results/reproduce "
                             "(for checking a table against a scratch run)")
    args = parser.parse_args(argv)
    if args.root is not None:
        global RESULTS
        RESULTS = args.root
    chosen = args.names or list(TABLES)
    unknown = [name for name in chosen if name not in TABLES]
    if unknown:
        raise SystemExit(f"unknown table(s): {', '.join(unknown)}; known: {', '.join(TABLES)}")
    for name in chosen:
        print(f"\n{name}\n{'=' * 100}")
        TABLES[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
