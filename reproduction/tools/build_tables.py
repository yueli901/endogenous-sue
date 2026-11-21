"""Build the paper's table bodies and generated macros from the stored results.

Every number the paper states about the experiments is produced here, so that no value is typed by hand,
and the validator compares the macros with the paper's source.

Run with no arguments to print every table and macro. Pass names to print a subset.
"""
from __future__ import annotations

import argparse
import functools
import statistics
import sys
from pathlib import Path

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "tools"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from style import ARM_NAME, display, num, sci

from endogenous_sue.config import (
    BUDGET_MULTIPLES,
    CERTIFICATE_TIER,
    DISPERSIONS,
    MARGIN_REVISION,
    PATHBASED_K,
    PLATEAU_RATIO,
    SCALE_CELLS,
    SCREEN_NETWORKS,
    SCREEN_TAU_GRID,
    TAU_DEFAULT,
    TAU_GRID,
    WITNESS_DIGITS,
)
from reproduction.exhibits.records import (
    STOPPED_SHORT_STATUSES,
    at_reference,
    load_records,
    stopped_short,
    trace_stages,
    traced_rows,
)

RESULTS = REPO_ROOT / "results" / "reproduce"

#: Emitted between groups of rows. The splicer keeps these, so a table typeset with an internal rule
#: keeps it when its body is regenerated.
RULE = r"\midrule"


def load(name: str) -> list[dict]:
    """Records for one exhibit, across its shards."""
    return load_records(name, RESULTS)


def latest(records):
    """One record per cell, the last written winning, so a re-run supersedes rather than duplicates."""
    cells = {}
    for record in records:
        if "network" in record and "mu" in record:
            cells[(record["network"], float(record["mu"]))] = record
    return cells


def row(cells) -> str:
    return " & ".join(cells) + r" \\"


def macro(name: str, value) -> None:
    print(f"\\newcommand{{\\{name}}}{{{value}}}")


# ---------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------

def certified_witness() -> dict:
    """The summary rows of the certified witness, keyed by dispersion, the last written winning."""
    return {float(record["mu"]): record for record in load("witness_certified") if "n_candidates" in record}


def witness():
    """Independent exhaustive checks of the five-node strict non-existence witness.

    The last two columns are the certified enumeration's: the candidates whose verdict its error bound
    proves, of all the candidates, and the largest bound on a gap over them. They read n.r. at a
    dispersion it has not run.
    """
    summaries = sorted((record for record in load("witness") if "n_orderings" in record),
                       key=lambda record: float(record["mu"]))
    certified = certified_witness()
    for record in summaries:
        proved = certified.get(float(record["mu"]))
        if proved is None:
            decided, bound = "n.r.", "n.r."
        else:
            decided = f"{proved['n_rejected'] + proved['n_reproducing']} of {proved['n_candidates']}"
            bound = sci(proved["largest_gap_bound"], 0) if proved["largest_gap_bound"] else "$0$"
        print(row([f"{float(record['mu']):g}", f"{record['n_orderings']}",
                   f"{record['n_serving_all_demand']}", f"{record['n_subsets']}",
                   f"{record['n_fixed_points']}", decided, bound]))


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
# The sharpness-keyed exhibits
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

    Beside it, the sharpness at which the global screen over every link passes, and the blocked-transit
    sensitivity where it differs from the data's own rule.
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
    """Each model's distance to one reference, by sharpness. The models of the consistency task, and
    path-based logit by column generation from its own exhibit, whose rows carry the
    same fields under the prefix ``cg`` with the reference solved from its own flow."""
    cells = latest_tau(load("consistency"))
    generated = latest_tau(load("pathbased_cg"))
    print(row(["network", "model"] + _tau_columns()))
    print(RULE)
    marked = {AT_REFERENCE: {}, STOPPED_SHORT: {}, REFERENCE_SHORT: {}}
    for network in CERTIFICATE_TIER:
        for arm, name in ARMS + (("cg", ARM_NAME["cg"]),):
            source = generated if arm == "cg" else cells
            values = []
            for tau in TAU_GRID:
                record = source.get((network, float(tau))) or {}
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

    The theory predicts a fall for the endogenous support (exponential consistency) and a floor for the
    fixed one (the exclusion error of the free-flow support). A cell reads n.d. where the full graph is
    ill posed at that sharpness.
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

    Defined at every cell. The endogenous support's distance falls with the sharpness, the fixed
    support's does not where the deterministic flow uses a link it excludes.
    """
    _distance_table("ue", "distance to the deterministic equilibrium, relative l2 in cost")


def _generated_time(record) -> str:
    """Column generation's time on one cell, marked where the arm stopped at its round limit."""
    if record is None or record.get("cg_seconds") is None:
        return "n.r."
    text = num(record["cg_seconds"], 1)
    return text + STOPPED_SHORT if record.get("cg_status") in STOPPED_SHORT_STATUSES else text


def timing_arms():
    """Wall time of every arm at the default sharpness, and the practical route's worst over the grid.

    The arms of the consistency task ran in one task on one node with the same core count, and the
    free-flow support and column generation each in a task of the same size: the free-flow support in
    the budget trace, which times it after the kernels are compiled, and column generation in its own
    exhibit. The exact route's time is the certificate sweep's, by ``exact_time``. A cell that ran out
    its budget without a verdict prints unres., because n.r. would say it was never run.
    """
    cells = latest_tau(load("consistency"))
    certificates = latest_tau(load("certificate_tau"))
    timings = latest_tau(load("exact_timing"))
    traces = latest_tau(load("budget_trace"))
    generated = latest_tau(load("pathbased_cg"))
    print(row(["network", f"{ARM_NAME['fixed']} (s)", "ours, practical route (s)", "ours, exact route (s)",
               "path set (s)", f"{ARM_NAME['pathbased']} (s)", f"{ARM_NAME['cg']} (s)",
               f"{ARM_NAME['full']} (s)", r"ours, practical route, worst over $\tau$ (s)"]))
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
        certificate = certificates.get((network, float(TAU_DEFAULT)))
        exact_seconds = (exact_time(certificate, timings)
                         if certificate is not None and certificate.get("certified") else None)
        if exact_seconds is not None:
            exact = num(exact_seconds, 1)
        elif (certificate or {}).get("unresolved"):
            exact = "unres."
        else:
            exact = "n.r."
        fixed_seconds = free_flow_time(network, TAU_DEFAULT, traces)
        print(row([display(network), num(fixed_seconds, 1) if fixed_seconds is not None else "n.r.",
                   num(record.get("practical_seconds"), 1), exact,
                   num(record.get("pathbased_generation_seconds"), 1)
                   if record.get("pathbased_generation_seconds") is not None else "n.r.",
                   timed(record, "pathbased", ARM_NAME["pathbased"], "n.r."),
                   _generated_time(generated.get((network, float(TAU_DEFAULT)))),
                   timed(record, "full", ARM_NAME["full"], "n.d."), num(worst, 1)]))
    _marked_notes(marked)


def gap_certificate():
    """The slope-free certificate in use, on each network at the smallest grid sharpness at which the
    full graph is solved there.

    For the fixed and the practical arm: the entropy gap E, the bound of the certificate against the
    full-graph model, and the product gap measured after solving the full graph. The last column is the
    bound's looseness. The printed sharpness is chosen by where the full graph is solved, and the counts
    cover every cell.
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
#: the point reports the solve's resolution and not the model's distance.
RATE_RESOLUTION = 10.0

#: Points a rate is fitted on at the least.
RATE_POINTS = 3


def _margin(record, field="excess_margin"):
    """The exclusion margin a row records, or nothing where the row does not carry the current stamp
    (``config.MARGIN_REVISION``)."""
    return record.get(field) if record.get("margin_revision") == MARGIN_REVISION else None


def _resolved(record) -> bool:
    """Whether the practical route's distance to the full-graph equilibrium is one the solve resolves."""
    distance, residual = record.get("practical_vs_full_cost_rel"), record.get("full_final_gap")
    return bool(distance) and residual is not None and distance >= RATE_RESOLUTION * residual


def rates():
    """The fitted decay rate of the practical route's distance to the full graph against the excess
    margin, per network, over the cells where the full graph is solved and the distance is resolved.

    Exponential consistency gives ln d <= const - (mu - nu0) Delta_ex, so the slope of ln d against mu is at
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
        unstamped = sum(margin is None for margin in margins)
        if unstamped:
            notes.append(f"% {display(network)}: the margin of {unstamped} of {len(rows)} fitted cell(s) "
                         f"is not recorded under {MARGIN_REVISION}, so no margin is printed")
        smallest = None if unstamped else min(margins)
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
    """The decay rate: minus the slope of ln(distance) against mu, which exponential consistency bounds."""
    import numpy as np

    pairs = [(mu, value) for mu, value in zip(mus, distances) if value and value > 0.0]
    if len(pairs) < 3:
        return float("nan")
    x = np.array([mu for mu, _ in pairs])
    y = np.log(np.array([value for _, value in pairs]))
    slope, _ = np.polyfit(x, y, 1)
    return float(-slope)


def _gap_floor(network: str, restricted: dict) -> str:
    """The relative gap of the user equilibrium restricted to the free-flow support, as a table cell
    (the proposition on the relative gap): the free-flow support's own relative gap tends to it as the
    sensitivity grows, and it is positive exactly when no user-equilibrium flow is feasible on that
    support, the hypothesis of the theorem on the exclusion error. ``n.r.`` where the restricted solve
    has no converged row."""
    record = restricted.get((network, float(TAU_GRID[-1])))
    if (record is None or not record.get("restricted_converged")
            or record.get("restricted_gap_to_ue") is None):
        return "n.r."
    return f"{100 * record['restricted_gap_to_ue']:.2f}\\%"


def regime_table():
    """Where each network sits in the phase picture.

    The deterministic equilibrium's isolation margin (zero is a tie at the deterministic limit), the
    tied pairs behind a zero margin and how many of them are persistent (the split the tied-limit
    theorem is stated with), the share of the deterministic flow on pairs the free-flow support
    excludes, in one split of that flow by destination, the floor of the free-flow support's relative
    gap (``_gap_floor``, positive exactly when the hypothesis of the exclusion-error theorem holds), the
    sharpness values of the grid at which a strict equilibrium was certified, with the ties its cost
    carries at the first of them, the smallest sharpness with a strict tie-free certificate, and the
    smallest at which the full graph is well posed at free flow.

    A row without a field prints ``n.r.`` in its column.

    A threshold is a statement about the cells that carry a certified verdict. Where every cell of a
    network's grid carries one and none is strict, the entry says the regime starts beyond the grid.
    Where some cell carries none (unread, not certified, or stopped on its budget), an empty column
    prints ``n.r.`` and a filled one is starred, because the cell without a verdict could be strict.
    """
    cells = latest_tau(load("regimes"))
    restricted = latest_tau(load("restricted_ue"))
    beyond = f"$>{max(TAU_GRID):g}$"
    star = r"\textsuperscript{*}"
    print(row(["network", r"$\Delta_{\mathrm{iso}}(c^{\mathrm{UE}})$",
               r"tied pairs at $c^{\mathrm{UE}}$", "of which persistent",
               r"$\Delta_{\mathrm{ex}}(c^{\mathrm{UE}})$", "UE flow excluded by free-flow support",
               "gap floor of free-flow support",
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
                   _gap_floor(network, restricted),
                   strict_text, *counts, tie_free_text,
                   f"{record['full_graph_threshold']:g}" if record.get("full_graph_threshold")
                   else "none", sci(record.get("ue_relative_gap"), 1)]))
    for network, taus in without_verdict.items():
        print(f"% {network}: no certified verdict at tau = {', '.join(f'{tau:g}' for tau in taus)}")
    # Chicago-Sketch's exclusion margin at the user-equilibrium cost, which Section S6 states, positive
    # under the declared reading of its zones (config.DEDICATED_CENTROID_NETWORKS).
    chicago = next((record for (name, _), record in cells.items() if name == "Chicago-Sketch"), None)
    if chicago is not None and _margin(chicago, "ue_excess_margin") is not None:
        macro("EXCLMARGINCHI", _bare(_margin(chicago, "ue_excess_margin"), 3))
    # The hypothesis of the exclusion-error theorem, network by network: user-equilibrium flow on pairs
    # the free-flow support excludes. A row without the field is not counted as a network without it.
    measured = [(share, pairs) for share, pairs in excluded if share is not None and pairs is not None]
    if measured:
        macro("NEXCLNETS", sum(1 for _, pairs in measured if pairs > 0))
        macro("NEXCLMEASURED", len(measured))
        macro("EXCLSHAREMIN", _bare(100 * min(share for share, _ in measured)))
        macro("EXCLSHAREMAX", _bare(100 * max(share for share, _ in measured)))
    if cells and all("strict_certified_taus" in record for record in cells.values()):
    # Emitted only from rows that carry the field.
        macro("NSTRICTNETS", len({name for (name, _), record in cells.items()
                                  if record["strict_certified_taus"]}))


def regimes_main():
    """The main text's regime table: eight of the twelve columns of `regime_table`.

    What the two regime theorems are stated with, and what the grid shows of them. At the user
    equilibrium cost: the isolation margin, the tied pairs behind a zero margin, how many of them are
    persistent, the share of the flow on pairs the free-flow support excludes in one split by
    destination, and the floor of the free-flow support's relative gap (``_gap_floor``). On the grid: the
    smallest value from which every cell to the sharp end carries a certified strict equilibrium, with
    the ties its cost carries there and how many are persistent. The excess margin, the tie-free
    threshold, the full-graph threshold and the gap of the deterministic solve stay in the full table.

    The strict column is a threshold and not a list, which it can be because the strict verdicts of
    every network reach the sharp end without a break. Where the sharpest cell is not strict the entry
    says the regime starts beyond the grid, and a star marks a value below which some cell carries
    no certified verdict. No macro is emitted here: `regime_table` emits them once.
    """
    cells = latest_tau(load("regimes"))
    restricted = latest_tau(load("restricted_ue"))
    grid = sorted(float(tau) for tau in TAU_GRID)
    beyond = f"$>{max(grid):g}$"
    star = r"\textsuperscript{*}"
    print(row(["network", r"$\Delta_{\mathrm{iso}}(c^{\mathrm{UE}})$", "tied pairs", "persistent",
               "UE flow excluded", "gap floor", r"strict from $\tau$", "tied pairs", "persistent"]))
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
                   _gap_floor(network, restricted), strict_text, *counts]))


def inventory_table():
    """The tie inventory of every deposited certified flow, computed from the flow."""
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
    """The benchmark networks: sizes and the scale that resolves sharpness to dispersion.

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
    # The same two counts with the exact route's certified flow wherever the record holds one. The
    # practical route's flow is a candidate, and on a relaxed cell it differs from the certified
    # mixture, so the counts are also stated on the certified flows, with the number of cells on which a
    # certified flow was available.
    def certified(record, reference):
        value = record.get(f"exact_vs_{reference}_cost_rel")
        if record.get("exact_available") and value is not None:
            return value, True
        return record.get(f"practical_vs_{reference}_cost_rel"), False

    for reference, rows_, fixed_key, name in (("ue", both, "fixed_vs_ue_cost_rel", "UE"),
                                              ("full", defined, "fixed_vs_full_cost_rel", "FG")):
        pairs = [(certified(record, reference), record[fixed_key]) for record in rows_]
        macro(f"N{name}CERTCELLS", len(pairs))
        macro(f"N{name}CERTFLOWS", sum(1 for (_, used), _fixed in pairs if used))
        macro(f"N{name}CERTCLOSER", sum(1 for (value, _), fixed in pairs
                                        if value is not None and value < fixed))
        # The certified equilibrium alone, over the cells where the exact route certifies one.
        exact = [(record[f"exact_vs_{reference}_cost_rel"], record[fixed_key]) for record in rows_
                 if record.get("exact_available")
                 and record.get(f"exact_vs_{reference}_cost_rel") is not None]
        macro(f"N{name}EXACTCELLS", len(exact))
        macro(f"N{name}EXACTCLOSER", sum(1 for value, fixed in exact if value < fixed))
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
    # The local-slope test of the practical route's own flow (the exactness theorem), and what it costs. The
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
    # The conservation diagnostic of Section S6.9 over every certified cell: the
    # largest absolute node imbalance, in the units of the demand, and the largest l1 imbalance as a
    # share of the total demand. A certified row without the fields leaves both unstated, since a
    # largest value over some of the cells is not the value over all of them.
    certified = [record for record in certificates.values() if record.get("certified")]
    held = [record for record in certified if record.get("conservation_max") is not None
            and record.get("conservation_relative") is not None]
    if certified and len(held) == len(certified):
        macro("CONSMAXHI", sci(max(record["conservation_max"] for record in held), 1).strip("$"))
        macro("CONSRELHI", sci(max(record["conservation_relative"] for record in held), 1).strip("$"))
    elif certified:
        print(f"% conservation: {len(certified) - len(held)} certified row(s) without the diagnostic, "
              "so neither largest value is emitted")
    # The time of the round that returned the certificate.
    timings = latest_tau(load("exact_timing"))
    strict = [(record, exact_time(record, timings)) for record in certificates.values()
              if record.get("kind") == "strict" and record.get("certified")]
    strict = [(record, seconds) for record, seconds in strict if seconds is not None]
    if strict:
        macro("EXACTSTRICTSECMAX", _bare(max(seconds for _, seconds in strict), 1))
    small = [seconds for record, seconds in strict if record["network"] != "Chicago-Sketch"]
    large = [seconds for record, seconds in strict if record["network"] == "Chicago-Sketch"]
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
        proved = certified_witness().get(value)
        if proved is not None and proved["n_rejected"] == proved["n_candidates"]:
            # Every candidate rejected with a certificate: the margin is the certified one, a lower end.
            macro(name, _bare(proved["smallest_certified_margin"], 3))
            continue
        if proved is not None:
            print(f"% witness mu={value:g}: {proved['n_rejected']} of {proved['n_candidates']} candidates "
                  f"rejected with a certificate, so the margin is the double-precision one")
        macro(name, _bare(record["smallest_violation_margin"], 3))
    # The certified enumeration at the dispersions where no candidate reproduces itself. Its digits are
    # a declaration.
    macro("WITNESSDIGITS", WITNESS_DIGITS)
    proved = [certified_witness().get(value) for value in (0.5, 1.0, 2.0)]
    if all(record is not None for record in proved):
        macro("WITNESSCANDIDATES", proved[0]["n_candidates"])
        macro("NWITNESSCERTIFIED", sum(record["n_rejected"] for record in proved))
        macro("NWITNESSCHECKED", sum(record["n_candidates"] for record in proved))
        bound = max(record["largest_gap_bound"] for record in proved)
        macro("WITNESSBOUNDHI", sci(bound, 0).strip("$") if bound else "0")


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

#: A stage is near the settled gap when it is within this fraction of it.
TRACE_NEAR = 0.2

#: The two states of the endogenous support a trace table holds, in the words of the figure's legend.
TRACE_STOPPED = "endogenous support (ours), loop stopped at this count"
TRACE_RETURNED = "endogenous support (ours), loop run to its own stop test"

#: The macro prefix of a traced cell other than the scale cell. Such a cell has no scale row: its
#: settled state is the trace's own last stage, where the loop stopped by its own test. The scale cell
#: keeps the unprefixed names and is read against the scale row.
TRACE_MACRO_PREFIX = {"Chicago-Sketch": "CHI"}

#: The columns of a trace table. The last is left out for a cell whose distances were not recorded.
TRACE_COLUMNS = ["iterations", "loop (s)", "solve (s)", "to this flow (s)", "relative gap to UE (\\%)",
                 "total cost over UE (\\%)", "flow distance to the returned flow"]

#: The supplement's trace tables, one per traced cell: the scale cell's under
#: ``trace`` and each other traced cell's under its macro prefix.
TRACE_TABLES = {"trace": SCALE_CELLS[0][0],
                **{f"trace_{prefix.lower()}": name for name, prefix in TRACE_MACRO_PREFIX.items()}}


def _grouped(count) -> str:
    """A whole number with the thousands separator the text prints."""
    return f"{int(count):,}".replace(",", "{,}")


def _wall(seconds) -> str:
    """A wall time for a table cell: two significant figures below a second, one decimal below a
    hundred seconds, whole seconds above. A warm free-flow solve takes a few hundredths of a second, which
    one decimal would print as zero."""
    if seconds is None:
        return "n.r."
    if seconds < 1.0:
        return f"${seconds:#.2g}$" if seconds >= 1e-3 else ("$0$" if seconds == 0 else sci(seconds, 1))
    return f"${seconds:.1f}$" if seconds < 100.0 else f"${_grouped(round(seconds))}$"


def trace_table(network=None):
    """The trace of a traced cell: the support the loop holds at each declared count, against the anchor.

    One row for the fixed support, one per stage, and one for the flow the practical route returns,
    which is the scale exhibit's row and is read from its sink. The seconds of a stage are the loop's
    from its first iteration plus that stage's own fixed-support solve, the time of a run whose loop is
    stopped at that count. The macros name the first stage below the fixed support's gap, the first
    within a fifth of the settled gap, and the range of the gap from there to the last stage.

    With ``network``, the cells of that network alone, so that each traced cell is a table of its own.
    Without it, every traced cell. Each cell's body opens with its own header. A cell whose stages carry
    no distance to the returned flow prints no distance column, and the network is named on a line of its
    own only where more than one cell is printed.

    Each of the three states is named once, on a line across the table, with its rows under it.

    The settled flow's digest in the trace row is held against the one in the scale row, and the fixed
    support's gap against the scale row's. A mismatch is printed and no macro is emitted for the cell:
    the two rows would then describe different instances.
    """
    traces = traced_rows(load("scale_trace"), load("budget_trace"))
    scales = latest_tau(load("scale"))
    cells = sorted((cell, record) for cell, record in traces.items()
                   if network is None or cell[0] == network)
    for cell, record in cells:
        stages = trace_stages(record)
        settled = scales.get(cell)
        if settled is not None and settled.get("unresolved"):
            settled = None
        distance = any(stage.get("vs_settled_flow_rel") is not None for stage in stages)
        columns = TRACE_COLUMNS if distance else TRACE_COLUMNS[:-1]

        def state(name: str, width: int = len(columns)) -> str:
            return f"\\multicolumn{{{width}}}{{l}}{{{name}}} \\\\"

        def line(values: list, far: str, distance: bool = distance) -> str:
            return row(values + [far] if distance else values)
        print(row(columns))
        print(RULE)
        if len(cells) > 1:
            print(state(f"{display(cell[0])} at $\\tau={cell[1]:g}$"))
        # No iteration count for the fixed support: the column counts iterations of support
        # identification, and that model has none.
        print(state(ARM_NAME["fixed"]))
        print(line(["", "", "", _wall(record.get("fixed_seconds")), num(100 * record["fixed_gap_to_ue"]),
                    num(100 * record["fixed_total_cost_over_ue"])], ""))
        named = None
        for stage in stages:
            name = TRACE_STOPPED if stage["stop"] == "iteration limit" else TRACE_RETURNED
            if name != named:
                print(RULE)
                print(state(name))
                named = name
            marks = "" if stage["polish_converged"] and stage["conserves"] else STOPPED_SHORT
            print(line([_grouped(stage["iterations"]) + marks, _wall(stage["loop_seconds"]),
                        _wall(stage["polish_seconds"]), _wall(stage["seconds"]),
                        num(100 * stage["gap_to_ue"]), num(100 * stage["total_cost_over_ue"])],
                       _cell(stage.get("vs_settled_flow_rel"), missing="n.r.")))
        if settled is not None and not record.get("loop_stopped_by_its_own_test"):
            # Where the trace itself ran to the loop's own stop, its last stage is this row already.
            print(RULE)
            print(state(TRACE_RETURNED))
            print(line([_grouped(settled["practical_iterations"]), "", "",
                        _wall(settled["practical_seconds"]), num(100 * settled["practical_gap_to_ue"]),
                        num(100 * settled["practical_total_cost_over_ue"])], "$0$"))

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

        def put(key, value, prefix=prefix):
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


def exact_time(record, timings):
    """The exact route's time on a cell, timed after the kernels are compiled.

    Where the timing run holds the cell with the same verdict, its time, else the tau-keyed sweep's own.
    Either is the time of the round that returned the verdict. The sweep's own time is used above ten
    minutes, where the compilation is under two thousandths of it, and on Chicago-Sketch, whose sweep
    compiles first. A timing row whose verdict differs is not used.
    """
    if record is None:
        return None
    timed = timings.get((record["network"], float(record["tau"])))
    if (timed is not None and timed.get("kernels_warmed") and timed.get("seconds") is not None
            and timed.get("certified") == record.get("certified")
            and timed.get("kind") == record.get("kind")):
        return timed["seconds"]
    return record.get("seconds")


def free_flow_time(network, tau, traces):
    """The free-flow support's solve time on a cell, after the kernels are compiled.

    The budget trace is the exhibit that times it so, and its rows say whether they did. ``None`` where
    it holds no such row.
    """
    record = traces.get((network, float(tau)))
    if record is None or record.get("kernels_warmed") is not True:
        return None
    return record.get("fixed_seconds")


def _verdict(record, seconds=None) -> str:
    """One exact-route cell: S strict, R[n] relaxed over n contested pairs, U unresolved within the
    budget, N run to the end without a certificate, with the time of the round that returned it
    (``exact_time``)."""
    if record.get("unresolved"):
        return "U"
    if not record.get("certified"):
        return "N"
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
    timings = latest_tau(load("exact_timing"))
    print(row(["network"] + _tau_columns()))
    print(RULE)
    stages = []
    for network in CERTIFICATE_TIER:
        texts = []
        for tau in TAU_GRID:
            record = cells.get((network, float(tau)))
            texts.append("n.r." if record is None else _verdict(record, exact_time(record, timings)))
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


# ---------------------------------------------------------------------------------------------------
# What each route returns, accuracy at a budget, column generation and the restricted equilibrium
# ---------------------------------------------------------------------------------------------------


def _span_text(values, wall: bool = True) -> str:
    """The smallest and largest of some wall times, as one table cell."""
    values = [value for value in values if value is not None]
    if not values:
        return "n.r."
    low, high = min(values), max(values)
    text = _wall if wall else (lambda v: num(v, 2))
    return text(low) if high - low < 1e-9 else f"{text(low)} to {text(high)}"


def outcome_table():
    """What each route returns on each network, and at what cost.

    One row per network: its cells, the cells on which the practical route returned a flow, those on
    which the exactness test certified that flow as an exact strict equilibrium, the exact route's
    strict and relaxed certificates, the cells without a certificate, and the wall times of the
    free-flow support, the practical route and the exact route over the network's cells. Every time is
    taken after the kernels are compiled: the free-flow support's from the budget trace, the practical
    route's from the consistency task, where it is the second solve, and the exact route's by
    ``exact_time``, the time of the round that returned its verdict. The totals are macros.
    """
    cells = latest_tau(load("consistency"))
    certificates = latest_tau(load("certificate_tau"))
    timings = latest_tau(load("exact_timing"))
    traces = latest_tau(load("budget_trace"))
    print(row(["network", "cells", "practical flow", "exactness test", "strict", "relaxed",
               "no certificate", f"{ARM_NAME['fixed']} (s)", "practical route (s)", "exact route (s)"]))
    print(RULE)
    totals = dict(cells=0, practical=0, exactness=0, strict=0, relaxed=0, uncertified=0, unresolved=0)
    for network in CERTIFICATE_TIER:
        mine = [cells[key] for key in ((network, float(tau)) for tau in TAU_GRID) if key in cells]
        verdicts = [certificates[key] for key in ((network, float(tau)) for tau in TAU_GRID)
                    if key in certificates]
        practical = [record for record in mine if record.get("practical_seconds") is not None]
        exactness = [record for record in mine if record.get("practical_exact_certified")]
        strict = [record for record in verdicts
                  if record.get("certified") and record.get("kind") == "strict"]
        relaxed = [record for record in verdicts
                   if record.get("certified") and record.get("kind") == "relaxed"]
        unresolved = [record for record in verdicts if record.get("unresolved")]
        uncertified = len(TAU_GRID) - len(strict) - len(relaxed)
        for key, value in (("cells", len(TAU_GRID)), ("practical", len(practical)),
                           ("exactness", len(exactness)), ("strict", len(strict)),
                           ("relaxed", len(relaxed)), ("uncertified", uncertified),
                           ("unresolved", len(unresolved))):
            totals[key] += value
        print(row([display(network), str(len(TAU_GRID)), str(len(practical)), str(len(exactness)),
                   str(len(strict)), str(len(relaxed)), str(uncertified),
                   _span_text([free_flow_time(network, tau, traces) for tau in TAU_GRID]),
                   _span_text([record.get("practical_seconds") for record in practical]),
                   _span_text([exact_time(record, timings) for record in strict + relaxed])]))
    for key, value in totals.items():
        macro(f"NOUTCOME{key.upper()}", value)
    if totals["uncertified"] != totals["unresolved"]:
        print(f"% {totals['uncertified'] - totals['unresolved']} cell(s) carry a verdict that is not a "
              f"certificate, not a lack of one within the budget")


def budget_answer(record: dict, multiple: float):
    """The budget rule on one row of the budget trace: the distance to the deterministic equilibrium
    of the flow in hand at ``multiple`` times the free-flow solve time, and the stage that gave it.

    The flow in hand is the last stage whose loop time plus its own polish time fits the budget. Before
    any stage fits, it is the free-flow support's equilibrium, the stage index is ``None``, and the
    distance is the free-flow support's.
    """
    budget = multiple * float(record["fixed_seconds"])
    stages = trace_stages(record)
    fitting = [index for index, stage in enumerate(stages)
               if stage["loop_seconds"] + stage["polish_seconds"] <= budget]
    if not fitting:
        return record.get("fixed_vs_ue_cost_rel"), None
    last = fitting[-1]
    return stages[last].get("vs_ue_cost_rel"), last


def plateau_answer(record: dict, ratio: float = PLATEAU_RATIO) -> dict:
    """The plateau rule on one row of the budget trace.

    After each stage the relative gap of its flow is read, which needs no deterministic equilibrium.
    The rule stops at the first stage whose gap is more than ``ratio`` of the previous stage's, or at
    the last stage when none is, and keeps the stage of smallest gap among those solved. Its time is the
    loop time to the stop plus every polish up to it, since the rule needs each of those gaps.
    """
    stages = trace_stages(record)
    stop = len(stages) - 1
    for index in range(1, len(stages)):
        if stages[index]["gap_to_ue"] > ratio * stages[index - 1]["gap_to_ue"]:
            stop = index
            break
    kept = min(range(stop + 1), key=lambda index: stages[index]["gap_to_ue"])
    seconds = stages[stop]["loop_seconds"] + sum(stage["polish_seconds"] for stage in stages[:stop + 1])
    return dict(stop=stop, kept=kept, seconds=seconds, iterations=stages[stop]["iterations"],
                distance=stages[kept].get("vs_ue_cost_rel"), gap=stages[kept]["gap_to_ue"],
                route_distance=stages[-1].get("vs_ue_cost_rel"),
                route_is_last=bool(record.get("loop_stopped_by_its_own_test")))


def budget_table():
    """Accuracy at a budget, network by network.

    For each network, on how many of its cells the flow in hand at each budget multiple is closer to
    the deterministic equilibrium than the free-flow support's equilibrium, and the plateau rule's
    count of the same, its median time as a multiple of the free-flow solve time, and its largest
    distance as a multiple of the practical route's. The macros carry the counts over the design, over
    the sharp cells and over the soft cells, with their denominators.
    """
    # A budget is a multiple of the free-flow solve's time, so a row whose free-flow solve carried the
    # compilation of the kernels is not read.
    every = latest_tau(load("budget_trace"))
    rows_ = {key: record for key, record in every.items() if record.get("kernels_warmed") is True}
    if len(rows_) < len(every):
        print(f"% {len(every) - len(rows_)} cell(s) whose latest row timed the free-flow solve before the "
              f"kernels were compiled, not read")
    print(row(["network"] + [f"{m:g} times" for m in BUDGET_MULTIPLES]
              + ["plateau rule", "plateau time", "plateau distance"]))
    print(RULE)
    closer = {m: 0 for m in BUDGET_MULTIPLES}
    sharp_cells = sharp_two = plateau_closer = plateau_within_ten = plateau_near = counted = 0
    time_ratios = []
    # The distance at twice the free-flow time over the free-flow support's, on the sharp cells
    # (tau >= 20) and on the soft cells (tau <= 5).
    shares = {"SHARP": [], "LOW": []}
    for network in CERTIFICATE_TIER:
        mine = [rows_[key] for key in ((network, float(tau)) for tau in TAU_GRID) if key in rows_]
        if not mine:
            continue
        cells_ = []
        for m in BUDGET_MULTIPLES:
            count = 0
            for record in mine:
                value, _ = budget_answer(record, m)
                if value is not None and value < record["fixed_vs_ue_cost_rel"]:
                    count += 1
                    closer[m] += 1
                    if m == 2.0 and float(record["tau"]) >= 20.0:
                        sharp_two += 1
                if m == 2.0 and value is not None and record["fixed_vs_ue_cost_rel"]:
                    group = ("SHARP" if float(record["tau"]) >= 20.0
                             else "LOW" if float(record["tau"]) <= 5.0 else None)
                    if group:
                        shares[group].append(value / record["fixed_vs_ue_cost_rel"])
            cells_.append(f"{count} of {len(mine)}")
        ratios, worst, wins = [], [], 0
        for record in mine:
            if float(record["tau"]) >= 20.0:
                sharp_cells += 1
            answer = plateau_answer(record)
            ratio_t = answer["seconds"] / float(record["fixed_seconds"])
            ratios.append(ratio_t)
            time_ratios.append(ratio_t)
            counted += 1
            if answer["distance"] is not None and answer["distance"] < record["fixed_vs_ue_cost_rel"]:
                wins += 1
                plateau_closer += 1
            if ratio_t <= 10.0:
                plateau_within_ten += 1
            if answer["route_is_last"] and answer["route_distance"]:
                excess = answer["distance"] / answer["route_distance"]
                worst.append(excess)
                if excess <= 2.0:
                    plateau_near += 1
        print(row([display(network)] + cells_
                  + [f"{wins} of {len(mine)}", num(statistics.median(ratios), 2),
                     num(max(worst), 2) if worst else "n.r."]))
    names = {1.0: "ONE", 2.0: "TWO", 5.0: "FIVE", 10.0: "TEN"}
    macro("NBUDGETCELLS", counted)
    for m, value in closer.items():
        macro(f"NBUDGETCLOSER{names[m]}", value)
    macro("NBUDGETSHARPCELLS", sharp_cells)
    macro("NBUDGETSHARPCLOSERTWO", sharp_two)
    for group, values in shares.items():
        if values:
            macro(f"BUDGETTWO{group}MED", _bare(statistics.median(values), 2))
    macro("NPLATEAUCLOSER", plateau_closer)
    macro("NPLATEAUWITHINTEN", plateau_within_ten)
    macro("NPLATEAUNEAR", plateau_near)
    if time_ratios:
        macro("PLATEAUTIMEMED", _bare(statistics.median(time_ratios), 2))


def pathbased_cg_counts():
    """Column generation against the endogenous support.

    The endogenous support's distances are the consistency comparison's. The column-generated arm's
    are measured in its own task against a full-graph equilibrium solved there from its flow, so a cell
    enters the full-graph count when both solves reached their tolerance and neither arm stopped short.
    The counts are taken over the cells where both distances were measured, each with its denominator.
    """
    consistency = latest_tau(load("consistency"))
    generated = latest_tau(load("pathbased_cg"))
    both_full, both_ue, seconds_chi, rounds, per_pair, over_fixed = [], [], [], [], [], []
    for key, record in generated.items():
        mine = consistency.get(key) or {}
        if record.get("cg_status") in STOPPED_SHORT_STATUSES:
            continue
        rounds.append(record.get("cg_rounds") or 0)
        if record.get("cg_n_paths") and record.get("demanded_pairs"):
            per_pair.append(record["cg_n_paths"] / record["demanded_pairs"])
        if record.get("cg_vs_ue_cost_rel") is not None and mine.get("fixed_vs_ue_cost_rel") is not None:
            over_fixed.append(record["cg_vs_ue_cost_rel"] < mine["fixed_vs_ue_cost_rel"])
        if record.get("network") == "Chicago-Sketch" and record.get("cg_seconds") is not None:
            seconds_chi.append(record["cg_seconds"])
        if (record.get("full_status") == "converged" and mine.get("full_status") == "converged"
                and record.get("cg_vs_full_cost_rel") is not None
                and mine.get("practical_vs_full_cost_rel") is not None):
            both_full.append((mine["practical_vs_full_cost_rel"], record["cg_vs_full_cost_rel"]))
        if record.get("cg_vs_ue_cost_rel") is not None and mine.get("practical_vs_ue_cost_rel") is not None:
            both_ue.append((mine["practical_vs_ue_cost_rel"], record["cg_vs_ue_cost_rel"]))
    macro("NFGCGCELLS", len(both_full))
    macro("NFGCGCLOSER", sum(1 for ours, cg in both_full if ours < cg))
    macro("NFGCGBEHIND", sum(1 for ours, cg in both_full if cg < ours))
    macro("NUECGCELLS", len(both_ue))
    macro("NUECGCLOSER", sum(1 for ours, cg in both_ue if ours < cg))
    macro("NUECGBEHIND", sum(1 for ours, cg in both_ue if cg < ours))
    macro("NCGSHORT", sum(1 for record in generated.values()
                          if record.get("cg_status") in STOPPED_SHORT_STATUSES))
    if rounds:
        macro("CGROUNDSMAX", max(rounds))
    # The route sets' size, paths per demanded pair over each cell, and the arm against the free-flow
    # support, which it beats where its sets gather the routes congestion brings into use.
    if per_pair:
        macro("CGPATHSLO", _bare(min(per_pair), 2))
        macro("CGPATHSHI", _bare(max(per_pair), 2))
    macro("NUECGOVERFIXEDCELLS", len(over_fixed))
    macro("NUECGOVERFIXED", sum(over_fixed))
    if seconds_chi:
        macro("CGMINCHILO", _bare(min(seconds_chi) / 60.0, 1))
        macro("CGMINCHIHI", _bare(max(seconds_chi) / 60.0, 1))


def restricted_table():
    """The user equilibrium restricted to the free-flow support, network by network.

    Its relative gap at its own cost, against the shortest paths of the destination graphs, is positive
    exactly when no user-equilibrium flow is feasible on the free-flow support. A gap is read as
    positive when it is more than ten times the gap the restricted solve reached within the support.
    The macros count the networks of the tier on which it is.
    """
    rows_ = latest_tau(load("restricted_ue"))
    print(row(["network", "restricted solve gap", "relative gap", "total cost over the user equilibrium"]))
    print(RULE)
    positive, measured, gaps = 0, 0, []
    for network in CERTIFICATE_TIER + tuple(name for name, _ in SCALE_CELLS):
        record = rows_.get((network, float(TAU_GRID[-1])))
        if record is None:
            continue
        own, gap = record.get("restricted_relative_gap"), record.get("restricted_gap_to_ue")
        print(row([display(network), num(own, 1), num(gap, 2),
                   num(record.get("restricted_total_over_ue"), 2)]))
        if network in CERTIFICATE_TIER and own is not None and gap is not None:
            measured += 1
            gaps.append(gap)
            if record.get("restricted_converged") and gap > 10.0 * own:
                positive += 1
    macro("NRESTRICTEDNETS", measured)
    macro("NRESTRICTEDPOS", positive)
    if gaps:
        macro("RESTRICTEDGAPLO", _bare(min(gaps) * 100.0, 2))
        macro("RESTRICTEDGAPHI", _bare(max(gaps) * 100.0, 2))
    scale = [rows_.get((name, float(TAU_GRID[-1]))) for name, _ in SCALE_CELLS]
    scale = [record for record in scale if record is not None]
    if scale and scale[0].get("restricted_gap_to_ue") is not None:
        macro("SCALERESTRICTEDGAP", _bare(scale[0]["restricted_gap_to_ue"] * 100.0, 2))



TABLES = dict(witness=witness, uniqueness=uniqueness,
              screen=screen_table, dichotomy=dichotomy, anchor=anchor, timing_arms=timing_arms,
              gap_certificate=gap_certificate, rates=rates, regimes=regime_table,
              inventory=inventory_table, headlines=headlines, tier=tier_table,
              witness_margins=witness_margins, scale=scale_table, berlin=berlin_ties,
              exact_cells=exact_cells, pathset=pathset,
              regimes_main=regimes_main, outcome=outcome_table, budget=budget_table,
              pathbased_cg=pathbased_cg_counts, restricted=restricted_table)
TABLES.update({name: functools.partial(trace_table, network) for name, network in TRACE_TABLES.items()})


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
