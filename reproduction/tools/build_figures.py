"""Produce the paper's figures from the stored experiment records.

Nothing is recomputed here, so the figures and the text cannot drift apart.

Axis conventions. Iteration counts are drawn on linear axes. The set-diameter figure keeps a logarithmic
ordinate against a linear abscissa, because that is the pair of axes on which an exponential contraction is
a straight line and its rate is the slope; on a linear ordinate a decay over twelve orders of magnitude is
a vertical drop onto the axis and nothing can be read off it. The trace of the scale cell
is logarithmic on both axes: its times run from seconds to hours and its gap over two orders of
magnitude, and on a linear abscissa the whole descent would lie in the first hundredth of the axis.

Figures are written into ``results/figures/``. Pass ``--out DIR`` to write them elsewhere.

    python reproduction/tools/build_figures.py [--out DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from style import ARM_NAME, PALETTE, RC_PARAMS, display

from endogenous_sue import witness
from endogenous_sue.config import DIAMETER_NETWORKS, OSCILLATION_PANELS
from reproduction.exhibits.records import (
    at_reference,
    load_records,
    stopped_short,
    trace_stages,
    traced_rows,
)

RESULTS = REPO_ROOT / "results" / "reproduce"
FIGURES = REPO_ROOT / "results" / "figures"

plt.rcParams.update(RC_PARAMS)


def load(filename: str) -> list[dict]:
    """One exhibit's records, across its shards, so a figure sees the whole run."""
    return load_records(filename, RESULTS)


#: The sensitivity at which the model figure shows the witness's strict equilibrium, one of the three
#: at which a single support reproduces itself.
SUPPORT_MU = 5.0


def _box(ax, at, text, colour="0.25"):
    ax.text(*at, text, ha="center", va="center", fontsize=7, zorder=3,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=colour, lw=0.8))


def _flow_arrow(ax, start, end, colour="0.25", curve=0.0, style="-|>", dashed=False):
    ax.annotate("", end, start, zorder=2, arrowprops=dict(
        arrowstyle=style, color=colour, lw=0.9, shrinkA=13, shrinkB=13, linestyle="--" if dashed else "-",
        connectionstyle=f"arc3,rad={curve}"))


def _padlock(ax, x, y, size, colour):
    """A padlock, the mark of a support built once and held fixed."""
    ax.add_patch(plt.Rectangle((x - size / 2, y - size / 2), size, 0.75 * size, fc=colour, ec="none",
                               zorder=4))
    ax.add_patch(matplotlib.patches.Arc((x, y + 0.25 * size), 0.6 * size, 0.8 * size, theta1=0,
                                        theta2=180, color=colour, lw=1.1, zorder=4))


def fig1_supports():
    """The model on the five-node witness: the support built at free-flow cost, the support of the
    strict equilibrium at its own cost, and where the support sits in each model's fixed point.

    At free-flow cost the three middle nodes are equally far from the destination, so the ring between
    them is tied and the strict rule excludes it. At the equilibrium cost the exits are congested in
    the order of their capacities, the shortest-path costs separate and the ring links that lead
    towards the less congested exits become strictly efficient. The flow and its cost are the record of
    the certified enumeration.
    """
    from endogenous_sue.costs import bpr_cost
    from endogenous_sue.shortestpath import potentials
    fixed_points = [record for record in load("witness_certified")
                    if record.get("verdict") == "reproduces itself" and record.get("mu") == SUPPORT_MU]
    if not fixed_points:
        print(f"fig1_supports: no strict equilibrium of the witness at mu {SUPPORT_MU:g}; nothing drawn")
        return False
    record = fixed_points[-1]
    topology = witness.topology()
    labels = list(witness.ARC_LABELS)
    names = {name: index - 1 for index, name in witness.NODE_NAMES.items()}
    cost = bpr_cost(np.asarray(record["flow"]), witness.FFT, witness.CAPACITY, witness.B, witness.POWER)
    supports = [(set(labels[:6]), potentials(topology, witness.FFT.astype(float))[:, witness.DESTINATION]),
                (set(record["links"]), potentials(topology, cost)[:, witness.DESTINATION])]

    fig = plt.figure(figsize=(TEXT_WIDTH, 1.8))
    panels = []
    grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.95), wspace=0.08, top=0.86, bottom=0.0,
                            left=0.0, right=1.0)
    position = {"O": (0.0, 0.0), "A": (1.25, 0.95), "B": (1.75, 0.0), "C": (1.25, -0.95), "D": (3.0, 0.0)}
    radius = 0.22
    ring = [("A", "B", 0.25), ("B", "C", 0.25), ("A", "C", 0.42)]
    titles = ("(a) free-flow support", "(b) endogenous support")
    for column, ((support, potential), title) in enumerate(zip(supports, titles)):
        ax = fig.add_subplot(grid[0, column])

        def arc(u, v, curve=0.0, ax=ax, **style):
            (x0, y0), (x1, y1) = position[u], position[v]
            length = np.hypot(x1 - x0, y1 - y0)
            ux, uy = (x1 - x0) / length, (y1 - y0) / length
            ax.annotate("", (x1 - ux * radius, y1 - uy * radius), (x0 + ux * radius, y0 + uy * radius),
                        arrowprops=dict(shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={curve}", **style))

        for node in "ABC":
            arc("O", node, arrowstyle="-|>", color="0.45", lw=0.9)
            arc(node, "D", arrowstyle="-|>", color="0.45", lw=0.9)
        for u, v, curve in ring:
            if f"{u}->{v}" in support:
                arc(u, v, curve, arrowstyle="-|>", color=PALETTE[0], lw=1.5)
            elif f"{v}->{u}" in support:
                arc(v, u, -curve, arrowstyle="-|>", color=PALETTE[0], lw=1.5)
            else:
                arc(u, v, curve, arrowstyle="-", color="0.6", lw=0.8, linestyle=(0, (2, 1.5)))
        for node, (x, y) in position.items():
            ax.add_patch(plt.Circle((x, y), radius, fc="white", ec="black", zorder=3, lw=0.9))
            ax.text(x, y, node, ha="center", va="center", zorder=4, fontsize=7.5)
        for node in "ABC":
            x, y = position[node]
            if node == "B":
                ax.text(x + 0.3, y - 0.07, f"{potential[names[node]]:.2f}", ha="left", va="top",
                        fontsize=6.5, color="0.3")
                continue
            offset = 0.3 if y >= 0 else -0.3
            ax.text(x, y + offset, f"{potential[names[node]]:.2f}", ha="center",
                    va="bottom" if offset > 0 else "top", fontsize=6.5, color="0.3")
        panels.append((ax, title))
        ax.set_xlim(-0.35, 3.35)
        ax.set_ylim(-1.45, 1.45)
        ax.set_aspect("equal")
        ax.axis("off")

    ax = fig.add_subplot(grid[0, 2])
    panels.append((ax, "(c) the fixed point"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for row, (name, colour, inside) in enumerate((("free-flow support", PALETTE[1], False),
                                                    ("endogenous support", PALETTE[0], True))):
        top = 0.97 - 0.5 * row
        ax.text(0.0, top, name, fontsize=7, va="top", ha="left", color="0.2")
        cost, support, flow = (0.15, top - 0.27), (0.5, top - 0.14), (0.85, top - 0.27)
        _box(ax, cost, "cost")
        _box(ax, support, "support")
        _box(ax, flow, "flow")
        _flow_arrow(ax, flow, cost, colour=colour, curve=-0.3)
        if inside:
            _flow_arrow(ax, cost, support, colour=colour)
        else:
            _flow_arrow(ax, cost, flow, colour=colour)
            _padlock(ax, support[0] + 0.2, support[1] + 0.02, 0.05, colour)
        _flow_arrow(ax, support, flow, colour=colour)
    for ax, title in panels:
        fig.text(ax.get_position(original=True).x0, 0.99, title, va="top",
                 fontsize=plt.rcParams["axes.titlesize"])
    fig.savefig(FIGURES / "fig1_supports.pdf")
    plt.close(fig)
    print(f"fig1_supports: mu {SUPPORT_MU:g}, ring links admitted "
          + ", ".join(sorted(set(record["links"]) - supports[0][0])))
    return True


def fig2_naive_vs_damped():
    """Links changing status per iteration, under the two schemes.

    The panels are the combinations on which both schemes are doing visible work: the naive iteration
    locks at a positive plateau and the damped count starts high and decays to zero. Sioux Falls is shown
    at the lowest dispersion because at unit dispersion the naive iteration converges on it.

    Plateau values and freeze iterations are left out of the panels.
    """
    rows = load("convergence.jsonl")
    if not rows:
        print("fig2 skipped: no records")
        return False
    panels = list(OSCILLATION_PANELS)
    max_iteration = 40
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH, 2.3))
    plotted = 0
    for ax, (network, mu) in zip(axes, panels):
        highest = 0.0
        record = next((r for r in rows if r["network"] == network and r["mu"] == mu), None)
        contrast = record.get("contrast", {}) if record is not None else {}
        for scheme, colour, label in (("instantaneous", PALETTE[1], "naive strict-support iteration"),
                                      ("damped", PALETTE[0], "averaged-cost")):
            series = contrast.get(scheme, {}).get("support_changes")
            if not series or any(v is None for v in series):
                continue
            y = np.array(series, float)[:max_iteration]
            ax.plot(np.arange(1, len(y) + 1), y, color=colour,
                    lw=1.3 if scheme == "instantaneous" else 1.2, label=label)
            highest = max(highest, y.max())
            plotted += 1
        if highest <= 0.0:
            highest = 1.0
        ax.set_ylim(-0.035 * highest, 1.06 * highest)
        ax.set_xlim(0, max_iteration)
        ax.set_xlabel("iteration")
        ax.set_title(rf"{display(network)},  $\mu={mu:g}$", fontsize=8)
        ax.axhline(0.0, color="0.85", lw=0.6, zorder=0)
    axes[0].set_ylabel("pairs changing status")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.02))
    if plotted == 0:
        plt.close(fig)
        print("fig2 skipped: no plottable convergence series")
        return False
    fig.savefig(FIGURES / "fig2_naive_vs_damped.pdf")
    plt.close(fig)
    print("fig2 written")
    return True


def fig3_set_diameter():
    """Separation of two equilibria of one cell against the dispersion, a lower bound on the diameter of
    the equilibrium set.

    The networks plotted are the ones the accompanying text discusses, and each is labelled through the
    shared display-name map.
    """
    rows = load("solution_set.jsonl")
    if not rows:
        print("fig3 skipped: no records")
        return False
    networks = list(DIAMETER_NETWORKS)
    fig, ax = plt.subplots(figsize=(0.6 * TEXT_WIDTH, 0.45 * TEXT_WIDTH))
    plotted = 0
    for index, network in enumerate(networks):
        series = sorted([r for r in rows if r["network"] == network
                         and r.get("diameter_flow_relative", 0) > 0], key=lambda r: r["mu"])
        if len(series) < 2:
            continue
        ax.plot([r["mu"] for r in series], [r["diameter_flow_relative"] for r in series],
                marker=NETWORK_MARKS[index % len(NETWORK_MARKS)], linestyle="-",
                color=PALETTE[index % len(PALETTE)], label=display(network), **HOLLOW)
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        print("fig3 skipped: no plottable solution-set series")
        return False
    ax.set_yscale("log")
    ax.set_xlabel(r"sensitivity $\mu$")
    ax.set_ylabel("relative separation\nof two equilibria")
    ax.set_ylim(top=1e-1)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(FIGURES / "fig3_set_diameter.pdf")
    plt.close(fig)
    print("fig3 written")
    return True





#: The colour and marker of each model, the same in every figure that draws it. Column generation takes
#: the orange of slot 7: slots 4 and 5 fail the colour-vision validator beside the first four (slot 4 is
#: Delta E 4.3 from slot 1 under protanopia, slot 5 0.4 from slot 2 under deuteranopia), and slot 7
#: passes every separation check with them, worst pair unchanged at 9.9. Its contrast against the page,
#: 2.81 to 1, asks for a second encoding, which the diamond and the tables of Section S5 give.
ARM_MARKS = (("fixed", PALETTE[1], "s"), ("practical", PALETTE[0], "o"), ("pathbased", PALETTE[2], "^"),
             ("exact", PALETTE[3], "x"), ("cg", PALETTE[7], "D"))

#: The layer of each model in the distance figures: the endogenous support above the other models, its
#: exact route above its practical route. The markers are hollow, so a point under another stays visible.
ARM_LAYER = {"practical": 3, "exact": 4}
HOLLOW = dict(markersize=4, markerfacecolor="none", markeredgewidth=0.8)

#: The marker of each network where a figure draws one series per network.
NETWORK_MARKS = ("o", "s", "^", "D", "v", "P")


def _with_column_generation(records: dict) -> dict:
    """Each consistency row with the column-generated arm's fields of the same cell.

    The arm runs in its own exhibit, which solves the full-graph equilibrium from its own flow. Its
    distance to that equilibrium is kept only where that solve converged, as the tables keep it.
    """
    generated = {}
    for record in load("pathbased_cg"):
        if record.get("network") is not None and record.get("tau") is not None:
            generated[(record["network"], float(record["tau"]))] = record
    merged = {}
    for key, record in records.items():
        column = generated.get(key)
        if column is None:
            merged[key] = record
            continue
        fields = {name: value for name, value in column.items() if name.startswith("cg_")}
        if column.get("full_status") != "converged":
            fields.pop("cg_vs_full_cost_rel", None)
        merged[key] = dict(record, **fields)
    return merged


#: The width of the journal's text block (elsarticle, review option, 12 pt: 390 pt), in inches. A figure
#: that spans the text is drawn at this width, so that its fonts print at the sizes the style sets.
TEXT_WIDTH = 390 / 72.27

#: The sharpness grid on the common axis of the distance figures: the decades labelled, the rest ticked.
TAU_LABELLED = (1, 10, 100)
TAU_TICKED = (2, 5, 20, 50, 200)


def _panel_title(network: str) -> str:
    """A network's name as a panel title, broken once at the hyphen or space nearest its middle when it
    is longer than a panel at the text width holds on one line."""
    name = display(network)
    cuts = [i for i, char in enumerate(name) if char in "- "]
    if len(name) <= 16 or not cuts:
        return name
    cut = min(cuts, key=lambda i: abs(i - len(name) / 2))
    return name[:cut + 1].rstrip() + "\n" + name[cut + 1:]


#: The canvas of the two distance figures against the text width, and the panels' height against the
#: grid at the text width. Printed at the text width, the marks and fonts are smaller by the first factor.
DISTANCE_CANVAS = 1.2
DISTANCE_ASPECT = 1.15


def _distance_grid(count: int, canvas: float = DISTANCE_CANVAS):
    """The panel grid of the two distance figures: four columns with both axes shared, so that every
    panel reads on the same scales."""
    columns = min(4, count)
    lines = (count + columns - 1) // columns
    width = canvas * TEXT_WIDTH
    height = canvas * DISTANCE_ASPECT * (1.3 * lines + 0.5)
    return plt.subplots(lines, columns, figsize=(width, height), squeeze=False, sharex=True, sharey=True)


def _finish_distance_grid(fig, axes, count: int, ylabel: str, xlim=(0.75, 270), labelled=TAU_LABELLED,
                          ticked=TAU_TICKED, xlabel=r"sharpness $\tau$"):
    """Logarithmic axes, the sharpness grid unless another is given, one label for each axis, and the
    unused cells cleared."""
    for axis in axes.flat[:count]:
        axis.set_xscale("log")
        axis.set_yscale("log")
    first = axes.flat[0]
    first.set_xlim(*xlim)
    first.set_xticks(labelled)
    first.set_xticklabels([f"{value:g}" for value in labelled])
    first.set_xticks(ticked, minor=True)
    first.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    lines, columns = axes.shape
    for index in range(count, lines * columns):
        axes.flat[index].axis("off")
        if index - columns >= 0:
            axes.flat[index - columns].xaxis.set_tick_params(labelbottom=True)
    label = fig.supxlabel(xlabel, fontsize=plt.rcParams["axes.labelsize"])
    fig.supylabel(ylabel, fontsize=plt.rcParams["axes.labelsize"])
    return label


def _legend_below(fig, axes, count: int, label, handles, names):
    """The common abscissa label close under the panels and the legend close under the label."""
    fig.canvas.draw()
    renderer, height = fig.canvas.get_renderer(), fig.bbox.height
    low = min(axis.get_tightbbox(renderer).y0 for axis in axes.flat[:count]) / height
    label.set_y(low - 0.02)
    label.set_va("top")
    fig.canvas.draw()
    under = label.get_window_extent(renderer).y0 / height
    fig.legend(handles, names, loc="upper center", ncol=min(2, len(names)), frameon=False,
               bbox_to_anchor=(0.5, under))


def fig4_dichotomy():
    """Relative cost distance to the full-graph equilibrium against sharpness, per network.

    One panel per tier network with at least two cells where the full graph is defined. The endogenous
    support's practical route falls exponentially in the sharpness (a straight line on the logarithmic
    ordinate, exponential consistency), the fixed free-flow support settles on a floor (the exclusion
    error of the free-flow support), and the path-based model is drawn as the field's other practice
    model, on its fixed set and by column generation. The exact route's points are drawn as markers.

    Two kinds of cell are drawn apart from the lines. Where the full-graph solve was started at an
    arm's flow and returned it, the distance is below what the reference resolves: there is no
    ordinate to draw it at, so it is an open triangle on the floor of the panel. Where an arm stopped
    before its tolerance its point is drawn open and unconnected, and nothing is read off it.
    """
    from endogenous_sue.config import CERTIFICATE_TIER
    records = {}
    for record in load("consistency"):
        if record.get("network") is not None and record.get("tau") is not None:
            records[(record["network"], float(record["tau"]))] = record
    records = _with_column_generation(records)
    panels = []
    for network in CERTIFICATE_TIER:
        rows = sorted((tau, record) for (name, tau), record in records.items() if name == network
                      and record.get("full_status") == "converged")
        if len(rows) >= 2:
            panels.append((network, rows))
    if not panels:
        print("fig4_dichotomy: no network has two cells with a converged full graph; nothing drawn")
        return False
    fig, axes = _distance_grid(len(panels))
    arms = tuple((arm, ARM_NAME[arm], colour, marker) for arm, colour, marker in ARM_MARKS)
    legend = {}
    for axis, (network, rows) in zip(axes.flat, panels):
        for arm, label, colour, marker in arms:
            layer = ARM_LAYER.get(arm, 2)
            cells = [(tau, record.get(f"{arm}_vs_full_cost_rel"), record) for tau, record in rows]
            if all(value is None for _, value, _ in cells):
                continue
            solid = [(tau, value) for tau, value, record in cells
                     if value and not stopped_short(record, arm)]
            short = [(tau, value) for tau, value, record in cells
                     if value and stopped_short(record, arm)]
            below = [tau for tau, _, record in cells if at_reference(record, arm)]
            if solid:
                axis.plot(*zip(*solid), marker=marker, color=colour, label=label, zorder=layer,
                          linestyle="-" if arm != "exact" else "none", **HOLLOW)
            if short:
                axis.plot(*zip(*short), marker=marker, color=colour, linestyle="none", zorder=layer,
                          label="stopped before its tolerance", **HOLLOW)
            if below:
                axis.plot(below, [0.04] * len(below), marker="v", color=colour, linestyle="none",
                          clip_on=False, zorder=layer, **HOLLOW,
                          transform=axis.get_xaxis_transform(),
                          label="below the tolerance of the full-graph solve")
        axis.set_title(_panel_title(network))
        for handle, label in zip(*axis.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    xlabel = _finish_distance_grid(fig, axes, len(panels),
                                   "relative cost distance to the full-graph equilibrium")
    names = [label for _, label, _, _ in arms if label in legend]
    names += [label for label in legend if label not in names]
    fig.tight_layout()
    _legend_below(fig, axes, len(panels), xlabel, [legend[label] for label in names], names)
    fig.savefig(FIGURES / "fig4_dichotomy.pdf")
    plt.close(fig)
    print(f"fig4_dichotomy: {len(panels)} panel(s)")
    return True


def fig5_anchor():
    """Relative cost distance to the user equilibrium against sharpness, on every tier network.

    The companion of the dichotomy figure, drawn where the full graph is not needed. The endogenous
    support approaches the deterministic equilibrium as the sharpness grows, and the fixed support
    levels off wherever the deterministic flow uses a link its support excludes (the exclusion error of
    the free-flow support). Chicago-Sketch's panel is the one network where path-based logit is drawn by
    column generation alone. An arm that stopped before its tolerance is drawn open and unconnected.
    """
    from endogenous_sue.config import CERTIFICATE_TIER
    records = {}
    for record in load("consistency"):
        if record.get("network") is not None and record.get("tau") is not None:
            records[(record["network"], float(record["tau"]))] = record
    records = _with_column_generation(records)
    panels = []
    for network in CERTIFICATE_TIER:
        rows = sorted((tau, record) for (name, tau), record in records.items() if name == network
                      and record.get("practical_vs_ue_cost_rel") is not None)
        if len(rows) >= 2:
            panels.append((network, rows))
    if not panels:
        print("fig5_anchor: no network has two cells with a distance to the user equilibrium")
        return False
    fig, axes = _distance_grid(len(panels))
    arms = tuple((arm, ARM_NAME[arm], colour, marker) for arm, colour, marker in ARM_MARKS)
    legend = {}
    for axis, (network, rows) in zip(axes.flat, panels):
        for arm, label, colour, marker in arms:
            layer = ARM_LAYER.get(arm, 2)
            cells = [(tau, record.get(f"{arm}_vs_ue_cost_rel"), record) for tau, record in rows]
            solid = [(tau, value) for tau, value, record in cells
                     if value and not stopped_short(record, arm)]
            short = [(tau, value) for tau, value, record in cells
                     if value and stopped_short(record, arm)]
            if solid:
                axis.plot(*zip(*solid), marker=marker, color=colour, label=label, zorder=layer,
                          linestyle="-" if arm != "exact" else "none", **HOLLOW)
            if short:
                axis.plot(*zip(*short), marker=marker, color=colour, linestyle="none", zorder=layer,
                          label="stopped before its tolerance", **HOLLOW)
        axis.set_title(_panel_title(network))
        for handle, label in zip(*axis.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    xlabel = _finish_distance_grid(fig, axes, len(panels), "relative cost distance to the user equilibrium")
    names = [label for _, label, _, _ in arms if label in legend]
    names += [label for label in legend if label not in names]
    fig.tight_layout()
    _legend_below(fig, axes, len(panels), xlabel, [legend[label] for label in names], names)
    fig.savefig(FIGURES / "fig5_anchor.pdf")
    plt.close(fig)
    print(f"fig5_anchor: {len(panels)} panel(s)")
    return True


#: Stages of the trace that carry their iteration count in the figure, beside the first below the fixed
#: support and the first near the settled gap, which are labelled wherever they fall. A count on every
#: marker would be read by nobody.
TRACE_LABELLED = (10, 1000)

#: Ticks of the trace's time axis, in seconds, with the unit a reader thinks in at that length. A panel
#: shows those inside its own range, and every panel reaches down to ``TRACE_TIME_FLOOR`` at least.
TRACE_TIME_TICKS = ((1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h"), (21600, "6 h"))
TRACE_TIME_FLOOR = 10

#: The four sides a count can take beside its marker, in order of preference: the offset in points and
#: the alignment that puts the label's near edge at that offset.
TRACE_LABEL_SIDES = ((0, 5, "center", "bottom"), (0, -5, "center", "top"), (5, 0, "left", "center"),
                     (-5, 0, "right", "center"))
TRACE_LABEL_SIZE = 6


def _to_segment(point, start, end) -> float:
    """The distance from a point to a segment, all three on the page."""
    point, start, end = (np.asarray(value, dtype=float) for value in (point, start, end))
    span = end - start
    length = float(span @ span)
    along = 0.0 if length == 0.0 else min(1.0, max(0.0, float((point - start) @ span) / length))
    return float(np.hypot(*(point - start - along * span)))


def _label_box(ax, at, text, side):
    """Sample points of a label's box on the page, for a label set on one side of the marker at `at`."""
    scale = ax.figure.dpi / 72.0
    dx, dy, across, up = side
    width, height = 0.55 * TRACE_LABEL_SIZE * len(text) * scale, TRACE_LABEL_SIZE * scale
    x, y = ax.transData.transform(at)
    x += dx * scale - dict(left=0.0, center=width / 2.0, right=width)[across]
    y += dy * scale - dict(bottom=0.0, center=height / 2.0, top=height)[up]
    return [(x + i * width / 4.0, y + j * height / 2.0) for i in range(5) for j in range(3)]


def _clearest_side(ax, at, text, marks, lines, taken):
    """The side of a marker on which its label lies farthest from everything else drawn.

    The distance is taken on the page, from the label's box to the other markers, to every line,
    the two that leave this marker included, and to the labels already placed. The times of the
    early stages differ by less than a marker's width, so a rule that reads the data and not the
    page puts a count on top of the next marker. Equal distances go to the earlier side of
    `TRACE_LABEL_SIDES`.
    """
    to_page = ax.transData.transform
    points = [tuple(to_page(mark)) for mark in marks if tuple(mark) != tuple(at)] + list(taken)
    drawn = [(to_page(start), to_page(end)) for start, end in lines]
    best = None
    for side in TRACE_LABEL_SIDES:
        box = _label_box(ax, at, text, side)
        clearance = min([float(np.hypot(px - qx, py - qy)) for px, py in box for qx, qy in points]
                        + [_to_segment(corner, start, end) for corner in box for start, end in drawn])
        if best is None or clearance > best[0] + 1e-9:
            best = (clearance, side, box)
    return best[1], best[2]


def _trace_panel(ax, record, settled, network, tau):
    """Draw one traced cell on one axis. Returns the counts to set once the page layout is final.

    The curve is the support the practical route's loop holds at each declared iteration count, frozen
    and solved on, drawn at the time that flow is in hand. The flow the route returns once the loop
    stops by its own test is a diamond, joined to the last stage before it by a dotted line because
    nothing is read in between. On the scale cell it is the scale exhibit's row. On a cell whose trace
    ran to the loop's own stop it is the trace's last stage. The fixed support is one marker at its own
    time and a level line from there on: its solve is finished, and more time does not move its answer.
    A stage whose solve stopped above tolerance, or whose flow lost demand, is drawn open and
    unconnected.
    """
    stages = trace_stages(record)
    drawn, returned = stages, None
    if record.get("loop_stopped_by_its_own_test") and stages:
        drawn, returned = stages[:-1], stages[-1]
        if not (returned["polish_converged"] and returned["conserves"]):
            drawn, returned = stages, None
    sound = [stage for stage in drawn if stage["polish_converged"] and stage["conserves"]]
    unsound = [stage for stage in drawn if stage not in sound]
    end = end_count = settled_gap = None
    if settled is not None:
        end = (settled["practical_seconds"], 100.0 * settled["practical_gap_to_ue"])
        end_count, settled_gap = settled["practical_iterations"], settled["practical_gap_to_ue"]
    elif returned is not None:
        end = (returned["seconds"], 100.0 * returned["gap_to_ue"])
        end_count, settled_gap = returned["iterations"], returned["gap_to_ue"]

    ours, fixed = PALETTE[0], PALETTE[1]
    fixed_seconds, fixed_gap = record["fixed_seconds"], 100.0 * record["fixed_gap_to_ue"]
    last_time = max([stage["seconds"] for stage in stages] + ([end[0]] if end is not None else []))
    right = 1.6 * last_time
    level = (0, (4, 2))
    ax.plot([fixed_seconds, right], [fixed_gap, fixed_gap], color=fixed, linewidth=0.9,
            linestyle=level, zorder=1)
    ax.plot([fixed_seconds], [fixed_gap], marker="s", markersize=4.5, color=fixed, linestyle="none",
            zorder=3)
    # One legend entry for the marker and its level line, which are one statement about one model.
    ax.plot([], [], marker="s", markersize=4.5, color=fixed, linewidth=0.9, linestyle=level,
            label=ARM_NAME["fixed"])
    if sound:
        ax.plot([stage["seconds"] for stage in sound], [100.0 * stage["gap_to_ue"] for stage in sound],
                marker="o", markersize=3.2, color=ours, zorder=4,
                label="endogenous support, loop stopped at the iteration count shown")
    if unsound:
        ax.plot([stage["seconds"] for stage in unsound],
                [100.0 * stage["gap_to_ue"] for stage in unsound], marker="o", markersize=3.6,
                color=ours, markerfacecolor="white", linestyle="none", zorder=4,
                label="solve above tolerance or demand lost")
    if end is not None:
        if sound:
            ax.plot([sound[-1]["seconds"], end[0]], [100.0 * sound[-1]["gap_to_ue"], end[1]],
                    color=ours, linewidth=0.9, linestyle=(0, (1, 2)), zorder=2)
        ax.plot([end[0]], [end[1]], marker="D", markersize=4.2, color=ours, linestyle="none",
                zorder=5, label="endogenous support, loop run to its own stop test")

    # Selected stages carry their iteration count, in ink and not in the series colour.
    below = next((stage for stage in sound
                  if stage["gap_to_ue"] < record["fixed_gap_to_ue"] * (1.0 - 1e-6)), None)
    near = None if settled_gap is None else next(
        (stage for stage in sound if abs(stage["gap_to_ue"] - settled_gap) <= 0.2 * settled_gap), None)
    chosen = {stage["iterations"]: stage for stage in sound if stage["iterations"] in TRACE_LABELLED}
    last = sound[-1] if sound else None
    # The last stage is not counted where the returned flow sits next to it on the page.
    if last is not None and end is not None and end[0] < 1.25 * last["seconds"]:
        last = None
    for stage in (below, near, last):
        if stage is not None:
            chosen[stage["iterations"]] = stage
    ax.set_xscale("log")
    ax.set_yscale("log")
    left = min(0.6 * min([fixed_seconds] + [stage["seconds"] for stage in stages]),
               0.9 * TRACE_TIME_FLOOR)
    ax.set_xlim(left, right)
    ticks = [(value, label) for value, label in TRACE_TIME_TICKS if left <= value <= right]
    if len(ticks) >= 2:
        ax.set_xticks([value for value, _ in ticks])
        ax.set_xticklabels([label for _, label in ticks])
        ax.set_xticks([], minor=True)
    gaps = [fixed_gap] + [100.0 * stage["gap_to_ue"] for stage in stages] + (
        [100.0 * settled_gap] if settled_gap is not None else [])
    ax.set_ylim(0.5 * min(gaps), 2.6 * max(gaps))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlabel("wall time")

    def spot(stage):
        return (stage["seconds"], 100.0 * stage["gap_to_ue"])

    def place_counts():
        """Set the counts on the page as it will be printed: each goes to the side of its marker that
        is clearest of the other markers, the lines and the counts already placed."""
        marks = [spot(stage) for stage in stages] + [(fixed_seconds, fixed_gap)]
        lines = [(spot(stage), spot(after)) for stage, after in zip(sound, sound[1:])]
        lines.append(((fixed_seconds, fixed_gap), (right, fixed_gap)))
        labels = [(f"{iterations:,}", spot(stage)) for iterations, stage in sorted(chosen.items())]
        if end is not None:
            marks.append(end)
            if sound:
                lines.append((spot(sound[-1]), end))
            labels.insert(0, (f"{end_count:,}", end))
        taken = []
        for text, at in labels:
            (dx, dy, across, up), box = _clearest_side(ax, at, text, marks, lines, taken)
            ax.annotate(text, at, textcoords="offset points", xytext=(dx, dy), ha=across, va=up,
                        fontsize=TRACE_LABEL_SIZE, color="#333333")
            taken.extend(box)

    print(f"fig6_trace: {len(stages)} stage(s) on {network} at tau {tau:g}"
          + (", with the returned flow of the scale row" if settled is not None
             else ", the last of them the returned flow" if returned is not None else ""))
    return place_counts


def fig6_trace():
    """The gap to the user equilibrium against wall time, one panel per traced cell.

    The scale cell and Chicago-Sketch at tau 200. Each panel is drawn
    by `_trace_panel`. The trace's row is drawn against the scale row only where the two describe one
    instance: the same settled flow by digest and the same gap for the fixed support.
    """
    cells = {key: {"scale_trace": record}
             for key, record in traced_rows(load("scale_trace"), load("budget_trace")).items()}
    for record in load("scale"):
        if record.get("network") is not None and record.get("tau") is not None:
            cells.setdefault((record["network"], float(record["tau"])), {})["scale"] = record
    drawable = [(cell, rows) for cell, rows in sorted(cells.items()) if "scale_trace" in rows]
    if not drawable:
        print("fig6_trace: no trace of the scale cell is recorded; nothing drawn")
        return False
    # Two panels are drawn at the text width, so that they print at the size they are drawn.
    width = 3.9 if len(drawable) == 1 else TEXT_WIDTH / 2
    fig, axes = plt.subplots(1, len(drawable), figsize=(width * len(drawable), 2.75), squeeze=False)
    counts = []
    for ax, ((network, tau), rows) in zip(axes[0], drawable):
        record, settled = rows["scale_trace"], rows.get("scale")
        if settled is not None and (settled.get("unresolved")
                                    or record.get("settled_flow_sha256")
                                    != settled.get("practical_flow_sha256")
                                    or abs(record["fixed_gap_to_ue"] - settled["fixed_gap_to_ue"])
                                    > 1e-6 * settled["fixed_gap_to_ue"]):
            print("fig6_trace: the scale row is not of the instance the trace was read on; it is not drawn")
            settled = None
        if record.get("loop_stopped_by_its_own_test"):
            settled = None          # the trace's last stage is the returned flow already
        if len(drawable) > 1:
            ax.set_title(display(network))
        counts.append(_trace_panel(ax, record, settled, network, tau))
    axes[0][0].set_ylabel("relative gap to the user equilibrium (%)")
    fig.tight_layout()
    for place in counts:
        place()
    # One legend for all panels, each entry once, in the order the panels first draw them.
    entries = {}
    for ax in axes[0]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    fig.legend(list(entries.values()), list(entries.keys()), loc="upper center", ncol=1,
               frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.savefig(FIGURES / "fig6_trace.pdf")
    plt.close(fig)
    return True


#: The sharpness grid as an ordinal ramp in the endogenous support's hue, light to dark, built in OKLCH at
#: the hue of ``PALETTE[0]`` with lightness from 0.70 to 0.30. The light end is 2.6:1 on white.
TAU_RAMP = ("#86D0E0", "#73B8C7", "#60A1AF", "#4D8996", "#3A717D", "#275964", "#14424C", "#012A33")

#: The budget axis of the budget figures, in multiples of the free-flow solve time.
BUDGET_XLIM = (0.08, 800)
BUDGET_LABELLED = (0.1, 1, 10, 100)
BUDGET_TICKED = (2, 5, 20, 50, 200)

#: The budgets at which the count figure gives its value, the multiples the text reports, and its axis,
#: which ends where every cell has long been counted.
BUDGET_MARKED = (1.0, 2.0, 5.0)
COUNT_XLIM = (0.08, 100)


def _budget_cells(name: str) -> list:
    """The latest budget-trace row of every cell of the tier networks, as (network, tau, row), in the
    order of the tier and the grid.

    A budget is a multiple of the free-flow solve time, so a row whose free-flow solve was timed before
    the kernels were compiled is left out, with a count.
    """
    from endogenous_sue.config import CERTIFICATE_TIER, TAU_GRID
    latest = {}
    for record in load("budget_trace"):
        if record.get("network") is not None and record.get("tau") is not None:
            latest[(record["network"], float(record["tau"]))] = record
    rows = {key: record for key, record in latest.items() if record.get("kernels_warmed") is True}
    if len(rows) < len(latest):
        print(f"{name}: {len(latest) - len(rows)} cell(s) whose latest row timed the free-flow solve "
              f"before the kernels were compiled, not drawn")
    return [(network, float(tau), rows[(network, float(tau))]) for network in CERTIFICATE_TIER
            for tau in TAU_GRID if (network, float(tau)) in rows]


def _budget_steps(record: dict):
    """The budget rule on one budget-trace row, as a step curve.

    At a budget of m times the free-flow solve time the flow in hand is the last stage whose loop time
    plus its own solve fits the budget, and before any stage fits it is the free-flow support's, whose
    own solve ends at m = 1. The curve gives, from the first budget at which a flow is in hand to the
    time of the last stage, the distance to the user equilibrium of the flow in hand over the free-flow
    support's. It is the rule of ``build_tables.budget_answer``, at every budget.
    """
    stages = trace_stages(record)
    fixed = float(record["fixed_seconds"])
    base = float(record["fixed_vs_ue_cost_rel"])
    times = [stage["seconds"] / fixed for stage in stages]
    xs, ys, held = [], [], None
    if not times or min(times) > 1.0:
        xs, ys = [1.0], [1.0]
    for time in sorted(set(times)):
        index = max(i for i, t in enumerate(times) if t <= time)
        if index != held:
            held = index
            xs.append(time)
            ys.append(stages[index]["vs_ue_cost_rel"] / base)
    if times:
        end = times[-1] if times[-1] >= xs[-1] else xs[-1]
        xs.append(end)
        ys.append(ys[-1])
    return xs, ys


def fig7_budget():
    """Distance to the user equilibrium against a budget of wall time, on every cell.

    One panel per tier network, one step curve per sharpness: the distance of the flow in hand at a
    budget of m times the free-flow solve time, over the free-flow support's distance, by the budget rule
    of `_budget_steps`. Below one the flow in hand is closer to the user equilibrium than the free-flow
    support's. A curve ends at the time of its last stage, marked where the loop stopped there by its own
    test. Only rows whose free-flow solve was timed after the kernels were compiled are drawn, because
    the budget is a multiple of that time.
    """
    from endogenous_sue.config import CERTIFICATE_TIER, TAU_GRID
    cells = _budget_cells("fig7_budget")
    panels = []
    for network in CERTIFICATE_TIER:
        mine = [(tau, record) for name, tau, record in cells if name == network]
        if mine:
            panels.append((network, mine))
    if not panels:
        print("fig7_budget: no budget-trace row timed after compilation; nothing drawn")
        return False
    colour = {float(tau): TAU_RAMP[index % len(TAU_RAMP)] for index, tau in enumerate(TAU_GRID)}
    fig, axes = _distance_grid(len(panels))
    legend = {}
    for axis, (network, mine) in zip(axes.flat, panels):
        for multiple in (2.0, 5.0):
            axis.axvline(multiple, color="0.6", linewidth=0.6, linestyle=":", zorder=1)
        axis.plot([1.0, BUDGET_XLIM[1]], [1.0, 1.0], color=PALETTE[1], linewidth=0.8, zorder=2)
        axis.plot([1.0], [1.0], marker="s", markersize=3, color=PALETTE[1], linestyle="none", zorder=4,
                  label="free-flow support")
        for tau, record in mine:
            xs, ys = _budget_steps(record)
            axis.step(xs, ys, where="post", color=colour[tau], linewidth=1.0, zorder=3,
                      label=rf"$\tau={tau:g}$")
            if record.get("loop_stopped_by_its_own_test"):
                axis.plot([xs[-1]], [ys[-1]], marker="o", markersize=2.5, color=colour[tau],
                          linestyle="none", zorder=4)
        axis.set_title(_panel_title(network))
        for handle, label in zip(*axis.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    stop = matplotlib.lines.Line2D([], [], marker="o", markersize=2.5, color="0.35", linestyle="none")
    legend["stop of the loop by its own test"] = stop
    _finish_distance_grid(fig, axes, len(panels),
                          "distance to the user equilibrium,\nover the free-flow support's",
                          xlim=BUDGET_XLIM, labelled=BUDGET_LABELLED, ticked=BUDGET_TICKED,
                          xlabel="budget, in multiples of the free-flow solve time")
    names = [rf"$\tau={float(tau):g}$" for tau in TAU_GRID if rf"$\tau={float(tau):g}$" in legend]
    names += [label for label in legend if label not in names]
    fig.tight_layout()
    fig.legend([legend[label] for label in names], names, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.savefig(FIGURES / "fig7_budget.pdf")
    plt.close(fig)
    print(f"fig7_budget: {len(panels)} panel(s), {sum(len(mine) for _, mine in panels)} cell(s)")
    return True


def fig8_budget_count():
    """How many cells the flow in hand puts closer to the user equilibrium than the free-flow support,
    against a budget of wall time.

    The flow in hand at each budget is the one of ``build_tables.budget_answer``, over the cells of the
    budget figure, so at the multiples of ``BUDGET_MARKED`` the count is the one the text reports. The
    count changes only where a stage's time is crossed, so it is read once between each two such times.
    """
    from reproduction.tools.build_tables import budget_answer
    records = [record for _, _, record in _budget_cells("fig8_budget_count")]
    if not records:
        print("fig8_budget_count: no budget-trace row timed after compilation; nothing drawn")
        return False

    def closer(multiple):
        count = 0
        for record in records:
            value, _ = budget_answer(record, multiple)
            if value is not None and value < record["fixed_vs_ue_cost_rel"]:
                count += 1
        return count

    low, high = COUNT_XLIM
    times = {stage["seconds"] / float(record["fixed_seconds"]) for record in records
             for stage in trace_stages(record)}
    edges = sorted({low, high} | {time for time in times if low < time < high})
    counts = [closer(np.sqrt(a * b)) for a, b in zip(edges[:-1], edges[1:])]
    marked = [(multiple, closer(multiple)) for multiple in BUDGET_MARKED]
    fig, axis = plt.subplots(figsize=(0.76 * TEXT_WIDTH, 2.5))
    axis.step(edges, counts + counts[-1:], where="post", color=PALETTE[0], linewidth=1.2, zorder=2)
    for multiple, count in marked:
        axis.plot([multiple], [count], marker="o", color=PALETTE[0], linestyle="none", zorder=3, **HOLLOW)
        axis.annotate(f"{count}", (multiple, count), xytext=(-3, 3), textcoords="offset points",
                      ha="right", va="bottom", fontsize=plt.rcParams["legend.fontsize"])
    axis.set_xscale("log")
    axis.set_xlim(low, high)
    axis.set_xticks(BUDGET_LABELLED)
    axis.set_xticklabels([f"{value:g}" for value in BUDGET_LABELLED])
    axis.set_xticks([value for value in BUDGET_TICKED if value < high], minor=True)
    axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axis.set_ylim(0, 1.1 * len(records))
    if len(records) % 4 == 0:
        axis.set_yticks(np.linspace(0, len(records), 5))
    else:
        axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True))
    axis.set_xlabel("budget, in multiples of the free-flow solve time")
    axis.set_ylabel("cells where the\nendogenous support\nis the closer")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig8_budget_count.pdf")
    plt.close(fig)
    print(f"fig8_budget_count: {len(records)} cell(s), closer at "
          + ", ".join(f"{multiple:g} times on {count}" for multiple, count in marked))
    return True


def _by_cell(name: str) -> dict:
    """One record per (network, tau), the last written winning, as the tables take them."""
    cells = {}
    for record in load(name):
        if record.get("network") is not None and record.get("tau") is not None:
            cells[(record["network"], float(record["tau"]))] = record
    return cells


#: The exact route's verdict on a cell and its fill: strict and relaxed in the endogenous support's
#: colour at full and light strength, a cell without a certificate within the budget hatched on white.
REGIME_FILLS = (("strict", PALETTE[0]), ("relaxed", "#B3E0E8"), ("no certificate", "white"))


def fig9_regimes():
    """The exact route's verdict on every cell of the grid, with the cells where the practical route's
    exactness test proved its flow near an exact strict equilibrium marked."""
    from endogenous_sue.config import CERTIFICATE_TIER, TAU_GRID
    verdicts, flows = _by_cell("certificate_tau"), _by_cell("consistency")
    if not verdicts:
        print("fig9_regimes: no exact-route verdict recorded; nothing drawn")
        return False
    fig, ax = plt.subplots(figsize=(0.78 * TEXT_WIDTH, 2.55))
    fill = dict(REGIME_FILLS)
    plt.rcParams["hatch.color"] = "0.55"
    for row, network in enumerate(CERTIFICATE_TIER):
        for column, tau in enumerate(TAU_GRID):
            record = verdicts.get((network, float(tau)))
            kind = (record.get("kind") if record is not None and record.get("certified")
                    else "no certificate")
            ax.add_patch(plt.Rectangle((column + 0.04, row + 0.04), 0.92, 0.92, fc=fill[kind],
                                       ec="0.55" if kind == "no certificate" else "none", lw=0.6,
                                       hatch="////" if kind == "no certificate" else None))
            flow = flows.get((network, float(tau)))
            if flow is not None and flow.get("practical_exact_certified"):
                ax.plot(column + 0.5, row + 0.5, marker="o", markersize=3.6, color="white",
                        markeredgecolor="0.1", markeredgewidth=0.7)
    ax.set_xlim(0, len(TAU_GRID))
    ax.set_ylim(len(CERTIFICATE_TIER), 0)
    ax.set_xticks([column + 0.5 for column in range(len(TAU_GRID))])
    ax.set_xticklabels([f"{tau:g}" for tau in TAU_GRID])
    ax.set_yticks([row + 0.5 for row in range(len(CERTIFICATE_TIER))])
    ax.set_yticklabels([display(network) for network in CERTIFICATE_TIER])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(r"sharpness $\tau$")
    ax.set_aspect("equal")
    handles = [matplotlib.patches.Patch(fc=colour, ec="0.55" if name == "no certificate" else "none",
                                        lw=0.6, hatch="////" if name == "no certificate" else None)
               for name, colour in REGIME_FILLS]
    handles.append(matplotlib.lines.Line2D([], [], marker="o", markersize=3.6, color="white",
                                           markeredgecolor="0.1", markeredgewidth=0.7, linestyle="none"))
    names = [f"{name} certificate" if name != "no certificate" else "no certificate within the budget"
             for name, _ in REGIME_FILLS] + ["exactness test passed by the practical route"]
    fig.tight_layout()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.04))
    fig.savefig(FIGURES / "fig9_regimes.pdf")
    plt.close(fig)
    counts = {}
    for record in verdicts.values():
        kind = record.get("kind") if record.get("certified") else "no certificate"
        counts[kind] = counts.get(kind, 0) + 1
    print("fig9_regimes: " + ", ".join(f"{kind} {count}" for kind, count in sorted(counts.items())))
    return True


def fig10_certificate():
    """The certificate against the full-graph model on every case where it can be tested: the entropy
    gap against the measured product gap, one point per model and cell, with the line of equality.

    A case where the practical route's flow is the full-graph equilibrium to the solve's tolerance is
    left out, because its measured product gap is zero by construction.
    """
    cells = _by_cell("consistency")
    arms = [(arm, colour, marker) for arm, colour, marker in ARM_MARKS if arm in ("fixed", "practical")]
    points = {arm: [] for arm, _, _ in arms}
    for record in cells.values():
        if record.get("full_status") != "converged":
            continue
        for arm in points:
            e, product = record.get(f"{arm}_entropy_gap"), record.get(f"{arm}_vs_full_product_gap")
            if e is None or product is None or at_reference(record, arm):
                continue
            points[arm].append((product, e))
    if not any(points.values()):
        print("fig10_certificate: no case with a solved full-graph equilibrium; nothing drawn")
        return False
    fig, ax = plt.subplots(figsize=(0.68 * TEXT_WIDTH, 0.62 * TEXT_WIDTH))
    values = [value for mine in points.values() for point in mine for value in point]
    low, high = 10 ** np.floor(np.log10(min(values))), 10 ** np.ceil(np.log10(max(values)))
    ax.plot([low, high], [low, high], color="0.5", linestyle="--", linewidth=0.8, zorder=1)
    for arm, colour, marker in arms:
        if points[arm]:
            ax.plot(*zip(*points[arm]), marker=marker, color=colour, linestyle="none", zorder=2,
                    label=ARM_NAME[arm], **HOLLOW)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    ax.set_xlabel(r"measured product gap $\sum_e|\Delta c_e|\,|\Delta x_e|$")
    ax.set_ylabel(r"entropy gap $E$")
    fig.tight_layout()
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", frameon=False,
               bbox_to_anchor=(0.5, 0.02))
    fig.savefig(FIGURES / "fig10_certificate.pdf")
    plt.close(fig)
    held = sum(e >= product for mine in points.values() for product, e in mine)
    print(f"fig10_certificate: {sum(map(len, points.values()))} case(s), bound holds on {held}")
    return True


FIGURE_FUNCTIONS = (fig1_supports, fig2_naive_vs_damped, fig3_set_diameter, fig4_dichotomy, fig5_anchor,
                    fig6_trace, fig7_budget, fig8_budget_count, fig9_regimes, fig10_certificate)


def main(argv=None):
    global FIGURES

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=FIGURES,
                        help="directory to write the figures into")
    parser.add_argument("--root", type=Path, default=None,
                        help="read the sinks from this directory instead of results/reproduce")
    parser.add_argument("names", nargs="*",
                        help=f"subset of {', '.join(f.__name__ for f in FIGURE_FUNCTIONS)}")
    args = parser.parse_args(argv)
    if args.root is not None:
        global RESULTS
        RESULTS = args.root
    FIGURES = args.out
    FIGURES.mkdir(parents=True, exist_ok=True)
    chosen = ([make for make in FIGURE_FUNCTIONS if make.__name__ in args.names]
              if args.names else list(FIGURE_FUNCTIONS))
    unknown = set(args.names) - {make.__name__ for make in FIGURE_FUNCTIONS}
    if unknown:
        raise SystemExit(f"unknown figure(s): {', '.join(sorted(unknown))}")

    failures = 0
    for make in chosen:
        try:
            if not make():
                failures += 1
        except Exception as exc:
            print(f"{make.__name__} failed: {type(exc).__name__}: {exc}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
