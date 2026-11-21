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


def fig1_witness():
    """The five-node witness network.

    One panel. The caption carries the key -- which links are the two-way ring and what the three
    numbers are -- because a legend set in the figure cannot be read at the width the paper includes it
    at.
    """
    fig, ax = plt.subplots(figsize=(3.9, 1.8))
    position = {"O": (0.0, 0.0), "A": (1.60, 1.00), "B": (2.35, 0.0),
                "C": (1.60, -1.00), "D": (3.95, 0.0)}
    exit_capacity = {n: witness.CAPACITY[list(witness.ARC_LABELS).index(f"{n}->D")]
                     for n in "ABC"}
    radius = 0.17

    def arc(u, v, **kw):
        """Draw u to v, shortened so the arrowhead meets the node circle rather than its centre."""
        (x0, y0), (x1, y1) = position[u], position[v]
        dx, dy = x1 - x0, y1 - y0
        length = np.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        ax.annotate("", (x1 - ux * radius, y1 - uy * radius),
                    (x0 + ux * radius, y0 + uy * radius), arrowprops=kw)

    for node in "ABC":
        arc("O", node, arrowstyle="-|>", color="0.5", lw=0.9, shrinkA=0, shrinkB=0)
        arc(node, "D", arrowstyle="-|>", color="0.5", lw=0.9, shrinkA=0, shrinkB=0)
    # The A-C link bulges away from B, so it crosses only the O-B-D axis and never touches B.
    for u, v, curve in [("A", "B", 0.20), ("B", "C", 0.20), ("A", "C", 0.32)]:
        arc(u, v, arrowstyle="<->", color=PALETTE[1], lw=1.0, shrinkA=0, shrinkB=0,
            connectionstyle=f"arc3,rad={curve}")
    for node in "ABC":
        along, offset = 0.30, (0.20 if position[node][1] > 0
                               else (-0.20 if position[node][1] < 0 else -0.19))
        x = position[node][0] + along * (position["D"][0] - position[node][0])
        y = position[node][1] + along * (position["D"][1] - position[node][1])
        ax.text(x, y + offset, f"{exit_capacity[node]:.0f}", fontsize=6.8, color="0.4",
                ha="center", va="bottom" if offset > 0 else "top")
    for node, (x, y) in position.items():
        ax.add_patch(plt.Circle((x, y), radius, fc="white", ec="black", zorder=3, lw=1.0))
        ax.text(x, y, node, ha="center", va="center", zorder=4, fontsize=8.5)
    ax.text(position["O"][0], position["O"][1] - radius - 0.10, "origin", ha="center",
            va="top", fontsize=6.5, color="0.4")
    ax.text(position["D"][0], position["D"][1] - radius - 0.10, "destination", ha="center",
            va="top", fontsize=6.5, color="0.4")
    ax.set_xlim(-0.45, 4.45)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(FIGURES / "fig1_five_node.pdf")
    plt.close(fig)
    print("fig1 written")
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
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4, 2.1))
    plotted = 0
    for ax, (network, mu) in zip(axes, panels):
        highest = 0.0
        record = next((r for r in rows if r["network"] == network and r["mu"] == mu), None)
        contrast = record.get("contrast", {}) if record is not None else {}
        for scheme, colour, label in (("instantaneous", PALETTE[1], "fixed-set iteration"),
                                      ("damped", PALETTE[0], "averaged-cost (ours)")):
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
    axes[0].set_ylabel("links changing status")
    axes[-1].legend(frameon=False, fontsize=6.8, loc="upper right")
    if plotted == 0:
        plt.close(fig)
        print("fig2 skipped: no plottable convergence series")
        return False
    fig.savefig(FIGURES / "fig2_naive_vs_damped.pdf")
    plt.close(fig)
    print("fig2 written")
    return True


def fig3_set_diameter():
    """Diameter of the equilibrium set against the dispersion.

    The networks plotted are the ones the accompanying text discusses, and each is labelled through the
    shared display-name map.
    """
    rows = load("solution_set.jsonl")
    if not rows:
        print("fig3 skipped: no records")
        return False
    networks = list(DIAMETER_NETWORKS)
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    plotted = 0
    for index, network in enumerate(networks):
        series = sorted([r for r in rows if r["network"] == network
                         and r.get("diameter_flow_relative", 0) > 0], key=lambda r: r["mu"])
        if len(series) < 2:
            continue
        ax.plot([r["mu"] for r in series], [r["diameter_flow_relative"] for r in series],
                "o-", ms=3.5, color=PALETTE[index % len(PALETTE)], label=display(network))
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        print("fig3 skipped: no plottable solution-set series")
        return False
    ax.set_yscale("log")
    ax.set_xlabel(r"sensitivity $\mu$")
    ax.set_ylabel("diameter of the equilibrium set")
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
#: 2.81 to 1, asks for a second encoding, which the diamond and the tables of Section S6 give.
ARM_MARKS = (("fixed", PALETTE[1], "s"), ("practical", PALETTE[0], "o"), ("pathbased", PALETTE[2], "^"),
             ("exact", PALETTE[3], "x"), ("cg", PALETTE[7], "D"))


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


def _distance_grid(count: int):
    """The panel grid of the two distance figures: four columns at the text width with both axes shared,
    so that every panel reads on the same scales and the fonts print at their set sizes."""
    columns = min(4, count)
    lines = (count + columns - 1) // columns
    return plt.subplots(lines, columns, figsize=(TEXT_WIDTH, 1.3 * lines + 0.5), squeeze=False,
                        sharex=True, sharey=True)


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
    fig.supxlabel(xlabel, fontsize=plt.rcParams["axes.labelsize"])
    fig.supylabel(ylabel, fontsize=plt.rcParams["axes.labelsize"])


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
            cells = [(tau, record.get(f"{arm}_vs_full_cost_rel"), record) for tau, record in rows]
            if all(value is None for _, value, _ in cells):
                continue
            solid = [(tau, value) for tau, value, record in cells
                     if value and not stopped_short(record, arm)]
            short = [(tau, value) for tau, value, record in cells
                     if value and stopped_short(record, arm)]
            below = [tau for tau, _, record in cells if at_reference(record, arm)]
            if solid:
                axis.plot(*zip(*solid), marker=marker, markersize=3, color=colour, label=label,
                          linestyle="-" if arm != "exact" else "none")
            if short:
                axis.plot(*zip(*short), marker=marker, markersize=3.5, color=colour,
                          markerfacecolor="white", linestyle="none",
                          label="stopped before its tolerance")
            if below:
                axis.plot(below, [0.04] * len(below), marker="v", markersize=3.5, color=colour,
                          markerfacecolor="white", linestyle="none", clip_on=False,
                          transform=axis.get_xaxis_transform(),
                          label="below the tolerance of the full-graph solve")
        axis.set_title(_panel_title(network))
        for handle, label in zip(*axis.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    _finish_distance_grid(fig, axes, len(panels), "relative cost distance to the full-graph equilibrium")
    names = [label for _, label, _, _ in arms if label in legend]
    names += [label for label in legend if label not in names]
    fig.tight_layout()
    fig.legend([legend[label] for label in names], names, loc="upper center",
               ncol=min(2, len(names)), frameon=False, bbox_to_anchor=(0.5, 0.01))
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
            cells = [(tau, record.get(f"{arm}_vs_ue_cost_rel"), record) for tau, record in rows]
            solid = [(tau, value) for tau, value, record in cells
                     if value and not stopped_short(record, arm)]
            short = [(tau, value) for tau, value, record in cells
                     if value and stopped_short(record, arm)]
            if solid:
                axis.plot(*zip(*solid), marker=marker, markersize=3, color=colour, label=label,
                          linestyle="-" if arm != "exact" else "none")
            if short:
                axis.plot(*zip(*short), marker=marker, markersize=3.5, color=colour,
                          markerfacecolor="white", linestyle="none",
                          label="stopped before its tolerance")
        axis.set_title(_panel_title(network))
        for handle, label in zip(*axis.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    _finish_distance_grid(fig, axes, len(panels), "relative cost distance to the user equilibrium")
    names = [label for _, label, _, _ in arms if label in legend]
    names += [label for label in legend if label not in names]
    fig.tight_layout()
    fig.legend([legend[label] for label in names], names, loc="upper center",
               ncol=min(2, len(names)), frameon=False, bbox_to_anchor=(0.5, 0.01))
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
                label="endogenous support (ours), loop stopped at the iteration count shown")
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
                zorder=5, label="endogenous support (ours), loop run to its own stop test")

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
TAU_RAMP = ("#33AFCA", "#139DB7", "#0E8AA2", "#06788D", "#076678", "#035564", "#024451", "#02343E")

#: The budget axis of the budget figure, in multiples of the free-flow solve time.
BUDGET_XLIM = (0.08, 800)
BUDGET_LABELLED = (0.1, 1, 10, 100)
BUDGET_TICKED = (2, 5, 20, 50, 200)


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
    latest = {}
    for record in load("budget_trace"):
        if record.get("network") is not None and record.get("tau") is not None:
            latest[(record["network"], float(record["tau"]))] = record
    rows = {key: record for key, record in latest.items() if record.get("kernels_warmed") is True}
    if len(rows) < len(latest):
        print(f"fig7_budget: {len(latest) - len(rows)} cell(s) whose latest row timed the free-flow solve "
              f"before the kernels were compiled, not drawn")
    panels = []
    for network in CERTIFICATE_TIER:
        mine = [(float(tau), rows[(network, float(tau))]) for tau in TAU_GRID
                if (network, float(tau)) in rows]
        if mine:
            panels.append((network, mine))
    if not panels:
        print("fig7_budget: no budget-trace row timed after compilation; nothing drawn")
        return False
    colour = {float(tau): TAU_RAMP[index % len(TAU_RAMP)] for index, tau in enumerate(TAU_GRID)}
    fig, axes = _distance_grid(len(panels))
    legend = {}
    for axis, (network, mine) in zip(axes.flat, panels):
        axis.axvline(2.0, color="0.6", linewidth=0.6, linestyle=":", zorder=1)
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


FIGURE_FUNCTIONS = (fig1_witness, fig2_naive_vs_damped, fig3_set_diameter, fig4_dichotomy, fig5_anchor,
                    fig6_trace, fig7_budget)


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
