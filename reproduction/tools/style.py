"""Shared presentation: network names, number formatting, and figure style."""
from __future__ import annotations

import numpy as np

# Display names. A network absent here prints under its own name, which is the safe default: an entry
# that guesses from a prefix will eventually label one network as another.
DISPLAY_NAME = {
    "SiouxFalls": "Sioux Falls",
    "Eastern-Massachusetts": "Eastern Massachusetts",
    "Berlin-Mitte-Prenzlauerberg-Friedrichshain-Center": "Berlin-M.-P.-F.-Center",
    "Braess-Example": "Braess example",
    "chicago-regional": "Chicago-Regional",
}

#: What each model is called wherever a table or a figure names it, so that the two cannot drift apart
#: and neither drifts from the text. The benchmark is named by where its support comes from, as the
#: endogenous support is: "fixed support" would also describe every support the theory holds fixed.
#: A figure's legend marks the paper's model, a table does not.
TABLE_NAME = {
    "fixed": "free-flow support",
    "practical": "endogenous support, practical route",
    "exact": "endogenous support, exact route",
    "pathbased": "path-based logit",
    "cg": "path-based logit, column generation",
    "full": "full-graph model",
}
ARM_NAME = dict(TABLE_NAME, practical="endogenous support (ours), practical route",
                exact="endogenous support (ours), exact route")

#: The authors' standing figure palette, in its fixed order. A figure takes colours from the front: the
#: models use the first four and the diameter figure's four networks the same four. Those four are
#: separated under every colour-vision deficiency (worst pair 9.9 in OKLab units for deuteranopia). The
#: last two are near-identical reds, so no figure may draw more than six series from this list.
PALETTE = ["#0098B2", "#2B63A8", "#2B7421", "#731A73", "#82578E", "#A82B2B", "#AF1B2F", "#E87B1E"]

RC_PARAMS = {
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
}


def display(network: str) -> str:
    return DISPLAY_NAME.get(network, network)


def sci(value, digits: int = 1) -> str:
    """Scientific notation as LaTeX, so a table never mixes ``1.81e-05`` with a typeset power of ten."""
    if value is None:
        return "---"
    if value == 0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / 10.0 ** exponent
    if round(mantissa, digits) >= 10:
        mantissa, exponent = mantissa / 10.0, exponent + 1
    return f"${mantissa:.{digits}f}\\times10^{{{exponent}}}$"


def num(value, digits: int = 1) -> str:
    """A number for a LaTeX column, in one notation throughout."""
    if value is None:
        return "---"
    compact = f"{value:.3g}"
    if value != 0 and (abs(value) < 1e-3 or "e" in compact.lower()):
        return sci(value, digits)
    return f"${compact}$"


def span(values, digits: int = 1, tol: float = 5e-3) -> str:
    """A single value where the range is negligible, otherwise the range."""
    if not values:
        return "---"
    low, high = min(values), max(values)
    return num(low, digits) if abs(high - low) < tol else f"{num(low, digits)}--{num(high, digits)}"
