"""The dimensionless sharpness of route choice, and the network scale it is measured against.

The recursive-logit choice at a node compares ``mu`` times a cost difference, so the behavioural
sharpness of a dispersion value depends on the units and size of the network's costs. One ``mu`` on
Eastern-Massachusetts, whose demand-weighted mean free-flow trip costs 0.38, is thirty times less sharp
than the same ``mu`` on Anaheim, where it costs 11.9. Cross-network grids are therefore stated in

    tau = mu * cbar,

where ``cbar`` is the demand-weighted mean free-flow origin-destination shortest-path cost: what the
choice model literally acts on, computable from the data before any equilibrium, and not sensitive to
one long trip the way the maximum would be. Mean link cost was rejected because it ignores path length,
and congested cost because it depends on the answer (memory `design_tau_grid_2026_06_10`).
"""
from __future__ import annotations

import numpy as np

from .network import Topology
from .shortestpath import potentials

__all__ = ["cbar", "mu_for", "tau_of"]


def cbar(topo: Topology, fft: np.ndarray, od: np.ndarray) -> float:
    """Demand-weighted mean free-flow shortest-path cost over the demanded origin-destination pairs.

    Shortest paths are taken under the same destination rule the supports use, so a pair whose only
    free-flow route transits a forbidden centroid counts the legal route. A pair with no legal route is
    unreachable and is left out, as the pre-flight reports it separately.
    """
    potential = potentials(topo, np.asarray(fft, dtype=np.float64))
    origins = potential[:topo.n_zones, :]
    demanded = od > 0.0
    reachable = demanded & np.isfinite(origins)
    weight = od[reachable]
    if weight.sum() <= 0.0:
        raise ValueError("no demanded origin-destination pair has a finite free-flow cost")
    return float(np.dot(origins[reachable], weight) / weight.sum())


def mu_for(tau: float, scale: float) -> float:
    """The dispersion that gives sharpness ``tau`` on a network of scale ``cbar``."""
    return float(tau) / float(scale)


def tau_of(mu: float, scale: float) -> float:
    """The sharpness a dispersion has on a network of scale ``cbar``."""
    return float(mu) * float(scale)
