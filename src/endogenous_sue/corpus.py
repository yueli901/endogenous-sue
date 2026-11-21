"""Access to the benchmark networks.

Networks are the TNTP files of the Transportation Networks for Research repository, which is not
redistributed with this package. ``reproduction/tools/fetch_networks.py`` clones it at the commit pinned in
:mod:`endogenous_sue.config`. Set ``ENDOGENOUS_SUE_DATA`` to use an existing clone.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import DATA_ROOT, DEDICATED_CENTROID_NETWORKS, NETWORKS, ZERO_COST_THROUGH_LINK_COST
from .tntp import read_network

__all__ = ["available", "paths", "load", "load_with_through_cost", "select",
           "zero_cost_through_links"]


def available() -> list[tuple[str, Path, Path]]:
    """Every directory under the data root holding both a network and a trips file."""
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(
            f"network data not found at {DATA_ROOT}. Run reproduction/tools/fetch_networks.py to clone "
            f"it at the pinned commit, or set ENDOGENOUS_SUE_DATA to an existing clone.")
    found = []
    for directory in sorted(p for p in DATA_ROOT.iterdir() if p.is_dir() and not p.name.startswith("_")):
        networks = sorted(directory.glob("*_net.tntp"))
        trips = [t for t in sorted(directory.glob("*_trips*.tntp")) if t.suffix != ".zip"]
        if networks and trips:
            found.append((directory.name, networks[0], trips[0]))
    return found


def paths(name: str) -> tuple[Path, Path]:
    """The network and trips file of one benchmark, by directory name."""
    for found_name, network, trips in available():
        if found_name == name:
            return network, trips
    raise KeyError(f"network {name!r} not found under {DATA_ROOT}")


def load(name: str, fft_floor: float = 0.0) -> tuple[dict, np.ndarray]:
    """Read one network by name. Returns the network dictionary and the demand matrix.

    A network of `config.DEDICATED_CENTROID_NETWORKS` is read with its zones as dedicated centroids,
    so that transit through a foreign zone is blocked whatever its header says.
    """
    network_path, trips_path = paths(name)
    net, od = read_network(network_path, trips_path, fft_floor=fft_floor)
    if name in DEDICATED_CENTROID_NETWORKS:
        net = dict(net, first_thru=int(net["n_zones"]) + 1)
    return net, od


def zero_cost_through_links(net: dict) -> np.ndarray:
    """Links joining two nodes that are not zones whose free-flow cost is exactly zero.

    Node numbers in the network dictionary start at one and the zones come first, so a through node is
    one numbered above the zone count.
    """
    n_zones = int(net["n_zones"])
    return ((np.asarray(net["tail"]) > n_zones) & (np.asarray(net["head"]) > n_zones)
            & (np.asarray(net["fft"], dtype=float) == 0.0))


def load_with_through_cost(name: str, cost: float = ZERO_COST_THROUGH_LINK_COST
                           ) -> tuple[dict, np.ndarray]:
    """Read one network with every zero-cost through link given ``cost``: the scale exhibit's convention.

    On a network without such links this returns the network unchanged.
    """
    net, od = load(name)
    zero = zero_cost_through_links(net)
    if zero.any():
        fft = np.array(net["fft"], dtype=float)
        fft[zero] = cost
        net = dict(net, fft=fft)
    return net, od


def select(names: str | None = None, max_links: int | None = None) -> list[str]:
    """Resolve a comma-separated selection against what is available, in the order of ``NETWORKS``."""
    present = {name for name, _, _ in available()}
    if names:
        chosen = [name.strip() for name in names.split(",")]
        missing = [name for name in chosen if name not in present]
        if missing:
            raise KeyError(f"not found under {DATA_ROOT}: {', '.join(missing)}")
    else:
        chosen = [name for name in NETWORKS if name in present]
    if max_links is not None:
        chosen = [name for name in chosen if len(load(name)[0]["tail"]) <= max_links]
    return chosen
