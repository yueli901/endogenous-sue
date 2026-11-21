"""Compare the two readings of a network declared to have dedicated centroids, at every deposited flow.

`config.DEDICATED_CENTROID_NETWORKS` reads a network's zones as dedicated centroid nodes although its
header permits transit, which blocks transit through a foreign zone. The declaration rests on a claim
about the network: every zone is joined to one road node only, so a route through a foreign zone returns
to the node it left, and blocking transit changes no shortest-path cost, no support and no loading. This
tool tests the claim where it matters, at the free-flow cost, at the deterministic equilibrium and at
every certified flow the study deposited for the network. At each cost it compares the potentials, the
strict support of every demanded destination, the loading on those supports, the tie inventory, the
isolation margin, the smallest gap over excluded pairs and the strict certificate's verdict. The
smallest routing excess (the paper's exclusion margin, ``excess_margin``) is expected to differ,
because under the header's reading it counts the zero-cost connectors into foreign zones, each with
routing excess zero, and it is printed beside the rest. Exit status one if anything else differs.

    python reproduction/tools/check_transit_reading.py
    python reproduction/tools/check_transit_reading.py --networks Chicago-Sketch
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import corpus
from endogenous_sue.certificate import certify
from endogenous_sue.config import DEDICATED_CENTROID_NETWORKS, TIE_TOLERANCE
from endogenous_sue.loading import load
from endogenous_sue.network import NetworkArrays
from endogenous_sue.sharpness import cbar, mu_for
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import active_for_dest, excess_margin, exclusion_margin, isolation_margin
from endogenous_sue.tntp import read_network
from reproduction.exhibits.certificate_sweep import tie_inventory
from reproduction.exhibits.records import RESULTS

#: Potentials agree to this relative tolerance. The two readings run the same shortest-path search on
#: graphs that differ only in links no shortest path uses, so the agreement is exact in practice.
POTENTIAL_TOLERANCE = 1e-12


def deposited(name: str, scale: float):
    """The flows to test: label, flow and dispersion. The anchor and the certified flows."""
    found = []
    anchor = RESULTS / "ue" / f"{name}.npz"
    if anchor.is_file():
        with np.load(anchor) as stored:
            found.append(("user equilibrium", np.asarray(stored["x"], dtype=float), None))
    for path in sorted((RESULTS / "flows").glob(f"{name}_*.npz")):
        match = re.fullmatch(rf"{re.escape(name)}_(mu|tau)([0-9.]+)", path.stem)
        if match is None:
            continue
        value = float(match.group(2))
        mu = value if match.group(1) == "mu" else mu_for(value, scale)
        with np.load(path) as stored:
            key = "x" if "x" in stored.files else stored.files[0]
            found.append((path.stem, np.asarray(stored[key], dtype=float), mu))
    return found


def compare(name: str) -> bool:
    network_path, trips_path = corpus.paths(name)
    header_net, od = read_network(network_path, trips_path)
    declared_net, declared_od = corpus.load(name)
    assert np.array_equal(od, declared_od), "the two readings must share the demand"
    readings = {}
    for label, net in (("header", header_net), ("declared", declared_net)):
        arrays = NetworkArrays.from_dict(net)
        readings[label] = (net, arrays, arrays.topology())
    _, arrays, topo_h = readings["header"]
    _, _, topo_d = readings["declared"]
    print(f"\n{name}: no_thru {topo_h.no_thru} under the header, {topo_d.no_thru} as declared")
    scale = cbar(topo_d, arrays.fft, od)
    demanded = [d for d in range(arrays.n_zones) if od[:, d].sum() > 0.0]
    flows = [("free flow", None, mu_for(10.0, scale))] + deposited(name, scale)
    agree = True
    for label, x, mu in flows:
        cost = arrays.fft if x is None else arrays.cost(x)
        mu = mu_for(10.0, scale) if mu is None else mu
        p_h, p_d = potentials(topo_h, cost), potentials(topo_d, cost)
        same_finite = bool(np.array_equal(np.isfinite(p_h), np.isfinite(p_d)))
        finite = np.isfinite(p_h) & np.isfinite(p_d)
        scale_p = np.maximum(1.0, np.abs(p_h[finite]))
        potential_gap = float(np.max(np.abs(p_h[finite] - p_d[finite]) / scale_p)) if finite.any() else 0.0
        support_moved = 0
        for d in demanded:
            support_moved += int(np.count_nonzero(active_for_dest(topo_h, p_h[:, d], d)
                                                  != active_for_dest(topo_d, p_d[:, d], d)))
        y_h, y_d = load(topo_h, od, mu, cost, p_h), load(topo_d, od, mu, cost, p_d)
        loading_gap = float(np.max(np.abs(y_h - y_d)) / max(np.max(np.abs(y_h)), 1e-30))
        ties_h = tie_inventory(topo_h, od, p_h, cost, TIE_TOLERANCE)
        ties_d = tie_inventory(topo_d, od, p_d, cost, TIE_TOLERANCE)
        tie_keys = ("n_tied_pairs", "n_tied_links", "n_excluded")
        ties_same = all(ties_h.get(key) == ties_d.get(key) for key in tie_keys)
        iso_h, iso_d = isolation_margin(topo_h, p_h), isolation_margin(topo_d, p_d)
        iso_same = bool(iso_h == iso_d or (not np.isfinite(iso_h) and not np.isfinite(iso_d)))
        ex_h, ex_d = exclusion_margin(topo_h, p_h, od), exclusion_margin(topo_d, p_d, od)
        ex_same = bool(ex_h == ex_d or (not np.isfinite(ex_h) and not np.isfinite(ex_d)))
        rx_h, rx_d = excess_margin(topo_h, p_h, cost, od), excess_margin(topo_d, p_d, cost, od)
        verdict = ""
        verdict_same = True
        if x is not None and mu is not None:
            v_h = certify(readings["header"][0], od, mu, x)
            v_d = certify(readings["declared"][0], od, mu, x)
            verdict_same = (bool(v_h.certified) == bool(v_d.certified)
                            and getattr(v_h, "kind", None) == getattr(v_d, "kind", None))
            verdict = (f" strict certificate {bool(v_h.certified)}/{bool(v_d.certified)} "
                       f"({getattr(v_h, 'reason', None)} | {getattr(v_d, 'reason', None)})")
        ok = (same_finite and potential_gap <= POTENTIAL_TOLERANCE and support_moved == 0
              and loading_gap <= POTENTIAL_TOLERANCE and ties_same and iso_same and ex_same
              and verdict_same)
        agree &= ok
        print(f"  {label:22s} {'same' if ok else 'DIFFERENT'}: potentials {potential_gap:.1e} "
              f"(finite pattern {'same' if same_finite else 'differs'}), support links moved "
              f"{support_moved}, loading {loading_gap:.1e}, ties "
              f"{[ties_h.get(k) for k in tie_keys]} / {[ties_d.get(k) for k in tie_keys]}, "
              f"isolation {iso_h:.3e} / {iso_d:.3e}, excluded gap {ex_h:.3e} / {ex_d:.3e}, "
              f"routing excess (expected to differ) {rx_h:.3e} / {rx_d:.3e}{verdict}",
              flush=True)
    return agree


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--networks", default=",".join(DEDICATED_CENTROID_NETWORKS))
    args = parser.parse_args(argv)
    names = [name.strip() for name in args.networks.split(",") if name.strip()]
    results = [compare(name) for name in names]
    print("\nevery reading agrees" if all(results) else "\nTHE READINGS DIFFER", flush=True)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
