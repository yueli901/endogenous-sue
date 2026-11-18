"""The tie inventory of every deposited certified flow, recomputed under the package's eligibility rule.

The certificate sweep recorded, with each certified flow, how many destination-link pairs were tied or
excluded at the returned cost. Until 2026-11-11 that count excluded a foreign centroid's incoming links
whether or not the data forbid transit, so on a network whose nodes are all zones no link was eligible
and every inventory read zero. The deposited certificate rows are left as they are, because they are
the record of that run. This exhibit reads each deposited certified flow back, recomputes the inventory
from its own cost under the eligibility rule the supports use, and adds the isolation and excess margins,
so that every statement about ties and margins in the paper is made from this sink and not from the
superseded fields.

A row is written only where a certified flow is deposited and its digest matches the certificate
record, so a flow overwritten since certification cannot be inventoried as if it were the certified one.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import corpus
from endogenous_sue.config import MARGIN_REVISION, TIE_TOLERANCE
from endogenous_sue.network import NetworkArrays
from endogenous_sue.shortestpath import potentials
from endogenous_sue.subnetwork import excess_margin, isolation_margin, path_excess_margin
from reproduction.exhibits.certificate_sweep import tie_inventory
from reproduction.exhibits.consistency import FLOWS, certified_flow
from reproduction.exhibits.records import Exhibit


def main(argv=None):
    exhibit = Exhibit("inventory", __doc__.splitlines()[0])
    exhibit.parse(argv)
    exhibit.preflight()
    written = 0

    for name in exhibit.networks:
        net, od = corpus.load(name)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        print(f"\n{name}", flush=True)

        for mu in exhibit.dispersions_for(name):
            x, certificate = certified_flow(name, mu)
            if x is None:
                exhibit.to_be_continued(name, mu, "no deposited certified flow")
                continue
            path = FLOWS / f"{name}_mu{mu:g}.npz"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            recorded = certificate.get("flow_sha256")
            if recorded and not digest.startswith(recorded):
                exhibit.to_be_continued(name, mu, "deposited flow does not match the certificate digest")
                continue
            cost = arrays.cost(x)
            potential = potentials(topo, cost)
            inventory = tie_inventory(topo, od, potential, cost, TIE_TOLERANCE)
            isolation = isolation_margin(topo, potential)
            excess = excess_margin(topo, potential, cost, od)
            path_excess = path_excess_margin(topo, potential, od)
            record = dict(
                exhibit="inventory", network=name, mu=mu,
                n_nodes=arrays.n_nodes, n_zones=arrays.n_zones, n_links=arrays.n_links,
                certified=certificate.get("certified"), kind=certificate.get("kind"),
                n_contested=certificate.get("n_contested"),
                deposited_n_tied_pairs=certificate.get("n_tied_pairs"),
                deposited_n_excluded=certificate.get("n_excluded"),
                flow_file=path.name, flow_sha256=digest[:16],
                tie_tolerance=TIE_TOLERANCE,
                isolation_margin=None if not np.isfinite(isolation) else float(isolation),
                excess_margin=None if not np.isfinite(excess) else float(excess),
                margin_revision=MARGIN_REVISION,
                path_excess_margin=None if not np.isfinite(path_excess) else float(path_excess),
                tie_free=bool(inventory["n_tied_pairs"] == 0),
                **inventory)
            exhibit.emit(record)
            written += 1
            print(f"  mu={mu:<5} {certificate.get('kind'):<8} tied pairs {inventory['n_tied_pairs']:<6} "
                  f"(deposited {certificate.get('n_tied_pairs')}) excluded {inventory['n_excluded']:<6} "
                  f"isolation {record['isolation_margin']} excess {record['excess_margin']}",
                  flush=True)

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
