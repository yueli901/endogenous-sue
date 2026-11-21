"""The free-flow screen: where the full-graph comparator is well posed, network by network.

One spectral radius per network and sharpness at free-flow cost, under the destination rule the supports
use, over a grid fine enough to locate the smallest sharpness at which the full-graph recursive-logit
model is well posed. No equilibrium is solved. The global radius, over every link, and the
blocked-transit sensitivity are recorded beside it, so the three can be compared on every network.

The quantity the theory is stated with is the rule radius at free-flow cost: below one, the full-graph
equilibrium exists with unique costs (the proposition on the full-graph model), and the smallest grid
sharpness where that holds is the full-graph threshold reported per network.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from endogenous_sue import corpus
from endogenous_sue.config import COMPARATOR_REVISION
from endogenous_sue.network import NetworkArrays
from reproduction.exhibits.comparator import screen
from reproduction.exhibits.records import Exhibit


def main(argv=None):
    exhibit = Exhibit("screen", __doc__.splitlines()[0])
    exhibit.parse(argv)
    exhibit.preflight()
    written = 0

    for name in exhibit.networks:
        net, od = corpus.load(name)
        arrays = NetworkArrays.from_dict(net)
        topo = arrays.topology()
        print(f"\n{name}  no_thru={topo.no_thru} zero_dep_conn={topo.zero_dep_conn}", flush=True)
        through = (arrays.tail >= arrays.n_zones) & (arrays.head >= arrays.n_zones)
        smallest_cost = float(arrays.fft[through].min()) if through.any() else float(arrays.fft.min())

        for mu in exhibit.dispersions_for(name):
            started = time.perf_counter()
            result = screen(arrays, topo, od, arrays.fft, mu)
            exhibit.emit(dict(
                exhibit="screen", network=name, mu=mu,
                n_nodes=arrays.n_nodes, n_zones=arrays.n_zones, n_links=arrays.n_links,
                no_thru=bool(topo.no_thru), zero_dep_conn=bool(topo.zero_dep_conn),
                first_thru=arrays.first_thru, smallest_through_cost=smallest_cost,
                seconds=time.perf_counter() - started,
                comparator_revision=COMPARATOR_REVISION, **result))
            written += 1
            no_transit = result["radius_no_transit"]
            print(f"  mu={mu:<5} global={result['radius_global']:.4f} "
                  f"rule={result['radius_rule']:.4f} "
                  f"no-transit={'n/a' if no_transit is None else format(no_transit, '.4f')} "
                  f"{'well posed' if result['well_posed'] else 'ILL POSED'} "
                  f"({result['screen_rule']})", flush=True)

    return exhibit.done(written)


if __name__ == "__main__":
    raise SystemExit(main())
