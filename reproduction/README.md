# Reproduction

| directory | contents |
|---|---|
| [`exhibits/`](exhibits/) | one script per exhibit, each writing one record set under `results/reproduce/` |
| [`tools/`](tools/) | fetching the networks, validating the records, building the tables and the figures |
| [`cluster/`](cluster/) | the Slurm scripts the long exhibits ran with |

## Running an exhibit

Every exhibit takes the same arguments. With none it runs every cell it declares in
`endogenous_sue.config.EXHIBIT_CELLS`, appending to `results/reproduce/<exhibit>.jsonl` and skipping the
cells already in that file. Most deposited record sets hold one file per cell under
`results/reproduce/<exhibit>/`, so a reproduction is written elsewhere with `--out` and compared with them.

```sh
python reproduction/exhibits/consistency.py --networks SiouxFalls --dispersions 10 --out scratch.jsonl
```

`--networks` and `--dispersions` select within the declared cells (a sharpness for the exhibits keyed by
sharpness), `--out` writes elsewhere, `--checkpoint-dir` keeps resumable state, `--time-budget` stops cleanly
before a wall-clock limit, and `--setting NAME=VALUE` overrides one solver setting. `--help` lists the rest.

## The exhibits

| record set | exhibit | what it holds | wall time |
|---|---|---|---|
| `witness` | `witness.py` | the exhaustive enumeration of the five-node witness | seconds |
| `witness_certified` | `witness_certified.py` | every candidate support of the witness in 50-digit and interval arithmetic | about a minute on one core |
| `screen` | `screen.py` | the free-flow screen of the full-graph model on every network, thirteen sharpness values | minutes, no equilibrium is solved |
| `consistency` | `consistency.py` | every model on the 64 cells of the design, with distances and wall times | seconds per cell on the smaller networks, 4 to 47 minutes on a Chicago-Sketch cell |
| `certificate_tau` | `certificate_tau.py` | the exact route on the 64 cells | seconds to minutes on a strict cell, up to hours on a relaxed one |
| `exact_timing` | `exact_timing.py` | the exact route timed after the kernels are compiled, on its short cells | under ten minutes per cell |
| `regimes` | `regimes.py` | the margins and ties of the user equilibrium, beside the certificate and the screen | minutes |
| `sensitivity` | `consistency.py --pathbased-k K`, with `--out` into `sensitivity/` | path-based logit against the size of its route set, for each K of `config.SENSITIVITY_K` | seconds |
| `pathbased_cg` | `pathbased_cg.py` | path-based logit by column generation on the 64 cells | seconds on the smaller networks |
| `restricted_ue` | `restricted_ue.py` | the user equilibrium restricted to the free-flow support | seconds to minutes, about two hours on Berlin-Center |
| `budget_trace` | `budget_trace.py` | accuracy against wall time on the 64 cells, for two stopping rules | minutes, up to about an hour on a Chicago-Sketch cell |
| `scale` | `scale.py` | both supports on Berlin-Center, 28,376 links, at tau 200 | hours: support identification settles after 52,011 iterations |
| `scale_trace` | `scale_trace.py` | the support the loop holds on the way, on the scale cell and on Chicago-Sketch at tau 200 | about three hours on the scale cell, eight minutes on Chicago-Sketch |
| `certificate_sweep` | `certificate_sweep.py` | the exact route on the raw dispersion grid, with the certified flows in `flows/` | seconds per cell typically, up to ten hours on the widest face |
| `inventory` | `inventory.py` | the tie inventory of every deposited certified flow | minutes, no equilibrium is solved |
| `solution_set` | `solution_set.py` | the tie-break diameter of the equilibrium set and the isolation radius | two two-phase solves per cell |
| `convergence` | `convergence.py` | the support rules compared, and the two phases timed | seconds per cell typically |

The deterministic user equilibrium of each network, the anchor of the comparison, is computed by
`deterministic.py` on first use and kept in `results/reproduce/ue/`, and the path sets are kept in
`results/reproduce/paths/`.

## Validating and rebuilding

`tools/validate_results.py` checks every record set: one gate and comparator revision per file, one set of
solver settings, convergence, coverage of the declared cells, and the digests of the deposited flows.
`tools/build_tables.py` prints the table bodies and the numerical macros, and `tools/build_figures.py`
writes the figures to `results/figures/`.
