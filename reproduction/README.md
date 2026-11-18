# Reproduction

Everything needed to regenerate the paper's numbers from the code in `src/`. Three directories, by what
they do rather than by who runs them.

| directory | what is in it |
|---|---|
| [`exhibits/`](exhibits/) | one script per exhibit in the paper, named for what it produces. Each writes a sink under `results/` and nothing else |
| [`tools/`](tools/) | fetch the benchmark data, validate the stored results, build the LaTeX tables and the figures, record provenance |
| [`cluster/`](cluster/) | the Slurm scripts the reported long sweeps were dispatched with. A record of how they were run, not a portable harness |

## The short path

```sh
python -m pip install -e ".[fast,figures,dev]"
python reproduction/tools/fetch_networks.py    # benchmark networks, at the pinned commit
make reproduce                                 # the exhibits that finish in minutes
python reproduction/tools/validate_results.py --strict
python reproduction/tools/build_tables.py
```

`make reproduce` writes `results/smoke/`. That is a demonstration that the pipeline runs, not a result.
The reported numbers are in `results/reproduce/` and `results/held_out/`, which the long sweeps write.

## What costs what

| | wall time |
|---|---|
| the witness enumeration | seconds |
| one network at one dispersion, two-phase solve | seconds to minutes |
| the corpus sweep, all networks and dispersions | hours |
| the certificate sweep with the face ladder | hours to days on the largest cells |
| the held-out sweep | one 11.5-hour budget per cell, twenty cells; most exhaust it |
| the free-flow screen (`exhibits/screen.py`), every valid network, thirteen sharpness values | minutes; no equilibrium is solved |
| the consistency comparison (`exhibits/consistency.py`), the eight tier networks at eight sharpness values, 64 cells | hours; the Chicago-Sketch cells are the long ones, 4 to 47 minutes each for the practical route |
| the exact route on the same 64 cells (`exhibits/certificate_tau.py`) | seconds to minutes on a strict cell, up to hours on a relaxed one, three rounds of 11.5 hours at most |
| the regime table (`exhibits/regimes.py`), the same 64 cells | minutes: one Frank-Wolfe deterministic equilibrium per network, then a read of the certificate and screen sinks |
| the scale exhibit (`exhibits/scale.py`), Berlin-Center at tau 200 with its zero-cost through links at 1e-6 | hours: the deterministic anchor, then support identification, which settled after 52,011 iterations (6.3 hours on CSD3) |
| the trace of support identification (`exhibits/scale_trace.py`), the scale cell and Chicago-Sketch at tau 200 | about three hours on the scale cell (the loop to 20,000 iterations, with a polish at each of sixteen stages) and eight minutes on Chicago-Sketch, where the loop runs to its own stop at 10,171 iterations |

The corpus and certificate sweeps resume: re-running skips cells already recorded, keyed on the network
*and* the dispersion. The held-out sweep deliberately does not — see `docs/held_out_protocol.md`.

## Two rules that have already been broken once each

**Validate before you build.** `tools/validate_results.py` refuses a file that mixes gate revisions or
solver settings, reports partial coverage rather than letting it read as complete, names any record
that stopped on an iteration limit instead of converging, and lists the comparison arms that stopped
before their tolerance, which the tables then mark. Every failure it looks for has happened.

**`tools/splice_tables.py` needs `--only`.** Without it the tool rewrites every table whose label it
recognises, including ones whose typeset form was adjusted by hand.
