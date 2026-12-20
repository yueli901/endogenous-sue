# ES-SUE: stochastic user equilibrium with endogenous efficient subnetworks

Code and results for *Stochastic User Equilibrium with Endogenous Efficient Subnetworks*,
by Yue Li, Shujuan Chen, Yushi Tang and Ying Jin.

Dial's efficient subnetwork holds the links along which the cost to a destination strictly decreases.
Under congestion it is a function of the flow, and at a tie it is set-valued. `endogenous_sue` solves the
equilibrium that follows, by a practical route (support identification and one fixed-support solve) and
an exact route (an inclusion scheme and a tied-face solver), and certifies a returned flow against the
equilibrium definition at its own cost.

## Install

```sh
python -m pip install -e ".[fast,figures,witness,dev]"
python reproduction/tools/fetch_networks.py
python tests/run_tests.py
```

`fast` adds numba, `figures` matplotlib, `witness` mpmath for the certified five-node witness, and `dev`
pytest and ruff. `fetch_networks.py` clones the benchmark networks at the pinned commit.

## Use

```python
from endogenous_sue import corpus, solve
from endogenous_sue.certificate import certify

net, od = corpus.load("SiouxFalls")
equilibrium = solve(net, od, mu=5.0)
certificate = certify(net, od, 5.0, equilibrium.x)
print(certificate.certified, certificate.kind)   # True strict
```

`certify` takes the network, the demand, the dispersion and the flow, and optionally a mixture of
`(destination, support_mask, weight)` entries for a relaxed equilibrium.

## Reproduce the paper

The records of every reported experiment are in `results/reproduce/`. The tables, the numerical macros and
the ten figures are rebuilt from them:

```sh
python reproduction/tools/validate_results.py --strict
python reproduction/tools/build_tables.py > results/tables/generated_tables.tex
python reproduction/tools/build_figures.py
```

[`reproduction/README.md`](reproduction/README.md) gives the exhibit behind each record set, its command and
its cost. Every cell, grid and network is declared once, in `src/endogenous_sue/config.py`.

## Layout

```text
src/endogenous_sue/   the model, the solvers and the certificate
reproduction/
  exhibits/           one script per exhibit, each writing one record set
  tools/              data retrieval, validation, tables and figures
  cluster/            the Slurm scripts the long exhibits ran with
results/
  reproduce/          the records and the deposited flows
  tables/             the generated table bodies and macros
  figures/            the paper's figures
tests/                the test suite
docs/                 data sources, record schema, the tied-face record, vocabulary
```

## Meet the author

Built by **Yue Li**, a researcher in urban data science and AI at the University of Cambridge. Papers, code, talks and demos are collected at **[yueli.dev](https://yueli.dev)**.

Project page: [yueli.dev/projects/es-sue](https://yueli.dev/projects/es-sue/)

## Citation and licence

Citation metadata is in [`CITATION.cff`](CITATION.cff). The code is released under the MIT licence
([`LICENSE`](LICENSE)). The benchmark networks are third-party data and are fetched rather than
redistributed ([`docs/data_sources.md`](docs/data_sources.md)).
