# ES-SUE: Stochastic User Equilibrium with Endogenous Efficient Subnetworks

Reference implementation and reproduction repository for *Endogenous Efficient Subnetworks in Stochastic User Equilibrium: Consistency, Phase Structure and Certification*.

Dial's efficient subnetwork contains links along which the cost-to-destination potential strictly decreases. In congested assignment, this subnetwork can change as link costs change. When ordinary links have equal endpoint potentials, their inclusion can also be set-valued, subject to the requirement that each support remains acyclic and feasible for the demand.

ES-SUE studies the resulting equilibrium problem. It provides a two-phase computational method, a search procedure for support mixtures, and an independent certificate that checks candidate flows against the equilibrium definition. A small residual from a fixed-support solve is not, by itself, evidence of equilibrium.

## Quick start

Install the package and its optional acceleration, plotting and development dependencies.

```sh
python -m pip install -e ".[fast,figures,dev]"
```

Fetch the benchmark networks, then run the tests.

```sh
python reproduction/tools/fetch_networks.py
python tests/run_tests.py
```

Reproduce the exhibits that fit within a few minutes, validate the stored results, and rebuild the paper's tables.

```sh
make reproduce
python reproduction/tools/validate_results.py --strict
python reproduction/tools/build_tables.py
```

The reproduction scripts document the computational requirements of individual exhibits. Some larger runs exceed the available computational budget and do not produce certified equilibria.

`numba` is optional. When it is unavailable, the package can use pure-Python implementations of the compiled kernels. The test suite and continuous-integration configuration cover the supported execution paths.

## Repository structure

```text
src/endogenous_sue/       Model, solver and certificate
  config                  Solver settings and experiment configuration
  tntp, corpus            Benchmark network readers and corpus definitions
  network, costs          Network representation and link costs
  shortestpath            Cost-to-destination potentials
  subnetwork              Efficient-support construction
  loading                 Recursive-logit loading on acyclic supports
  equilibrium             Two-phase solver and support-mixture search
  certificate             Independent equilibrium checks
  witness                 Five-node non-existence witness
  tied/                   Support ties, mixture atoms and face search

reproduction/
  exhibits/               Scripts for the paper's exhibits
  tools/                  Data retrieval, result validation and table building
  cluster/                Slurm scripts for computational sweeps

results/
  reproduce/              Stored records for the reported experiments
  held_out/               Records for the prospective run on reserved networks
  tables/                 Generated LaTeX tables and numerical macros
  figures/                Figures used in the paper

tests/                    Test suite
docs/                     Data sources, result schema and limitations
data/                     Supporting data and files
```

## The study

The paper compares two supports for recursive-logit assignment on Dial's efficient subnetwork: the support built once at free-flow cost, as in common practice, and the support rebuilt at the equilibrium cost, which is endogenous. Both are solved on eight benchmark networks at eight values of a dimensionless sharpness, tau = 1, 2, 5, 10, 20, 50, 100 and 200, which is sixty-four cells. On every cell the study also solves path-based logit on generated route sets, full-graph recursive logit wherever that model is well posed, and the deterministic user equilibrium, which is the limit both models are measured against.

| exhibit | what it records | records |
| ------- | --------------- | ------- |
| `consistency` | every model on every cell, the distances between them, and their wall times | `results/reproduce/consistency/` |
| `certificate_tau` | the exact route's certificate on every cell | `results/reproduce/certificate_tau/` |
| `regimes` | the margins and ties of the user equilibrium on each network | `results/reproduce/regimes/` |
| `screen` | where full-graph recursive logit is well posed, on every valid network | `results/reproduce/screen.jsonl` |
| `sensitivity` | path-based logit against the size of its route set | `results/reproduce/sensitivity/` |
| `scale` | both supports on Berlin-Center, a network of 28,376 links | `results/reproduce/scale/` |
| `scale_trace` | the support the practical route holds on the way to its answer, on Berlin-Center and Chicago-Sketch | `results/reproduce/scale_trace/` |

Every cell, grid and network of these exhibits is declared once, in `src/endogenous_sue/config.py`, and `reproduction/tools/cells.py` resolves a cluster job's cell from those declarations.

See `reproduction/README.md` for the commands and computational requirements associated with each exhibit. See `docs/known_limitations.md` for the conditions under which the method and its results should be interpreted.

## Model and solver

### The equilibrium problem

In a fixed-support stochastic user equilibrium, recursive-logit loading takes place on a specified collection of acyclic, destination-specific supports. In an endogenous-support equilibrium, the supports must also be admissible under the costs generated by the resulting flow.

These requirements need not be satisfied by a single strict support. At an eligibility tie, the relaxed formulation permits a convex combination of recursive-logit loadings over admissible support resolutions. The mixture must still reproduce the returned flow at its own realised cost.

### Phase 1: Support identification

Phase 1 updates the efficient supports using a running average of congested costs while loading is evaluated at the current costs. Averaging the costs used to determine support is intended to reduce support oscillation during identification.

Under the conditions stated in the paper, including a positive gap from the eligibility boundary large enough relative to the hysteresis band, support identification stabilises in finite time. This is a conditional result, not a general guarantee for every run.

Phase 1 identifies a support; it does not establish that the resulting flow is an equilibrium. The implementation monitors support stability and applies its configured stopping criteria. If an iteration or computational budget is exhausted, the run is reported as incomplete rather than as a converged solution.

The contrast with rebuilding supports from instantaneous costs is examined in `reproduction/exhibits/convergence.py`.

### Phase 2: Fixed-support solve and tie resolution

Phase 2 solves the fixed-point problem on the identified support. A small residual here establishes agreement with that fixed-support problem, not necessarily with the endogenous-support equilibrium definition.

Where support inclusion is set-valued, the solver also searches for admissible support mixtures. The nested-support parameterisation and simplicial face search are computational search strategies, not general guarantees that a valid mixture will be found. Candidate mixtures are checked against the original relaxed-equilibrium definition.

## Why independent certification matters

The equilibrium definition depends on the support induced by the returned flow's own cost. A solver can therefore report a small residual on its frozen support while the returned flow fails the endogenous-support equilibrium conditions.

For example, the following call checks a flow as a strict equilibrium, without supplying a support mixture.

```python
from endogenous_sue import corpus, solve
from endogenous_sue.certificate import certify

net, od = corpus.load("SiouxFalls")
equilibrium = solve(net, od, mu=1.0)

print(equilibrium.residual)  # Residual on the solver's frozen support

strict_check = certify(net, od, 1.0, equilibrium.x)
print(strict_check.certified)
```

A failed strict check does not, by itself, imply that the flow cannot be part of a relaxed equilibrium. When a mixture is required, it is passed as the fifth argument: a list of `(destination, support_mask, weight)` entries, where `support_mask` is a boolean array over links and the weights for each destination sum to one. `reproduction/exhibits/certificate_sweep.py` reconstructs one from a stored record and is the reference consumer.

The certificate is independent of the solver's internal residual. It checks the returned candidate against the equilibrium conditions, including:

* **Support admissibility:** every positive-weight support satisfies the efficient-support conditions at the returned cost.
* **Mixture consistency:** the weighted recursive-logit loadings reconstruct the candidate flow.
* **Demand conservation:** the reconstructed flow satisfies the required conservation conditions.

The conservation diagnostic and the loading-on-own-support checks expose different potential problems. Neither should be replaced by a small frozen-support residual.

In the reported computational sweep, many candidates have frozen-support residuals below `1e-8` but do not pass the corresponding endogenous-support checks. Certification is therefore part of the method's output assessment, not just a post-processing statistic.

## Results and provenance

The `results/` directory stores records for the reported experiments. Records include run configuration and provenance information: the package version, platform, timestamp, resolved run arguments, gate revision and the full solver settings. Where a record refers to a stored flow, it also records that file's digest. The schema carries a `commit` field as well, but it is null on every deposited record, because the reported runs executed on a cluster tree deployed by file copy with no git metadata; `docs/result_schema.md` defines every field and `docs/known_limitations.md` explains the gap.

Run the strict validator before rebuilding the paper's tables.

```sh
python reproduction/tools/validate_results.py --strict
python reproduction/tools/build_tables.py
```

The validator checks result consistency and reports incomplete coverage and runs that stopped at computational limits. A partial sweep should not be interpreted as complete, and a run without a certified candidate should not be reported as a certified equilibrium.

The generated tables and figures are stored under `results/tables/` and `results/figures/`. The reproduction scripts specify which stored records contribute to each exhibit.

## Scope and limitations

ES-SUE is an equilibrium formulation, a solver and a certification framework built around recursive-logit loading on acyclic, destination-specific supports. The practical route, support identification followed by one fixed-support solve, returns a flow on every cell of the study, in seconds on the smaller networks and in minutes on Chicago-Sketch. The exact route certifies an equilibrium through an explicit support mixture.

Where the exact route does not finish within its declared budget, the cell has no verdict. That describes the computational limits of the current implementation and does not establish non-existence of an equilibrium.

The paper's non-existence result is established by a finite witness network. Conversely, failure to find or certify an equilibrium on another network is not a non-existence result.

The full-graph comparison is empirical and is performed only where the relevant global spectral feasibility screen permits it. It is not an approximation-rate guarantee.

See [`docs/known_limitations.md`](docs/known_limitations.md) for details on the solver's guarantees, search procedures, computational budgets and unresolved limitations.

## Documentation

| Resource                                           | Contents                                                                        |
| -------------------------------------------------- | ------------------------------------------------------------------------------- |
| [`docs/`](docs/)                                   | Result schema, data sources, support-mixture requirements and known limitations |
| [`reproduction/README.md`](reproduction/README.md) | Instructions and computational requirements for reproducing each exhibit        |
| [`CHANGELOG.md`](CHANGELOG.md)                     | Release history                                                                 |
| [`CONTRIBUTING.md`](CONTRIBUTING.md)               | Bug reports and contributions                                                   |
| [`CITATION.cff`](CITATION.cff)                     | Citation metadata                                                               |

## Citing

See [`CITATION.cff`](CITATION.cff) for the recommended citation.

## Licence and data

The code is released under the MIT Licence. See [`LICENSE`](LICENSE).

Benchmark networks are third-party data and are not redistributed by this repository. Their sources and access instructions are documented in [`docs/data_sources.md`](docs/data_sources.md).
