# Changelog

Notable changes to the released artifact. The format follows [Keep a Changelog](https://keepachangelog.com/1.1.0/),
and this project uses [semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] — the revised study, November 2026

### Added
- A dimensionless sharpness, `tau = mu * cbar`, and the study's grid over it (`config.TAU_GRID`), with
  `src/endogenous_sue/sharpness.py` resolving a cell's sensitivity from the network's own scale.
- The comparison of the two supports with every other model on the same 64 cells
  (`reproduction/exhibits/consistency.py`): path-based logit on generated route sets
  (`pathbased.py`), full-graph recursive logit where it is well posed, and the deterministic user
  equilibrium as the anchor (`deterministic.py`).
- The exact route's certificate on the same cells (`certificate_tau.py`), the regime table
  (`regimes.py`), the free-flow screen on every valid network (`screen.py`), the tie inventory of the
  certified flows (`inventory.py`), and a sensitivity of path-based logit to its route set.
- The scale exhibit on Berlin-Center, 28,376 links (`scale.py`), and the trace of support
  identification on it and on Chicago-Sketch (`scale_trace.py`).
- Their records under `results/reproduce/`, the Slurm scripts that ran them
  (`reproduction/cluster/single.slurm`, `tests.slurm`), and tests for each exhibit.

### Changed
- The table and figure builders cover the new exhibits. Figures use the authors' standing palette,
  and the authors' model is marked "(ours)" in every comparison figure and table.
- The certificate against the full-graph model bounds the product gap by the entropy gap alone.
- The exclusion margin counts tied links, and the rows it enters carry `margin_revision`.

## [1.0.0] — 2026-09-24

First public release, accompanying the submitted manuscript.

### Added
- The method, under `src/endogenous_sue/`: the two-phase solver and its inclusion scheme, the
  set-valued tied branch with its face ladder and guaranteed simplicial core, and a solver-independent
  certificate that tests a returned flow against the definition.
- One script per exhibit under `reproduction/exhibits/`, and the canonical results they produced under
  `results/reproduce/` and `results/held_out/`. Every record carries the package version, the commit, the
  platform, the resolved run arguments, the gate revision and the full solver settings.
- A prospective held-out evaluation on four networks the method was not developed against, under a
  protocol written and frozen before the run (`docs/held_out_protocol.md`).
- `reproduction/tools/validate_results.py`, which refuses to mix result vintages and compares every
  generated macro the manuscript declares against what the table builder emits.
