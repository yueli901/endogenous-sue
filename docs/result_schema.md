# The result records

One JSON object per line, in `results/reproduce/<sink>.jsonl` or in shards `results/reproduce/<sink>/*.jsonl`.
Fields divide into three groups: what identifies the cell, what was measured, and what identifies the code
that measured it.

## Provenance, on every row

| field | meaning |
|---|---|
| `version` | package version |
| `commit` | the commit the run was made from, with `-dirty` when the working tree differed from it, or `tree-<digest>` of the code directories for a copy that is not a git checkout |
| `gate_revision` | the revision of the centroid rules of the support, `config.GATE_REVISION` |
| `settings` | the full resolved solver settings dataclass |
| `platform`, `python`, `timestamp` | operating system, architecture, and when. The hostname is not recorded |
| `run_spec` | the resolved arguments of the run |

Rows that write or read a stored flow also carry `flow_file`, `flow_bytes` and `flow_sha256`, and the
validator checks the digest against the flow in `results/reproduce/flows/` or against
`results/reproduce/flows.manifest.json`.

`kernels_warmed`, on the rows of the exhibits that time a solve, says that one untimed fixed-support solve
of the same network compiled the kernels before the first timed call (`records.warm_kernels`). The tables
take the free-flow support's time from `budget_trace` and the exact route's time on its short cells from
`exact_timing`, whose rows all carry it.

## Certificate fields

The `certificate_sweep` sink (raw dispersion grid) and the `certificate_tau` sink (sharpness grid) record
the exact route.

| field | meaning |
|---|---|
| `certified` | outcome of the a posteriori certificate |
| `kind` | `strict`, `relaxed`, `not strict`, or `not certified` |
| `reason` | the failed certificate clause(s), empty on success |
| `n_contested` | contested destination-link pairs returned by the inclusion scheme |
| `n_tied_pairs`, `n_tied_links`, `n_excluded` | tie and exclusion inventory at the returned cost |
| `exclusion_margin` | smallest gap over excluded pairs, or null where none is defined |
| `smallest_tie_cost` | smallest cost of a tied link, or null where the returned cost is tie-free |
| `violations`, `worst_gap` | support-inclusion failures and their largest gap |
| `mixture_residual` | distance between the returned flow and the certified mixture's loading |
| `conservation_max`, `conservation_relative` | node-balance error in absolute and relative form |
| `seconds`, `cores` | the cell's own wall time, and the cores of the machine |
| `peak_rss_mb`, `peak_rss_added_mb` | the process high-water memory when the cell finished, and how much of it this cell added |
| `tied` | diagnostics from the tied-face solver: route, weights and residuals |
| `escalated_from_walk`, `face_closure_added_pairs` | whether the face was solved on the ladder entered directly after the pair walk, and the pairs that joined the face on that route because the solved cost refused them outside it |
| `unresolved` | true where the support did not settle within the cell's budget, with the quantities not measured null |

The tie inventory of the deposited certified flows is in the `inventory` sink, computed under the
eligibility rule of `subnetwork.eligible_links`.

## Sharpness-keyed rows

The sinks of `config.TAU_EXHIBITS` declare their cells over the dimensionless sharpness `tau = mu * cbar`,
where `cbar` is the network's demand-weighted mean free-flow origin-destination shortest-path cost under the
destination rule. Their rows carry `tau` (the declared value), `mu` (the dispersion it resolves to on that
network) and `cbar`, and their checkpoint and flow files are named `<network>_tau<value>`. A cell that is
rerun appends a row, and the tables and the validator read the last row written for each cell.

## The comparison

Rows of the `screen`, `consistency`, `regimes`, `sensitivity`, `budget_trace` and `pathbased_cg` sinks carry
`comparator_revision`, the revision of the full-graph comparator, as well as the gate revision.

| field | meaning |
|---|---|
| `radius_free_flow`, `radius_equilibrium`, `radius_endogenous`, `radius_fixed`, `radius_full` | the rule radius: spectral radius of the exponential weight matrix over the links the destination rule allows, at the named cost. Below one the full-graph model is well posed there |
| `radius_global`, `radius_free_flow_global`, `radius_equilibrium_global`, `radius_endogenous_global` | the radius over every link, an upper bound |
| `radius_no_transit`, `radius_free_flow_no_transit`, `radius_equilibrium_no_transit` | the radius with transit through every centroid blocked, a sensitivity, null where every node is a zone |
| `screen_rule`, `screen_exact` | how the rule radius was obtained, and whether exactly (`transit permitted, global bound` is the inexact case, above `SCREEN_EXACT_MAX_ZONES` zones) |
| `well_posed` | the rule radius at the relevant equilibrium cost is below one |
| `screen_threshold_endogenous` | the smallest dispersion at which the rule radius at the endogenous cost is below one, by bisection |
| `exclusion_margin`, `excess_margin`, `isolation_margin` | at the endogenous cost: the smallest `\|g\|` over strictly excluded pairs, the smallest `c_e - g` over the eligible pairs that are not strictly efficient (the rate of the approximation bound), and the smallest `\|g\|` over every eligible pair (zero at a tie). Null where undefined |
| `margin_revision` | `config.MARGIN_REVISION` on every row that records `excess_margin` or `ue_excess_margin`. The current revision counts every eligible pair whose gap is at most the tie band, with its own cost as its excess |
| `full_graph_gap`, `endogenous_gap_gap`, `fixed_gap_gap` | the full-graph gap of the named flow: the Beckmann divergence between the flow and its own full-graph reloading |
| `*_residual_1`, `*_residual_2`, `*_local_slope`, `*_lost` | the residual between the flow and its reloading in both norms, the largest cost derivative between the two flows, and the demand still circulating when the loading's iteration limit was reached |
| `endogenous_entropy_gap`, `fixed_entropy_gap` | the entropy gap of the named restricted flow: the flow-weighted Kullback-Leibler divergence of its link-choice probabilities from the full-graph ones at its own cost, divided by the dispersion, the bound of the certificate against the full-graph model |
| `*_entropy_unsupported`, `*_entropy_worst_node` | links on which the restricted flow is positive where the full-graph probability is zero, and the largest single-node contribution to the gap |
| `<pair>_flow_rel`, `<pair>_flow_linf`, `<pair>_cost_l2`, `<pair>_cost_linf`, `<pair>_cost_rel`, `<pair>_product_gap`, `<pair>_total_cost_ref`, `<pair>_product_rel` | distances between the two flows named by `<pair>`, the second being the reference: relative and sup-norm flow difference, cost distances, the sum of cost increment times flow increment, the reference total cost, and their ratio |
| `<arm>_seconds`, `<arm>_own_gap`, `<arm>_status`, `<arm>_iterations` | per arm of the consistency comparison (`fixed`, `practical`, `exact`, `pathbased`, `full`): the arm's wall time, its own gap (the Beckmann divergence between its flow and its own reloading on its own choice structure, zero at that model's equilibrium), and how its solve ended |
| `practical_strict_certified`, `practical_certificate_kind`, `practical_certificate_reason`, `practical_reload_defect`, `practical_local_slope`, `practical_n_tied_pairs` | the practical route tested as a strict equilibrium against the supports its own cost induces: the verdict, the kind, the failing clause if any, the relative reload defect, the largest cost derivative at its flow, and the tied pairs at its cost |
| `exact_available`, `exact_kind`, `exact_n_contested`, `exact_route` | whether the `certificate_tau` sink holds the exact route's flow for this cell, and what it certified |
| `pathbased_k`, `pathbased_n_paths`, `pathbased_generation_seconds`, `pathbased_dropped_parallel`, `pathbased_skipped` | the path set: paths per pair, total paths, generation time, parallel links not representable, or the reason the arm was not run |
| `<arm>_vs_ue_*` | distances of the named arm's flow to the deterministic equilibrium, in the same fields as the other distances |
| `full_stage`, `full_newton_iterations`, `full_polish_iterations` | which stages of the reference solver produced the full-graph answer (`anderson`, then `+newton` and `+dual` where those ran), and their iterations |
| `pathbased_stage` | the same for the path-based arm. A stage ending in `from 1/2 of the sharpness` (or 1/4, 1/8) says the answer was reached from the same model's equilibrium at that fraction of the sharpness, with the same equilibrium and tolerance |
| `a_priori_bound`, `a_priori_nu0`, `a_priori_constant` | the smallest value over the tried lower dispersions of `Q K(c, nu0) exp(-(mu - nu0) excess_margin)`, with the `nu0` and the walk-sum constant that gave it, null where the screen threshold is not below `mu` or nothing is excluded |
| `endogenous_source`, `endogenous_kind`, `endogenous_contested` | whether the endogenous flow was read from the deposited certified flow or solved in the exhibit, the certificate's kind, and its contested-pair count |
| `support_moved`, `support_size`, `moved_share` | destination-link pairs whose efficiency differs between the free-flow support and the endogenous one, the size of the free-flow support, and their ratio |
| `flow_difference` | the relative flow difference between the full-graph and the endogenous equilibrium |

## The regime table

The `regimes` sink repeats, on every row of a network, the deterministic quantities computed once for it,
and adds per sharpness what the certificate and screen sinks say.

| field | meaning |
|---|---|
| `ue_relative_gap`, `ue_iterations`, `ue_seconds`, `ue_converged`, `ue_cut_transit` | the Frank-Wolfe run: the relative gap reached, the iterations, the wall time, whether the declared gap was met, and whether the direction had to cut transit through a zone to break a zero-cost cycle |
| `ue_isolation_margin`, `ue_excess_margin` | the isolation and excess margins at the deterministic cost |
| `ue_tied_pairs`, `ue_persistent_tied_pairs` | the destination-link pairs tied at the deterministic cost, over destinations with demand, and how many of them are persistent: both end nodes at potential exactly zero toward the destination, so that the gap is zero at every cost |
| `ue_untied_margin`, `ue_tied_min_free_flow_cost` | the smallest gap over the eligible pairs that are not tied, and the smallest free-flow cost of a tied link, the two constants of the tied-limit statement |
| `ue_total_cost` | total travel cost of the deterministic equilibrium |
| `free_flow_excluded_share`, `ue_used_pairs`, `ue_used_pairs_excluded_by_free_flow` | the share of the deterministic flow on destination-link pairs the free-flow support excludes, the pairs carrying deterministic flow, and how many of them the free-flow support excludes |
| `certified`, `certificate_kind`, `n_contested`, `strict_tie_free` | read from the `certificate_tau` sink at this cell |
| `n_tied_pairs`, `n_persistent_tied_pairs` | the pairs tied at the cost of this cell's certified flow, and how many of them are persistent |
| `screen_well_posed`, `screen_radius_rule` | read from the screen sink at this cell |
| `strict_threshold`, `full_graph_threshold` | the smallest grid sharpness at which the certificate is strict and tie-free, and the smallest screen sharpness at which the full-graph model is well posed at free-flow cost |
| `strict_certified_taus` | every sharpness of the grid at which the certificate sink holds a certified strict equilibrium for this network, whatever ties its cost carries |

## The scale cell and its trace

The `scale` sink holds one large network at one sharpness, read with every zero-cost through link given
`config.ZERO_COST_THROUGH_LINK_COST`. The arms are the fixed support and the practical route, both measured
against the deterministic equilibrium of the same instance. It reuses the field names above and adds:

| field | meaning |
|---|---|
| `zero_cost_through_links`, `zero_cost_through_link_cost` | how many through links the convention changed, and the cost it gave them |
| `<arm>_gap_to_ue` | the relative gap of the arm's flow: its total cost less the cost of every trip on a shortest route at that flow's own cost, over its total cost |
| `<arm>_total_cost`, `<arm>_total_cost_over_ue`, `ue_total_cost` | total travel cost of the arm's flow, its relative excess over the anchor's, and the anchor's |
| `<arm>_conservation_max`, `<arm>_conservation_l1`, `<arm>_conserves`, `<arm>_arrivals` | the certificate's conservation measure on the arm's flow, whether it meets the conservation tolerance, and the trips that arrive |
| `practical_n_persistent_tied_pairs` | the persistent part of `practical_n_tied_pairs` |
| `<arm>_iterations`, `<arm>_residual`, `<arm>_stopped_on`, `practical_polish` | how each solve ended, and which polish the practical route used |
| `<arm>_flow_file`, `<arm>_flow_sha256` | the arm's flow under `results/reproduce/flows/`, prefixed `scale_` |

The `scale_trace` sink holds the trace of support identification. The loop is stopped at each count of
`config.TRACE_ITERATIONS` and continued from the state it saved, the support it holds at each stage is
frozen and polished on a copy, and the polished flow is read by the measures of the `scale` sink. One row
per cell, with one entry per stage in every `stage_*` field, beside the fixed-support fields taken in the
same task.

| field | meaning |
|---|---|
| `trace_iterations` | the declared counts |
| `stage_iterations`, `stage_stop` | the iteration at which each stage was read, and why the loop stopped there: `iteration limit`, or the loop's own criterion at a last stage, which is the route's result and ends the trace |
| `loop_stopped_by_its_own_test` | whether the last stage is of that kind |
| `stage_loop_seconds`, `stage_polish_seconds` | the loop's wall time from its first iteration to the stage, and that stage's polish time |
| `stage_polish_residual`, `stage_polish_method`, `stage_polish_converged`, `polish_converged` | how each polish ended, and whether every one reached the tolerance |
| `stage_gap_to_ue`, `stage_total_cost_over_ue` | each stage's polished flow by the measures of `<arm>_gap_to_ue` and `<arm>_total_cost_over_ue` |
| `stage_conservation_max`, `stage_conserves`, `stage_arrivals`, `conserves` | the conservation clause on each stage's flow, and whether every stage meets it |
| `stage_vs_settled_flow_rel` | the relative flow distance from each stage's flow to the settled flow the `scale` exhibit deposited |
| `settled_flow_file`, `settled_flow_sha256` | that flow's file and digest, held against `practical_flow_sha256` of the `scale` row |

## Accuracy against wall time, column generation and the restricted equilibrium

The `budget_trace` sink holds the loop of the trace on every consistency cell, one row per cell, with the
free-flow support solved first in the same task. Each stage carries the trace's fields and adds
`vs_ue_cost_rel`, `vs_ue_flow_rel` and `vs_ue_product_rel` (distances to the deterministic equilibrium),
`full_well_posed` and `entropy_gap` (the certificate against the full-graph model where that model is well
posed at the stage's cost), and `vs_full_cost_rel` (the distance to the full-graph equilibrium, solved once
from the last stage, where it is well posed there). The free-flow support carries the same fields under
`fixed_`. `budget_multiples` and `plateau_ratio` are the parameters of the two stopping rules.

The `pathbased_cg` sink holds path-based logit by column generation, one row per consistency cell.
`cg_rounds`, `cg_stopped_on` (`no new path` or `round limit`), `cg_status`, `cg_n_paths` and
`cg_paths_per_pair_mean` and `_max` describe the generation, `cg_history` its rounds, and `cg_seconds` its
wall time, beside `fixed_seconds` from the same task. `cg_gap_to_ue` is the relative gap of its flow,
`cg_vs_ue_*` and `cg_vs_full_*` its distances to the two anchors, and `cg_entropy_gap` the certificate in
its divergence form.

The `restricted_ue` sink holds, per network, the user equilibrium restricted to the free-flow support:
`restricted_relative_gap` and `restricted_converged` (its own Frank-Wolfe gap, within the support),
`restricted_gap_to_ue` (its relative gap against the shortest paths of the destination graphs, positive
exactly when no user-equilibrium flow is feasible on the support), `restricted_total_over_ue` and
`restricted_vs_ue_*`. The cell is filed under the sharpest grid value.

The `exact_timing` sink holds the exact route on the cells of `config.EXACT_TIMING_CELLS`, timed after the
kernels are compiled and keeping no flows. Its rows carry the `certificate_tau` fields.

## The certified witness

The `witness_certified` sink holds the five-node witness certified. Each candidate of the subset
enumeration (every link subset that holds each link into the destination and has no directed cycle) is
solved by Newton's method in `config.WITNESS_DIGITS` digits, and its residual, potentials and gaps are
evaluated in interval arithmetic. One summary row per dispersion and one row per candidate. The bounds are
upper ends of intervals and the margins lower ends.

| field | meaning |
|---|---|
| `subset`, `links`, `n_routes` | the candidate as a bit mask over the twelve links, its links by name, and its routes from the origin |
| `newton_iterations`, `newton_converged` | the iterations used, and whether the residual reached `config.WITNESS_NEWTON_TOLERANCE` times the demand |
| `flow` | the refined flow, rounded to double precision for the record |
| `residual_bound` | the residual of the refined flow, the Euclidean norm of the flow less its loading |
| `cost_bound`, `gap_bound`, `flow_bound` | the a posteriori bounds on the distance to the exact equilibrium of the support: of the cost, of every eligibility gap, and of the flow |
| `slope_bound` | the largest slope of a link cost on the interval from zero to the demand |
| `certified_margin` | the largest gap, in absolute value, over the links whose disagreement with the rebuilt support the bound cannot undo |
| `margin` | the rejection margin of Section S2.2, read at the midpoints of the gaps |
| `verdict` | `rejected` where some disagreement is certified, `reproduces itself` where every gap is signed beyond the bound and the signs rebuild the candidate, `undecided` otherwise |

A summary row counts the candidates of each verdict (`n_rejected`, `n_reproducing`, `n_undecided`), lists
the candidates that reproduce themselves (`reproducing`), and carries the smallest certified margin over the
rejected candidates and the largest of each bound over all of them.

## Absent values and marked cells

A diagnostic that a path does not measure is recorded as `null`, and the tables print `n.r.` for it. The
parallel loading path keeps no per-destination cache, so its support-change counts are `null` and
`support_measured` says so.

The sharpness tables and the dichotomy figure mark three kinds of cell, read off a record by
`stopped_short` and `at_reference` in `reproduction/exhibits/records.py`:

- a distance to the full-graph equilibrium of exactly zero, where the reference solve started at the
  practical route's flow met its own stopping test at once. The tables print `<tol` and the figure draws an
  open triangle on the floor of the panel.
- a comparison arm whose status is `limit` or `overflow`, printed with a dagger, with no comparison drawn on
  the cell (a double dagger on every arm where the arm is the reference).
- a threshold of the regime table on a network where some cell carries no certified verdict, starred.

Under each table the builder prints, as comment lines, every marked cell with the gap it stopped at.
