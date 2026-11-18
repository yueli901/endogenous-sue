# What is in a result row

One JSON object per line. Fields divide into three groups: what identifies the cell, what was measured,
and what identifies the code that measured it.

## Provenance, on every row

| field | meaning |
|---|---|
| `version` | package version |
| `commit` | commit the run was made from, with `-dirty` when the working tree differed from it |
| `gate_revision` | centroid-gate revision (see below) |
| `settings` | the full resolved solver settings dataclass |
| `platform`, `python`, `timestamp` | operating system, architecture, and when. The hostname is deliberately not recorded |
| `run_spec` | the fully resolved arguments of the run |

The gate revision is not bookkeeping. It names a modelling rule that changed results across the whole
corpus while leaving the record format identical, so a row that carries no revision cannot be compared
with one that does.

**`gate_revision`** identifies the release in which the three centroid questions were separated. Before it,
one flag answered all three, and on networks with centroid connectors that lost demand — in the worst
case most of it — while every arc still carrying flow remained efficient, so no residual and no
certificate saw anything wrong. Networks with connectors give different flows either side of this.

Rows that write or read a stored flow also carry `flow_file`, `flow_bytes` and `flow_sha256`, so a row
computed against a version of a file that has since been overwritten is detectable rather than merely
suspect.

## Certificate fields

The certificate clauses are recorded separately because they fail separately.

| field | meaning |
|---|---|
| `certified` | boolean outcome of the a posteriori certificate |
| `kind` | `strict`, `relaxed`, `not strict`, or `not certified` |
| `reason` | empty on success; otherwise the failed certificate clause(s) |
| `n_contested` | number of contested destination-link pairs returned by the inclusion phase |
| `n_tied_pairs`, `n_tied_links`, `n_excluded` | measured tie and exclusion inventory at the returned cost |
| `exclusion_margin` | smallest gap over excluded pairs, or null when none is defined |
| `smallest_tie_cost` | smallest cost of a tied link, or null when the returned cost is tie-free |
| `violations`, `worst_gap` | support-inclusion failures and their largest gap |
| `mixture_residual` | distance between the returned flow and the certified mixture loading |
| `conservation_max`, `conservation_relative` | node-balance error in absolute and relative form |
| `seconds`, `cores` | the cell's own wall time, and the cores the machine had |
| `peak_rss_mb`, `peak_rss_added_mb` | the process high-water memory when the cell finished, and how much of it this cell added |
| `tied` | diagnostics from the tied-face solver, including route, weights and residuals where present |
| `n_contested`, `escalated_from_walk`, `face_closure_added_pairs` | the pairs of the face the certificate was computed on, whether the face was solved on the ladder entered directly after the pair walk left pairs its own cost refused, and the destination-link pairs that joined the face on that route because the solved cost refused them outside it. An empty list means the first face was admissible. Null on a row that did not take that route, and on rows written before 2026-11-13 |

A status string is not a certificate. The count reported in the paper is the number of rows whose
`certified` field is true, over the certificate-tier cells declared as `CERTIFICATE_TIER` in
`endogenous_sue.config` before the sweep runs. Where the certificate row is missing, the cell is not
counted: an unevaluated clause is not a passed one. A cell from a network outside the tier is a probe and
is excluded from the tables, because a tier read back from whichever cells finished would describe the run
rather than commit to anything.

## Sharpness-keyed rows

The `screen`, `consistency`, `regimes`, `certificate_tau`, `sensitivity` and `scale` sinks declare their cells
over the dimensionless sharpness `tau = mu * cbar`, where `cbar` is the network's demand-weighted mean
free-flow origin-destination shortest-path cost under the destination rule. Their rows carry `tau` (the
declared value), `mu` (the dispersion it resolved to on that network) and `cbar`. Coverage of these
sinks is checked on `tau`. Their checkpoint and flow files are named `<network>_tau<value>`.

## Comparator fields

Rows of the `full_graph`, `screen` and `consistency` sinks carry `comparator_revision` as well as the
gate revision. It names the rule under which the full-graph comparator was evaluated. Since
`destination_rule_2026_11_11` the comparator applies the same destination rule as the supports: where
the data forbid transit through a foreign centroid, so does the comparator's walk sum, value recursion,
loading and screen. Under `scaled_walk_sums_2026_11_13`, the current revision, the exact loading and
the tilted constant are solved on weights with the shortest-path weight divided out, which leaves the
loading unchanged where the earlier solve was defined and defines it at sharp cells where the earlier
walk sum fell below double precision and the row read `overflow`. The validator refuses a sink whose
rows are not all of the current revision. In the sinks whose cells are rerun in place (`screen`,
`consistency`, `regimes`, `certificate_tau`, `sensitivity`, `scale`) it judges the last row written for each
cell, which is the row the table builder reads, and prints how many earlier rows it set aside.

| field | meaning |
|---|---|
| `radius_free_flow`, `radius_equilibrium`, `radius_endogenous`, `radius_fixed`, `radius_full` | the rule radius: spectral radius of the exponential weight matrix over the links the destination rule allows, at the named cost. Below one the full-graph model is well posed there |
| `radius_global`, `radius_free_flow_global`, `radius_equilibrium_global`, `radius_endogenous_global` | the radius over every link, the screen of the first submission, kept as an upper bound |
| `radius_no_transit`, `radius_free_flow_no_transit`, `radius_equilibrium_no_transit` | the radius with transit through every centroid blocked regardless of the data's header, a sensitivity; null where every node is a zone |
| `screen_rule`, `screen_exact` | how the rule radius was obtained, and whether exactly (`transit permitted, global bound` is the one inexact case, above `SCREEN_EXACT_MAX_ZONES` zones) |
| `well_posed` | the rule radius at the relevant equilibrium cost is below one |
| `screen_threshold_endogenous` | smallest dispersion at which the rule radius at the endogenous cost is below one, by bisection |
| `exclusion_margin`, `excess_margin`, `isolation_margin` | at the endogenous cost: smallest `|g|` over strictly excluded pairs, smallest `c_e - g` over the eligible pairs that are not strictly efficient (the rate of the approximation bound, never below the smallest cost of an eligible link), smallest `|g|` over every eligible pair (zero at a tie). Null where undefined. `excess_margin` is read with `margin_revision`, below |
| `margin_revision` | the definition `excess_margin` and `ue_excess_margin` were computed under. `ties_counted_2026_11_16`, the current one, counts every eligible pair whose gap is at most the tie band, so a tied pair counts with its own cost as its excess, which is the set the rate theorem is stated with. A row without the field was written before that date and holds the minimum over pairs with a negative gap only, which is never smaller. The tables print the margin only from rows of the current revision and print `n.r.` otherwise |
| `full_graph_gap`, `endogenous_gap_gap`, `fixed_gap_gap` | the full-graph gap of the named flow: the Beckmann divergence between the flow and its own full-graph reloading, which bounds the flow's dual suboptimality in the full-graph program |
| `*_residual_1`, `*_residual_2`, `*_local_slope`, `*_lost` | the residual between the flow and its reloading in both norms, the largest cost derivative between the two flows, and the demand still circulating when the loading's iteration limit was reached |
| `endogenous_entropy_gap`, `fixed_entropy_gap` | the entropy gap of the named restricted flow: the flow-weighted Kullback-Leibler divergence of its link-choice probabilities from the full-graph ones at its own cost, divided by the dispersion. It bounds the Beckmann divergence of the flow from the full-graph equilibrium flow; with the full-graph gap it bounds the sum of cost increment times flow increment between the two |
| `*_entropy_unsupported`, `*_entropy_worst_node` | links on which the restricted flow is positive where the full-graph probability is zero (must be zero under one destination rule), and the largest single-node contribution to the gap |
| `full_graph_status`, `full_graph_seconds`, `full_graph_iterations`, `full_graph_final_gap` | the averaging solve of the full-graph equilibrium: `converged`, `limit` or `overflow`, its wall time, its iteration count and its final relative flow gap |
| `<pair>_flow_rel`, `<pair>_flow_linf`, `<pair>_cost_l2`, `<pair>_cost_linf`, `<pair>_cost_rel`, `<pair>_product_gap`, `<pair>_total_cost_ref`, `<pair>_product_rel` | distances between the two flows named by `<pair>` (`endogenous_vs_full`, `fixed_vs_full`, `fixed_vs_endogenous`), the second being the reference: relative and sup-norm flow difference, cost distances, the sum of cost increment times flow increment, the reference total cost, and their ratio |
| `<arm>_seconds`, `<arm>_own_gap`, `<arm>_status`, `<arm>_iterations` | per arm of the consistency comparison (`fixed`, `practical`, `exact`, `pathbased`, `full`): the arm's wall time on the same machine as the others, its own gap (the Beckmann divergence between its flow and its own reloading on its own choice structure, zero at that model's equilibrium), and how its solve ended |
| `practical_strict_certified`, `practical_certificate_kind`, `practical_certificate_reason`, `practical_reload_defect`, `practical_local_slope`, `practical_n_tied_pairs` | the practical route tested as a strict equilibrium against the supports its own cost induces: the verdict, the kind, the failing clause if any, the relative reload defect on the strict support, the largest cost derivative at its flow, and the tied pairs at its cost |
| `exact_available`, `exact_kind`, `exact_n_contested`, `exact_route` | whether the tau-keyed certificate sweep has deposited the exact route's flow for this cell, and what it certified |
| `pathbased_k`, `pathbased_n_paths`, `pathbased_generation_seconds`, `pathbased_dropped_parallel`, `pathbased_skipped` | the path set: paths per pair, total paths, generation time, parallel links not representable, or the reason the arm was not run |
| `<arm>_vs_ue_*` | distances of the named arm's flow to the deterministic equilibrium, the anchor in the sharp limit, in the same fields as the other distances |
| `full_stage`, `full_newton_iterations`, `full_polish_iterations` | which stages of the reference solver produced the full-graph answer (`anderson`, the accelerated fixed point. `anderson+newton`, that followed by Newton-Krylov on the same residual. `+dual` where the dual polish ran as well), the Newton stage's iterations and the polish's |
| `pathbased_stage` | the same for the path-based arm, which is solved by the same reference solver. A stage ending in `from 1/2 of the sharpness` (or 1/4, 1/8) says the solve from the given start stopped short of the gap and the answer was reached from the same model's equilibrium at that fraction of the sharpness. The equilibrium and its tolerance are the same either way |
| `a_priori_bound`, `a_priori_nu0`, `a_priori_constant` | the smallest value over the tried lower dispersions of `Q K(c, nu0) exp(-(mu - nu0) excess_margin)`, with the `nu0` and the walk-sum constant that gave it; null where the screen threshold is not below `mu` or nothing is excluded |
| `endogenous_source`, `endogenous_kind`, `endogenous_contested` | whether the endogenous flow was read from the deposited certified flow or solved in the exhibit, the certificate's kind, and its contested-pair count |
| `support_moved`, `support_size`, `moved_share` | destination-link pairs whose efficiency differs between the free-flow support and the endogenous one, the size of the free-flow support, and their ratio |
| `flow_difference` | the relative flow difference between the full-graph and the endogenous equilibrium, kept under its earlier name |

The `regimes` sink repeats, on every row of a network, the deterministic quantities computed once for
it, and adds per dispersion what the certificate and screen sinks say.

| field | meaning |
|---|---|
| `ue_relative_gap`, `ue_iterations`, `ue_seconds`, `ue_converged`, `ue_cut_transit` | the Frank-Wolfe run: the relative gap reached, the iterations, the wall time, whether the declared gap was met, and whether the direction ever had to cut transit through a zone to break a zero-cost cycle |
| `ue_isolation_margin`, `ue_excess_margin` | the isolation and excess margins at the deterministic cost. A zero isolation margin is a tie at the deterministic limit. The excess margin is read with `margin_revision` |
| `ue_tied_pairs`, `ue_persistent_tied_pairs` | the destination-link pairs tied at the deterministic cost, counted with the tie inventory's gating over destinations with demand, and how many of them are persistent. A tie is counted as persistent when both of its end nodes sit at potential exactly zero toward the destination, so that its gap is zero at every cost. A tie that is persistent for another reason is not recognised, so the second count is a lower bound |
| `ue_untied_margin`, `ue_tied_min_free_flow_cost` | the smallest gap over the eligible pairs that are not tied, and the smallest free-flow cost of a tied link: the two constants of the tied-limit statement. Null where there is nothing to minimise over. The untied margin is taken over destinations with demand, while `ue_isolation_margin` is taken over every zone, so on a tie-free network the two can differ |
| `ue_total_cost` | total travel cost of the deterministic equilibrium |
| `free_flow_excluded_share`, `ue_used_pairs`, `ue_used_pairs_excluded_by_free_flow` | the share of the deterministic flow on destination-link pairs the free-flow support excludes, the number of pairs carrying deterministic flow, and how many of them the free-flow support excludes |
| `certified`, `certificate_kind`, `n_contested`, `strict_tie_free` | read from the certificate sink at this cell: whether it certified, as what, with how many contested pairs, and whether that amounts to a strict tie-free equilibrium |
| `n_tied_pairs`, `n_persistent_tied_pairs` | the pairs tied at the cost of this cell's certified flow, and how many of them are persistent, under the rule of `ue_persistent_tied_pairs`. A strict cell whose two counts agree carries only ties that no cost can break. Null where no certified flow is deposited for the cell |
| `screen_well_posed`, `screen_radius_rule` | read from the screen sink at this cell |
| `strict_threshold`, `full_graph_threshold` | the smallest corpus dispersion at which the certificate is strict and tie-free, and the smallest screen dispersion at which the full-graph model is well posed at free-flow cost. Null where no cell qualifies or the sink is absent |
| `strict_certified_taus` | every sharpness of the grid at which the certificate sink holds a certified strict equilibrium for this network, whatever ties its cost carries, in ascending order. On a network whose deterministic equilibrium has persistent ties no cell can be tie-free, so `strict_threshold` is null there by construction and this list is what says where the strict regime begins. It is a list and not a threshold because the verdicts need not be monotone in the sharpness |

The `scale` sink holds one large network at one sharpness, read with a data convention: every through
link whose free-flow cost is zero is given `config.ZERO_COST_THROUGH_LINK_COST`. The arms are the
fixed support and the practical route, both measured against the deterministic equilibrium of the same
instance. It reuses the field names above where they mean the same thing (`<arm>_seconds`,
`<arm>_vs_ue_*`, `practical_strict_certified`, `practical_exact_*`, `practical_reload_defect`,
`isolation_margin`, `exclusion_margin`, `ue_*`) and adds:

| field | meaning |
|---|---|
| `zero_cost_through_links`, `zero_cost_through_link_cost` | how many through links the convention changed, and the cost it gave them |
| `<arm>_gap_to_ue` | the arm's flow read as a deterministic equilibrium: its total cost less the cost of every trip on a shortest route at that flow's own cost, over its total cost. The anchor is solved to the same measure |
| `<arm>_total_cost`, `<arm>_total_cost_over_ue`, `ue_total_cost` | total travel cost of the arm's flow, its relative excess over the anchor's, and the anchor's |
| `<arm>_conservation_max`, `<arm>_conservation_l1`, `<arm>_conserves`, `<arm>_arrivals` | the certificate's conservation measure on the arm's flow, whether it meets the conservation tolerance, and the trips that arrive |
| `practical_n_persistent_tied_pairs` | the persistent part of `practical_n_tied_pairs`, under the rule of `ue_persistent_tied_pairs` |
| `<arm>_iterations`, `<arm>_residual`, `<arm>_stopped_on`, `practical_polish` | how each solve ended, and which polish the practical route used |
| `<arm>_flow_file`, `<arm>_flow_sha256` | the arm's flow under `results/reproduce/flows/`, prefixed `scale_` so that no certified-flow reader takes it for an exact-route flow |

The `scale_trace` sink holds the trace of the scale cell. The practical route's support-identification
loop is stopped by its own iteration limit at each count of `config.TRACE_ITERATIONS` and continued from
the state it saved, the support it holds at each stage is frozen and polished on a copy, and the polished
flow is read by the measures of the `scale` sink. One row per cell, with one entry per stage in every
`stage_*` field. A stage read on the way is not the practical route's result, because the route does not
polish a support that has not settled. The row carries the instance fields of the `scale` sink
(`zero_cost_through_links`, `zero_cost_through_link_cost`, `ue_*`) and its fixed-support fields
(`fixed_seconds`, `fixed_gap_to_ue`, `fixed_total_cost_over_ue`, `fixed_conserves` and the rest), taken in
the same task, and adds:

| field | meaning |
|---|---|
| `trace_iterations` | the declared counts |
| `stage_iterations`, `stage_stop` | the iteration at which each stage was read, and why the loop stopped there: `iteration limit` for a stage read on the way, or the loop's own criterion for a last stage at which it stopped by itself. Such a stage is the route's result and ends the trace |
| `loop_stopped_by_its_own_test` | whether the last stage is of that kind |
| `stage_loop_seconds`, `stage_polish_seconds` | the loop's wall time from its first iteration to the stage, and the time of that stage's polish. The time to a stage's flow is their sum |
| `stage_polish_residual`, `stage_polish_method`, `stage_polish_converged`, `polish_converged` | how each polish ended, and whether every one reached the tolerance |
| `stage_gap_to_ue`, `stage_total_cost_over_ue` | each stage's polished flow by the measures of `<arm>_gap_to_ue` and `<arm>_total_cost_over_ue` |
| `stage_conservation_max`, `stage_conserves`, `stage_arrivals`, `conserves` | the conservation clause on each stage's flow, and whether every stage meets it |
| `stage_vs_settled_flow_rel` | the relative flow distance from each stage's flow to the settled flow the `scale` exhibit deposited. Null where none is deposited |
| `settled_flow_file`, `settled_flow_sha256` | that flow's file and digest, to be held against `practical_flow_sha256` of the `scale` row |

## Absence is recorded as absence

Several diagnostics are unavailable on the parallel loading path, which keeps no per-destination cache to
compare against. Those rows carry `null`, and `support_measured` says so. Recording
zero support changes there would read downstream as a support that froze at the first iteration, which is
the opposite of not having looked. The table generators print `n.r.` for such rows.

`tab:timing`'s "fixed at" column is the case to watch. It quotes an iteration only where phase one stopped
on a criterion that establishes the support is final -- `support settled` or `exactness bound`. A run that
stopped on the iteration limit reads "not fixed"; one whose stopping criterion is absent from the record
reads `n.r.`, which is neither of those and must not be printed as a number.

## A cell that is not a plain measurement is marked

The sharpness tables and the dichotomy figure mark three kinds of cell. The first two are read off a
record by `stopped_short` and `at_reference` in `exhibits/records.py`, so that the tables, the figure and
the validator cannot disagree about them.

- *A distance to the full-graph equilibrium of exactly zero.* The reference solve is started at the
  practical route's flow, and returns it where that flow already meets the reference's stopping test.
  The zero is a statement about a tolerance and not a distance. The tables print `<tol`, the figure
  draws an open triangle on the floor of the panel, and the count behind the gap certificate sets the
  cell aside, because a product gap that is zero by construction tests no bound.
- *A comparison arm whose status is `limit` or `overflow`.* Its number is printed with a dagger and no
  comparison is drawn on the cell. Where the arm is the reference, every arm of the cell carries a
  double dagger. In the consistency sink the validator lists these cells and does not fail on them:
  the row's own arms are results and its tables carry the mark. In any other sink such a status is
  the status of what the record reports, and the record is named as unconverged.
- *A threshold of the regime table on a network where some cell carries no certified verdict.* An
  empty threshold prints `n.r.`, a filled one is starred, and the cells without a verdict are listed
  under the table. "Beyond the grid" is printed only where every cell is certified and none qualifies.

Under each table the builder prints, as comment lines, every marked cell with the gap it stopped at.
The caption is written from those lines.
