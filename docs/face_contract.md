# The contract for a solved face

A tied face is solved by one of five routes, three of them recursive. What leaves the solver is a
record, and everything downstream (the independent certificate, the sweep's mixture reconstruction, the
tables) reads the record and never the solver's internal state. This document states what the record
must satisfy. `tests/test_face_contract.py` checks each clause against real solves.

Field names are those of the dictionary `solve_tied` returns.

## What a record contains

| field | type | meaning |
|---|---|---|
| `support_base` | `{destination: [link, ...]}` | the base support the winning solve loaded, as absolute link indices |
| `vertex_mixture` | `[[destination, [link, ...], weight], ...]` | one support per entry, stated as `base ∪ added`, with its weight |
| `base_weight` | `{destination: weight}` | mass the solve attributes to the bare base, a diagnostic (see C4) |
| `weights` | `[[destination, link, value], ...]` | the marginal of each contested pair |
| `inadmissible_pairs` | `[[destination, link, gap], ...]` | pairs the solved flow's own cost refuses |
| `verdict` | `"CERTIFIED"` / `"NOT CERTIFIED"` | the solver's own reading, which the certificate decides |

## The clauses

*C1, completeness.* Every destination carrying demand appears in the reconstruction with total weight
one. A destination the route pinned but never split carries its whole flow on its base and appears in no
`vertex_mixture` entry, and the mixture still accounts for it.

*C2, absolute base.* `support_base[d]` is the absorbing closure of the base mask that the solve which
produced the returned flow loaded, in absolute link indices. The accelerating routes search against a
mutated copy of the base and pass that copy down, and an absolute base composes through any depth of
recursion.

`direct_face` enters the ladder without the pair walk, so no base is mutated: it omits `support_base` and
records each entry's `added` against the caller's own `base_masks[d]`. A consumer therefore falls back to
`base_masks[d]` for any destination the record does not list, as `reproduction/exhibits/certificate_sweep`
does.

*C3, reconstruction.* Loading each listed support at its listed weight and summing reproduces the
returned flow,

    sum over d, k of  w[d,k] * load(d, support_base[d] union added[d,k])  ==  x

to within `residual_tolerance`, relative to `max |x|`. This makes the record self-contained.

*C4, the deficit rule.* The mass a destination's listed vertices do not carry sits on its bare base.
The consumer computes it as one less the sum of the listed weights and does not add `base_weight` on top,
because the ladder route lists its base vertices among the others and defines `base_weight` as the sum of
exactly those.

*C5, admissibility at the solved cost.* Every support carrying weight is admissible under the potential
that the returned flow's own cost induces, within `tie_tolerance`. A face is a hypothesis about which
pairs are tied, so this is checked at the solved cost (see Reopening).

*C6, marginal agreement.* For each contested pair, `weights[(d, link)]` equals the total weight of the
listed supports for `d` whose mask contains `link`. The pair marginals and the mixture are two views of
one object and are checked against each other.

*C7, acyclicity.* Every support carrying weight is acyclic, so `kahn_order` succeeds on it.

*C8, recursion.* A record returned through a nested call is the record of the solve that produced the
flow, with `route` describing how it was reached. No field is restated by the caller, and C2 makes this
hold at any depth.

## Reopening

Two sources feed a face: the outer walk pins contested pairs to a bound, and the inclusion scheme's
frozen support supplies the base for every pair it never contested. Where the cost at the returned flow
excludes a link that one of the two put in, `solve_face_admissible` reopens the pair. The repair is read
off the gap against the tie tolerance the model declares:

| gap | what it means | repair |
|---|---|---|
| below `-tolerance` | the support carries a link the cost strictly excludes | out of the base and out of the tie set |
| above `+tolerance` | the link is strictly efficient and the support omits it | into the base |
| within tolerance | tied | made a contested pair, for the face to decide |

Each attempt searches through its own checkpoint, named for a hash of the pairs it reopened. After
`config.FACE_REOPEN_ROUNDS` rounds the pairs are reported and the caller descends a rung of the ladder.
Where a pair's weight lies strictly between the bounds, the certificate sweep enters the ladder directly,
which hands it every contested pair and never pins one.

## The verdict

A row is certified when `certificate.certify`, which takes the network, the demand, the dispersion, the
flow and the rebuilt mixture and nothing from the solver, says so.
