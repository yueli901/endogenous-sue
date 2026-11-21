# Naming

| what | name |
|---|---|
| the equilibrium concept | *ES-SUE*, stochastic user equilibrium in which the efficient subnetwork is endogenous |
| the repository and the installed distribution | *endogenous-sue* |
| the import package | *endogenous_sue* |

So `pip install endogenous-sue`, then `import endogenous_sue`.

## Environment

| variable | effect |
|---|---|
| `ENDOGENOUS_SUE_DATA` | read the benchmark networks from this directory instead of `data/TransportationNetworks` |

No solver setting is read from the environment. Every record carries the resolved `Settings` dataclass.

## Vocabulary

Terms in the sense the paper uses them.

| term | meaning |
|---|---|
| *efficient subnetwork* | the links along which the cost to a given destination strictly decreases. Under congestion it is a function of the flow, which is what "endogenous" refers to |
| *support* | the efficient subnetwork an assignment is carried on. Set-valued at a tie |
| *tie* | a link whose efficiency gap to a destination is zero, so the strict and closed efficient sets differ |
| *contested link* | a link on which the supports late in the inclusion scheme disagree |
| *tied face* | the set of mixtures over admissible supports that the equilibrium may lie in when ties are present |
| *relaxed equilibrium* | a mixture over admissible supports that reproduces its own flow, reducing to the strict equilibrium where there are no ties |
| *certificate* | the a posteriori test that a returned flow satisfies the definition: admissibility of the supports carrying weight, representation of the flow by their mixture, and conservation of demand |
| *practical route* | support identification followed by one fixed-support solve |
| *exact route* | the inclusion scheme and the tied solver, ending in a certificate |
| *fixed support* | the efficient support built once at free-flow cost |
| *dispersion* | the logit parameter, written mu |
| *sharpness* | the dimensionless tau = mu times cbar, the demand-weighted mean free-flow shortest-path cost |
| *exclusion margin* | the smallest routing excess over the links the strict support leaves out (`excess_margin` in the records) |
| *isolation margin* | the smallest gap over every link whose efficiency could still change, zero at a tie |
| *cell* | one network at one sharpness, or at one dispersion for the exhibits keyed by dispersion |
