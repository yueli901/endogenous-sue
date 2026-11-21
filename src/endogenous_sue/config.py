"""Every setting, tolerance and declaration used by this package and its reproduction scripts.

Fixed constants describe the data, the model and the cells each exhibit runs. Run settings are gathered
in :class:`Settings`, which is passed to the solver and recorded verbatim with every result. Only the
location of the benchmark data is read from the environment.

Iteration counts here are limits, not stopping rules. The solver stops on a convergence criterion, and a
run that reaches a limit is recorded as unconverged.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------------------------------
# Benchmark data
# ---------------------------------------------------------------------------------------------------

#: Commit of bstabler/TransportationNetworks the results were produced against.
PINNED_COMMIT = "d1639b4ef218c17928ba573e806ddf8ba5e7ae6d"

#: Location of the benchmark clone. The data is not redistributed with this package.
DATA_ROOT = Path(os.environ.get("ENDOGENOUS_SUE_DATA", REPO_ROOT / "data" / "TransportationNetworks"))

#: Location of the result records.
RESULTS_ROOT = REPO_ROOT / "results"

#: The dispersion grid of the exhibits keyed by raw dispersion.
DISPERSIONS = (0.5, 1.0, 2.0, 5.0, 10.0)

#: The networks of the benchmark repository the study reads. Barcelona and Winnipeg give every link unit
#: capacity, with capacity folded into the BPR coefficient, and Munich's network and trips files do not
#: describe one instance, so these three are not read.
NETWORKS = (
    "Braess-Example",
    "SiouxFalls",
    "Eastern-Massachusetts",
    "Berlin-Tiergarten",
    "Berlin-Prenzlauerberg-Center",
    "Berlin-Friedrichshain",
    "Berlin-Mitte-Center",
    "Berlin-Mitte-Prenzlauerberg-Friedrichshain-Center",
    "Anaheim",
    "Terrassa-Asymmetric",
    "Hessen-Asymmetric",
    "Winnipeg-Asymmetric",
    "Chicago-Sketch",
    "Sydney",
    "Austin",
    "Berlin-Center",
    "chicago-regional",
    "Philadelphia",
)

#: The benchmark networks of the study: the seven smallest networks after the Braess example (76 to 914
#: links) and Chicago-Sketch (2,950 links).
CERTIFICATE_TIER = (
    "SiouxFalls",
    "Eastern-Massachusetts",
    "Berlin-Friedrichshain",
    "Berlin-Prenzlauerberg-Center",
    "Berlin-Tiergarten",
    "Berlin-Mitte-Center",
    "Anaheim",
    "Chicago-Sketch",
)

# ---------------------------------------------------------------------------------------------------
# What each exhibit runs
# ---------------------------------------------------------------------------------------------------
#
# Every exhibit's cells are declared here. The validator compares each sink against its declaration, and
# ``reproduction/tools/cells.py`` resolves a job's cell from it.

#: The networks of the convergence exhibit: the support-rule contrast and the two-phase timings.
CONVERGENCE_NETWORKS = (
    "SiouxFalls",
    "Eastern-Massachusetts",
    "Berlin-Tiergarten",
    "Berlin-Mitte-Center",
    "Anaheim",
    "Berlin-Mitte-Prenzlauerberg-Friedrichshain-Center",
    "Winnipeg-Asymmetric",
    "Chicago-Sketch",
    "Terrassa-Asymmetric",
)

#: Cells whose face goes straight to the ladder, bypassing the accelerators and the active-set walk.
#:
#: :func:`endogenous_sue.tied.solve_tied` tries single-link bracketing and pattern enumeration, then
#: walks an active set retiring one contested pair per round, which suits a face that is small in pairs.
#: Chicago-Sketch at mu=1 has 1,574 pairs over 58 links, which the ladder searches in 31 classes.
DIRECT_FACE_CELLS = (("Chicago-Sketch", 1.0),)

#: Identical consecutive windows the declared cells wait for before attempting the face.
DIRECT_FACE_ENVELOPE_WINDOWS = 5

#: Times a face may be reopened against the cost its own solved flow induces. A face is a hypothesis
#: about which destination-link pairs are tied, and each round checks it at the solved cost. After this
#: many rounds the solver descends a rung of the ladder.
FACE_REOPEN_ROUNDS = 3

#: The cell on which the certificate sweep also measures the local dimension of the equilibrium set.
FACE_CELL = ("SiouxFalls", 0.5)

#: The cells each figure draws.
OSCILLATION_PANELS = (("Eastern-Massachusetts", 1.0), ("Anaheim", 1.0), ("SiouxFalls", 0.5))
DIAMETER_NETWORKS = ("SiouxFalls", "Eastern-Massachusetts", "Berlin-Mitte-Center", "Chicago-Sketch")

#: The witness's own dispersion grid.
WITNESS_DISPERSIONS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)

#: The certified witness: the decimal digits of its arithmetic, Newton's iteration limit, and the residual
#: it stops at as a fraction of the demand, a few digits above the arithmetic's resolution.
WITNESS_DIGITS = 50
WITNESS_NEWTON_ITERATIONS = 200
WITNESS_NEWTON_TOLERANCE = 1e-40

#: The raw-grid cell the certificate sweep leaves out: the widest tied face of the study, 3,700 contested
#: pairs on 128 links.
CERTIFICATE_EXCLUDED = (("Chicago-Sketch", 0.5),)

#: Cells of the raw-grid sweeps, in the order the job arrays index them. The solution-set measurement
#: runs on the certificate sweep's cells.
CERTIFICATE_CELLS = tuple((name, mu) for name in CERTIFICATE_TIER for mu in DISPERSIONS
                          if (name, mu) not in CERTIFICATE_EXCLUDED)
CONVERGENCE_CELLS = tuple((name, mu) for name in CONVERGENCE_NETWORKS for mu in DISPERSIONS)
SOLUTION_SET_CELLS = CERTIFICATE_CELLS

# ---------------------------------------------------------------------------------------------------
# The sharpness-keyed exhibits
# ---------------------------------------------------------------------------------------------------
#
# The choice at a node compares mu times a cost difference, so these exhibits declare their cells over
#
#     tau = mu * cbar,   cbar = demand-weighted mean free-flow OD shortest-path cost,
#
# resolve tau to mu per network from the data at run time (``endogenous_sue.sharpness``), and record
# tau, mu and cbar on every row.

#: The sharpness grid every tier network runs in full, and the default of the one-axis sensitivity.
TAU_GRID = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)
TAU_DEFAULT = 10.0

#: The finer grid of the free-flow screen, which needs no solve and locates the smallest sharpness at
#: which the full-graph model is well posed.
SCREEN_TAU_GRID = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0)

#: Exhibits whose cells are declared over tau. Their records carry ``tau``, ``mu`` and ``cbar``, their
#: checkpoints and flow files are labelled by tau, and the validator keys their coverage on tau.
TAU_EXHIBITS = ("screen", "consistency", "regimes", "certificate_tau", "sensitivity", "scale",
                "scale_trace", "budget_trace", "pathbased_cg", "restricted_ue", "exact_timing")

#: The free-flow screen, on every network the study reads.
SCREEN_NETWORKS = NETWORKS
SCREEN_CELLS = tuple((name, tau) for name in SCREEN_NETWORKS for tau in SCREEN_TAU_GRID)

#: The consistency comparison on the tier: the fixed support, the practical and the exact endogenous
#: routes, path-based logit and the full graph on the same cell.
CONSISTENCY_CELLS = tuple((name, tau) for name in CERTIFICATE_TIER for tau in TAU_GRID)

#: The exact route on the same cells, in its own sink.
CERTIFICATE_TAU_CELLS = CONSISTENCY_CELLS

#: Cells of the tau grid routed straight to the face ladder, for the reason ``DIRECT_FACE_CELLS`` gives.
DIRECT_FACE_TAU_CELLS = (("Chicago-Sketch", 10.0), ("Chicago-Sketch", 20.0))

#: The regime table on the same grid.
REGIMES_CELLS = tuple((name, tau) for name in CERTIFICATE_TIER for tau in TAU_GRID)

#: Path-based logit SUE: the 32 shortest simple paths of each demanded pair at free-flow cost under the
#: destination rule, held fixed, with Fisk's program solved to the relative gap, on the tier networks
#: with at most ``PATHBASED_MAX_PAIRS`` demanded pairs.
PATHBASED_K = 32
PATHBASED_MAX_PAIRS = 1500
PATHBASED_RELATIVE_GAP = 1e-6
PATHBASED_MAX_ITERATIONS = 20000
#: Constant step the path-flow averaging switches to once 1/k falls below it, as the full-graph
#: averaging does.
PATHBASED_STEP = 0.125
#: Halvings of the sharpness tried for a starting flow when the direct solve stops short of the gap. The
#: equilibrium and its tolerance are unchanged: the solve at the lower sharpness supplies only the start.
PATHBASED_CONTINUATION_HALVINGS = 3

#: One-axis sensitivity: the path-set size, at the default sharpness, on two networks.
SENSITIVITY_K = (16, 64)
SENSITIVITY_CELLS = (("SiouxFalls", TAU_DEFAULT), ("Anaheim", TAU_DEFAULT))

#: The scale exhibit: the practical route and the fixed support on one large network at the sharp end of
#: the grid, each measured against the deterministic equilibrium of the same instance.
SCALE_CELLS = (("Berlin-Center", 200.0),)

#: The data convention of the scale exhibit. Berlin-Center has 160 through links whose free-flow cost is
#: zero, 80 two-way pairs with dummy capacity and constant cost. No cost to a destination strictly
#: decreases along such a link, so the exhibit gives every such link this cost. Any value from 1e-9 to
#: 1e-3 loads all of the demand, and the smallest positive link cost on the network is 0.33. No other
#: network the exhibits solve has such a link.
ZERO_COST_THROUGH_LINK_COST = 1e-6

#: Networks read with their zones as dedicated centroid nodes although the header's first-through-node
#: entry permits transit. Chicago-Sketch's 387 zones are nodes of their own, each joined to one road node
#: by one connector in each direction, all of zero cost, so a route through a foreign zone returns to the
#: node it left. Blocking transit, as the header of every other network with centroid nodes does,
#: changes no shortest-path cost, no support and no loading, and removes the zero-cost two-cycle at each
#: zone. ``corpus.load`` applies it, and ``reproduction/tools/check_transit_reading.py`` compares the two
#: readings at every flow deposited for the network.
DEDICATED_CENTROID_NETWORKS = ("Chicago-Sketch",)

#: The trace of support identification: the iteration counts at which the practical route's loop is
#: stopped and the support it holds is frozen, polished and read against the deterministic equilibrium.
#: The loop rebuilds its support every ``support_rebuild_interval`` iterations, so the first count reads
#: the free-flow support. On the scale cell the loop settles at 52,011 iterations, which is the scale
#: exhibit's own row.
TRACE_ITERATIONS = (10, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 2000, 5000, 10000, 20000)

#: The cells the trace runs on: the scale cell, then Chicago-Sketch at tau 200, the largest tier network
#: at the same sharpness.
SCALE_TRACE_CELLS = SCALE_CELLS + (("Chicago-Sketch", 200.0),)

#: Accuracy against wall time on every consistency cell: the loop of the trace, with the free-flow
#: support solved first in the same task. Two stopping rules are read off the stages. The budget rule
#: takes, at a budget of each multiple of the free-flow solve time, the last stage whose loop time plus
#: its own solve time fits. The plateau rule stops at the first stage whose relative gap is more than
#: ``PLATEAU_RATIO`` of the previous stage's, and keeps the solved stage of smallest gap.
BUDGET_TRACE_CELLS = CONSISTENCY_CELLS
BUDGET_MULTIPLES = (1.0, 2.0, 5.0, 10.0)
PLATEAU_RATIO = 0.9

#: Path-based logit whose route set grows by column generation. It starts from each demanded pair's
#: free-flow shortest path under the destination rule, solves the logit equilibrium on the set to the
#: relative gap of the fixed-set model, and adds each pair's shortest path at the round's cost when it
#: is new, until a round adds no path or the round limit is reached.
PATHBASED_CG_CELLS = CONSISTENCY_CELLS
PATHBASED_CG_MAX_ROUNDS = 100

#: The user equilibrium restricted to the free-flow support. Its relative gap at its own cost is positive
#: exactly when no user-equilibrium flow is feasible on that support. Nothing in it depends on the
#: sharpness, so each network has one cell, filed under the sharpest grid value: the tier networks, and
#: the scale network under its data convention.
RESTRICTED_UE_CELLS = (tuple((name, TAU_GRID[-1]) for name in CERTIFICATE_TIER)
                       + tuple((name, TAU_GRID[-1]) for name, _ in SCALE_CELLS))

#: The exact route timed after the kernels are compiled, on the cells of the seven smaller networks whose
#: exact route takes under ten minutes, in its own sink and keeping no flows.
EXACT_TIMING_CELLS = (
    tuple(("SiouxFalls", tau) for tau in (1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0))
    + tuple(("Eastern-Massachusetts", tau) for tau in (5.0, 10.0, 20.0, 50.0, 100.0, 200.0))
    + tuple(("Berlin-Friedrichshain", tau) for tau in (1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0))
    + tuple(("Berlin-Prenzlauerberg-Center", tau) for tau in (50.0, 100.0, 200.0))
    + tuple(("Berlin-Tiergarten", tau) for tau in (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0))
    + tuple(("Berlin-Mitte-Center", tau) for tau in (100.0, 200.0))
    + tuple(("Anaheim", tau) for tau in (5.0, 50.0, 100.0, 200.0)))

#: Deterministic user equilibrium by Frank-Wolfe: the relative gap (total cost minus shortest-path cost
#: over total cost) at which it stops, the iteration limit, and the bisection steps of the exact line
#: search.
UE_RELATIVE_GAP = 1e-6
UE_MAX_ITERATIONS = 20000
UE_LINE_SEARCH_STEPS = 40

#: Every exhibit, by the name of its result sink, and the cells it produces.
EXHIBIT_CELLS = {
    "certificate_sweep": CERTIFICATE_CELLS,
    "convergence": CONVERGENCE_CELLS,
    "solution_set": SOLUTION_SET_CELLS,
    "screen": SCREEN_CELLS,
    "consistency": CONSISTENCY_CELLS,
    "regimes": REGIMES_CELLS,
    "certificate_tau": CERTIFICATE_TAU_CELLS,
    "sensitivity": SENSITIVITY_CELLS,
    "scale": SCALE_CELLS,
    "scale_trace": SCALE_TRACE_CELLS,
    "budget_trace": BUDGET_TRACE_CELLS,
    "pathbased_cg": PATHBASED_CG_CELLS,
    "restricted_ue": RESTRICTED_UE_CELLS,
    "exact_timing": EXACT_TIMING_CELLS,
    # The inventory re-reads every deposited certified flow of the raw grid.
    "inventory": CERTIFICATE_CELLS,
}

# ---------------------------------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------------------------------

#: Largest exponent argument float64 can carry, as a power of ten. The load ratio is clamped so that
#: ``ratio ** power`` stays representable. Above the clamp the cost is constant in flow and its
#: derivative vanishes.
FLOAT64_EXPONENT_HEADROOM = 250.0

#: Floor on capacity, guarding the division only. No benchmark network has a smaller positive capacity.
MIN_CAPACITY = 1e-9

# ---------------------------------------------------------------------------------------------------
# Efficient support
# ---------------------------------------------------------------------------------------------------

#: Width of the band within which two costs to a destination count as tied. Reduced costs are differences
#: of shortest-path potentials, so their error accumulates with path length; this sits several orders
#: above the float64 noise of such a sum and several orders below the smallest exclusion margin measured
#: on the networks.
TIE_TOLERANCE = 1e-10

#: Revision of the exclusion margin, the smallest routing excess (``excess_margin`` in the records), taken
#: over every ordinary link that is not strictly efficient, tied links included. Rows that record the
#: margin carry this stamp, and the tables read the margin from those rows.
MARGIN_REVISION = "ties_counted_2026_11_16"

#: Reduced cost within which a link counts as lying on a cost-minimal path, when the longest such path is
#: measured. Tighter than the tie band, because this is a property of one cost and not of two.
COST_MINIMAL_TOLERANCE = 1e-9

# ---------------------------------------------------------------------------------------------------
# Parallelism
# ---------------------------------------------------------------------------------------------------

#: Work below which a destination-parallel kernel costs more in thread-pool overhead than it saves,
#: measured as ``n_zones * n_links``. Crossing either threshold changes the running time and never the
#: result. The crossovers were measured separately for the two kernels: for the potentials it lies
#: between 2.8e5 and 1.1e6, and for the loading it lies near 1.1e6.
PARALLEL_MIN_WORK_POTENTIALS = 500_000
PARALLEL_MIN_WORK_LOADING = 1_000_000

# ---------------------------------------------------------------------------------------------------
# Simplicial search
# ---------------------------------------------------------------------------------------------------

#: Smallest pivot direction treated as positive in the ratio test.
PIVOT_TOLERANCE = 1e-11

#: Width within which two ratios count as tied, so that the lexicographic rule decides between them. The
#: rule makes the pivot sequence unique, which the door-in-door-out argument requires.
LEX_TOLERANCE = 1e-14

#: Smallest mass a mixture weight must carry to be treated as present.
WEIGHT_EPSILON = 1e-12

#: Width within which a weight counts as sitting on a bound of the unit interval. This decides which
#: branch of the complementarity condition applies, so it is wider than ``WEIGHT_EPSILON``, which is a
#: mass.
ACTIVE_TOLERANCE = 1e-9

#: Slack allowed on the implied base weight before a mixture is judged to lie outside the simplex.
SIMPLEX_SLACK = 1e-12

# ---------------------------------------------------------------------------------------------------
# Tie-pattern search
# ---------------------------------------------------------------------------------------------------
#
# Bounds on the enumeration that runs before the joint system. Each is a count and none is a wall clock,
# so the search, and with it the certificate, depends only on the network, the demand, the dispersion
# and the settings.

#: Contested links tried alone, and base links flipped while retrying one.
PATTERN_MAX_LINKS = 6
PATTERN_MAX_BASE_FLIPS = 2

#: Full solves the pattern search may spend before handing over to the joint system.
PATTERN_MAX_SOLVES = 60

#: Contested groups above which the pattern search is not attempted.
PATTERN_MAX_GROUPS = 12

#: Two-way contested pairs above which their orientations are not enumerated.
PATTERN_MAX_ORIENTATION_EDGES = 8

# ---------------------------------------------------------------------------------------------------
# Pre-flight thresholds
# ---------------------------------------------------------------------------------------------------

#: Share of demand no route can carry, above which a cell is not solved.
UNREACHABLE_LIMIT = 1e-6

#: Share of links whose capacity is at or below the floor, above which a network is reported.
ZERO_CAPACITY_LIMIT = 0.01

#: Share of links carrying capacity exactly one, above which the file has folded capacity into the BPR
#: coefficient and the load ratio is the flow itself. This is the criterion that leaves Barcelona and
#: Winnipeg out of ``NETWORKS``. It applies only where the exponent is above one: with a unit exponent the
#: cost is linear in flow whatever the capacity convention.
UNIT_CAPACITY_LIMIT = 0.5
UNIT_CAPACITY_EXPONENT = 1.0

#: Zones above which the pre-flight does not measure unreachable demand, which needs one shortest-path
#: pass per zone. Above this the fields are recorded as not measured.
REACHABILITY_MAX_ZONES = 1000

#: Load ratio below which the representability clamp is reachable in practice.
REACHABLE_RATIO = 1e3

# ---------------------------------------------------------------------------------------------------
# Comparator
# ---------------------------------------------------------------------------------------------------

#: Iterations of the full-graph value recursion, a cyclic-graph fixed point with no ordered sweep.
VALUE_ITERATIONS = 400

#: Revision of the full-graph comparator: the destination rule of the supports applied to the screen and
#: the loading, and walk sums taken with the shortest-path weight divided out. Records of the comparator
#: sinks carry it.
COMPARATOR_REVISION = "scaled_walk_sums_2026_11_13"

#: Zones up to which the transit-permitted screen is computed exactly, as the largest radius over the
#: demanded destinations with that destination's outgoing links removed. Above it the global radius, an
#: upper bound, is recorded, and the record says so.
SCREEN_EXACT_MAX_ZONES = 1000

#: Full-graph equilibrium: the relative flow residual ``||x - L(t(x))|| / ||x||`` at which the returned
#: flow counts as converged. The equilibrium minimises the cost-space program with L-BFGS-B and exact walk
#: sums by sparse LU, which reaches a residual of about 1e-7 in double precision; the target is 1e-6, the
#: relative gap the path-based model is solved to. ``FULL_GRAPH_OUTER`` and ``FULL_GRAPH_STEP`` are the
#: iteration limit and the constant step of the averaging solver of Baillon and Cominetti (2008,
#: Section 5), which the screen's diagnostics use.
FULL_GRAPH_TOLERANCE = 1e-6
FULL_GRAPH_OUTER = 5000
FULL_GRAPH_STEP = 0.125

#: Points of the lower dispersion ``nu0`` tried when the a priori bound of the consistency exhibit is
#: evaluated, spaced between the free-flow threshold and the cell's own dispersion. The bound holds at
#: every one of them, and the record keeps the smallest value.
BOUND_NU0_POINTS = 8

# ---------------------------------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------------------------------

#: Identifier for the support-gate revision. Results produced under different revisions are not
#: comparable, and the validator refuses to mix them.
GATE_REVISION = "transit_2026_09_03"

#: Directories whose contents decide whether the working tree differs from the recorded commit. Results
#: are excluded, because a run writes its own output.
CODE_PATHS = ("src", "reproduction", "tests")


class DeadlineReached(Exception):
    """Raised where a solve crosses its wall-clock budget, so the caller unwinds and checkpoints.

    Declared here because several solvers raise it.
    """


@dataclass(frozen=True)
class Settings:
    """Resolved settings for one run, recorded with every result it produces.

    Defaults are the values the reported results were produced under. Pass an instance to vary them.
    """

    #: Consecutive support rebuilds that must leave every node potential within the dead band before
    #: phase one stops. An unchanged potential table implies an unchanged support. The job of phase one
    #: is to freeze the support, which it does in finite time, and not to converge the flow.
    support_stable_rebuilds: int = 3

    #: Relative threshold on the phase-one flow update, a secondary stopping criterion.
    flow_tolerance: float = 1e-9

    #: Relative residual the frozen-support solve is driven to.
    residual_tolerance: float = 1e-10

    #: Fraction of ``residual_tolerance`` the solver is asked for. The answer is graded after the iterate
    #: is clipped to the nonnegative orthant, and the clip moves the point by an amount of the order of
    #: the tolerance itself, so the solver is asked for a tenth.
    residual_margin: float = 0.1

    #: Exponent of the averaging step ``1 / k ** step_power``. One gives the harmonic step.
    step_power: float = 1.0

    #: Half-width of the potential dead band, as a fraction of the median free-flow cost. A node
    #: potential is updated only when it moves by more than this, which stops near-tied arcs flipping
    #: indefinitely and freezes the support onto one admissible selection at an error of the same order.
    potential_dead_band: float = 0.05

    #: Outer iterations between support rebuilds. The support moves slowly relative to the flow, so
    #: rebuilding less often saves time without approximating.
    support_rebuild_interval: int = 10

    #: Iterations phase one and the inclusion scheme may take, or ``None`` for no limit, the default. A
    #: run is bounded by its wall-clock budget instead, and its state is checkpointed, so a cell too long
    #: for one job continues in the next.
    max_phase1_iterations: int | None = None

    #: Iterations of the frozen-support solve, or ``None`` for no limit.
    max_newton_iterations: int | None = None

    #: Pivots the guaranteed branch may take within one level, or ``None`` for no limit. The branch
    #: terminates finitely.
    max_pivots: int | None = None

    #: Pivot ceilings the face ladder tries in turn before descending to the next rung. A single entry of
    #: ``None`` means each rung runs until it converges, reaches the mesh floor, or the wall clock stops it.
    ladder_budgets: tuple = (None,)

    #: Mesh halvings the simplicial search may perform, and the starting grid. The error at each level is
    #: one mesh. Fifty halvings of a grid of four take the mesh below float64's resolution, so the mesh
    #: floor stops the search first.
    simplicial_levels: int = 50
    simplicial_grid: int = 4

    #: Times a collapsed class may be split when its members' gaps disagree at the returned point, or
    #: ``None`` for the bound the argument gives: each split strictly increases the class count, which
    #: cannot exceed the number of tied groups.
    max_class_refinements: int | None = None

    #: Target for the two approximation clauses of the guaranteed branch.
    pivot_epsilon: float = 1e-6

    #: Perturbation separating the two tie-break selections used to bound the solution set. Applied to
    #: the cost that defines the support and not to the cost flow is loaded at, so it selects among
    #: supports at a tie without moving the equilibrium.
    tiebreak_scale: float = 0.05

    #: Length of the trailing window over which the inclusion scheme collects distinct supports. A tie
    #: shows as two supports recurring within one window, so the window must be long enough that a support
    #: alternating slowly is seen twice.
    inclusion_window: int = 300

    #: Consecutive complete windows whose envelope must be identical before the inclusion scheme may stop
    #: on the envelope rather than on support recurrence, or ``None`` to leave the rule off, the default.
    #: The envelope, the per-destination intersection and union of the window's supports, is what the
    #: face solver consumes. The cells that use the rule are declared in ``DIRECT_FACE_CELLS``.
    envelope_stable_windows: int | None = None

    #: Relative conservation error above which a flow is judged not to carry its demand, as a fraction of
    #: total demand. Well above the accumulation of ``n_links`` additions in float64.
    conservation_tolerance: float = 1e-6

    #: Resident memory above which a long solve writes its state and stops resumably, in mebibytes, or
    #: ``None`` for no ceiling.
    memory_ceiling_mb: float | None = None

    #: Seconds between checkpoint writes inside any loop that can run long. The state is overwritten in
    #: place and the write is atomic, so a job stopped by the scheduler continues from its last write. A
    #: time interval rather than an iteration count, because the state is not the same size on every
    #: network.
    checkpoint_seconds: float = 600.0

    #: Seconds between progress lines while a cell is solving.
    progress_seconds: float = 120.0

    #: Seed for every randomised search in the package.
    seed: int = 0

    def as_record(self) -> dict:
        """The settings as a plain dictionary, for stamping onto a result record."""
        return asdict(self)


DEFAULTS = Settings()
