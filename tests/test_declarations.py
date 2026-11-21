"""The declarations a run is judged against: the networks, the tier, and the cells a job array indexes."""
import re
from pathlib import Path

from endogenous_sue.config import (
    CERTIFICATE_CELLS,
    CERTIFICATE_EXCLUDED,
    CERTIFICATE_TIER,
    DIAMETER_NETWORKS,
    DISPERSIONS,
    EXHIBIT_CELLS,
    FACE_CELL,
    NETWORKS,
    OSCILLATION_PANELS,
    SCREEN_NETWORKS,
)

HPC = Path(__file__).resolve().parents[1] / "reproduction" / "cluster"


def test_the_tier_and_the_screen_are_drawn_from_the_networks_read():
    assert set(CERTIFICATE_TIER) <= set(NETWORKS)
    assert tuple(SCREEN_NETWORKS) == tuple(NETWORKS)
    assert len(set(NETWORKS)) == len(NETWORKS)


def test_the_cells_cover_the_declarations():
    assert (len(CERTIFICATE_CELLS)
            == len(CERTIFICATE_TIER) * len(DISPERSIONS) - len(CERTIFICATE_EXCLUDED))
    assert {cell[0] for cell in CERTIFICATE_CELLS} == set(CERTIFICATE_TIER)
    assert {cell[1] for cell in CERTIFICATE_CELLS} == set(DISPERSIONS)


def test_the_excluded_cell_is_outside_both_raw_grid_sweeps_of_the_tier():
    """The solution-set counts and the certificate counts are stated over one set of cells."""
    for excluded in CERTIFICATE_EXCLUDED:
        cell = (excluded[0], float(excluded[1]))
        for name in ("certificate_sweep", "solution_set"):
            assert cell not in {(n, float(m)) for n, m in EXHIBIT_CELLS[name]}, \
                f"{name} declares {cell}"


def _array_size(script: Path) -> int:
    """The number of tasks a job script's --array line declares."""
    text = script.read_text()
    match = re.search(r"#SBATCH --array=(\d+)-(\d+)", text)
    assert match, f"{script.name} declares no array range"
    return int(match.group(2)) - int(match.group(1)) + 1


def test_the_certificate_job_array_is_sized_to_its_declared_cells():
    assert _array_size(HPC / "certificate_sweep.slurm") == len(CERTIFICATE_CELLS)


def test_no_job_script_repeats_a_network_name():
    """Job scripts resolve their cells with reproduction/tools/cells.py."""
    for script in sorted(HPC.glob("*.slurm")):
        text = script.read_text()
        for name in NETWORKS:
            assert name not in text, f"{script.name} names {name}"


def test_every_exhibit_declares_its_cells():
    for name in ("certificate_sweep", "convergence", "solution_set", "screen", "consistency", "regimes",
                 "inventory", "certificate_tau", "sensitivity", "scale", "scale_trace", "budget_trace",
                 "pathbased_cg", "restricted_ue", "exact_timing"):
        assert name in EXHIBIT_CELLS, f"{name} declares no cells"
        assert EXHIBIT_CELLS[name], f"{name} declares an empty cell set"


def test_every_declared_cell_is_on_a_network_the_study_reads():
    for name, cells in EXHIBIT_CELLS.items():
        for network, _ in cells:
            assert network in NETWORKS, f"{name} declares {network}"


def test_the_trace_runs_on_the_scale_cell_and_then_on_consistency_cells():
    cells = EXHIBIT_CELLS["scale_trace"]
    scale = tuple(EXHIBIT_CELLS["scale"])
    assert tuple(cells[:len(scale)]) == scale
    consistency = {(network, float(tau)) for network, tau in EXHIBIT_CELLS["consistency"]}
    for network, tau in cells[len(scale):]:
        assert (network, float(tau)) in consistency, f"the trace declares {network} at tau {tau}"


def test_the_face_cell_is_a_cell_of_the_certificate_sweep():
    certificate = {tuple(cell) for cell in EXHIBIT_CELLS["certificate_sweep"]}
    assert tuple(FACE_CELL) in certificate


def test_the_figures_have_the_cells_they_plot():
    convergence = {tuple(cell) for cell in EXHIBIT_CELLS["convergence"]}
    for cell in OSCILLATION_PANELS:
        assert tuple(cell) in convergence, f"figure 2 plots {cell}, which the convergence exhibit omits"
    solution_set = {network for network, _ in EXHIBIT_CELLS["solution_set"]}
    for network in DIAMETER_NETWORKS:
        assert network in solution_set, f"figure 3 plots {network}, which is not measured"


def test_the_unit_capacity_criterion_needs_a_steep_exponent():
    """The Braess example has unit capacity on every link and a unit exponent, so its cost is linear in
    flow and the criterion admits it. Barcelona and Winnipeg fold capacity into the BPR coefficient."""
    from helpers import require_networks

    # Only this test reads the benchmark files, so the guard is here rather than on the module.
    require_networks()

    from endogenous_sue import corpus as benchmark
    from endogenous_sue.preflight import inspect_network

    for name in ("Braess-Example", "SiouxFalls"):
        network, demand = benchmark.load(name)
        report = inspect_network(name, network, demand)
        assert not report.warnings, f"{name}: {report.warnings}"

    for name in ("Barcelona", "Winnipeg"):
        network, demand = benchmark.load(name)
        report = inspect_network(name, network, demand)
        assert any("exclusion criterion" in message for message in report.warnings), name


def test_every_exhibit_that_records_the_exclusion_margin_stamps_its_revision():
    """The tables read the margin only from rows that carry the current stamp."""
    records_margin = re.compile(r"(?<![A-Za-z_])(?:ue_)?excess_margin=")
    exhibits = sorted((HPC.parent / "exhibits").glob("*.py"))
    recording = [path for path in exhibits if records_margin.search(path.read_text())]
    assert {path.stem for path in recording} >= {"inventory", "consistency", "regimes"}
    for path in recording:
        assert "margin_revision=MARGIN_REVISION" in path.read_text(), path.name


def test_no_job_script_resolves_a_path_through_its_own_location():
    """Slurm runs a copy of the script from a spool directory, so `dirname $0` is not the checkout."""
    for script in sorted(HPC.glob("*.slurm")):
        for number, line in enumerate(script.read_text().splitlines(), start=1):
            code = line.split("#", 1)[0]
            assert "dirname" not in code, f"{script.name}:{number} resolves a path through $0"


def test_every_job_script_checks_its_inputs_before_it_runs_anything():
    for script in sorted(HPC.glob("*.slurm")):
        text = script.read_text()
        assert "== inputs ==" in text, f"{script.name} names no inputs to check"
        assert "MISSING" in text, f"{script.name} does not fail on a missing input"


def test_every_job_script_exits_with_the_status_of_its_python():
    """Slurm records the exit status of the last command, and every script ends by printing sacct."""
    for script in sorted(HPC.glob("*.slurm")):
        text = script.read_text()
        if "status=$?" not in text:
            continue
        assert re.search(r"^exit \$status\s*$", text, re.MULTILINE), script.name
