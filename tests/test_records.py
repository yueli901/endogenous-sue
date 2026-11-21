"""Result sinks: how a sweep's records are written and read back.

A sweep run as a job array writes one shard per task, and every reader takes the shards together.
"""
import json
import tempfile
from pathlib import Path

from reproduction.exhibits.records import load_records, sink_paths


def _write(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_shards_are_read_together_with_the_plain_sink():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "consistency").mkdir()
        (root / "certificate_sweep").mkdir()
        _write(root / "consistency.jsonl", [{"network": "A", "mu": 1.0}])
        _write(root / "consistency" / "B.jsonl", [{"network": "B", "mu": 1.0}])
        _write(root / "consistency" / "C.jsonl", [{"network": "C", "mu": 2.0}])
        _write(root / "certificate_sweep" / "D.jsonl", [{"network": "D", "mu": 1.0}])

        assert len(sink_paths("consistency", root)) == 3
        assert {record["network"] for record in load_records("consistency", root)} == {"A", "B", "C"}
        assert {record["network"] for record in load_records("certificate_sweep", root)} == {"D"}


def test_an_absent_sink_reads_as_nothing_rather_than_raising():
    with tempfile.TemporaryDirectory() as directory:
        assert sink_paths("consistency", Path(directory)) == []
        assert load_records("consistency", Path(directory)) == []


def test_one_exhibit_does_not_read_another_exhibits_shards():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "scale_trace").mkdir()
        _write(root / "scale_trace" / "Anaheim.jsonl", [{"network": "Anaheim", "tau": 1.0}])
        assert sink_paths("scale", root) == []
        assert len(sink_paths("scale_trace", root)) == 1


def test_an_exhibit_without_a_declaration_keeps_its_own_dispersion_grid():
    """The witness is a fixed synthetic network and declares its own grid."""
    from endogenous_sue.config import WITNESS_DISPERSIONS
    from reproduction.exhibits.records import Exhibit

    exhibit = Exhibit("witness", "the witness", networks=False)
    exhibit.parser.set_defaults(dispersions=",".join(str(mu) for mu in WITNESS_DISPERSIONS))
    with tempfile.TemporaryDirectory() as directory:
        exhibit.parse(["--out", str(Path(directory) / "witness.jsonl")])
        assert exhibit.dispersions == list(WITNESS_DISPERSIONS)


def test_a_declared_exhibit_refuses_a_network_it_does_not_declare():
    from reproduction.exhibits.records import Exhibit

    exhibit = Exhibit("certificate_sweep", "the certificate sweep")
    with tempfile.TemporaryDirectory() as directory:
        exhibit.parse(["--out", str(Path(directory) / "out.jsonl"), "--networks", "Braess-Example"])
        try:
            _ = exhibit.cells
        except SystemExit as exit_code:
            assert "does not declare" in str(exit_code)
        else:
            raise AssertionError("an undeclared network was accepted")


def test_an_uncapped_setting_can_still_be_overridden():
    """The override type comes from the annotation, so a setting whose default is ``None`` can be set."""
    from endogenous_sue.config import DEFAULTS
    from reproduction.exhibits.records import _apply_overrides

    assert DEFAULTS.max_newton_iterations is None
    changed = _apply_overrides(DEFAULTS, ["max_newton_iterations=2", "memory_ceiling_mb=1024"])
    assert changed.max_newton_iterations == 2
    assert changed.memory_ceiling_mb == 1024.0


def test_clearing_one_cell_does_not_delete_another():
    """A dispersion is formatted with %g, so mu=1's stem is a prefix of mu=10's name."""
    from reproduction.exhibits.records import Exhibit

    with tempfile.TemporaryDirectory() as directory:
        exhibit = Exhibit("convergence", "test")
        exhibit.parse(["--checkpoint-dir", directory])
        room = Path(directory)
        for name in ("convergence_Net_mu1.npz", "convergence_Net_mu1_face.npz",
                     "convergence_Net_mu10.npz", "convergence_Net_mu10.npz.partial",
                     "convergence_Net_mu10_face.npz"):
            (room / name).write_bytes(b"x")

        exhibit.clear_checkpoint("Net", 1.0)
        survived = sorted(path.name for path in room.iterdir())
        assert survived == ["convergence_Net_mu10.npz", "convergence_Net_mu10.npz.partial",
                            "convergence_Net_mu10_face.npz"], survived

        exhibit.clear_checkpoint("Net", 10.0)
        assert not list(room.iterdir()), "the cell's own files, including .partial, must all go"


def test_the_convergence_exhibit_names_its_certificate_for_what_it_tests():
    """``convergence`` calls ``certify`` with no mixture, so its verdict is strictness only, and the
    fields say so."""
    import inspect
    import re

    from reproduction.exhibits import convergence

    source = inspect.getsource(convergence.main)
    assert "strictly_certified=" in source
    assert "strict_certificate_kind=" in source
    assert "strict_certify_seconds=" in source
    for bare in ("certified", "certificate_kind", "certify_seconds"):
        # At a word boundary: ``strictly_certified`` contains ``certified``.
        assert not re.search(rf"(?<![A-Za-z0-9_]){bare}\s*=", source), bare
    assert "certify(net, od, mu, polished.x, settings=settings)" in source


def test_a_terminal_round_records_a_stopped_cell_instead_of_leaving_it_absent():
    """Without ``--terminal`` a budget-stopped cell writes nothing, so a later run resumes it. With it,
    the cell is recorded as unresolved."""
    from reproduction.exhibits.records import Exhibit

    for terminal, expected in ((False, 0), (True, 1)):
        with tempfile.TemporaryDirectory() as directory:
            sink = Path(directory) / "certificate_sweep.jsonl"
            exhibit = Exhibit("certificate_sweep", "the certificate sweep")
            argv = ["--out", str(sink), "--networks", "SiouxFalls", "--dispersions", "1"]
            exhibit.parse(argv + (["--terminal"] if terminal else []))
            exhibit.to_be_continued("SiouxFalls", 1.0, "the time budget", iterations=4045)
            rows = ([json.loads(line) for line in sink.read_text().splitlines()]
                    if sink.exists() else [])
            assert len(rows) == expected, (
                f"terminal={terminal} wrote {len(rows)} row(s), expected {expected}")
            if terminal:
                assert rows[0]["unresolved"] is True
                assert rows[0]["converged"] is False
                assert rows[0].get("certified") is None, "a cell never certified records null"
                assert rows[0]["iterations"] == 4045
