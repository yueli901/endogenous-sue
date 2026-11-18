"""The validator judges the rows the tables read, and says how many it set aside."""
from __future__ import annotations

import unittest

from endogenous_sue.config import COMPARATOR_REVISION, GATE_REVISION
from reproduction.tools.build_tables import latest_tau
from reproduction.tools.validate_results import check_vintage, current_rows


def _row(network, tau, revision=COMPARATOR_REVISION, **fields):
    return dict(network=network, tau=tau, gate_revision=GATE_REVISION, comparator_revision=revision,
                **fields)


class CurrentRowsTest(unittest.TestCase):
    def test_a_rerun_cell_is_judged_on_its_last_row_which_is_the_one_the_tables_read(self):
        records = [_row("A", 1.0, certified=False), _row("B", 1.0, certified=True),
                   _row("A", 1.0, certified=True)]
        current, replaced = current_rows("certificate_tau", records)
        self.assertEqual(replaced, 1)
        self.assertEqual(current, [records[1], records[2]])
        self.assertEqual(sorted(map(id, current)), sorted(map(id, latest_tau(records).values())))

    def test_a_cell_that_was_not_rerun_keeps_its_row_and_a_mixture_is_still_refused(self):
        records = [_row("A", 1.0, revision="earlier"), _row("B", 1.0, revision="earlier"),
                   _row("A", 1.0)]
        current, replaced = current_rows("consistency", records)
        self.assertEqual(replaced, 1)
        problems, _ = check_vintage("consistency", current)
        self.assertEqual(len(problems), 1)
        self.assertIn("2 comparator revisions", problems[0])
        # Once the second cell is rerun as well, the sink is of one revision and passes.
        current, replaced = current_rows("consistency", records + [_row("B", 1.0)])
        self.assertEqual(replaced, 2)
        self.assertEqual(check_vintage("consistency", current), ([], []))

    def test_a_sink_whose_cells_are_never_rerun_in_place_is_read_whole(self):
        records = [dict(network="A", mu=1.0), dict(network="A", mu=1.0)]
        self.assertEqual(current_rows("certificate_sweep", records), (records, 0))

    def test_two_path_set_sizes_on_one_cell_are_two_cells_of_the_sensitivity_run(self):
        records = [_row("A", 10.0, pathbased_k=16), _row("A", 10.0, pathbased_k=64),
                   _row("A", 10.0, pathbased_k=16)]
        current, replaced = current_rows("sensitivity", records)
        self.assertEqual(replaced, 1)
        self.assertEqual(current, [records[1], records[2]])

    def test_a_row_without_its_cell_key_is_kept_and_left_for_the_other_checks_to_report(self):
        records = [dict(network="A"), _row("A", 1.0)]
        self.assertEqual(current_rows("regimes", records), (records, 0))


if __name__ == "__main__":
    unittest.main()


class ReferencedFlowTest(unittest.TestCase):
    """A row that names a deposited flow is held to the version of that flow on disk."""

    def _check(self, **fields):
        import hashlib
        import tempfile
        from pathlib import Path

        from reproduction.tools.validate_results import check_referenced_flows
        with tempfile.TemporaryDirectory() as root:
            flows = Path(root, "flows")
            flows.mkdir()
            (flows / "any.npz").write_bytes(b"the deposited flow")
            digest = hashlib.sha256(b"the deposited flow").hexdigest()[:16]
            record = dict(network="A", mu=1.0, **{key: (digest if value == "current" else value)
                                                 for key, value in fields.items()})
            return check_referenced_flows("any", [record], Path(root))

    def test_the_settled_flow_of_a_trace_row_is_checked_like_a_certified_flow(self):
        self.assertEqual(self._check(settled_flow_file="any.npz", settled_flow_sha256="current"),
                         ([], []))
        problems, _ = self._check(settled_flow_file="any.npz", settled_flow_sha256="0" * 16)
        self.assertEqual(len(problems), 1)
        self.assertIn("different version of any.npz", problems[0])

    def test_a_certified_flow_is_still_checked(self):
        self.assertEqual(self._check(flow_file="any.npz", flow_sha256="current"), ([], []))
        problems, _ = self._check(flow_file="any.npz", flow_sha256="0" * 16)
        self.assertEqual(len(problems), 1)

    def test_a_row_that_names_no_flow_is_passed_over(self):
        self.assertEqual(self._check(settled_flow_file=None, settled_flow_sha256=None), ([], []))
