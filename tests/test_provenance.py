"""The provenance stamp names the code that produced a record, with or without git."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from endogenous_sue.provenance import tree_digest


def _tree(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class TreeDigestTest(unittest.TestCase):
    def test_two_copies_of_the_same_code_agree_and_an_edit_is_seen(self):
        files = {"src/pkg/a.py": "x = 1\n", "reproduction/b.py": "y = 2\n", "tests/test_c.py": "z = 3\n"}
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            _tree(Path(one), files)
            _tree(Path(two), files)
            first = tree_digest(Path(one))
            self.assertTrue(first.startswith("tree-"))
            self.assertEqual(first, tree_digest(Path(two)))
            (Path(two) / "src/pkg/a.py").write_text("x = 2\n")
            self.assertNotEqual(first, tree_digest(Path(two)))

    def test_a_rename_changes_the_digest_even_when_the_bytes_do_not(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            _tree(Path(one), {"src/a.py": "x = 1\n"})
            _tree(Path(two), {"src/b.py": "x = 1\n"})
            self.assertNotEqual(tree_digest(Path(one)), tree_digest(Path(two)))

    def test_bytecode_written_by_the_run_does_not_change_the_digest(self):
        with tempfile.TemporaryDirectory() as root:
            _tree(Path(root), {"src/pkg/a.py": "x = 1\n"})
            before = tree_digest(Path(root))
            _tree(Path(root), {"src/pkg/__pycache__/a.cpython-311.pyc": "compiled",
                               "src/pkg/__pycache__/a.f-1.py311.nbi": "numba index"})
            self.assertEqual(before, tree_digest(Path(root)))

    def test_an_empty_tree_is_not_given_a_digest(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(tree_digest(Path(root)))


if __name__ == "__main__":
    unittest.main()
