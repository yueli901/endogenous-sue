"""Run the test suite without pytest.

The tests are written in the ordinary pytest style, so ``python -m pytest tests`` is the normal way to run
them. This runner exists so that the suite can also be run in an environment where pytest is not
installed, which is the situation a reader is most likely to be in on a first checkout.
"""
from __future__ import annotations

import importlib.util
import sys
import time
import traceback
import unittest
from pathlib import Path
from unittest import SkipTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_case(stem: str, case: type):
    """Run one TestCase class method by method, reporting each like a module-level test."""
    passed = failed = skipped = 0
    failures = []
    for test in unittest.defaultTestLoader.loadTestsFromTestCase(case):
        label = f"{stem}.{case.__name__}.{test._testMethodName}"
        result = unittest.TestResult()
        started = time.perf_counter()
        test.run(result)
        seconds = time.perf_counter() - started
        if result.skipped:
            skipped += 1
            print(f"  SKIP  {label}  ({result.skipped[0][1]})", flush=True)
        elif result.failures or result.errors:
            failed += 1
            failures.append((label, (result.failures or result.errors)[0][1]))
            print(f"  FAIL  {label}  ({seconds:.2f}s)", flush=True)
        else:
            passed += 1
            print(f"  PASS  {label}  ({seconds:.2f}s)", flush=True)
    return passed, failed, skipped, failures


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    files = ([HERE / f"test_{a}.py" if not a.endswith(".py") else Path(a) for a in argv]
             if argv else sorted(HERE.glob("test_*.py")))
    passed = failed = skipped = 0
    failures = []
    for path in files:
        try:
            module = load(path)
        except SkipTest as exc:
            skipped += 1
            print(f"  SKIP  {path.stem}  ({exc})", flush=True)
            continue
        for name in sorted(vars(module)):
            item = getattr(module, name)
            if (isinstance(item, type) and issubclass(item, unittest.TestCase)
                    and item.__module__ == module.__name__):
                # Test classes, which pytest collects and an earlier version of this runner did not: it
                # reported a suite with every class-based test silently left out as passing.
                outcome = _run_case(path.stem, item)
                passed, failed, skipped = (passed + outcome[0], failed + outcome[1],
                                           skipped + outcome[2])
                failures.extend(outcome[3])
                continue
            if not name.startswith("test_"):
                continue
            fn = item
            if not callable(fn):
                continue
            started = time.perf_counter()
            try:
                fn()
                passed += 1
                print(f"  PASS  {path.stem}.{name}  ({time.perf_counter() - started:.2f}s)",
                      flush=True)
            except SkipTest as exc:
                skipped += 1
                print(f"  SKIP  {path.stem}.{name}  ({exc})", flush=True)
            except Exception:
                failed += 1
                failures.append((f"{path.stem}.{name}", traceback.format_exc()))
                print(f"  FAIL  {path.stem}.{name}  ({time.perf_counter() - started:.2f}s)",
                      flush=True)
    for name, tb in failures:
        print(f"\n{'=' * 78}\n{name}\n{'=' * 78}\n{tb}")
    summary = f"{passed} passed, {failed} failed"
    if skipped:
        summary += f", {skipped} skipped"
    print(f"\n{summary}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
