"""Check the stored results before any number is read off them.

*Vintage.* Every record carries the gate revision it was produced under, and the comparator sinks carry
the comparator revision as well. A file mixing revisions is refused.

*Settings.* The records of one file share their solver settings, apart from those declared per cell.

*Convergence.* A record that stopped on an iteration limit is reported, and so is a frozen-support solve
that returned its flow above the tolerance. A comparison arm that stopped before its tolerance (the
full-graph reference or the path-based model of a consistency row) is listed apart, because the tables
mark that cell and draw no comparison on it.

*Coverage.* Every exhibit declares the cells it must produce, in ``config.EXHIBIT_CELLS``. A sink missing
a declared cell is a problem.

*Referenced flows.* A record naming a deposited flow is checked against that flow, or against the tracked
manifest of digests.

*Generated macros.* With ``--tex``, every generated macro the TeX sources use must match what the table
builder emits. Under ``--strict`` a generated macro the sources declare but do not use is a problem too.

Exit status is non-zero when any check reports a problem.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from endogenous_sue import config
from endogenous_sue.config import (
    COMPARATOR_REVISION,
    EXHIBIT_CELLS,
    GATE_REVISION,
    TAU_EXHIBITS,
)
from reproduction.exhibits.records import STOPPED_SHORT_STATUSES, sink_paths

RESULTS = REPO_ROOT / "results" / "reproduce"
MACRO_PATTERN = re.compile(r"\\newcommand\{\\([A-Z][A-Z]+)\}\{(.*)\}\s*$")

#: The sinks the paper is built from.
SINKS = ["certificate_sweep", "convergence", "solution_set", "witness", "screen", "consistency", "regimes",
         "inventory", "certificate_tau", "sensitivity", "scale", "scale_trace", "budget_trace",
         "pathbased_cg", "restricted_ue", "exact_timing", "witness_certified"]

#: Sinks that declare no cell set, with the reason. Every other exhibit is checked against
#: ``config.EXHIBIT_CELLS``.
PARTIAL_BY_DESIGN = {
    "witness": "a synthetic network swept over a dispersion grid the exhibit declares itself",
    "witness_certified": "the witness's own grid, every candidate support solved in high precision",
}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


#: Sinks produced with the full-graph comparator, which carry the comparator revision as well as the gate
#: revision.
COMPARATOR_SINKS = ("screen", "consistency", "regimes", "sensitivity", "budget_trace", "pathbased_cg")


#: What identifies a cell in the sinks a rerun appends to. The last row written for a cell is the one
#: read. A sink not listed here is read whole.
RERUN_KEYS = {
    "screen": ("network", "tau"),
    "consistency": ("network", "tau"),
    "regimes": ("network", "tau"),
    "certificate_tau": ("network", "tau"),
    "sensitivity": ("network", "tau", "pathbased_k"),
    "scale": ("network", "tau"),
    "scale_trace": ("network", "tau"),
    "budget_trace": ("network", "tau"),
    "pathbased_cg": ("network", "tau"),
    "restricted_ue": ("network", "tau"),
    "exact_timing": ("network", "tau"),
}

#: Sinks whose times are compared across models or divided into budgets. Each current row must say the
#: kernels were compiled before its first timed call.
WARM_TIMED_SINKS = ("budget_trace", "exact_timing")


def current_rows(name, records):
    """The rows a table reads, and how many earlier rows of the same cells they replace.

    A sink is append-only, so a cell that is rerun holds its earlier row and its later one, and the
    table builder reads the last written (``build_tables.latest_tau``). The checks judge those same
    rows. A row is replaced only by a later row of its own cell.
    """
    key = RERUN_KEYS.get(name)
    if key is None:
        return records, 0
    last = {}
    for position, record in enumerate(records):
        if all(record.get(field) is not None for field in key):
            last[tuple(record[field] for field in key)] = position
    keep = set(last.values())
    current = [record for position, record in enumerate(records)
               if position in keep or not all(record.get(field) is not None for field in key)]
    return current, len(records) - len(current)


def check_warm(name, records):
    """A timed sink of ``WARM_TIMED_SINKS`` whose rows were timed before the kernels were compiled."""
    if name not in WARM_TIMED_SINKS:
        return [], []
    key_name = _cell_key(name)
    cold = [f"{record.get('network', '?')} {key_name}={record.get(key_name, '?')}"
            for record in records if record.get("kernels_warmed") is not True]
    if cold:
        return [f"{name}: {len(cold)} row(s) timed without the kernels compiled first "
                f"({', '.join(cold[:4])}{', and more' if len(cold) > 4 else ''})"], []
    return [], []


def check_vintage(name, records):
    revisions = sorted({record.get("gate_revision") for record in records})
    if len(revisions) > 1:
        return [f"{name}: records from {len(revisions)} gate revisions in one file, {revisions}"], []
    if revisions and revisions[0] != GATE_REVISION:
        return [f"{name}: gate revision {revisions[0]!r} is not the current {GATE_REVISION!r}"], []
    if name in COMPARATOR_SINKS:
        comparator = sorted({str(record.get("comparator_revision")) for record in records})
        if len(comparator) > 1:
            return [f"{name}: records from {len(comparator)} comparator revisions in one file, "
                    f"{comparator}"], []
        if comparator and comparator[0] != COMPARATOR_REVISION:
            return [f"{name}: comparator revision {comparator[0]!r} is not the current "
                    f"{COMPARATOR_REVISION!r}"], []
    return [], []


#: Settings a cell may differ from the run on, and the declarations that name the cells and the value.
#: Any other setting that varies between the rows of one file means two runs were mixed.
PER_CELL_SETTINGS = {"envelope_stable_windows": ("DIRECT_FACE_CELLS", "DIRECT_FACE_ENVELOPE_WINDOWS")}


def check_settings(name, records):
    problems = []
    for field, (cells_name, value_name) in PER_CELL_SETTINGS.items():
        cells = getattr(config, cells_name, ())
        expected = getattr(config, value_name, None)
        declared = {(n, float(m)) for n, m in cells}
        for record in records:
            carried = (record.get("settings") or {}).get(field)
            if carried is None:
                continue
            cell = (record.get("network"), float(record.get("mu", 0.0)))
            if cell not in declared:
                problems.append(f"{name}: {cell[0]} mu={cell[1]:g} carries {field}={carried!r}, "
                                f"which only {cells_name} declares")
            elif carried != expected:
                problems.append(f"{name}: {cell[0]} mu={cell[1]:g} carries {field}={carried!r}, "
                                f"not the declared {value_name}={expected!r}")

    def comparable(record):
        settings = dict(record.get("settings") or {})
        for field in PER_CELL_SETTINGS:
            settings.pop(field, None)
        return json.dumps(settings, sort_keys=True)

    seen = {comparable(record) for record in records}
    if len(seen) > 1:
        problems.append(f"{name}: records produced under {len(seen)} different settings in one file")
    if problems:
        return problems, []
    return [], []


#: Phase-two outcomes that returned a flow without reaching the tolerance.
INCOMPLETE_POLISH = ("newton_krylov_incomplete", "damped_averaging", "time budget")


#: Sinks whose tables mark a comparison arm that stopped short and draw no comparison on its cell
#: (``build_tables._distance_table`` and the dichotomy figure). In any other sink the arm's status is
#: the status of the record.
ARMS_MARKED_BY_TABLES = ("consistency", "budget_trace", "pathbased_cg")


def _cell_key(name) -> str:
    """The grid a sink's cells are declared on, which is also how a cell is named in a message."""
    return "tau" if name in TAU_EXHIBITS else "mu"


def check_convergence(name, records):
    """Records that claim an equilibrium without having reached one.

    A row marked ``unresolved`` records that the support did not settle within the cell's budget. It
    carries ``None`` for everything the solve did not measure and is reported, not counted.
    """
    unconverged = []
    unresolved = []
    short = []
    key_name = _cell_key(name)
    for record in records:
        cell = f"{record.get('network', '?')} {key_name}={record.get(key_name, '?')}"
        if record.get("unresolved") is True:
            unresolved.append(cell)
            continue
        if record.get("stopped_on") == "iteration limit" or record.get("converged") is False:
            unconverged.append(cell)
        elif record.get("polish_method") in INCOMPLETE_POLISH:
            unconverged.append(f"{cell} (phase 2 {record['polish_method']})")
        elif record.get("polish_converged") is False:
            unconverged.append(f"{cell} (phase 2 above tolerance)")
        elif record.get("budget_limited") is True:
            unconverged.append(f"{cell} (the face solve stopped on its time budget)")
        for key, value in record.items():
            if key.endswith("_stopped_on") and value == "iteration limit":
                unconverged.append(f"{cell} ({key})")
            if key.endswith("_converged") and value is False:
                unconverged.append(f"{cell} ({key})")
            if key.endswith("_status") and value in STOPPED_SHORT_STATUSES:
                arm = f"{cell} ({key[:-len('_status')]} {value})"
                (short if name in ARMS_MARKED_BY_TABLES else unconverged).append(arm)
    if short:
        listed = ", ".join(short[:6]) + ("" if len(short) <= 6 else ", and more")
        print(f"  {len(short)} comparison arm(s) stopped before their tolerance; the tables mark "
              f"these cells and draw no comparison on them ({listed})")
    if unresolved:
        listed = ", ".join(sorted(unresolved)[:4]) + ("" if len(unresolved) <= 4 else ", and more")
        print(f"  {len(unresolved)} cell(s) recorded as unresolved: the support did not settle within "
              f"the declared budget ({listed})")
    if not unconverged:
        return [], []
    listed = ", ".join(unconverged[:4]) + ("" if len(unconverged) <= 4 else ", and more")
    return [], [f"{name}: {len(unconverged)} record(s) did not converge and are not results ({listed})"]


def check_coverage(name, records):
    """What the exhibit declared against what its sink holds, both directions."""
    declared = EXHIBIT_CELLS.get(name)
    if declared is None:
        reason = PARTIAL_BY_DESIGN.get(name)
        return [], [f"{name}: coverage is not checked -- {reason}" if reason else
                    f"{name}: declares no cell set in config.EXHIBIT_CELLS, so nothing says what it "
                    f"was meant to produce"]

    key = _cell_key(name)
    held = {(record["network"], float(record[key])) for record in records
            if record.get("network") is not None and record.get(key) is not None}
    wanted = {(network, float(mu)) for network, mu in declared}
    missing = sorted(wanted - held)
    extra = sorted(held - wanted)

    problems, warnings = [], []
    if missing:
        listed = "; ".join(f"{network} {key}={value:g}" for network, value in missing[:6])
        problems.append(f"{name}: {len(missing)} of {len(wanted)} declared cell(s) absent ({listed}"
                        + (", and more)" if len(missing) > 6 else ")"))
    if extra:
        listed = "; ".join(f"{network} {key}={value:g}" for network, value in extra[:6])
        warnings.append(f"{name}: {len(extra)} cell(s) present but not declared ({listed}"
                        + (", and more)" if len(extra) > 6 else ")"))
    return problems, warnings


def flow_manifest(root: Path) -> dict:
    path = root / "flows.manifest.json"
    return json.loads(path.read_text()).get("files", {}) if path.exists() else {}


#: The fields under which a record names a deposited flow it was computed against, with the field
#: holding that flow's digest. The trace of the scale cell measures every stage against the flow the
#: scale exhibit returned, so its row names that flow the way a certificate row names its own.
REFERENCED_FLOW_FIELDS = (("flow_file", "flow_sha256"), ("settled_flow_file", "settled_flow_sha256"))


def check_referenced_flows(name, records, root: Path = RESULTS):
    manifest = flow_manifest(root)
    problems, warnings, unchecked = [], [], 0
    for record, (file_field, digest_field) in ((record, fields) for record in records
                                               for fields in REFERENCED_FLOW_FIELDS):
        named = record.get(file_field)
        if not named:
            continue
        path = root / "flows" / named
        if path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        elif named in manifest:
            digest = manifest[named]["sha256"]
        elif manifest:
            problems.append(f"{name}: names {named}, which is in neither the flow directory nor the "
                            f"manifest")
            continue
        else:
            unchecked += 1
            continue
        if not record.get(digest_field):
            warnings.append(f"{name}: {record.get('network')} mu={record.get('mu')} names {named} "
                            f"but carries no {digest_field}")
        elif digest != record[digest_field]:
            problems.append(f"{name}: {record.get('network')} mu={record.get('mu')} was computed "
                            f"against a different version of {named}")
    if unchecked:
        warnings.append(f"{name}: {unchecked} record(s) name a flow that is neither present nor in a "
                        f"manifest; run reproduction/tools/build_flow_manifest.py where the arrays are")
    return problems, warnings


def _without_declarations(text: str) -> str:
    kept = []
    for line in text.splitlines():
        uncommented = re.sub(r"(?<!\\)%.*", "", line)
        if MACRO_PATTERN.match(uncommented.strip()):
            continue
        kept.append(uncommented)
    return "\n".join(kept)


def _macro_declarations(text: str) -> dict[str, str]:
    declarations = {}
    for line in text.splitlines():
        uncommented = re.sub(r"(?<!\\)%.*", "", line)
        if match := MACRO_PATTERN.match(uncommented.strip()):
            declarations[match.group(1)] = match.group(2)
    return declarations


def check_generated_macros(sources: list[Path], strict: bool = False):
    """Every generated macro the sources use must match what the table builder emits.

    Only the macros the sources use are compared. A declared macro the sources do not use is reported.
    """
    problems, warnings = [], []
    missing = [path for path in sources if not path.exists()]
    if missing:
        problems.append("macro check: requested source absent: "
                        + ", ".join(str(path) for path in missing))
    present = [path for path in sources if path.exists()]
    if not present:
        return problems, warnings

    builder = REPO_ROOT / "reproduction" / "tools" / "build_tables.py"
    emitted = subprocess.run([sys.executable, str(builder)], capture_output=True, text=True)
    if emitted.returncode != 0:
        problems.append(f"macro check: build_tables.py exited {emitted.returncode}")
        return problems, warnings

    generated = _macro_declarations(emitted.stdout)
    declared: dict = {}
    body = ""
    for path in present:
        text = path.read_text()
        declared.update(_macro_declarations(text))
        body += _without_declarations(text) + "\n"

    unused = []
    for name, value in sorted(generated.items()):
        used = re.search(r"\\" + name + r"(\{\}|[^A-Za-z])", body) is not None
        if name not in declared:
            if used:
                problems.append(f"macro {name}: used by the manuscript but not declared")
            continue
        if not used:
            unused.append(name)
        elif declared[name] != value:
            problems.append(f"macro {name}: the manuscript declares {declared[name]!r}, "
                            f"build_tables.py emits {value!r}")
    if unused:
        listed = ", ".join("\\" + name for name in unused)
        message = (f"macro check: {len(unused)} generated macro(s) declared but unused, so the value "
                   f"they carry is typed into the text instead: {listed}")
        (problems if strict else warnings).append(message)
    return problems, warnings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", default=str(RESULTS), help="results directory")
    parser.add_argument("--tex", action="append", type=Path, default=None,
                        help="TeX source to check generated macros against; repeatable")
    parser.add_argument("--strict", action="store_true",
                        help="an absent sink, an unconverged record and an unused declared macro are "
                             "problems rather than warnings")
    args = parser.parse_args(argv)
    root = Path(args.dir)

    problems, warnings, checked = [], [], 0
    for name in SINKS:
        paths = sink_paths(name, root)
        if not paths:
            message = f"{name}: absent, so nothing derived from it can be checked"
            (problems if args.strict else warnings).append(message)
            continue
        records, replaced = current_rows(name, [record for path in paths for record in read(path)])
        checked += 1
        shards = "" if len(paths) == 1 else f" across {len(paths)} shards"
        print(f"checked {name}.jsonl: {len(records)} records{shards}")
        if replaced:
            print(f"  {replaced} earlier row(s) of rerun cells set aside, each replaced by a later row "
                  f"of the same cell")
        for check in (check_vintage, check_warm, check_settings, check_convergence, check_coverage,
                      check_referenced_flows):
            found, noted = (check(name, records, root) if check is check_referenced_flows
                            else check(name, records))
            problems += found
            if args.strict and check is check_convergence:
                problems += noted
            else:
                warnings += noted

    macro_problems, macro_warnings = check_generated_macros(args.tex or [], strict=args.strict)
    problems += macro_problems
    warnings += macro_warnings

    print(f"\n{checked} of {len(SINKS)} result files present")
    for warning in warnings:
        print(f"  ~ {warning}")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nno problems found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
