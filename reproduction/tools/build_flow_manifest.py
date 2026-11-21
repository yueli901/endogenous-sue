"""Deposit the digests of the certified flow arrays in ``results/reproduce/flows.manifest.json``.

Records in the other sinks name the array each was computed against. The manifest lets the validator check
that link on a copy that holds the digests without the arrays.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
FLOWS = REPO_ROOT / "results" / "reproduce" / "flows"
MANIFEST = REPO_ROOT / "results" / "reproduce" / "flows.manifest.json"


def main() -> int:
    if not FLOWS.is_dir():
        print(f"no flow directory at {FLOWS}; nothing to record", file=sys.stderr)
        return 1
    entries = {}
    for path in sorted(FLOWS.glob("*.npz")):
        blob = path.read_bytes()
        entries[path.name] = {"sha256": hashlib.sha256(blob).hexdigest()[:16], "bytes": len(blob)}
    MANIFEST.write_text(json.dumps({"directory": "flows", "files": entries}, indent=1) + "\n")
    total = sum(entry["bytes"] for entry in entries.values())
    print(f"{len(entries)} flow arrays, {total / 1e6:.1f} MB, recorded in "
          f"{MANIFEST.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
