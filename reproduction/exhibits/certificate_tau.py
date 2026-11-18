"""The exact endogenous route on the sharpness grid: the certificate sweep over the tau cells.

The same code as the certificate sweep, over cells declared as sharpness values rather than raw
dispersions (`manuscript/revision0/PLAN.md`, section 2.1), into its own sink and with its flow files
labelled by tau, so the deposited raw-grid rows keep their vintage untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from reproduction.exhibits.certificate_sweep import main

if __name__ == "__main__":
    raise SystemExit(main(exhibit_name="certificate_tau"))
