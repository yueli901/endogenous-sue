"""The exact endogenous route timed after the kernels are compiled.

The same code as the certificate sweep (`reproduction/exhibits/certificate_sweep.py`), over the cells
declared in `config.EXACT_TIMING_CELLS`, into its own sink and keeping no flows, so the flows the other
exhibits read stay those of the tau-keyed sweep. Its verdicts reproduce that sweep's.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from reproduction.exhibits.certificate_sweep import main

if __name__ == "__main__":
    raise SystemExit(main(exhibit_name="exact_timing", keep_flows=False))
