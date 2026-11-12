"""Import boundary for the Track E standard benchmark.

The implementation remains in the existing Gate 3 runner so old commands and
resume behavior continue to work.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


_PATH = Path(__file__).resolve().parents[2] / "scripts" / "gate3_run.py"
_SPEC = importlib.util.spec_from_file_location("wpr._gate3_run", _PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load Gate 3 runner from {_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
run_trajectory = _MODULE.run_trajectory

__all__ = ["run_trajectory"]
