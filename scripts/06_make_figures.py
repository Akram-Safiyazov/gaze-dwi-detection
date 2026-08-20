"""Redraw all five figures from the cached results.

Fits nothing. Everything it reads is in the repository, so this runs in seconds.

    python scripts/06_make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaze_dwi import figures  # noqa: E402

if __name__ == "__main__":
    figures.make_all()
