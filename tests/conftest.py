"""Synthetic fixation sequences with known answers.

Every test in this directory builds its own input by hand and checks the result
against a value worked out on paper, so none of them touch a data file and all
of them run anywhere.
"""

from __future__ import annotations

import polars as pl
import pytest

from gaze_dwi import aoi
from gaze_dwi.config import FPS


@pytest.fixture
def left_regions():
    return {region.name: region for region in aoi.load_aois("L")}


def fixation_rows(sequence, regions, *, subject="S01", drive=1, eye="L",
                  duration_ms=200.0, spacing_s=10):
    """Fixations placed at the centre of a named region, one per entry.

    Placing each fixation at its region's own centre makes the labelling
    unambiguous, which the centre-recovery test in test_aoi guarantees.
    """
    rows = []
    for i, name in enumerate(sequence):
        region = regions[name]
        onset = int(i * spacing_s * FPS)
        rows.append({"subject": subject, "drive": drive, "eye": eye, "fix_idx": i,
                     "onset_sample": onset,
                     "offset_sample": onset + int(duration_ms / 1000 * FPS),
                     "duration_ms": duration_ms,
                     "x": region.cx, "y": region.cy})
    return pl.DataFrame(rows)


def labelled(sequence, regions, **kwargs) -> pl.DataFrame:
    """A labelled, single-window fixation table for one eye."""
    table = fixation_rows(sequence, regions, **kwargs)
    out = aoi.add_aoi_labels(table, aoi.load_aois("L"), aoi.load_aois("R"))
    return out.with_columns(pl.lit(0).cast(pl.Int64).alias("window_id"))


def xy_rows(points, *, subject="S01", drive=1, eye="L", duration_ms=200.0,
            spacing=60):
    """Fixations at explicit coordinates, for the geometry-only families."""
    rows = []
    for i, (x, y) in enumerate(points):
        onset = i * spacing
        rows.append({"subject": subject, "drive": drive, "eye": eye, "fix_idx": i,
                     "onset_sample": onset, "offset_sample": onset + 30,
                     "duration_ms": duration_ms, "x": float(x), "y": float(y),
                     "window_id": 0})
    return pl.DataFrame(rows)
