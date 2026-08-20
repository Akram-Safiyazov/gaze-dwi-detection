"""Distributions of fixation duration and saccade amplitude.

Fixation rate is fixations per minute over the span the fixations themselves
cover, from the first onset to the last offset, rather than over the nominal
window length. That keeps the rate comparable between a window fully covered by
tracked gaze and one whose edges were lost, since both are divided by the time
actually measured.

Saccade amplitude is the distance between consecutive fixation centroids. It is
not a true saccade measurement: the detector reports fixations, and what happens
between two of them may be one saccade, a blink, or a brief loss of track. The
distance between them is still the right summary of how far gaze moved per
reallocation, which is the quantity of interest.

As elsewhere, spread is carried by percentiles and the interquartile range
rather than by the standard deviation, since a single mis-detected fixation at
the edge of a window moves the extremes far more than it moves the quartiles.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from ..config import FPS
from ._common import check_eye, empty, key_dict

FEATURE_COLS = [
    "fixation_rate",
    "fix_duration_median", "fix_duration_iqr", "fix_duration_p5", "fix_duration_p90",
    "saccade_amplitude_median", "saccade_amplitude_iqr",
    "saccade_amplitude_p5", "saccade_amplitude_p90",
    "frac_horizontal",
]


def _group(g: pd.DataFrame) -> dict:
    duration = g["duration_ms"].to_numpy()
    x = g["x"].to_numpy()
    y = g["y"].to_numpy()
    n = duration.size

    span_samples = g["offset_sample"].max() - g["onset_sample"].min()
    span_minutes = span_samples / FPS / 60.0

    out = {"fixation_rate": float(n / span_minutes) if span_minutes > 0 else float("nan")}

    if n:
        p5, p25, p50, p75, p90 = np.percentile(duration, [5, 25, 50, 75, 90])
        out.update({"fix_duration_median": float(p50),
                    "fix_duration_iqr": float(p75 - p25),
                    "fix_duration_p5": float(p5),
                    "fix_duration_p90": float(p90)})
    else:
        for c in ("fix_duration_median", "fix_duration_iqr",
                  "fix_duration_p5", "fix_duration_p90"):
            out[c] = float("nan")

    if n >= 2:
        dx, dy = np.diff(x), np.diff(y)
        amplitude = np.hypot(dx, dy)
        a5, a25, a50, a75, a90 = np.percentile(amplitude, [5, 25, 50, 75, 90])
        out.update({"saccade_amplitude_median": float(a50),
                    "saccade_amplitude_iqr": float(a75 - a25),
                    "saccade_amplitude_p5": float(a5),
                    "saccade_amplitude_p90": float(a90),
                    "frac_horizontal": float(np.mean(np.abs(dx) > np.abs(dy)))})
    else:
        for c in ("saccade_amplitude_median", "saccade_amplitude_iqr",
                  "saccade_amplitude_p5", "saccade_amplitude_p90", "frac_horizontal"):
            out[c] = float("nan")

    return out


def oculomotor(fixations: pl.DataFrame, group_cols: list[str], eye: str) -> pl.DataFrame:
    """Fixation and saccade statistics for one eye, one row per window."""
    df = (fixations.filter(pl.col("eye") == check_eye(eye))
          .sort(["subject", "drive", "onset_sample"])
          .to_pandas())
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        row = key_dict(group_cols, key)
        row.update(_group(g))
        rows.append(row)
    if not rows:
        return empty(group_cols, FEATURE_COLS)
    return pl.DataFrame(rows).select(group_cols + FEATURE_COLS).sort(group_cols)


def build(fixations: pl.DataFrame, eye: str, group_cols: list[str]) -> pl.DataFrame:
    return oculomotor(fixations, group_cols, eye)
