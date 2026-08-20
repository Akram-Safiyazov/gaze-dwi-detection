"""Recurrence quantification of the fixation sequence.

Recurrence analysis asks how often gaze returns to somewhere it has already
been, and whether those returns are structured. It answers a question the
transition matrix cannot: the transition matrix sees which region follows which,
while recurrence sees the geometry of revisiting, including returns to the same
spot within a region.

The recurrence matrix marks every pair of fixations closer together than a
radius. The diagonal and its immediate neighbours are excluded by a Theiler
window, since a fixation is trivially close to itself and to the one beside it,
and counting those would inflate every measure by an amount that depends only on
sequence length.

Only the recurrence rate enters the model. The line-based measures are computed
alongside it because they are what distinguish recurrence analysis from a
counting exercise, and because they are what the tests use to show the matrix is
built correctly: shuffling a sequence leaves the recurrence rate untouched but
destroys the diagonal structure.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.spatial.distance import cdist

from ._common import check_eye, empty, key_dict

# Below this many fixations the measures are too unstable to report, so the
# window returns NaN rather than a number computed from almost nothing.
MIN_FIXATIONS = 10

METRIC_COLS = ["RR", "DET", "LAM", "ENT", "TT", "Lmax"]
FEATURE_COLS = ["n_fixations"] + METRIC_COLS


def recurrence_matrix(xy: np.ndarray, radius: float) -> np.ndarray:
    """Which pairs of points fall within ``radius`` of each other.

    ``xy`` is ``(2, n)``: the ordered x and y coordinates of the sequence.
    """
    points = np.asarray(xy, dtype=float).T
    return cdist(points, points, metric="euclidean") <= radius


def _mask_theiler(matrix: np.ndarray, window: int) -> np.ndarray:
    """Blank the diagonal band, writing one diagonal at a time.

    Building an index grid instead would allocate an n-by-n array of indices per
    call, which is prohibitive on long sequences.
    """
    out = matrix.copy()
    n = matrix.shape[0]
    idx = np.arange(n)
    for k in range(-window, window + 1):
        if k >= 0:
            out[idx[:n - k], idx[k:]] = False
        else:
            out[idx[-k:], idx[:n + k]] = False
    return out


def _band_size(n: int, window: int) -> int:
    """How many cells lie inside the excluded band."""
    return n + 2 * sum(n - k for k in range(1, window + 1))


def _run_lengths(flags: np.ndarray) -> np.ndarray:
    """Lengths of each consecutive-True run."""
    flags = np.asarray(flags, dtype=bool)
    if flags.size == 0 or not flags.any():
        return np.empty(0, dtype=int)
    edges = np.diff(flags.astype(np.int8))
    starts = np.where(edges == 1)[0] + 1
    ends = np.where(edges == -1)[0] + 1
    if flags[0]:
        starts = np.r_[0, starts]
    if flags[-1]:
        ends = np.r_[ends, flags.size]
    return ends - starts


def _diagonal_lines(matrix: np.ndarray, window: int) -> np.ndarray:
    lengths = []
    n = matrix.shape[0]
    for k in range(-(n - 1), n):
        if abs(k) <= window:
            continue
        found = _run_lengths(np.diagonal(matrix, k))
        if found.size:
            lengths.append(found)
    return np.concatenate(lengths) if lengths else np.empty(0, dtype=int)


def _vertical_lines(matrix: np.ndarray) -> np.ndarray:
    lengths = []
    for j in range(matrix.shape[1]):
        found = _run_lengths(matrix[:, j])
        if found.size:
            lengths.append(found)
    return np.concatenate(lengths) if lengths else np.empty(0, dtype=int)


def _entropy(lengths: np.ndarray) -> float:
    if lengths.size == 0:
        return 0.0
    _, counts = np.unique(lengths, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def rqa_metrics(matrix: np.ndarray, min_line_length: int = 3,
                theiler_window: int = 1) -> dict:
    """Standard recurrence measures from a boolean recurrence matrix.

    Lines are counted over both triangles of the symmetric matrix; the doubling
    cancels in every ratio reported here.
    """
    matrix = np.asarray(matrix, dtype=bool)
    n = matrix.shape[0]
    masked = _mask_theiler(matrix, theiler_window)

    n_recurrent = int(masked.sum())
    n_valid = n * n - _band_size(n, theiler_window)
    rate = n_recurrent / n_valid if n_valid > 0 else 0.0

    diagonal = _diagonal_lines(masked, theiler_window)
    vertical = _vertical_lines(masked)
    diagonal_lines = diagonal[diagonal >= min_line_length]
    vertical_lines = vertical[vertical >= min_line_length]

    return {
        # How often gaze returns anywhere near a previous position.
        "RR": rate,
        # Share of those returns that lie on a diagonal line, meaning gaze
        # retraced a sequence rather than revisiting one point by chance.
        "DET": float(diagonal_lines.sum()) / n_recurrent if n_recurrent else 0.0,
        # Share lying on a vertical line, meaning gaze lingered.
        "LAM": float(vertical_lines.sum()) / n_recurrent if n_recurrent else 0.0,
        "ENT": _entropy(diagonal_lines),
        "TT": float(vertical_lines.mean()) if vertical_lines.size else 0.0,
        "Lmax": int(diagonal.max()) if diagonal.size else 0,
    }


def scanpath_recurrence(fixations: pl.DataFrame, group_cols: list[str], eye: str,
                        radius: float, min_line_length: int = 3,
                        theiler_window: int = 1) -> pl.DataFrame:
    """Recurrence measures of one eye's fixation sequence, one row per window."""
    df = (fixations.filter(pl.col("eye") == check_eye(eye))
          .sort(["subject", "drive", "onset_sample"])
          .to_pandas())
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        g = g.sort_values("onset_sample")
        n = len(g)
        row = key_dict(group_cols, key)
        row["n_fixations"] = int(n)
        if n < MIN_FIXATIONS:
            row.update({c: float("nan") for c in METRIC_COLS})
        else:
            xy = np.stack([g["x"].to_numpy(), g["y"].to_numpy()])
            row.update(rqa_metrics(recurrence_matrix(xy, radius),
                                   min_line_length=min_line_length,
                                   theiler_window=theiler_window))
        rows.append(row)
    if not rows:
        return empty(group_cols, FEATURE_COLS)
    return pl.DataFrame(rows).select(group_cols + FEATURE_COLS).sort(group_cols)


def build(fixations: pl.DataFrame, eye: str, group_cols: list[str],
          radius: float) -> pl.DataFrame:
    return scanpath_recurrence(fixations, group_cols, eye, radius)
