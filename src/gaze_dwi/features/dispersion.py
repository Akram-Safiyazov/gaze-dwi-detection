"""Spread and clustering of the fixation cloud, independent of the regions.

Where the allocation and glance families ask which region gaze visited, these
ask how widely it ranged and how tightly it bunched, using no region definition
at all. That independence is deliberate: it means a shift in these features
cannot be an artefact of where the ellipses were drawn.

Spread is reported as an interquartile range rather than a standard deviation or
a full range. The fixation cloud is strongly multimodal, with a dominant road
cluster and small satellites at the mirrors, and on that shape the extremes
track the single furthest glance rather than the bulk of behaviour.

The nearest-neighbour index compares the observed mean distance to the nearest
other fixation against what would be expected if the same number of fixations
were scattered at random over the same area. Below one, gaze is more clustered
than chance; above one, more evenly spread.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.spatial import ConvexHull, QhullError, cKDTree

from ._common import check_eye, empty, key_dict

FEATURE_COLS = ["horizontal_range_iqr", "vertical_range_iqr", "nni",
                "convex_hull_area", "dispersion"]


def _hull_area(points: np.ndarray) -> float:
    """Convex hull area, or NaN if the points cannot span one."""
    if len(points) < 3:
        return float("nan")
    try:
        # In two dimensions the hull's "volume" is its area.
        return float(ConvexHull(points).volume)
    except (QhullError, ValueError):
        return float("nan")     # collinear or coincident points


def _nearest_neighbour_index(points: np.ndarray, area: float) -> float:
    """Observed mean nearest-neighbour distance over the distance expected at random.

    The expectation for n points scattered uniformly over an area A is
    0.5 * sqrt(A / n). The reference area is the convex hull, so the index asks
    how gaze is arranged within the ground it actually covered.
    """
    n = len(points)
    if n < 2 or area is None or not np.isfinite(area) or area <= 0:
        return float("nan")
    distances, _ = cKDTree(points).query(points, k=2)   # k=2: self, then neighbour
    observed = float(distances[:, 1].mean())
    expected = 0.5 * np.sqrt(area / n)
    return observed / expected if expected > 0 else float("nan")


def _group(x: np.ndarray, y: np.ndarray) -> dict:
    n = x.size
    points = np.column_stack([x, y])
    area = _hull_area(points)
    cx, cy = (x.mean(), y.mean()) if n else (np.nan, np.nan)
    return {
        "horizontal_range_iqr": (float(np.subtract(*np.percentile(x, [75, 25])))
                                 if n else float("nan")),
        "vertical_range_iqr": (float(np.subtract(*np.percentile(y, [75, 25])))
                               if n else float("nan")),
        "nni": _nearest_neighbour_index(points, area),
        "convex_hull_area": area,
        "dispersion": (float(np.sqrt((x - cx) ** 2 + (y - cy) ** 2).mean())
                       if n else float("nan")),
    }


def spatial(fixations: pl.DataFrame, group_cols: list[str], eye: str) -> pl.DataFrame:
    """Fixation-cloud features for one eye, one row per window.

    ``fixations`` is the raw fixation table, with an ``eye`` column; each eye has
    its own fixation set, so every statistic here is computed per eye.
    """
    df = fixations.filter(pl.col("eye") == check_eye(eye)).to_pandas()
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        row = key_dict(group_cols, key)
        row.update(_group(g["x"].to_numpy(), g["y"].to_numpy()))
        rows.append(row)
    if not rows:
        return empty(group_cols, FEATURE_COLS)
    return pl.DataFrame(rows).select(group_cols + FEATURE_COLS).sort(group_cols)


def build(fixations: pl.DataFrame, eye: str, group_cols: list[str]) -> pl.DataFrame:
    return spatial(fixations, group_cols, eye)
