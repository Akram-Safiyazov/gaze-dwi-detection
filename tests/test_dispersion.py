"""Fixation-cloud geometry, against shapes with known measurements."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import xy_rows
from gaze_dwi.config import KEYS
from gaze_dwi.features import dispersion


def _row(points):
    return dispersion.spatial(xy_rows(points), KEYS, "left").to_dicts()[0]


def test_unit_square():
    row = _row([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert row["convex_hull_area"] == pytest.approx(1.0)
    # Centroid at the middle; every corner is sqrt(0.5) away.
    assert row["dispersion"] == pytest.approx(np.sqrt(0.5))
    # x takes the values 0, 1, 1, 0, so the quartile spread is the full unit.
    assert row["horizontal_range_iqr"] == pytest.approx(1.0)
    assert row["vertical_range_iqr"] == pytest.approx(1.0)


def test_nearest_neighbour_index_on_a_regular_grid():
    """A regular grid must score above one: it is more even than random."""
    points = [(i, j) for i in range(4) for j in range(4)]
    assert _row(points)["nni"] > 1.0


def test_nearest_neighbour_index_on_tight_clusters():
    """Gaze bunched into a few spots inside a wide hull must score below one.

    This is the arrangement the measure exists to detect: the fixations cover a
    lot of ground between them, but almost all of the time is spent in a handful
    of places.
    """
    points = []
    for corner_x, corner_y in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        for k in range(10):
            points.append((corner_x + k * 0.0001, corner_y + k * 0.0001))
    assert _row(points)["nni"] < 1.0


def test_collinear_points_have_no_hull():
    row = _row([(0, 0), (1, 0), (2, 0)])
    assert np.isnan(row["convex_hull_area"])
    assert np.isnan(row["nni"])


def test_two_points_do_not_crash():
    row = _row([(0.0, 0.0), (1.0, 0.0)])
    assert np.isnan(row["convex_hull_area"])
    assert np.isnan(row["nni"])
    assert row["dispersion"] == pytest.approx(0.5)


def test_the_other_eye_is_ignored():
    """Asking for the left eye must not pull in right-eye fixations."""
    import polars as pl
    left = xy_rows([(0, 0), (1, 0), (1, 1), (0, 1)], eye="L")
    right = xy_rows([(5, 5), (6, 6), (7, 5)], eye="R")
    both = pl.concat([left, right])
    row = dispersion.spatial(both, KEYS, "left").to_dicts()[0]
    assert row["convex_hull_area"] == pytest.approx(1.0)
