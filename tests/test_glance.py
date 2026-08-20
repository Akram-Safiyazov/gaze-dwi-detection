"""Check counting, on a sequence with a known number of glances.

The behavioural claim these features make is that a run of consecutive fixations
in one region is one glance, not several, and that a sweep across two mirrors is
one mirror check rather than two. Both are easy to get wrong in a way that still
produces sensible-looking numbers, so both are pinned here.
"""

from __future__ import annotations

import math

import polars as pl
import pytest

from conftest import labelled
from gaze_dwi.config import KEYS
from gaze_dwi.features import glance
from gaze_dwi.features._common import eye_frame


def _timing(sequence, regions):
    frame = eye_frame(labelled(sequence, regions), "left")
    return glance.check_timing(frame, KEYS)


def test_counts_separated_checks(left_regions):
    """Three visits to the rearview, ten seconds apart, are three checks."""
    sequence = ["Rearview", "Road", "Rearview", "Road", "Rearview", "Road"]
    row = (_timing(sequence, left_regions)
           .filter(pl.col("aoi") == glance.ANY_MIRROR).to_dicts()[0])

    assert row["n_checks"] == 3
    # Onsets at 0, 20 and 40 seconds, so both intervals are 20 s.
    assert row["mean_inter_check_interval"] == pytest.approx(20.0)
    # Equal intervals mean no variability at all.
    assert row["cv_inter_check_interval"] == pytest.approx(0.0)


def test_consecutive_fixations_in_one_region_are_one_check(left_regions):
    """Four fixations in a row on the dashboard are a single glance."""
    sequence = ["Road", "Dashboard", "Dashboard", "Dashboard", "Dashboard", "Road"]
    row = (_timing(sequence, left_regions)
           .filter(pl.col("aoi") == "Dashboard").to_dicts()[0])

    assert row["n_checks"] == 1
    # One check leaves no interval to measure.
    assert math.isnan(row["mean_inter_check_interval"])
    assert math.isnan(row["cv_inter_check_interval"])


def test_sweep_across_two_mirrors_is_one_check(left_regions):
    """Left mirror straight to rearview is one mirror check, not two.

    Pooling the mirrors before runs are formed is what makes this true; pooling
    afterwards would report two.
    """
    sequence = ["Road", "Left_Mirror", "Rearview", "Road"]
    row = (_timing(sequence, left_regions)
           .filter(pl.col("aoi") == glance.ANY_MIRROR).to_dicts()[0])
    assert row["n_checks"] == 1


def test_two_checks_give_zero_variability(left_regions):
    """Exactly one interval is zero variability, not undefined."""
    sequence = ["Dashboard", "Road", "Dashboard", "Road"]
    row = (_timing(sequence, left_regions)
           .filter(pl.col("aoi") == "Dashboard").to_dicts()[0])
    assert row["n_checks"] == 2
    assert row["cv_inter_check_interval"] == pytest.approx(0.0)


def test_unvisited_region_reports_a_real_zero(left_regions):
    """A region never looked at gets a count of zero and NaN intervals."""
    sequence = ["Road", "Rearview", "Road", "Rearview"]
    row = (_timing(sequence, left_regions)
           .filter(pl.col("aoi") == "Dashboard").to_dicts()[0])

    assert row["n_checks"] == 0
    assert math.isnan(row["mean_inter_check_interval"])
    assert math.isnan(row["cv_inter_check_interval"])
