"""Fixation and saccade statistics, against hand-computed values."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import xy_rows
from gaze_dwi.config import FPS, KEYS
from gaze_dwi.features import oculomotor


def _row(points, **kwargs):
    return oculomotor.oculomotor(xy_rows(points, **kwargs), KEYS, "left").to_dicts()[0]


def test_saccade_amplitude_and_direction():
    """A 3-4-3 path: two horizontal moves and one vertical."""
    row = _row([(0, 0), (3, 0), (3, 4), (0, 4)])
    # Amplitudes are 3, 4 and 3, so the median is 3.
    assert row["saccade_amplitude_median"] == pytest.approx(3.0)
    assert row["frac_horizontal"] == pytest.approx(2 / 3)


def test_fixation_rate_uses_the_covered_span():
    """Three fixations over the span they themselves cover."""
    row = _row([(0, 0), (1, 0), (2, 0)], duration_ms=250.0, spacing=60)
    # Last offset is 120 + 30 = 150 samples, first onset 0, so 2.5 seconds.
    span_minutes = 150 / FPS / 60
    assert row["fixation_rate"] == pytest.approx(3 / span_minutes)


def test_duration_percentiles_on_a_constant_sequence():
    row = _row([(0, 0), (1, 0), (2, 0)], duration_ms=250.0)
    assert row["fix_duration_median"] == pytest.approx(250.0)
    assert row["fix_duration_p5"] == pytest.approx(250.0)
    assert row["fix_duration_p90"] == pytest.approx(250.0)
    assert row["fix_duration_iqr"] == pytest.approx(0.0)


def test_interquartile_range_ignores_a_lone_extreme():
    """One huge jump must move the extremes but not the quartiles.

    This is the reason spread is reported as an interquartile range: a single
    mis-detected fixation should not drive the number.
    """
    steady = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
    with_outlier = steady + [(400, 0)]
    assert (_row(with_outlier)["saccade_amplitude_iqr"]
            == pytest.approx(_row(steady)["saccade_amplitude_iqr"]))
    assert _row(with_outlier)["saccade_amplitude_p90"] > _row(steady)["saccade_amplitude_p90"]


def test_a_single_fixation_has_no_saccade():
    row = _row([(0, 0)])
    assert np.isnan(row["saccade_amplitude_median"])
    assert np.isnan(row["frac_horizontal"])
    assert row["fix_duration_median"] == pytest.approx(200.0)
