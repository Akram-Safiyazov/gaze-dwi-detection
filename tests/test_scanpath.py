"""Transition structure, against a hand-computed cycle.

The sequence is Road, Rearview, Road, Dashboard repeated three times, one
fixation per region, so every count below can be worked out on paper. The
rearview is the only mirror used, which fixes the pooled mirror cell too.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import labelled
from gaze_dwi.config import KEYS
from gaze_dwi.features import scanpath
from gaze_dwi.features._common import eye_frame

CYCLE = ["Road", "Rearview", "Road", "Dashboard"] * 3


def _features(sequence, regions):
    frame = eye_frame(labelled(sequence, regions), "left")
    return scanpath.transitions(frame, KEYS).to_dicts()[0]


def _expected_transition_entropy() -> float:
    """Rebuilt from the known counts, independently of the implementation."""
    counts = np.zeros((6, 6))
    counts[0, 1] = 3   # Road to Dashboard
    counts[0, 4] = 3   # Road to Rearview
    counts[1, 0] = 2   # Dashboard to Road
    counts[4, 0] = 3   # Rearview to Road
    smoothed = counts + 1.0
    probs = smoothed / smoothed.sum(axis=1, keepdims=True)
    flat = (probs / 6.0).ravel()
    flat = flat[flat > 0]
    return float(-(flat * np.log2(flat)).sum())


def test_transition_probabilities_match_hand_calculation(left_regions):
    row = _features(CYCLE, left_regions)

    assert row["n_transitions"] == 11
    # Road is left six times: three to the dashboard, three to the rearview.
    # Add-one smoothing over six states turns 3 out of 6 into 4 out of 12.
    assert row["P_Road_to_Dashboard"] == pytest.approx(4 / 12)
    assert row["P_Road_to_AnyMirror"] == pytest.approx(6 / 12)
    assert row["P_Road_to_None"] == pytest.approx(1 / 12)
    assert row["P_Dashboard_to_Road"] == pytest.approx(3 / 8)
    assert row["P_None_to_Road"] == pytest.approx(1 / 6)
    # Coming back from the mirrors merges three rows at the count level first.
    assert row["P_AnyMirror_to_Road"] == pytest.approx(4 / 9)


def test_entropies(left_regions):
    row = _features(CYCLE, left_regions)
    assert row["transition_entropy"] == pytest.approx(_expected_transition_entropy())
    # Dwell splits 6 fixations on the road, 3 rearview, 3 dashboard, so the
    # distribution is a half and two quarters: exactly 1.5 bits.
    assert row["stationary_entropy"] == pytest.approx(1.5)


def test_return_to_road_latency(left_regions):
    """Each excursion is a single non-road fixation, so the latency is one."""
    row = _features(CYCLE, left_regions)
    assert row["return_to_road_latency_mean"] == pytest.approx(1.0)
    assert row["return_to_road_latency_max"] == pytest.approx(1.0)


def test_longer_excursion_counts_every_fixation(left_regions):
    """Two fixations away from the road before returning is a latency of two."""
    sequence = ["Road", "Dashboard", "Dashboard", "Road"]
    row = _features(sequence, left_regions)
    assert row["return_to_road_latency_mean"] == pytest.approx(2.0)


def test_latency_is_undefined_when_gaze_never_leaves(left_regions):
    row = _features(["Road"] * 5, left_regions)
    assert math.isnan(row["return_to_road_latency_mean"])
    assert math.isnan(row["return_to_road_latency_max"])


def test_excursion_that_never_returns_is_not_counted(left_regions):
    """An excursion still running when the window ends has no latency yet."""
    row = _features(["Road", "Road", "Dashboard", "Dashboard"], left_regions)
    assert math.isnan(row["return_to_road_latency_mean"])


def test_runs_collapse_consecutive_fixations(left_regions):
    frame = eye_frame(labelled(CYCLE, left_regions), "left")
    runs = scanpath.runs(frame)
    assert runs.height == 12          # every fixation is its own run here
    assert set(runs["aoi"].unique().to_list()) == {"Road", "Rearview", "Dashboard"}
