"""Recurrence measures, on sequences whose structure is known.

The property under test is the one that separates recurrence analysis from
counting how often gaze visited each place. With the Theiler window set to zero
the recurrence rate depends only on which points are present, not on their
order, so shuffling a sequence must leave the rate untouched while collapsing
the diagonal structure. A recurrence matrix built wrongly fails this even when
its recurrence rate looks reasonable.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import xy_rows
from gaze_dwi.config import KEYS
from gaze_dwi.features import recurrence


def _row(points, **kwargs):
    return recurrence.scanpath_recurrence(xy_rows(points), KEYS, "left",
                                          **kwargs).to_dicts()[0]


def test_order_raises_determinism_but_leaves_the_rate_alone():
    places = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    cycle = [i % 3 for i in range(30)]
    shuffled = list(cycle)
    np.random.default_rng(0).shuffle(shuffled)

    ordered = _row([places[i] for i in cycle], radius=0.1, theiler_window=0)
    scrambled = _row([places[i] for i in shuffled], radius=0.1, theiler_window=0)

    assert ordered["n_fixations"] == 30
    # Same points, so the same recurrence rate to the last bit.
    assert ordered["RR"] == pytest.approx(scrambled["RR"], abs=1e-9)
    # A strict cycle retraces itself, so nearly every return sits on a diagonal.
    assert ordered["DET"] > 0.9
    assert ordered["DET"] > scrambled["DET"] + 0.3


def test_radius_controls_what_counts_as_a_return():
    """Widening the radius can only add returns, never remove them."""
    points = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)] * 6
    tight = _row(points, radius=0.1, theiler_window=0)
    loose = _row(points, radius=2.0, theiler_window=0)
    assert loose["RR"] > tight["RR"]
    assert loose["RR"] == pytest.approx(1.0)


def test_lingering_shows_up_as_laminarity():
    """Gaze held in one place fills verticals, which a cycle does not."""
    held = [(0.0, 0.0)] * 8 + [(1.0, 0.0)] * 8
    row = _row(held, radius=0.1, theiler_window=0)
    assert row["LAM"] > 0
    assert row["TT"] > 0


def test_short_sequences_report_nothing():
    """Below the floor the measures are too unstable to be worth reporting."""
    row = _row([(0, 0)] * 5, radius=0.1)
    assert row["n_fixations"] == 5
    assert np.isnan(row["RR"])
    assert np.isnan(row["DET"])


def test_theiler_window_excludes_the_diagonal():
    """Neighbouring samples are trivially close and must not count as returns."""
    drifting = [(i * 0.001, 0.0) for i in range(30)]
    without = _row(drifting, radius=0.01, theiler_window=0)
    with_window = _row(drifting, radius=0.01, theiler_window=1)
    assert with_window["RR"] < without["RR"]
