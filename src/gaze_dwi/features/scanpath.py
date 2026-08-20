"""The region sequence read as a Markov chain.

Six states: the five named regions plus "None" for everything outside them. A
symbol is one run of consecutive fixations in a region, so consecutive symbols
always differ and the untouched transition matrix has a zero diagonal.

The matrix is add-one smoothed before it is row-normalized. Without that, a
window in which the driver never once looked from the road to the dashboard
would report a probability of exactly zero, which reads as an impossibility
rather than as an event that did not happen in ninety seconds.

Pooling the three mirrors works differently in the two directions. Going to the
mirrors, the three columns share a denominator, so their probabilities can
simply be summed. Coming back from them, three rows have three different
denominators, so the counts are merged first and the smoothing is reapplied to
the merged row.

Return-to-road latency is counted on the fixation sequence rather than the run
sequence: after each departure from the road, how many fixations elapse before
gaze comes back. It is NaN when the road is never left, and an excursion that
never returns before the window ends is not counted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from ..aoi import OTHER
from ._common import empty, eye_frame, key_dict

NONE = "None"
STATES = ["Road", "Dashboard", "Left_Mirror", "Right Mirror", "Rearview", NONE]
STATE_IDX = {s: i for i, s in enumerate(STATES)}
N_STATES = len(STATES)

MIRROR_IDX = [STATE_IDX[m] for m in ("Left_Mirror", "Right Mirror", "Rearview")]
ROAD_I = STATE_IDX["Road"]
DASH_I = STATE_IDX["Dashboard"]
NONE_I = STATE_IDX[NONE]

ALPHA = 1.0

FEATURE_COLS = [
    "n_transitions",
    "P_Road_to_Dashboard", "P_Road_to_AnyMirror", "P_AnyMirror_to_Road",
    "P_Road_to_None", "P_Dashboard_to_Road", "P_None_to_Road",
    "transition_entropy", "stationary_entropy",
    "return_to_road_latency_mean", "return_to_road_latency_max",
]


def _as_states(frame: pl.DataFrame) -> pl.DataFrame:
    """Rename the outside-every-region bucket to the state alphabet's name."""
    return frame.with_columns(
        pl.when(pl.col("aoi") == OTHER).then(pl.lit(NONE))
        .otherwise(pl.col("aoi")).alias("aoi")
    )


def runs(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per run, in temporal order, with its dwell time."""
    return (_as_states(frame)
            .group_by(["subject", "drive", "run_id"])
            .agg(pl.col("aoi").first(),
                 pl.col("duration_ms").sum().alias("run_duration"),
                 pl.len().alias("n_fixations_in_run"),
                 pl.col("onset_sample").min().alias("run_start_sample"),
                 pl.col("window_id").first())
            .sort(["subject", "drive", "run_start_sample"]))


def _entropy_bits(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return float("nan")
    return float(-(p * np.log2(p)).sum())


def _transition_matrix(symbols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw counts and the smoothed, row-normalized probabilities."""
    counts = np.zeros((N_STATES, N_STATES), dtype=float)
    if symbols.size > 1:
        np.add.at(counts, (symbols[:-1], symbols[1:]), 1.0)
    smoothed = counts + ALPHA
    return counts, smoothed / smoothed.sum(axis=1, keepdims=True)


def _return_to_road(states: np.ndarray) -> tuple[float, float]:
    """Mean and maximum fixations elapsed before gaze returns to the road."""
    n = states.size
    latencies: list[int] = []
    k = 0
    while k < n - 1:
        if states[k] == ROAD_I and states[k + 1] != ROAD_I:
            j = k + 1
            while j < n and states[j] != ROAD_I:
                j += 1
            if j >= n:
                break                      # left the road and never came back
            latencies.append(j - k - 1)
            k = j
            continue
        k += 1
    if not latencies:
        return float("nan"), float("nan")
    return float(np.mean(latencies)), float(np.max(latencies))


def _group(run_rows: pd.DataFrame, fixation_states: np.ndarray) -> dict:
    symbols = run_rows["_state"].to_numpy()
    counts, probs = _transition_matrix(symbols)

    to_mirror = float(probs[ROAD_I, MIRROR_IDX].sum())
    merged = counts[MIRROR_IDX, :].sum(axis=0)
    from_mirror = float((merged[ROAD_I] + ALPHA) / (merged.sum() + ALPHA * N_STATES))

    dwell = np.zeros(N_STATES)
    for state, total in run_rows.groupby("_state")["run_duration"].sum().items():
        dwell[int(state)] = total

    mean_latency, max_latency = _return_to_road(fixation_states)

    return {
        "n_transitions": int(max(symbols.size - 1, 0)),
        "P_Road_to_Dashboard": float(probs[ROAD_I, DASH_I]),
        "P_Road_to_AnyMirror": to_mirror,
        "P_AnyMirror_to_Road": from_mirror,
        "P_Road_to_None": float(probs[ROAD_I, NONE_I]),
        "P_Dashboard_to_Road": float(probs[DASH_I, ROAD_I]),
        "P_None_to_Road": float(probs[NONE_I, ROAD_I]),
        # Entropy of the whole matrix read as one distribution over its 36 cells,
        # so it measures how spread out the scanpath is overall rather than how
        # unpredictable any single row is.
        "transition_entropy": _entropy_bits((probs / N_STATES).ravel()),
        "stationary_entropy": (_entropy_bits(dwell / dwell.sum())
                               if dwell.sum() > 0 else float("nan")),
        "return_to_road_latency_mean": mean_latency,
        "return_to_road_latency_max": max_latency,
    }


def transitions(frame: pl.DataFrame, group_cols: list[str]) -> pl.DataFrame:
    """Scanpath features for one eye, one row per window."""
    run_rows = runs(frame).to_pandas()
    fixations = _as_states(frame).to_pandas()
    run_rows["_state"] = run_rows["aoi"].map(STATE_IDX)
    fixations["_state"] = fixations["aoi"].map(STATE_IDX)

    by_group = {k: v for k, v in fixations.groupby(group_cols, sort=False)}

    rows = []
    for key, g in run_rows.groupby(group_cols, sort=True):
        group_fixations = by_group.get(key)
        states = (group_fixations.sort_values("onset_sample")["_state"].to_numpy()
                  if group_fixations is not None else np.empty(0, dtype=int))
        row = key_dict(group_cols, key)
        row.update(_group(g.sort_values("run_start_sample"), states))
        rows.append(row)

    if not rows:
        return empty(group_cols, FEATURE_COLS)
    return pl.DataFrame(rows).select(group_cols + FEATURE_COLS).sort(group_cols)


def build(labelled: pl.DataFrame, eye: str, group_cols: list[str]) -> pl.DataFrame:
    return transitions(eye_frame(labelled, eye), group_cols)
