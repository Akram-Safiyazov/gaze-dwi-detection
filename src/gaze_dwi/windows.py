"""Cleaning the 60 Hz gaze trace and cutting it into analysis windows.

Every stage that touches the waveform goes through here, so the window grid the
feature matrix is built on and the grid ROCKET is fitted on are the same grid by
construction rather than by coincidence.

Windows are 90 s long at 50% overlap. Ninety seconds is long enough for the
slower measures (decorrelation time, the detrended-fluctuation exponent, mirror
check intervals) to be estimable within a single window, and the overlap roughly
doubles the sample count without inventing recordings. The trailing partial
window of each recording is dropped, so every window is a full 90 s and the
window-length dependence of the features cannot vary within the matrix.

Missing frames
--------------
The export marks a dropped frame either as a null or as the value 99.0. Both are
treated as missing, evaluated independently per channel, so a defect isolated to
one eye does not discard the other. Gaps shorter than ``MAX_INTERP_GAP`` samples
(100 ms, about one blink) are linearly interpolated; anything longer is left as a
hole and filled only at the last moment, so a long dropout cannot masquerade as
real gaze in the statistics computed before that point.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .config import (FPS, GAZE_COLS, HOP_LEN, MAX_INTERP_GAP, N_CHANNELS,
                     WINDOW_LEN, WINDOW_S)

SENTINEL = 99.0


# --- cleaning ----------------------------------------------------------------
def mark_missing(channels: np.ndarray) -> np.ndarray:
    """Boolean mask of missing samples in a ``(n_channels, n_samples)`` array.

    Evaluated per channel, never jointly, so one bad channel does not flag the
    other three.
    """
    return np.isnan(channels) | (channels == SENTINEL)


def interp_short_gaps(a: np.ndarray, max_gap: int = MAX_INTERP_GAP) -> np.ndarray:
    """Linearly interpolate interior runs of NaN shorter than ``max_gap``.

    Runs touching either end of the recording are left alone: there is no valid
    neighbour on one side, so filling them would extrapolate rather than
    interpolate.
    """
    a = a.copy()
    missing = np.isnan(a)
    if not missing.any():
        return a
    n = a.size
    edges = np.diff(missing.astype(np.int8))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0] + 1)
    if missing[0]:
        starts = [0] + starts
    if missing[-1]:
        ends = ends + [n]
    idx = np.arange(n)
    for s, e in zip(starts, ends):
        if (e - s) < max_gap and s > 0 and e < n:
            a[s:e] = np.interp(idx[s:e], [s - 1, e], [a[s - 1], a[e]])
    return a


def fill_all(a: np.ndarray) -> np.ndarray:
    """Fill any remaining NaN by full linear interpolation, extending at the edges."""
    missing = np.isnan(a)
    if not missing.any():
        return a
    if missing.all():
        return np.zeros_like(a)
    a = a.copy()
    idx = np.arange(a.size)
    a[missing] = np.interp(idx[missing], idx[~missing], a[~missing])
    return a


def clean_recording(recording: pl.DataFrame) -> np.ndarray:
    """One recording's four gaze channels, cleaned, as ``(4, n_samples)``.

    Channel order is fixed: left x, left y, right x, right y. The two eyes stay
    separate signals throughout; nothing here averages them.
    """
    raw = np.stack([recording[c].to_numpy().astype(np.float64) for c in GAZE_COLS])
    raw = np.where(mark_missing(raw), np.nan, raw)
    return np.stack([fill_all(interp_short_gaps(raw[ch])) for ch in range(N_CHANNELS)])


# --- the window grid ---------------------------------------------------------
def n_windows(n_samples: int, window_len: int = WINDOW_LEN,
              hop_len: int = HOP_LEN) -> int:
    """How many full windows a recording of ``n_samples`` yields."""
    return max(0, (n_samples - window_len) // hop_len + 1)


def recording_lengths(raw: pl.DataFrame) -> dict[tuple[int, int], int]:
    """Sample count per (subject, drive), keyed as it is used downstream."""
    counts = raw.group_by(["Subject", "Drive"]).agg(pl.len().alias("n"))
    return {(int(r["Subject"]), int(r["Drive"])): int(r["n"])
            for r in counts.iter_rows(named=True)}


def iter_windows(signal: np.ndarray, window_len: int = WINDOW_LEN,
                 hop_len: int = HOP_LEN):
    """Yield ``(window_id, segment)`` for each full window of a cleaned recording."""
    for w in range(n_windows(signal.shape[1], window_len, hop_len)):
        yield w, signal[:, w * hop_len: w * hop_len + window_len]


def assign_window_id(fixations: pl.DataFrame,
                     lengths: dict[tuple[int, int], int],
                     window_s: int = WINDOW_S) -> pl.DataFrame:
    """Place each fixation into every overlapping window that contains its onset.

    Because windows overlap, one fixation belongs to two of them, so rows are
    replicated rather than partitioned. A fixation is placed by where it starts,
    never split across a boundary.

    Areas-of-interest run identifiers arrive numbered per recording. Features
    that work on runs (checks, transitions) group by run without reference to the
    window, so a run straddling a boundary would otherwise collapse into whichever
    window came first. Making the run identifier window-specific gives each
    window its own correctly truncated slice of that run.
    """
    win_len = window_s * FPS
    hop = win_len // 2

    lo = ((pl.col("onset_sample") - win_len) // hop + 1).clip(lower_bound=0)
    hi = pl.col("onset_sample") // hop
    out = fixations.with_columns(pl.int_ranges(lo, hi + 1).alias("window_id")).explode("window_id")

    caps = pl.DataFrame({
        "subject": [s for (s, _) in lengths],
        "drive": [d for (_, d) in lengths],
        "_n_windows": [n_windows(lengths[(s, d)], win_len, hop) for (s, d) in lengths],
    })
    out = (out.join(caps, on=["subject", "drive"], how="left")
              .filter(pl.col("window_id") < pl.col("_n_windows"))
              .drop("_n_windows"))

    for col in ("aoi_run_id_left", "aoi_run_id_right"):
        if col in out.columns:
            out = out.with_columns(
                pl.when(pl.col(col).is_not_null())
                .then(pl.col(col) * 1000 + pl.col("window_id"))
                .otherwise(None)
                .alias(col)
            )

    # Transitions, checks and recurrence all read the sequence in order.
    return out.sort(["subject", "drive", "window_id", "onset_sample"])


def window_durations(lengths: dict[tuple[int, int], int],
                     window_s: int = WINDOW_S) -> pl.DataFrame:
    """Group scaffold: one row per window, with its start time and duration.

    Every window is a full ``window_s`` seconds since the partial tail is dropped,
    so duration is constant. This doubles as the authoritative list of windows,
    which is what lets a feature report a real zero for a window in which an area
    of interest was never looked at.
    """
    win_len = window_s * FPS
    hop = win_len // 2
    rows = []
    for (subject, drive), n in sorted(lengths.items()):
        for w in range(n_windows(n, win_len, hop)):
            rows.append({"subject": subject, "drive": drive, "window_id": w,
                         "group_start_s": w * (hop / FPS),
                         "duration_s": win_len / FPS})
    return pl.DataFrame(rows, schema={"subject": pl.Int64, "drive": pl.Int64,
                                      "window_id": pl.Int64,
                                      "group_start_s": pl.Float64,
                                      "duration_s": pl.Float64})


def sample_window_id(samples: pl.DataFrame,
                     lengths: dict[tuple[int, int], int],
                     window_s: int = WINDOW_S) -> pl.DataFrame:
    """``assign_window_id`` for per-sample rows rather than per-fixation rows."""
    win_len = window_s * FPS
    hop = win_len // 2
    lo = ((pl.col("sample_idx") - win_len) // hop + 1).clip(lower_bound=0)
    hi = pl.col("sample_idx") // hop
    out = samples.with_columns(pl.int_ranges(lo, hi + 1).alias("window_id")).explode("window_id")
    caps = pl.DataFrame({
        "subject": [s for (s, _) in lengths],
        "drive": [d for (_, d) in lengths],
        "_n_windows": [n_windows(lengths[(s, d)], win_len, hop) for (s, d) in lengths],
    })
    return (out.join(caps, on=["subject", "drive"], how="left")
               .filter(pl.col("window_id") < pl.col("_n_windows"))
               .drop("_n_windows")
               .sort(["subject", "drive", "window_id", "sample_idx"]))
