"""Features read straight off the 60 Hz trace, with no fixation detection.

This family exists as a hedge against the detector. Everything else in the
catalog depends on identification by two-means clustering having segmented the
trace correctly, so a systematic failure there would propagate into every
fixation-based feature at once. These measures share none of that machinery: if
they move with impairment too, the finding does not rest on the detector.

Three groups are computed per axis and per eye, then averaged across eyes:

    position   where gaze sat
    velocity   how fast it moved, from a Savitzky-Golay derivative
    dynamics   how the trace evolves in time

The dynamics measures are the interesting ones. Decorrelation time is how long
the trace stays correlated with itself, so a slower, smoother trace scores
higher. Sample entropy is how unpredictable the next sample is given the recent
past. The detrended-fluctuation exponent separates a trace whose wanderings
compound from one that returns to where it started. Higuchi fractal dimension
measures how much the trace fills the space it moves through, computed both on
each axis separately and on the two-dimensional path.

Velocity comes from a Savitzky-Golay filter rather than a plain difference,
which would amplify sample noise into the derivative. Sample and approximate
entropy are computed on every third sample: at 60 Hz consecutive samples are
nearly identical, and feeding them in undivided measures the sampling rate more
than the behaviour.
"""

from __future__ import annotations

import antropy as ant
import numpy as np
import pandas as pd
import polars as pl
from scipy.signal import savgol_filter
from scipy.stats import kurtosis, skew

from ..config import FPS, WINDOW_LEN, X_RANGE, Y_RANGE
from ..windows import clean_recording, iter_windows

# Statistics kept for every channel. Mean, standard deviation, range, minimum
# and maximum are deliberately absent: on a trace containing blinks, dropouts
# and interpolation seams they track the worst artefact in the window, and their
# expected value grows with window length.
STATS = ["median", "iqr", "p05", "p95", "skew", "kurtosis"]
DYNAMICS = ["decorr", "sampen", "dfa", "higuchi"]

_CHANNELS = {"LX": 0, "LY": 1, "RX": 2, "RY": 3}
_AXES = {"X": ("LX", "RX"), "Y": ("LY", "RY")}

_SAVGOL_WINDOW, _SAVGOL_POLY = 11, 2
_DT = 1.0 / FPS
_ENTROPY_STRIDE = 3
_HILBERT_GRID = 1 << 8


def _stats(v: np.ndarray) -> dict:
    p05, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
    return {"median": p50, "iqr": p75 - p25, "p05": p05, "p95": p95,
            "skew": float(skew(v)), "kurtosis": float(kurtosis(v))}


def _velocity(signal: np.ndarray) -> np.ndarray:
    return savgol_filter(signal, _SAVGOL_WINDOW, _SAVGOL_POLY,
                         deriv=1, delta=_DT, mode="interp")


def _decorrelation_time(x: np.ndarray) -> int:
    """Lag, in samples, at which autocorrelation first falls below 1/e.

    Computed through the Fourier transform, which is what makes this affordable
    on 5400-sample windows.
    """
    x = x - x.mean()
    power = np.dot(x, x)
    if power == 0:
        return 0
    spectrum = np.fft.rfft(x, 2 * len(x))
    acf = np.fft.irfft(spectrum * np.conj(spectrum))[:61] / power
    below = np.where(acf < 1 / np.e)[0]
    return int(below[0]) if len(below) else 60


def _dynamics(x: np.ndarray) -> dict:
    thinned = np.ascontiguousarray(x[::_ENTROPY_STRIDE])
    try:
        sample_entropy = float(ant.sample_entropy(thinned))
    except Exception:
        sample_entropy = np.nan
    contiguous = np.ascontiguousarray(x)
    return {"decorr": _decorrelation_time(x),
            "sampen": sample_entropy,
            "dfa": float(ant.detrended_fluctuation(contiguous)),
            "higuchi": float(ant.higuchi_fd(contiguous))}


def _to_grid(v: np.ndarray, lo: float, hi: float, n: int = _HILBERT_GRID) -> np.ndarray:
    scaled = (np.clip(v, lo, hi) - lo) / (hi - lo) * (n - 1e-9)
    return np.clip(np.floor(scaled).astype(np.int64), 0, n - 1)


def _path_fractal_dimension(xs: np.ndarray, ys: np.ndarray,
                            n: int = _HILBERT_GRID) -> float:
    """Fractal dimension of the two-dimensional path.

    The x and y traces are folded onto a Hilbert curve, which turns the
    two-dimensional path into one sequence while keeping nearby points nearby,
    so a one-dimensional fractal estimator can be applied to it. Measuring each
    axis separately would miss structure that lives in how the two move together.
    """
    x = _to_grid(xs, *X_RANGE).copy()
    y = _to_grid(ys, *Y_RANGE).copy()
    d = np.zeros(x.shape, np.int64)
    s = n >> 1
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        flip = ry == 0
        reflect = flip & (rx == 1)
        x[reflect] = (n - 1) - x[reflect]
        y[reflect] = (n - 1) - y[reflect]
        swap = x[flip].copy()
        x[flip] = y[flip]
        y[flip] = swap
        s >>= 1
    return float(ant.higuchi_fd(np.ascontiguousarray(d.astype(float))))


def window_features(segment: np.ndarray) -> dict:
    """All waveform features for one window, given a cleaned ``(4, n)`` segment.

    Per-eye values are averaged into the collapsed columns here rather than
    later, because these measures are defined on a single trace and there is no
    per-eye quantity worth carrying past this point.
    """
    row: dict[str, float] = {}

    position = {ch: _stats(segment[i]) for ch, i in _CHANNELS.items()}
    for axis, (left, right) in _AXES.items():
        for s in STATS:
            row[f"gzc_{axis}_{s}"] = 0.5 * (position[left][s] + position[right][s])

    velocity_signals = {ch: _velocity(segment[i]) for ch, i in _CHANNELS.items()}
    velocity = {ch: _stats(v) for ch, v in velocity_signals.items()}
    for axis, (left, right) in _AXES.items():
        for s in STATS:
            row[f"vlc_{axis}_{s}"] = 0.5 * (velocity[left][s] + velocity[right][s])

    speed_left = _stats(np.hypot(velocity_signals["LX"], velocity_signals["LY"]))
    speed_right = _stats(np.hypot(velocity_signals["RX"], velocity_signals["RY"]))
    for s in STATS:
        row[f"spc_{s}"] = 0.5 * (speed_left[s] + speed_right[s])

    dynamics = {ch: _dynamics(segment[i]) for ch, i in _CHANNELS.items()}
    for axis, (left, right) in _AXES.items():
        for m in DYNAMICS:
            row[f"dyc_{axis}_{m}"] = 0.5 * (dynamics[left][m] + dynamics[right][m])

    row["dyhc"] = 0.5 * (_path_fractal_dimension(segment[0], segment[1])
                         + _path_fractal_dimension(segment[2], segment[3]))
    return row


def build(raw: pl.DataFrame, window_len: int = WINDOW_LEN) -> pl.DataFrame:
    """Waveform features for every window of every recording."""
    rows = []
    for (subject, drive), recording in raw.group_by(["Subject", "Drive"],
                                                    maintain_order=True):
        signal = clean_recording(recording)
        for window_id, segment in iter_windows(signal, window_len):
            rows.append({"subject": int(subject), "drive": int(drive),
                         "window_id": window_id, **window_features(segment)})
    return pl.from_pandas(pd.DataFrame(rows))
