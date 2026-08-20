"""Fixation detection by identification through two-means clustering.

I2MC (Hessels et al., 2017) was chosen over a velocity-threshold detector
because of the recording conditions here: 60 Hz is a moderate sampling rate and
the trace carries appreciable noise, and velocity thresholds become unreliable
on both counts, splitting single fixations wherever noise crosses the threshold.
I2MC instead clusters each window into two groups and asks how separable they
are, which degrades gracefully rather than fragmenting.

Detection runs on each eye of each recording separately. The two eyes are never
merged into one gaze channel anywhere in this analysis, and merging them at the
detection stage would be the hardest place to undo it.

Units. The coordinates are normalized direction components, not pixels and not
degrees, and no screen geometry accompanies the export. I2MC's optional screen
size and viewing distance are therefore never set, so its internal conversion to
degrees is never reached and every distance it reports comes back in the same
normalized units as the input. Its two position-scaled thresholds are given
explicitly as fractions of the observed coordinate span, chosen empirically in
the same spirit as the library's own defaults, which are likewise round
fractions of screen width rather than physiologically derived values.

Determinism. The two-means weighting draws on the global random number
generator, so two runs over identical input return slightly different fixation
counts. Seeding per block inside the worker makes the output independent of both
worker count and block order, so a rerun reproduces the table exactly.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from I2MC import I2MC as _i2mc

from ..config import FPS, X_RANGE

SEED = 0

# I2MC's default analysis window of 0.2 s spans only 12 samples at 60 Hz, too
# few for its anti-aliasing filter, which needs at least 25. Skipping that
# filter is the library's own recommendation for low sampling rates.
DOWNSAMPLE_FILTER = False


def detect(x: np.ndarray, y: np.ndarray, freq: int = FPS,
           max_displacement: float | None = None,
           max_merge_distance: float | None = None,
           **kwargs: Any) -> dict[str, Any]:
    """Detect fixations in one eye's recording.

    ``x`` and ``y`` must already have missing samples set to NaN; the sentinel
    the export uses would otherwise be clustered as a real position.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    span = X_RANGE[1] - X_RANGE[0]

    if max_displacement is None:
        # How far gaze may move across an interpolated gap and still count as
        # one fixation. The library defaults to a fifth of screen width.
        max_displacement = 0.2 * np.sqrt(2) * span
    if max_merge_distance is None:
        # How close two fixation candidates must be to merge into one.
        max_merge_distance = 0.02 * span

    options: dict[str, Any] = {
        # Required by the library's input validation but inert here: they are
        # consulted only to default the displacement threshold, which is passed
        # explicitly, and to convert to degrees, which never happens.
        "xres": 1.0,
        "yres": 1.0,
        "freq": freq,
        "missingx": np.nan,
        "missingy": np.nan,
        "maxdisp": max_displacement,
        "maxMergeDist": max_merge_distance,
        "downsampFilter": DOWNSAMPLE_FILTER,
    }
    options.update(kwargs)

    gaze = pd.DataFrame({"time": np.arange(x.size, dtype=np.float64) / freq * 1000.0,
                         "L_X": x, "L_Y": y})

    # At a 12-sample window the library divides by zero in two harmless places,
    # yielding an infinity it then discards. It also resets numpy's error state
    # partway through, which would clear an enclosing errstate block, so the
    # warnings are suppressed at the filter level instead.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        fixations, _data, _params = _i2mc(gaze, options, logging=False)

    if fixations is False or fixations is None:
        raise RuntimeError("two-means clustering did not converge")

    return {"n_fix": int(len(fixations["start"])),
            "onset_sample": fixations["start"],
            "offset_sample": fixations["end"],
            "duration_ms": fixations["dur"],
            "x": fixations["xpos"],
            "y": fixations["ypos"]}


def detect_recording(x: np.ndarray, y: np.ndarray, seed: int = SEED,
                     **kwargs: Any) -> dict[str, Any]:
    """``detect`` with the generator seeded, so the result is reproducible."""
    np.random.seed(seed)
    return detect(x, y, **kwargs)


def to_table(results: list[dict[str, Any]]) -> pl.DataFrame:
    """Collect per-recording detections into one long fixation table.

    The eye is carried as a column because the two are separate signals
    throughout; a table without it would be ambiguous.
    """
    schema = {"subject": pl.Int64, "drive": pl.Int64, "eye": pl.Utf8,
              "fix_idx": pl.Int64, "onset_sample": pl.Int64,
              "offset_sample": pl.Int64, "duration_ms": pl.Float64,
              "x": pl.Float64, "y": pl.Float64}
    rows = []
    for r in results:
        fix = r["fix"]
        for i in range(fix["n_fix"]):
            rows.append({"subject": r["subject"], "drive": r["drive"], "eye": r["eye"],
                         "fix_idx": i,
                         "onset_sample": int(fix["onset_sample"][i]),
                         "offset_sample": int(fix["offset_sample"][i]),
                         "duration_ms": float(fix["duration_ms"][i]),
                         "x": float(fix["x"][i]), "y": float(fix["y"][i])})
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows).cast(schema)  # type: ignore[arg-type]


def drop_placeholders(fixations: pl.DataFrame) -> pl.DataFrame:
    """Remove fixations reported at exactly the origin.

    These are a tracker placeholder rather than a real position. They fall
    inside the road region for both eyes, so leaving them in would inflate road
    dwell and drag every saccade amplitude toward the same point.
    """
    return fixations.filter(~((pl.col("x") == 0.0) & (pl.col("y") == 0.0)))
