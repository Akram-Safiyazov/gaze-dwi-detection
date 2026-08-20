"""Detect fixations in every recording of the cohort.

Reads the raw 60 Hz export and writes a fixation table: one row per fixation per
eye, with onset, offset, duration and centroid.

Needs the raw export, which is not distributed with this repository. See
data/README.md.

    python scripts/01_detect_fixations.py [--jobs 8]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaze_dwi.config import (DRIVES, FIXATIONS_PATH, GAZE_COLS, RAW_GAZE_CSV)  # noqa: E402
from gaze_dwi.features import fixations as fx  # noqa: E402
from gaze_dwi.windows import mark_missing  # noqa: E402

EYES = {"L": (GAZE_COLS[0], GAZE_COLS[1]),
        "R": (GAZE_COLS[2], GAZE_COLS[3])}


def _detect_block(subject: int, drive: int, eye: str,
                  x: np.ndarray, y: np.ndarray) -> dict:
    """One eye of one recording. Seeded here, inside the worker, so the result
    does not depend on how the work was divided up."""
    invalid = mark_missing(np.stack([x, y]))
    x = np.where(invalid[0] | invalid[1], np.nan, x)
    y = np.where(invalid[0] | invalid[1], np.nan, y)
    return {"subject": subject, "drive": drive, "eye": eye,
            "fix": fx.detect_recording(x, y, seed=fx.SEED)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=-1,
                        help="parallel workers (default: all cores)")
    args = parser.parse_args()

    if not RAW_GAZE_CSV.exists():
        raise SystemExit(
            f"{RAW_GAZE_CSV} not found.\n"
            "The raw recordings are not distributed with this repository; see "
            "data/README.md for what they contain and how to request them."
        )

    raw = (pl.scan_csv(RAW_GAZE_CSV, infer_schema_length=10_000)
           .filter(pl.col("Drive").is_in(DRIVES))
           .select(["Subject", "Drive", *GAZE_COLS])
           .collect(engine="streaming"))
    print(f"{raw.height:,} samples across {raw['Subject'].n_unique()} subjects")

    blocks = []
    for (subject, drive), recording in raw.group_by(["Subject", "Drive"],
                                                    maintain_order=True):
        for eye, (col_x, col_y) in EYES.items():
            blocks.append((int(subject), int(drive), eye,
                           recording[col_x].to_numpy().astype(float),
                           recording[col_y].to_numpy().astype(float)))
    print(f"detecting over {len(blocks)} recording-eye blocks")

    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(_detect_block)(*block) for block in blocks)

    table = fx.to_table(results)
    FIXATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(FIXATIONS_PATH)
    print(f"\nwrote {FIXATIONS_PATH}  {table.shape}")
    print(table.group_by("eye").len().sort("eye"))


if __name__ == "__main__":
    main()
