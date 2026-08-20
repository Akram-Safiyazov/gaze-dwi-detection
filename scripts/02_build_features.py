"""Build the 83-feature window matrix from the raw trace and the fixation table.

Runs all six families over the 90 s window grid, once per eye, then averages the
two eyes into a single value per feature.

Averaging is done here, at the very end, and never earlier. Each eye is tracked
independently and carries its own noise, so a measurement is made on each eye on
its own terms and only then combined; merging the two signals up front would
mean measuring a channel that does not exist. The waveform family is the one
exception, and only because its measures are defined on a single trace, so it
combines the eyes as it computes them.

Needs the raw export and the fixation table from the previous step, neither of
which is distributed with this repository. See data/README.md.

    python scripts/02_build_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaze_dwi import aoi  # noqa: E402
from gaze_dwi.catalog import FEATURES  # noqa: E402
from gaze_dwi.config import (AOI_PATHS, DRIVES, FEATURES_PATH, FIXATIONS_PATH,
                             GAZE_COLS, KEYS, RAW_GAZE_CSV, RQA_RADIUS)  # noqa: E402
from gaze_dwi.features import (allocation, dispersion, fixations as fx, glance,
                               oculomotor, recurrence, scanpath, waveform)  # noqa: E402
from gaze_dwi.windows import assign_window_id, recording_lengths  # noqa: E402

EYES = ["left", "right"]
EYE_CODE = {"left": "L", "right": "R"}


def _average_eyes(per_eye: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean of the two eyes, keeping a value wherever either eye has one."""
    left = per_eye["left"].set_index(KEYS).sort_index()
    right = per_eye["right"].set_index(KEYS).sort_index()
    columns = [c for c in left.columns if c in right.columns]
    with np.errstate(invalid="ignore"):
        stacked = np.stack([left[columns].to_numpy(float),
                            right[columns].to_numpy(float)])
        both_missing = np.isnan(stacked).all(axis=0)
        averaged = np.where(both_missing, np.nan, np.nanmean(stacked, axis=0))
    return pd.DataFrame(averaged, index=left.index, columns=columns).reset_index()


def main() -> None:
    for path, what in ((RAW_GAZE_CSV, "raw recordings"),
                       (FIXATIONS_PATH, "fixation table")):
        if not path.exists():
            raise SystemExit(
                f"{path} not found ({what}).\n"
                "This step needs data that is not distributed with the "
                "repository; see data/README.md."
            )

    raw = (pl.scan_csv(RAW_GAZE_CSV, infer_schema_length=10_000)
           .filter(pl.col("Drive").is_in(DRIVES))
           .select(["Subject", "Drive", *GAZE_COLS])
           .collect(engine="streaming"))
    lengths = recording_lengths(raw)

    table = fx.drop_placeholders(pl.read_parquet(FIXATIONS_PATH))
    labelled = aoi.add_aoi_labels(table, AOI_PATHS["L"], AOI_PATHS["R"])
    windowed = assign_window_id(labelled, lengths)
    print(f"{windowed.height:,} windowed fixation rows")

    families: dict[str, dict[str, pd.DataFrame]] = {
        name: {} for name in ("allocation", "glance", "scanpath",
                              "dispersion", "oculomotor", "recurrence")}

    for eye in EYES:
        one_eye = windowed.filter(pl.col("eye") == EYE_CODE[eye])
        families["allocation"][eye] = allocation.build(windowed, eye, KEYS).to_pandas()
        families["glance"][eye] = glance.build(windowed, eye, KEYS).to_pandas()
        families["scanpath"][eye] = scanpath.build(windowed, eye, KEYS).to_pandas()
        families["dispersion"][eye] = dispersion.build(one_eye, eye, KEYS).to_pandas()
        families["oculomotor"][eye] = oculomotor.build(one_eye, eye, KEYS).to_pandas()
        families["recurrence"][eye] = recurrence.build(one_eye, eye, KEYS,
                                                       RQA_RADIUS).to_pandas()
        print(f"{eye} eye done")

    matrix = None
    for name, per_eye in families.items():
        collapsed = _average_eyes(per_eye)
        matrix = collapsed if matrix is None else matrix.merge(collapsed, on=KEYS,
                                                               how="outer")
        print(f"{name}: {collapsed.shape[1] - len(KEYS)} features")

    signal = waveform.build(raw).to_pandas()
    matrix = matrix.merge(signal, on=KEYS, how="inner")
    print(f"waveform: {signal.shape[1] - len(KEYS)} features")

    missing = [f for f in FEATURES if f not in matrix.columns]
    if missing:
        raise SystemExit(f"the build did not produce: {missing}")

    matrix = matrix[KEYS + FEATURES]
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    pl.from_pandas(matrix).write_parquet(FEATURES_PATH)
    print(f"\nwrote {FEATURES_PATH}  {matrix.shape}")
    print("windows per drive:")
    print(matrix.groupby("drive").size().to_string())


if __name__ == "__main__":
    main()
