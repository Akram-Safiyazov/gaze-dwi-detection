"""Loading the released feature matrix and shaping it into a contrast."""

from __future__ import annotations

import pandas as pd
import polars as pl

from .catalog import FEATURES
from .config import CONTRASTS, FEATURES_PATH, KEYS


def load_features(path=None) -> pd.DataFrame:
    """The 83-feature window matrix, one row per window.

    Keyed by subject, drive, and window index. Subject labels are the released
    identifiers and do not correspond to the study record.
    """
    path = path or FEATURES_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The feature matrix ships with this repository; "
            "if it is missing, rebuild it with scripts/02_build_features.py, "
            "which needs the raw export."
        )
    frame = pl.read_parquet(path).to_pandas()
    missing = [f for f in FEATURES if f not in frame.columns]
    if missing:
        raise ValueError(f"feature matrix is missing modelled columns: {missing}")
    return frame[KEYS + FEATURES]


def contrast_frame(features: pd.DataFrame, contrast: str) -> pd.DataFrame:
    """The two drives of one contrast, with the sober drive labelled zero."""
    spec = CONTRASTS[contrast]
    frame = features[features["drive"].isin(spec["drives"])].copy()
    frame["y"] = frame["drive"].map(spec["labels"]).astype(int)
    return frame
