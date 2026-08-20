"""Helpers shared by the fixation-based feature families."""

from __future__ import annotations

import numpy as np
import polars as pl

EYE_CODE = {"left": "L", "right": "R"}


def check_eye(eye: str) -> str:
    if eye not in EYE_CODE:
        raise ValueError(f"eye must be 'left' or 'right', got {eye!r}")
    return EYE_CODE[eye]


def key_dict(group_cols: list[str], key) -> dict:
    """Turn a pandas groupby key back into a dict of plain Python values."""
    if not isinstance(key, tuple):
        key = (key,)
    return {c: (int(v) if isinstance(v, (int, np.integer)) else v)
            for c, v in zip(group_cols, key)}


def eye_frame(fixations: pl.DataFrame, eye: str) -> pl.DataFrame:
    """One eye's labelled fixations, with its columns renamed to plain names.

    Filtering on a non-null region label selects exactly that eye's rows, since
    the labelling step leaves the other eye's columns null.
    """
    if eye not in EYE_CODE:
        raise ValueError(f"eye must be 'left' or 'right', got {eye!r}")
    label_col, run_col = f"aoi_{eye}", f"aoi_run_id_{eye}"
    cols = ["subject", "drive", "onset_sample", "offset_sample", "duration_ms"]
    if "window_id" in fixations.columns:
        cols.append("window_id")
    if "x" in fixations.columns:
        cols += ["x", "y"]
    return (fixations.filter(pl.col(label_col).is_not_null())
            .select(*cols,
                    pl.col(label_col).alias("aoi"),
                    pl.col(run_col).alias("run_id"))
            .sort(["subject", "drive", "onset_sample"]))


def empty(group_cols: list[str], value_cols: list[str]) -> pl.DataFrame:
    return pl.DataFrame({c: [] for c in group_cols + value_cols})
