"""How fixation time and count are allocated across the areas of interest.

For each region, per window: how many fixations landed there, how long they
lasted on average, and how variable those durations were. The three mirrors are
pooled into one region, and everything outside the five named ellipses is kept
as "Other" rather than dropped, so the allocation covers the whole window.

Two conventions matter for reading the output. A region with no fixations in a
window gets a count of zero, which is a real measurement. But it gets a NaN mean
duration, not a zero: there were no fixations to average, and calling that zero
would say gaze rested there briefly rather than not at all. The coefficient of
variation is NaN below two fixations for the same reason.
"""

from __future__ import annotations

import polars as pl

from ..aoi import ANY_MIRROR, MIRRORS
from ._common import eye_frame

REGIONS = ["Road", ANY_MIRROR, "Dashboard", "Other"]
VALUE_COLS = ["n_fixations", "mean_fix_duration", "cv_fix_duration"]


def pool_mirrors(frame: pl.DataFrame) -> pl.DataFrame:
    """Relabel the three mirrors to a single region."""
    return frame.with_columns(
        pl.when(pl.col("aoi").is_in(MIRRORS))
        .then(pl.lit(ANY_MIRROR))
        .otherwise(pl.col("aoi"))
        .alias("aoi")
    )


def fixation_allocation(frame: pl.DataFrame, group_cols: list[str],
                        regions: list[str] = REGIONS) -> pl.DataFrame:
    """Count, mean duration and duration CV per region, in long form.

    ``frame`` is one eye's labelled fixations (see ``_common.eye_frame``).
    """
    pooled = pool_mirrors(frame)
    per_region = (
        pooled.group_by([*group_cols, "aoi"])
        .agg(pl.len().alias("n_fixations"),
             pl.col("duration_ms").mean().alias("mean_fix_duration"),
             pl.col("duration_ms").std(ddof=0).alias("_sd"))
        .with_columns(
            pl.when(pl.col("n_fixations") >= 2)
            .then(pl.col("_sd") / pl.col("mean_fix_duration"))
            .otherwise(float("nan"))
            .alias("cv_fix_duration")
        )
        .drop("_sd")
    )

    # Every window crossed with every region, so a region that was never looked
    # at still produces a row rather than vanishing from the matrix.
    scaffold = (frame.select(group_cols).unique()
                .join(pl.DataFrame({"aoi": regions}), how="cross"))

    return (scaffold.join(per_region, on=[*group_cols, "aoi"], how="left")
            .with_columns(pl.col("n_fixations").fill_null(0),
                          pl.col("mean_fix_duration").fill_null(float("nan")),
                          pl.col("cv_fix_duration").fill_null(float("nan")))
            .sort([*group_cols, "aoi"]))


def build(labelled: pl.DataFrame, eye: str, group_cols: list[str]) -> pl.DataFrame:
    """Wide allocation features for one eye, one row per window."""
    return to_wide(fixation_allocation(eye_frame(labelled, eye), group_cols),
                   group_cols, VALUE_COLS)


def to_wide(long: pl.DataFrame, group_cols: list[str],
            value_cols: list[str]) -> pl.DataFrame:
    """Long (group by region) to wide ``{measure}_{Region}`` columns."""
    out = long.select(group_cols).unique().sort(group_cols)
    for region in long["aoi"].unique().sort().to_list():
        suffix = region.replace(" ", "_")
        sub = long.filter(pl.col("aoi") == region).select(
            [*group_cols, *[pl.col(c).alias(f"{c}_{suffix}") for c in value_cols]]
        )
        out = out.join(sub, on=group_cols, how="left")
    return out
