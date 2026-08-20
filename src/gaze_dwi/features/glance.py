"""How often and how regularly each region is checked.

A check is one run of consecutive fixations in the same region, not one
fixation. Someone glancing at the dashboard and making three small fixations
there has checked it once, which is what matters behaviourally, so runs are the
unit throughout. Mirrors are pooled before runs are formed, so a glance that
sweeps from the left mirror to the rearview counts once rather than twice.

Intervals are measured between check onsets. The coefficient of variation uses
the population standard deviation, so exactly two checks (one interval) gives
zero rather than NaN: there genuinely is no variability in a single interval.
Below two checks there is no interval at all and every interval field is NaN,
while the count stays a real zero.
"""

from __future__ import annotations

import polars as pl

from ..aoi import ANY_MIRROR, MIRRORS
from ..config import FPS
from ._common import eye_frame

TARGETS = ["Dashboard", ANY_MIRROR, "Other"]
VALUE_COLS = ["n_checks", "mean_inter_check_interval", "cv_inter_check_interval"]


def checks(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per check, with the region and the onset it started at.

    Individual regions use the run identifier already carried on the fixation
    table. The pooled mirror region is recomputed from scratch on a relabelled
    sequence, because pooling after the fact would leave a mirror-to-mirror
    sweep split across two runs.
    """
    individual = (
        frame.group_by(["subject", "drive", "run_id"])
        .agg(pl.col("aoi").first(),
             pl.col("window_id").first(),
             pl.col("onset_sample").min().alias("start_onset"))
        .filter(~pl.col("aoi").is_in(MIRRORS))
    )

    pooled = (
        frame.with_columns(
            pl.when(pl.col("aoi").is_in(MIRRORS))
            .then(pl.lit(ANY_MIRROR))
            .otherwise(pl.col("aoi"))
            .alias("_pooled")
        )
        .with_columns(
            (pl.col("_pooled") != pl.col("_pooled").shift(1))
            .fill_null(True).cast(pl.Int64).cum_sum()
            .over(["subject", "drive"]).alias("_pooled_run")
        )
        .filter(pl.col("_pooled") == ANY_MIRROR)
        .group_by(["subject", "drive", "_pooled_run"])
        .agg(pl.lit(ANY_MIRROR).alias("aoi"),
             pl.col("window_id").first(),
             pl.col("onset_sample").min().alias("start_onset"))
        .drop("_pooled_run")
    )

    both = pl.concat([individual.drop("run_id"), pooled], how="diagonal")
    return both.with_columns((pl.col("start_onset") / FPS).alias("start_time_s"))


def check_timing(frame: pl.DataFrame, group_cols: list[str],
                 targets: list[str] = TARGETS) -> pl.DataFrame:
    """Check count and inter-check interval statistics, in long form."""
    found = checks(frame).filter(pl.col("aoi").is_in(targets))

    aggregated = (
        found.group_by([*group_cols, "aoi"])
        .agg(pl.len().alias("n_checks"),
             pl.col("start_time_s").sort().diff().drop_nulls().alias("_intervals"))
        .with_columns(
            pl.col("_intervals").list.mean().alias("mean_inter_check_interval"),
            pl.col("_intervals").list.std(ddof=0).alias("_sd"),
        )
        .with_columns(
            (pl.col("_sd") / pl.col("mean_inter_check_interval"))
            .alias("cv_inter_check_interval")
        )
        .drop("_intervals", "_sd")
    )

    scaffold = (frame.select(group_cols).unique()
                .join(pl.DataFrame({"aoi": targets}), how="cross"))

    return (scaffold.join(aggregated, on=[*group_cols, "aoi"], how="left")
            .with_columns(pl.col("n_checks").fill_null(0),
                          pl.col("mean_inter_check_interval").fill_null(float("nan")),
                          pl.col("cv_inter_check_interval").fill_null(float("nan")))
            .sort([*group_cols, "aoi"]))


def build(labelled: pl.DataFrame, eye: str, group_cols: list[str]) -> pl.DataFrame:
    """Wide glance-timing features for one eye, one row per window."""
    from .allocation import to_wide
    return to_wide(check_timing(eye_frame(labelled, eye), group_cols),
                   group_cols, VALUE_COLS)
