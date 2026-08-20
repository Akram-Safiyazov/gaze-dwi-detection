"""Areas of interest: ellipse geometry, membership testing, and run labelling.

The five regions (road ahead, dashboard, and the left, right and rearview
mirrors) were placed by hand as ellipses over the pooled fixation density, one
set per eye, in the same normalized gaze-direction units as everything else. A
fixation that falls in none of them is labelled "Other" rather than being
discarded, so the allocation features always sum to the whole.

There is a separate set per eye and the two are never crossed. Each eye's
ellipses are fitted to that eye's own fixation cloud, and the two eyes sit at
noticeably different offsets, so testing one eye's fixations against the other
eye's ellipses would misplace most glances while still returning a plausible
looking answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import polars as pl

from .config import AOI_PATHS

OTHER = "Other"

# The five named regions, in the order membership is tested. Anything else is OTHER.
NAMED_AOIS = ["Road", "Dashboard", "Left_Mirror", "Right Mirror", "Rearview"]

# The three mirrors, pooled for the check features so that a glance sweeping
# across two mirrors counts as one check rather than two.
MIRRORS = ["Rearview", "Right Mirror", "Left_Mirror"]
ANY_MIRROR = "AnyMirror"

AOISetLike = Union[list["AOI"], list[dict], str, Path]


@dataclass
class AOI:
    id: int
    name: str
    cx: float
    cy: float
    a: float
    b: float
    angle_deg: float
    buffer: float = 0.0


def load_aois(eye: str) -> list[AOI]:
    """Load one eye's ellipses. ``eye`` is "L" or "R"."""
    if eye not in AOI_PATHS:
        raise ValueError(f"eye must be 'L' or 'R', got {eye!r}")
    return _read(AOI_PATHS[eye])


def load_aoi_set(path: str | Path) -> list[dict]:
    """Load a definition file by path, as plain dicts."""
    return [a.__dict__.copy() for a in _read(Path(path))]


def _read(path: Path) -> list[AOI]:
    data = json.loads(path.read_text(encoding="utf-8"))
    default_buffer = data.get("defaults", {}).get("buffer", 0.0)
    out = []
    for a in data["aois"]:
        if a.get("shape") != "ellipse":
            raise ValueError(
                f"unsupported area-of-interest shape {a.get('shape')!r} (id={a.get('id')}); "
                "only 'ellipse' is implemented"
            )
        out.append(AOI(id=a["id"], name=a["name"], cx=a["cx"], cy=a["cy"],
                       a=a["a"], b=a["b"], angle_deg=a["angle_deg"],
                       buffer=a.get("buffer", default_buffer)))
    return out


def _coerce(aoi_set: AOISetLike) -> list[AOI]:
    """Accept an eye key, a path, a list of dicts, or a list of AOI objects."""
    if isinstance(aoi_set, (str, Path)):
        key = str(aoi_set)
        if key in AOI_PATHS:
            return load_aois(key)
        return _read(Path(aoi_set))
    if not aoi_set:
        return []
    if isinstance(aoi_set[0], AOI):
        return aoi_set  # type: ignore[return-value]
    return [AOI(id=d["id"], name=d["name"], cx=d["cx"], cy=d["cy"], a=d["a"],
                b=d["b"], angle_deg=d["angle_deg"], buffer=d.get("buffer", 0.0))
            for d in aoi_set]  # type: ignore[union-attr]


# --- membership --------------------------------------------------------------
def ellipse_mask(x: np.ndarray, y: np.ndarray, region: AOI) -> np.ndarray:
    """Which points fall inside one rotated ellipse, including its buffer."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    theta = np.radians(region.angle_deg)
    dx, dy = x - region.cx, y - region.cy
    # Rotate into the ellipse's own axis frame, where the test is separable.
    xr = dx * np.cos(theta) + dy * np.sin(theta)
    yr = -dx * np.sin(theta) + dy * np.cos(theta)
    a_eff, b_eff = region.a + region.buffer, region.b + region.buffer
    return (xr / a_eff) ** 2 + (yr / b_eff) ** 2 <= 1.0


def assign_aoi(x: np.ndarray, y: np.ndarray, aois: AOISetLike) -> np.ndarray:
    """Label each point with the first containing region, or "Other".

    Regions are not checked for mutual overlap; the first match in file order
    wins, which keeps the assignment deterministic where two ellipses touch.
    """
    aois = _coerce(aois)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = np.full(x.shape, OTHER, dtype=object)
    for region in aois:
        hit = ellipse_mask(x, y, region) & (out == OTHER)
        out[hit] = region.name
    return out


def check_centres(aoi_set: AOISetLike, *, name: str = "") -> None:
    """Every region's own centre must come back labelled as that region.

    A cheap guard on the geometry: if a centre lands in a neighbouring region or
    in "Other", either a definition or the membership test is wrong, and every
    downstream feature would be quietly mislabelled.
    """
    aois = _coerce(aoi_set)
    cx = np.array([a.cx for a in aois], dtype=np.float64)
    cy = np.array([a.cy for a in aois], dtype=np.float64)
    got = assign_aoi(cx, cy, aois)
    expected = np.array([a.name for a in aois], dtype=object)
    wrong = got != expected
    if wrong.any():
        detail = "\n".join(
            f"  {aois[i].name!r} centre ({aois[i].cx}, {aois[i].cy}) came back as {got[i]!r}"
            for i in np.where(wrong)[0]
        )
        raise AssertionError(
            f"centre recovery failed for {name or 'this set'} "
            f"({wrong.sum()} of {len(aois)}):\n{detail}"
        )


def check_both_eyes() -> None:
    """Run ``check_centres`` over both definition files."""
    for eye, path in AOI_PATHS.items():
        check_centres(load_aois(eye), name=f"{eye} ({path.name})")


# --- labelling the fixation table --------------------------------------------
def _run_id() -> pl.Expr:
    """Zero-based counter that steps every time the label changes."""
    changed = (pl.col("_label") != pl.col("_label").shift(1)).fill_null(True)
    return changed.cast(pl.Int64).cum_sum() - 1


def add_aoi_labels(fixations: pl.DataFrame, aoi_left: AOISetLike,
                   aoi_right: AOISetLike) -> pl.DataFrame:
    """Add per-eye region labels and run identifiers to the fixation table.

    The table holds one row per fixation per eye. Each row is labelled against
    only its own eye's ellipses and fills only that eye's columns; the other
    eye's columns stay null on that row.

    A run is a stretch of consecutive fixations in the same region, which is what
    the check and transition features treat as a single glance. Run identifiers
    are counted within each eye separately: an interleaved left/right ordering
    would miscount at every switch between eyes.
    """
    left_set = _coerce(aoi_left)
    right_set = _coerce(aoi_right)

    x = fixations["x"].to_numpy()
    y = fixations["y"].to_numpy()
    is_left = (fixations["eye"] == "L").to_numpy()
    is_right = (fixations["eye"] == "R").to_numpy()

    left_vals = np.array([None] * fixations.height, dtype=object)
    right_vals = np.array([None] * fixations.height, dtype=object)
    if is_left.any():
        left_vals[is_left] = assign_aoi(x[is_left], y[is_left], left_set)
    if is_right.any():
        right_vals[is_right] = assign_aoi(x[is_right], y[is_right], right_set)

    df = fixations.with_columns(
        pl.Series("aoi_left", left_vals.tolist(), dtype=pl.Utf8),
        pl.Series("aoi_right", right_vals.tolist(), dtype=pl.Utf8),
    ).sort(["subject", "drive", "onset_sample", "eye"])

    for eye_code, label_col, run_col in (("L", "aoi_left", "aoi_run_id_left"),
                                         ("R", "aoi_right", "aoi_run_id_right")):
        df = df.with_columns(pl.col(label_col).alias("_label")).with_columns(
            pl.when(pl.col("eye") == eye_code)
            .then(_run_id().over(["subject", "drive", "eye"]))
            .otherwise(None)
            .alias(run_col)
        ).drop("_label")

    return df
