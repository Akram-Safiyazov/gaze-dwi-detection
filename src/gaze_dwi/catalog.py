"""The 83 modelled features and the 28 constructs they are reported under.

This is the only place the modelling set is defined. The feature builder, the
models, the figures, and the generated data dictionary all read ``CONSTRUCTS``
from here, so a rename propagates everywhere at once instead of drifting between
the analysis and the write-up.

Why constructs at all. Correlated features split attribution arbitrarily between
themselves, and the split lands differently in each contrast, so a per-feature
importance ranking is unstable in a way that has nothing to do with behaviour.
Grouping by what a feature measures gives a ranking that survives the change.
Members are grouped by construct, not by correlation, so the grouping is fixed
before any model is fitted and is identical across every contrast.

Names are shared with the paper's feature catalog table; ``label`` produces the
display form used in the figures.
"""

from __future__ import annotations

# Feature-name fragments. Mirrors are pooled into a single AnyMirror region, so
# consecutive glances that hop between mirrors count as one check rather than
# three; "Other" is everything outside the five named areas of interest.
_FIX_AOIS = [("Road", "Road"), ("AnyMirror", "Mirror"),
             ("Dashboard", "Dashboard"), ("Other", "Other")]
_CHECK_AOIS = [("Dashboard", "Dashboard"), ("AnyMirror", "Mirror"), ("Other", "Other")]

CONSTRUCTS: dict[str, list[str]] = {}

# --- fixation allocation across areas of interest ----------------------------
for _key, _name in _FIX_AOIS:
    CONSTRUCTS[f"{_name} fixations"] = [
        f"n_fixations_{_key}", f"mean_fix_duration_{_key}", f"cv_fix_duration_{_key}",
    ]

# --- glance timing -----------------------------------------------------------
for _key, _name in _CHECK_AOIS:
    CONSTRUCTS[f"{_name} checks"] = [
        f"n_checks_{_key}", f"mean_inter_check_interval_{_key}",
        f"cv_inter_check_interval_{_key}",
    ]

# --- scanpath structure ------------------------------------------------------
CONSTRUCTS["Scanpath volume and unpredictability"] = [
    "n_transitions", "transition_entropy", "stationary_entropy",
]
CONSTRUCTS["Road to Dashboard exchange"] = ["P_Road_to_Dashboard", "P_Dashboard_to_Road"]
CONSTRUCTS["Road to Mirror exchange"] = ["P_Road_to_AnyMirror", "P_AnyMirror_to_Road"]
CONSTRUCTS["Road to Other exchange"] = ["P_Road_to_None", "P_None_to_Road"]
CONSTRUCTS["Return-to-road latency"] = [
    "return_to_road_latency_mean", "return_to_road_latency_max",
]

# --- spatial and oculomotor --------------------------------------------------
CONSTRUCTS["Fixation-cloud dispersion"] = ["horizontal_range_iqr", "vertical_range_iqr", "nni"]
CONSTRUCTS["Fixation statistics"] = [
    "fixation_rate", "fix_duration_median", "fix_duration_iqr",
    "fix_duration_p5", "fix_duration_p90",
]
CONSTRUCTS["Saccade statistics"] = [
    "saccade_amplitude_median", "saccade_amplitude_iqr", "saccade_amplitude_p5",
    "saccade_amplitude_p90", "frac_horizontal",
]
CONSTRUCTS["Scanpath recurrence"] = ["RR"]

# --- raw waveform ------------------------------------------------------------
# Spread is carried by percentiles and the IQR rather than by mean, standard
# deviation, range, min or max. Those last five are single-sample extremes on a
# trace that contains blinks, dropouts and interpolation seams, and their
# expected value grows with the length of the window.
CONSTRUCTS["Gaze position x"] = [f"gzc_X_{s}" for s in ("median", "p05", "p95", "skew", "kurtosis")]
CONSTRUCTS["Gaze position y"] = [f"gzc_Y_{s}" for s in ("median", "p05", "p95", "skew", "kurtosis")]
CONSTRUCTS["Gaze velocity x"] = [f"vlc_X_{s}" for s in ("median", "iqr", "p05", "p95", "skew", "kurtosis")]
CONSTRUCTS["Gaze velocity y"] = [f"vlc_Y_{s}" for s in ("median", "iqr", "p05", "p95", "skew", "kurtosis")]
CONSTRUCTS["Gaze speed"] = [f"spc_{s}" for s in ("median", "iqr", "p05", "p95", "skew", "kurtosis")]
CONSTRUCTS["Fractal dimension"] = ["dyc_X_higuchi", "dyc_Y_higuchi", "dyhc"]
for _ax in ("X", "Y"):
    _lower = _ax.lower()
    CONSTRUCTS[f"Decorrelation time {_lower}"] = [f"dyc_{_ax}_decorr"]
    CONSTRUCTS[f"Sample entropy {_lower}"] = [f"dyc_{_ax}_sampen"]
    CONSTRUCTS[f"DFA exponent {_lower}"] = [f"dyc_{_ax}_dfa"]

FEATURES: list[str] = [f for members in CONSTRUCTS.values() for f in members]
CONSTRUCT_NAMES: list[str] = list(CONSTRUCTS)
CONSTRUCT_OF: dict[str, str] = {f: c for c, fs in CONSTRUCTS.items() for f in fs}

assert len(CONSTRUCTS) == 28, f"expected 28 constructs, got {len(CONSTRUCTS)}"
assert len(FEATURES) == len(set(FEATURES)) == 83, f"expected 83 features, got {len(FEATURES)}"

# --- families ----------------------------------------------------------------
# The five groups the methods section describes. Only used to section the
# generated data dictionary; the models never see it.
FAMILY_ORDER = [
    "Fixation allocation across areas of interest",
    "Glance timing",
    "Scanpath structure",
    "Spatial and oculomotor",
    "Raw waveform",
]


def _family_of(construct: str) -> str:
    if construct.endswith("fixations"):
        return FAMILY_ORDER[0]
    if construct.endswith("checks"):
        return FAMILY_ORDER[1]
    if "exchange" in construct or construct in (
            "Scanpath volume and unpredictability", "Return-to-road latency"):
        return FAMILY_ORDER[2]
    if construct in ("Fixation-cloud dispersion", "Fixation statistics",
                     "Saccade statistics", "Scanpath recurrence"):
        return FAMILY_ORDER[3]
    return FAMILY_ORDER[4]


FAMILIES: dict[str, str] = {c: _family_of(c) for c in CONSTRUCT_NAMES}

# --- display names -----------------------------------------------------------
_AOI_SHORT = {"Road": "Rd", "AnyMirror": "Mir", "Dashboard": "Dash",
              "None": "Other", "Other": "Other"}

_MEMBER_EXACT = {
    "n_transitions": "transition count",
    "transition_entropy": "transition entropy",
    "stationary_entropy": "stationary entropy",
    "return_to_road_latency_mean": "mean",
    "return_to_road_latency_max": "maximum",
    "horizontal_range_iqr": "horizontal IQR",
    "vertical_range_iqr": "vertical IQR",
    "nni": "nearest-neighbour index",
    "fixation_rate": "rate",
    "frac_horizontal": "fraction horizontal",
    "dyc_X_higuchi": "Higuchi x",
    "dyc_Y_higuchi": "Higuchi y",
    "dyhc": "Higuchi 2-D",
    "RR": "recurrence rate",
    "dyc_X_decorr": "decorrelation time",
    "dyc_Y_decorr": "decorrelation time",
    "dyc_X_sampen": "sample entropy",
    "dyc_Y_sampen": "sample entropy",
    "dyc_X_dfa": "detrended-fluctuation exponent",
    "dyc_Y_dfa": "detrended-fluctuation exponent",
}

_MEMBER_PREFIX = [
    ("n_fixations_", "count"),
    ("mean_fix_duration_", "mean duration"),
    ("cv_fix_duration_", "duration CV"),
    ("n_checks_", "count"),
    ("mean_inter_check_interval_", "mean inter-check interval"),
    ("cv_inter_check_interval_", "interval CV"),
]


def member_label(feature: str) -> str:
    """Short name for a feature within its construct, as the catalog words it."""
    if feature.startswith("P_") and "_to_" in feature:
        src, dst = feature[2:].split("_to_")
        return f"P({_AOI_SHORT.get(src, src)} to {_AOI_SHORT.get(dst, dst)})"
    if feature in _MEMBER_EXACT:
        return _MEMBER_EXACT[feature]
    for prefix, name in _MEMBER_PREFIX:
        if feature.startswith(prefix):
            return name
    stat = feature.split("_")[-1]
    return {"skew": "skewness", "iqr": "IQR"}.get(stat, stat)


def label(feature: str) -> str:
    """Full display name for a feature.

    A construct with only one member is named by the construct alone, since there
    the construct and the feature are the same thing.
    """
    construct = CONSTRUCT_OF.get(feature)
    if construct is None:
        return feature
    if len(CONSTRUCTS[construct]) == 1:
        return construct
    return f"{construct}: {member_label(feature)}"
