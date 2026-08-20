"""Paths, cohort definition, and the settings every stage shares.

Everything a reader might want to change (window length, seeds, the contrasts
being fitted, the model configuration) is declared once here rather than being
repeated in each script.

A note on units. Gaze is exported by the driver monitoring system as normalized
direction-vector components, and no screen geometry accompanies the export, so
coordinates are NOT pixels and NOT degrees of visual angle. Thresholds built on
them are empirical, not physiologically derived. Time is sample order at 60 Hz.
"""

from __future__ import annotations

from pathlib import Path

# --- layout ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FEATURES_PATH = DATA / "features_windows.parquet"
DENSITY_PATH = DATA / "fixation_density.parquet"
AOI_PATHS = {"L": DATA / "aoi_definitions_left.json",
             "R": DATA / "aoi_definitions_right.json"}

# Raw export, needed only by the two pipeline stages that rebuild features from
# the waveform. Not distributed with this repository; see data/README.md.
RAW_GAZE_CSV = RAW / "non_aug_data_all60fps.csv"
FIXATIONS_PATH = RAW / "fixations.parquet"

# --- signal ------------------------------------------------------------------
FPS = 60
GAZE_COLS = ["Left_Gaze_Dir_X", "Left_Gaze_Dir_Y",
             "Right_Gaze_Dir_X", "Right_Gaze_Dir_Y"]
N_CHANNELS = len(GAZE_COLS)

# Empirically observed valid extent of the per-eye direction components. Values
# outside these bounds (notably the 99.0 sentinel the export uses for dropped
# frames) are missing, not real gaze positions.
X_RANGE = (-0.90, 0.95)
Y_RANGE = (-0.70, 0.75)

# Longest gap, in samples, that is linearly interpolated rather than left as a
# hole. Six samples is 100 ms at 60 Hz, about one blink.
MAX_INTERP_GAP = 6

# --- windowing ---------------------------------------------------------------
WINDOW_S = 90
HOP_S = 45                       # 50% overlap
WINDOW_LEN = WINDOW_S * FPS      # 5400 samples
HOP_LEN = HOP_S * FPS            # 2700 samples

# --- cohort and design -------------------------------------------------------
DRIVES = [1, 2, 3, 4]
N_SUBJECTS = 18

# The sober baseline against each post-dose drive. Drive 1 is always the
# negative class.
CONTRASTS = {
    "D1 vs D2": {"drives": [1, 2], "labels": {1: 0, 2: 1}},
    "D1 vs D3": {"drives": [1, 3], "labels": {1: 0, 3: 1}},
    "D1 vs D4": {"drives": [1, 4], "labels": {1: 0, 4: 1}},
}
CONTRAST_NAMES = list(CONTRASTS)

KEYS = ["subject", "drive", "window_id"]

# Results are averaged over these seeds before any test is run, so a reported
# difference cannot be an artefact of one lucky initialization.
SEEDS = list(range(100, 110))

# --- models ------------------------------------------------------------------
# Chosen by a 35-candidate randomized search under subject-grouped inner
# cross-validation, taking the least complex model whose AUC fell within one
# standard error of the best. Frozen here so every run of this repository fits
# the configuration the paper reports.
LIGHTGBM_PARAMS = {
    "learning_rate": 0.1595536525084609,
    "n_estimators": 105,
    "num_leaves": 12,
    "max_depth": -1,
    "min_child_samples": 54,
    "reg_lambda": 0.00252650325524219,
    "reg_alpha": 0.16505285566658795,
    "colsample_bytree": 0.5562185334088652,
    "subsample": 0.6321698645661628,
    "subsample_freq": 1,
    "min_split_gain": 0.1441639943239328,
    "n_jobs": -1,
    "verbosity": -1,
}

ROCKET_N_KERNELS = 10_000
# Exponents for the ridge regularization grid: ten points from 1e-3 to 1e3.
# The classifier picks its own strength from this range by cross-validation.
RIDGE_ALPHAS = (-3, 3, 10)

# Recurrence radius for the fixation-sequence RQA, in normalized gaze units.
# Picked as the radius giving roughly 2% recurrence on the pooled fixation
# distances; see docs/pipeline.md.
RQA_RADIUS = 0.09
