# Data

## What is here

**`features_windows.parquet`** — 872 windows, one row each, keyed by subject,
drive, and window index, carrying the 83 modelled features. This is the input to
every model and test in the repository.

Windows are 90 s at 50% overlap. Drive 1 is the sober baseline; drives 2, 3 and
4 follow a dose at descending breath alcohol concentration. Counts per drive are
221, 217, 216 and 218, from 18 subjects present and non-degenerate across all
four drives.

Row order is carried over from the analysis run untouched. Both model families
subsample rows during fitting, so re-sorting the file changes which rows each
tree sees and moves the third decimal of the scores.

**`fixation_density.parquet`** — pooled fixation counts per eye on the grid the
area-of-interest figure draws. One row per occupied cell: eye, cell centre, and
count. No subject, drive, or time is attached; it is the cohort's fixations
summed together and cannot be taken apart.

**`aoi_definitions_left.json`, `aoi_definitions_right.json`** — the five region
ellipses per eye, with the density-clustering parameters they were fitted from
recorded in each file's header.

**`raw/`** — empty. See below.

## What is not here, and why

The 60 Hz recordings are not ours to release. They are the raw output of a
driver monitoring system worn through an alcohol-dosing protocol, and they are
identifiable in the way any continuous biometric recording is. Requests should
go to the Driving Safety Research Institute at the University of Iowa, who hold
the study data.

Three stages therefore cannot run here: fixation detection, the feature build,
and fitting ROCKET. Their code is in `scripts/`, and the results of the original
ROCKET run, including per-window scores, are in `results/`.

## Units

Gaze is exported as normalized direction-vector components. No screen geometry
accompanies the export, so coordinates are neither pixels nor degrees of visual
angle, and distances derived from them are in those same normalized units.
Thresholds built on them are empirical rather than physiologically derived. Time
is sample order at 60 Hz.

## Subjects

Subject labels are `S01` to `S18` and were assigned for this release. They do not
correspond to the identifiers in the study record.

## Terms

The derived data in this directory and in `results/` is released under CC BY 4.0
(`../LICENSE-DATA`). The code is MIT (`../LICENSE`).
