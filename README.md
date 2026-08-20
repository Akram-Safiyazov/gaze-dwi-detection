# Interpretable gaze-based detection of alcohol-impaired driving

Analysis code and derived data for a driving-simulator study asking whether
engineered gaze features can separate alcohol-impaired from sober driving as
well as a learned time-series representation can, and whether the resulting
model can say *why* it flagged a driver.

Binocular gaze was recorded at 60 Hz across a sober baseline drive and three
post-dose drives at descending breath alcohol concentration. Recordings were cut
into 90 s windows at 50% overlap, and 83 features spanning area-of-interest
allocation, glance timing, scanpath structure, dispersion, and oculomotor
dynamics were computed per window and grouped into 28 constructs. LightGBM on
those features is compared against the Random Convolutional Kernel Transform
(ROCKET) on the raw four-channel waveform, under leave-one-subject-out
validation across three drive contrasts.

## What you can run

Everything about the interpretable model reproduces from the data in this
repository:

```bash
uv sync
uv run python scripts/03_fit_lightgbm.py      # per-subject AUC, SHAP, importance
uv run python scripts/05_univariate_tests.py  # paired tests with FDR control
uv run python scripts/06_make_figures.py      # all five figures
```

The raw 60 Hz recordings are not ours to release, so the two stages that consume
them cannot run here. `scripts/01_detect_fixations.py` and
`scripts/02_build_features.py` rebuild the feature matrix from the waveform, and
`scripts/04_fit_rocket.py` fits the ROCKET baseline; all three read
`data/raw/`, which ships empty. Their code is included because the paper
describes those methods, and ROCKET's per-window scores are in `results/` so its
comparison against LightGBM can be re-tested without refitting it.

See [docs/reproducing.md](docs/reproducing.md) for what each script needs and
what it writes.

## Layout

```
data/        the 83-feature window matrix, area-of-interest definitions,
             and a binned fixation density map
results/     cached model output; every number in the paper traces to a file here
figures/     the five figures, as vector PDFs
src/gaze_dwi/
  config.py    paths, cohort, window and model settings
  catalog.py   the 83 features and the 28 constructs they report under
  windows.py   cleaning the trace and cutting the window grid
  aoi.py       ellipse geometry and glance-run labelling
  features/    one module per feature family
  models/      leave-one-subject-out fitting for both model families
  stats.py     per-subject AUC, paired tests, effect sizes, FDR control
  figures.py   the five figures
scripts/     the pipeline, numbered in the order the methods describe it
notebooks/   three walkthroughs over the cached results
docs/        data dictionary, pipeline description, reproduction notes
tests/       unit tests for the feature code, on synthetic input
```

## Data

`data/features_windows.parquet` holds 872 windows from 18 subjects across four
drives, keyed by subject, drive, and window index, with the 83 modelled features.
Subject identifiers are renumbered `S01` to `S18` and do not correspond to the
identifiers used in the study record.

Nothing released here can reconstruct a participant's gaze trace. The features
are window-level summaries, and the fixation density map is binned counts pooled
across the cohort with no subject attached. See [data/README.md](data/README.md)
for provenance and the terms.

## Citation

If you use this code or the derived data, please cite the paper. See
`CITATION.cff`.

## License

Code is MIT (`LICENSE`). The derived data in `data/` and `results/` is CC BY 4.0
(`LICENSE-DATA`).
