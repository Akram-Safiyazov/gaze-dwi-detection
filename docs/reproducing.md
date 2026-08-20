# Reproducing the results

## Setup

```bash
uv sync
```

Or with pip, in a Python 3.11 environment:

```bash
pip install -r requirements.txt && pip install -e .
```

Versions that affect the numbers are pinned rather than bounded. Gradient
boosting and the random kernel transform both change slightly between minor
releases, so a range would reproduce the analysis but not the results.

## What runs on what ships

| Script | Needs | Time | Writes |
|---|---|---|---|
| `03_fit_lightgbm.py` | released data | ~30 s | four files in `results/` |
| `05_univariate_tests.py` | released data | ~2 s | `results/univariate_d1d2.csv` |
| `06_make_figures.py` | `results/` | ~10 s | five PDFs in `figures/` |
| `01_detect_fixations.py` | raw export | ~5 min | fixation table |
| `02_build_features.py` | raw export, fixations | ~20 min | the feature matrix |
| `04_fit_rocket.py` | raw export | hours | ROCKET ledger and scores |

The three raw-export scripts exit with an explanation rather than a traceback
when the data is absent.

```bash
uv run pytest                             # 36 tests, no data needed
uv run python scripts/03_fit_lightgbm.py
uv run python scripts/05_univariate_tests.py
uv run python scripts/06_make_figures.py
```

Or `make all`.

## What you should see

`03_fit_lightgbm.py`:

```
D1 vs D2: mean per-subject AUC 0.932
D1 vs D3: mean per-subject AUC 0.900
D1 vs D4: mean per-subject AUC 0.905

leading constructs:            n_features  combined
Return-to-road latency                  2      7.39
Fixation statistics                     5      7.06
Decorrelation time y                    1      7.06
Gaze speed                              6      6.89

ROCKET versus LightGBM:
          rocket_mean  lightgbm_mean  difference  wilcoxon_p
D1 vs D2        0.960          0.932       0.028       0.088
D1 vs D3        0.937          0.900       0.037       0.173
D1 vs D4        0.947          0.905       0.042       0.088
```

`05_univariate_tests.py` reports 20 of 83 features clearing a 5% false-discovery
rate, evenly split between those higher under alcohol and those higher when
sober, with return-to-road latency and vertical gaze decorrelation time the two
strongest.

## Tolerances

The LightGBM numbers above should reproduce exactly on the pinned versions.
Across platforms, expect agreement to about three decimal places: the library
builds histograms across threads, and the summation order can differ.

Two things are more sensitive than they look, and both are handled in the code
rather than left to chance:

**Row order.** Both models subsample rows, so the order of the feature matrix
changes which rows each tree sees. Re-sorting `features_windows.parquet` moves
the D1-vs-D3 mean AUC by about 0.008 and its p-value from 0.17 to 0.09. The
file therefore ships in the order the analysis used. The conclusion does not
turn on this, since the difference is non-significant either way, but the third
decimal does.

**Ties.** Some subjects score identically under both families. Whether those
count as ties or as differences of order 1e-16 changes the signed-rank p-value
for D1 vs D3 from 0.173 to 0.182. Subject AUCs are rounded to six decimals
before testing so the ties are treated as ties.

## Rebuilding from raw

With the raw export in `data/raw/`:

```bash
uv run python scripts/01_detect_fixations.py
uv run python scripts/02_build_features.py
uv run python scripts/04_fit_rocket.py
```

`04_fit_rocket.py` is resumable: it writes per-window scores before appending to
the ledger, skips combinations already recorded, and can be interrupted freely.
`--status` reports progress.
