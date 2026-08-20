# Data dictionary

The 83 features in `data/features_windows.parquet`, grouped into the 28
constructs importance is reported under. Generated from
`src/gaze_dwi/catalog.py`, which is the single definition of both.

Coordinates are normalized gaze-direction units, not pixels or degrees; see
`../data/README.md`. Every feature is computed over one 90 s window, per eye,
and averaged across the two eyes.

A value may be absent where the window does not support it: a region that was
never looked at has no mean fixation duration, and fewer than two checks leave
no interval to measure. Those are missing rather than zero, and the models
handle them natively.

## Fixation allocation across areas of interest

### Road fixations

How often and how long gaze rests on the roadway ahead.

| Feature | Measures | Unit |
|---|---|---|
| `n_fixations_Road` | count | count |
| `mean_fix_duration_Road` | mean duration | ms |
| `cv_fix_duration_Road` | duration CV | ratio |

### Mirror fixations

The same, for the three mirrors pooled into one region.

| Feature | Measures | Unit |
|---|---|---|
| `n_fixations_AnyMirror` | count | count |
| `mean_fix_duration_AnyMirror` | mean duration | ms |
| `cv_fix_duration_AnyMirror` | duration CV | ratio |

### Dashboard fixations

The same, for the dashboard.

| Feature | Measures | Unit |
|---|---|---|
| `n_fixations_Dashboard` | count | count |
| `mean_fix_duration_Dashboard` | mean duration | ms |
| `cv_fix_duration_Dashboard` | duration CV | ratio |

### Other fixations

The same, for everything outside the five named regions.

| Feature | Measures | Unit |
|---|---|---|
| `n_fixations_Other` | count | count |
| `mean_fix_duration_Other` | mean duration | ms |
| `cv_fix_duration_Other` | duration CV | ratio |

## Glance timing

### Dashboard checks

How often the dashboard is checked and how evenly those checks are spaced. Consecutive fixations in the region count as one check.

| Feature | Measures | Unit |
|---|---|---|
| `n_checks_Dashboard` | count | count |
| `mean_inter_check_interval_Dashboard` | mean inter-check interval | s |
| `cv_inter_check_interval_Dashboard` | interval CV | ratio |

### Mirror checks

The same, for the mirrors. A glance sweeping across two mirrors counts once.

| Feature | Measures | Unit |
|---|---|---|
| `n_checks_AnyMirror` | count | count |
| `mean_inter_check_interval_AnyMirror` | mean inter-check interval | s |
| `cv_inter_check_interval_AnyMirror` | interval CV | ratio |

### Other checks

The same, for unnamed regions.

| Feature | Measures | Unit |
|---|---|---|
| `n_checks_Other` | count | count |
| `mean_inter_check_interval_Other` | mean inter-check interval | s |
| `cv_inter_check_interval_Other` | interval CV | ratio |

## Scanpath structure

### Scanpath volume and unpredictability

How much the scanpath moves between regions, and how predictable the next region is.

| Feature | Measures | Unit |
|---|---|---|
| `n_transitions` | transition count | count |
| `transition_entropy` | transition entropy | bits |
| `stationary_entropy` | stationary entropy | bits |

### Road to Dashboard exchange

How readily gaze passes between the roadway and the dashboard, in each direction.

| Feature | Measures | Unit |
|---|---|---|
| `P_Road_to_Dashboard` | P(Rd to Dash) | probability |
| `P_Dashboard_to_Road` | P(Dash to Rd) | probability |

### Road to Mirror exchange

The same, between the roadway and the mirrors.

| Feature | Measures | Unit |
|---|---|---|
| `P_Road_to_AnyMirror` | P(Rd to Mir) | probability |
| `P_AnyMirror_to_Road` | P(Mir to Rd) | probability |

### Road to Other exchange

The same, between the roadway and unnamed regions.

| Feature | Measures | Unit |
|---|---|---|
| `P_Road_to_None` | P(Rd to Other) | probability |
| `P_None_to_Road` | P(Other to Rd) | probability |

### Return-to-road latency

How many fixations elapse after gaze leaves the roadway before it comes back.

| Feature | Measures | Unit |
|---|---|---|
| `return_to_road_latency_mean` | mean | fixations |
| `return_to_road_latency_max` | maximum | fixations |

## Spatial and oculomotor

### Fixation-cloud dispersion

How widely the fixations range and how tightly they bunch, using no region definition at all.

| Feature | Measures | Unit |
|---|---|---|
| `horizontal_range_iqr` | horizontal IQR | gaze units |
| `vertical_range_iqr` | vertical IQR | gaze units |
| `nni` | nearest-neighbour index | ratio |

### Fixation statistics

The rate and duration distribution of fixations, regardless of where they land.

| Feature | Measures | Unit |
|---|---|---|
| `fixation_rate` | rate | per minute |
| `fix_duration_median` | median | ms |
| `fix_duration_iqr` | IQR | ms |
| `fix_duration_p5` | p5 | ms |
| `fix_duration_p90` | p90 | ms |

### Saccade statistics

How far gaze travels between consecutive fixations, and how often that movement is horizontal.

| Feature | Measures | Unit |
|---|---|---|
| `saccade_amplitude_median` | median | gaze units |
| `saccade_amplitude_iqr` | IQR | gaze units |
| `saccade_amplitude_p5` | p5 | gaze units |
| `saccade_amplitude_p90` | p90 | gaze units |
| `frac_horizontal` | fraction horizontal | proportion |

### Scanpath recurrence

How often gaze returns to somewhere it has already been.

| Feature | Measures | Unit |
|---|---|---|
| `RR` | recurrence rate | proportion |

## Raw waveform

### Gaze position x

Where gaze sat horizontally over the window.

| Feature | Measures | Unit |
|---|---|---|
| `gzc_X_median` | median | gaze units |
| `gzc_X_p05` | p05 | gaze units |
| `gzc_X_p95` | p95 | gaze units |
| `gzc_X_skew` | skewness | gaze units |
| `gzc_X_kurtosis` | kurtosis | gaze units |

### Gaze position y

The same, vertically.

| Feature | Measures | Unit |
|---|---|---|
| `gzc_Y_median` | median | gaze units |
| `gzc_Y_p05` | p05 | gaze units |
| `gzc_Y_p95` | p95 | gaze units |
| `gzc_Y_skew` | skewness | gaze units |
| `gzc_Y_kurtosis` | kurtosis | gaze units |

### Gaze velocity x

How fast gaze moved horizontally, from a smoothed derivative of the trace.

| Feature | Measures | Unit |
|---|---|---|
| `vlc_X_median` | median | gaze units per second |
| `vlc_X_iqr` | IQR | gaze units per second |
| `vlc_X_p05` | p05 | gaze units per second |
| `vlc_X_p95` | p95 | gaze units per second |
| `vlc_X_skew` | skewness | gaze units per second |
| `vlc_X_kurtosis` | kurtosis | gaze units per second |

### Gaze velocity y

The same, vertically.

| Feature | Measures | Unit |
|---|---|---|
| `vlc_Y_median` | median | gaze units per second |
| `vlc_Y_iqr` | IQR | gaze units per second |
| `vlc_Y_p05` | p05 | gaze units per second |
| `vlc_Y_p95` | p95 | gaze units per second |
| `vlc_Y_skew` | skewness | gaze units per second |
| `vlc_Y_kurtosis` | kurtosis | gaze units per second |

### Gaze speed

How fast gaze moved overall, combining both axes.

| Feature | Measures | Unit |
|---|---|---|
| `spc_median` | median | gaze units per second |
| `spc_iqr` | IQR | gaze units per second |
| `spc_p05` | p05 | gaze units per second |
| `spc_p95` | p95 | gaze units per second |
| `spc_skew` | skewness | gaze units per second |
| `spc_kurtosis` | kurtosis | gaze units per second |

### Fractal dimension

How much of the space the trace fills as it moves, per axis and for the two-dimensional path.

| Feature | Measures | Unit |
|---|---|---|
| `dyc_X_higuchi` | Higuchi x | dimensionless |
| `dyc_Y_higuchi` | Higuchi y | dimensionless |
| `dyhc` | Higuchi 2-D | dimensionless |

### Decorrelation time x

How long the horizontal trace stays correlated with itself. A slower, smoother trace scores higher.

| Feature | Measures | Unit |
|---|---|---|
| `dyc_X_decorr` | decorrelation time | samples |

### Sample entropy x

How unpredictable the next horizontal sample is, given the recent past.

| Feature | Measures | Unit |
|---|---|---|
| `dyc_X_sampen` | sample entropy | dimensionless |

### DFA exponent x

Whether horizontal wandering compounds over time or returns to where it started.

| Feature | Measures | Unit |
|---|---|---|
| `dyc_X_dfa` | detrended-fluctuation exponent | dimensionless |

### Decorrelation time y

The same, vertically.

| Feature | Measures | Unit |
|---|---|---|
| `dyc_Y_decorr` | decorrelation time | samples |

### Sample entropy y

The same, vertically.

| Feature | Measures | Unit |
|---|---|---|
| `dyc_Y_sampen` | sample entropy | dimensionless |

### DFA exponent y

The same, vertically.

| Feature | Measures | Unit |
|---|---|---|
| `dyc_Y_dfa` | detrended-fluctuation exponent | dimensionless |

## Summary

83 features across 28 constructs.

| Construct | Features |
|---|---|
| Road fixations | 3 |
| Mirror fixations | 3 |
| Dashboard fixations | 3 |
| Other fixations | 3 |
| Dashboard checks | 3 |
| Mirror checks | 3 |
| Other checks | 3 |
| Scanpath volume and unpredictability | 3 |
| Road to Dashboard exchange | 2 |
| Road to Mirror exchange | 2 |
| Road to Other exchange | 2 |
| Return-to-road latency | 2 |
| Fixation-cloud dispersion | 3 |
| Fixation statistics | 5 |
| Saccade statistics | 5 |
| Scanpath recurrence | 1 |
| Gaze position x | 5 |
| Gaze position y | 5 |
| Gaze velocity x | 6 |
| Gaze velocity y | 6 |
| Gaze speed | 6 |
| Fractal dimension | 3 |
| Decorrelation time x | 1 |
| Sample entropy x | 1 |
| DFA exponent x | 1 |
| Decorrelation time y | 1 |
| Sample entropy y | 1 |
| DFA exponent y | 1 |
