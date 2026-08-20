# Pipeline

How a raw recording becomes a score, in the order the methods describe it. Each
stage names the script that runs it and what it needs.

```
raw 60 Hz gaze  ──┬──▶  fixation detection  ──▶  region labelling  ──┐
   (restricted)   │            (01)                                  │
                  │                                                  ▼
                  │                                        five fixation families
                  │                                                  │
                  └──────────────▶  waveform family  ────────────────┤
                                          (02)                       │
                                                                     ▼
                                                        83-feature window matrix
                                                                     │
                                        ┌────────────────────────────┤
                                        ▼                            ▼
                            LightGBM, leave-one-subject-out    univariate tests
                                       (03)                          (05)
                                        │                            │
   raw 60 Hz gaze ──▶ ROCKET (04) ──────┤                            │
                                        ▼                            ▼
                                   results/  ──────▶  figures (06)
```

## 1. Cleaning and windowing

A frame is missing if it is null or carries the value 99.0, evaluated per
channel so a defect in one eye does not discard the other. Gaps shorter than six
samples, about one blink at 60 Hz, are linearly interpolated; longer gaps are
left as holes and filled only at the last moment, so a dropout cannot pass as
real gaze in any statistic computed before then.

Recordings are cut into 90 s windows at 50% overlap. Ninety seconds is long
enough for the slower measures, decorrelation time and mirror-check intervals
among them, to be estimable within one window. The trailing partial window is
dropped so every window is the same length, which matters because several
features have an expected value that grows with window length.

The cohort is the 18 subjects with all four drives present and no channel
missing more than 20% of its frames.

## 2. Fixation detection — `scripts/01_detect_fixations.py`

Identification by two-means clustering, run separately on each eye of each
recording. Chosen over a velocity threshold because 60 Hz is a moderate sampling
rate and the trace is noisy, conditions under which velocity thresholds
fragment single fixations wherever noise crosses the threshold.

The algorithm draws on the global random number generator, so the run is seeded
per block inside the worker. That makes the output independent of both the
number of workers and the order the blocks are processed, and a rerun reproduces
the table exactly.

Fixations reported at exactly the origin are a tracker placeholder, not a
position, and are dropped before labelling. They fall inside the road region for
both eyes, so keeping them would inflate road dwell and pull every saccade
amplitude toward the same point.

## 3. Regions of interest

Five regions per eye, placed by hand as ellipses over the pooled fixation
density: the road ahead, the dashboard, and the left, right and rearview
mirrors. Anything outside all five is labelled "Other" rather than discarded, so
allocation covers the whole window.

Each eye has its own ellipses, fitted to its own fixation cloud, and the two are
never crossed. A glance sequence is labelled per eye, and a run of consecutive
fixations in one region is one glance, which is the unit the check features use.

## 4. Features — `scripts/02_build_features.py`

Six families, described in `src/gaze_dwi/features/__init__.py`. Five read the
fixation table; the sixth reads the waveform directly and needs no detection at
all, which is what makes it a check on the other five rather than another view
of them.

Every family computes one eye at a time. The two eyes are averaged only at the
very end, once each has been measured on its own terms. The waveform family is
the exception and combines them as it computes, because its measures are defined
on a single trace.

The result is 83 features, grouped into 28 constructs by what they measure. The
grouping is defined in `src/gaze_dwi/catalog.py` and is fixed before any model
is fitted, so it cannot be tuned to the outcome.

## 5. Models

Both families are validated leave-one-subject-out. A driver monitoring system
meets drivers it was not trained on, so a split that let one person appear on
both sides would report a number no deployment could reproduce.

**LightGBM — `scripts/03_fit_lightgbm.py`.** Fitted to the 83 features under the
configuration in `config.py`, over ten seeds per contrast. Attribution comes
from Shapley values on the held-out subject's windows, normalized to a share
within each fold before anything is combined, because the magnitude of a Shapley
value scales with how confidently the model separated that subject.

**ROCKET — `scripts/04_fit_rocket.py`.** Ten thousand random convolutional
kernels feeding a ridge classifier that selects its own regularization strength,
fitted to the raw four-channel waveform. The transform is refitted inside every
fold, so its normalization statistics never see the held-out subject. Needs the
raw export.

The window grid ROCKET is fitted on is asserted equal to the feature matrix's
own, so the two families are compared on identical samples rather than on two
windowings that merely share a nominal length.

## 6. Scoring and testing

Every number is computed within a subject first. Windows overlap by half their
length and about two dozen come from each person, so treating them as
independent observations would manufacture significance out of the windowing.

AUC is computed per held-out subject, giving eighteen paired values per
contrast, compared with a paired signed-rank test. Subject AUCs are rounded
before testing: an AUC over two dozen windows is a ratio of small integers, so
the two families genuinely tie on some subjects, and leaving those ties as
differences of order 1e-16 would feed numerical dust to the test instead of
dropping them.

The univariate tests (`scripts/05_univariate_tests.py`) give each subject one
mean per drive and control the false-discovery rate at 5%.

## 7. Figures — `scripts/06_make_figures.py`

Read cached results and fit nothing.
