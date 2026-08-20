"""ROCKET on the raw waveform, leave-one-subject-out.

Ten thousand random convolutional kernels are convolved with the four-channel
trace; each kernel contributes a maximum and a proportion-of-positive-values
summary, and a ridge classifier that picks its own regularization strength is
fitted to the result. Nothing about the kernels is learned, which is what makes
the transform fast and what makes it uninterpretable.

The transform is refitted inside every fold. Fitting it once outside would let
the kernel normalization statistics see the held-out subject, which leaks a
small amount of that driver's distribution into the model that is meant not to
know them.

Running this needs the raw export, which is not distributed here. The results it
produced are cached under ``results/``, including per-window scores, so the
comparison against LightGBM can be re-tested without refitting anything.
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl
from aeon.transformations.collection.convolution_based import Rocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from ..config import KEYS, RIDGE_ALPHAS, ROCKET_N_KERNELS, WINDOW_LEN
from ..windows import clean_recording, iter_windows

ALPHAS = np.logspace(*RIDGE_ALPHAS)


def build_windows(raw: pl.DataFrame, grid: pl.DataFrame) -> tuple:
    """Cut the raw recordings onto the same window grid the features use.

    The grid built here is asserted equal to the feature matrix's own, so the
    two model families are compared on identical samples rather than on two
    windowings that merely share a nominal length.
    """
    segments, subjects, drives, window_ids = [], [], [], []

    for (subject, drive), recording in raw.group_by(["Subject", "Drive"],
                                                    maintain_order=True):
        signal = clean_recording(recording)
        for window_id, segment in iter_windows(signal, WINDOW_LEN):
            segments.append(segment.astype(np.float32))
            subjects.append(int(subject))
            drives.append(int(drive))
            window_ids.append(window_id)

    order = np.lexsort((np.array(window_ids), np.array(drives), np.array(subjects)))
    X = np.stack(segments)[order]
    subjects, drives, window_ids = (np.array(a)[order]
                                    for a in (subjects, drives, window_ids))

    built = pl.DataFrame({"subject": subjects, "drive": drives,
                          "window_id": window_ids}).sort(KEYS)
    if not built.equals(grid.select(KEYS).sort(KEYS)):
        raise AssertionError(
            "the waveform window grid does not match the feature matrix; the two "
            "model families would not be compared on the same samples"
        )
    return X, subjects, drives, window_ids


def run(X: np.ndarray, subjects: np.ndarray, y: np.ndarray, seed: int,
        n_kernels: int = ROCKET_N_KERNELS, verbose: bool = True) -> tuple:
    """One leave-one-subject-out pass. Returns per-window scores and elapsed time."""
    scores = np.full(len(y), np.nan)
    splitter = LeaveOneGroupOut()
    n_folds = splitter.get_n_splits(groups=subjects)
    started = time.perf_counter()

    for k, (train, test) in enumerate(splitter.split(X, y, subjects), start=1):
        transform = Rocket(n_kernels=n_kernels, random_state=seed)
        train_features = transform.fit_transform(X[train])
        test_features = transform.transform(X[test])

        scaler = StandardScaler().fit(train_features)
        classifier = RidgeClassifierCV(alphas=ALPHAS).fit(
            scaler.transform(train_features), y[train])
        scores[test] = classifier.decision_function(scaler.transform(test_features))

        if verbose:
            held_out = np.unique(subjects[test])[0]
            print(f"  fold {k}/{n_folds}  subject {held_out}  "
                  f"auc {roc_auc_score(y[test], scores[test]):.3f}", flush=True)

    return scores, time.perf_counter() - started
