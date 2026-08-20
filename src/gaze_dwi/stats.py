"""Scoring, weighting, and the statistical tests.

The unit of analysis is the subject, everywhere. Windows overlap by half their
length and roughly two dozen come from each person, so treating windows as
independent observations would manufacture significance out of the windowing
choice. Every number that reaches the paper is therefore computed within a
subject first and compared across the eighteen of them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score


def per_subject_auc(subjects: np.ndarray, y: np.ndarray,
                    scores: np.ndarray) -> pd.Series:
    """Area under the ROC curve computed separately within each subject.

    Scoring within a subject asks whether that driver's impaired windows rank
    above their own sober ones, which is the question a monitoring system faces.
    A pooled score would let a model look good by learning who tends to score
    high overall, without separating anyone's two drives.

    Subjects without both classes present are skipped, since a curve is
    undefined there.
    """
    return pd.Series({
        s: roc_auc_score(y[subjects == s], scores[subjects == s])
        for s in np.unique(subjects)
        if len(np.unique(y[subjects == s])) == 2
    })


def skill(auc: float) -> float:
    """Rescale an AUC to a weight in [0, 1], zero at or below chance.

    Used to weight a fold's contribution to the importance ranking. A fold in
    which the model performed no better than chance has nothing to say about
    which features matter, so it contributes nothing rather than adding noise.
    """
    return max(0.0, 2.0 * auc - 1.0)


def fold_weights(n_windows: np.ndarray, aucs: np.ndarray) -> np.ndarray:
    """Weight each fold by how much it saw and how well it did."""
    return np.asarray(n_windows, float) * np.array([skill(a) for a in aucs])


def combine_contrasts(values: pd.DataFrame, contrast_aucs: dict[str, float],
                      contrasts: list[str]) -> pd.Series:
    """Pool per-contrast importances, weighting each contrast by its own skill."""
    weights = np.array([skill(contrast_aucs[c]) for c in contrasts])
    return pd.Series(
        (values[contrasts].to_numpy() * weights).sum(axis=1) / weights.sum(),
        index=values.index,
    )


def paired_wilcoxon(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Paired signed-rank test over the subjects present in both series.

    Non-parametric because eighteen paired observations is far too few to lean
    on a normality assumption, and one atypical driver would otherwise dominate.
    """
    shared = a.index.intersection(b.index)
    a, b = a.loc[shared], b.loc[shared]
    return float((a - b).mean()), float(wilcoxon(a, b).pvalue)


def cohens_dz(differences: np.ndarray) -> float:
    """Standardized paired effect: mean difference over its standard deviation."""
    differences = np.asarray(differences, float)
    sd = differences.std(ddof=1)
    return float(differences.mean() / sd) if sd > 0 else 0.0


def benjamini_hochberg(p: np.ndarray, alpha: float = 0.05):
    """Control the false-discovery rate across a family of tests.

    Testing 83 features one at a time would turn up several apparent findings by
    chance alone. Benjamini-Hochberg bounds the share of the calls that are
    false, which is the sensible guarantee when the point is to produce a
    shortlist rather than to defend one hypothesis. It is less strict than
    controlling the chance of any false call at all, because it spends the error
    budget where small p-values are already dense.

    Returns the rejection mask, the adjusted values, and the p-value cutoff.
    """
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]

    critical = np.arange(1, m + 1) / m * alpha
    passing = ranked <= critical

    reject = np.zeros(m, bool)
    cutoff = np.nan
    if passing.any():
        last = np.where(passing)[0].max()
        cutoff = ranked[last]
        reject[order[:last + 1]] = True

    # Step up from the largest p-value so the adjusted values stay monotone.
    adjusted = np.empty(m)
    running = 1.0
    for i in range(m - 1, -1, -1):
        running = min(running, ranked[i] * m / (i + 1))
        adjusted[order[i]] = running

    return reject, adjusted, cutoff
