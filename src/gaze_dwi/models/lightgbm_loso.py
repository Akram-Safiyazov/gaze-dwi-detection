"""LightGBM on the engineered features, leave-one-subject-out.

One pass returns everything the analysis needs from a single fitting run: the
held-out subject's AUC, the attribution the model placed on each feature for
that subject's windows, and the number of windows involved. Refitting separately
for the score and for the attribution would double the cost and risk the two
disagreeing.

Attribution uses Shapley additive explanations. Within each fold the mean
absolute value per feature is normalized to a share of that fold's total before
anything is combined, because the magnitude of a Shapley value scales with how
confidently the model separated that subject. Without the normalization, one
easily classified driver would dominate the ranking simply by having larger
numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.model_selection import LeaveOneGroupOut

from ..config import LIGHTGBM_PARAMS
from ..stats import per_subject_auc, skill


def _shap_values(model: LGBMClassifier, X: np.ndarray) -> np.ndarray:
    """Per-window Shapley values for the positive class."""
    values = shap.TreeExplainer(model).shap_values(X)
    # The library's return shape has varied across versions: older releases give
    # a list per class, newer ones a three-dimensional array.
    if isinstance(values, list):
        return values[1] if len(values) > 1 else values[0]
    if np.ndim(values) == 3:
        return values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
    return values


def run(frame: pd.DataFrame, features: list[str], seed: int,
        params: dict | None = None) -> dict:
    """One leave-one-subject-out pass.

    ``frame`` needs a ``subject`` column, a binary ``y`` column, and the feature
    columns. Returns per-subject AUCs, the fold-weighted feature attribution as
    a share summing to 100, and the out-of-fold predictions.
    """
    params = {**LIGHTGBM_PARAMS, **(params or {})}

    X = frame[features].to_numpy(np.float32)
    subjects = frame["subject"].to_numpy()
    y = frame["y"].to_numpy()

    predictions = np.full(len(y), np.nan)
    shares, weights = [], []

    for train, test in LeaveOneGroupOut().split(X, y, subjects):
        model = LGBMClassifier(**params, random_state=seed).fit(X[train], y[train])
        predicted = model.predict_proba(X[test])[:, 1]
        predictions[test] = predicted

        fold_auc = per_subject_auc(subjects[test], y[test], predicted).mean()

        magnitude = np.abs(_shap_values(model, X[test])).mean(axis=0)
        total = magnitude.sum()
        shares.append(magnitude / total if total > 0 else magnitude)
        # A longer recording says more, and a fold the model could not separate
        # says nothing.
        weights.append(len(test) * skill(fold_auc))

    weights = np.array(weights, dtype=float)
    stacked = np.vstack(shares)
    if weights.sum() > 0:
        attribution = (stacked * weights[:, None]).sum(axis=0) / weights.sum()
    else:
        attribution = stacked.mean(axis=0)

    return {
        "auc": per_subject_auc(subjects, y, predictions),
        "feature_share": pd.Series(attribution * 100.0, index=features),
        "predictions": predictions,
    }


def run_seeds(frame: pd.DataFrame, features: list[str],
              seeds: list[int]) -> dict:
    """Average ``run`` over several seeds.

    The tree ensemble subsamples both rows and columns, so a single seed carries
    real variance. Averaging first means the paired tests compare stable
    quantities rather than two draws.
    """
    passes = [run(frame, features, seed) for seed in seeds]
    return {
        "auc": pd.concat([p["auc"] for p in passes], axis=1).mean(axis=1),
        "feature_share": pd.concat([p["feature_share"] for p in passes],
                                   axis=1).mean(axis=1),
    }


def constructs(feature_share: pd.Series,
               construct_map: dict[str, list[str]]) -> pd.Series:
    """Sum feature attribution within each construct.

    Shapley values are additive, so the attribution of a group of features is
    the sum of theirs. This is what makes the construct-level number a
    well-defined quantity rather than an average of ranks.
    """
    return pd.Series({
        name: float(feature_share.reindex(members).fillna(0.0).sum())
        for name, members in construct_map.items()
    })
