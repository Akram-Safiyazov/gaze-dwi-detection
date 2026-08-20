"""Fit LightGBM to the engineered features and score it leave-one-subject-out.

Runs the three drive contrasts over ten seeds each and writes the per-subject
scores, the feature and construct attribution, the agreement between contrasts,
and the headline comparison against the cached ROCKET results.

Takes a few minutes on a laptop. Everything it needs ships with the repository.

    python scripts/03_fit_lightgbm.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaze_dwi.catalog import CONSTRUCTS, CONSTRUCT_OF, FEATURES  # noqa: E402
from gaze_dwi.config import CONTRAST_NAMES, RESULTS, SEEDS  # noqa: E402
from gaze_dwi.dataset import contrast_frame, load_features  # noqa: E402
from gaze_dwi.models import lightgbm_loso  # noqa: E402


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    features = load_features()
    print(f"{len(features)} windows | {features['subject'].nunique()} subjects "
          f"| {len(FEATURES)} features")

    aucs, attribution = {}, {}
    for contrast in CONTRAST_NAMES:
        started = time.perf_counter()
        frame = contrast_frame(features, contrast)
        result = lightgbm_loso.run_seeds(frame, FEATURES, SEEDS)
        aucs[contrast] = result["auc"]
        attribution[contrast] = result["feature_share"]
        print(f"{contrast}: mean per-subject AUC {result['auc'].mean():.3f} "
              f"over {len(SEEDS)} seeds [{time.perf_counter() - started:.0f}s]")

    # Rounded before anything is tested. A subject's AUC is a ratio of small
    # integers over their own two dozen windows, so the two model families
    # genuinely tie on some subjects. Left unrounded, those ties survive as
    # differences of order 1e-16, and the signed-rank test would treat numerical
    # dust as evidence instead of dropping the tie.
    auc_table = pd.DataFrame(aucs).round(6)
    auc_table.index.name = "subject"
    auc_table.to_csv(RESULTS / "lightgbm_auc_per_subject.csv")

    # --- attribution, per feature and summed per construct -------------------
    feature_shares = pd.DataFrame(attribution)[CONTRAST_NAMES]
    weights = np.array([max(0.0, 2 * auc_table[c].mean() - 1) for c in CONTRAST_NAMES])
    feature_shares["combined"] = (
        (feature_shares[CONTRAST_NAMES].to_numpy() * weights).sum(axis=1) / weights.sum()
    )
    feature_shares.index.name = "feature"
    feature_shares.insert(0, "construct", [CONSTRUCT_OF[f] for f in feature_shares.index])
    feature_shares.round(6).to_csv(RESULTS / "shap_importance_features.csv")

    rows = []
    for name, members in CONSTRUCTS.items():
        block = feature_shares.loc[members]
        rows.append({"construct": name, "n_features": len(members),
                     **{c: float(block[c].sum()) for c in CONTRAST_NAMES},
                     "combined": float(block["combined"].sum())})
    constructs = (pd.DataFrame(rows).set_index("construct")
                  .sort_values("combined", ascending=False))
    constructs.insert(1, "rank", np.arange(1, len(constructs) + 1))
    constructs.round(6).to_csv(RESULTS / "shap_importance_constructs.csv")

    print("\nleading constructs:")
    print(constructs[["n_features", "combined"]].head(5).round(2).to_string())

    # --- do the three contrasts rank the constructs alike? -------------------
    agreement = pd.DataFrame(index=CONTRAST_NAMES, columns=CONTRAST_NAMES, dtype=float)
    for a in CONTRAST_NAMES:
        for b in CONTRAST_NAMES:
            agreement.loc[a, b] = spearmanr(constructs[a], constructs[b]).statistic
    agreement.round(6).to_csv(RESULTS / "contrast_agreement.csv")

    # --- against the cached ROCKET baseline ----------------------------------
    ledger_path = RESULTS / "rocket_auc_ledger.csv"
    if not ledger_path.exists():
        print("\nno ROCKET ledger found; skipping the model comparison")
        return

    rocket = (pd.read_csv(ledger_path)
              .groupby(["contrast", "subject"])["per_subject_auc"].mean()
              .unstack("contrast"))
    rows = []
    for contrast in CONTRAST_NAMES:
        a = rocket[contrast]
        b = auc_table[contrast]
        shared = a.index.intersection(b.index)
        a, b = a.loc[shared], b.loc[shared]
        rows.append({"contrast": contrast,
                     "rocket_mean": a.mean(), "rocket_sd": a.std(), "rocket_worst": a.min(),
                     "lightgbm_mean": b.mean(), "lightgbm_sd": b.std(), "lightgbm_worst": b.min(),
                     "difference": (a - b).mean(),
                     "wilcoxon_p": wilcoxon(a, b).pvalue,
                     "n_subjects": len(shared)})
    comparison = pd.DataFrame(rows).set_index("contrast")
    comparison.round(6).to_csv(RESULTS / "model_comparison.csv")

    print("\nROCKET versus LightGBM:")
    print(comparison[["rocket_mean", "lightgbm_mean", "difference",
                      "wilcoxon_p"]].round(3).to_string())


if __name__ == "__main__":
    main()
