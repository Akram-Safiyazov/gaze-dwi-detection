"""Test each feature on its own, sober drive against the first dosed drive.

A check on the importance ranking that does not involve a model. If a construct
matters only because of how one classifier splits credit among correlated
inputs, it should not survive a test that looks at each feature alone.

Each subject contributes one mean per drive, so the test has eighteen paired
observations. Testing the windows directly would be pseudoreplication: they
overlap by half their length and two dozen come from each person, which would
inflate the sample almost fiftyfold without adding any independent information.

    python scripts/05_univariate_tests.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaze_dwi import catalog  # noqa: E402
from gaze_dwi.config import RESULTS  # noqa: E402
from gaze_dwi.dataset import load_features  # noqa: E402
from gaze_dwi.stats import benjamini_hochberg, cohens_dz  # noqa: E402

ALPHA = 0.05

# A handful of features condition on a region that some subjects never fixate,
# leaving too few pairs to test. Those are reported as untested rather than as
# null results, and are excluded from the multiple-testing correction, which is
# the honest denominator.
MIN_PAIRS = 6


def main() -> None:
    features = load_features()
    pair = features[features["drive"].isin([1, 2])]

    means = pair.groupby(["subject", "drive"])[catalog.FEATURES].mean()
    sober = means.xs(1, level="drive")
    dosed = means.xs(2, level="drive")
    shared = sober.index.intersection(dosed.index)
    sober, dosed = sober.loc[shared], dosed.loc[shared]
    print(f"{len(shared)} paired subjects | {len(catalog.FEATURES)} features")

    rows = []
    for feature in catalog.FEATURES:
        # Positive means the feature is higher under alcohol.
        differences = (dosed[feature] - sober[feature]).dropna()
        n = len(differences)
        if n < MIN_PAIRS or (differences == 0).all():
            rows.append({"feature": feature, "n_pairs": n, "dz": np.nan,
                         "median_diff": np.nan, "p": np.nan})
            continue
        rows.append({"feature": feature, "n_pairs": n,
                     "dz": cohens_dz(differences.to_numpy()),
                     "median_diff": float(differences.median()),
                     "p": float(wilcoxon(differences, zero_method="wilcox",
                                         correction=False).pvalue)})

    tests = pd.DataFrame(rows)
    tested = tests["p"].notna()
    reject, adjusted, cutoff = benjamini_hochberg(tests.loc[tested, "p"].to_numpy(), ALPHA)

    tests["q_bh"] = np.nan
    tests["significant"] = False
    tests.loc[tested, "q_bh"] = adjusted
    tests.loc[tested, "significant"] = reject
    tests["neglog10p"] = -np.log10(tests["p"])
    tests["construct"] = [catalog.CONSTRUCT_OF[f] for f in tests["feature"]]
    tests["name"] = [catalog.label(f) for f in tests["feature"]]

    tests = tests[["feature", "name", "construct", "n_pairs", "dz", "median_diff",
                   "p", "q_bh", "significant", "neglog10p"]]
    tests = tests.sort_values("p").reset_index(drop=True)
    tests.round(6).to_csv(RESULTS / "univariate_d1d2.csv", index=False)

    n_significant = int(tests["significant"].sum())
    higher = int((tests["significant"] & (tests["dz"] > 0)).sum())
    print(f"\n{n_significant} of {int(tested.sum())} tested features clear "
          f"a {ALPHA:.0%} false-discovery rate (p < {cutoff:.4f})")
    print(f"  {higher} higher under alcohol, {n_significant - higher} higher when sober")
    print("\nstrongest:")
    print(tests.head(6)[["name", "dz", "p", "q_bh"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
