import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ridge_benchmark import ALPHA, FEATURE_SETS, PREDICTORS, solve_ridge


class StreamingRidgeTest(unittest.TestCase):
    def test_sufficient_statistics_match_explicit_one_hot_fit(self):
        rng = np.random.default_rng(4347)
        household_codes = np.repeat(np.arange(4), [17, 32, 24, 10])
        indicators = np.eye(4)[household_codes]
        predictors = rng.normal(size=(len(indicators), len(PREDICTORS)))
        predictors[:, 2] = 1
        target = predictors @ np.arange(len(PREDICTORS)) + household_codes + rng.normal(size=len(indicators))
        rows = np.column_stack((np.ones(len(indicators)), predictors, target))
        gram = rows.T @ rows
        household_sums = indicators.T @ rows

        for name, columns in FEATURE_SETS.items():
            with self.subTest(name=name):
                indices = [PREDICTORS.index(column) for column in columns]
                scaled = StandardScaler().fit_transform(predictors[:, indices])
                design = np.column_stack((scaled, indicators))
                expected = Ridge(alpha=ALPHA).fit(design, target).predict(design)
                coefficients, intercepts = solve_ridge(gram, household_sums, columns)
                actual = predictors @ coefficients + intercepts[household_codes]
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)


if __name__ == "__main__":
    unittest.main()
