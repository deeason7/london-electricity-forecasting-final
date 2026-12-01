import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import HISTORY_COLUMNS, build_household_features


class HourlyFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "household_id": "A",
            "timestamp": pd.date_range("2013-01-01", periods=220, freq="h"),
            "target_kwh": np.arange(220, dtype=float),
        })

    def test_exact_lags_and_past_mean(self):
        result = build_household_features(self.frame)
        self.assertEqual(result.loc[200, "lag_1h"], 199)
        self.assertEqual(result.loc[200, "lag_24h"], 176)
        self.assertEqual(result.loc[200, "lag_168h"], 32)
        self.assertEqual(result.loc[200, "rolling_mean_24h"], 187.5)
        self.assertFalse(result.loc[167, "history_complete"])
        self.assertTrue(result.loc[168, "history_complete"])

    def test_gap_is_not_treated_as_previous_hour(self):
        result = build_household_features(self.frame.drop(index=180)).set_index("timestamp")
        self.assertEqual(len(result), 219)
        self.assertNotIn(self.frame.loc[180, "timestamp"], result.index)
        after_gap = result.loc[self.frame.loc[181, "timestamp"]]
        self.assertTrue(pd.isna(after_gap.lag_1h))
        self.assertEqual(after_gap.lag_24h, 157)
        self.assertTrue(pd.isna(after_gap.rolling_mean_24h))
        self.assertTrue(pd.isna(result.loc[self.frame.loc[204, "timestamp"], "lag_24h"]))

    def test_current_and_future_targets_do_not_change_predictors(self):
        original = build_household_features(self.frame)
        changed = self.frame.copy()
        changed.loc[190:, "target_kwh"] = 999
        updated = build_household_features(changed)
        pd.testing.assert_frame_equal(
            original.loc[:190, HISTORY_COLUMNS], updated.loc[:190, HISTORY_COLUMNS]
        )

    def test_zero_is_a_valid_reading(self):
        result = build_household_features(self.frame)
        self.assertEqual(result.loc[1, "lag_1h"], 0)

    def test_unsorted_rows_keep_identity_and_alignment(self):
        expected = build_household_features(self.frame)
        actual = build_household_features(self.frame.sample(frac=1, random_state=7))
        pd.testing.assert_frame_equal(actual, expected)
        self.assertTrue(actual.household_id.eq("A").all())

    def test_reject_mixed_households_duplicates_and_off_hour_times(self):
        mixed = self.frame.copy()
        mixed.loc[3, "household_id"] = "B"
        off_hour = self.frame.copy()
        off_hour.loc[3, "timestamp"] += pd.Timedelta(minutes=30)
        for invalid in (mixed, pd.concat([self.frame, self.frame.iloc[:1]]), off_hour):
            with self.subTest():
                with self.assertRaises(ValueError):
                    build_household_features(invalid)

    def test_reject_invalid_readings(self):
        for value in (np.nan, np.inf, -1):
            invalid = self.frame.copy()
            invalid.loc[3, "target_kwh"] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_household_features(invalid)


if __name__ == "__main__":
    unittest.main()
