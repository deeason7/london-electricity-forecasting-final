import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare import clean_household, iter_households


class PreparationTest(unittest.TestCase):
    def test_identical_duplicates_and_conflicts_are_accounted_for(self):
        data = pd.DataFrame({
            "household_id": ["A"] * 6,
            "timestamp": pd.to_datetime(["2013-01-01 00:00", "2013-01-01 00:00",
                                         "2013-01-01 01:00", "2013-01-01 01:00",
                                         "2013-01-01 02:00", "2013-01-01 03:00"]),
            "target_kwh": [1., 1., 2., 3., np.nan, 4.],
        })
        cleaned, audit = clean_household(data)
        self.assertEqual(cleaned.target_kwh.tolist(), [1., 4.])
        self.assertEqual(audit["identical_duplicates_removed"], 1)
        self.assertEqual(audit["conflicting_duplicate_hours"], 1)
        self.assertEqual(audit["conflicting_rows_removed"], 2)
        self.assertEqual(audit["invalid_rows_removed"], 1)
        self.assertEqual(audit["missing_internal_hours"], 2)
        self.assertEqual(audit["longest_gap_hours"], 2)

    def test_household_crossing_row_groups_is_yielded_once(self):
        data = pd.DataFrame({
            "id": ["A"] * 7 + ["B"] * 5,
            "datetime": list(pd.date_range("2013-01-01", periods=7, freq="h"))
                        + list(pd.date_range("2013-01-01", periods=5, freq="h")),
            "target": np.arange(12, dtype=float), "category": "60m",
        })
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.parquet"
            data.to_parquet(path, index=False, row_group_size=3)
            result = list(iter_households(path))
        self.assertEqual([len(frame) for frame in result], [7, 5])
        self.assertEqual([frame.household_id.iloc[0] for frame in result], ["A", "B"])

    def test_household_reappearing_later_is_combined(self):
        data = pd.DataFrame({
            "id": ["A", "B", "C", "A"],
            "datetime": pd.date_range("2013-01-01", periods=4, freq="h"),
            "target": [1., 2., 3., 4.], "category": "60m",
        })
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.parquet"
            data.to_parquet(path, index=False, row_group_size=1)
            result = list(iter_households(path))
        self.assertEqual([len(frame) for frame in result], [2, 1, 1])
        self.assertEqual(result[0].target_kwh.tolist(), [1., 4.])


if __name__ == "__main__":
    unittest.main()
