import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from corrected_forest import CALENDAR, HISTORY, load_samples


class ForestEncodingTest(unittest.TestCase):
    def make_shard(self, path, fit_targets, evaluation_target):
        timestamps = pd.date_range("2013-01-01", periods=5, freq="h")
        data = pd.DataFrame({
            "household_id": "A",
            "timestamp": timestamps,
            "history_complete": True,
            "target_kwh": [2.0, 4.0, *fit_targets, evaluation_target],
            **{name: 1.0 for name in CALENDAR + HISTORY},
        })
        second = data.iloc[[0]].assign(household_id="B", target_kwh=8.0)
        first_table = pa.Table.from_pandas(data, preserve_index=False)
        with pq.ParquetWriter(path, first_table.schema) as writer:
            writer.write_table(first_table)
            writer.write_table(pa.Table.from_pandas(second, preserve_index=False))

    def test_fit_and_evaluation_targets_do_not_change_household_encoding(self):
        window = SimpleNamespace(start_inclusive="2013-01-01", end_exclusive="2013-01-01 04:00",
                                 known_rows=5, known_households=2)
        with tempfile.TemporaryDirectory() as folder:
            features = Path(folder)
            shard = features / "part-000.parquet"
            self.make_shard(shard, [6.0, 7.0], 100.0)
            first = load_samples(features, {"fold": window}, 8)["fold"]
            self.make_shard(shard, [60.0, 70.0], 900.0)
            changed = load_samples(features, {"fold": window}, 8)["fold"]

        self.assertEqual(first.household_means, {"A": 3.0, "B": 0.0})
        self.assertEqual(changed.household_means, first.household_means)
        self.assertEqual(first.calibration_rows, 2)
        np.testing.assert_array_equal(first.matrix, changed.matrix)
        np.testing.assert_array_equal(first.targets, [6.0, 7.0, 8.0])
        np.testing.assert_array_equal(changed.targets, [60.0, 70.0, 8.0])


if __name__ == "__main__":
    unittest.main()
