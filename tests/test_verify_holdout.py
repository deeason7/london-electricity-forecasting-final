import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verify_holdout import verify


class HoldoutExportTest(unittest.TestCase):
    def test_original_and_corrected_exports_score_the_same_eligible_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            features = root / "features"
            features.mkdir()

            timestamps = pd.to_datetime(["2013-01-01 00:00", "2013-01-08 01:00", "2013-01-08 01:00"])
            data = pd.DataFrame({
                "household_id": ["A", "A", "B"],
                "timestamp": timestamps,
                "history_complete": True,
                "target_kwh": [1.0, 2.0, 4.0],
                "lag_1h": [1.0, 1.0, 1.0],
            })
            data.to_parquet(features / "part-000.parquet", index=False)
            (root / "fold_eligibility.csv").write_text(
                "fold,role,start_inclusive,end_exclusive,known_rows,known_households,unseen_rows\n"
                "final,train,2013-01-01 00:00,2013-01-01 01:00,1,1,0\n"
                "final,holdout,2013-01-08 01:00,2013-01-08 02:00,1,1,1\n"
            )
            predictions = root / "predictions.parquet"
            summary = root / "summary.json"
            export = data.loc[[1], ["household_id", "timestamp", "target_kwh"]].rename(
                columns={"target_kwh": "actual_kwh"}
            ).assign(predicted_kwh=2.25)
            scores = {"mae_kwh": 0.25, "rmse_kwh": 0.25, "excluded_rows": 1}
            original = {"model": "rf_full", "known_household_filter": True, "train_rows": 1, "test_rows": 1}
            corrected = {"train_households": 1, "holdout_rows": 1}
            for metadata in [original, corrected]:
                with self.subTest(metadata=metadata):
                    is_corrected = metadata is corrected
                    selected = export if is_corrected else export.assign(model="rf_full")
                    selected.to_parquet(predictions, index=False)
                    summary.write_text(json.dumps(scores | metadata))
                    result = verify(features, root, predictions, summary, corrected=is_corrected)
                    self.assertEqual((result["rows"], result["test_households"], result["excluded_rows"]), (1, 1, 1))
                    self.assertEqual((result["mae_kwh"], result["rmse_kwh"]), (0.25, 0.25))

            export.assign(actual_kwh=2.1).to_parquet(predictions, index=False)
            with self.assertRaisesRegex(ValueError, "disagrees with prepared features"):
                verify(features, root, predictions, summary, corrected=True)


if __name__ == "__main__":
    unittest.main()
