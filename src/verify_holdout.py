"""Verify saved holdout predictions against the exact known-household cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from holdout_baseline import BATCH_SIZE, EVIDENCE, FEATURES, ROOT, audit_cohort, write_result

from prediction_metrics import SCORE_TOLERANCE, TARGET_TOLERANCE, error_totals, metrics, row_slots
from prepare import file_sha256

PREDICTIONS = ROOT / "outputs/models/test_predictions.parquet"
SUMMARY = ROOT / "reports/radha_final_results/final_test_summary.json"
COLUMNS = ["household_id", "timestamp", "actual_kwh", "predicted_kwh"]


def verify(features, evidence, predictions, summary, corrected=False):
    if not predictions.is_file():
        raise FileNotFoundError(f"Saved holdout predictions are required: {predictions}")
    dataset = ds.dataset(predictions, format="parquet")
    columns = COLUMNS if corrected else ["model", *COLUMNS]
    missing_columns = set(columns) - set(dataset.schema.names)
    if missing_columns:
        raise ValueError(f"Missing holdout export columns: {', '.join(sorted(missing_columns))}")
    timestamp_type = dataset.schema.field("timestamp").type
    if not pa.types.is_timestamp(timestamp_type) or timestamp_type.tz is not None:
        raise ValueError("Holdout export timestamps must preserve the timezone-naive source clock")

    saved = json.loads(summary.read_text())
    if corrected:
        model = "rf_chronological_sampled"
        reported_rows = saved["holdout_rows"]
    else:
        model = saved["model"]
        if not isinstance(model, str) or not model or saved["known_household_filter"] is not True:
            raise ValueError("Saved summary must identify a model and use the known-household filter")
        reported_rows = saved["test_rows"]
    reported_mae, reported_rmse = float(saved["mae_kwh"]), float(saved["rmse_kwh"])
    if not np.isfinite([reported_mae, reported_rmse]).all() or not 0 <= reported_mae <= reported_rmse:
        raise ValueError("Invalid reported holdout MAE or RMSE")
    if dataset.count_rows() != reported_rows:
        raise ValueError("Holdout export row count disagrees with the saved summary")
    cohort = audit_cohort(features, evidence, retain_targets=True)
    baseline = cohort.baseline
    if (reported_rows, saved["excluded_rows"]) != (baseline["rows"], baseline["excluded_rows"]):
        raise ValueError("Holdout summary row counts disagree with independently derived cohorts")
    training_count = "train_households" if corrected else "train_rows"
    if saved[training_count] != baseline[training_count]:
        raise ValueError("Holdout summary training cohort disagrees with the prepared features")

    seen = np.zeros(len(cohort.targets), dtype=bool)
    totals = np.zeros(4)
    for batch in dataset.scanner(columns=columns, batch_size=BATCH_SIZE).to_batches():
        frame = batch.to_pandas()
        if not corrected and not frame.model.fillna("").eq(model).all():
            raise ValueError("Unexpected or missing model label in holdout predictions")
        _, slots = row_slots(frame, cohort.start, cohort.end, cohort.training_households)
        if seen[slots].any() or pd.Index(slots).has_duplicates:
            raise ValueError("Duplicate prediction household-hour in holdout export")
        actual = frame.actual_kwh.to_numpy(dtype=np.float64)
        predicted = frame.predicted_kwh.to_numpy(dtype=np.float64)
        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            raise ValueError("Missing or nonfinite prediction or actual in holdout export")
        reference = cohort.targets[slots]
        if not np.allclose(actual, reference, atol=TARGET_TOLERANCE, rtol=0):
            raise ValueError("Holdout export actual or household-hour disagrees with prepared features")
        seen[slots] = True
        totals += error_totals(predicted - reference)

    result = metrics(totals)
    if result["rows"] != baseline["rows"]:
        raise ValueError("Incomplete coverage of eligible holdout household-hours")
    mae_delta = result["mae_kwh"] - reported_mae
    rmse_delta = result["rmse_kwh"] - reported_rmse
    if max(abs(mae_delta), abs(rmse_delta)) > SCORE_TOLERANCE:
        raise ValueError("Recomputed holdout MAE or RMSE disagrees with the saved summary")
    return {
        "model": model,
        "eligible_train_rows": baseline["train_rows"],
        "train_households": baseline["train_households"],
        "prediction_export": predictions.name,
        "prediction_sha256": file_sha256(predictions),
        "test_households": baseline["test_households"],
        "excluded_rows": baseline["excluded_rows"],
        "holdout_start_inclusive": baseline["holdout_start_inclusive"],
        "holdout_end_exclusive": baseline["holdout_end_exclusive"],
        "target_tolerance_kwh": TARGET_TOLERANCE,
        "score_tolerance_kwh": SCORE_TOLERANCE,
        "reported_mae_kwh": reported_mae,
        "reported_rmse_kwh": reported_rmse,
        "mae_delta_kwh": mae_delta,
        "rmse_delta_kwh": rmse_delta,
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--corrected", action="store_true",
                        help="Read the supplementary forest export and summary schema")
    parser.add_argument("--output", type=Path, help="Write an optional JSON audit result")
    args = parser.parse_args()
    result = verify(args.features, args.evidence, args.predictions, args.summary, args.corrected)
    write_result(result, args.output)


if __name__ == "__main__":
    main()
