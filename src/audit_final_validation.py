"""Reconcile validation predictions against full-population feature rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from prediction_metrics import (
    CONSUMPTION_EDGES,
    GROUPS,
    PREDICTION_COLUMNS,
    SCORE_TOLERANCE,
    TARGET_TOLERANCE,
    error_totals,
    grouped_totals,
    load_validation_targets,
    metrics,
    row_slots,
)
from final_data_review import ROOT


def audit_fold(dataset, features, scores, window, train, counts):
    fold = int(window.fold)
    start = pd.Timestamp(window.start_inclusive)
    end = pd.Timestamp(window.end_exclusive)
    households = pd.Index(train.loc[train.complete_rows.gt(0), "household_id"])
    targets = load_validation_targets(features, {fold: (start, end)}, households)[fold]
    expected = int(np.isfinite(targets).sum())
    if expected != int(window.known_rows) or not scores.validation_rows.eq(expected).all():
        raise ValueError(f"Known-household row count disagrees with the full-population audit for fold {fold}")
    if not scores.train_rows.between(1, int(counts.complete_rows)).all():
        raise ValueError(f"Reported training count exceeds the eligible pool or is missing in fold {fold}")

    model_names = scores.index.tolist()
    seen = {model: np.zeros(len(targets), dtype=bool) for model in model_names}
    totals = {model: np.zeros(4) for model in model_names}
    labels = {**GROUPS, "household": tuple(households)}
    groups = {(model, dimension): np.zeros((len(values), 4))
              for model in model_names for dimension, values in labels.items()}
    scanner = dataset.scanner(
        columns=list(PREDICTION_COLUMNS), filter=ds.field("fold") == fold, batch_size=250_000
    )
    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        if not frame.model.isin(model_names).all():
            raise ValueError(f"Unknown prediction model in fold {fold}")
        if not np.isfinite(frame[["actual_kwh", "predicted_kwh"]].to_numpy(dtype=float)).all():
            raise ValueError(f"Missing or nonfinite prediction or actual in fold {fold}")
        for model, part in frame.groupby("model", sort=False):
            household_codes, slots = row_slots(part, start, end, households)
            if pd.Index(slots).has_duplicates or seen[model][slots].any():
                raise ValueError(f"Duplicate prediction household-hour for {model}, fold {fold}")
            seen[model][slots] = True
            actual = targets[slots]
            if not np.allclose(part.actual_kwh, actual, atol=TARGET_TOLERANCE, rtol=0):
                raise ValueError(f"Actuals or row eligibility disagree for {model}, fold {fold}")

            residuals = part.predicted_kwh.to_numpy(dtype=float) - actual
            totals[model] += error_totals(residuals)
            times = part.timestamp.dt
            codes = {
                "hour": times.hour.to_numpy(),
                "season": times.month.to_numpy() % 12 // 3,
                "consumption": np.searchsorted(CONSUMPTION_EDGES, actual, side="right") + (actual > 0),
                "household": household_codes,
            }
            for dimension, codes_for_group in codes.items():
                groups[model, dimension] += grouped_totals(
                    residuals, codes_for_group, len(labels[dimension])
                )

    audited = []
    for model, total in totals.items():
        result = metrics(total)
        if result["rows"] != expected:
            raise ValueError(f"Incomplete prediction coverage for {model}, fold {fold}")
        saved = scores.loc[model]
        mae_delta = result["mae_kwh"] - saved.mae_kwh
        rmse_delta = result["rmse_kwh"] - saved.rmse_kwh
        if max(abs(mae_delta), abs(rmse_delta)) > SCORE_TOLERANCE:
            raise ValueError(f"Scores disagree with predictions for {model}, fold {fold}")
        audited.append({"model": model, "fold": fold, "train_rows_reported": int(saved.train_rows),
                        **result, "mae_delta_kwh": mae_delta, "rmse_delta_kwh": rmse_delta})
    grouped = [
        {"model": model, "fold": fold, "dimension": dimension, "group": label, **metrics(total)}
        for (model, dimension), values in groups.items()
        for label, total in zip(labels[dimension], values, strict=True) if total[0]
    ]
    return audited, grouped


def audit(features, evidence, results, predictions, output):
    windows = pd.read_csv(evidence / "fold_eligibility.csv", dtype={"fold": str})
    counts = pd.read_csv(evidence / "household_fold_counts.csv", dtype={"fold": str})
    validation = windows.loc[windows.role.eq("validation")]
    scores = pd.read_csv(results)
    required = ["model", "fold", "train_rows", "validation_rows", "mae_kwh", "rmse_kwh"]
    if any(column not in scores for column in required) or scores.empty:
        raise ValueError("Result file must contain the six documented columns and at least one model")
    if scores[required].isna().any().any() or scores.duplicated(["model", "fold"]).any():
        raise ValueError("Results contain missing values or repeated model-fold keys")
    row_counts = scores[["train_rows", "validation_rows"]]
    if not (np.isfinite(row_counts) & row_counts.gt(0) & row_counts.mod(1).eq(0)).all().all():
        raise ValueError("Training and validation row counts must be positive integers")
    first_fold = int(validation.iloc[0].fold)
    model_names = set(scores.loc[scores.fold.eq(first_fold), "model"])
    expected = {(model, int(fold)) for model in model_names for fold in validation.fold}
    if set(scores[["model", "fold"]].itertuples(index=False, name=None)) != expected:
        raise ValueError("Results must report the same model names across all audited validation folds")
    if (not np.isfinite(scores[["mae_kwh", "rmse_kwh"]]).all().all()
            or scores.mae_kwh.lt(0).any() or scores.rmse_kwh.lt(scores.mae_kwh).any()):
        raise ValueError("Results contain invalid error metrics")

    dataset = ds.dataset(predictions, format="parquet", partitioning="hive")
    expected_predictions = int(scores.validation_rows.sum())
    if dataset.count_rows() != expected_predictions:
        raise ValueError("Validation prediction total disagrees with the result table")
    score_audit, grouped_errors = [], []
    for window in validation.itertuples(index=False):
        window_scores = scores.loc[scores.fold.eq(int(window.fold))].set_index("model")
        train = counts.loc[counts.fold.eq(window.fold) & counts.role.eq("train")]
        training_window = windows.loc[windows.fold.eq(window.fold) & windows.role.eq("train")].iloc[0]
        rows, groups = audit_fold(dataset, features, window_scores, window, train, training_window)
        score_audit.extend(rows)
        grouped_errors.extend(groups)
        print(f"Verified fold {window.fold} for {len(window_scores)} models", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(score_audit).to_csv(output / "validation_score_audit.csv", index=False)
    pd.DataFrame(grouped_errors).to_csv(output / "validation_grouped_errors.csv", index=False)
    summary = {"model_fold_checks": len(score_audit), "prediction_rows_checked": expected_predictions,
               "score_tolerance_kwh": SCORE_TOLERANCE, "residual_definition": "prediction minus target"}
    (output / "validation_audit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="Parquet file or dataset")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/features")
    parser.add_argument("--evidence", type=Path, default=ROOT / "reports/final_evidence")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.features, args.evidence, args.results, args.predictions, args.output)
