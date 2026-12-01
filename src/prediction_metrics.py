"""Shared keys, groups, and metrics for household-hour prediction audits."""

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


PREDICTION_COLUMNS = ("household_id", "timestamp", "actual_kwh", "predicted_kwh", "model", "fold")
GROUPS = {
    "hour": tuple(f"{hour:02d}:00" for hour in range(24)),
    "season": ("Winter", "Spring", "Summer", "Autumn"),
    "consumption": ("0", "(0, 0.25)", "[0.25, 0.5)", "[0.5, 1)", "[1, 2)", "[2, 5)", "≥5"),
}
CONSUMPTION_EDGES = (0.25, 0.5, 1, 2, 5)
SCORE_TOLERANCE = 1e-5
TARGET_TOLERANCE = 6e-6


def row_slots(frame, start, end, households):
    """Index a household-hour in a dense array for one validation window."""
    household_codes = households.get_indexer(frame.household_id)
    timestamps = frame.timestamp
    if ((household_codes < 0).any() or not timestamps.between(start, end, inclusive="left").all()
            or not timestamps.eq(timestamps.dt.floor("h")).all()):
        raise ValueError(f"Invalid household or timestamp in window starting {start}")
    hours = timestamps.to_numpy(dtype="datetime64[h]").astype(np.int64)
    start_hour = start.to_datetime64().astype("datetime64[h]").astype(np.int64)
    window_hours = int((end - start) // pd.Timedelta(hours=1))
    return household_codes, household_codes * window_hours + hours - start_hour


def load_validation_targets(features, folds, households):
    selections = {number: (ds.field("timestamp") >= start) & (ds.field("timestamp") < end)
                  for number, (start, end) in folds.items()}
    dataset = ds.dataset(features, format="parquet")
    eligible = ds.field("history_complete") & ds.field("household_id").isin(households.tolist())
    targets = {}
    for number, (start, end) in folds.items():
        window_hours = int((end - start) // pd.Timedelta(hours=1))
        values = np.full(len(households) * window_hours, np.nan)
        scanner = dataset.scanner(
            columns=["household_id", "timestamp", "target_kwh"],
            filter=eligible & selections[number], batch_size=250_000,
        )
        for batch in scanner.to_batches():
            frame = batch.to_pandas()
            _, slots = row_slots(frame, start, end, households)
            if np.isfinite(values[slots]).any() or pd.Index(slots).has_duplicates:
                raise ValueError(f"Duplicate feature household-hour in fold {number}")
            values[slots] = frame.target_kwh.to_numpy()
        targets[number] = values
    return targets


def error_totals(errors):
    return np.array([len(errors), errors.sum(), np.abs(errors).sum(), errors @ errors])


def grouped_totals(errors, codes, group_count):
    weights = (None, errors, np.abs(errors), np.square(errors))
    return np.column_stack([np.bincount(codes, weights=w, minlength=group_count) for w in weights])


def metrics(totals):
    rows, signed, absolute, squared = totals
    return {
        "rows": int(rows),
        "mae_kwh": absolute / rows if rows else np.nan,
        "rmse_kwh": np.sqrt(squared / rows) if rows else np.nan,
        "mean_residual_kwh": signed / rows if rows else np.nan,
    }
