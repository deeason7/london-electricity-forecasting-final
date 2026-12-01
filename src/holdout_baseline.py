"""Independently score previous-hour persistence on the known-household holdout."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from prediction_metrics import error_totals, metrics, row_slots

ROOT = Path(__file__).resolve().parents[1]

FEATURES = ROOT / "data/processed/features"
EVIDENCE = ROOT / "reports/final_evidence"
BATCH_SIZE = 250_000


@dataclass
class HoldoutCohort:
    start: pd.Timestamp
    end: pd.Timestamp
    training_households: pd.Index
    baseline: dict
    targets: np.ndarray | None


def checked_window(start, end):
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if (pd.isna(start) or pd.isna(end) or start.tz is not None or end.tz is not None
            or start != start.floor("h") or end != end.floor("h") or start >= end):
        raise ValueError("Expected a nonempty half-open window of timezone-naive hours")
    return start, end


def window_filter(start, end):
    timestamp = ds.field("timestamp")
    return ds.field("history_complete") & (timestamp >= start) & (timestamp < end)


def audit_cohort(features, evidence, retain_targets=False):
    """Recreate the final train and holdout cohorts from the feature shards."""
    windows = pd.read_csv(evidence / "fold_eligibility.csv", dtype={"fold": str})
    final = windows.loc[windows.fold.eq("final")].set_index("role")
    train, holdout = final.loc["train"], final.loc["holdout"]
    train_start, train_end = checked_window(train.start_inclusive, train.end_exclusive)
    start, end = checked_window(holdout.start_inclusive, holdout.end_exclusive)
    if train_end > start:
        raise ValueError("Final training and holdout windows overlap")

    dataset = ds.dataset(features, format="parquet")
    train_households = set()
    train_rows = 0
    scanner = dataset.scanner(
        columns=["household_id"], filter=window_filter(train_start, train_end),
        batch_size=BATCH_SIZE,
    )
    for batch in scanner.to_batches():
        train_rows += batch.num_rows
        train_households.update(batch.column("household_id").unique().to_pylist())
    if not train_rows or None in train_households or (train_rows, len(train_households)) != (
        train.known_rows, train.known_households
    ):
        raise ValueError("Final training cohort disagrees with the eligibility table")
    households = pd.Index(sorted(train_households))

    hours = int((end - start) // pd.Timedelta(hours=1))
    seen = np.zeros(len(households) * hours, dtype=bool)
    targets = np.full(len(seen), np.nan) if retain_targets else None
    totals = np.zeros(4)
    excluded_rows = 0
    scanner = dataset.scanner(
        columns=["household_id", "timestamp", "target_kwh", "lag_1h"],
        filter=window_filter(start, end), batch_size=BATCH_SIZE,
    )
    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        if frame.household_id.isna().any():
            raise ValueError("Missing holdout household ID in feature shards")
        known = frame.household_id.isin(households)
        excluded_rows += int((~known).sum())
        frame = frame.loc[known]
        _, slots = row_slots(frame, start, end, households)
        if seen[slots].any() or pd.Index(slots).has_duplicates:
            raise ValueError("Duplicate eligible holdout household-hour in feature shards")
        actual = frame.target_kwh.to_numpy(dtype=np.float64)
        lag = frame.lag_1h.to_numpy(dtype=np.float64)
        if not np.isfinite(actual).all() or not np.isfinite(lag).all():
            raise ValueError("Missing or nonfinite holdout target or previous-hour value")
        seen[slots] = True
        if targets is not None:
            targets[slots] = actual
        totals += error_totals(lag - actual)

    scored_households = int(seen.reshape(len(households), hours).any(axis=1).sum())
    result = metrics(totals)
    if (result["rows"], scored_households, excluded_rows) != (
        holdout.known_rows, holdout.known_households, holdout.unseen_rows
    ) or not result["rows"]:
        raise ValueError("Known and excluded holdout cohorts disagree with the eligibility table")

    baseline = {
        "model": "previous_hour",
        "method": "Compare lag_1h to target_kwh in prepared features. Determine known households from the final training window.",
        "train_start_inclusive": train_start.isoformat(),
        "train_end_exclusive": train_end.isoformat(),
        "holdout_start_inclusive": start.isoformat(),
        "holdout_end_exclusive": end.isoformat(),
        "train_rows": train_rows,
        "train_households": len(households),
        "test_households": scored_households,
        "excluded_rows": excluded_rows,
        **result,
    }
    return HoldoutCohort(start, end, households, baseline, targets)


def write_result(result, output):
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized)
    print(serialized, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, help="Write an optional JSON proof file")
    args = parser.parse_args()
    cohort = audit_cohort(args.features, args.evidence)
    write_result(cohort.baseline, args.output)


if __name__ == "__main__":
    main()
