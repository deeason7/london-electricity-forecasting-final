"""Summarize the full prepared dataset and audit known-household eligibility."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from features import HISTORY_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
EDA_COLUMNS = ["target_kwh", *HISTORY_COLUMNS, "hour", "month", "is_weekend"]
LAG_LABELS = ("Target", "1h lag", "24h lag", "168h lag", "Past 24h mean")
HISTORY_SETS = {
    "Full history": HISTORY_COLUMNS,
    "Omit lag_168h": [name for name in HISTORY_COLUMNS if name != "lag_168h"],
    "Omit rolling_mean_24h": [name for name in HISTORY_COLUMNS if name != "rolling_mean_24h"],
}


def load_windows(path):
    splits = json.loads(path.read_text())
    start = pd.Timestamp(splits["timeline_start"])
    test_start = pd.Timestamp(splits["test_start"])
    test_end = pd.Timestamp(splits["timeline_end"]) + pd.Timedelta(hours=1)
    gap = pd.Timedelta(days=splits["gap_days"])
    windows = [
        (fold["fold"], role, pd.Timestamp(fold[f"{key}_start"]), pd.Timestamp(fold[f"{key}_end"]))
        for fold in splits["folds"]
        for role, key in (("train", "train"), ("validation", "val"))
    ]
    if any(left < start or right > test_start - gap or left >= right
           for _, _, left, right in windows):
        raise ValueError("Invalid development windows")
    trains, validations = windows[::2], windows[1::2]
    if ([item[0] for item in trains] != [1, 2, 3]
            or [item[3] for item in validations] != [trains[1][3], trains[2][3], test_start - gap]):
        raise ValueError("Expected three expanding folds ending at the pre-test gap")
    for train, validation in zip(trains, validations, strict=True):
        if train[2] != start or validation[2] - train[3] != gap:
            raise ValueError("Unexpected training start or validation gap")
    windows.extend((("final", "train", start, test_start - gap),
                    ("final", "holdout", test_start, test_end)))
    return windows


def audit_counts(household, bounds, prefix, windows):
    clean = np.diff(bounds.reshape(-1, 2), axis=1).ravel()
    complete = np.diff(prefix[bounds].reshape(-1, 2), axis=1).ravel()
    return [
        {"fold": fold, "role": role, "household_id": household, "clean_rows": int(rows),
         "complete_rows": int(eligible), "known_household": bool(eligible if role == "train"
                                                                else complete[index - 1])}
        for index, ((fold, role, _, _), rows, eligible) in enumerate(
            zip(windows, clean, complete, strict=True)
        )
    ]


def summarize_windows(households, windows):
    records = []
    for fold, role, start, end in windows:
        group = households.loc[households.fold.eq(fold) & households.role.eq(role)]
        eligible = group.loc[group.complete_rows.gt(0)]
        unknown = eligible.loc[~eligible.known_household]
        records.append({"fold": fold, "role": role, "start_inclusive": start, "end_exclusive": end,
                        "clean_rows": int(group.clean_rows.sum()),
                        "complete_rows": int(eligible.complete_rows.sum()),
                        "complete_households": len(eligible),
                        "unseen_rows": int(unknown.complete_rows.sum()),
                        "unseen_households": len(unknown),
                        "known_rows": int(eligible.loc[eligible.known_household, "complete_rows"].sum()),
                        "known_households": int(eligible.known_household.sum())})
    return pd.DataFrame(records)


def correlation(cross_products):
    scales = np.sqrt(np.diag(cross_products))
    return cross_products / np.outer(scales, scales)


def review(features, splits, manifest, output):
    windows = load_windows(splits)
    edges = np.array([(start.to_datetime64(), end.to_datetime64())
                      for _, _, start, end in windows], dtype="datetime64[ns]").ravel()
    manifest = json.loads(manifest.read_text())
    paths = sorted(features.glob("part-*.parquet"))
    if [path.name for path in paths] != manifest["feature_files"]:
        raise ValueError("Shard names disagree with the feature manifest")

    calendar = np.zeros((4, 48))
    monthly = np.zeros((2, 12))
    row_counts = dict.fromkeys(HISTORY_SETS, 0)
    missing_counts = dict.fromkeys(HISTORY_COLUMNS, 0)
    full_rows = complete_rows = development_rows = spikes = zeros = lag_one_zeros = 0
    sum_values = sum_squares = spike_kwh = 0.0
    pooled_sum = np.zeros(5)
    pooled_cross = np.zeros((5, 5))
    within_cross = np.zeros((5, 5))
    paired_rows = 0
    household_rows, fold_rows = [], []
    seen = set()
    for path in paths:
        parquet = pq.ParquetFile(path)
        for index in range(parquet.num_row_groups):
            group = parquet.metadata.row_group(index)
            ids = group.column(parquet.schema.names.index("household_id")).statistics
            if ids is None or ids.min != ids.max or ids.null_count != 0 or ids.min in seen:
                raise ValueError(f"Expected one complete household per row group in {path}")
            household = ids.min
            seen.add(household)
            # Window counts use only timestamps and the prepared eligibility flag.
            keys = parquet.read_row_group(index, columns=["timestamp", "history_complete"])
            times = keys["timestamp"].to_numpy()
            complete = keys["history_complete"].to_numpy()
            if np.isnat(times).any() or not (times[1:] > times[:-1]).all():
                raise ValueError(f"Invalid household chronology for {household}")
            bounds = np.searchsorted(times, edges)
            prefix = np.r_[0, np.cumsum(complete, dtype=np.int64)]
            fold_rows.extend(audit_counts(household, bounds, prefix, windows))
            full_rows += len(times)
            complete_rows += int(prefix[-1])
            start, stop = bounds[:2]
            size = stop - start
            record = {"household_id": household, "clean_rows": len(times),
                      "complete_rows": int(prefix[-1]), "first_train_rows": int(size),
                      "first_train_mean_kwh": np.nan, "first_train_spike_rate": np.nan}
            household_rows.append(record)
            if size == 0:
                continue
            # The statistical summaries and all displayed target values use fold 1's
            # training window. Slice within the household's first training boundary.
            table = parquet.read_row_group(index, columns=EDA_COLUMNS).slice(start, size)
            target, *lags = (table[name].to_numpy() for name in EDA_COLUMNS[:5])
            if not (np.isfinite(target) & (target >= 0)).all():
                raise ValueError(f"Invalid prepared target for {household}")
            high = target >= 5
            squared = np.square(target)
            hours = table["hour"].to_numpy().astype(np.int16)
            hours += 24 * table["is_weekend"].to_numpy()
            for accumulator, weights in zip(calendar, (None, target, squared, high), strict=True):
                accumulator += np.bincount(hours, weights=weights, minlength=48)
            months = table["month"].to_numpy() - 1
            monthly[0] += np.bincount(months, minlength=12)
            monthly[1] += np.bincount(months, weights=target, minlength=12)
            development_rows += len(target)
            zeros += np.count_nonzero(target == 0)
            spikes += np.count_nonzero(high)
            spike_kwh += target[high].sum()
            sum_values += target.sum()
            sum_squares += squared.sum()
            record.update(first_train_mean_kwh=target.mean(), first_train_spike_rate=high.mean())

            available = dict(zip(HISTORY_COLUMNS, (np.isfinite(lag) for lag in lags), strict=True))
            for name, columns in HISTORY_SETS.items():
                row_counts[name] += int(np.logical_and.reduce([available[col] for col in columns]).sum())
            for name, present in available.items():
                missing_counts[name] += int((~present).sum())
            in_common = complete[start:stop]
            if not np.array_equal(np.logical_and.reduce(list(available.values())), in_common):
                raise ValueError(f"Complete-history flag mismatch for {household}")
            lag_one_zeros += int(np.count_nonzero(lags[0][in_common] == 0))
            values = np.column_stack([target[in_common], *(lag[in_common] for lag in lags)])
            if len(values):
                paired_rows += len(values)
                pooled_sum += values.sum(axis=0)
                pooled_cross += values.T @ values
                centered = values - values.mean(axis=0)
                within_cross += centered.T @ centered

    if (full_rows != manifest["feature_rows"] or complete_rows != manifest["history_complete_rows"]
            or development_rows == 0 or paired_rows != row_counts["Full history"]):
        raise ValueError("Feature counts disagree with the manifest or common history count")
    household = pd.DataFrame(household_rows)
    by_fold = pd.DataFrame(fold_rows)
    eligibility = summarize_windows(by_fold, windows)
    if development_rows != eligibility.iloc[0].clean_rows:
        raise ValueError("EDA population disagrees with the first training window")
    counts, sums, squares, high = calendar
    profiles = pd.DataFrame({
        "day_type": np.repeat(["Weekday", "Weekend"], 24), "hour": np.tile(np.arange(24), 2),
        "rows": counts.astype(int), "mean_kwh": sums / counts,
        "std_kwh": np.sqrt(np.maximum(0, squares / counts - (sums / counts) ** 2)),
        "readings_ge_5_kwh": high.astype(int), "rate_ge_5_kwh": high / counts,
    })
    monthly_profile = pd.DataFrame({"month": np.arange(1, 13), "rows": monthly[0].astype(int),
                                    "mean_kwh": monthly[1] / monthly[0]})
    pooled = correlation(pooled_cross - np.outer(pooled_sum, pooled_sum) / paired_rows)
    within = correlation(within_cross)
    summary = {
        "eda_start_inclusive": str(windows[0][2]), "eda_end_exclusive": str(windows[0][3]),
        "feature_rows": full_rows, "history_complete_rows": complete_rows, "full_households": len(seen),
        "households_with_no_complete_history": int(household.complete_rows.eq(0).sum()),
        "eda_rows": development_rows, "eda_households": int(household.first_train_rows.gt(0).sum()),
        "eda_mean_kwh": float(sum_values / development_rows),
        "eda_std_kwh": float(np.sqrt(sum_squares / development_rows - (sum_values / development_rows) ** 2)),
        "eda_zero_target_rows": int(zeros), "eda_target_ge_5_rows": int(spikes),
        "eda_share_kwh_at_ge_5": float(spike_kwh / sum_values),
        "eda_common_history_rows": paired_rows, "eda_lag_1h_zero_on_common_rows": lag_one_zeros,
        "eda_missing_history_counts": missing_counts,
        "eda_eligible_rows_by_history_set": row_counts,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("fold_eligibility", eligibility), ("household_fold_counts", by_fold),
                        ("household_profiles", household), ("calendar_profiles", profiles),
                        ("monthly_profiles", monthly_profile)):
        frame.to_csv(output / f"{name}.csv", index=False)
    for name, values in (("pooled", pooled), ("within_household", within)):
        pd.DataFrame(values, index=LAG_LABELS, columns=LAG_LABELS).to_csv(
            output / f"lag_correlations_{name}.csv", index_label="feature"
        )
    (output / "data_review.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(eligibility.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/features")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/final_evidence")
    args = parser.parse_args()
    review(args.features, args.splits, args.manifest, args.output)
