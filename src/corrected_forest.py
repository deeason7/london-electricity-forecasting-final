"""Tune and score a memory-bounded forest on the full known-household cohorts."""

import argparse
import json
import platform
import resource
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestRegressor

from holdout_baseline import EVIDENCE, FEATURES, ROOT, window_filter
from prediction_metrics import CONSUMPTION_EDGES, GROUPS, error_totals, grouped_totals, metrics


SEED = 4347
CALIBRATION_ROWS = 168
CALENDAR = ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "month_sin", "month_cos", "is_weekend")
HISTORY = ("lag_1h", "lag_24h", "lag_168h", "rolling_mean_24h")
ENCODED = "household_mean_kwh"
FEATURE_NAMES = CALENDAR + HISTORY + (ENCODED,)
GRID = [(depth, trees) for depth in (8, 12) for trees in (8, 16)]
BATCH_SIZE = 130_000
OUTPUT = ROOT / "reports/corrected_benchmark"


@dataclass
class Sample:
    matrix: np.ndarray
    targets: np.ndarray
    household_means: dict
    eligible_rows: int
    calibration_rows: int


@dataclass
class Fit:
    label: str
    depth: int
    trees: int
    forest: RandomForestRegressor
    fit_seconds: float
    matrix_bytes: int


def peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else peak * 1024


def load_samples(features, windows, sample_per_household):
    parts = sorted(features.glob("part-*.parquet"))
    if not parts:
        raise ValueError(f"No feature shards found in {features}")
    data = {
        name: {"rng": np.random.default_rng(SEED), "x": [], "y": [], "means": {}, "rows": 0, "cal": 0}
        for name in windows
    }
    boundaries = {name: (np.datetime64(pd.Timestamp(window.start_inclusive)),
                         np.datetime64(pd.Timestamp(window.end_exclusive)))
                  for name, window in windows.items()}
    columns = ["household_id", "timestamp", "history_complete", "target_kwh", *CALENDAR, *HISTORY]
    seen_households = set()
    for part in parts:
        file = pq.ParquetFile(part)
        for index in range(file.num_row_groups):
            table = file.read_row_group(index, columns=columns, use_threads=False)
            ids = table["household_id"]
            household = ids[0].as_py()
            if household in seen_households or pc.count_distinct(ids).as_py() != 1:
                raise ValueError("Expected one complete household per feature row group")
            seen_households.add(household)
            timestamp = table["timestamp"].to_numpy()
            if (timestamp[1:] <= timestamp[:-1]).any():
                raise ValueError(f"Unsorted or duplicate household-hours for {household}")
            complete = table["history_complete"].to_numpy()
            targets = table["target_kwh"].to_numpy()
            for name, (start, end) in boundaries.items():
                selected = np.flatnonzero(complete & (timestamp >= start) & (timestamp < end))
                if not len(selected):
                    continue
                state = data[name]
                calibration_rows = min(CALIBRATION_ROWS, len(selected) // 2)
                # The household encoding is frozen before any sampled fit target is seen.
                household_mean = targets[selected[:calibration_rows]].mean() if calibration_rows else 0.0
                eligible = selected[calibration_rows:]
                count = min(sample_per_household, len(eligible))
                choice = np.sort(state["rng"].choice(eligible, size=count, replace=False))
                features_for_rows = [table[column].to_numpy()[choice] for column in CALENDAR + HISTORY]
                features_for_rows.append(np.full(count, household_mean, dtype=np.float32))
                state["x"].append(np.column_stack(features_for_rows).astype(np.float32))
                state["y"].append(targets[choice].astype(np.float32))
                state["means"][household] = float(household_mean)
                state["rows"] += len(selected)
                state["cal"] += calibration_rows
    samples = {}
    for name, state in data.items():
        window = windows[name]
        if (state["rows"], len(state["means"])) != (window.known_rows, window.known_households):
            raise ValueError(f"Training sample for {name} disagrees with the eligibility audit")
        samples[name] = Sample(np.concatenate(state["x"]), np.concatenate(state["y"]),
                               state["means"], state["rows"], state["cal"])
    return samples


def fit_model(sample, depth, trees, jobs):
    predictors = sample.matrix
    start = perf_counter()
    forest = RandomForestRegressor(n_estimators=trees, max_depth=depth, min_samples_leaf=20,
                                  random_state=SEED, n_jobs=jobs)
    forest.fit(predictors, sample.targets)
    return Fit(f"forest_d{depth}_t{trees}", depth, trees, forest,
               perf_counter() - start, predictors.nbytes)


def scoring_batches(scanner):
    """Coalesce small household row groups before parallel prediction."""
    batches, size = [], 0
    for batch in scanner.to_batches():
        if batch.num_rows:
            batches.append(batch)
            size += batch.num_rows
        if size >= BATCH_SIZE:
            yield pa.Table.from_batches(batches)
            batches, size = [], 0
    if batches:
        yield pa.Table.from_batches(batches)


def score_models(dataset, evaluation, sample, fits):
    start, end = pd.Timestamp(evaluation.start_inclusive), pd.Timestamp(evaluation.end_exclusive)
    households = list(sample.household_means)
    values = np.array(list(sample.household_means.values()), dtype=np.float32)
    lookup = pa.array(households, type=dataset.schema.field("household_id").type)
    scanner = dataset.scanner(columns=["household_id", "timestamp", "target_kwh", *CALENDAR, *HISTORY],
                              filter=window_filter(start, end), batch_size=BATCH_SIZE,
                              batch_readahead=2, fragment_readahead=1)
    totals = {fit.label: np.zeros(4) for fit in fits}
    groups = {(fit.label, dimension): np.zeros((len(labels), 4))
              for fit in fits for dimension, labels in GROUPS.items()}
    predict_seconds = {fit.label: 0.0 for fit in fits}
    excluded = 0
    seen_households = np.zeros(len(households), dtype=bool)
    seen_hours = np.zeros(len(households) * int((end - start) / pd.Timedelta(hours=1)), dtype=bool)
    start_hour = start.to_datetime64().astype("datetime64[h]").astype(np.int64)
    window_hours = int((end - start) / pd.Timedelta(hours=1))
    for batch in scoring_batches(scanner):
        household_codes = pc.index_in(batch["household_id"], value_set=lookup).to_numpy(zero_copy_only=False)
        known = np.isfinite(household_codes)
        excluded += int((~known).sum())
        if not known.any():
            continue
        codes = household_codes[known].astype(np.int32)
        seen_households[codes] = True
        actual = batch["target_kwh"].to_numpy()[known]
        stamps = batch["timestamp"].to_numpy()[known]
        timestamps_as_hours = stamps.astype("datetime64[h]")
        if (timestamps_as_hours != stamps).any():
            raise ValueError("An evaluation timestamp is outside the hourly clock")
        slots = codes.astype(np.int64) * window_hours + timestamps_as_hours.astype(np.int64) - start_hour
        if seen_hours[slots].any() or np.unique(slots).size != len(slots):
            raise ValueError("Duplicate evaluation household-hour")
        seen_hours[slots] = True
        predictors = np.empty((len(actual), len(FEATURE_NAMES)), dtype=np.float32)
        for index, name in enumerate(CALENDAR + HISTORY):
            predictors[:, index] = batch[name].to_numpy()[known]
        predictors[:, -1] = values[codes]
        group_codes = {
            "hour": timestamps_as_hours.astype(np.int64) % 24,
            "season": (stamps.astype("datetime64[M]").astype(np.int64) + 1) % 12 // 3,
            "consumption": np.searchsorted(CONSUMPTION_EDGES, actual, side="right") + (actual > 0),
        }
        for fit in fits:
            tick = perf_counter()
            predicted = fit.forest.predict(predictors)
            predict_seconds[fit.label] += perf_counter() - tick
            errors = predicted - actual
            totals[fit.label] += error_totals(errors)
            for dimension, labels in GROUPS.items():
                groups[fit.label, dimension] += grouped_totals(errors, group_codes[dimension], len(labels))
    if (seen_hours.sum(), seen_households.sum(), excluded) != (
        evaluation.known_rows, evaluation.known_households, evaluation.unseen_rows
    ):
        raise ValueError(f"Score cohort disagrees with the eligibility audit for {evaluation.fold}")
    return totals, groups, predict_seconds


def evaluations(dataset, window, sample, fits):
    totals, groups, prediction_times = score_models(dataset, window, sample, fits)
    scores = []
    for fit in fits:
        result = metrics(totals[fit.label])
        scores.append({"model": fit.label, "fold": window.fold,
                       "depth": fit.depth, "trees": fit.trees,
                       "train_rows": len(sample.targets), "eligible_train_rows": sample.eligible_rows,
                       "train_households": len(sample.household_means), "calibration_rows": sample.calibration_rows,
                       "validation_rows": result.pop("rows"), "evaluation_households": window.known_households,
                       "excluded_rows": window.unseen_rows, "fit_matrix_bytes": fit.matrix_bytes,
                       "fit_seconds": fit.fit_seconds, "predict_seconds": prediction_times[fit.label], **result})
    grouped = [{"model": name, "fold": window.fold, "dimension": dimension, "group": group, **metrics(total)}
               for (name, dimension), values in groups.items()
               for group, total in zip(GROUPS[dimension], values, strict=True) if total[0]]
    return scores, grouped


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def validate(dataset, samples, validation_windows, output, sample_per_household, jobs):
    scores, grouped = [], []
    for fold, window in validation_windows.items():
        fits = [fit_model(samples[fold], depth, trees, jobs) for depth, trees in GRID]
        rows, groups = evaluations(dataset, window, samples[fold], fits)
        scores.extend(rows)
        grouped.extend(groups)
        print(f"Finished forest tuning on fold {fold}", flush=True)
    full = pd.DataFrame(scores).groupby(["depth", "trees"], as_index=False)[["mae_kwh", "rmse_kwh"]].mean()
    best = full.sort_values(["mae_kwh", "rmse_kwh", "depth", "trees"]).iloc[0]
    depth, trees = int(best.depth), int(best.trees)
    pd.DataFrame(scores).to_csv(output / "forest_validation.csv", index=False)
    pd.DataFrame(grouped).to_csv(output / "forest_grouped.csv", index=False)
    write_json(output / "forest_run.json", {
        "seed": SEED, "sample_limit_per_household": sample_per_household,
        "calibration_row_limit_per_household": CALIBRATION_ROWS,
        "fit_workers": jobs, "peak_process_rss_bytes": peak_rss_bytes(),
        "selected_full_history_depth": depth, "selected_full_history_trees": trees,
        "selection_rule": "Mean fold MAE, then mean fold RMSE, then depth, then tree count",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--sample-per-household", type=int, default=128)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if min(args.jobs, args.sample_per_household) < 1:
        parser.error("--jobs and --sample-per-household must be positive")
    windows = pd.read_csv(args.evidence / "fold_eligibility.csv", dtype={"fold": str})
    dataset = ds.dataset(args.features, format="parquet")
    args.output.mkdir(parents=True, exist_ok=True)
    train = {row.fold: row for row in windows.itertuples(index=False) if row.role == "train" and row.fold != "final"}
    validation = {row.fold: row for row in windows.itertuples(index=False) if row.role == "validation"}
    samples = load_samples(args.features, train, args.sample_per_household)
    print("Prepared chronological household encodings and forest training samples", flush=True)
    validate(dataset, samples, validation, args.output, args.sample_per_household, args.jobs)


if __name__ == "__main__":
    main()
