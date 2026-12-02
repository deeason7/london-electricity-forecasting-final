"""Fit and score matched Ridge models with one-hot household effects in bounded memory."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from features import CYCLIC_COLUMNS, HISTORY_COLUMNS
from final_data_review import load_windows
from prediction_metrics import GROUPS, grouped_totals, metrics


ROOT = Path(__file__).resolve().parents[1]
CALENDAR = (*CYCLIC_COLUMNS, "is_weekend")
PREDICTORS = (*CALENDAR, *HISTORY_COLUMNS)
FEATURE_SETS = {
    "calendar_household": CALENDAR,
    "full": PREDICTORS,
    "no_lag168h": tuple(name for name in PREDICTORS if name != "lag_168h"),
    "no_roll24h": tuple(name for name in PREDICTORS if name != "rolling_mean_24h"),
}
ALPHA = 1.0


def iter_household_rows(paths):
    seen = set()
    columns = ["timestamp", "history_complete", "target_kwh", *PREDICTORS]
    for path in paths:
        parquet = pq.ParquetFile(path)
        id_column = parquet.schema.names.index("household_id")
        for index in range(parquet.num_row_groups):
            ids = parquet.metadata.row_group(index).column(id_column).statistics
            if ids is None or ids.null_count or ids.min != ids.max or ids.min in seen:
                raise ValueError(f"Expected one row group per household in {path}")
            household = ids.min
            seen.add(household)
            table = parquet.read_row_group(index, columns=columns, use_threads=False)
            eligible = table["history_complete"].to_numpy()
            times = table["timestamp"].to_numpy()[eligible]
            if np.isnat(times).any() or not (times[1:] > times[:-1]).all():
                raise ValueError(f"Invalid chronological keys for {household}")
            values = np.ones((len(times), len(PREDICTORS) + 2))
            for number, name in enumerate((*PREDICTORS, "target_kwh"), 1):
                values[:, number] = table[name].to_numpy()[eligible]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite eligible feature or target for {household}")
            yield household, times, values


def fit_statistics(paths, windows):
    """Reuse disjoint training segments across expanding cutoffs."""
    first = windows[0][2].to_datetime64()
    edges = np.array([first, *(window[3].to_datetime64() for window in windows)])
    size = len(PREDICTORS) + 2
    cross_products = np.zeros((len(windows), size, size))
    household_totals = {}
    for household, times, values in iter_household_rows(paths):
        bounds = np.searchsorted(times, edges)
        totals = np.zeros((len(windows), size))
        for index, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            segment = values[start:end]
            gram = segment.T @ segment
            cross_products[index] += gram
            totals[index] = gram[0]
        household_totals[household] = totals.cumsum(axis=0)
    if not household_totals:
        raise ValueError("No feature households found")
    return cross_products.cumsum(axis=0), household_totals


def solve_ridge(gram, sums, feature_set):
    """Solve scaled Ridge with one indicator per household and an unpenalized intercept."""
    indices = [0, *(1 + PREDICTORS.index(name) for name in feature_set), gram.shape[0] - 1]
    gram = gram[np.ix_(indices, indices)]
    sums = sums[:, indices]
    counts = sums[:, 0]
    mean = gram[0, 1:-1] / gram[0, 0]
    variance = np.diag(gram)[1:-1] / gram[0, 0] - mean ** 2
    scale = np.where(variance > 0, np.sqrt(np.maximum(variance, 0)), 1.0)

    transform = np.eye(len(indices))
    transform[0, 1:-1] = -mean / scale
    transform[1:-1, 1:-1] = np.diag(1 / scale)
    scaled_gram = transform.T @ gram @ transform
    scaled_sums = sums @ transform
    design_sums = scaled_sums[:, :-1]
    target_sums = scaled_sums[:, -1]

    # Eliminate the diagonal household block with the Schur complement. This
    # is algebraically equivalent to fitting the expanded one-hot design.
    adjusted_design = design_sums / (counts + ALPHA)[:, None]
    penalty = np.diag([0.0, *([ALPHA] * len(feature_set))])
    weights = np.linalg.solve(
        scaled_gram[:-1, :-1] + penalty - design_sums.T @ adjusted_design,
        scaled_gram[:-1, -1] - adjusted_design.T @ target_sums,
    )
    deviations = (target_sums - design_sums @ weights) / (counts + ALPHA)
    coefficients = np.zeros(len(PREDICTORS))
    coefficients[np.array(indices[1:-1]) - 1] = weights[1:] / scale
    intercepts = weights[0] - mean @ (weights[1:] / scale) + deviations
    return coefficients, intercepts


def fit_models(cross_products, household_totals):
    households = list(household_totals)
    sums = np.stack([household_totals[household] for household in households], axis=1)
    fits = []
    for fold, gram in enumerate(cross_products):
        known = sums[fold, :, 0] > 0
        if not known.any():
            raise ValueError("Empty Ridge training cohort")
        coefficients, intercepts = zip(*(
            solve_ridge(gram, sums[fold], features) for features in FEATURE_SETS.values()
        ), strict=True)
        offsets = {household: offset for household, offset, eligible in zip(
            households, np.column_stack(intercepts), known, strict=True
        ) if eligible}
        fits.append((np.column_stack(coefficients), offsets))
    return fits


def score(paths, windows, fits):
    edges = np.array([(left.to_datetime64(), right.to_datetime64())
                      for _, _, left, right in windows]).ravel()
    hour_stats = np.zeros((len(windows), len(FEATURE_SETS), len(GROUPS["hour"]), 4))
    season_stats = np.zeros((len(windows), len(FEATURE_SETS), len(GROUPS["season"]), 4))
    evaluated_households = np.zeros(len(windows), dtype=np.int64)
    unseen_rows = np.zeros(len(windows), dtype=np.int64)
    for household, times, values in iter_household_rows(paths):
        bounds = np.searchsorted(times, edges).reshape(-1, 2)
        for index, ((start, end), (weights, offsets)) in enumerate(zip(bounds, fits, strict=True)):
            if start == end:
                continue
            if household not in offsets:
                unseen_rows[index] += end - start
                continue
            evaluated_households[index] += 1
            hours = times[start:end].astype("datetime64[h]").astype(np.int64) % 24
            months = times[start:end].astype("datetime64[M]").astype(np.int64) % 12
            seasons = ((months + 1) % 12) // 3
            segment = values[start:end]
            errors = segment[:, 1:-1] @ weights + offsets[household] - segment[:, -1:]
            for model, residuals in enumerate(errors.T):
                hour_stats[index, model] += grouped_totals(residuals, hours, len(GROUPS["hour"]))
                season_stats[index, model] += grouped_totals(residuals, seasons, len(GROUPS["season"]))
    return hour_stats, season_stats, evaluated_households, unseen_rows


def benchmark(features, manifest, splits, eligibility, output):
    paths = sorted(features.glob("part-*.parquet"))
    if [path.name for path in paths] != json.loads(manifest.read_text())["feature_files"]:
        raise ValueError("Shard names disagree with the feature manifest")
    windows = load_windows(splits)[:-2]
    expected = pd.read_csv(eligibility, dtype={"fold": str}).set_index(["fold", "role"])
    started = perf_counter()
    grams, household_totals = fit_statistics(paths, windows[::2])
    fits = fit_models(grams, household_totals)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    hourly, seasonal, households, excluded = score(paths, windows[1::2], fits)
    score_seconds = perf_counter() - started

    results, grouped = [], []
    for index, (fold, role, _, _) in enumerate(windows[1::2]):
        baseline_train = expected.loc[(str(fold), "train")]
        baseline_evaluation = expected.loc[(str(fold), role)]
        train_rows = int(grams[index, 0, 0])
        train_households = len(fits[index][1])
        if (train_rows, train_households) != (baseline_train.known_rows, baseline_train.known_households):
            raise ValueError(f"Ridge training cohort disagrees with eligibility for fold {fold}")
        if (households[index], excluded[index]) != (baseline_evaluation.known_households,
                                                     baseline_evaluation.unseen_rows):
            raise ValueError(f"Ridge evaluation households disagree with eligibility for fold {fold}")
        for model, variant in enumerate(FEATURE_SETS):
            identity = {"model": f"ridge_{variant}", "fold": fold}
            overall = metrics(hourly[index, model].sum(axis=0))
            if overall["rows"] != baseline_evaluation.known_rows:
                raise ValueError(f"Ridge evaluation rows disagree with eligibility for fold {fold}")
            results.append({**identity, "train_rows": train_rows, "train_households": train_households,
                            "evaluation_households": int(households[index]),
                            "unseen_rows_excluded": int(excluded[index]), **overall})
            for dimension, stats in (("hour", hourly), ("season", seasonal)):
                for group, totals in zip(GROUPS[dimension], stats[index, model], strict=True):
                    if totals[0]:
                        grouped.append({**identity, "dimension": dimension, "group": group,
                                        **metrics(totals)})

    output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(results)
    scores.to_csv(output / "ridge_validation.csv", index=False, float_format="%.10f")
    pd.DataFrame(grouped).to_csv(output / "ridge_validation_grouped.csv", index=False, float_format="%.10f")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    run = {"alpha": ALPHA, "household_encoding": "one_hot", "fit_seconds": round(fit_seconds, 2),
           "score_seconds": round(score_seconds, 2), "peak_process_rss_bytes": peak}
    (output / "ridge_validation_run.json").write_text(json.dumps(run, indent=2) + "\n")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/features")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.json")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits.json")
    parser.add_argument("--eligibility", type=Path, default=ROOT / "reports/final_evidence/fold_eligibility.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/corrected_benchmark")
    options = parser.parse_args()
    print(benchmark(**vars(options)).to_string(index=False))
