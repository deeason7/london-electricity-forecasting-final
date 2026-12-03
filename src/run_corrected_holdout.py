"""Run the selected chronological forest on the reserved holdout."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import pyarrow.dataset as ds

from corrected_forest import CALIBRATION_ROWS, GRID, OUTPUT, SEED, fit_model, load_samples, peak_rss_bytes, score_models
from holdout_baseline import EVIDENCE, FEATURES
from prediction_metrics import metrics


def run(features, evidence, selection, jobs):
    settings = json.loads(selection.read_text())
    depth = settings["selected_full_history_depth"]
    trees = settings["selected_full_history_trees"]
    sample_per_household = settings["sample_limit_per_household"]
    if ((depth, trees) not in GRID or sample_per_household < 1
            or settings["seed"] != SEED or settings["calibration_row_limit_per_household"] != CALIBRATION_ROWS):
        raise ValueError("Selection does not match the validation grid and sampling settings")

    windows = pd.read_csv(evidence / "fold_eligibility.csv", dtype={"fold": str})
    final = {row.role: row for row in windows.itertuples(index=False) if row.fold == "final"}
    train, holdout = final["train"], final["holdout"]
    train_end = pd.Timestamp(train.end_exclusive)
    if pd.Timestamp(holdout.start_inclusive) - train_end != pd.Timedelta(days=7):
        raise ValueError("Expected a seven-day gap before the reserved holdout")

    started = perf_counter()
    sample = load_samples(features, {"final": train}, sample_per_household)["final"]
    sample_seconds = perf_counter() - started
    fitted = fit_model(sample, depth, trees, jobs)
    dataset = ds.dataset(features, format="parquet")
    totals, _, predict_seconds = score_models(dataset, holdout, sample, [fitted])
    return {
        "model": fitted.label,
        "depth": depth,
        "trees": trees,
        "seed": SEED,
        "sample_limit_per_household": sample_per_household,
        "calibration_row_limit_per_household": CALIBRATION_ROWS,
        "eligible_train_rows": sample.eligible_rows,
        "train_households": len(sample.household_means),
        "sampled_train_rows": len(sample.targets),
        "calibration_rows": sample.calibration_rows,
        "train_end_exclusive": train.end_exclusive,
        "holdout_start_inclusive": holdout.start_inclusive,
        "holdout_end_exclusive": holdout.end_exclusive,
        "holdout_households": holdout.known_households,
        "excluded_rows": holdout.unseen_rows,
        "fit_matrix_bytes": fitted.matrix_bytes,
        "fit_workers": jobs,
        "sample_seconds": sample_seconds,
        "fit_seconds": fitted.fit_seconds,
        "predict_seconds": predict_seconds[fitted.label],
        "peak_process_rss_bytes": peak_rss_bytes(),
        **metrics(totals[fitted.label]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--selection", type=Path, default=OUTPUT / "forest_run.json")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    result = run(args.features, args.evidence, args.selection, args.jobs)
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    print(content, end="")


if __name__ == "__main__":
    main()

