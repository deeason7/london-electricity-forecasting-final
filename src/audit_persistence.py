"""Recompute full-population validation persistence scores from prepared features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from plot_final_evidence import BLUE, GOLD, ROOT, TEAL, plt, save


BASELINES = {
    "baseline_prev_hour": ("lag_1h", "Previous hour", TEAL),
    "baseline_prev_day": ("lag_24h", "Previous day", BLUE),
    "baseline_prev_week": ("lag_168h", "Previous week", GOLD),
}
SCORE_TOLERANCE_KWH = 0.000005


def audit(features, evidence, results, output):
    dataset = ds.dataset(features, format="parquet")
    windows = pd.read_csv(evidence / "fold_eligibility.csv", dtype={"fold": str})
    households = pd.read_csv(evidence / "household_fold_counts.csv", dtype={"fold": str})
    reported = pd.read_csv(results).set_index(["fold", "model"])
    if not reported.index.is_unique:
        raise ValueError("Duplicate fold and model in results")
    lags = [lag for lag, _, _ in BASELINES.values()]
    rows = []

    for window in windows.loc[windows.role.eq("validation")].itertuples(index=False):
        training = households.loc[
            households.fold.eq(window.fold) & households.role.eq("train")
            & households.complete_rows.gt(0)
        ]
        train_rows = int(training.complete_rows.sum())
        eligible = (ds.field("history_complete")
                    & ds.field("household_id").isin(training.household_id.tolist())
                    & (ds.field("timestamp") >= pd.Timestamp(window.start_inclusive))
                    & (ds.field("timestamp") < pd.Timestamp(window.end_exclusive)))
        scanner = dataset.scanner(columns=["target_kwh", *lags], filter=eligible, batch_size=250_000)
        absolute = np.zeros(len(lags))
        squared = np.zeros(len(lags))
        count = 0
        for batch in scanner.to_batches():
            actual = batch.column("target_kwh").to_numpy().astype(np.float64)
            predictions = np.column_stack([batch.column(lag).to_numpy() for lag in lags])
            residuals = predictions - actual[:, None]
            if not np.isfinite(residuals).all():
                raise ValueError(f"Nonfinite baseline input in fold {window.fold}")
            absolute += np.abs(residuals).sum(axis=0)
            squared += np.square(residuals).sum(axis=0)
            count += len(actual)

        if count != window.known_rows or not count:
            raise ValueError(f"Validation row count disagrees with the eligibility audit in fold {window.fold}")
        for model, abs_sum, sq_sum in zip(BASELINES, absolute, squared, strict=True):
            saved = reported.loc[int(window.fold), model]
            mae, rmse = abs_sum / count, np.sqrt(sq_sum / count)
            mae_delta, rmse_delta = mae - saved.mae_kwh, rmse - saved.rmse_kwh
            if count != saved.validation_rows or train_rows != saved.train_rows:
                raise ValueError(f"Reported cohort disagrees for {model}, fold {window.fold}")
            if max(abs(mae_delta), abs(rmse_delta)) > SCORE_TOLERANCE_KWH:
                raise ValueError(f"Reported scores disagree for {model}, fold {window.fold}")
            rows.append({"model": model, "fold": int(window.fold), "train_rows": train_rows,
                         "validation_rows": count, "mae_kwh": mae, "rmse_kwh": rmse,
                         "mae_delta_kwh": mae_delta, "rmse_delta_kwh": rmse_delta})

    scores = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "persistence_score_audit.csv", index=False, float_format="%.10f")
    plot_scores(scores, output)
    return scores


def plot_scores(scores, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.65), layout="constrained")
    for ax, metric, limit in zip(axes, ("MAE", "RMSE"), (.29, .6), strict=True):
        for model, (_, label, color) in BASELINES.items():
            values = scores[scores.model.eq(model)]
            ax.plot(values.fold, values[f"{metric.lower()}_kwh"], color=color, label=label,
                    marker="o", linewidth=2.25, markersize=6)
        ax.set(ylabel=f"{metric} (kWh)", ylim=(0, limit), xlim=(.8, 3.2),
               xticks=[1, 2, 3], xticklabels=["Fold 1", "Fold 2", "Fold 3"])
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
    axes[0].legend(frameon=False, loc="lower left")
    save(fig, output, "full_population_persistence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path, help="Prepared feature shard directory")
    parser.add_argument("--evidence", type=Path, default=ROOT / "reports/final_evidence")
    parser.add_argument("--results", type=Path,
                        default=ROOT / "reports/radha_final_results/radha_results.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/joint_evidence")
    args = parser.parse_args()
    scores = audit(args.features, args.evidence, args.results, args.output)
    print(scores.to_string(index=False))
