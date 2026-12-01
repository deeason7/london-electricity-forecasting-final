"""Plot validation audit results from the repository root.

Subgroup metrics pool rows across folds. The overall comparison gives each
fold equal weight, matching the model-selection metric in the report.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from prediction_metrics import GROUPS


MODELS_PLOT = {
    "baseline_prev_hour": ("Previous hour", "#166C78", "--"),
    "ridge_full": ("History Ridge", "#8E661F", "-."),
    "rf_full": ("Full-history random forest", "#89273A", "-"),
}
COMPARISON_MODELS = {
    "baseline_prev_week": ("Previous week", "#7199A1"),
    "baseline_prev_day": ("Previous day", "#4A828D"),
    **{key: (label, color) for key, (label, color, _) in MODELS_PLOT.items()},
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.axisbelow": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})


def load(errors_path: Path) -> pd.DataFrame:
    folds = pd.read_csv(errors_path, dtype={"group": str})
    # Reconstruct the residual sums before pooling rows over folds.
    totals = folds.assign(
        absolute_error=folds.mae_kwh * folds.rows,
        squared_error=folds.rmse_kwh.pow(2) * folds.rows,
        signed_error=folds.mean_residual_kwh * folds.rows,
    ).groupby(["model", "dimension", "group"], as_index=False)[
        ["rows", "absolute_error", "squared_error", "signed_error"]
    ].sum()
    return totals.assign(
        mae_kwh=totals.absolute_error / totals.rows,
        rmse_kwh=np.sqrt(totals.squared_error / totals.rows),
        mean_residual_kwh=totals.signed_error / totals.rows,
    )


def save_fig(fig, output: Path, name: str):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_by_hour(df: pd.DataFrame, output: Path):
    hourly = df[df.dimension.eq("hour")]
    hours = np.arange(24)
    ticks = hours[::3]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    fig.suptitle("Validation errors by hour · pooled across folds", fontweight="bold")
    for model, (label, color, style) in MODELS_PLOT.items():
        scores = hourly[hourly.model.eq(model)].set_index("group").reindex(GROUPS["hour"])
        axes[0].plot(hours, scores.mae_kwh, color=color, linestyle=style,
                     lw=2, label=label, marker="o", ms=3)
        axes[1].plot(hours, scores.rmse_kwh, color=color, linestyle=style,
                     lw=2, label=label, marker="o", ms=3)

    for ax, metric in zip(axes, ("MAE (kWh)", "RMSE (kWh)")):
        ax.set(xlabel="Source-clock hour", ylabel=metric, ylim=(0, None),
               xticks=ticks, xticklabels=[f"{h:02d}:00" for h in ticks], xlim=(-0.5, 23.5))
        ax.grid(axis="y")
    axes[0].legend(frameon=False, fontsize=9)
    save_fig(fig, output, "errors_by_hour")


def plot_group_mae(df: pd.DataFrame, output: Path, dimension: str, title: str, xlabel: str):
    selected = df[df.dimension.eq(dimension) & df.model.isin(MODELS_PLOT)]
    observed_groups = set(selected.group)
    groups = [group for group in GROUPS[dimension] if group in observed_groups]
    rows = selected.pivot(index="group", columns="model", values="rows").loc[groups]
    if rows.isna().any().any() or rows.nunique(axis=1).ne(1).any():
        raise ValueError(f"Expected a common cohort for all plotted {dimension} groups")
    counts = rows.iloc[:, 0]
    x = np.arange(len(groups))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for offset, (model, (label, color, _)) in zip((-width, 0, width), MODELS_PLOT.items()):
        values = selected[selected.model.eq(model)].set_index("group").loc[groups, "mae_kwh"]
        ax.bar(x + offset, values, width, label=label, color=color)

    labels = [f"{group}\nn={counts.loc[group]:,}" for group in groups]
    ax.set(xlabel=xlabel, ylabel="Pooled validation MAE (kWh)", title=title,
           xticks=x, xticklabels=labels, ylim=(0, ax.get_ylim()[1] * 1.17))
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper center", ncols=3, fontsize=9)
    save_fig(fig, output, f"errors_by_{dimension}")


def plot_by_household(df: pd.DataFrame, output: Path):
    households = df[df.dimension.eq("household")]
    household_count = households.loc[households.model.eq("baseline_prev_hour"), "group"].nunique()
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for model, (label, color, style) in MODELS_PLOT.items():
        errors = households.loc[households.model.eq(model), "mae_kwh"]
        ax.ecdf(errors, label=label, color=color, linestyle=style, linewidth=2)

    ax.set(xlabel="Per-household pooled MAE (kWh)", ylabel="Share of households at or below MAE",
           title=f"Validation error distribution · {household_count:,} households", ylim=(0, 1.03))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="both")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save_fig(fig, output, "errors_by_household")


def plot_model_comparison(scores_path: Path, output: Path):
    scores = pd.read_csv(scores_path)
    metrics = ["mae_kwh", "rmse_kwh"]
    # Match the fold-mean table and model selection in the report.
    means = scores.groupby("model")[metrics].mean().loc[list(COMPARISON_MODELS)]
    labels, colors = zip(*COMPARISON_MODELS.values())
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, layout="constrained")
    fig.suptitle("Full-population validation · equal-weight mean of three folds", fontweight="bold")
    for ax, column, label in zip(axes, metrics, ("MAE (kWh)", "RMSE (kWh)")):
        values = means[column]
        bars = ax.barh(positions, values, color=colors, height=0.58)
        ax.bar_label(bars, labels=[f"{value:.5f}" for value in values], padding=4)
        ax.set(xlabel=label, xlim=(0, values.max() * 1.24))
        ax.grid(axis="x")
    axes[0].set(yticks=positions, yticklabels=labels)
    axes[0].invert_yaxis()
    save_fig(fig, output, "validation_model_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--errors", type=Path,
                        default=Path("reports/audit_validation/validation_grouped_errors.csv"))
    parser.add_argument("--scores", type=Path,
                        default=Path("reports/audit_validation/validation_score_audit.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/joint_evidence"))
    args = parser.parse_args()

    df = load(args.errors)
    plot_by_hour(df, args.output)
    plot_group_mae(df, args.output, "season", "Validation MAE by season", "Season")
    plot_group_mae(df, args.output, "consumption", "Validation MAE by demand level",
                   "Observed consumption (kWh)")
    plot_by_household(df, args.output)
    plot_model_comparison(args.scores, args.output)


if __name__ == "__main__":
    main()
