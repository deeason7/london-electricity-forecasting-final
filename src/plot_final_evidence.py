"""Render figures for the exploratory data analysis."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from final_data_review import ROOT


TEAL, BLUE, GOLD, SLATE = "#137873", "#243c5a", "#b86822", "#5e7184"


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_calendar(evidence, output):
    profiles = pd.read_csv(evidence / "calendar_profiles.csv")
    fig, (mean, spikes) = plt.subplots(1, 2, figsize=(10, 3.55), layout="constrained")
    for (day, group), color in zip(profiles.groupby("day_type"), (BLUE, TEAL), strict=True):
        mean.plot(group.hour, group.mean_kwh, color=color, label=day, linewidth=2)
        spikes.plot(group.hour, 100 * group.rate_ge_5_kwh, color=color, label=day, linewidth=2)
    mean.set(title="Average consumption", ylabel="Mean kWh", ylim=(0, 0.73))
    spikes.set(title="Readings at or above 5 kWh", ylabel="Share of readings", ylim=(0, .45))
    spikes.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    for ax in (mean, spikes):
        ax.set(xlabel="Hour on the meter clock", xticks=np.arange(0, 24, 3), xlim=(0, 23))
        ax.grid(axis="y", alpha=.22)
    mean.legend(frameon=False, loc="upper left")
    save(fig, output, "calendar_and_spikes")


def plot_coverage(evidence, output):
    household = pd.read_csv(evidence / "household_profiles.csv")
    fig, (coverage, means) = plt.subplots(1, 2, figsize=(10, 3.55), layout="constrained")
    coverage.hist(household.clean_rows / 24, bins=32, color=BLUE)
    coverage.axvline(household.clean_rows.median() / 24, color=GOLD, linewidth=2, label="Median")
    coverage.legend(frameon=False, loc="upper left")
    coverage.set(title="Duration of observed histories", xlabel="Observed hours ÷ 24",
                 ylabel="Households")
    qualifying = household.loc[household.first_train_rows.ge(168), "first_train_mean_kwh"]
    means.hist(qualifying, bins=np.arange(0, 4.3, .1), color=TEAL)
    for value in qualifying.quantile([.1, .9]):
        means.axvline(value, color=GOLD, linewidth=2)
    means.set(title="Average use varies across households", xlabel="Mean kWh per household-hour",
              ylabel="Households", xlim=(0, 2.25))
    means.text(.97, .94, f"{len(qualifying):,} households\nwith ≥168 first-fold training hours\n"
               f"{int(qualifying.gt(2.25).sum()):,} above plot range",
               transform=means.transAxes, ha="right", va="top", fontsize=9, color=SLATE)
    for ax in (coverage, means):
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    save(fig, output, "household_variation")


def plot_lags(evidence, output):
    pooled = pd.read_csv(evidence / "lag_correlations_pooled.csv", index_col="feature")
    within = pd.read_csv(evidence / "lag_correlations_within_household.csv", index_col="feature")
    fig, (association, redundancy) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained",
                                                  gridspec_kw={"width_ratios": [1.0, 1.1]})
    labels = ["1h lag", "24h lag", "168h lag", "24h mean"]
    pos = np.arange(len(labels))
    association.barh(pos - .18, pooled.iloc[0, 1:], height=.32, color=SLATE, label="Pooled")
    association.barh(pos + .18, within.iloc[0, 1:], height=.32, color=TEAL, label="Within household")
    association.set(title="Association with next-hour use", xlabel="Pearson correlation",
                    yticks=pos, yticklabels=labels, xlim=(0, 1))
    association.invert_yaxis()
    association.legend(frameon=False, loc="lower right")
    association.grid(axis="x", alpha=.22)
    values = within.iloc[1:, 1:].to_numpy()
    redundancy.imshow(values, cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            redundancy.text(j, i, f"{value:.2f}", ha="center", va="center",
                            color="white" if value > .65 else BLUE)
    redundancy.set(title="Within-household lag correlations", xticks=pos, yticks=pos,
                   xticklabels=labels, yticklabels=labels)
    redundancy.tick_params(length=0)
    save(fig, output, "lag_diagnostics")


def plot(evidence):
    output = evidence / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 10})
    plot_calendar(evidence, output)
    plot_coverage(evidence, output)
    plot_lags(evidence, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "reports/final_evidence")
    args = parser.parse_args()
    plot(args.evidence)
