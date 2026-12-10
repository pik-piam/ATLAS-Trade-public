"""Visualization helpers for historical calibration workflows."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from config import model_settings as ms


def build_region_colors(regions_ordered):
    return plt.cm.tab20(np.linspace(0, 1, len(regions_ordered)))


def save_summary_plots(
    yearly_params,
    averaged_params,
    years,
    regions_ordered,
    colors,
    output_dir,
    trade_category,
    prod_category,
    year_min,
    data_dict,
):
    """Save the calibration summary plots (trade costs, mean theta_CES)."""
    output_dir = Path(output_dir)
    cost_label = data_dict.get("transport_cost_label", "freight only (ad-valorem)")

    fig, ax = plt.subplots(figsize=(13, 5))
    for idx, r in enumerate(regions_ordered):
        vals = []
        trans_df = data_dict["transport"]
        for y in years:
            subset = trans_df[(trans_df["t"] == y) & (trans_df["i"] == r) & (trans_df["j"] != r)]
            vals.append(subset["cost"].mean() if not subset.empty else np.nan)
        ax.plot(years, vals, "-o", color=colors[idx], linewidth=1.5, markersize=4, label=r)
    ax.set_title(
        f"Bilateral trade cost ({cost_label}): ad-valorem transport wedge as fraction of FOB export price — {trade_category}",
        fontweight="bold",
    )
    ax.set_ylabel("Fraction of FOB price")
    ax.set_xlabel("Year")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_dir / f"Calibration_TransportCosts_{year_min}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    raw_means = [yearly_params[y][1]["delta_dom"].mean() for y in years]
    smth_means = [averaged_params[y][1]["delta_dom"].mean() for y in years]
    ax.plot(years, raw_means, "-o", color="steelblue", linewidth=2, markersize=6, label="mean θ_CES (raw)")
    ax.plot(
        years,
        smth_means,
        "-s",
        color="darkorange",
        linewidth=2,
        markersize=6,
        label="mean θ_CES (3-yr smoothed)",
    )
    ax.set_title(
        f"CES demand share parameter (regional mean): domestic share within total "
        f"{ms.good_label()} use (domestic + imports) — {trade_category} / {prod_category}",
        fontweight="bold",
    )
    ax.set_ylabel("Share parameter delta_dom (0-1)")
    ax.set_xlabel("Year")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=10)
    plt.tight_layout()
    fig.savefig(output_dir / f"Calibration_Summary_ThetaCES_{year_min}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_production_change_plot(
    years,
    regions_ordered,
    colors,
    output_dir,
    prod_category,
    year_min,
    data_dict,
):
    """Save production change plot by region (relative to base year, %)."""
    output_dir = Path(output_dir)
    prod_df = data_dict["production"]

    fig, ax = plt.subplots(figsize=(13, 5))
    for idx, r in enumerate(regions_ordered):
        series = []
        for y in years:
            subset = prod_df[(prod_df["t"] == y) & (prod_df["i"] == r)]
            series.append(subset["prod"].mean() if not subset.empty else np.nan)

        base_val = series[0] if series and np.isfinite(series[0]) and series[0] > 0 else np.nan
        if np.isfinite(base_val):
            pct_change = [(v / base_val - 1.0) * 100.0 if np.isfinite(v) else np.nan for v in series]
        else:
            pct_change = [np.nan for _ in series]

        ax.plot(years, pct_change, "-o", color=colors[idx], linewidth=1.8, markersize=4, label=r)

    ax.axhline(0.0, color="gray", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_title(
        f"Production change vs {year_min} (%) — {prod_category}",
        fontweight="bold",
    )
    ax.set_ylabel("Change vs base year (%)")
    ax.set_xlabel("Year")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_dir / f"Calibration_ProductionChange_{year_min}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

