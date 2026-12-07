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
    label,
    trade_category,
    prod_category,
    year_min,
    data_dict,
):
    """Save shared calibration summary plots for one model variant."""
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
        f"[{label}] Bilateral trade cost ({cost_label}): ad-valorem transport wedge as fraction of FOB export price — {trade_category}",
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
        f"[{label}] CES demand share parameter (regional mean): domestic share within total "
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


def save_cet_theta_plot(
    yearly_params,
    averaged_params,
    years,
    regions_ordered,
    colors,
    output_dir,
    trade_category,
    prod_category,
    year_min,
):
    """Save θ_CET trend plot (CET variant only)."""
    output_dir = Path(output_dir)
    fig, ax = plt.subplots(figsize=(13, 5))
    for idx, r in enumerate(regions_ordered):
        raw_vals = [yearly_params[y][2].set_index("i")["delta_exp"].get(r, np.nan) for y in years]
        smth_vals = [averaged_params[y][2].set_index("i")["delta_exp"].get(r, np.nan) for y in years]
        ax.plot(years, raw_vals, "--", color=colors[idx], alpha=0.6, linewidth=1)
        ax.plot(years, smth_vals, "-", color=colors[idx], alpha=0.9, linewidth=2, marker="o", markersize=4, label=r)
    ax.set_title(
        f"[cet] CET supply allocation parameter: domestic market share within total supply (domestic + exports) — {trade_category} / {prod_category}",
        fontweight="bold",
    )
    ax.set_ylabel("Share parameter delta_exp (0-1)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Year")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_dir / f"Calibration_ThetaCET_{year_min}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_production_change_plot(
    years,
    regions_ordered,
    colors,
    output_dir,
    label,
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
        f"[{label}] Production change vs {year_min} (%) — {prod_category}",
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


def save_comparison_plot(
    yp_nc,
    ap_nc,
    yp_ct,
    ap_ct,
    years,
    trade_category,
    prod_category,
    year_min,
    output_root,
):
    """Save no_cet vs cet CES-only comparison plot and return output path."""
    output_root = Path(output_root)
    fig, ax = plt.subplots(figsize=(12, 5))

    nc_raw = [yp_nc[y][1]["delta_dom"].mean() for y in years]
    ct_raw = [yp_ct[y][1]["delta_dom"].mean() for y in years]
    ax.plot(years, nc_raw, "-o", color="steelblue", linewidth=2, markersize=5, label="no_cet")
    ax.plot(years, ct_raw, "-s", color="darkorange", linewidth=2, markersize=5, label="cet")
    ax.set_title(
        f"CES demand share comparison (no_cet vs cet): domestic share within total "
        f"{ms.good_label()} use (domestic + imports) — {trade_category} / {prod_category}",
        fontweight="bold",
    )
    ax.set_ylabel("Share parameter delta_dom (0-1)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Year")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=10)

    plt.tight_layout()
    comp_path = output_root / "ThetaCES_Comparison.png"
    fig.savefig(comp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return comp_path
