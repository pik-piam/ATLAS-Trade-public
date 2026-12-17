"""
Trade Model Validation and Visualization Module

Provides scatter-plot tools for comparing simulated vs. observed outputs
(trade flows, prices, production) for historical validation.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import r2_score


# =============================================================
# Internal helpers
# =============================================================

def _plot_scatter_panel(ax, df, sim_col, obs_col, years, colors_year, title,
                        log_scale=False, min_threshold=None):
    """
    Plot one scatter panel of simulated vs. observed values, coloured by year.

    Parameters
    ----------
    ax            : matplotlib Axes
    df            : DataFrame with columns [sim_col, obs_col, 't']
    sim_col       : column name for simulated values
    obs_col       : column name for observed values
    years         : ordered list of all years (determines colour mapping)
    colors_year   : colour array of length len(years)
    title         : panel title
    log_scale     : if True, use log-log axes
    min_threshold : if set, filter rows where both sim and obs exceed this value
    """
    df_plot = df.copy()
    if min_threshold is not None:
        df_plot = df_plot[(df_plot[obs_col] > min_threshold) &
                          (df_plot[sim_col] > min_threshold)]

    for idx, yr in enumerate(years):
        yr_data = df_plot[df_plot["t"] == yr]
        if yr_data.empty:
            continue
        r2 = r2_score(yr_data[obs_col], yr_data[sim_col])
        ax.scatter(yr_data[obs_col], yr_data[sim_col],
                   alpha=0.6, s=40, color=colors_year[idx],
                   label=f"{yr} (R²={r2:.4f})",
                   edgecolors='black', linewidth=0.5)

    if not df_plot.empty:
        lim = df_plot[obs_col].max()
        ax.plot([1, lim], [1, lim], "r--", linewidth=2, label="Perfect Fit", alpha=0.8)

    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3)


def _with_base_year(base_title, base_year=None):
    """
    Append base-year tag to title when available.
    """
    return f"{base_title} [base={int(base_year)}]" if base_year is not None else base_title


# =============================================================
# Public functions
# =============================================================

def plot_trade_validation_scatter(results_q_m1, results_q_m2=None, base_year=None):
    """
    Side-by-side scatter: simulated vs. observed bilateral trade flows.

    Each point = one bilateral flow; colour = year; log-log scale.
    Only flows > 100 t are shown (removes noise from near-zero observations).

    Parameters
    ----------
    results_q_m1 : DataFrame  — fixed base-year parameters (columns: i, j, t, obs_q, sim_q)
    results_q_m2 : DataFrame or None — optional second panel for alternate method

    Returns
    -------
    matplotlib Figure
    """
    years = sorted(results_q_m1["t"].unique())
    colors_year = plt.cm.tab20(np.linspace(0, 1, len(years)))
    if results_q_m2 is None or results_q_m2.empty:
        fig, axes = plt.subplots(1, 1, figsize=(9, 8))
        axes = [axes]
        panel_specs = [
            (axes[0], results_q_m1, _with_base_year("Fixed", base_year)),
        ]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        panel_specs = [
            (axes[0], results_q_m1, _with_base_year("Fixed", base_year)),
            (axes[1], results_q_m2, _with_base_year("Adaptive (3y smooth)", base_year)),
        ]
    for ax, df, title in panel_specs:
        _plot_scatter_panel(ax, df, "sim_q", "obs_q", years, colors_year,
                            title, log_scale=True, min_threshold=100)
        ax.set_xlabel("Observed Trade Volume (tonnes)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Simulated Trade Volume (tonnes)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_regional_scatter(results_m1, results_m2, value_col, obs_col,
                          ylabel, title_left, title_right):
    """
    Side-by-side scatter for any regional variable (e.g. prices, production).

    Parameters
    ----------
    results_m1, results_m2 : DataFrame with columns [value_col, obs_col, 't']
    value_col   : column name for simulated values
    obs_col     : column name for observed values
    ylabel      : y-axis label (also used as x-axis label "Observed")
    title_left, title_right : panel titles
    """
    years = sorted(results_m1["t"].unique())
    colors_year = plt.cm.tab20(np.linspace(0, 1, len(years)))
    if results_m2 is None or results_m2.empty:
        fig, axes = plt.subplots(1, 1, figsize=(8, 7))
        axes = [axes]
        panel_data = [(axes[0], results_m1, title_left)]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        panel_data = [
            (axes[0], results_m1, title_left),
            (axes[1], results_m2, title_right),
        ]

    for idx, yr in enumerate(years):
        yr_m1 = results_m1[results_m1["t"] == yr]
        yr_m2 = results_m2[results_m2["t"] == yr] if results_m2 is not None and not results_m2.empty else pd.DataFrame()

        series = [(axes[0], yr_m1)]
        if len(axes) > 1:
            series.append((axes[1], yr_m2))

        for ax, yr_df in series:
            if yr_df.empty:
                continue
            r2 = r2_score(yr_df[obs_col], yr_df[value_col])
            ax.scatter(yr_df[obs_col], yr_df[value_col],
                       alpha=0.6, s=40, color=colors_year[idx],
                       label=f"{yr} (R²={r2:.4f})", edgecolors='black', linewidth=0.5)

    for ax, df, title in panel_data:
        vals = pd.concat([df[obs_col], df[value_col]])
        vals = vals.replace([np.inf, -np.inf], np.nan).dropna()
        if vals.empty:
            continue
        vmin, vmax = vals.min(), vals.max()
        pad = 0.05 * (vmax - vmin) if vmax > vmin else 1.0
        ax.plot([vmin - pad, vmax + pad], [vmin - pad, vmax + pad],
                "r--", linewidth=2, alpha=0.8)
        ax.set_xlim(vmin - pad, vmax + pad)
        ax.set_ylim(vmin - pad, vmax + pad)
        ax.set_xlabel("Observed")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def save_validation_plots(dfs: dict, output_dir, base_year=None):
    """
    Save all historical validation figures to disk.

    Parameters
    ----------
    dfs : dict
        Expected keys: q_fixed, pe_fixed, qsc_fixed, with optional adaptive keys
    output_dir : str or Path
        Directory where validation PNGs are written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dfs.get("q_fixed", pd.DataFrame()).empty:
        return

    # --- Trade flows ---
    q_adaptive = dfs.get("q_adaptive", pd.DataFrame())
    pe_adaptive = dfs.get("pe_adaptive", pd.DataFrame())
    qsc_adaptive = dfs.get("qsc_adaptive", pd.DataFrame())

    fig_q = plot_trade_validation_scatter(
        dfs["q_fixed"], q_adaptive, base_year=base_year
    )
    fig_q.savefig(output_dir / "Validation_Trade_Flows.png", dpi=300)
    plt.close(fig_q)

    years_all = sorted(dfs["q_fixed"]["t"].unique())
    colors_year = plt.cm.tab20(np.linspace(0, 1, len(years_all)))

    fig_q1, ax1 = plt.subplots(figsize=(9, 8))
    _plot_scatter_panel(
        ax1,
        dfs["q_fixed"],
        "sim_q",
        "obs_q",
        years_all,
        colors_year,
        _with_base_year("Fixed", base_year),
        log_scale=True,
        min_threshold=100,
    )
    ax1.set_xlabel("Observed Trade Volume (tonnes)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Simulated Trade Volume (tonnes)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig_q1.savefig(output_dir / "Validation_Trade_Flows_Method1.png", dpi=300)
    plt.close(fig_q1)

    # --- Prices ---
    fig_pe = plot_regional_scatter(
        dfs["pe_fixed"],
        pe_adaptive,
        "sim_pe",
        "obs_pe",
        "Price (EUR/t)",
        _with_base_year("Price: Fixed", base_year),
        _with_base_year("Price: Adaptive", base_year),
    )
    fig_pe.savefig(output_dir / "Validation_Prices.png", dpi=300)
    plt.close(fig_pe)

    years_pe = sorted(dfs["pe_fixed"]["t"].unique())
    colors_pe = plt.cm.tab20(np.linspace(0, 1, len(years_pe)))

    fig_pe1, ax = plt.subplots(figsize=(8, 7))
    _plot_scatter_panel(
        ax,
        dfs["pe_fixed"],
        "sim_pe",
        "obs_pe",
        years_pe,
        colors_pe,
        _with_base_year("Price: Fixed", base_year),
    )
    ax.set_xlabel("Observed Price (EUR/t)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Simulated Price (EUR/t)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig_pe1.savefig(output_dir / "Validation_Prices_Method1.png", dpi=300)
    plt.close(fig_pe1)

    # --- Production ---
    fig_qs = plot_regional_scatter(
        dfs["qsc_fixed"],
        qsc_adaptive,
        "sim_qsc",
        "obs_qsc",
        "Production (Mt)",
        _with_base_year("Prod: Fixed", base_year),
        _with_base_year("Prod: Adaptive", base_year),
    )
    fig_qs.savefig(output_dir / "Validation_Production.png", dpi=300)
    plt.close(fig_qs)

    years_qs = sorted(dfs["qsc_fixed"]["t"].unique())
    colors_qs = plt.cm.tab20(np.linspace(0, 1, len(years_qs)))

    fig_qs1, ax = plt.subplots(figsize=(8, 7))
    _plot_scatter_panel(
        ax,
        dfs["qsc_fixed"],
        "sim_qsc",
        "obs_qsc",
        years_qs,
        colors_qs,
        _with_base_year("Prod: Fixed", base_year),
    )
    ax.set_xlabel("Observed Production (Mt)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Simulated Production (Mt)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig_qs1.savefig(output_dir / "Validation_Production_Method1.png", dpi=300)
    plt.close(fig_qs1)
