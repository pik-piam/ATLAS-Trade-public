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


def _resolve_variant_label(variant_label, output_dir=None):
    """
    Resolve a normalized model-variant label for titles: "cet" or "no_cet".
    """
    if variant_label:
        label = str(variant_label).strip().lower()
        if label in {"cet", "no_cet"}:
            return label

    if output_dir is not None:
        out = str(output_dir).lower()
        if "output_no_cet" in out or "no_cet" in out:
            return "no_cet"
        if "output_cet" in out or "cet" in out:
            return "cet"

    return None


def _title_with_variant(base_title, variant_label=None):
    """
    Append model-variant tag to plot title when available.
    """
    return f"{base_title} ({variant_label})" if variant_label else base_title


def _with_base_year(base_title, base_year=None):
    """
    Append base-year tag to title when available.
    """
    return f"{base_title} [base={int(base_year)}]" if base_year is not None else base_title


# =============================================================
# Public functions
# =============================================================

def plot_trade_validation_scatter(results_q_m1, results_q_m2=None, variant_label=None, base_year=None):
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
            (axes[0], results_q_m1, _title_with_variant(_with_base_year("Fixed", base_year), variant_label)),
        ]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        panel_specs = [
            (axes[0], results_q_m1, _title_with_variant(_with_base_year("Fixed", base_year), variant_label)),
            (axes[1], results_q_m2, _title_with_variant(_with_base_year("Adaptive (3y smooth)", base_year), variant_label)),
        ]
    for ax, df, title in panel_specs:
        _plot_scatter_panel(ax, df, "sim_q", "obs_q", years, colors_year,
                            title, log_scale=True, min_threshold=100)
        ax.set_xlabel("Observed Trade Volume (tonnes)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Simulated Trade Volume (tonnes)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_regional_scatter(results_m1, results_m2, value_col, obs_col,
                          ylabel, title_left, title_right, variant_label=None):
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
        panel_data = [(axes[0], results_m1, _title_with_variant(title_left, variant_label))]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        panel_data = [
            (axes[0], results_m1, _title_with_variant(title_left, variant_label)),
            (axes[1], results_m2, _title_with_variant(title_right, variant_label)),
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


def save_validation_plots(dfs: dict, output_dir, variant_label=None, base_year=None):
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
    variant_label = _resolve_variant_label(variant_label, output_dir=output_dir)

    if dfs.get("q_fixed", pd.DataFrame()).empty:
        return

    # --- Trade flows ---
    q_adaptive = dfs.get("q_adaptive", pd.DataFrame())
    pe_adaptive = dfs.get("pe_adaptive", pd.DataFrame())
    qsc_adaptive = dfs.get("qsc_adaptive", pd.DataFrame())

    fig_q = plot_trade_validation_scatter(
        dfs["q_fixed"], q_adaptive, variant_label=variant_label, base_year=base_year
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
        _title_with_variant(_with_base_year("Fixed", base_year), variant_label),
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
        variant_label=variant_label,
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
        _title_with_variant(_with_base_year("Price: Fixed", base_year), variant_label),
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
        variant_label=variant_label,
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
        _title_with_variant(_with_base_year("Prod: Fixed", base_year), variant_label),
    )
    ax.set_xlabel("Observed Production (Mt)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Simulated Production (Mt)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig_qs1.savefig(output_dir / "Validation_Production_Method1.png", dpi=300)
    plt.close(fig_qs1)



# =============================================================
# Supply-Demand decomposition (CET variant only)
# =============================================================

def plot_supply_demand_curve(region_code, res, params, elas):
    """
    Three-panel Armington decomposition for a single region:

    Panel A — Supply transformation (CET): QL vs QE (concave PPF)
    Panel B — Local market equilibrium (structural S-D): PL vs QL
    Panel C — Consumption substitution (CES): QL vs QM (convex isoquant)
    """
    UNIT_SCALE = 1e8
    try:
        # --- 1. Extract equilibrium values ---
        ql_star = res["qd"].set_index("i").loc[region_code, "q_dom"] / UNIT_SCALE
        qe_star = res["qe"].set_index("i").loc[region_code, "export_vol"] / UNIT_SCALE
        qm_star = res["qm"].set_index("i").loc[region_code, "q_imp"] / UNIT_SCALE
        pl_star = res["pd"].set_index("i").loc[region_code, "price_dom"]
        pm_star = res["pm"].set_index("i").loc[region_code, "price_imp"]
        pe_star = res["pe"].set_index("i").loc[region_code, "price_exp"]

        sig_ces = elas['sigma_dom']
        sig_cet = elas.get('sigma_exp', 2.0)
        eta_s, eps_d = elas['eta_s'], elas['eps_d']

        # --- 2. Adaptive axis margins based on trade intensity ---
        exp_intensity = qe_star / ql_star
        imp_intensity = qm_star / ql_star
        margin_a = max(0.05, min(0.5, exp_intensity * 2))
        margin_c = max(0.05, min(0.5, imp_intensity * 2))

        # --- 3. Calibrate CET/CES share parameters from equilibrium ---
        # CET: phi = (sigma+1)/sigma; theta calibrated so tangency holds at (ql*, qe*)
        phi = (sig_cet + 1) / sig_cet
        ratio_a = (pl_star / pe_star) * (ql_star / qe_star)**(1 - phi)
        th_cet  = ratio_a / (1 + ratio_a)
        qsc_idx  = (th_cet * ql_star**phi + (1 - th_cet) * qe_star**phi)**(1 / phi)
        psc_star = (th_cet * pl_star**(1+sig_cet) + (1-th_cet) * pe_star**(1+sig_cet))**(1/(1+sig_cet))

        # CES: rho = (sigma-1)/sigma; theta calibrated so isoquant tangency holds at (ql*, qm*)
        rho = (sig_ces - 1) / sig_ces if sig_ces != 1 else 0.99
        ratio_c = (pl_star / pm_star) * (ql_star / qm_star)**(1 - rho)
        th_ces  = ratio_c / (1 + ratio_c)
        qdc_idx  = (th_ces * ql_star**rho + (1 - th_ces) * qm_star**rho)**(1 / rho)
        pdc_star = (th_ces * pl_star**(1-sig_ces) + (1-th_ces) * pm_star**(1-sig_ces))**(1/(1-sig_ces))

    except Exception as e:
        print(f"Error: {e}"); return None

    # --- 4. Supply / demand curve trajectories ---
    pl_range = np.linspace(pl_star * 0.5, pl_star * 1.5, 300)

    def get_ql_s(p):
        """Structural local supply: CET allocation × elastic total supply."""
        psc = (th_cet * p**(1+sig_cet) + (1-th_cet)*pe_star**(1+sig_cet))**(1/(1+sig_cet))
        return ql_star * (psc / psc_star)**eta_s * ((p / psc) / (pl_star / psc_star))**sig_cet

    def get_ql_d(p):
        """Structural local demand: CES allocation × composite demand."""
        pdc = (th_ces * p**(1-sig_ces) + (1-th_ces)*pm_star**(1-sig_ces))**(1/(1-sig_ces))
        return ql_star * (pdc / pdc_star)**(-eps_d) * ((pdc / p) / (pdc_star / pl_star))**sig_ces

    ql_s_line = [get_ql_s(p) for p in pl_range]
    ql_d_line = [get_ql_d(p) for p in pl_range]

    # --- 5. Plotting ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(27, 9))

    # --- Panel A: CET production possibility frontier ---
    ql_a_range = np.linspace(ql_star * (1-margin_a), qsc_idx / (th_cet**(1/phi)) * 0.999, 500)
    qe_frontier = np.power(np.maximum((qsc_idx**phi - th_cet * ql_a_range**phi) / (1 - th_cet), 1e-12), 1/phi)
    ax1.plot(ql_a_range, qe_frontier, color='green', lw=4)
    ax1.set_xlim(ql_star * 0.7, ql_star * 1.1)
    ax1.set_ylim(0, qe_star * 2)
    slope_a      = -pl_star / pe_star
    ql_tangent_a = np.linspace(ql_star * 0.7, ql_star * 1.1, 100)
    ax1.plot(ql_tangent_a, qe_star + slope_a * (ql_tangent_a - ql_star), color='gray', ls='--', alpha=0.7)
    ax1.scatter(ql_star, qe_star, color='darkgreen', s=180, zorder=10)
    ax1.set_title(f"A. Supply Transformation (CET) — {region_code}", fontsize=16, fontweight='bold')
    ax1.set_xlabel("Local Goods ($Q_L$) [$10^8$ Mt]")
    ax1.set_ylabel("Exported Goods ($Q_E$) [$10^8$ Mt]")
    ax1.text(0.35, 0.55,
             r'$Q_{SC} = [\theta Q_L^\phi + (1-\theta) Q_E^\phi]^{1/\phi},\; '
             r'\phi = \frac{\sigma_{cet}+1}{\sigma_{cet}}$',
             transform=ax1.transAxes, color='green', fontsize=12, fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.7))

    # --- Panel B: Local market equilibrium (structural S-D) ---
    ax2.plot(ql_s_line, pl_range, color='green', lw=4, label='Structural Local Supply ($Q_L^s$)')
    ax2.plot(ql_d_line, pl_range, color='blue',  lw=4, label='Structural Local Demand ($Q_L^d$)')
    ax2.scatter(ql_star, pl_star, color='black', s=250, zorder=20, edgecolors='white', label='Equilibrium')
    ax2.axvline(ql_star, color='red', ls=':', alpha=0.6)
    ax2.axhline(pl_star, color='red', ls=':', alpha=0.6)
    ax2.set_title(f"B. Local Market Equilibrium — {region_code}", fontsize=16, fontweight='bold')
    ax2.set_xlabel("Quantity ($Q_L$) [$10^8$ Mt]")
    ax2.set_ylabel("Price ($P_L$) [EUR/t]")
    ax2.text(0.05, 0.88, r'$Q_L^s = Q_{SC} \theta_{cet} \left( \frac{P_L}{P_{SC}} \right)^{\sigma_{cet}}$',
             transform=ax2.transAxes, color='green', fontsize=14, fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.8))
    ax2.text(0.05, 0.08, r'$Q_L^d = Q_{DC} \theta_{ces} \left( \frac{P_{DC}}{P_L} \right)^{\sigma_{ces}}$',
             transform=ax2.transAxes, color='blue', fontsize=14, fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.8))
    ax2.legend()
    ax2.grid(alpha=0.3)

    # --- Panel C: CES consumption isoquant ---
    ql_c_range  = np.linspace(ql_star * (1-margin_c), ql_star * (1+margin_c), 500)
    qm_isoquant = np.power(np.maximum((qdc_idx**rho - th_ces * ql_c_range**rho) / (1 - th_ces), 1e-12), 1/rho)
    ax3.plot(ql_c_range, qm_isoquant, color='purple', lw=4, label='Armington Isoquant')
    ax3.set_xlim(ql_star * 0.8, ql_star * 1.2)
    ax3.set_ylim(0, qm_star * 2)
    slope_c      = -pl_star / pm_star
    ql_tangent_c = np.linspace(ql_star * 0.8, ql_star * 1.2, 100)
    ax3.plot(ql_tangent_c, qm_star + slope_c * (ql_tangent_c - ql_star), color='gray', ls='--', alpha=0.7)
    ax3.scatter(ql_star, qm_star, color='red', s=180, zorder=10)
    ax3.set_title(f"C. Consumption Substitution (CES) — {region_code}", fontsize=16, fontweight='bold')
    ax3.set_xlabel("Local Purchase ($Q_L$) [$10^8$ Mt]")
    ax3.set_ylabel("Imports ($Q_M$) [$10^8$ Mt]")
    ax3.text(0.35, 0.55,
             r'$Q_{DC} = [\theta Q_L^\rho + (1-\theta) Q_M^\rho]^{1/\rho},\; '
             r'\rho = \frac{\sigma_{ces}-1}{\sigma_{ces}}$',
             transform=ax3.transAxes, color='purple', fontsize=12, fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.7))

    plt.tight_layout()
    return fig
