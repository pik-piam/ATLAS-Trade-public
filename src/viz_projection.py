import numpy as np
import pandas as pd
import pickle
import json
import urllib.request
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.colors as mcolors
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Circle, FancyArrowPatch, Wedge
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import ArrowStyle
from matplotlib.collections import PatchCollection

from config import model_settings as ms
from supply_curves import build_curve_from_fit_row, registered_fit_models


MODEL_VARIANT = "no_cet"
TARGET_SCENARIO = "SSP2_NPi"

MAJOR_REGIONS = ["CHA", "EUR", "IND", "USA", "JPN", "REF"]

ALL_REGIONS_ORDER = ["CHA", "EUR", "IND", "USA", "JPN", "REF",
                     "CAZ", "LAM", "MEA", "NEU", "OAS", "SSA"]
_palette = plt.cm.tab20(np.linspace(0, 1, len(ALL_REGIONS_ORDER)))
REGION_COLORS = {r: _palette[i] for i, r in enumerate(ALL_REGIONS_ORDER)}


WORLD_GEOJSON_URL = (
    "https://raw.githubusercontent.com/datasets/"
    "geo-boundaries-world-110m/master/countries.geojson"
)


def _add_region_legend(ax, handles_labels=None, ncol=1):
    if handles_labels:
        h, l = handles_labels
    else:
        h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, fontsize=8, ncol=ncol,
              loc="upper left", bbox_to_anchor=(1.01, 1),
              framealpha=0.8, edgecolor="grey", borderaxespad=0)


def _tech_suffix(tech):
    """Return filename suffix for a technology.

    Parameters
        tech (str or None): Technology code ("RES", "fossil", or None for total).

    Returns
        str: Suffix for filenames ("green", "grey", "total").
    """
    if tech is None:
        return "total"
    if tech == "RES":
        return "green"
    if tech == "fossil":
        return "grey"
    return str(tech).lower()


def _tech_title(tech):
    """Return display title for a technology, named for the good being run.

    Parameters
        tech (str or None): Technology code ("RES", "fossil", or None for total).

    Returns
        str: Display title, e.g. "Green steel"/"Grey steel"/"Total steel" for steel.
            The green/grey split is a steel distinction (H2-DRI vs BF-BOF), so a good
            without it (plastics collapses the nest to one technology) names the
            technology plainly instead: "Plastics (fossil)", "Total plastics".
    """
    good = ms.good_label()
    if tech is None:
        return f"Total {good}"
    if ms.GOOD != "steel":
        return f"{ms.good_label(title=True)} ({tech})"
    if tech == "RES":
        return "Green steel"
    if tech == "fossil":
        return "Grey steel"
    return str(tech)


def _pick_display_years(available, preferred=(), max_years=3):
    """Choose up to `max_years` distinct solved years for a multi-panel figure.

    Figures that show a few snapshot years used to hardcode their anchors (e.g.
    2030/2050/final for the trade bubbles, 2025/mid/final for the chords). On a
    horizon that does not contain them, that produced a panel for a year which was
    never solved (drawn empty) or the same year twice (the same panel repeated) --
    both visible with the default 2035/2040/2050 projection years.

    The preferred anchors are still honoured when at least two of them were solved,
    so the long-horizon figures are unchanged; otherwise the run's own solved years
    are used, spanning first/middle/last.

    Parameters
        available (iterable[int]): Years actually present in the results.
        preferred (iterable[int]): Preferred anchor years, in display order.
        max_years (int): Maximum number of panels.

    Returns
        tuple[int, ...]: Distinct years, ascending; empty when nothing was solved.
    """
    avail = sorted({int(y) for y in available})
    if not avail:
        return ()
    chosen = [y for y in dict.fromkeys(int(p) for p in preferred) if y in avail]
    if len(chosen) >= 2:
        return tuple(sorted(chosen)[:max_years])
    if len(avail) <= max_years:
        return tuple(avail)
    if max_years <= 1:
        return (avail[-1],)
    step = (len(avail) - 1) / (max_years - 1)
    idxs = {round(i * step) for i in range(max_years)}
    return tuple(sorted(avail[i] for i in idxs))


def _tech_filter(df, tech, tech_col="e"):
    """Filter a DataFrame to a specific technology.

    Useful for generating per-technology figures from results tables that contain
    multiple technologies (RES, fossil) in an 'e' column.

    Parameters
        df (pd.DataFrame): DataFrame with technology column.
        tech (str or None): Technology to filter ("RES", "fossil", or None to return all).
        tech_col (str): Name of the technology column. Default: "e".

    Returns
        pd.DataFrame: Filtered DataFrame (empty if df is None or tech not found).
    """
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if tech is not None and tech_col in out.columns:
        out = out[out[tech_col] == tech].copy()
    return out


def _get_base_scenario_name(scen_name):
    """Extract base scenario name by removing CO2 pricing suffix if present.
    
    Parameters
        scen_name (str): Scenario name, potentially with CO2 pricing suffix.
        
    Returns
        str: Base scenario name without CO2 pricing suffix.
    """
    for suffix in ["_NO_CO2PRICE", "_DOMESTIC_CO2PRICE", "_CBAM", "_WITH_CBAM", "_WITHOUT_CBAM"]:
        if scen_name.endswith(suffix):
            return scen_name[:-len(suffix)]
    return scen_name


def _get_cbam_suffix(scen_name):
    """Extract CO2 pricing suffix from scenario name if present.
    
    Parameters
        scen_name (str): Scenario name, potentially with CO2 pricing suffix.
        
    Returns
        str: "_NO_CO2PRICE", "_DOMESTIC_CO2PRICE", "_CBAM", "_WITH_CBAM", "_WITHOUT_CBAM", or "" if none.
    """
    if scen_name.endswith("_NO_CO2PRICE"):
        return "_NO_CO2PRICE"
    elif scen_name.endswith("_DOMESTIC_CO2PRICE"):
        return "_DOMESTIC_CO2PRICE"
    elif scen_name.endswith("_CBAM"):
        return "_CBAM"
    elif scen_name.endswith("_WITH_CBAM"):
        return "_WITH_CBAM"
    elif scen_name.endswith("_WITHOUT_CBAM"):
        return "_WITHOUT_CBAM"
    return ""


def _get_cbam_variants(scenarios_dfs):
    """Group scenarios by base name and identify CBAM variants.
    
    Parameters
        scenarios_dfs (dict): Dictionary mapping scenario names to their data.
        
    Returns
        dict: Mapping from base scenario name to list of CBAM suffixes available.
        dict: Mapping from base scenario name to dict of {suffix: fdfs}.
    """
    base_to_suffixes = {}
    base_to_data = {}
    
    for scen_name in scenarios_dfs.keys():
        base_name = _get_base_scenario_name(scen_name)
        suffix = _get_cbam_suffix(scen_name)
        
        if base_name not in base_to_suffixes:
            base_to_suffixes[base_name] = []
            base_to_data[base_name] = {}
            
        base_to_suffixes[base_name].append(suffix)
        base_to_data[base_name][suffix] = scenarios_dfs[scen_name]
    
    return base_to_suffixes, base_to_data


def _is_cbam_pair(scen_name1, scen_name2):
    """Check if two scenario names are CBAM variants of the same base scenario.
    
    Parameters
        scen_name1, scen_name2 (str): Two scenario names.
        
    Returns
        bool: True if they are CBAM variants of the same base scenario.
    """
    base1 = _get_base_scenario_name(scen_name1)
    base2 = _get_base_scenario_name(scen_name2)
    suffix1 = _get_cbam_suffix(scen_name1)
    suffix2 = _get_cbam_suffix(scen_name2)
    
    return (base1 == base2 and 
            suffix1 in ["_WITH_CBAM", "_WITHOUT_CBAM"] and 
            suffix2 in ["_WITH_CBAM", "_WITHOUT_CBAM"] and
            suffix1 != suffix2)


def _add_million_columns(df, value_col, mt_col):
    """Add a convenience column converting quantities to millions of tonnes.

    Parameters
        df (pd.DataFrame): DataFrame with value_col.
        value_col (str): Column name with values in tonnes (e.g., "q_tot").
        mt_col (str): Output column name (e.g., "q_tot_Mt").

    Returns
        pd.DataFrame: Modified DataFrame with new mt_col (value / 1e6).
    """
    if df is None or df.empty or value_col not in df.columns:
        return df
    out = df.copy()
    out[mt_col] = out[value_col] / 1e6
    return out


def _darken_color(color, factor=0.78):
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(np.clip(rgb * factor, 0.0, 1.0))


def _figure_to_array(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return np.array(buf[..., :3], copy=True)


def _stack_figures_vertical(figures, gap_px=18, bg_color="white"):
    figures = [fig for fig in figures if fig is not None]
    if not figures:
        return None
    if len(figures) == 1:
        return figures[0]

    arrays = [_figure_to_array(fig) for fig in figures]
    widths = [arr.shape[1] for arr in arrays]
    heights = [arr.shape[0] for arr in arrays]
    total_width = max(widths)
    total_height = sum(heights) + gap_px * (len(arrays) - 1)

    combo = plt.figure(figsize=(total_width / 100.0, total_height / 100.0), facecolor=bg_color)
    gs = combo.add_gridspec(len(arrays), 1, hspace=gap_px / max(total_height, 1))

    for idx, arr in enumerate(arrays):
        ax = combo.add_subplot(gs[idx, 0])
        ax.imshow(arr)
        ax.axis("off")

    return combo


def _build_tech_demand_df(qd_df, qm_df, tech=None):
    """Combine domestic and import demand into a single per-technology demand table.

    Used to generate consumption figures: merges qd_e (domestic demand) and qm_e
    (import demand) into a single dataframe with total consumption per region and year.

    Parameters
        qd_df (pd.DataFrame): Domestic demand table (columns: e, region, year, q_dom_e[_Mt]).
        qm_df (pd.DataFrame): Import demand table (columns: e, region, year, q_imp_e[_Mt]).
        tech (str or None): Technology to filter ("RES", "fossil", or None for aggregate).

    Returns
        pd.DataFrame: Merged table with columns [e, i, year, q_tot_Mt].
            q_tot_Mt = (q_dom_e + q_imp_e) / 1e6 (in millions of tonnes).
            Returns empty DataFrame if inputs are empty or required columns missing.
    """
    qd = _tech_filter(qd_df, tech)
    qm = _tech_filter(qm_df, tech)
    if qd.empty or qm.empty:
        return pd.DataFrame()
    
    # Rename region→i FIRST, then select columns (fixes bug where "i" was not in original qd.columns)
    qd = qd.rename(columns={"region": "i"})
    qd = qd[[c for c in ["e", "i", "year", "q_dom_e", "q_dom_e_Mt"] if c in qd.columns]]
    qm = qm.rename(columns={"region": "i"})
    qm = qm[[c for c in ["e", "i", "year", "q_imp_e", "q_imp_e_Mt"] if c in qm.columns]]
    
    if "q_dom_e" not in qd.columns or "q_imp_e" not in qm.columns:
        return pd.DataFrame()
    
    merged = pd.merge(qd, qm, on=[c for c in ["e", "i", "year"] if c in qd.columns and c in qm.columns], how="outer")
    merged["q_dom_e"] = merged["q_dom_e"].fillna(0.0)
    merged["q_imp_e"] = merged["q_imp_e"].fillna(0.0)
    merged["q_tot_Mt"] = (merged["q_dom_e"] + merged["q_imp_e"]) / 1e6
    keep_cols = [c for c in ["e", "i", "year", "q_tot_Mt"] if c in merged.columns]
    return merged[keep_cols].copy()


def plot_production(df_qsc, regions_plot, years, title="Production (Mt/yr)"):
    fig, ax = plt.subplots(figsize=(10, 5))
    for r in regions_plot:
        sub = df_qsc[df_qsc["i"] == r].sort_values("year")
        if sub.empty:
            continue
        col = REGION_COLORS.get(r, "grey")
        ax.plot(sub["year"], sub["production_Mt"],
                color=col, label=r, linewidth=1.8)
    ax.set_title(f"[{TARGET_SCENARIO}] {title}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mt / yr")
    ax.grid(True, linestyle=":", alpha=0.5)
    _add_region_legend(ax)
    fig.tight_layout(rect=[0, 0, 0.95, 1])
    return fig


def plot_consumption(df_qdc, regions_plot, title_suffix=""):
    fig, ax = plt.subplots(figsize=(10, 5))
    for r in regions_plot:
        sub = df_qdc[df_qdc["i"] == r].sort_values("year")
        if sub.empty:
            continue
        col = REGION_COLORS.get(r, "grey")
        ax.plot(sub["year"], sub["q_tot_Mt"],
                color=col, label=r, linewidth=1.8)
    ax.set_title(f"[{TARGET_SCENARIO}] Total Consumption (Mt/yr){title_suffix}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year"); ax.set_ylabel("Mt / yr")
    ax.grid(True, linestyle=":", alpha=0.5)
    _add_region_legend(ax)
    fig.tight_layout(rect=[0, 0, 0.78, 1])
    return fig


def plot_all_prices(df_pdc, df_pd, df_pm, regions_plot, df_psc=None, df_pe=None):
    if MODEL_VARIANT == "cet":
        specs = [
            (df_pdc, "price_comp", "(a)  Composite Consumer Price  PDC"),
            (df_pd,  "price_dom",  "(b)  Domestic Price  PD"),
            (df_pm,  "price_imp",  "(c)  Composite Import Price  PM"),
            (df_psc, "price_agg",  "(d)  Producer Price  PSC"),
            (df_pe,  "price_exp",  "(e)  Export Price  PE"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharey=False)
        axes_flat = axes.flatten()
        axes_flat[-1].set_visible(False)
    else:
        # PDC, PD and PM are CES price indices; PSC is the tonnage-weighted average
        # producer price (EUR/t) over technologies, drawn when the cache carries it.
        specs = [
            (df_pdc, "price_comp", "(a)  Composite Consumer Price Index  PDC"),
            (df_pd,  "price_dom",  "(b)  Domestic Price Index  PD"),
            (df_pm,  "price_imp",  "(c)  Composite Import Price Index  PM"),
        ]
        if df_psc is not None and not df_psc.empty and "price_agg" in df_psc.columns:
            specs.append((df_psc, "price_agg", "(d)  Avg. Producer Price  PSC"))
        fig, axes = plt.subplots(1, len(specs), figsize=(6 * len(specs), 5), sharey=False)
        axes_flat = axes.flatten()

    for ax, (df_, col, title) in zip(axes_flat, specs):
        for r in regions_plot:
            sub = df_[df_["i"] == r].sort_values("year")
            if sub.empty or col not in sub.columns:
                continue
            ax.plot(sub["year"], sub[col],
                    color=REGION_COLORS.get(r, "grey"),
                    label=r,
                    linewidth=1.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Year", fontsize=9)
        ax.set_ylabel("EUR / t", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels,
               fontsize=8, ncol=1,
               loc="center", bbox_to_anchor=(0.84, 0.27),
               framealpha=0.85, edgecolor="grey")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_tech_prices(df_pd, df_pm, df_psc, regions_plot, tech_label=""):
    specs = [
        (df_pd,  "price_dom",  "(a)  Domestic Price  PD"),
        (df_pm,  "price_imp",  "(b)  Composite Import Price  PM"),
        (df_psc, "price_supply", "(c)  Supply Price  PSC"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
    axes_flat = axes.flatten()

    for ax, (df_, col, title) in zip(axes_flat, specs):
        if df_ is None or df_.empty:
            ax.set_visible(False)
            continue
        for r in regions_plot:
            sub = df_[df_["i"] == r].sort_values("year")
            if sub.empty or col not in sub.columns:
                continue
            ax.plot(sub["year"], sub[col],
                    color=REGION_COLORS.get(r, "grey"),
                    label=r,
                    linewidth=1.6)
        ax.set_title(f"{title}{tech_label}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Year", fontsize=9)
        ax.set_ylabel("EUR / t", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels,
                   fontsize=8, ncol=1,
                   loc="center", bbox_to_anchor=(0.84, 0.27),
                   framealpha=0.85, edgecolor="grey")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_import_penetration(df_qd, df_qm, regions_plot, title_suffix=""):
    fig, ax = plt.subplots(figsize=(10, 5))
    for r in regions_plot:
        sub_d = df_qd[df_qd["i"] == r].set_index("year")["q_dom"]
        sub_m = df_qm[df_qm["i"] == r].set_index("year")["q_imp"]
        yrs   = sorted(set(sub_d.index) & set(sub_m.index))
        if not yrs:
            continue
        pen = [sub_m[y] / (sub_d[y] + sub_m[y]) * 100
               if (sub_d[y] + sub_m[y]) > 0 else np.nan for y in yrs]
        col = REGION_COLORS.get(r, "grey")
        ax.plot(yrs, pen, color=col, label=r, linewidth=1.8)
    ax.set_title(f"[{TARGET_SCENARIO}] Import Penetration (%) {title_suffix}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year"); ax.set_ylabel("Import / Total Consumption (%)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.grid(True, linestyle=":", alpha=0.5)
    _add_region_legend(ax)
    fig.tight_layout(rect=[0, 0, 0.78, 1])
    return fig


def plot_demand_scale(df_drivers, regions_plot):
    if "exog_qsc_Mt" in df_drivers.columns and df_drivers["exog_qsc_Mt"].notna().any():
        ycol   = "exog_qsc_Mt"
        ylabel = "Mt / yr"
        title  = f"[{TARGET_SCENARIO}] Exogenous Production Input QSC (Mt/yr)"
    elif "exog_qdc_Mt" in df_drivers.columns and df_drivers["exog_qdc_Mt"].notna().any():
        ycol  = "exog_qdc_Mt"
        ylabel = "Mt / yr"
        title  = f"[{TARGET_SCENARIO}] Exogenous Demand Input QDC (Mt/yr)"
    elif "demand_scale" in df_drivers.columns:
        ycol  = "demand_scale"
        ylabel = "Scale factor"
        title  = f"[{TARGET_SCENARIO}] Demand Scale (relative to 2023)"
    else:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    for r in regions_plot:
        sub = df_drivers[df_drivers["region"] == r].sort_values("year")
        if sub.empty or ycol not in sub.columns:
            continue
        col = REGION_COLORS.get(r, "grey")
        ax.plot(sub["year"], sub[ycol],
                color=col, label=r, linewidth=1.8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Year"); ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", alpha=0.5)
    _add_region_legend(ax)
    fig.tight_layout(rect=[0, 0, 0.78, 1])
    return fig


def plot_qsc_vs_forming(df_qsc, forming_Mt, regions_plot, sensitivity_results=None):
    if forming_Mt is None:
        print("  [WARN] plot_qsc_vs_forming: no forming data available.")
        return None

    regs  = [r for r in regions_plot]
    ncols = min(4, len(regs))
    nrows = int(np.ceil(len(regs) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.5 * ncols, 3.5 * nrows),
                             sharey=False, squeeze=False)

    _sens_styles = {
        "sigma_imp": {"color": "steelblue", "alpha": 0.18, "label": "σ_imp uncertainty"},
        "eta_s":     {"color": "darkorange", "alpha": 0.18, "label": "η_s uncertainty"},
    }

    if sensitivity_results is None:
        sensitivity_results = {}

    for ax_idx, r in enumerate(regs):
        ax  = axes[ax_idx // ncols][ax_idx % ncols]
        col = REGION_COLORS.get(r, "grey")

        for param, style in _sens_styles.items():
            sens_runs = sensitivity_results.get(param, {})
            if not sens_runs:
                continue
            series = {}
            for val, dfs in sens_runs.items():
                sub_s = dfs["qsc"][dfs["qsc"]["i"] == r].sort_values("year")
                if not sub_s.empty:
                    series[val] = (sub_s["year"].values, sub_s["production_Mt"].values)
            if len(series) >= 2:
                yrs_all = sorted({y for yrs, _ in series.values() for y in yrs})
                lo = [min(np.interp(y, yrs, ys) for yrs, ys in series.values()) for y in yrs_all]
                hi = [max(np.interp(y, yrs, ys) for yrs, ys in series.values()) for y in yrs_all]
                ax.fill_between(yrs_all, lo, hi,
                                color=style["color"], alpha=style["alpha"],
                                label=style["label"])

        sub = df_qsc[df_qsc["i"] == r].sort_values("year")
        if not sub.empty:
            ax.plot(sub["year"], sub["production_Mt"],
                    color=col, linewidth=1.8, label="Model QSC (central)")

        if forming_Mt is not None and r in forming_Mt.index:
            yrs_valid = [y for y in sorted(forming_Mt.columns)
                         if np.isfinite(forming_Mt.loc[r, y])]
            if yrs_valid:
                ax.plot(yrs_valid, [forming_Mt.loc[r, y] for y in yrs_valid],
                        color=col, linewidth=1.4, linestyle="--",
                        label="forming__ip_market.csv")

        ax.set_title(r, fontsize=10, fontweight="bold")
        ax.set_xlabel("Year", fontsize=8)
        ax.set_ylabel("Mt / yr", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7, loc="best")

    for idx in range(len(regs), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(
        f"[QDC_Fab]  Model QSC vs forming__ip_market.csv (Mt/yr)\n"
        f"Shaded: σ_imp uncertainty (blue) · η_s uncertainty (orange)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    return fig


def plot_stacked_imports_exports(df_qij, regions_plot=None, df_hist_qij=None, title_suffix=""):
    if regions_plot is None:
        regions_plot = ALL_REGIONS

    df_future = df_qij[df_qij["i"] != df_qij["j"]].copy()
    df_future["_period"] = "projection"

    if df_hist_qij is not None:
        df_hist = df_hist_qij[df_hist_qij["i"] != df_hist_qij["j"]].copy()
        df_hist["_period"] = "historical"
        df_all = pd.concat([df_hist, df_future], ignore_index=True)
        split_year = df_hist["year"].max() + 1
    else:
        df_all = df_future
        split_year = None

    plt.rcParams.update(_NATURE_RCPARAMS)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                             gridspec_kw={"wspace": 0.25})

    panel_labels = ["a", "b"]
    specs = [
        (axes[0], "j", f"Total Imports by Region{title_suffix}"),
        (axes[1], "i", f"Total Exports by Region{title_suffix}"),
    ]
    for (ax, grp_col, subtitle), plabel in zip(specs, panel_labels):
        agg = df_all.groupby(["year", grp_col])["quantity_Mt"].sum().reset_index()
        pv  = agg.pivot(index="year", columns=grp_col,
                        values="quantity_Mt").fillna(0).sort_index()
        cols = [r for r in regions_plot if r in pv.columns]
        pv   = pv[cols]

        if split_year is not None:
            pv_hist = pv[pv.index < split_year]
            pv_proj = pv[pv.index >= split_year]

            ax.stackplot(pv_hist.index, pv_hist.T.values,
                         colors=[REGION_COLORS.get(r, "grey") for r in cols], alpha=0.40)
            ax.stackplot(pv_proj.index, pv_proj.T.values,
                         labels=[r for r in cols],
                         colors=[REGION_COLORS.get(r, "grey") for r in cols], alpha=0.85)
            ax.axvline(split_year - 0.5, color="#555555", linewidth=0.8,
                       linestyle="--", alpha=0.8)
            ymax = pv.sum(axis=1).max() * 1.05
            ax.text(pv_hist.index.min() + 0.5, ymax * 0.97,
                    "Historical", fontsize=7.5, color="#555555", va="top", style="italic")
            ax.text(split_year + 0.5, ymax * 0.97,
                    "Projection", fontsize=7.5, color="#555555", va="top", style="italic")
        else:
            ax.stackplot(pv.index, pv.T.values,
                         labels=[r for r in cols],
                         colors=[REGION_COLORS.get(r, "grey") for r in cols], alpha=0.85)

        ax.text(-0.08, 1.04, plabel, transform=ax.transAxes,
                fontsize=11, fontweight="bold", va="top", ha="left")
        ax.set_title(subtitle, fontsize=9, pad=4, loc="left")
        ax.set_xlabel("Year", fontsize=9)
        ax.set_ylabel("Mt yr⁻¹", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
        ax.legend(fontsize=7, ncol=2,
                  loc="upper left", bbox_to_anchor=(0.01, 0.97),
                  frameon=False, handlelength=1.2, labelspacing=0.3)

    fig.tight_layout(pad=0.5)
    return fig


def plot_trade_flow_map(df_qij, df_qsc,
                        years=(2025, 2050, 2100),
                        regions_plot=None, top_n=20,
                        region_csv=None, ncols=None,
                        geojson_cache=None,
                        title_suffix=""):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    if regions_plot is None:
        regions_plot = ALL_REGIONS

    if region_csv is None:
        raise ValueError("region_csv must be provided (path to regionmappingH12.csv)")
    df_rmap    = pd.read_csv(region_csv, sep=";")
    iso2remind = dict(zip(df_rmap["CountryCode"], df_rmap["RegionCode"]))

    if geojson_cache is not None and geojson_cache.exists():
        with open(geojson_cache, "r", encoding="utf-8") as fh:
            gj = json.load(fh)
    else:
        print("  Downloading world boundaries from GitHub ...")
        raw = urllib.request.urlopen(WORLD_GEOJSON_URL).read()
        gj = json.loads(raw)
        if geojson_cache is not None:
            with open(geojson_cache, "w", encoding="utf-8") as fh:
                json.dump(gj, fh)
            print(f"  Cached to {geojson_cache}")

    patch_iso_data = []
    for feat in gj["features"]:
        props = feat.get("properties", {})
        iso3  = (props.get("ISO_A3") or props.get("iso_a3") or
                 props.get("ADM0_A3") or "")
        if iso3 == "ATA":
            continue
        geom  = feat.get("geometry") or {}
        if geom.get("type") == "Polygon":
            ring_sets = [geom["coordinates"]]
        elif geom.get("type") == "MultiPolygon":
            ring_sets = geom["coordinates"]
        else:
            continue
        for ring_set in ring_sets:
            coords = np.array(ring_set[0])[:, :2]
            patch_iso_data.append((coords, iso3))

    prod_by_yr = {}
    for yr in years:
        sub = df_qsc[df_qsc["year"] == yr][["i", "production_Mt"]].dropna()
        prod_by_yr[yr] = dict(zip(sub["i"], sub["production_Mt"]))

    all_vals   = [v for d in prod_by_yr.values() for v in d.values()
                  if np.isfinite(v) and v > 0]
    global_max = max(all_vals) if all_vals else 1.0
    cmap_grey  = plt.cm.Greys

    def _make_collection(yr):
        prod_yr = prod_by_yr.get(yr, {})
        patches, fcs = [], []
        for coords, iso3 in patch_iso_data:
            remind = iso2remind.get(iso3, "")
            if remind:
                prod = prod_yr.get(remind, 0.0) or 0.0
                grey = 0.12 + 0.75 * (prod / global_max)
                fc   = cmap_grey(grey)
            else:
                fc = "#cccccc"
            patches.append(MplPolygon(coords, closed=True))
            fcs.append(fc)
        return PatchCollection(patches, facecolors=fcs,
                               edgecolors="#666666", linewidths=0.2, alpha=0.9, zorder=1)

    df_flow = df_qij[df_qij["i"] != df_qij["j"]].copy()
    global_max_q = float(
        df_flow[df_flow["year"].isin(years)]["quantity_Mt"].max() or 1.0)

    def _draw(ax, yr):
        sub = df_flow[df_flow["year"] == yr].nlargest(top_n, "quantity_Mt")
        if sub.empty:
            ax.set_title(str(yr)); return
        for _, row in sub.iterrows():
            src, dst = row["i"], row["j"]
            if src not in REGION_CENTROIDS or dst not in REGION_CENTROIDS:
                continue
            lon_s, lat_s = REGION_CENTROIDS[src]
            lon_d, lat_d = REGION_CENTROIDS[dst]
            frac = row["quantity_Mt"] / global_max_q
            ax.annotate(
                "", xy=(lon_d, lat_d), xytext=(lon_s, lat_s),
                arrowprops=dict(
                    arrowstyle="-|>", color="#4B3A8A",
                    lw=0.8 + 4.0 * frac, alpha=0.55 + 0.35 * frac,
                    mutation_scale=10 + 20 * frac,
                    connectionstyle="arc3,rad=0.25"),
                zorder=5)
        for r in regions_plot:
            if r not in REGION_CENTROIDS:
                continue
            lon, lat = REGION_CENTROIDS[r]
            ax.plot(lon, lat, "o", color="#8491B4",
                    ms=7, zorder=7, markeredgecolor="white", markeredgewidth=0.8)
            ax.text(lon, lat + 4, r, fontsize=6, ha="center", fontweight="bold", zorder=8,
                    bbox=dict(facecolor="white", alpha=0.55, pad=1, edgecolor="none"))
        ax.text(0.02, 0.97, f"{yr}{title_suffix}", transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top", ha="left", color="#222222")

    plt.rcParams.update(_NATURE_RCPARAMS)

    n = len(years)
    if ncols is None:
        ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols
    fig, axes_2d = plt.subplots(nrows, ncols,
                                figsize=(8 * ncols, 4.5 * nrows),
                                gridspec_kw={"hspace": 0.04, "wspace": 0.04},
                                squeeze=False)
    axes = axes_2d.flatten()
    for idx_unused in range(n, nrows * ncols):
        axes[idx_unused].set_visible(False)

    panel_letters = list("abcdefgh")
    for idx, (ax, yr) in enumerate(zip(axes, years)):
        ax.add_collection(_make_collection(yr))
        ax.set_xlim(-180, 180); ax.set_ylim(-60, 90)
        ax.set_facecolor("#e8f0f5")
        ax.set_aspect("equal")
        ax.axis("off")
        _draw(ax, yr)
        ax.text(-0.01, 1.01, panel_letters[idx], transform=ax.transAxes,
                fontsize=11, fontweight="bold", va="bottom", ha="left")

    flow_levels  = [2, 5, 10, 20]
    flow_handles = [
        plt.Line2D([0], [0], lw=0.8 + 4.0 * min(lv / global_max_q, 1.0),
                   color="#4B3A8A", alpha=0.75, solid_capstyle="round")
        for lv in flow_levels
    ]
    axes[n - 1].legend(
        flow_handles, [f"{lv} Mt yr⁻¹" for lv in flow_levels],
        title="Flow volume", title_fontsize=7.5, fontsize=7, loc="lower left",
        frameon=True, framealpha=0.85, edgecolor="#cccccc",
        handlelength=3.0, borderpad=0.6)

    norm = Normalize(vmin=0, vmax=global_max)
    sm = ScalarMappable(cmap=cmap_grey, norm=norm)
    sm.set_array([])
    fig.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.935, 0.10, 0.012, 0.78])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Production (Mt yr⁻¹)", fontsize=7.5, labelpad=4)
    cbar.ax.tick_params(labelsize=7)

    return fig


def plot_sensitivity_bands(central_dfs, sens_runs, param, regions_plot,
                           var="qsc", ycol="production_Mt", ylabel="Mt / yr",
                           title_prefix="Production"):
    if not sens_runs:
        return None

    targets = sorted(sens_runs.keys())
    regs    = [r for r in regions_plot]
    ncols   = min(4, len(regs))
    nrows   = int(np.ceil(len(regs) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.5 * ncols, 3.5 * nrows),
                             sharey=False, squeeze=False)

    for ax_idx, r in enumerate(regs):
        ax  = axes[ax_idx // ncols][ax_idx % ncols]
        col = REGION_COLORS.get(r, "grey")

        series = {}
        for tgt in targets:
            df_ = sens_runs[tgt].get(var, pd.DataFrame())
            sub = df_[df_["i"] == r].sort_values("year") if not df_.empty else pd.DataFrame()
            if not sub.empty:
                series[tgt] = (sub["year"].values, sub[ycol].values)

        if len(series) >= 2:
            yrs_all   = sorted({y for yrs, _ in series.values() for y in yrs})
            low_vals  = []
            high_vals = []
            for y in yrs_all:
                vals = [np.interp(y, yrs, ys) for yrs, ys in series.values()]
                low_vals.append(min(vals))
                high_vals.append(max(vals))
            ax.fill_between(yrs_all, low_vals, high_vals,
                            color=col, alpha=0.25, label="Uncertainty band")

        df_c  = central_dfs.get(var, pd.DataFrame())
        sub_c = df_c[df_c["i"] == r].sort_values("year") if not df_c.empty else pd.DataFrame()
        if not sub_c.empty:
            ax.plot(sub_c["year"], sub_c[ycol],
                    color=col, linewidth=1.8, label="Central")

        lss = ["--", ":", "-."]
        for i_t, tgt in enumerate(targets):
            if tgt in series:
                yrs, ys = series[tgt]
                ax.plot(yrs, ys, color=col, linewidth=0.8,
                        linestyle=lss[i_t % len(lss)],
                        alpha=0.7, label=f"{param}→{tgt}")

        ax.set_title(r, fontsize=10, fontweight="bold")
        ax.set_xlabel("Year", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=6, loc="best")

    for idx in range(len(regs), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(
        f"[{TARGET_SCENARIO}]  {title_prefix} — sensitivity to {param}",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    return fig


def plot_sensitivity_bands_trade(central_dfs, sens_all, regions_plot, side="exp"):
    if not sens_all:
        return None

    grp_col = "i" if side == "exp" else "j"

    BAND_COLORS = {
        "sigma_imp": "#4DBBD5", "sigma_dom": "#00A087",
        "sigma_exp": "#E64B35", "eta_s":     "#F39B7F",
        "eps_d":     "#8491B4",
    }
    BAND_LABELS = {
        "sigma_imp": "σ_imp  (import subst. 3.0–8.0)",
        "sigma_dom": "σ_ces  (dom. subst. 2.0–4.0)",
        "sigma_exp": "σ_cet  (export alloc. 1.0–3.0)",
        "eta_s":     "η_s  (supply elas. 0.4–2.0)",
        "eps_d":     "ε_d  (demand elas. 0.0–0.3)",
    }

    def _agg_df(q_df):
        if q_df is None or q_df.empty:
            return pd.DataFrame()
        q = q_df[q_df["i"] != q_df["j"]].copy()
        if "quantity_Mt" not in q.columns:
            q["quantity_Mt"] = q["quantity"] / 1e6
        return (q.groupby(["year", grp_col])["quantity_Mt"].sum()
                  .reset_index().rename(columns={grp_col: "region"}))

    def _agg(dfs):
        return _agg_df(dfs.get("q_ij", pd.DataFrame()))

    regs  = list(regions_plot)
    ncols = min(4, len(regs))
    nrows = int(np.ceil(len(regs) / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.5 * ncols, 3.5 * nrows),
                             sharey=False, squeeze=False)

    for ax_idx, r in enumerate(regs):
        ax = axes[ax_idx // ncols][ax_idx % ncols]

        for param, sens_runs in sens_all.items():
            targets = sorted(sens_runs.keys())
            series  = {}
            for tgt in targets:
                agg = _agg(sens_runs[tgt])
                sub = agg[agg["region"] == r].sort_values("year")
                if not sub.empty:
                    series[tgt] = (sub["year"].values, sub["quantity_Mt"].values)
            if len(series) >= 2:
                yrs_all = sorted({y for yrs, _ in series.values() for y in yrs})
                lo = [min(np.interp(y, yrs, ys) for yrs, ys in series.values()) for y in yrs_all]
                hi = [max(np.interp(y, yrs, ys) for yrs, ys in series.values()) for y in yrs_all]
                bc = BAND_COLORS.get(param, "#AAAAAA")
                ax.fill_between(yrs_all, lo, hi, color=bc, alpha=0.30,
                                label=BAND_LABELS.get(param, param))

        agg_c = _agg(central_dfs)
        sub_c = agg_c[agg_c["region"] == r].sort_values("year")
        if not sub_c.empty:
            ax.plot(sub_c["year"], sub_c["quantity_Mt"],
                    color="black", linewidth=1.8, label="Central")

        ax.set_title(r, fontsize=10, fontweight="bold")
        ax.set_xlabel("Year", fontsize=8)
        ax.set_ylabel("Mt yr⁻¹", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=6, loc="best", frameon=False)

    for idx in range(len(regs), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    side_label = "Exports" if side == "exp" else "Imports"
    param_desc = " · ".join(BAND_LABELS[p] for p in sens_all if p in BAND_LABELS)
    fig.suptitle(
        f"Regional {side_label} — Elasticity Uncertainty Bands\n"
        f"({param_desc} · Central = solid line)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    return fig


_NATURE_COLORS = [
    "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4",
    "#91D1C2", "#7E6148", "#FF7F0E", "#9467BD", "#BCBD22", "#F7DC6F",
]

_REGION_COLOR_MAP = {r: _NATURE_COLORS[i % len(_NATURE_COLORS)]
                     for i, r in enumerate(ALL_REGIONS_ORDER)}

_NATURE_RCPARAMS = {
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":         9,
    "axes.linewidth":    0.8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "xtick.major.size":  3,
    "ytick.major.size":  3,
    "legend.frameon":    False,
}


def plot_csv_driver_trends(driver_Mt, regions_plot, df_qsc=None, proj_years=None,
                           driver_title="Exogenous Demand Input",
                           driver_source_label="Source: scenario driver",
                           scenarios_driver_dict=None):
    if driver_Mt is None and df_qsc is None and not scenarios_driver_dict:
        return None
    final_year = max(proj_years) if proj_years else 2100

    plt.rcParams.update(_NATURE_RCPARAMS)

    color_map = REGION_COLORS

    # ---- multi-scenario mode: one panel per scenario ----
    if scenarios_driver_dict and len(scenarios_driver_dict) >= 2:
        scen_items = list(scenarios_driver_dict.items())
        n_panels = len(scen_items)
        fig, axes_multi = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5),
                                       sharey=False, layout="constrained")
        if n_panels == 1:
            axes_multi = [axes_multi]
        panel_labels = list("abcdefgh")
        for idx, (ax, (scen_name, scen_driver)) in enumerate(zip(axes_multi, scen_items)):
            proj_cols = sorted(c for c in scen_driver.columns
                               if isinstance(c, int) and 2025 <= c <= final_year)
            for r in regions_plot:
                if r not in scen_driver.index:
                    continue
                yrs  = [y for y in proj_cols if np.isfinite(scen_driver.loc[r, y])]
                vals = [scen_driver.loc[r, y] for y in yrs]
                if not vals:
                    continue
                ax.plot(yrs, vals, color=color_map.get(r, "grey"), linewidth=1.6, label=r)
            ax.set_xlabel("Year", fontsize=9)
            ax.set_ylabel("Mt / yr", fontsize=9)
            ax.set_xlim(2025, final_year)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}"))
            ax.tick_params(labelsize=8)
            ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
            ax.annotate(driver_source_label, xy=(0.02, 0.02),
                        xycoords="axes fraction", fontsize=6.5, color="#666666", va="bottom")
            ax.set_title(f"({panel_labels[idx]})  H2-DRI Demand: {scen_name}",
                         fontsize=10, fontweight="bold", loc="left", pad=8)
        handles, labels_leg = axes_multi[0].get_legend_handles_labels()
        fig.legend(handles, labels_leg, loc="upper right", bbox_to_anchor=(1.02, 1.0),
                   fontsize=8, title="Region", title_fontsize=8.5,
                   frameon=False, handlelength=1.8, labelspacing=0.5)
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                             gridspec_kw={"wspace": 0.15})

    ax = axes[0]
    if driver_Mt is None:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="grey")
    else:
        proj_cols = sorted(c for c in driver_Mt.columns
                           if isinstance(c, int) and 2025 <= c <= final_year)
        for r in regions_plot:
            if r not in driver_Mt.index:
                continue
            vals = [driver_Mt.loc[r, y] for y in proj_cols if np.isfinite(driver_Mt.loc[r, y])]
            yrs  = [y for y in proj_cols if np.isfinite(driver_Mt.loc[r, y])]
            if not vals:
                continue
            ax.plot(yrs, vals, color=color_map.get(r, "grey"), linewidth=1.6, label=r)
        ax.set_xlabel("Year", fontsize=9)
        ax.set_ylabel("Mt / yr", fontsize=9)
        ax.set_xlim(2025, final_year)
        ymax = max(
            driver_Mt.loc[r, y]
            for r in regions_plot if r in driver_Mt.index
            for y in proj_cols if np.isfinite(driver_Mt.loc[r, y])
        ) * 1.08
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}"))
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
        ax.annotate(driver_source_label, xy=(0.02, 0.02),
                    xycoords="axes fraction", fontsize=6.5, color="#666666", va="bottom")
    ax.set_title(f"(a)  {driver_title}", fontsize=10, fontweight="bold",
                 loc="left", pad=8)

    ax = axes[1]
    if df_qsc is None:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="grey")
    else:
        years_b = proj_years if proj_years is not None else sorted(df_qsc["year"].unique())
        for r in regions_plot:
            sub = df_qsc[df_qsc["i"] == r].sort_values("year")
            if sub.empty:
                continue
            ax.plot(sub["year"], sub["production_Mt"],
                    color=color_map.get(r, "grey"), linewidth=1.6, label=r)
        ax.set_xlabel("Year", fontsize=9)
        ax.set_ylabel("Mt / yr", fontsize=9)
        ax.set_xlim(min(years_b), max(years_b))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}"))
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
        ax.annotate("Source: model QSC", xy=(0.02, 0.02),
                    xycoords="axes fraction", fontsize=6.5, color="#666666", va="bottom")
    ax.set_title(f"(b)  Model {ms.good_label(title=True)} Production", fontsize=10, fontweight="bold",
                 loc="left", pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(1.01, 1.0),
               fontsize=8, title="Region", title_fontsize=8.5,
               frameon=False, handlelength=1.8, labelspacing=0.5)

    fig.tight_layout(pad=0.3)
    return fig


def plot_trade_prod_demand_bubbles(
    df_qij,
    df_qsc,
    df_qdc,
    years=(2030, 2050, 2070),
    scenario_name=None,
    regions_plot=None,
    min_net_flow_mt=1.0,
    top_n_flows=18,
    title_suffix="",
    qij_green=None,
    qij_grey=None,
    qsc_green=None,
    qsc_grey=None,
):
    """production/demand bubbles plus net bilateral trade arrows."""
    if regions_plot is None:
        regions_plot = ALL_REGIONS

    regions_plot = [r for r in regions_plot if r in TRADE_BUBBLE_POSITIONS]
    if not regions_plot:
        return None

    prod_all = df_qsc[df_qsc["year"].isin(years)].copy()
    dem_all = df_qdc[df_qdc["year"].isin(years)].copy()
    flow_all = df_qij[df_qij["year"].isin(years) & (df_qij["i"] != df_qij["j"])].copy()
    if "quantity_Mt" not in flow_all.columns and "quantity" in flow_all.columns:
        flow_all["quantity_Mt"] = flow_all["quantity"] / 1e6

    def _prep_flow_layer(df):
        if df is None or df.empty:
            return pd.DataFrame()
        # Ensure required columns exist
        if not all(c in df.columns for c in ["i", "j", "year"]):
            return pd.DataFrame()
        sub = df[df["year"].isin(years) & (df["i"] != df["j"])].copy()
        if sub.empty:
            return pd.DataFrame()
        if "quantity_Mt" not in sub.columns:
            if "quantity" in sub.columns:
                sub["quantity_Mt"] = sub["quantity"] / 1e6
            else:
                # try tech-specific raw columns e.g. quantity_RES
                qty_cols = [c for c in sub.columns if c.startswith("quantity_") and not c.endswith("_Mt")]
                if qty_cols:
                    # sum across tech-specific raw columns as fallback
                    sub["quantity_Mt"] = sub[qty_cols].sum(axis=1) / 1e6
                else:
                    return pd.DataFrame()
        return sub

    # If the aggregate df_qij contains tech-specific columns (created in Excel export),
    # prefer those to build RES / fossil layers even when qij_green/qij_grey not provided.
    green_flow_all = _prep_flow_layer(qij_green)
    grey_flow_all = _prep_flow_layer(qij_grey)
    used_res_col = None
    used_fossil_col = None

    if (green_flow_all.empty and grey_flow_all.empty) and not flow_all.empty:
        # detect columns like quantity_RES_Mt / quantity_fossil_Mt or quantity_RES / quantity_fossil
        has_res_mt = "quantity_RES_Mt" in flow_all.columns
        has_fossil_mt = "quantity_fossil_Mt" in flow_all.columns
        has_res = "quantity_RES" in flow_all.columns
        has_fossil = "quantity_fossil" in flow_all.columns
        # Build per-tech dataframes if any tech-specific columns exist
        if has_res_mt or has_res or has_fossil_mt or has_fossil:
            if has_res_mt:
                used_res_col = "quantity_RES_Mt"
                green_flow_all = flow_all[[c for c in ["i", "j", "year", "quantity_RES_Mt"] if c in flow_all.columns]].rename(columns={"quantity_RES_Mt": "quantity_Mt"})
            elif has_res:
                used_res_col = "quantity_RES"
                green_flow_all = flow_all[[c for c in ["i", "j", "year", "quantity_RES"] if c in flow_all.columns]].rename(columns={"quantity_RES": "quantity_Mt"})
                if "quantity_Mt" in green_flow_all.columns:
                    green_flow_all["quantity_Mt"] = green_flow_all["quantity_Mt"] / 1e6
            if has_fossil_mt:
                used_fossil_col = "quantity_fossil_Mt"
                grey_flow_all = flow_all[[c for c in ["i", "j", "year", "quantity_fossil_Mt"] if c in flow_all.columns]].rename(columns={"quantity_fossil_Mt": "quantity_Mt"})
            elif has_fossil:
                used_fossil_col = "quantity_fossil"
                grey_flow_all = flow_all[[c for c in ["i", "j", "year", "quantity_fossil"] if c in flow_all.columns]].rename(columns={"quantity_fossil": "quantity_Mt"})
                if "quantity_Mt" in grey_flow_all.columns:
                    grey_flow_all["quantity_Mt"] = grey_flow_all["quantity_Mt"] / 1e6

    use_tech_layers = any(df is not None and not df.empty for df in [green_flow_all, grey_flow_all])
    green_supply_all = _prep_flow_layer(qsc_green)
    grey_supply_all = _prep_flow_layer(qsc_grey)

    if use_tech_layers:
        flow_layers = []
        if not grey_flow_all.empty:
            flow_layers.append(("fossil", grey_flow_all, "#555555", "#3A3A3A", 0.62))
        if not green_flow_all.empty:
            flow_layers.append(("RES", green_flow_all, "#00A087", "#0B6E5B", 0.75))
    else:
        flow_layers = [("total", flow_all, "#B3B3B3", "#7A7A7A", 0.70)]

    max_prod = prod_all["production_Mt"].max() if not prod_all.empty else 1.0
    max_dem = dem_all["q_tot_Mt"].max() if not dem_all.empty else 1.0
    max_scale_val = max(max_prod, max_dem, 1.0)

    x_vals = [TRADE_BUBBLE_POSITIONS[r][0] for r in regions_plot]
    y_vals = [TRADE_BUBBLE_POSITIONS[r][1] for r in regions_plot]
    x_min, x_max = min(x_vals) - 2.2, max(x_vals) + 2.2
    y_min, y_max = min(y_vals) - 2.0, max(y_vals) + 2.0
    radius_max = min((x_max - x_min), (y_max - y_min)) * 0.13

    def _radius(val):
        if not np.isfinite(val) or val <= 0:
            return radius_max * 0.10
        return radius_max * np.sqrt(val / max_scale_val)

    ncols = len(years)
    width_ratios = [0.85] + [1.0] * (ncols - 1) if ncols > 1 else [1.0]
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(6.8 * ncols, 8.9),
        squeeze=False,
        gridspec_kw={"width_ratios": width_ratios},
    )
    axes = axes.flatten()
    fig.subplots_adjust(wspace=0.14)

    if scenario_name:
        fig.suptitle(
            f"Future Interregional {ms.good_label(title=True)} Trade ({scenario_name}){title_suffix}",
            fontsize=16,
            fontweight="bold",
            y=0.92,
        )

    for ax, yr in zip(axes, years):
        prod_yr = (
            df_qsc[df_qsc["year"] == yr][["i", "production_Mt"]]
            .dropna()
            .drop_duplicates(subset=["i"])
            .set_index("i")["production_Mt"]
            .to_dict()
        )
        dem_yr = (
            df_qdc[df_qdc["year"] == yr][["i", "q_tot_Mt"]]
            .dropna()
            .drop_duplicates(subset=["i"])
            .set_index("i")["q_tot_Mt"]
            .to_dict()
        )

        layer_data = []
        for layer_name, layer_df, face_color, edge_color, alpha_base in flow_layers:
            sub = layer_df[layer_df["year"] == yr].copy()
            if sub.empty:
                continue
            # Robust pivot: ensure i and j present and handle unexpected shapes
            if not all(c in sub.columns for c in ["i", "j", "quantity_Mt"]):
                continue
            try:
                pivot = sub.pivot_table(index="i", columns="j", values="quantity_Mt", aggfunc="sum", fill_value=0.0)
            except Exception:
                # fallback: group and unstack safely
                pv = sub.groupby(["i", "j"])["quantity_Mt"].sum().reset_index()
                pivot = pv.pivot(index="i", columns="j", values="quantity_Mt").fillna(0.0)
            # ensure all expected region rows/cols exist
            pivot = pivot.reindex(index=regions_plot, columns=regions_plot, fill_value=0.0)
            net = pivot - pivot.T

            net_flows = []
            for i in regions_plot:
                for j in regions_plot:
                    if i >= j:
                        continue
                    val = float(net.loc[i, j])
                    if abs(val) < min_net_flow_mt:
                        continue
                    if val > 0:
                        net_flows.append((val, i, j))
                    else:
                        net_flows.append((-val, j, i))
            net_flows = sorted(net_flows, reverse=True)[:top_n_flows]
            layer_data.append((layer_name, face_color, edge_color, alpha_base, net_flows, max([f[0] for f in net_flows], default=min_net_flow_mt)))

        flow_ref_max = max((f[0] for _, _, _, _, net_flows, _ in layer_data for f in net_flows), default=min_net_flow_mt)

        # Draw wider grey/fossil flows first, then RES on top.
        for layer_name, face_color, edge_color, alpha_base, net_flows, layer_max_flow in layer_data:
            layer_offset_sign = -1 if layer_name == "fossil" else (1 if layer_name == "RES" else 0)
            for flow_mt, src, dst in reversed(net_flows):
                x1, y1 = TRADE_BUBBLE_POSITIONS[src]
                x2, y2 = TRADE_BUBBLE_POSITIONS[dst]
                src_r = _radius(prod_yr.get(src, 0.0))
                dst_r = _radius(prod_yr.get(dst, 0.0))
                dx, dy = x2 - x1, y2 - y1
                dist = max(np.hypot(dx, dy), 1e-6)
                ux, uy = dx / dist, dy / dist
                start = (x1 + ux * src_r * 0.75, y1 + uy * src_r * 0.75)
                end = (x2 - ux * dst_r * 0.95, y2 - uy * dst_r * 0.95)
                visible_len = np.hypot(end[0] - start[0], end[1] - start[1])
                rad = 0.16 if x1 < x2 else -0.16
                flow_ratio = flow_mt / flow_ref_max if flow_ref_max > 0 else 0.0
                width_scale = flow_ratio
                tail_width = 0.18 + 4.80 * width_scale
                head_width = 1.20 + 4.80 * width_scale
                head_length = 1.60 + 5.20 * width_scale

                # Offset green and fossil arrows slightly so they sit next to each other.
                # This keeps the two tech layers legible while preserving the flow direction.
                perp_x, perp_y = -uy, ux
                offset_mag = (0.12 + 0.06 * width_scale) * layer_offset_sign
                start = (start[0] + perp_x * offset_mag, start[1] + perp_y * offset_mag)
                end = (end[0] + perp_x * offset_mag, end[1] + perp_y * offset_mag)

                arrow = FancyArrowPatch(
                    start,
                    end,
                    arrowstyle=(
                        "Simple,"
                        f"head_length={head_length:.2f},"
                        f"head_width={head_width:.2f},"
                        f"tail_width={tail_width:.2f}"
                    ),
                    connectionstyle=f"arc3,rad={rad}",
                    facecolor=face_color,
                    edgecolor=edge_color,
                    linewidth=0.55 + 0.90 * width_scale,
                    alpha=alpha_base + 0.22 * width_scale,
                    mutation_scale=2.2,
                    zorder=1 if layer_name == "fossil" else 2,
                )
                ax.add_patch(arrow)
                label_t = 1.0 / 6.0
                lbl_x = start[0] + (end[0] - start[0]) * label_t
                lbl_y = start[1] + (end[1] - start[1]) * label_t
                text_rotation = np.degrees(np.arctan2(dy, dx))
                if text_rotation > 90:
                    text_rotation -= 180
                elif text_rotation < -90:
                    text_rotation += 180
                if visible_len >= radius_max * 0.95:
                    ax.text(
                        lbl_x,
                        lbl_y,
                        f"{flow_mt:.0f}",
                        fontsize=7.5,
                        ha="center",
                        va="center",
                        color=edge_color,
                        rotation=text_rotation,
                        rotation_mode="anchor",
                        path_effects=[
                            pe.withStroke(linewidth=2.5, foreground=(1, 1, 1, 0.85))
                        ],
                        zorder=3,
                    )

        active_regions = set()
        for flow_mt, src, dst in net_flows:
            active_regions.add(src)
            active_regions.add(dst)

        for reg in regions_plot:
            x, y = TRADE_BUBBLE_POSITIONS[reg]
            prod = float(prod_yr.get(reg, 0.0) or 0.0)
            dem = float(dem_yr.get(reg, 0.0) or 0.0)
            if yr == 2030 and prod < 1.0 and dem < 1.0 and reg not in active_regions:
                continue
            prod_r = _radius(prod)
            dem_r = _radius(dem)
            name_x, name_y = TRADE_BUBBLE_NAME_POSITIONS.get(reg, (x, y + 1.0))
            stats_x, stats_y = TRADE_BUBBLE_STATS_POSITIONS.get(reg, (x, y - 1.0))

            dem_circle = Circle(
                (x, y),
                dem_r,
                fill=False,
                facecolor="none",
                edgecolor="#111111",
                linewidth=1.65,
                linestyle="--",
                alpha=1.0,
                zorder=5.6,
            )
            ax.add_patch(dem_circle)

            base_color = CHORD_COLORS.get(reg, REGION_COLORS.get(reg, "#999999"))
            green_prod = 0.0
            grey_prod = 0.0
            if use_tech_layers:
                if qsc_green is not None and not qsc_green.empty:
                    green_prod = float(
                        qsc_green[(qsc_green["year"] == yr) & (qsc_green["i"] == reg)]["production_Mt"].sum()
                    )
                if qsc_grey is not None and not qsc_grey.empty:
                    grey_prod = float(
                        qsc_grey[(qsc_grey["year"] == yr) & (qsc_grey["i"] == reg)]["production_Mt"].sum()
                    )
                total_prod_layer = green_prod + grey_prod
                if total_prod_layer <= 0:
                    total_prod_layer = prod
                if total_prod_layer > 0:
                    green_share = green_prod / total_prod_layer if total_prod_layer > 0 else 0.0
                    green_angle = 360.0 * np.clip(green_share, 0.0, 1.0)
                    grey_angle = 360.0 - green_angle
                    if green_angle > 0:
                        ax.add_patch(
                            Wedge(
                                (x, y),
                                prod_r,
                                90,
                                90 + green_angle,
                                facecolor=base_color,
                                edgecolor="white",
                                linewidth=0.5,
                                alpha=0.98,
                                zorder=4,
                            )
                        )
                    if grey_angle > 0:
                        ax.add_patch(
                            Wedge(
                                (x, y),
                                prod_r,
                                90 + green_angle,
                                450,
                                facecolor=_darken_color(base_color, 0.72),
                                edgecolor="white",
                                linewidth=0.5,
                                alpha=0.98,
                                zorder=4,
                            )
                        )
                    ax.add_patch(
                        Circle(
                            (x, y),
                            prod_r,
                            facecolor="none",
                            edgecolor="white",
                            linewidth=0.9,
                            alpha=0.95,
                            zorder=4.2,
                        )
                    )
            else:
                prod_circle = Circle(
                    (x, y),
                    prod_r,
                    facecolor=base_color,
                    edgecolor="white",
                    linewidth=1.0,
                    alpha=0.95,
                    zorder=4,
                )
                ax.add_patch(prod_circle)

            label = reg
            side = -1 if x < 0 else 1
            anchor_x = x + side * (max(prod_r, dem_r) + radius_max * 0.20)
            name_x = anchor_x
            stats_x = anchor_x
            name_y = y + 0.34
            stats_y = y - 0.46
            ha = "right" if side < 0 else "left"
            ax.text(
                name_x,
                name_y,
                label,
                ha=ha,
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color="black",
                zorder=5.2,
            )
            ax.text(
                stats_x,
                stats_y,
                f"Prod: {prod:.0f} Mt\nDem: {dem:.0f} Mt",
                ha=ha,
                va="center",
                fontsize=8.3,
                fontweight="normal",
                color="black",
                zorder=5.2,
            )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(str(yr), fontsize=15, fontweight="bold", pad=10)

    prod_proxy = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#222222", markersize=7)
    dem_proxy = Circle((0, 0), radius=0.2, fill=False, edgecolor="#111111", linestyle="--", linewidth=1.0)
    green_proxy = FancyArrowPatch((0, 0), (1.0, 0), arrowstyle="Simple,head_length=8,head_width=8,tail_width=1.0",
                                  facecolor="#00A087", edgecolor="#0B6E5B", linewidth=0.8)
    grey_proxy = FancyArrowPatch((0, 0), (1.0, 0), arrowstyle="Simple,head_length=8,head_width=8,tail_width=1.0",
                                 facecolor="#555555", edgecolor="#3A3A3A", linewidth=0.8)
    green_supply_proxy = mpatches.Patch(facecolor="#00A087", edgecolor="white")
    grey_supply_proxy = mpatches.Patch(facecolor=_darken_color("#00A087", 0.72), edgecolor="white")
    legend_handles = [prod_proxy, dem_proxy]
    legend_labels = ["Production bubble", "Demand bubble"]
    if use_tech_layers:
        legend_handles.extend([green_supply_proxy, grey_supply_proxy, green_proxy, grey_proxy])
        legend_labels.extend([f"{_tech_title('RES')} supply", f"{_tech_title('fossil')} supply",
                              "RES trade", "Fossil trade"])
    else:
        legend_handles.append(grey_proxy)
        legend_labels.append(f"Net trade flow (Mt, threshold >= {min_net_flow_mt:.1f})")
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=3 if not use_tech_layers else 4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.25),
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.17, 1, 0.975])
    # Add small caption stating which q_ij columns were used for tech layers (if any)
    if use_tech_layers:
        parts = []
        if used_res_col:
            parts.append(f"RES: {used_res_col}")
        if used_fossil_col:
            parts.append(f"fossil: {used_fossil_col}")
        if parts:
            caption = " | ".join(parts)
            fig.text(0.02, 0.06, f"Columns used for tech flows: {caption}", fontsize=7.5, color="#444444")
    return fig


def plot_trade_prod_demand_bubbles_comparison(
    fdfs_with_cbam,
    fdfs_without_cbam,
    base_scenario_name,
    years=(2030, 2050, 2070),
    regions_plot=None,
    min_net_flow_mt=1.0,
    top_n_flows=18,
):
    """Create side-by-side comparison bubble plots for WITH_CBAM vs WITHOUT_CBAM scenarios."""
    if regions_plot is None:
        regions_plot = ALL_REGIONS

    regions_plot = [r for r in regions_plot if r in TRADE_BUBBLE_POSITIONS]
    if not regions_plot:
        return None

    # Extract data from both scenarios
    def _prep_data(fdfs):
        return {
            "q_ij": fdfs["q_ij"],
            "qsc": fdfs["qsc"],
            "qdc": fdfs["qdc"],
        }
    
    with_data = _prep_data(fdfs_with_cbam)
    without_data = _prep_data(fdfs_without_cbam)
    
    # Create side-by-side comparison
    fig, axes = plt.subplots(
        2, len(years),
        figsize=(6.8 * len(years), 17.8),
        gridspec_kw={"height_ratios": [1.0, 1.0], "width_ratios": [1.0] * len(years)},
    )
    
    if len(years) == 1:
        axes = axes.reshape(2, 1)
    
    fig.suptitle(
        f"CBAM Comparison: {base_scenario_name}\nWITH_CBAM vs WITHOUT_CBAM",
        fontsize=18,
        fontweight="bold",
        y=0.98,
    )
    
    # Top row: WITH_CBAM
    axes[0, 0].set_title("WITH CBAM", fontsize=12, fontweight="bold", color="#0066CC")
    # Bottom row: WITHOUT_CBAM  
    axes[1, 0].set_title("WITHOUT CBAM", fontsize=12, fontweight="bold", color="#CC0000")
    
    # For simplicity, create individual bubble plots for each scenario and year
    # This reuses the existing function but could be optimized
    for year_idx, yr in enumerate(years):
        # WITH_CBAM plot
        ax_with = axes[0, year_idx]
        _plot_single_bubble_year(
            with_data["q_ij"], with_data["qsc"], with_data["qdc"],
            yr, regions_plot, ax_with, "WITH CBAM", "#0066CC"
        )
        
        # WITHOUT_CBAM plot
        ax_without = axes[1, year_idx]
        _plot_single_bubble_year(
            without_data["q_ij"], without_data["qsc"], without_data["qdc"],
            yr, regions_plot, ax_without, "WITHOUT CBAM", "#CC0000"
        )
        
        if len(years) > 1:
            ax_with.set_title(f"{yr}", fontsize=11, fontweight="bold")
    
    plt.tight_layout()
    return fig


def _plot_single_bubble_year(df_qij, df_qsc, df_qdc, year, regions_plot, ax, title_suffix, title_color):
    """Helper function to plot a single year bubble plot on a given axis."""
    # Filter data for this year
    prod_yr = (
        df_qsc[df_qsc["year"] == year][["i", "production_Mt"]]
        .dropna()
        .drop_duplicates(subset=["i"])
        .set_index("i")["production_Mt"]
        .to_dict()
    )
    dem_yr = (
        df_qdc[df_qdc["year"] == year][["i", "q_tot_Mt"]]
        .dropna()
        .drop_duplicates(subset=["i"])
        .set_index("i")["q_tot_Mt"]
        .to_dict()
    )
    
    # Calculate net flows
    flow_yr = df_qij[df_qij["year"] == year].copy()
    net_flows = []
    for src in regions_plot:
        for dst in regions_plot:
            if src == dst:
                continue
            mask = ((flow_yr["i"] == src) & (flow_yr["j"] == dst))
            if not mask.any():
                continue
            qty = float(flow_yr.loc[mask, "quantity_Mt"].sum() if "quantity_Mt" in flow_yr.columns 
                      else flow_yr.loc[mask, "quantity"].sum() / 1e6)
            if abs(qty) >= 1.0:  # minimum threshold
                net_flows.append((qty, src, dst))
    
    net_flows.sort(key=lambda x: abs(x[0]), reverse=True)
    net_flows = net_flows[:18]  # top flows only
    
    # Calculate bubble sizes
    max_prod = max(prod_yr.get(r, 0.0) for r in regions_plot) if prod_yr else 1.0
    max_dem = max(dem_yr.get(r, 0.0) for r in regions_plot) if dem_yr else 1.0
    max_scale_val = max(max_prod, max_dem, 1.0)
    
    x_vals = [TRADE_BUBBLE_POSITIONS[r][0] for r in regions_plot]
    y_vals = [TRADE_BUBBLE_POSITIONS[r][1] for r in regions_plot]
    x_min, x_max = min(x_vals) - 2.2, max(x_vals) + 2.2
    y_min, y_max = min(y_vals) - 2.0, max(y_vals) + 2.0
    radius_max = min((x_max - x_min), (y_max - y_min)) * 0.13
    
    def _radius(val):
        if not np.isfinite(val) or val <= 0:
            return radius_max * 0.10
        return radius_max * np.sqrt(val / max_scale_val)
    
    # Plot production bubbles
    for reg in regions_plot:
        x, y = TRADE_BUBBLE_POSITIONS[reg]
        prod = float(prod_yr.get(reg, 0.0) or 0.0)
        dem = float(dem_yr.get(reg, 0.0) or 0.0)
        
        if prod > 0:
            radius = _radius(prod)
            ax.add_patch(Circle((x, y), radius, facecolor="#00A087", edgecolor="#0B6E5B", 
                             linewidth=0.6, alpha=0.75, zorder=3))
            if prod >= 5.0:
                ax.text(x, y, f"{prod:.0f}", ha="center", va="center", fontsize=8.5, 
                       fontweight="bold", color="#003322", zorder=4)
        
        if dem > 0:
            radius = _radius(dem)
            ax.add_patch(Circle((x, y), radius, facecolor="#C85A55", edgecolor="#8B3A32", 
                             linewidth=0.6, alpha=0.70, zorder=2))
            if dem >= 5.0:
                ax.text(x, y, f"{dem:.0f}", ha="center", va="center", fontsize=8.5,
                       fontweight="bold", color="#4A1A15", zorder=3)
    
    # Plot trade arrows
    for flow_mt, src, dst in net_flows:
        if src not in TRADE_BUBBLE_POSITIONS or dst not in TRADE_BUBBLE_POSITIONS:
            continue
        start = np.array(TRADE_BUBBLE_POSITIONS[src])
        end = np.array(TRADE_BUBBLE_POSITIONS[dst])
        dx, dy = end - start
        visible_len = np.hypot(dx, dy)
        if visible_len <= 0.1:
            continue
        
        # Scale arrow width by flow magnitude
        width_scale = min(1.0, np.sqrt(abs(flow_mt) / 50.0))
        head_length = max(0.4, min(1.8, 0.6 + width_scale * 0.8))
        head_width = max(0.3, min(1.6, 0.4 + width_scale * 0.6))
        tail_width = max(0.15, min(1.2, 0.25 + width_scale * 0.4))
        rad = 0.15 if dx >= 0 else -0.15
        
        face_color = "#00A087" if flow_mt > 0 else "#C85A55"
        edge_color = "#0B6E5B" if flow_mt > 0 else "#8B3A32"
        
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle=ArrowStyle(
                "Simple,"
                f"head_length={head_length:.2f},"
                f"head_width={head_width:.2f},"
                f"tail_width={tail_width:.2f}"
            ),
            connectionstyle=f"arc3,rad={rad}",
            facecolor=face_color,
            edgecolor=edge_color,
            linewidth=0.55 + 0.90 * width_scale,
            alpha=0.70 + 0.22 * width_scale,
            mutation_scale=2.2,
            zorder=1,
        )
        ax.add_patch(arrow)
        
        # Add flow label
        if visible_len >= radius_max * 0.95:
            label_t = 1.0 / 6.0
            lbl_x = start[0] + (end[0] - start[0]) * label_t
            lbl_y = start[1] + (end[1] - start[1]) * label_t
            text_rotation = np.degrees(np.arctan2(dy, dx))
            if text_rotation > 90:
                text_rotation -= 180
            elif text_rotation < -90:
                text_rotation += 180
            ax.text(
                lbl_x,
                lbl_y,
                f"{abs(flow_mt):.0f}",
                fontsize=7.5,
                ha="center",
                va="center",
                color=edge_color,
                rotation=text_rotation,
                rotation_mode="anchor",
                path_effects=[pe.withStroke(linewidth=2.5, foreground=(1, 1, 1, 0.85))],
                zorder=3,
            )
    
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.axis("off")
    
    # Add title for the year
    ax.set_title(f"{title_suffix} - {year}", fontsize=11, fontweight="bold", 
                 color=title_color, loc="left", pad=8)


def _pt(theta, r=1.0):
    return np.array([r * np.cos(theta), r * np.sin(theta)])


def _arc_verts(t1, t2, r=1.0, n=30):
    ts = np.linspace(t1, t2, n)
    return list(zip(r * np.cos(ts), r * np.sin(ts)))


REGION_CENTROIDS = {
    "CHA": (104,  35),  "EUR": ( 10,  50),  "IND": ( 78,  22),
    "USA": (-98,  38),  "JPN": (138,  36),  "REF": ( 60,  58),
    "CAZ": (133, -25),  "LAM": (-60, -15),  "MEA": ( 45,  25),
    "NEU": ( 28,  42),  "OAS": (110,   5),  "SSA": ( 25,  -5),
}

TRADE_BUBBLE_POSITIONS = {
    "USA": (-8.6,  1.6),
    "LAM": (-7.6, -4.0),
    "CAZ": (-6.2,  6.0),
    "EUR": (-1.8,  2.9),
    "NEU": ( 0.6,  6.5),
    "REF": ( 3.8,  5.6),
    "MEA": ( 1.8, -1.9),
    "SSA": ( 0.2, -5.5),
    "IND": ( 3.6,  0.8),
    "CHA": ( 7.0,  2.4),
    "JPN": ( 8.9,  6.4),
    "OAS": ( 8.9, -3.8),
}

TRADE_BUBBLE_LABEL_OFFSETS = {
    "USA": (0.0, -0.25),
    "LAM": (0.0, -0.45),
    "CAZ": (-0.2, 0.35),
    "EUR": (0.0, 0.25),
    "NEU": (0.0, 0.50),
    "REF": (0.15, 0.35),
    "MEA": (0.0, -0.20),
    "SSA": (0.0, -0.55),
    "IND": (0.0, 0.18),
    "CHA": (0.15, 0.20),
    "JPN": (0.0, 0.45),
    "OAS": (0.0, -0.35),
}

TRADE_BUBBLE_NAME_POSITIONS = {
    "USA": (-8.6, 2.55),
    "LAM": (-7.6, -2.70),
    "CAZ": (-6.4, 7.25),
    "EUR": (-1.8, 4.15),
    "NEU": (0.4, 7.75),
    "REF": (4.0, 6.90),
    "MEA": (1.8, -0.45),
    "SSA": (0.2, -4.25),
    "IND": (3.6, 2.05),
    "CHA": (7.2, 4.35),
    "JPN": (9.0, 7.65),
    "OAS": (8.9, -2.45),
}

TRADE_BUBBLE_STATS_POSITIONS = {
    "USA": (-8.6, 1.70),
    "LAM": (-7.6, -3.20),
    "CAZ": (-6.4, 6.55),
    "EUR": (-1.8, 3.40),
    "NEU": (0.4, 6.95),
    "REF": (4.0, 6.10),
    "MEA": (1.8, -1.05),
    "SSA": (0.2, -4.95),
    "IND": (3.6, 1.35),
    "CHA": (7.2, 3.40),
    "JPN": (9.0, 6.90),
    "OAS": (8.9, -3.10),
}

ALL_REGIONS = ALL_REGIONS_ORDER

CHORD_COLORS = {
    "CAZ": "#4E79A7", "CHA": "#E15759", "EUR": "#59A14F",
    "IND": "#F28E2B", "JPN": "#B07AA1", "LAM": "#76B7B2",
    "MEA": "#FF9DA7", "NEU": "#9C755F", "OAS": "#BAB0AC",
    "REF": "#EDC948", "SSA": "#D37295", "USA": "#499894",
}


def draw_chord_diagram(ax, mat, labels, colors, title="",
                       gap_deg=2.5, radius=1.0, arc_w=0.09,
                       min_flow_Mt=0.5, ctrl_r=0.05, fontsize=14):
    """mat[i,j] = trade flow from i (exporter) to j (importer) in Mt/yr."""
    n = len(labels)

    out_vol = mat.sum(axis=1)
    in_vol  = mat.sum(axis=0)
    total_per_reg = out_vol + in_vol
    total_all = total_per_reg.sum()

    if not np.isfinite(total_all) or total_all <= 0:
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(0, 0.08, "No trade flows", ha="center", va="center",
                fontsize=13, fontweight="bold", color="#666666")
        ax.text(0, -0.08, f"threshold >= {min_flow_Mt:.1f} Mt", ha="center", va="center",
                fontsize=10, color="#888888")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
        return

    gap       = np.radians(gap_deg)
    available = 2 * np.pi - gap * n
    scale     = available / total_all
    arc_size  = total_per_reg * scale

    starts = np.zeros(n)
    ends   = np.zeros(n)
    cur    = np.pi / 2
    for i in range(n):
        starts[i] = cur
        ends[i]   = cur + arc_size[i]
        cur = ends[i] + gap

    out_cur = starts.copy()
    in_cur  = ends.copy()

    src_seg = {}
    tgt_seg = {}

    for i in range(n):
        for j in range(n):
            if i == j or mat[i, j] < min_flow_Mt:
                continue
            rv = mat[i, j] * scale
            src_seg[(i, j)] = (out_cur[i], out_cur[i] + rv)
            out_cur[i] += rv
            tgt_seg[(i, j)] = (in_cur[j] - rv, in_cur[j])
            in_cur[j] -= rv

    flows = [(mat[i, j], i, j) for (i, j) in src_seg]
    flows.sort(reverse=True)

    for vol, i, j in flows:
        a1, a2 = src_seg[(i, j)]
        b1, b2 = tgt_seg[(i, j)]

        n_arc = max(8, int(abs(a2 - a1) / (2 * np.pi) * 120))
        arc1  = _arc_verts(a1, a2, radius, n_arc)
        arc2  = _arc_verts(b2, b1, radius, n_arc)

        p_a2 = _pt(a2, radius)
        p_b2 = _pt(b2, radius)
        p_b1 = _pt(b1, radius)
        p_a1 = _pt(a1, radius)

        ctrl1 = _pt((a2 + b2) / 2, ctrl_r)
        ctrl2 = _pt((b1 + a1) / 2, ctrl_r)

        verts, codes = [], []

        for k, p in enumerate(arc1):
            verts.append(p)
            codes.append(MPath.MOVETO if k == 0 else MPath.LINETO)

        verts += [tuple(ctrl1), tuple(p_b2)]
        codes += [MPath.CURVE3, MPath.CURVE3]

        for p in arc2[1:]:
            verts.append(p)
            codes.append(MPath.LINETO)

        verts += [tuple(ctrl2), tuple(p_a1)]
        codes += [MPath.CURVE3, MPath.CURVE3]

        verts.append(verts[0])
        codes.append(MPath.CLOSEPOLY)

        alpha = np.clip(0.15 + vol / (mat.max() + 1e-9) * 0.55, 0.15, 0.70)
        patch = PathPatch(MPath(verts, codes),
                          facecolor=colors[i], edgecolor="none", alpha=alpha, zorder=1)
        ax.add_patch(patch)

    r_out = radius + arc_w

    for i, reg in enumerate(labels):
        t1, t2 = starts[i], ends[i]
        n_seg  = max(20, int(abs(t2 - t1) / (2 * np.pi) * 200))
        outer  = _arc_verts(t1, t2, r_out, n_seg)
        inner  = _arc_verts(t2, t1, radius, n_seg)
        xs = [p[0] for p in outer + inner] + [outer[0][0]]
        ys = [p[1] for p in outer + inner] + [outer[0][1]]
        ax.fill(xs, ys, color=colors[i], zorder=3, linewidth=0)

        mid_a = (t1 + t2) / 2
        deg   = np.degrees(mid_a)
        if np.cos(mid_a) >= 0:
            rot, ha = deg, "left"
        else:
            rot, ha = deg + 180, "right"

        lr  = r_out + 0.11
        lx, ly = lr * np.cos(mid_a), lr * np.sin(mid_a)
        ax.text(lx, ly, reg, ha=ha, va="center",
                fontsize=12, fontweight="bold",
                rotation=rot, rotation_mode="anchor",
                color=colors[i])

    label_threshold = mat.max() * 0.10 if mat.max() > 0 else 1.0
    for vol, i, j in flows:
        if vol < label_threshold:
            continue
        a1, a2 = src_seg[(i, j)]
        b1, b2 = tgt_seg[(i, j)]
        src_mid = (a1 + a2) / 2
        tgt_mid = (b1 + b2) / 2
        lbl_angle = 0.85 * src_mid + 0.15 * tgt_mid
        lbl_r = 0.72
        lx = lbl_r * np.cos(lbl_angle)
        ly = lbl_r * np.sin(lbl_angle)
        ax.text(lx, ly, f"{vol:.1f}",
                ha="center", va="center", fontsize=8,
                color="white", fontweight="bold",
                bbox=dict(facecolor=colors[i], alpha=0.72,
                          edgecolor="none", pad=1.2, boxstyle="round,pad=0.2"),
                zorder=10)

    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)


def plot_scenarios_supply_trends(scenarios_dfs, regions_plot, proj_years=None, title_suffix=""):
    """QSC supply output by region over time — one panel per scenario.

    Layout mirrors plot_csv_driver_trends with scenarios_driver_dict.
    """
    if not scenarios_dfs:
        return None

    final_year = max(proj_years) if proj_years else 2100

    plt.rcParams.update(_NATURE_RCPARAMS)

    color_map = REGION_COLORS

    scen_items = list(scenarios_dfs.items())
    n_panels = len(scen_items)
    panel_labels = list("abcdefgh")

    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5),
                             sharey=False, layout="constrained")
    if n_panels == 1:
        axes = [axes]

    for idx, (ax, (scen_name, fdfs)) in enumerate(zip(axes, scen_items)):
        df_qsc = fdfs.get("qsc", pd.DataFrame())
        for r in regions_plot:
            sub = df_qsc[df_qsc["i"] == r].sort_values("year")
            if sub.empty:
                continue
            yrs  = sub["year"].values
            vals = sub["production_Mt"].values
            mask = (yrs >= 2025) & (yrs <= final_year)
            if mask.sum() < 2:
                continue
            ax.plot(yrs[mask], vals[mask],
                    color=color_map.get(r, "grey"), linewidth=1.6, label=r)

        ax.set_xlabel("Year", fontsize=9)
        ax.set_ylabel("Mt / yr", fontsize=9)
        ax.set_xlim(2025, final_year)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}"))
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
        ax.annotate("Source: model QSC", xy=(0.02, 0.02),
                    xycoords="axes fraction", fontsize=6.5, color="#666666", va="bottom")
        ax.set_title(f"({panel_labels[idx]})  {ms.good_label(title=True)} Supply: {scen_name}{title_suffix}",
                     fontsize=10, fontweight="bold", loc="left", pad=8)

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper right", bbox_to_anchor=(1.02, 1.0),
               fontsize=8, title="Region", title_fontsize=8.5,
               frameon=False, handlelength=1.8, labelspacing=0.5)
    return fig


def plot_remind_dri_shares(remind_dri_df, regions=("IND", "SSA"),
                           scenarios=("PkBudg650", "PkBudg1000"),
                           year_range=(2025, 2070)):
    """Stacked-area chart of DRI / Scrap / BF-BOF shares from REMIND input data.

    Layout: len(regions) rows × len(scenarios) columns.
    """
    if remind_dri_df is None or remind_dri_df.empty:
        return None

    year_col = "Year" if "Year" in remind_dri_df.columns else "year"
    region_col = "remind_region" if "remind_region" in remind_dri_df.columns else "region"

    df = remind_dri_df[
        (remind_dri_df["scenario"].isin(scenarios)) &
        (remind_dri_df[region_col].isin(regions)) &
        (remind_dri_df[year_col] >= year_range[0]) &
        (remind_dri_df[year_col] <= year_range[1])
    ].copy()

    if df.empty:
        print("  [WARN] plot_remind_dri_shares: no data for requested filters")
        return None

    TECH_COLORS = {
        "BF-BOF":  "#7E6148",
        "Scrap/EAF": "#4DBBD5",
        "H2-DRI":  "#00A087",
    }
    share_cols = ["BF_BOF_Share", "SCRAP_Share", "DRI_Share"]
    tech_labels = ["BF-BOF", "Scrap/EAF", "H2-DRI"]

    plt.rcParams.update(_NATURE_RCPARAMS)

    nrows, ncols = len(regions), len(scenarios)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows),
                             sharex=False, sharey=True,
                             layout="constrained")
    if nrows == 1:
        axes = axes[np.newaxis, :]
    if ncols == 1:
        axes = axes[:, np.newaxis]

    panel_labels = [chr(ord("a") + i) for i in range(nrows * ncols)]

    for col_idx, scen in enumerate(scenarios):
        df_scen = df[df["scenario"] == scen]
        for row_idx, reg in enumerate(regions):
            ax = axes[row_idx, col_idx]
            sub = df_scen[df_scen[region_col] == reg].sort_values(year_col)

            if sub.empty:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, color="grey")
            else:
                yrs = sub[year_col].values
                xs = np.arange(len(yrs))
                bottoms = np.zeros(len(yrs))
                bar_width = 0.65
                for col, label in zip(share_cols, tech_labels):
                    vals = sub[col].values * 100
                    ax.bar(xs, vals, bottom=bottoms, width=bar_width,
                           label=label, color=TECH_COLORS[label], alpha=0.88,
                           edgecolor="white", linewidth=0.4)
                    bottoms += vals
                ax.set_xlim(-0.6, len(yrs) - 0.4)
                ax.set_ylim(0, 105)
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
                ax.set_xticks(xs)
                ax.set_xticklabels(yrs, rotation=45, ha="right")
                ax.tick_params(labelsize=8)
                ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

            plabel = panel_labels[row_idx * ncols + col_idx]
            ax.text(-0.06, 1.06, plabel, transform=ax.transAxes,
                    fontsize=11, fontweight="bold", va="top", ha="left")
            ax.set_title(f"{reg} — {scen}", fontsize=10, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.set_ylabel("Share of primary steel (%)", fontsize=9)
            if row_idx == nrows - 1:
                ax.set_xlabel("Year", fontsize=9)

    handles = [mpatches.Patch(color=TECH_COLORS[t], label=t, alpha=0.88)
               for t in tech_labels]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"REMIND Steel Route Shares — {' & '.join(regions)}",
                 fontsize=11, fontweight="bold")
    return fig


def plot_steel_supply_curves_2030(curve_fits, year: int = 2030):
    """Plot steel supply curves for each model region at the given anchor year.

    Builds a SupplyCurve per region (whatever functional form the data-pipeline fit --
    exponential, power, linear, log-linear; see src/supply_curves.py) and evaluates it
    generically via SupplyCurve.evaluate(), rather than assuming every region uses the
    exponential form. `curve_fits` (e.g. FutureRawInputs.hbi_exp_curve_fits) now carries
    every fit_model per region/year, not just "exp" -- pick one row per region here
    (preferring "exp" when available, for continuity with this plot's historical look),
    since this is a diagnostic plot, not the solver's authoritative dispatch.
    """
    if curve_fits is None or curve_fits.empty:
        return None

    target_rows = curve_fits[curve_fits["year"] == year].copy()
    if target_rows.empty:
        fallback_yr = curve_fits["year"].min()
        target_rows = curve_fits[curve_fits["year"] == fallback_yr].copy()
    if target_rows.empty:
        return None

    target_rows = target_rows[target_rows["fit_model"].isin(registered_fit_models())].copy()
    if target_rows.empty:
        return None
    target_rows["_fit_priority"] = (target_rows["fit_model"] != "exp").astype(int)
    target_rows = (
        target_rows.sort_values("_fit_priority")
        .drop_duplicates(subset=["region"], keep="first")
    )

    plt.rcParams.update(_NATURE_RCPARAMS)

    color_map = _REGION_COLOR_MAP

    fig, ax = plt.subplots(figsize=(9, 5))
    price_ceiling = 1500.0

    for _, row in target_rows.iterrows():
        reg = row["region"]
        try:
            curve = build_curve_from_fit_row(row, price_scale=ms.HBI_CURVE_COST_TO_MODEL_PRICE)
        except (ValueError, KeyError):
            continue  # incomplete fit row for this region -- skip rather than crash a plot

        q_min = float(row["min_supply_Mt"]) if pd.notna(row.get("min_supply_Mt")) else 0.01
        q_max = float(row["max_supply_Mt"]) if pd.notna(row.get("max_supply_Mt")) else 200.0
        q_vals = np.linspace(max(q_min, 0.01), max(q_max, 5.0), 400)
        p_vals = np.array([curve.evaluate(qty_mt=q) for q in q_vals])

        mask   = p_vals <= price_ceiling
        if mask.sum() < 2:
            continue
        ax.plot(q_vals[mask], p_vals[mask],
                color=color_map.get(reg, "grey"), linewidth=1.8,
                label=reg)

    ax.set_xlabel("Steel Supply  (Mt/yr)", fontsize=10)
    ax.set_ylabel("Price  (EUR/t)", fontsize=10)
    ax.set_title(f"Steel Supply Curves  ({year})",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.5)
    _add_region_legend(ax)
    fig.tight_layout(rect=[0, 0, 0.78, 1])
    return fig


def plot_elasticity_supply_curves(base_levels, eta, regions=None):
    """Plot the isoelastic supply curve of every region, for a good with no fitted curves.

    Plastics has no equivalent of steel's TRACE/GSCT/Steel-IQ fits, so the model gives
    each region a supply_curves.ElasticitySupplyCurve anchored at its own calibrated
    base-year point (see projection.build_plastics_supply_curve_drivers):

        qsc = QSC0 * ((price - carbon_price) / PD0) ** eta

    This plot is the curve behind that assumption. It is drawn on the same axes as
    plot_steel_supply_curves_2030 (quantity on x, price on y) for comparability, which
    means inverting the relation analytically -- the curve itself is qty_of_price:

        price = PD0 * (Q / QSC0) ** (1 / eta)

    A marker sits on each region's anchor point (QSC0, PD0): every curve passes through
    its own base point by construction, so the spread between curves is the calibrated
    price gap between regions, and `eta` alone sets their common curvature.

    Parameters
        base_levels (dict): Calibrated base-year levels; needs "PD0" (EUR/t) and
            "QSC0" (tonnes) -- i.e. the validation cache's base levels.
        eta (float): Supply price elasticity actually used for the run (elasticities["eta_s"]).
        regions (list[str], optional): Regions to draw. Defaults to every region present
            in both PD0 and QSC0.

    Returns
        matplotlib.figure.Figure or None: None when no region has a usable base point.
    """
    pd0_all = (base_levels or {}).get("PD0", {})
    qsc0_all = (base_levels or {}).get("QSC0", {})
    regs = [r for r in (regions or sorted(qsc0_all)) if r in pd0_all and r in qsc0_all]
    regs = [r for r in regs if float(qsc0_all[r]) > 0 and float(pd0_all[r]) > 0]
    if not regs or not eta:
        return None

    plt.rcParams.update(_NATURE_RCPARAMS)
    fig, ax = plt.subplots(figsize=(9, 5))

    # Span a generous factor around each base point so the curvature is visible; with
    # eta ~ 2 a doubling of quantity is only a ~40% price rise, so a wide quantity
    # range is what makes the elasticity legible.
    q_lo_factor, q_hi_factor = 0.4, 2.0
    inv_eta = 1.0 / float(eta)

    for reg in regs:
        q0_mt = float(qsc0_all[reg]) / ms.Q_SCALE
        p0 = float(pd0_all[reg])
        q_vals = np.linspace(q0_mt * q_lo_factor, q0_mt * q_hi_factor, 300)
        p_vals = p0 * (q_vals / q0_mt) ** inv_eta
        color = _REGION_COLOR_MAP.get(reg, "grey")
        ax.plot(q_vals, p_vals, color=color, linewidth=1.8, label=reg)
        ax.plot([q0_mt], [p0], marker="o", markersize=4.5, color=color,
                markeredgecolor="white", markeredgewidth=0.6, zorder=5)

    good_title = ms.good_label(title=True)
    ax.set_xlabel(f"{good_title} Supply  (Mt/yr)", fontsize=10)
    ax.set_ylabel("Price  (EUR/t)", fontsize=10)
    ax.set_title(f"{good_title} Supply Curves  (isoelastic, \u03b7 = {float(eta):g})",
                 fontsize=11, fontweight="bold")
    ax.text(0.01, -0.16,
            "Each curve is anchored at its region's calibrated base point (marker): "
            "price = PD0 \u00b7 (Q / QSC0)$^{1/\eta}$",
            transform=ax.transAxes, fontsize=8, color="#444444")
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.5)
    _add_region_legend(ax)
    fig.tight_layout(rect=[0, 0, 0.78, 1])
    return fig


def generate_future_figures(
    scenarios_dfs,
    sensitivity_results,
    proj_years_avail,
    regions,
    output_dir,
    cache_file,
    fab_file,
    region_csv,
    geojson_cache,
    model_variant,
    target_scenario,
    steel_exp_curve_fits=None,
    supply_base_levels=None,
    supply_eta=None,
):
    """Orchestrate all future-visualization outputs and save to disk."""
    global MODEL_VARIANT, TARGET_SCENARIO, ALL_REGIONS
    MODEL_VARIANT = model_variant
    TARGET_SCENARIO = target_scenario
    ALL_REGIONS = [r for r in ALL_REGIONS_ORDER if r in regions]
    all_regions = ALL_REGIONS
    final_year = max(proj_years_avail) if proj_years_avail else 2100
    mid_year = 2050 if final_year >= 2050 else final_year
    early_map_year = 2035 if final_year >= 2035 else final_year

    driver_demand_Mt = None
    central_dfs = next(iter(scenarios_dfs.values()))
    if "drivers" in central_dfs and not central_dfs["drivers"].empty:
        try:
            driver_demand_Mt = central_dfs["drivers"].pivot(
                index="region", columns="year", values="exog_qdc_Mt"
            ).sort_index(axis=1)
            print(
                f"Loaded scenario demand driver: {len(driver_demand_Mt)} regions, "
                f"years {driver_demand_Mt.columns.min()}–{driver_demand_Mt.columns.max()}"
            )
        except Exception as exc:
            print(f"  [WARN] Could not build scenario demand driver grid: {exc}")

    if driver_demand_Mt is None:
        try:
            fab_raw = pd.read_parquet(fab_file)
            driver_demand_Mt = fab_raw.pivot(index="region", columns="Time", values="value_mt")
            driver_demand_Mt.columns = [int(c) for c in driver_demand_Mt.columns]
            print(
                f"Loaded fabrication data: {len(driver_demand_Mt)} regions, "
                f"years {driver_demand_Mt.columns.min()}–{driver_demand_Mt.columns.max()}"
            )
        except Exception as exc:
            print(f"  [WARN] Could not load fabrication data: {exc}")
            driver_demand_Mt = None

    forming_prd_Mt = None

    print(f"Loading historical trade data from {cache_file} ...")
    try:
        with open(cache_file, "rb") as fh:
            hist_cache = pickle.load(fh)
        hist_q_raw = hist_cache["dfs"]["q_fixed"][["i", "j", "obs_q", "t"]].copy()
        hist_q_raw = hist_q_raw.rename(columns={"obs_q": "quantity", "t": "year"})
        hist_q_raw["quantity_Mt"] = hist_q_raw["quantity"] / 1e6
        print(f"  Historical years: {sorted(hist_q_raw['year'].unique())}")
    except Exception as exc:
        print(f"  [WARN] Could not load historical data: {exc}")
        hist_q_raw = None

    print("\nGenerating scenario plots ...")
    
    # Process scenarios
    for scen_name, fdfs in scenarios_dfs.items():
        print(f"\n  Scenario: {scen_name}")

        def _prep_trade_df(df, tech=None):
            out = _tech_filter(df, tech)
            if out.empty:
                return out
            if "quantity_Mt" not in out.columns:
                qty_col = "quantity_e" if "quantity_e" in out.columns else "quantity"
                out = _add_million_columns(out, qty_col, "quantity_Mt")
            return out

        def _prep_supply_df(df, tech=None):
            out = _tech_filter(df, tech)
            if out.empty:
                return out
            if "region" in out.columns and "i" not in out.columns:
                out = out.rename(columns={"region": "i"})
            if "production_Mt" not in out.columns:
                prod_col = "production_e" if "production_e" in out.columns else "production"
                out = _add_million_columns(out, prod_col, "production_Mt")
            return out

        def _prep_price_df(df, tech=None, price_col="price_dom_e", out_col="price_dom"):
            out = _tech_filter(df, tech)
            if out.empty:
                return out
            if "region" in out.columns and "i" not in out.columns:
                out = out.rename(columns={"region": "i"})
            if out_col not in out.columns and price_col in out.columns:
                out = out.rename(columns={price_col: out_col})
            return out

        def _save_vertical_combo(path, figures, dpi=200):
            combo = _stack_figures_vertical(figures)
            if combo is None:
                print(f"    Skipped: {path.name} (no data)")
                return
            combo.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close(combo)
            for fig in figures:
                if fig is not None:
                    plt.close(fig)
            print(f"    Saved: {path}")

        tech_data = {}
        for tech in ("RES", "fossil"):
            tech_data[tech] = {
                "label": _tech_title(tech),
                "trade": _prep_trade_df(fdfs.get("q_ij_e"), tech),
                "qsc": _prep_supply_df(fdfs.get("qsc_e"), tech),
                "qd": _tech_filter(fdfs.get("qd_e"), tech),
                "qm": _tech_filter(fdfs.get("qm_e"), tech),
                "qdc": _build_tech_demand_df(fdfs.get("qd_e"), fdfs.get("qm_e"), tech),
                "pd": _prep_price_df(fdfs.get("pd_e"), tech, price_col="price_dom_e", out_col="price_dom"),
                "pm": _prep_price_df(fdfs.get("pm_e"), tech, price_col="price_imp_e", out_col="price_imp"),
                "psc": _prep_price_df(fdfs.get("psc_e"), tech, price_col="price_supply_e", out_col="price_supply"),
            }

            if not tech_data[tech]["qd"].empty:
                tech_data[tech]["qd"] = tech_data[tech]["qd"].rename(columns={"region": "i", "q_dom_e": "q_dom"})
                if "q_dom_Mt" not in tech_data[tech]["qd"].columns and "q_dom" in tech_data[tech]["qd"].columns:
                    tech_data[tech]["qd"] = _add_million_columns(tech_data[tech]["qd"], "q_dom", "q_dom_Mt")
            if not tech_data[tech]["qm"].empty:
                tech_data[tech]["qm"] = tech_data[tech]["qm"].rename(columns={"region": "i", "q_imp_e": "q_imp"})
                if "q_imp_Mt" not in tech_data[tech]["qm"].columns and "q_imp" in tech_data[tech]["qm"].columns:
                    tech_data[tech]["qm"] = _add_million_columns(tech_data[tech]["qm"], "q_imp", "q_imp_Mt")

        split_tech_mode = all(
            not tech_data[tech]["trade"].empty and not tech_data[tech]["qsc"].empty
            for tech in ("RES", "fossil")
        )

        green = tech_data["RES"]
        grey = tech_data["fossil"]

        if split_tech_mode:
            consumption_fig = _stack_figures_vertical([
                plot_consumption(fdfs["qdc"], all_regions),
                plot_consumption(green["qdc"], all_regions, title_suffix=f" — {green['label']}"),
                plot_consumption(grey["qdc"], all_regions, title_suffix=f" — {grey['label']}"),
            ])
        else:
            consumption_fig = plot_consumption(fdfs["qdc"], all_regions)
        if consumption_fig is not None:
            path = output_dir / f"Future_{scen_name}_Consumption.png"
            consumption_fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(consumption_fig)
            print(f"    Saved: {path}")

        if split_tech_mode:
            prices_fig = _stack_figures_vertical([
                plot_all_prices(fdfs["pdc"], fdfs["pd"], fdfs["pm"], all_regions, df_psc=fdfs.get("psc"), df_pe=fdfs.get("pe")),
                plot_tech_prices(green["pd"], green["pm"], green["psc"], all_regions, tech_label=f" — {green['label']}"),
                plot_tech_prices(grey["pd"], grey["pm"], grey["psc"], all_regions, tech_label=f" — {grey['label']}"),
            ])
        else:
            prices_fig = plot_all_prices(fdfs["pdc"], fdfs["pd"], fdfs["pm"], all_regions, df_psc=fdfs.get("psc"), df_pe=fdfs.get("pe"))
        if prices_fig is not None:
            path = output_dir / f"Future_{scen_name}_AllPrices.png"
            prices_fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(prices_fig)
            print(f"    Saved: {path}")

        if split_tech_mode:
            imp_fig = _stack_figures_vertical([
                plot_import_penetration(fdfs["qd"], fdfs["qm"], all_regions),
                plot_import_penetration(green["qd"], green["qm"], all_regions, title_suffix=f" — {green['label']}"),
                plot_import_penetration(grey["qd"], grey["qm"], all_regions, title_suffix=f" — {grey['label']}"),
            ])
        else:
            imp_fig = plot_import_penetration(fdfs["qd"], fdfs["qm"], all_regions)
        if imp_fig is not None:
            path = output_dir / f"Future_{scen_name}_ImportPenetration.png"
            imp_fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(imp_fig)
            print(f"    Saved: {path}")

        if split_tech_mode:
            stack_fig = _stack_figures_vertical([
                plot_stacked_imports_exports(fdfs["q_ij"], regions_plot=all_regions, df_hist_qij=None),
                plot_stacked_imports_exports(green["trade"], regions_plot=all_regions, title_suffix=f" — {green['label']}"),
                plot_stacked_imports_exports(grey["trade"], regions_plot=all_regions, title_suffix=f" — {grey['label']}"),
            ])
        else:
            stack_fig = plot_stacked_imports_exports(fdfs["q_ij"], regions_plot=all_regions, df_hist_qij=None)
        if stack_fig is not None:
            path = output_dir / f"Future_{scen_name}_StackedImportExport.png"
            stack_fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(stack_fig)
            print(f"    Saved: {path}")

        map_years = _pick_display_years(
            fdfs["q_ij"]["year"].unique(),
            preferred=(2025, early_map_year, mid_year, final_year),
            max_years=4,
        )
        if split_tech_mode:
            flow_fig = _stack_figures_vertical([
                plot_trade_flow_map(fdfs["q_ij"], fdfs["qsc"], years=map_years, region_csv=region_csv, geojson_cache=geojson_cache),
                plot_trade_flow_map(green["trade"], green["qsc"], years=map_years, region_csv=region_csv, geojson_cache=geojson_cache, title_suffix=f" — {green['label']}"),
                plot_trade_flow_map(grey["trade"], grey["qsc"], years=map_years, region_csv=region_csv, geojson_cache=geojson_cache, title_suffix=f" — {grey['label']}"),
            ])
        else:
            flow_fig = plot_trade_flow_map(fdfs["q_ij"], fdfs["qsc"], years=map_years, region_csv=region_csv, geojson_cache=geojson_cache)
        if flow_fig is not None:
            path = output_dir / f"Future_{scen_name}_FlowMap.png"
            flow_fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(flow_fig)
            print(f"    Saved: {path}")

        zoom_years = _pick_display_years(
            fdfs["q_ij"]["year"].unique(), preferred=(mid_year, final_year), max_years=2
        )
        if split_tech_mode:
            flow_zoom_fig = _stack_figures_vertical([
                plot_trade_flow_map(fdfs["q_ij"], fdfs["qsc"], years=zoom_years, ncols=1, region_csv=region_csv, geojson_cache=geojson_cache),
                plot_trade_flow_map(green["trade"], green["qsc"], years=zoom_years, ncols=1, region_csv=region_csv, geojson_cache=geojson_cache, title_suffix=f" — {green['label']}"),
                plot_trade_flow_map(grey["trade"], grey["qsc"], years=zoom_years, ncols=1, region_csv=region_csv, geojson_cache=geojson_cache, title_suffix=f" — {grey['label']}"),
            ])
        else:
            flow_zoom_fig = plot_trade_flow_map(fdfs["q_ij"], fdfs["qsc"], years=zoom_years, ncols=1, region_csv=region_csv, geojson_cache=geojson_cache)
        if flow_zoom_fig is not None:
            path = output_dir / ("Future_{}_FlowMap_{}.png".format(
                scen_name, "_".join(str(y) for y in zoom_years) or "no_years"))
            flow_zoom_fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(flow_zoom_fig)
            print(f"    Saved: {path}")

        bubble_years = _pick_display_years(
            fdfs["q_ij"]["year"].unique(), preferred=(2030, 2050, final_year)
        )
        bubble_fig = plot_trade_prod_demand_bubbles(
            fdfs["q_ij"],
            fdfs["qsc"],
            fdfs["qdc"],
            years=bubble_years,
            scenario_name=scen_name,
            regions_plot=all_regions,
            min_net_flow_mt=1.0,
            qij_green=green["trade"],
            qij_grey=grey["trade"],
            qsc_green=green["qsc"],
            qsc_grey=grey["qsc"],
        )
        if bubble_fig is not None:
            path = output_dir / f"Future_{scen_name}_TradeBubbleSummary.png"
            bubble_fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(bubble_fig)
            print(f"    Saved: {path}")

        if scen_name == "QDC_Fab":
            qsc_vs_forming = plot_qsc_vs_forming(fdfs["qsc"], forming_prd_Mt, all_regions, sensitivity_results=sensitivity_results)
            if qsc_vs_forming is not None:
                path = output_dir / f"Future_{scen_name}_QSC_vs_Forming.png"
                qsc_vs_forming.savefig(path, dpi=200, bbox_inches="tight")
                plt.close(qsc_vs_forming)
                print(f"    Saved: {path}")

        if sensitivity_results:
            first_param = next(iter(sensitivity_results))
            first_sorted = sorted(sensitivity_results[first_param].keys())
            mid_dfs_comb = sensitivity_results[first_param][first_sorted[len(first_sorted) // 2]]

            trade_params = ["sigma_imp", "sigma_dom", "sigma_exp"]
            sd_params = ["eta_s", "eps_d"]
            sens_trade = {p: sensitivity_results[p] for p in trade_params if p in sensitivity_results}
            sens_sd = {p: sensitivity_results[p] for p in sd_params if p in sensitivity_results}

            for group_name, sens_grp in [("TradeElast", sens_trade), ("SupDemElast", sens_sd)]:
                for side in ("exp", "imp"):
                    label = "Exports" if side == "exp" else "Imports"
                    fig_sens = plot_sensitivity_bands_trade(mid_dfs_comb, sens_grp, regions_plot=all_regions, side=side)
                    if fig_sens is None:
                        continue
                    path = output_dir / f"Future_{scen_name}_Sensitivity_Combined_{group_name}_{label}.png"
                    fig_sens.savefig(path, dpi=200, bbox_inches="tight")
                    plt.close(fig_sens)
                    print(f"    Saved: {path}")

    # Build per-scenario H2-DRI demand drivers for multi-scenario comparison panel
    all_scenario_drivers = {}
    for _sn, _fdfs in scenarios_dfs.items():
        if "drivers" in _fdfs and not _fdfs["drivers"].empty:
            try:
                _drv = _fdfs["drivers"].pivot(
                    index="region", columns="year", values="exog_qdc_Mt"
                ).sort_index(axis=1)
                all_scenario_drivers[_sn] = _drv
            except Exception:
                pass

    fig_drivers = plot_csv_driver_trends(
        driver_demand_Mt,
        all_regions,
        df_qsc=central_dfs["qsc"],
        proj_years=proj_years_avail,
        driver_title=("H2-DRI Demand by Scenario" if ms.GOOD == "steel"
                      else f"{ms.good_label(title=True)} Demand by Scenario"),
        driver_source_label=("Source: fabrication demand × REMIND DRI share"
                             if ms.GOOD == "steel"
                             else "Source: fabrication demand (remind-mfa)"),
        scenarios_driver_dict=all_scenario_drivers if len(all_scenario_drivers) >= 2 else None,
    )
    if fig_drivers is not None:
        path = output_dir / f"CSV_Drivers_{ms.good_label(title=True)}_Demand_Supply.png"
        fig_drivers.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig_drivers)
        print(f"  Saved: {path}")

    print("\nGenerating chord diagrams ...")
    central_qij = next(iter(scenarios_dfs.values()))["q_ij"]
    chord_years = _pick_display_years(
        central_qij["year"].unique(), preferred=(2025, mid_year, final_year)
    )
    if not chord_years:
        # Nothing solved at all: keep the old behaviour of drawing a single (empty)
        # panel rather than skipping, so this figure -- and, more importantly, the
        # figures generated after it -- still get produced.
        chord_years = (final_year,)
    reg_list = regions
    chord_colors_list = [CHORD_COLORS[r] for r in reg_list]
    reg_idx = {r: i for i, r in enumerate(reg_list)}

    fig_chord, axes_chord = plt.subplots(1, len(chord_years), figsize=(7 * len(chord_years), 8))
    fig_chord.patch.set_facecolor("#F8F8F8")
    fig_chord.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.08, wspace=0.02)
    if len(chord_years) == 1:
        axes_chord = [axes_chord]

    for ax, yr in zip(axes_chord, chord_years):
        ax.set_facecolor("#F8F8F8")
        yr_data = central_qij[central_qij["year"] == yr]
        n = len(reg_list)
        mat = np.zeros((n, n))
        for _, row in yr_data.iterrows():
            ii = reg_idx.get(row["i"])
            jj = reg_idx.get(row["j"])
            if ii is not None and jj is not None and ii != jj:
                mat[ii, jj] = row["quantity_Mt"]
        draw_chord_diagram(ax, mat, reg_list, chord_colors_list, title=str(yr), min_flow_Mt=0.5)

    handles_chord = [mpatches.Patch(color=CHORD_COLORS[r], label=r) for r in reg_list]
    fig_chord.legend(handles=handles_chord, loc="lower center", ncol=6, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig_chord.text(
        0.99,
        0.01,
        "Chord width proportional to trade volume (Mt yr⁻¹);\ncolour = exporter region",
        ha="right",
        va="bottom",
        fontsize=12,
        color="#555555",
    )

    out_chord = output_dir / "Bilateral_ChordDiagram.png"
    fig_chord.savefig(out_chord, dpi=150, bbox_inches="tight", facecolor=fig_chord.get_facecolor())
    plt.close(fig_chord)
    print(f"  Saved: {out_chord}")

    if steel_exp_curve_fits is not None:
        fig_sc = plot_steel_supply_curves_2030(steel_exp_curve_fits, year=2030)
        if fig_sc is not None:
            out_sc = output_dir / "Steel_SupplyCurves_2030.png"
            fig_sc.savefig(out_sc, dpi=300, bbox_inches="tight")
            plt.close(fig_sc)
            print(f"  Saved: {out_sc}")
    elif supply_base_levels is not None and supply_eta:
        # No fitted cost curves for this good: draw the isoelastic curves the model
        # actually used instead (same axes, so the two figures are comparable).
        fig_sc = plot_elasticity_supply_curves(supply_base_levels, supply_eta, regions=all_regions)
        if fig_sc is not None:
            out_sc = output_dir / f"{ms.good_label(title=True)}_SupplyCurves.png"
            fig_sc.savefig(out_sc, dpi=300, bbox_inches="tight")
            plt.close(fig_sc)
            print(f"  Saved: {out_sc}")

    fig_supply_trends = plot_scenarios_supply_trends(
        scenarios_dfs,
        regions_plot=all_regions,
        proj_years=proj_years_avail,
    )
    if fig_supply_trends is not None:
        out_st = output_dir / f"Scenarios_{ms.good_label(title=True)}_Supply_Trends.png"
        fig_supply_trends.savefig(out_st, dpi=300, bbox_inches="tight")
        plt.close(fig_supply_trends)
        print(f"  Saved: {out_st}")

    for tech in ("RES", "fossil"):
        tech_label = _tech_title(tech)
        tech_suffix = _tech_suffix(tech)
        tech_supply_scenarios = {}
        for scen_name, fdfs in scenarios_dfs.items():
            qsc_e = _tech_filter(fdfs.get("qsc_e"), tech)
            if qsc_e.empty:
                continue
            if "region" in qsc_e.columns and "i" not in qsc_e.columns:
                qsc_e = qsc_e.rename(columns={"region": "i"})
            if "production_Mt" not in qsc_e.columns:
                qsc_e = _add_million_columns(qsc_e, "production_e", "production_Mt")
            tech_supply_scenarios[scen_name] = {"qsc": qsc_e}
        if not tech_supply_scenarios:
            continue
        fig_supply_trends_tech = plot_scenarios_supply_trends(
            tech_supply_scenarios,
            regions_plot=all_regions,
            proj_years=proj_years_avail,
            title_suffix=f" — {tech_label}",
        )
        if fig_supply_trends_tech is not None:
            out_st_tech = output_dir / f"Scenarios_{ms.good_label(title=True)}_Supply_Trends_{tech_suffix}.png"
            fig_supply_trends_tech.savefig(out_st_tech, dpi=300, bbox_inches="tight")
            plt.close(fig_supply_trends_tech)
            print(f"  Saved: {out_st_tech}")
