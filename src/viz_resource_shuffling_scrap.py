"""
viz_resource_shuffling_scrap.py — Bilateral Trade Flow and Supply/Demand Percentage
Change Heatmaps (3-technology: green / grey / scrap)
================================================================================================

3-technology (fossil/RES/scrap) counterpart to src/viz_resource_shuffling.py, for the
green-grey-scrap bundle (run/run_future_scenarios.py --run-model green-grey-scrap).
viz_resource_shuffling.py deliberately stays fossil/RES-only regardless of which
bundle's cache it reads (see its own module docstring); this module instead treats
scrap-EAF ("scrap") as a third product category alongside green (RES) and grey
(fossil), colored with a darker grey for grey and a lighter grey for scrap.

This module imports every genuinely tech-agnostic helper from viz_resource_shuffling.py
unchanged (heatmap rendering, trade-flow tables, scenario/cache loading) and
copies-and-adapts only the pieces that were hardcoded to exactly 2 technologies
(supply/demand table, the two DOMESTIC->CBAM bar-chart functions, the shuffling-factor
calculation, column orderings, and the top-level single-mode/sensitivity-mode
orchestration). viz_resource_shuffling.py itself is never modified.

Input:
    - Pickle cache files containing scenario results with q_ij_e, qsc_e, qd_e data,
      for the green-grey-scrap bundle (e values: fossil, RES, scrap)

Output (same shape as viz_resource_shuffling.py's single mode, extended to 3 techs):
    - 12 heatmap PNGs for bilateral trade flows (3 comparisons x 4: fossil/RES/scrap/total)
    - 3 heatmap PNGs for supply/demand analysis (12 columns instead of 9)
    - 4 plain PNGs for absolute quantities of the NO_CO2PRICE baseline (was 3) + 1
      absolute supply/demand table
    - Bar chart PNGs for DOMESTIC vs CBAM absolute changes, 3-color grouped bars
      (green/grey/scrap) per metric

Usage:
    python src/viz_resource_shuffling_scrap.py --input outputs/output_no_cet/future/green_grey_scrap/cache/future_results_cache_*.pkl

    Or with default path:
    python src/viz_resource_shuffling_scrap.py

    Sensitivity PDF report:
    python src/viz_resource_shuffling_scrap.py --mode sensitivity
"""

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
if str(_root / "run") not in sys.path:
    sys.path.insert(0, str(_root / "run"))

from config import model_settings as ms
from viz_sweep_common import (
    build_run_specs,
    default_report_pdf,
    group_elasticity_sweep_by_factor,
    run_command_hint,
)
from viz_resource_shuffling import (
    pct_change,
    load_pickle,
    extract_scenario_data,
    bilateral_trade_change_table,
    total_trade_change_table,
    create_heatmap,
    get_available_years,
    _fmt_shuffling_factor,
    _make_text_summary_page,
    _load_domestic_cbam_pair,
    _load_domestic_cbam_subsidy_pair,
    _BUNDLE_FOLDER_BY_RUN_MODEL,
    _default_cache_dir_for_run_model,
    OUTPUT_SUBDIR,
    default_output_dir,
    MAX_ABS_PCT,
    LANDSCAPE_FIGSIZE,
)


# Default paths and settings -- this module's own bundle is green_grey_scrap, unlike
# viz_resource_shuffling.py's green_grey default.
DEFAULT_BASE_DIR = Path("outputs") / "output_no_cet" / "future" / "green_grey_scrap"
DEFAULT_CACHE_DIR = DEFAULT_BASE_DIR / "cache"

# Canonical 3-tech ordering (config/model_settings.py, also used by src/report_tables.py)
# rather than a hand-rolled 2-item list.
TECH_ORDER = ms.TECH_ORDER_DEFAULT  # ["fossil", "RES", "scrap"]

# RES/RES_TEXT unchanged from viz_resource_shuffling.py. FOSSIL_COLOR is darkened (was
# #8E908E) and SCRAP_COLOR added as a lighter grey, per the user's request. SCRAP_COLOR
# is too pale to read as text (contrast ~1.67:1 against white) so, mirroring why
# RES_TEXT_COLOR exists separately from RES_COLOR, SCRAP_TEXT_COLOR uses a darker bronze
# hue instead of another grey -- keeps the three annotation-text colors distinguishable
# by hue, not just darkness.
RES_COLOR = "#91CDCD"
RES_TEXT_COLOR = "#1E8449"
FOSSIL_COLOR = "#5A5D5A"
SCRAP_COLOR = "#C7C9C7"
SCRAP_TEXT_COLOR = "#8A6D3B"

TECH_BAR_COLORS = {"RES": RES_COLOR, "fossil": FOSSIL_COLOR, "scrap": SCRAP_COLOR}
TECH_LABELS = {"RES": "green", "fossil": "grey", "scrap": "scrap"}

# 12-item metric order for the DOMESTIC->CBAM absolute-change charts: metric-type
# grouped (matches the hatch-pattern groupings), RES/fossil/scrap per group. Defined
# once here and shared by both bar-chart functions below (the original file carries 3
# independent copies of the equivalent 8-item list; collapsed to 1 here).
DOMESTIC_CBAM_COLUMN_ORDER = [
    "qsc_RES", "qsc_fossil", "qsc_scrap",
    "qe_EUR_RES", "qe_EUR_fossil", "qe_EUR_scrap",
    "qd_RES", "qd_fossil", "qd_scrap",
    "qe_nonEUR_RES", "qe_nonEUR_fossil", "qe_nonEUR_scrap",
]

ROWS_PER_PAGE = 4
SUMMARY_TABLE_ROWS_PER_PAGE = 20


def find_default_cache_file() -> Path | None:
    """Find the most recent cache file in the default (green_grey_scrap) cache directory."""
    if not DEFAULT_CACHE_DIR.exists():
        return None

    candidates = []
    for p in DEFAULT_CACHE_DIR.glob("*.pkl"):
        try:
            candidates.append((p.stat().st_mtime, p))
        except OSError:
            # A pre-existing cache whose full path exceeds Windows' 260-char MAX_PATH
            # (common for caches generated before cache-key filenames were shortened --
            # see run_future_scenarios.py's _get_human_cache_key) -- skip it rather than
            # crash the whole lookup; regenerating it picks it back up under a shorter name.
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates[0][1]


def _warn_if_missing_scrap(results_cache: dict, cache_path: Path) -> None:
    """Warn (don't fail) if the loaded cache has no 'scrap' rows -- e.g. a 2-tech
    green-grey cache pointed at this 3-tech script by mistake. A missing scrap
    technology just reads as 0 in every scrap column rather than crashing anything
    downstream, so this is advisory only."""
    run_model = results_cache.get("meta", {}).get("run_model")
    scenarios_dfs = results_cache.get("scenarios_dfs", {})
    sample = next(iter(scenarios_dfs.values()), {})
    qsc_e = sample.get("qsc_e", pd.DataFrame())
    techs_present = set(qsc_e["e"].unique()) if "e" in qsc_e.columns else set()
    if "scrap" not in techs_present:
        print(f"  WARNING: {cache_path.name} (run_model={run_model!r}) has no 'scrap' technology -- "
              f"scrap columns will read as 0. Regenerate with --run-model green-grey-scrap.")


def build_supply_demand_pct_table(
    baseline_run: dict,
    target_run: dict,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Build percentage change table for supply, demand, and net export by region and
    technology (fossil/RES/scrap here, vs. viz_resource_shuffling.py's fossil/RES).

    Parameters
    ----------
    baseline_run : dict
        Baseline scenario data with qsc_e and qd_e DataFrames
    target_run : dict
        Target scenario data with qsc_e and qd_e DataFrames
    years : Iterable[int] or None
        Years to include, or None for all years

    Returns
    -------
    pd.DataFrame
        DataFrame with regions as index and columns:
        qsc, qsc_RES, qsc_fossil, qsc_scrap, qd, qd_RES, qd_fossil, qd_scrap,
        qe, qe_RES, qe_fossil, qe_scrap, where qe = qsc - qd (net export)
    """
    baseline_qsc_e = baseline_run.get("qsc_e", pd.DataFrame())
    target_qsc_e = target_run.get("qsc_e", pd.DataFrame())
    baseline_qd_e = baseline_run.get("qd_e", pd.DataFrame())
    target_qd_e = target_run.get("qd_e", pd.DataFrame())

    if baseline_qsc_e.empty or target_qsc_e.empty or baseline_qd_e.empty or target_qd_e.empty:
        return pd.DataFrame()

    def filter_year(df: pd.DataFrame) -> pd.DataFrame:
        if years is not None and "year" in df.columns:
            return df[df["year"].isin(set(years))]
        return df

    baseline_qsc_e = filter_year(baseline_qsc_e)
    target_qsc_e = filter_year(target_qsc_e)
    baseline_qd_e = filter_year(baseline_qd_e)
    target_qd_e = filter_year(target_qd_e)

    if baseline_qsc_e.empty or target_qsc_e.empty or baseline_qd_e.empty or target_qd_e.empty:
        return pd.DataFrame()

    all_regions = sorted(
        set(baseline_qsc_e["region"].unique()) |
        set(target_qsc_e["region"].unique()) |
        set(baseline_qd_e["region"].unique()) |
        set(target_qd_e["region"].unique())
    )

    result_data = {}

    for region in all_regions:
        row = {"region": region}

        # Production (qsc): per-tech pct change, plus totals accumulated across TECH_ORDER
        baseline_qsc_by_tech = {}
        target_qsc_by_tech = {}
        for tech in TECH_ORDER:
            baseline_prod = baseline_qsc_e[(baseline_qsc_e["region"] == region) & (baseline_qsc_e["e"] == tech)]
            target_prod = target_qsc_e[(target_qsc_e["region"] == region) & (target_qsc_e["e"] == tech)]
            baseline_val = float(baseline_prod["production_e"].sum()) if not baseline_prod.empty else 0.0
            target_val = float(target_prod["production_e"].sum()) if not target_prod.empty else 0.0
            baseline_qsc_by_tech[tech] = baseline_val
            target_qsc_by_tech[tech] = target_val
            row[f"qsc_{tech}"] = pct_change(target_val, baseline_val)

        baseline_qsc_total = sum(baseline_qsc_by_tech.values())
        target_qsc_total = sum(target_qsc_by_tech.values())
        row["qsc"] = pct_change(target_qsc_total, baseline_qsc_total)

        # Demand (qd): per-tech pct change, plus totals
        baseline_qd_by_tech = {}
        target_qd_by_tech = {}
        for tech in TECH_ORDER:
            baseline_dem = baseline_qd_e[(baseline_qd_e["region"] == region) & (baseline_qd_e["e"] == tech)]
            target_dem = target_qd_e[(target_qd_e["region"] == region) & (target_qd_e["e"] == tech)]
            baseline_val = float(baseline_dem["q_dom_e"].sum()) if not baseline_dem.empty else 0.0
            target_val = float(target_dem["q_dom_e"].sum()) if not target_dem.empty else 0.0
            baseline_qd_by_tech[tech] = baseline_val
            target_qd_by_tech[tech] = target_val
            row[f"qd_{tech}"] = pct_change(target_val, baseline_val)

        baseline_qd_total = sum(baseline_qd_by_tech.values())
        target_qd_total = sum(target_qd_by_tech.values())
        row["qd"] = pct_change(target_qd_total, baseline_qd_total)

        # Net export (qe = qsc - qd): total, then per tech
        baseline_qe_total = baseline_qsc_total - baseline_qd_total
        target_qe_total = target_qsc_total - target_qd_total
        row["qe"] = pct_change(target_qe_total, baseline_qe_total)

        for tech in TECH_ORDER:
            baseline_qe_tech = baseline_qsc_by_tech[tech] - baseline_qd_by_tech[tech]
            target_qe_tech = target_qsc_by_tech[tech] - target_qd_by_tech[tech]
            row[f"qe_{tech}"] = pct_change(target_qe_tech, baseline_qe_tech)

        result_data[region] = row

    if not result_data:
        return pd.DataFrame()

    result_df = pd.DataFrame.from_dict(result_data, orient="index")

    column_order = [
        "qsc", "qsc_RES", "qsc_fossil", "qsc_scrap",
        "qd", "qd_RES", "qd_fossil", "qd_scrap",
        "qe", "qe_RES", "qe_fossil", "qe_scrap",
    ]
    column_order = [col for col in column_order if col in result_df.columns]
    result_df = result_df[column_order]

    return result_df


def _domestic_cbam_region_value_pairs(
    domestic_run: dict,
    cbam_run: dict,
    years: Iterable[int] | None = None,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Per-region, per-metric (domestic_val, cbam_val) Mt pairs for the 12
    DOMESTIC/CBAM resource-shuffling metrics (qsc, qe_EUR, qd, qe_nonEUR x
    RES/fossil/scrap), excluding EUR.

    Identical logic to viz_resource_shuffling.py's version of this function -- its
    4 `for tech in TECH_ORDER:` loops were already fully tech-count-agnostic, so this
    is a verbatim copy that picks up this module's 3-item TECH_ORDER.
    """
    def filter_year(df: pd.DataFrame) -> pd.DataFrame:
        if years is not None and "year" in df.columns:
            return df[df["year"].isin(set(years))]
        return df

    domestic_qsc_e = filter_year(domestic_run.get("qsc_e", pd.DataFrame()))
    cbam_qsc_e = filter_year(cbam_run.get("qsc_e", pd.DataFrame()))

    domestic_qd_e = filter_year(domestic_run.get("qd_e", pd.DataFrame()))
    cbam_qd_e = filter_year(cbam_run.get("qd_e", pd.DataFrame()))

    domestic_qij_e = filter_year(domestic_run.get("q_ij_e", pd.DataFrame()))
    cbam_qij_e = filter_year(cbam_run.get("q_ij_e", pd.DataFrame()))

    if (domestic_qsc_e.empty or cbam_qsc_e.empty or
        domestic_qd_e.empty or cbam_qd_e.empty or
        domestic_qij_e.empty or cbam_qij_e.empty):
        return {}

    def ensure_mt_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
        df = dataframe.copy()
        if "quantity_e_Mt" not in df.columns and "quantity_e" in df.columns:
            df["quantity_e_Mt"] = df["quantity_e"] / 1e6
        if "production_e_Mt" not in df.columns and "production_e" in df.columns:
            df["production_e_Mt"] = df["production_e"] / 1e6
        if "q_dom_e_Mt" not in df.columns and "q_dom_e" in df.columns:
            df["q_dom_e_Mt"] = df["q_dom_e"] / 1e6
        return df

    domestic_qsc_e = ensure_mt_columns(domestic_qsc_e)
    cbam_qsc_e = ensure_mt_columns(cbam_qsc_e)
    domestic_qd_e = ensure_mt_columns(domestic_qd_e)
    cbam_qd_e = ensure_mt_columns(cbam_qd_e)
    domestic_qij_e = ensure_mt_columns(domestic_qij_e)
    cbam_qij_e = ensure_mt_columns(cbam_qij_e)

    all_regions = sorted(
        set(domestic_qsc_e["region"].unique()) |
        set(cbam_qsc_e["region"].unique()) |
        set(domestic_qd_e["region"].unique()) |
        set(cbam_qd_e["region"].unique()) |
        set(domestic_qij_e["j"].unique()) |
        set(cbam_qij_e["j"].unique()) |
        set(domestic_qij_e["i"].unique()) |
        set(cbam_qij_e["i"].unique())
    )

    if "EUR" in all_regions:
        all_regions.remove("EUR")

    result: dict[str, dict[str, tuple[float, float]]] = {}

    for region in all_regions:
        pairs: dict[str, tuple[float, float]] = {}

        # 1. qsc changes (production changes)
        for tech in TECH_ORDER:
            domestic_qsc = domestic_qsc_e[(domestic_qsc_e["region"] == region) & (domestic_qsc_e["e"] == tech)]
            cbam_qsc = cbam_qsc_e[(cbam_qsc_e["region"] == region) & (cbam_qsc_e["e"] == tech)]

            domestic_val = float(domestic_qsc["production_e_Mt"].sum()) if not domestic_qsc.empty else 0.0
            cbam_val = float(cbam_qsc["production_e_Mt"].sum()) if not cbam_qsc.empty else 0.0

            pairs[f"qsc_{tech}"] = (domestic_val, cbam_val)

        # 2. qe_EUR changes (exports to EUR region)
        for tech in TECH_ORDER:
            domestic_exports_eur = domestic_qij_e[(domestic_qij_e["i"] == region) & (domestic_qij_e["j"] == "EUR") & (domestic_qij_e["e"] == tech)]
            cbam_exports_eur = cbam_qij_e[(cbam_qij_e["i"] == region) & (cbam_qij_e["j"] == "EUR") & (cbam_qij_e["e"] == tech)]

            domestic_val = float(domestic_exports_eur["quantity_e_Mt"].sum()) if not domestic_exports_eur.empty else 0.0
            cbam_val = float(cbam_exports_eur["quantity_e_Mt"].sum()) if not cbam_exports_eur.empty else 0.0

            pairs[f"qe_EUR_{tech}"] = (domestic_val, cbam_val)

        # 3. qd changes (domestic demand changes)
        for tech in TECH_ORDER:
            domestic_qd = domestic_qd_e[(domestic_qd_e["region"] == region) & (domestic_qd_e["e"] == tech)]
            cbam_qd = cbam_qd_e[(cbam_qd_e["region"] == region) & (cbam_qd_e["e"] == tech)]

            domestic_val = float(domestic_qd["q_dom_e_Mt"].sum()) if not domestic_qd.empty else 0.0
            cbam_val = float(cbam_qd["q_dom_e_Mt"].sum()) if not cbam_qd.empty else 0.0

            pairs[f"qd_{tech}"] = (domestic_val, cbam_val)

        # 4. qe_nonEUR changes (exports to non-EUR regions)
        for tech in TECH_ORDER:
            domestic_exports_nonEUR = domestic_qij_e[(domestic_qij_e["i"] == region) & (domestic_qij_e["j"] != "EUR") & (domestic_qij_e["e"] == tech)]
            cbam_exports_nonEUR = cbam_qij_e[(cbam_qij_e["i"] == region) & (cbam_qij_e["j"] != "EUR") & (cbam_qij_e["e"] == tech)]

            domestic_val = float(domestic_exports_nonEUR["quantity_e_Mt"].sum()) if not domestic_exports_nonEUR.empty else 0.0
            cbam_val = float(cbam_exports_nonEUR["quantity_e_Mt"].sum()) if not cbam_exports_nonEUR.empty else 0.0

            pairs[f"qe_nonEUR_{tech}"] = (domestic_val, cbam_val)

        result[region] = pairs

    return result


def compute_shuffling_factors(
    domestic_run: dict,
    cbam_run: dict,
    years: Iterable[int] | None = None,
) -> dict:
    """(grey/green/scrap) shuffling factor: |change in the "domestic side"| divided
    by |change in exports to EUR|, DOMESTIC->CBAM, per technology -- restricted to
    regions where the two moved in OPPOSITE directions.

    Identical definition and algorithm to viz_resource_shuffling.py's version: each
    technology's factor is computed fully independently of the others (never a
    cross-tech ratio despite the "grey/green" naming), so extending from {RES,
    fossil} to {RES, fossil, scrap} needs no algorithm change -- just a 3rd
    TECH_LABELS entry. See that module's docstring for the full metric definition.

    Returns
    -------
    dict
        {
          "per_region": {region: {"green": factor_or_nan, "grey": factor_or_nan, "scrap": factor_or_nan}},
          "aggregate": {"green": factor_or_nan, "grey": factor_or_nan, "scrap": factor_or_nan},
        }
    """
    pairs_by_region = _domestic_cbam_region_value_pairs(domestic_run, cbam_run, years)
    per_region: dict[str, dict[str, float]] = {}
    abs_domestic_side_sum = {tech: 0.0 for tech in TECH_ORDER}
    abs_qeeur_sum = {tech: 0.0 for tech in TECH_ORDER}

    for region, pairs in pairs_by_region.items():
        per_region[region] = {}
        for tech, label in TECH_LABELS.items():
            dom_qd, cbam_qd = pairs.get(f"qd_{tech}", (0.0, 0.0))
            delta_qd = cbam_qd - dom_qd
            dom_qe_noneur, cbam_qe_noneur = pairs.get(f"qe_nonEUR_{tech}", (0.0, 0.0))
            delta_qe_noneur = cbam_qe_noneur - dom_qe_noneur
            delta_domestic_side = delta_qd + delta_qe_noneur

            dom_qeeur, cbam_qeeur = pairs.get(f"qe_EUR_{tech}", (0.0, 0.0))
            delta_qeeur = cbam_qeeur - dom_qeeur
            is_shuffling = (delta_qeeur > 0 and delta_domestic_side < 0) or (delta_qeeur < 0 and delta_domestic_side > 0)
            if is_shuffling:
                d_domestic_side = abs(delta_domestic_side)
                d_qeeur = abs(delta_qeeur)
                per_region[region][label] = d_domestic_side / d_qeeur if d_qeeur > 1e-9 else float("nan")
                abs_domestic_side_sum[tech] += d_domestic_side
                abs_qeeur_sum[tech] += d_qeeur
            else:
                per_region[region][label] = float("nan")

    aggregate = {
        label: (abs_domestic_side_sum[tech] / abs_qeeur_sum[tech] if abs_qeeur_sum[tech] > 1e-9 else float("nan"))
        for tech, label in TECH_LABELS.items()
    }
    return {"per_region": per_region, "aggregate": aggregate}


def calculate_domestic_cbam_absolute_changes(
    domestic_run: dict,
    cbam_run: dict,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Calculate absolute changes (in Mt) between DOMESTIC and CBAM scenarios.

    Parameters
    ----------
    domestic_run : dict
        DOMESTIC scenario data
    cbam_run : dict
        CBAM scenario data
    years : Iterable[int] or None
        Years to include

    Returns
    -------
    pd.DataFrame
        DataFrame with regions as index and 12 metric columns (see
        DOMESTIC_CBAM_COLUMN_ORDER). Values are absolute differences (CBAM - DOMESTIC) in Mt
    """
    pairs_by_region = _domestic_cbam_region_value_pairs(domestic_run, cbam_run, years)
    if not pairs_by_region:
        return pd.DataFrame()

    result_data = {
        region: {metric: cbam_val - domestic_val for metric, (domestic_val, cbam_val) in pairs.items()}
        for region, pairs in pairs_by_region.items()
    }
    result_df = pd.DataFrame.from_dict(result_data, orient="index")
    return result_df[DOMESTIC_CBAM_COLUMN_ORDER]


def calculate_domestic_cbam_pct_changes(
    domestic_run: dict,
    cbam_run: dict,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Calculate percentage changes between DOMESTIC and CBAM scenarios.

    Mirrors calculate_domestic_cbam_absolute_changes() (same 12 metrics, same
    region set) but expresses each metric as % change (CBAM vs DOMESTIC)
    instead of an absolute Mt difference.

    Returns
    -------
    pd.DataFrame
        Same shape/columns as calculate_domestic_cbam_absolute_changes(); NaN
        where the DOMESTIC baseline value is 0 (percentage undefined).
    """
    pairs_by_region = _domestic_cbam_region_value_pairs(domestic_run, cbam_run, years)
    if not pairs_by_region:
        return pd.DataFrame()

    result_data = {
        region: {metric: pct_change(cbam_val, domestic_val) for metric, (domestic_val, cbam_val) in pairs.items()}
        for region, pairs in pairs_by_region.items()
    }
    result_df = pd.DataFrame.from_dict(result_data, orient="index")
    return result_df[DOMESTIC_CBAM_COLUMN_ORDER]


def create_grouped_bar_chart_absolute_changes(
    df: pd.DataFrame,
    title: str = "Absolute Changes: DOMESTIC → CBAM",
    output_path: Path | None = None,
    figsize: tuple[float, float] = (24.0, 12.0),
    ax: plt.Axes | None = None,
    shuffling_factors: dict | None = None,
    whisker_dfs: list[pd.DataFrame] | None = None,
    whisker_style: str = "minmax",
    whisker_note: str = "calib-year + elasticity-profile sweeps",
) -> plt.Figure:
    """Create a grouped bar chart showing absolute changes between DOMESTIC and CBAM,
    for 3 technologies (green/grey/scrap) instead of viz_resource_shuffling.py's 2
    (green/grey).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with regions as index and 12 metric columns (DOMESTIC_CBAM_COLUMN_ORDER)
    title : str
        Title for the figure
    output_path : Path or None
        Path to save the figure, or None to not save. Ignored when `ax` is
        provided -- the caller owns saving/closing the parent figure.
    figsize : tuple
        Figure size. Ignored when `ax` is provided.
    ax : matplotlib.axes.Axes or None
        If provided, draw into this existing Axes instead of creating a new
        standalone figure -- used to embed several runs as stacked rows on
        one PDF page.
    shuffling_factors : dict or None
        Optional output of compute_shuffling_factors(): annotates the
        aggregate (grey/green/scrap) shuffling factor near the title, and the
        per-region factor below each region's x-tick, in the same colors
        used for the RES/fossil/scrap bars.
    whisker_dfs : list[pd.DataFrame] or None
        Optional: same-shaped changes_df tables from other sensitivity runs. When
        provided, overlays that region/metric's spread across all of them on top of
        the existing bar -- purely additive.
    whisker_style : str
        "minmax" (default) or "violin". See viz_resource_shuffling.py's version for
        details.
    whisker_note : str
        Short description of what whisker_dfs spans, shown in the sensitivity caption.

    Returns
    -------
    matplotlib.figure.Figure
        The figure the axes belongs to (newly created if `ax` was None).
    """
    standalone = ax is None

    if df.empty:
        if standalone:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        ax.text(0.5, 0.5, "No data for absolute changes", ha="center", va="center", fontsize=14)
        return fig

    # Hatch patterns are keyed by metric TYPE (production/exports-EUR/demand/exports-nonEUR),
    # not by technology -- unaffected by going from 2 to 3 techs.
    HATCH_PRODUCTION = "..."
    HATCH_EXPORTS_EUR = "||||"
    HATCH_DEMAND = "---"
    HATCH_EXPORTS_NON_EUR = ""

    regions = list(df.index)

    metric_columns = DOMESTIC_CBAM_COLUMN_ORDER
    available_metrics = [col for col in metric_columns if col in df.columns]
    if not available_metrics:
        if standalone:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        ax.text(0.5, 0.5, "No metric data available", ha="center", va="center", fontsize=14)
        return fig

    if standalone:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    x = np.arange(len(regions))

    # Fit all metric bars of one region into a fixed share of the 1.0-wide x slot, so
    # groups never spill into the neighbouring region. (The fixed 0.1 width + 0.02
    # spacing inherited from the 2-tech version gave 12 * 0.12 = 1.44 > 1 with scrap.)
    group_width = 0.88
    slot_width = group_width / len(available_metrics)
    bar_width = slot_width * 0.85
    bar_spacing = slot_width - bar_width

    positions = []
    for i in range(len(available_metrics)):
        offset = (i - len(available_metrics) / 2 + 0.5) * (bar_width + bar_spacing)
        positions.append(x + offset)

    # Every metric name ends in exactly one of _RES/_fossil/_scrap, so the trailing
    # underscore-separated token is always the tech key -- replaces the original's
    # binary `if "RES" in metric: ... else: ...` check.
    metric_colors = []
    metric_hatches = []
    for metric in available_metrics:
        color = TECH_BAR_COLORS[metric.rsplit("_", 1)[-1]]

        if "qsc" in metric:
            hatch = HATCH_PRODUCTION
        elif "qe_EUR" in metric:
            hatch = HATCH_EXPORTS_EUR
        elif "qd" in metric:
            hatch = HATCH_DEMAND
        else:
            hatch = HATCH_EXPORTS_NON_EUR

        metric_colors.append(color)
        metric_hatches.append(hatch)

    for i, (metric, position, color, hatch) in enumerate(zip(available_metrics, positions, metric_colors, metric_hatches)):
        values = [float(df.loc[region, metric]) if not pd.isna(df.loc[region, metric]) else 0.0 for region in regions]

        if "qe_nonEUR" in metric:
            edgecolor = color
            facecolor = 'none'
            # SCRAP_COLOR is pale -- an outline-only bar in that color needs a heavier
            # line to stay visible against white.
            linewidth = 2.2 if color == SCRAP_COLOR else 1.5
        else:
            edgecolor = 'black'
            facecolor = color
            linewidth = 1.0

        bar = ax.bar(position, values, width=bar_width,
                    facecolor=facecolor, edgecolor=edgecolor,
                    hatch=hatch, linewidth=linewidth, alpha=0.9)

        if whisker_dfs:
            run_values_by_region = {}
            for region, value in zip(regions, values):
                run_values = [
                    float(wdf.loc[region, metric])
                    for wdf in whisker_dfs
                    if region in wdf.index and metric in wdf.columns and not pd.isna(wdf.loc[region, metric])
                ]
                run_values.append(value)
                run_values_by_region[region] = run_values

            if whisker_style == "violin":
                violin_data = []
                violin_positions = []
                for region, pos in zip(regions, position):
                    run_values = run_values_by_region[region]
                    if len(set(run_values)) >= 2:
                        violin_data.append(run_values)
                        violin_positions.append(pos)
                if violin_data:
                    vp = ax.violinplot(
                        violin_data, positions=violin_positions, widths=bar_width * 0.85,
                        showmeans=False, showmedians=False, showextrema=False,
                    )
                    for body in vp["bodies"]:
                        body.set_facecolor(color)
                        body.set_edgecolor("black")
                        body.set_linewidth(0.6)
                        body.set_alpha(0.55)
                        body.set_zorder(6)
            else:
                low_err = []
                high_err = []
                for region, value in zip(regions, values):
                    run_values = run_values_by_region[region]
                    low_err.append(value - min(run_values))
                    high_err.append(max(run_values) - value)
                ax.errorbar(
                    position, values, yerr=[low_err, high_err], fmt="none",
                    ecolor="black", elinewidth=1.0, capsize=2.5, zorder=5,
                )

    for i in range(len(regions) - 1):
        sep_x = x[i] + 0.5
        ax.axvline(x=sep_x, color='black', linestyle=':', linewidth=1.0, alpha=0.7)

    ax.set_ylabel('Absolute Change (Mt)', fontsize=18, weight='bold')
    title_pad = 20 + (25 if shuffling_factors else 0) + (25 if whisker_dfs else 0)
    ax.set_title(title, fontsize=16, weight='bold', pad=title_pad)
    ax.axhline(0, color='black', linewidth=1.5)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    ax.set_xticks(x)
    ax.set_xticklabels(regions, rotation=45, ha='right', fontsize=14)

    ax.tick_params(axis='y', labelsize=16)

    legend_labels = []
    legend_handles = []

    res_patch = plt.Rectangle((0, 0), 1, 1, fc=RES_COLOR, edgecolor='black', hatch='', alpha=0.9)
    legend_handles.append(res_patch)
    legend_labels.append('RES')

    fossil_patch = plt.Rectangle((0, 0), 1, 1, fc=FOSSIL_COLOR, edgecolor='black', hatch='', alpha=0.9)
    legend_handles.append(fossil_patch)
    legend_labels.append('Fossil')

    scrap_patch = plt.Rectangle((0, 0), 1, 1, fc=SCRAP_COLOR, edgecolor='black', hatch='', alpha=0.9)
    legend_handles.append(scrap_patch)
    legend_labels.append('Scrap')

    metric_groups = [
        ("Production", ["qsc_RES", "qsc_fossil", "qsc_scrap"], HATCH_PRODUCTION),
        ("Exports to EUR", ["qe_EUR_RES", "qe_EUR_fossil", "qe_EUR_scrap"], HATCH_EXPORTS_EUR),
        ("Demand for domestic production", ["qd_RES", "qd_fossil", "qd_scrap"], HATCH_DEMAND),
        ("Exports to non-EUR", ["qe_nonEUR_RES", "qe_nonEUR_fossil", "qe_nonEUR_scrap"], HATCH_EXPORTS_NON_EUR),
    ]

    for group_name, metrics, hatch in metric_groups:
        if any(metric in available_metrics for metric in metrics):
            group_color = RES_COLOR if "RES" in metrics[0] else FOSSIL_COLOR
            if hatch:
                group_patch = plt.Rectangle((0, 0), 1, 1, fc=group_color, edgecolor='black',
                                          hatch=hatch, alpha=0.9)
            else:
                group_patch = plt.Rectangle((0, 0), 1, 1, fc='none', edgecolor=group_color,
                                          hatch=hatch, linewidth=1.5, alpha=0.9)
            legend_handles.append(group_patch)
            legend_labels.append(group_name)

    ax.legend(legend_handles, legend_labels, loc='lower center', fontsize=12, framealpha=0.0, ncol=2)

    if whisker_dfs:
        sensitivity_caption = (
            f"violin: distribution across {len(whisker_dfs)} sensitivity runs ({whisker_note})"
            if whisker_style == "violin" else
            f"black whiskers: min–max across {len(whisker_dfs)} sensitivity runs ({whisker_note})"
        )
        ax.text(
            0.5, 1.09, sensitivity_caption,
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9, style="italic", color="#333333",
        )

    # Annotate the (grey/green/scrap) shuffling factor: aggregate next to the title,
    # per-region below each region's x-tick, in matching bar colors.
    if shuffling_factors:
        aggregate = shuffling_factors.get("aggregate", {})
        ax.text(
            0.22, 1.02, "Σ shuffling factor:", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=14, style="italic", color="#333333",
        )
        ax.text(
            0.24, 1.02, f"green={_fmt_shuffling_factor(aggregate.get('green'))}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=15, weight="bold", color=RES_TEXT_COLOR,
        )
        ax.text(
            0.40, 1.02, f"grey={_fmt_shuffling_factor(aggregate.get('grey'))}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=15, weight="bold", color=FOSSIL_COLOR,
        )
        ax.text(
            0.56, 1.02, f"scrap={_fmt_shuffling_factor(aggregate.get('scrap'))}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=15, weight="bold", color=SCRAP_TEXT_COLOR,
        )

        per_region = shuffling_factors.get("per_region", {})
        region_fontsize = 15 if standalone else 11
        xaxis_trans = ax.get_xaxis_transform()
        for xi, region in zip(x, regions):
            factors = per_region.get(region, {})
            ax.text(
                xi, -0.14, _fmt_shuffling_factor(factors.get("green")), transform=xaxis_trans,
                ha="center", va="top", fontsize=region_fontsize, weight="bold", color=RES_TEXT_COLOR, clip_on=False,
            )
            ax.text(
                xi, -0.20, _fmt_shuffling_factor(factors.get("grey")), transform=xaxis_trans,
                ha="center", va="top", fontsize=region_fontsize, weight="bold", color=FOSSIL_COLOR, clip_on=False,
            )
            ax.text(
                xi, -0.26, _fmt_shuffling_factor(factors.get("scrap")), transform=xaxis_trans,
                ha="center", va="top", fontsize=region_fontsize, weight="bold", color=SCRAP_TEXT_COLOR, clip_on=False,
            )

    if standalone:
        plt.tight_layout()
        if shuffling_factors:
            # One more annotation row than the 2-tech version needs a bit more room.
            fig.subplots_adjust(bottom=0.28)

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"  Saved: {output_path}")

    return fig


def create_individual_region_plots(
    df: pd.DataFrame,
    title: str = "Absolute Changes: DOMESTIC → CBAM (by Region)",
    output_path: Path | None = None,
    figsize: tuple[float, float] = (24.0, 13.5),
) -> plt.Figure:
    """Create a frame of individual plots, one per region, with 3x4 grid layout,
    for 3 technologies (green/grey/scrap).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with regions as index and 12 metric columns
    title : str
        Title for the figure
    output_path : Path or None
        Path to save the figure, or None to not save
    figsize : tuple
        Figure size

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure
    """
    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data for absolute changes", ha="center", va="center", fontsize=14)
        return fig

    HATCH_PRODUCTION = "..."
    HATCH_EXPORTS_EUR = "||||"
    HATCH_DEMAND = "---"
    HATCH_EXPORTS_NON_EUR = ""

    regions = list(df.index)

    metric_columns = DOMESTIC_CBAM_COLUMN_ORDER
    available_metrics = [col for col in metric_columns if col in df.columns]
    if not available_metrics:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No metric data available", ha="center", va="center", fontsize=14)
        return fig

    fig, axes = plt.subplots(3, 4, figsize=figsize)
    axes_flat = axes.flatten()

    max_regions = min(len(regions), 11)  # 12th subplot reserved for the legend

    bar_width = 0.7

    metric_colors = []
    metric_hatches = []
    for metric in available_metrics:
        color = TECH_BAR_COLORS[metric.rsplit("_", 1)[-1]]

        if "qsc" in metric:
            hatch = HATCH_PRODUCTION
        elif "qe_EUR" in metric:
            hatch = HATCH_EXPORTS_EUR
        elif "qd" in metric:
            hatch = HATCH_DEMAND
        else:
            hatch = HATCH_EXPORTS_NON_EUR

        metric_colors.append(color)
        metric_hatches.append(hatch)

    for i, region in enumerate(regions[:max_regions]):
        ax = axes_flat[i]

        x_local = np.arange(len(available_metrics))

        for j, (metric, color, hatch) in enumerate(zip(available_metrics, metric_colors, metric_hatches)):
            value = float(df.loc[region, metric]) if not pd.isna(df.loc[region, metric]) else 0.0

            if "qe_nonEUR" in metric:
                edgecolor = color
                facecolor = 'none'
                linewidth = 2.2 if color == SCRAP_COLOR else 1.5
            else:
                edgecolor = 'black'
                facecolor = color
                linewidth = 1.0

            ax.bar(x_local[j], value, width=bar_width,
                   facecolor=facecolor, edgecolor=edgecolor,
                   hatch=hatch, linewidth=linewidth, alpha=0.9)

        ax.set_title(region, fontsize=12, weight='bold')
        ax.axhline(0, color='black', linewidth=1.0)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        if i % 4 == 0:
            ax.set_ylabel('Change (Mt)', fontsize=10, weight='bold')

        if i >= 8:
            ax.set_xticks(x_local)
            # 12 labels now instead of 8 -- slightly smaller font than the 2-tech
            # version's 8pt to keep the bottom row legible.
            ax.set_xticklabels([m.replace('_', ' ').title() for m in available_metrics],
                              rotation=45, ha='right', fontsize=7)
        else:
            ax.set_xticks([])
            ax.set_xticklabels([])

    for i in range(max_regions, 12):
        axes_flat[i].axis('off')

    legend_ax = axes_flat[11]
    legend_ax.axis('off')

    legend_labels = []
    legend_handles = []

    res_patch = plt.Rectangle((0, 0), 1, 1, fc=RES_COLOR, edgecolor='black', hatch='', linewidth=2.0, alpha=0.9)
    legend_handles.append(res_patch)
    legend_labels.append('green')

    fossil_patch = plt.Rectangle((0, 0), 1, 1, fc=FOSSIL_COLOR, edgecolor='black', hatch='', linewidth=2.0, alpha=0.9)
    legend_handles.append(fossil_patch)
    legend_labels.append('grey')

    scrap_patch = plt.Rectangle((0, 0), 1, 1, fc=SCRAP_COLOR, edgecolor='black', hatch='', linewidth=2.0, alpha=0.9)
    legend_handles.append(scrap_patch)
    legend_labels.append('scrap')

    metric_groups = [
        ("Production", HATCH_PRODUCTION),
        ("Exports to EUR", HATCH_EXPORTS_EUR),
        ("Demand for domestic production", HATCH_DEMAND),
        ("Exports to non-EUR", HATCH_EXPORTS_NON_EUR),
    ]

    for group_name, hatch in metric_groups:
        group_color = RES_COLOR
        if hatch:
            group_patch = plt.Rectangle((0, 0), 1, 1, fc=group_color, edgecolor='black',
                                      hatch=hatch, linewidth=2.0, alpha=0.9)
        else:
            group_patch = plt.Rectangle((0, 0), 1, 1, fc='none', edgecolor=group_color,
                                      hatch=hatch, linewidth=3.0, alpha=0.9)
        legend_handles.append(group_patch)
        legend_labels.append(group_name)

    legend_ax.legend(legend_handles, legend_labels, loc='center', fontsize=18, framealpha=1.0)

    fig.suptitle(title, fontsize=16, weight='bold', y=0.98)

    plt.subplots_adjust(hspace=0.1, wspace=0.2)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {output_path}")

    return fig


# =============================================================================
# Shuffling sensitivity report (PDF)
# =============================================================================


def _render_shuffling_summary_table(pdf: PdfPages, rows: list[dict]) -> None:
    """One row per run: label, calib-year, elasticity profile, sigma_dom/imp/tech,
    and the aggregate (grey/green/scrap) shuffling factor.

    Paginated at SUMMARY_TABLE_ROWS_PER_PAGE rows/page.
    """
    columns = [
        "Policy", "Run", "Sweep", "Calib-year", "Elasticity profile", "Bound", "Grey source",
        "sigma_dom", "sigma_imp", "sigma_tech",
        "Green factor (Σ)", "Grey factor (Σ)", "Scrap factor (Σ)",
    ]
    green_col = columns.index("Green factor (Σ)")
    grey_col = columns.index("Grey factor (Σ)")
    scrap_col = columns.index("Scrap factor (Σ)")

    def row_data(r: dict) -> list[str]:
        return [
            r.get("policy", "CBAM"), r["label"], r["sweep"], r["calib_year"], r["elasticity_profile"],
            r["carbon_price_bound"], r["grey_supply_source"],
            f"{r['sigma_dom']:.1f}", f"{r['sigma_imp']:.1f}", f"{r['sigma_tech']:.1f}",
            _fmt_shuffling_factor(r["aggregate"].get("green")), _fmt_shuffling_factor(r["aggregate"].get("grey")),
            _fmt_shuffling_factor(r["aggregate"].get("scrap")),
        ]

    n_pages = -(-len(rows) // SUMMARY_TABLE_ROWS_PER_PAGE)  # ceil div
    for page in range(n_pages):
        chunk = rows[page * SUMMARY_TABLE_ROWS_PER_PAGE:(page + 1) * SUMMARY_TABLE_ROWS_PER_PAGE]
        table_data = [row_data(r) for r in chunk]

        fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
        ax = fig.add_subplot(111)
        ax.axis("off")
        table = ax.table(cellText=table_data, colLabels=columns, cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.6)

        for row_idx in range(len(table_data) + 1):
            for col_idx in range(len(columns)):
                cell = table[row_idx, col_idx]
                cell.set_edgecolor("#666666")
                if row_idx == 0:
                    cell.set_facecolor("#f0f0f0")
                    cell.get_text().set_weight("bold")
                else:
                    cell.set_facecolor("#ffffff")
                    if col_idx == green_col:
                        cell.get_text().set_color(RES_TEXT_COLOR)
                        cell.get_text().set_weight("bold")
                    elif col_idx == grey_col:
                        cell.get_text().set_color(FOSSIL_COLOR)
                        cell.get_text().set_weight("bold")
                    elif col_idx == scrap_col:
                        cell.get_text().set_color(SCRAP_TEXT_COLOR)
                        cell.get_text().set_weight("bold")

        title = "(Grey/Green/Scrap) Shuffling Factor — Summary Across Sensitivities"
        if n_pages > 1:
            title += f" (page {page + 1}/{n_pages})"
        fig.suptitle(title, fontsize=14, weight="bold", y=0.98)
        fig.text(
            0.5, 0.90,
            "shuffling factor = Σ|Δ(domestic demand for domestic production + exports to non-EUR)| / Σ|Δ exports to EUR|\n"
            "DOMESTIC→Policy (see Policy column), per technology, over regions where the two sides moved in "
            "opposite directions, weighted by each region's own export-to-EUR change",
            ha="center", fontsize=9,
        )
        fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.05)
        pdf.savefig(fig)
        plt.close(fig)


def _build_sensitivity_results(
    specs: list[dict], pair_loader, year: int, target_desc: str = "CBAM",
) -> list[dict]:
    """Load every spec's DOMESTIC/target pair (via pair_loader, e.g.
    _load_domestic_cbam_pair or _load_domestic_cbam_subsidy_pair), and compute its
    changes_df + shuffling factors. Skips (with a warning) any spec whose cache is
    missing either scenario, rather than failing."""
    results: list[dict] = []
    for spec in specs:
        pair = pair_loader(spec["cache_path"])
        if pair is None:
            print(f"  WARNING: {spec['label']} cache is missing a DOMESTIC or {target_desc} scenario -- skipping")
            continue
        domestic_data, target_data = pair
        changes_df = calculate_domestic_cbam_absolute_changes(domestic_data, target_data, years=[year])
        shuffling_factors = compute_shuffling_factors(domestic_data, target_data, years=[year])
        elas = ms.ELASTICITY_PROFILES[spec["elasticity_profile"]]
        results.append({
            **spec,
            "changes_df": changes_df,
            "aggregate": shuffling_factors["aggregate"],
            "shuffling_factors": shuffling_factors,
            "sigma_dom": elas.get("sigma_dom", float("nan")),
            "sigma_imp": elas.get("sigma_imp", float("nan")),
            "sigma_tech": elas.get("sigma_tech", float("nan")),
        })
    return results


def _render_sensitivity_pdf_section(
    pdf: PdfPages, results: list[dict], policy_label: str, rows_per_page: int,
) -> None:
    """Render one DOMESTIC-vs-policy_label section: reference chart (plain), reference
    chart with a combined violin overlay, then one sub-chapter per sensitivity
    dimension."""
    reference = next(r for r in results if r["sweep"] == "reference")
    calib_sweep_results = [r for r in results if r["sweep"] == "calib-year"]
    elasticity_sweep_results = [r for r in results if r["sweep"] == "elasticity"]
    elasticity_groups = group_elasticity_sweep_by_factor(elasticity_sweep_results)
    bound_sweep_results = [r for r in results if r["sweep"] == "co2price-bound"]
    grey_source_sweep_results = [r for r in results if r["sweep"] == "grey-supply-source"]

    fig = create_grouped_bar_chart_absolute_changes(
        reference["changes_df"],
        title=f"Absolute Changes: DOMESTIC → {policy_label} "
              f"(reference: calib={reference['calib_year']}, elas={reference['elasticity_profile']})",
        figsize=(24.0, 12.0),
        shuffling_factors=reference["shuffling_factors"],
    )
    pdf.savefig(fig)
    plt.close(fig)

    fig = create_grouped_bar_chart_absolute_changes(
        reference["changes_df"],
        title=f"Absolute Changes: DOMESTIC → {policy_label} "
              f"(reference, with sensitivity distribution across {len(results)} runs)",
        figsize=(24.0, 12.0),
        shuffling_factors=reference["shuffling_factors"],
        whisker_dfs=[r["changes_df"] for r in results],
        whisker_style="violin",
    )
    pdf.savefig(fig)
    plt.close(fig)

    def render_sub_chapter(section_title: str, sweep_label: str, sweep_results: list[dict]) -> None:
        if not sweep_results:
            return
        _make_text_summary_page(
            pdf, section_title,
            [
                f"{len(sweep_results)} runs, {rows_per_page} per page.",
                "Summary figure below: reference chart with a violin overlay of just this sub-chapter's runs.",
            ],
        )

        fig = create_grouped_bar_chart_absolute_changes(
            reference["changes_df"],
            title=f"Absolute Changes: DOMESTIC → {policy_label} "
                  f"(reference, {sweep_label} distribution across {len(sweep_results)} runs)",
            figsize=(24.0, 12.0),
            shuffling_factors=reference["shuffling_factors"],
            whisker_dfs=[r["changes_df"] for r in sweep_results],
            whisker_style="violin",
            whisker_note=f"{sweep_label} sweep",
        )
        pdf.savefig(fig)
        plt.close(fig)

        for start in range(0, len(sweep_results), rows_per_page):
            chunk = sweep_results[start:start + rows_per_page]
            fig, axes = plt.subplots(rows_per_page, 1, figsize=(22.0, 4.5 * rows_per_page))
            axes = np.atleast_1d(axes)
            for row_ax, run in zip(axes, chunk):
                create_grouped_bar_chart_absolute_changes(
                    run["changes_df"], title=run["label"], ax=row_ax, shuffling_factors=run["shuffling_factors"],
                )
            for row_ax in axes[len(chunk):]:
                row_ax.set_visible(False)
            fig.subplots_adjust(left=0.04, right=0.96, top=0.95, bottom=0.06, hspace=0.9)
            pdf.savefig(fig)
            plt.close(fig)

    render_sub_chapter(f"Calib-Year Sensitivity ({policy_label})", "calib-year", calib_sweep_results)
    render_sub_chapter(f"sigma_dom Sensitivity ({policy_label})", "sigma_dom", elasticity_groups["sigma_dom"])
    render_sub_chapter(f"sigma_imp Sensitivity ({policy_label})", "sigma_imp", elasticity_groups["sigma_imp"])
    render_sub_chapter(f"sigma_tech Sensitivity ({policy_label})", "sigma_tech", elasticity_groups["sigma_tech"])
    render_sub_chapter(f"CO2-Price-Bound Sensitivity ({policy_label})", "co2price-bound", bound_sweep_results)
    render_sub_chapter(f"Grey-Supply-Source Sensitivity ({policy_label})", "grey-supply-source", grey_source_sweep_results)


def generate_shuffling_sensitivity_report(
    cache_dir: Path,
    output_pdf: Path,
    *,
    run_model: str = "green-grey-scrap",
    co2price_mode: str = "all",
    carbon_price_bound: str = "MID",
    alpha_green: str = "historic",
    green_grey_share_mode: str = "fixed",
    scenario_pkbudg: str = "1000",
    export_subsidy: bool = True,
    export_subsidy_pct: float = 1.0,
    year: int = 2035,
    base_calib_year: str | None = None,
    base_elasticity_profile: str = "default",
    calib_year_start: int = 2018,
    calib_year_end: int = 2023,
    grey_supply_source: str = ms.GREY_SUPPLY_SOURCE_DEFAULT,
    rows_per_page: int = ROWS_PER_PAGE,
) -> Path:
    """Build the shuffling-sensitivity PDF report (3-technology version).

    Raises FileNotFoundError (listing the exact run_future_scenarios.py
    commands to fill the gaps) if any required cache is missing.
    """
    if base_calib_year is None:
        base_calib_year = str(ms.FUTURE_BASE_CALIB_YEAR)

    specs = build_run_specs(
        cache_dir, run_model=run_model, co2price_mode=co2price_mode, alpha_green=alpha_green,
        green_grey_share_mode=green_grey_share_mode, scenario_pkbudg=scenario_pkbudg,
        export_subsidy=export_subsidy, export_subsidy_pct=export_subsidy_pct, year=year,
        base_calib_year=base_calib_year, base_elasticity_profile=base_elasticity_profile,
        calib_year_start=calib_year_start, calib_year_end=calib_year_end,
        carbon_price_bound=carbon_price_bound, grey_supply_source=grey_supply_source,
    )

    missing = [s for s in specs if not s["cache_path"].exists()]
    if missing:
        lines = [f"Missing {len(missing)} of {len(specs)} required cache(s) for the shuffling sensitivity report:"]
        for s in missing:
            lines.append(f"  {s['label']}: expected {s['cache_path'].name}")
            lines.append(
                "    -> " + run_command_hint(
                    s["calib_year"], s["elasticity_profile"], run_model=run_model, co2price_mode=co2price_mode,
                    alpha_green=alpha_green, green_grey_share_mode=green_grey_share_mode,
                    scenario_pkbudg=scenario_pkbudg, year=year, export_subsidy=export_subsidy,
                    export_subsidy_pct=export_subsidy_pct, carbon_price_bound=s["carbon_price_bound"],
                    grey_supply_source=s["grey_supply_source"],
                )
            )
        raise FileNotFoundError("\n".join(lines))

    # Reference cache is enough to confirm this is a scrap-capable bundle; a sweep is
    # homogeneous in bundle by construction (all specs share run_model), so one check
    # covers the whole report.
    reference_spec = next(s for s in specs if s["label"] == "reference")
    _warn_if_missing_scrap(load_pickle(reference_spec["cache_path"]), reference_spec["cache_path"])

    results = _build_sensitivity_results(specs, _load_domestic_cbam_pair, year)
    if not results:
        raise ValueError("No cached run had both a DOMESTIC and a CBAM scenario -- nothing to report.")

    subsidy_results = _build_sensitivity_results(
        specs, _load_domestic_cbam_subsidy_pair, year, target_desc="CBAM+ExportSubsidy"
    )
    if not subsidy_results:
        print("  WARNING: No cached run had both a DOMESTIC and a CBAM+ExportSubsidy scenario -- "
              "skipping the CBAM+ExportSubsidy section")

    calib_sweep_results = [r for r in results if r["sweep"] == "calib-year"]
    elasticity_sweep_results = [r for r in results if r["sweep"] == "elasticity"]
    elasticity_groups = group_elasticity_sweep_by_factor(elasticity_sweep_results)
    bound_sweep_results = [r for r in results if r["sweep"] == "co2price-bound"]
    grey_source_sweep_results = [r for r in results if r["sweep"] == "grey-supply-source"]

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_pdf) as pdf:
        _make_text_summary_page(
            pdf, "Resource-Shuffling Sensitivity Report (green/grey/scrap)",
            [
                f"Year: {year}",
                f"Config: run-model={run_model}, co2price={co2price_mode}, co2price-bound={carbon_price_bound}, "
                f"alpha-green={alpha_green}, "
                f"green-grey-share-mode={green_grey_share_mode}, scenario-PkBudg={scenario_pkbudg}, "
                f"grey-supply-source={grey_supply_source}",
                f"Reference: calib-year={base_calib_year}, elasticity-profile={base_elasticity_profile}",
                f"Calib-year sweep ({len(calib_sweep_results)}): {', '.join(r['calib_year'] for r in calib_sweep_results)}",
                f"sigma_dom sweep ({len(elasticity_groups['sigma_dom'])}): "
                f"{', '.join(r['elasticity_profile'] for r in elasticity_groups['sigma_dom'])}",
                f"sigma_imp sweep ({len(elasticity_groups['sigma_imp'])}): "
                f"{', '.join(r['elasticity_profile'] for r in elasticity_groups['sigma_imp'])}",
                f"sigma_tech sweep ({len(elasticity_groups['sigma_tech'])}): "
                f"{', '.join(r['elasticity_profile'] for r in elasticity_groups['sigma_tech'])}",
                "" if base_calib_year == str(ms.FUTURE_BASE_CALIB_YEAR) else
                f"(Elasticity-profile sweeps only shown when base-calib-year={ms.FUTURE_BASE_CALIB_YEAR}; "
                f"this run uses base-calib-year={base_calib_year}.)",
                f"co2price-bound sweep ({len(bound_sweep_results)}): "
                f"{', '.join(r['carbon_price_bound'] for r in bound_sweep_results)}",
                f"grey-supply-source sweep ({len(grey_source_sweep_results)}): "
                f"{', '.join(r['grey_supply_source'] for r in grey_source_sweep_results)}",
                f"CBAM+ExportSubsidy section: {len(subsidy_results)} of {len(specs)} cached runs available"
                + ("." if subsidy_results else " -- section skipped (no cache had the export-subsidy scenario)."),
                "",
                "DOMESTIC -> CBAM section: reference run (plain), then reference run with sensitivity-distribution "
                "overlay across every sweep run combined, then one sub-chapter per dimension (calib-year, "
                "sigma_dom, sigma_imp, sigma_tech, co2price-bound, grey-supply-source) with its own "
                f"reference+violin summary figure and individual runs ({rows_per_page} runs per page).",
                "Same structure repeats for a DOMESTIC -> CBAM+ExportSubsidy section (if available). "
                "Final page: summary table covering every run from both sections (see the Policy column).",
            ],
        )

        _render_sensitivity_pdf_section(pdf, results, "CBAM", rows_per_page)
        summary_rows = [{**r, "policy": "CBAM"} for r in results]

        if subsidy_results:
            _render_sensitivity_pdf_section(pdf, subsidy_results, "CBAM+ExportSubsidy", rows_per_page)
            summary_rows += [{**r, "policy": "CBAM+ExportSubsidy"} for r in subsidy_results]

        _render_shuffling_summary_table(pdf, summary_rows)

    print(f"  Saved: {output_pdf}")
    return output_pdf


def _generate_domestic_vs_target_bar_charts(
    domestic_data: dict,
    target_data: dict,
    target_label: str,
    target_slug: str,
    output_dir: Path,
    year: int | None,
    years_filter: list[int] | None,
) -> None:
    """Absolute-change bar charts (aggregate + per-region grid) for DOMESTIC vs an
    arbitrary target scenario (e.g. CBAM, or CBAM+ExportSubsidy)."""
    print("  Calculating absolute changes...")
    changes_df = calculate_domestic_cbam_absolute_changes(
        domestic_data, target_data, years=years_filter
    )

    if changes_df.empty:
        print(f"  WARNING: No data for DOMESTIC vs {target_label} absolute changes")
        return

    year_str = str(year) if year is not None else "all"
    filename = output_dir / f"AbsoluteChanges_DOMESTIC_to_{target_slug}_{year_str}.png"

    fig = create_grouped_bar_chart_absolute_changes(
        changes_df,
        title=f"Absolute Changes: DOMESTIC → {target_label}",
        output_path=filename,
        figsize=(24.0, 12.0)
    )
    plt.close(fig)

    print("  Creating individual region plots...")
    filename_regions = output_dir / f"AbsoluteChanges_Regions_DOMESTIC_to_{target_slug}_{year_str}.png"

    fig_regions = create_individual_region_plots(
        changes_df,
        title=f"Absolute Changes: DOMESTIC → {target_label} (by Region)",
        output_path=filename_regions,
        figsize=(24.0, 13.5)
    )
    plt.close(fig_regions)


def generate_default_shuffling_outputs(
    input_path=None, output_dir=None, year=None, scenario_patterns=None
) -> None:
    """Produce the full standard set of resource-shuffling outputs (bilateral
    trade-flow % change heatmaps, supply/demand % change heatmaps, and the
    DOMESTIC->CBAM absolute-Mt bar charts) for one cache file -- 3-technology
    (green/grey/scrap) version of viz_resource_shuffling.py's function of the same name.

    Best-effort: if a CBAM_EXPORTSUBSIDY100 scenario is also present, all of the
    above is additionally produced for DOMESTIC vs CBAM+ExportSubsidy.
    """
    if scenario_patterns is None:
        scenario_patterns = ['NO_CO2PRICE', 'DOMESTIC', 'CBAM']

    # Find input file
    if input_path is None:
        default_cache = find_default_cache_file()
        if default_cache is None:
            print("ERROR: Could not find pickle cache file")
            print("Please specify with --input or ensure files exist in outputs/output_no_cet/future/green_grey_scrap/cache/")
            sys.exit(1)
        input_path = str(default_cache)
        print(f"Using default input: {input_path}")

    input_path = Path(input_path)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    # Determine output directory
    if output_dir is None:
        output_dir = default_output_dir(input_path)
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\nLoading data...")
    results_cache = load_pickle(input_path)

    if not isinstance(results_cache, dict) or "scenarios_dfs" not in results_cache:
        print("ERROR: Input file does not have expected structure (dict with 'scenarios_dfs' key)")
        sys.exit(1)

    _warn_if_missing_scrap(results_cache, input_path)

    # Extract scenarios
    scenarios_dfs = results_cache["scenarios_dfs"]

    # Find scenarios matching patterns
    scenario_names = []
    scenario_data = []

    for pattern in scenario_patterns:
        found = None
        for name, data in scenarios_dfs.items():
            if pattern.upper() in name.upper():
                found = data
                scenario_names.append(name)
                scenario_data.append(data)
                print(f"  Found {pattern}: {name}")
                break
        if found is None:
            print(f"  WARNING: No scenario found matching '{pattern}'")
            print(f"  Available scenarios: {list(scenarios_dfs.keys())}")

    if len(scenario_data) < 2:
        print("\nERROR: Need at least 2 scenarios for comparison")
        sys.exit(1)

    # Determine year to use
    if year is not None:
        year = year
    else:
        years = get_available_years(scenario_data[0])
        if years:
            year = years[0]
        else:
            year = None

    print(f"\nUsing year: {year}")
    years_filter = [year] if year is not None else None

    # Find indices for each pattern
    no_co2_idx = None
    domestic_idx = None
    cbam_idx = None

    for idx, name in enumerate(scenario_names):
        upper_name = name.upper()
        if 'NO_CO2' in upper_name or 'NO_CO2PRICE' in upper_name:
            no_co2_idx = idx
        if 'DOMESTIC' in upper_name:
            domestic_idx = idx
        if 'CBAM' in upper_name:
            cbam_idx = idx

    cbam_subsidy_name, cbam_subsidy_data = None, None
    for name, data in scenarios_dfs.items():
        if "CBAM_EXPORTSUBSIDY100" in name.upper():
            cbam_subsidy_name, cbam_subsidy_data = name, data
            break
    if cbam_subsidy_data is None:
        print("  WARNING: No CBAM+ExportSubsidy scenario found -- skipping ETS-vs-CBAM+ExportSubsidy outputs")

    # Define comparison pairs (baseline, target, label)
    comparisons = []

    if no_co2_idx is not None and domestic_idx is not None:
        comparisons.append((
            scenario_data[no_co2_idx],
            scenario_data[domestic_idx],
            scenario_names[no_co2_idx],
            scenario_names[domestic_idx],
            "NO_CO2PRICE_to_DOMESTIC"
        ))

    if no_co2_idx is not None and cbam_idx is not None:
        comparisons.append((
            scenario_data[no_co2_idx],
            scenario_data[cbam_idx],
            scenario_names[no_co2_idx],
            scenario_names[cbam_idx],
            "NO_CO2PRICE_to_CBAM"
        ))

    if domestic_idx is not None and cbam_idx is not None:
        comparisons.append((
            scenario_data[domestic_idx],
            scenario_data[cbam_idx],
            scenario_names[domestic_idx],
            scenario_names[cbam_idx],
            "DOMESTIC_to_CBAM"
        ))

    if no_co2_idx is not None and cbam_subsidy_data is not None:
        comparisons.append((
            scenario_data[no_co2_idx],
            cbam_subsidy_data,
            scenario_names[no_co2_idx],
            cbam_subsidy_name,
            "NO_CO2PRICE_to_CBAM_EXPORTSUBSIDY100"
        ))

    if domestic_idx is not None and cbam_subsidy_data is not None:
        comparisons.append((
            scenario_data[domestic_idx],
            cbam_subsidy_data,
            scenario_names[domestic_idx],
            cbam_subsidy_name,
            "DOMESTIC_to_CBAM_EXPORTSUBSIDY100"
        ))

    if not comparisons:
        print("ERROR: No valid comparison pairs found")
        sys.exit(1)

    print(f"\nWill generate comparisons:")
    for baseline, target, b_name, t_name, label in comparisons:
        print(f"  {b_name} -> {t_name}")

    # Generate absolute quantity tables for NO_CO2PRICE baseline
    print("\nGenerating absolute quantity tables for NO_CO2PRICE baseline...")
    if no_co2_idx is not None:
        no_co2_data = scenario_data[no_co2_idx]
        no_co2_name = scenario_names[no_co2_idx]

        # Generate bilateral trade flow absolute quantity tables (fossil/RES/scrap/total)
        for tech in TECH_ORDER + ["total"]:
            if tech == "total":
                qij = no_co2_data.get("q_ij_e", pd.DataFrame())
                if qij.empty:
                    print(f"  WARNING: No q_ij_e data for {no_co2_name}")
                    continue
                data = qij.copy()
                if years_filter is not None and "year" in data.columns:
                    data = data[data["year"].isin(set(years_filter))]
                if "quantity_e_Mt" not in data.columns:
                    data["quantity_e_Mt"] = data["quantity_e"] / 1e6
                grouped = data.groupby(["j", "i"], as_index=False)["quantity_e_Mt"].sum()
                matrix = grouped.pivot(index="j", columns="i", values="quantity_e_Mt")
                tech_label = "Total"
            else:
                qij = no_co2_data.get("q_ij_e", pd.DataFrame())
                if qij.empty:
                    print(f"  WARNING: No q_ij_e data for {no_co2_name}")
                    continue
                data = qij.copy()
                if years_filter is not None and "year" in data.columns:
                    data = data[data["year"].isin(set(years_filter))]
                if "e" in data.columns:
                    data = data[data["e"] == tech]
                if data.empty:
                    print(f"  WARNING: No data for {no_co2_name} - {tech}")
                    continue
                if "quantity_e_Mt" not in data.columns:
                    data["quantity_e_Mt"] = data["quantity_e"] / 1e6
                grouped = data.groupby(["j", "i"], as_index=False)["quantity_e_Mt"].sum()
                matrix = grouped.pivot(index="j", columns="i", values="quantity_e_Mt")
                tech_label = tech.upper()

            if matrix.empty:
                print(f"  WARNING: Empty matrix for {no_co2_name} - {tech_label}")
                continue

            regions = sorted(set(matrix.index) | set(matrix.columns))
            matrix = matrix.reindex(index=regions, columns=regions).fillna(0.0)

            matrix["Total"] = matrix.sum(axis=1)
            total_row = matrix.sum(axis=0)
            total_row["Total"] = float(matrix.sum().sum())
            total_df = pd.DataFrame([total_row])
            total_df.index = ["Total"]
            matrix = pd.concat([matrix, total_df])

            clean_tech = tech.replace("_", "").replace(" ", "")
            clean_name = no_co2_name.replace("_", "").replace(" ", "")
            filename = output_dir / f"Absolute_TradeFlow_{clean_name}_{clean_tech}.png"

            fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
            ax = fig.add_subplot(111)
            ax.axis("off")

            formatted_values = matrix.round(2).values
            table = ax.table(
                cellText=formatted_values,
                colLabels=matrix.columns,
                rowLabels=matrix.index,
                cellLoc="center",
                loc="center"
            )
            table.auto_set_font_size(False)
            table.set_fontsize(6)
            table.scale(0.425, 0.95)

            body_rows = list(matrix.index)
            body_cols = list(matrix.columns)

            if "Total" in matrix.index and "Total" in matrix.columns:
                no_total_matrix = matrix.drop(index="Total", columns="Total")
            elif "Total" in matrix.index:
                no_total_matrix = matrix.drop(index="Total")
            elif "Total" in matrix.columns:
                no_total_matrix = matrix.drop(columns="Total")
            else:
                no_total_matrix = matrix.copy()

            if not no_total_matrix.empty:
                values_flat = no_total_matrix.values.flatten()
                sorted_values = np.sort(values_flat)[::-1]
                if len(sorted_values) > 30:
                    top_30_values = sorted_values[:30]
                    threshold = top_30_values[-1]
                else:
                    top_30_values = sorted_values
                    threshold = sorted_values[-1] if len(sorted_values) > 0 else 0

                top_value = float(top_30_values[0]) if len(top_30_values) > 0 else 1.0
                if top_value > 0:
                    color_map = {}
                    for v in top_30_values:
                        norm = max(0.0, min(1.0, (float(v) - threshold) / (top_value - threshold))) if top_value != threshold else 1.0
                        inv_norm = 1.0 - norm
                        r = int(100 + (230 - 100) * inv_norm)
                        g = int(149 + (240 - 149) * inv_norm)
                        b = int(237 + (255 - 237) * inv_norm)
                        r = max(0, min(255, r))
                        g = max(0, min(255, g))
                        b = max(0, min(255, b))
                        color_map[float(v)] = f"#{r:02x}{g:02x}{b:02x}"
                else:
                    color_map = {}

                colored_values = {}
                for v in top_30_values:
                    fv = float(v)
                    if fv not in colored_values:
                        colored_values[fv] = color_map.get(fv, "#ffffff")
            else:
                colored_values = {}

            for row_idx in range(len(body_rows)):
                row_label = body_rows[row_idx]
                for col_idx in range(len(body_cols)):
                    col_label = body_cols[col_idx]
                    cell = table[row_idx + 1, col_idx]
                    cell.set_edgecolor("#666666")
                    cell.get_text().set_color("#000000")

                    if row_label == "Total" or col_label == "Total":
                        cell.set_facecolor("#f0f0f0")
                    else:
                        cell_value = float(matrix.iloc[row_idx, col_idx])
                        if cell_value in colored_values:
                            cell.set_facecolor(colored_values[cell_value])
                        else:
                            cell.set_facecolor("#ffffff")

            for col_idx in range(len(body_cols)):
                header_cell = table[0, col_idx]
                header_cell.set_facecolor("#f0f0f0")
                header_cell.set_edgecolor("#666666")
                header_cell.get_text().set_color("#000000")

            for row_idx in range(len(body_rows)):
                row_header = table[row_idx + 1, -1]
                row_header.set_facecolor("#f0f0f0")
                row_header.set_edgecolor("#666666")
                row_header.get_text().set_color("#000000")

            fig.suptitle(f"Absolute Bilateral Trade Flows: {no_co2_name} ({tech_label})", fontsize=14, weight="bold", y=0.99)
            subtitle = "Rows are importing regions; columns are exporting regions. Values are in Mt. Top 30 values (excluding Totals) are highlighted in blue."
            fig.text(0.5, 0.925, subtitle, ha="center", fontsize=9)
            fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.12)
            fig.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"  Saved: {filename}")
            plt.close(fig)

        # Generate Supply/Demand absolute quantity table
        qsc_e = no_co2_data.get("qsc_e", pd.DataFrame())
        qd_e = no_co2_data.get("qd_e", pd.DataFrame())

        if qsc_e.empty or qd_e.empty:
            print(f"  WARNING: No supply/demand data for {no_co2_name}")
        else:
            if years_filter is not None:
                if "year" in qsc_e.columns:
                    qsc_e = qsc_e[qsc_e["year"].isin(set(years_filter))]
                if "year" in qd_e.columns:
                    qd_e = qd_e[qd_e["year"].isin(set(years_filter))]

            all_regions = sorted(
                set(qsc_e["region"].unique()) |
                set(qd_e["region"].unique())
            )

            result_data = {}
            for region in all_regions:
                row = {"region": region}

                for tech in TECH_ORDER:
                    qsc_tech = qsc_e[(qsc_e["region"] == region) & (qsc_e["e"] == tech)]
                    row[f"qsc_{tech}"] = float(qsc_tech["production_e"].sum()) / 1e6 if not qsc_tech.empty else 0.0

                qsc_data = qsc_e[qsc_e["region"] == region]
                row["qsc"] = float(qsc_data["production_e"].sum()) / 1e6 if not qsc_data.empty else 0.0

                for tech in TECH_ORDER:
                    qd_tech = qd_e[(qd_e["region"] == region) & (qd_e["e"] == tech)]
                    row[f"qd_{tech}"] = float(qd_tech["q_dom_e"].sum()) / 1e6 if not qd_tech.empty else 0.0

                qd_data = qd_e[qd_e["region"] == region]
                row["qd"] = float(qd_data["q_dom_e"].sum()) / 1e6 if not qd_data.empty else 0.0

                row["qe"] = row["qsc"] - row["qd"]

                for tech in TECH_ORDER:
                    qsc_val = row[f"qsc_{tech}"]
                    qd_val = row[f"qd_{tech}"]
                    row[f"qe_{tech}"] = qsc_val - qd_val

                result_data[region] = row

            if result_data:
                result_df = pd.DataFrame.from_dict(result_data, orient="index")

                column_order = [
                    "qsc", "qsc_RES", "qsc_fossil", "qsc_scrap",
                    "qd", "qd_RES", "qd_fossil", "qd_scrap",
                    "qe", "qe_RES", "qe_fossil", "qe_scrap",
                ]
                column_order = [col for col in column_order if col in result_df.columns]
                result_df = result_df[column_order]

                sum_row = {"region": "Total"}
                for col in result_df.columns:
                    sum_row[col] = float(result_df[col].sum())
                result_df = pd.concat([result_df, pd.DataFrame([sum_row]).set_index("region")])

                clean_name = no_co2_name.replace("_", "").replace(" ", "")
                filename = output_dir / f"Absolute_SupplyDemand_{clean_name}.png"

                fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
                ax = fig.add_subplot(111)
                ax.axis("off")

                formatted_values = result_df.round(2).values
                table = ax.table(
                    cellText=formatted_values,
                    colLabels=result_df.columns,
                    rowLabels=result_df.index,
                    cellLoc="center",
                    loc="center"
                )
                table.auto_set_font_size(False)
                table.set_fontsize(6)
                table.scale(0.65, 0.95)  # Widened from 0.5 to accommodate 12 columns (was 9)

                body_rows = list(result_df.index)
                body_cols = list(result_df.columns)
                for row_idx in range(len(body_rows)):
                    for col_idx in range(len(body_cols)):
                        cell = table[row_idx + 1, col_idx]
                        cell.set_facecolor("#ffffff")
                        cell.set_edgecolor("#666666")
                        cell.get_text().set_color("#000000")

                for col_idx in range(len(body_cols)):
                    header_cell = table[0, col_idx]
                    header_cell.set_facecolor("#f0f0f0")
                    header_cell.set_edgecolor("#666666")
                    header_cell.get_text().set_color("#000000")

                for row_idx in range(len(body_rows)):
                    row_header = table[row_idx + 1, -1]
                    row_header.set_facecolor("#f0f0f0")
                    row_header.set_edgecolor("#666666")
                    row_header.get_text().set_color("#000000")

                fig.suptitle(f"Absolute Supply/Demand: {no_co2_name}", fontsize=14, weight="bold", y=0.99)
                subtitle = (
                    "Rows are regions. Columns: qsc, qsc_RES, qsc_fossil, qsc_scrap, qd, qd_RES, qd_fossil, "
                    "qd_scrap, qe, qe_RES, qe_fossil, qe_scrap (all in Mt)."
                )
                fig.text(0.5, 0.925, subtitle, ha="center", fontsize=9)
                fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.12)
                fig.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"  Saved: {filename}")
                plt.close(fig)

    # Generate visualizations
    print("\nGenerating heatmaps...")

    for baseline_data, target_data, b_name, t_name, comp_label in comparisons:
        for tech in TECH_ORDER + ["total"]:
            if tech == "total":
                pct_table = total_trade_change_table(
                    baseline_data, target_data, years=years_filter
                )
                tech_label = "Total"
            else:
                pct_table = bilateral_trade_change_table(
                    baseline_data, target_data, tech=tech, years=years_filter
                )
                tech_label = tech.upper()

            if pct_table.empty:
                print(f"  WARNING: No data for {comp_label} - {tech_label}")
                continue

            title = f"Bilateral Trade Flow % Change: {b_name} → {t_name} ({tech_label})"
            subtitle = "Rows are importing regions; columns are exporting regions. Cells show percentage changes in bilateral trade quantities."

            clean_tech = tech.replace("_", "").replace(" ", "")
            clean_comp = comp_label.replace("_", "").replace(" ", "")
            filename = output_dir / f"TradeFlow_pctChange_{clean_comp}_{clean_tech}.png"

            fig = create_heatmap(
                pct_table,
                title=title,
                subtitle=subtitle,
                output_path=filename,
                max_abs=MAX_ABS_PCT,
                table_scale=(0.425, 0.95),
            )
            plt.close(fig)

    # Generate supply/demand comparison tables
    print("\nGenerating supply/demand tables...")

    for baseline_data, target_data, b_name, t_name, comp_label in comparisons:
        supply_demand_table = build_supply_demand_pct_table(
            baseline_data, target_data, years=years_filter
        )

        if supply_demand_table.empty:
            print(f"  WARNING: No supply/demand data for {comp_label}")
            continue

        title = f"Supply/Demand % Change: {b_name} → {t_name}"
        subtitle = (
            "Rows are regions. Columns show percentage changes for: "
            "qsc (total production), qsc_RES, qsc_fossil, qsc_scrap, qd (total demand), qd_RES, qd_fossil, "
            "qd_scrap, qe (net export = qsc-qd), qe_RES, qe_fossil, qe_scrap."
        )

        clean_comp = comp_label.replace("_", "").replace(" ", "")
        filename = output_dir / f"SupplyDemand_pctChange_{clean_comp}.png"

        fig = create_heatmap(
            supply_demand_table,
            title=title,
            subtitle=subtitle,
            output_path=filename,
            max_abs=MAX_ABS_PCT,
            table_scale=(0.65, 0.95),  # Widened from 0.5 to accommodate 12 columns (was 9)
        )
        plt.close(fig)

    # Generate bar charts: DOMESTIC vs CBAM, and (best-effort) DOMESTIC vs CBAM+ExportSubsidy
    domestic_data = scenario_data[domestic_idx] if domestic_idx is not None else None
    cbam_data = scenario_data[cbam_idx] if cbam_idx is not None else None

    print("\nGenerating DOMESTIC vs CBAM absolute changes bar chart...")
    if domestic_data is not None and cbam_data is not None:
        _generate_domestic_vs_target_bar_charts(
            domestic_data, cbam_data, "CBAM", "CBAM", output_dir, year, years_filter
        )
    else:
        print("  WARNING: Could not find both DOMESTIC and CBAM scenarios for absolute changes bar chart")
        print(f"  Available scenarios: {scenario_names}")

    if domestic_data is not None and cbam_subsidy_data is not None:
        print("\nGenerating DOMESTIC vs CBAM+ExportSubsidy absolute changes bar chart...")
        _generate_domestic_vs_target_bar_charts(
            domestic_data, cbam_subsidy_data, "CBAM+ExportSubsidy", "CBAM_EXPORTSUBSIDY100",
            output_dir, year, years_filter
        )

    print("\nDone!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Generate heatmap visualizations of bilateral trade flow percentage changes '
                     'between CO2 pricing scenarios, for the 3-technology (green/grey/scrap) '
                     'green-grey-scrap model. See viz_resource_shuffling.py for the 2-technology '
                     '(green/grey) counterpart.'
    )
    parser.add_argument(
        '--mode',
        choices=['single', 'sensitivity'],
        default='single',
        help="'single' (default): the original per-cache PNG outputs, via --input/--year/--output-dir/--scenario-patterns. "
             "'sensitivity': the shuffling-sensitivity PDF report (--output-pdf and the calib-year/elasticity-profile flags below)."
    )
    parser.add_argument(
        '--input', '-i',
        type=str,
        default=None,
        help='[single mode] Path to pickle cache file (default: most recent in default cache directory)'
    )
    parser.add_argument(
        '--year', '-y',
        type=int,
        default=None,
        help='[single mode] Specific year to analyze (default: uses first available year). '
             '[sensitivity mode] Projection year to compare (default: 2035).'
    )
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help='[single mode] Directory to save output figures (default: <bundle>/resource_shuffling/, next to the cache/ folder)'
    )
    parser.add_argument(
        '--scenario-patterns',
        nargs=3,
        default=['NO_CO2PRICE', 'DOMESTIC', 'CBAM'],
        help='[single mode] Patterns to match scenarios (default: NO_CO2PRICE DOMESTIC CBAM)'
    )

    # --- sensitivity mode only ---
    parser.add_argument('--cache-dir', default=None,
                         help='[sensitivity mode] Directory containing future_results_cache_*.pkl files '
                              '(default: derived from --run-model, e.g. '
                              'outputs/output_no_cet/future/green_grey_scrap/cache).')
    parser.add_argument('--output-pdf', default=None,
                         help='[sensitivity mode] Output PDF path (default: <cache-dir>/../resource_shuffling/ShufflingSensitivityReport_<year>.pdf).')
    parser.add_argument('--run-model', default='green-grey-scrap', choices=sorted(_BUNDLE_FOLDER_BY_RUN_MODEL.keys()),
                         help="[sensitivity mode] Which bundle to read (and, via cache-key matching, "
                              "which run_future_scenarios.py run to compare against). Also selects the "
                              "default --cache-dir when that flag isn't given explicitly. Defaults to "
                              "green-grey-scrap for this script; other choices are accepted for debugging "
                              "(a 2-tech cache just reads 0 in every scrap column, with a warning).")
    parser.add_argument('--co2price', default='all', choices=['all', 'cbam', 'domestic', 'none'])
    parser.add_argument('--co2price-bound', dest='co2price_bound', default=ms.CARBON_PRICE_BOUND,
                         choices=ms.CARBON_PRICE_BOUNDS,
                         help='[sensitivity mode] EU ETS price trajectory (Bound) used by the caches to load: LOW, MID (default), HIGH, or MAX.')
    parser.add_argument('--alpha-green', default='historic', choices=['historic', 'homogeneous'])
    parser.add_argument('--green-grey-share-mode', default='equal',
                         choices=['equal', 'shares', 'single-RES', 'single-fossil', 'single-scrap'])
    parser.add_argument('--scenario-PkBudg', dest='scenario_pkbudg', default='1000', choices=['650', '1000', 'both'])
    parser.add_argument('--export-subsidy', dest='export_subsidy', action='store_true', default=True,
                         help='[sensitivity mode] Default True: this chart does not need the export-subsidy '
                              'scenarios itself, but defaulting on shares the same cache '
                              'viz_carbon_accounting.py --mode sensitivity already requires by default.')
    parser.add_argument('--no-export-subsidy', dest='export_subsidy', action='store_false')
    parser.add_argument('--export-subsidy-pct', type=float, default=1.0)
    parser.add_argument('--base-calib-year', default=str(ms.FUTURE_BASE_CALIB_YEAR))
    parser.add_argument('--base-elasticity-profile', default='default', choices=sorted(ms.ELASTICITY_PROFILES.keys()))
    parser.add_argument('--calib-year-start', type=int, default=2018)
    parser.add_argument('--calib-year-end', type=int, default=2024)
    parser.add_argument('--grey-supply-source', dest='grey_supply_source', default=ms.GREY_SUPPLY_SOURCE_DEFAULT,
                         choices=sorted(ms.GREY_SUPPLY_SOURCES.keys()),
                         help="[sensitivity mode] Grey/fossil steel supply-curve data source used as the "
                              f"reference (default: {ms.GREY_SUPPLY_SOURCE_DEFAULT}). The sources in "
                              "config.model_settings.GREY_SUPPLY_SWEEP_SOURCES (the Steel-IQ "
                              "iron-ore / coking-coal scenarios) plus the default source are swept as "
                              "their own sensitivity dimension.",
                         metavar="SOURCE")
    parser.add_argument('--rows-per-page', type=int, default=ROWS_PER_PAGE)

    parser.add_argument('--co2-int-src', dest='co2_int_src', default=ms.CO2_INT_SOURCE_DEFAULT,
                         choices=ms.CO2_INT_SOURCES,
                         help="CO2-intensity source of the cached runs to read (same as "
                              "run_future_scenarios.py --co2-int-src; default: "
                              f"{ms.CO2_INT_SOURCE_DEFAULT}).")
    parser.add_argument('--cbam-basis', dest='cbam_basis', default=ms.CBAM_BASIS_DEFAULT,
                         choices=ms.CBAM_BASES,
                         help="CBAM basis of the cached runs to read (same as "
                              "run_future_scenarios.py --cbam-basis; default: "
                              f"{ms.CBAM_BASIS_DEFAULT}).")
    parser.add_argument('--cbam-import-weight', dest='cbam_import_weight', type=float,
                         default=ms.CBAM_IMPORT_WEIGHT_DEFAULT, metavar='W',
                         help="Import-average CBAM weight of the cached runs to read (same as "
                              "run_future_scenarios.py --cbam-import-weight; default: 0).")
    parser.add_argument('--region-set', dest='region_set', choices=ms.REGION_SETS, default=ms.REGION_SET,
                        help="Region set of the cached runs to read (same as run_future_scenarios.py "
                             "--region-set; default: %(default)s). Non-REMIND sensitivity reports default "
                             "to <bundle>/<region set>/.")
    args = parser.parse_args()
    ms.CO2_INT_SOURCE = args.co2_int_src  # read by the cache-key builder
    ms.CBAM_BASIS = args.cbam_basis  # read by the cache-key builder
    ms.CBAM_IMPORT_WEIGHT = args.cbam_import_weight  # read by the cache-key builder
    ms.REGION_SET = args.region_set  # read by the cache-key builder

    if args.mode == 'sensitivity':
        cache_dir = Path(args.cache_dir) if args.cache_dir else _default_cache_dir_for_run_model(args.run_model)
        year = args.year if args.year is not None else 2035
        output_pdf = Path(args.output_pdf) if args.output_pdf else default_report_pdf(cache_dir, OUTPUT_SUBDIR, "ShufflingSensitivityReport", year)
        generate_shuffling_sensitivity_report(
            cache_dir, output_pdf,
            run_model=args.run_model, co2price_mode=args.co2price, carbon_price_bound=args.co2price_bound,
            alpha_green=args.alpha_green,
            green_grey_share_mode=args.green_grey_share_mode, scenario_pkbudg=args.scenario_pkbudg,
            export_subsidy=args.export_subsidy, export_subsidy_pct=args.export_subsidy_pct, year=year,
            base_calib_year=args.base_calib_year, base_elasticity_profile=args.base_elasticity_profile,
            calib_year_start=args.calib_year_start, calib_year_end=args.calib_year_end,
            grey_supply_source=args.grey_supply_source,
            rows_per_page=args.rows_per_page,
        )
        return

    generate_default_shuffling_outputs(args.input, args.output_dir, args.year, args.scenario_patterns)


if __name__ == '__main__':
    main()
