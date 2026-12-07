"""
viz_resource_shuffling.py — Bilateral Trade Flow and Supply/Demand Percentage Change Heatmaps
================================================================================================

Generates heatmap visualizations comparing percentage changes between different CO2 pricing scenarios:
NO_CO2PRICE, DOMESTIC_CO2PRICE, CBAM.

Input:
    - Pickle cache files containing scenario results with q_ij_e, qsc_e, qd_e data
      Expected structure: dict with 'scenarios_dfs' key containing scenario data
      Each scenario contains DataFrames including bilateral trade flows and production/demand data

Output:
    - 9 heatmap PNG files for bilateral trade flows (3 comparisons × 3 technologies):
      1. NO_CO2PRICE vs DOMESTIC_CO2PRICE: fossil, RES, total
      2. NO_CO2PRICE vs CBAM: fossil, RES, total  
      3. DOMESTIC_CO2PRICE vs CBAM: fossil, RES, total

    - 3 heatmap PNG files for supply/demand analysis (one per comparison):
      Columns: qsc, qsc_RES, qsc_fossil, qd, qd_RES, qd_fossil, qe, qe_RES, qe_fossil
      Where qe = qsc - qd (net export)
      qsc = sum(qsc_RES + qsc_fossil), qd = sum(qd_RES + qd_fossil)

    - 4 plain PNG files for absolute quantities of NO_CO2PRICE baseline:
      1. Absolute_TradeFlow_<name>_fossil.png
      2. Absolute_TradeFlow_<name>_RES.png
      3. Absolute_TradeFlow_<name>_Total.png
      4. Absolute_SupplyDemand_<name>.png
      All values in Mt, with Total column/row for each table.

    - 2 bar chart PNG files for DOMESTIC vs CBAM absolute changes:
      1. AbsoluteChanges_DOMESTIC_to_CBAM_{year}.png - All regions on one axis
      2. AbsoluteChanges_Regions_DOMESTIC_to_CBAM_{year}.png - 3x4 grid with individual region plots
      Both show absolute changes (in Mt) for qsc, qe_EUR, qd, qe_nonEUR by region and technology (RES/fossil)

    Each heatmap shows:
    - Rows: regions
    - Columns: metrics or partner regions
    - Cells: percentage change from baseline to target scenario (rounded to 1 decimal)
    - Color scale: red (decrease), white (no change), blue (increase)

Usage:
    python src/viz_resource_shuffling.py --input outputs/output_no_cet/future/green_grey/cache/future_results_cache_*.pkl
    
    Or with default path:
    python src/viz_resource_shuffling.py

    Optional arguments:
    --year: Specific year to analyze (default: uses first available year)
    --output-dir: Directory to save output figures (default: <bundle>/resource_shuffling/)
    --scenario-patterns: Patterns to match scenarios (default: NO_CO2PRICE DOMESTIC CBAM)
"""

import argparse
import pickle
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.backends.backend_pdf import PdfPages

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
if str(_root / "run") not in sys.path:
    sys.path.insert(0, str(_root / "run"))

from config import model_settings as ms
from viz_sweep_common import (
    build_run_specs,
    default_calib_year_sweep,
    default_report_pdf,
    default_elasticity_profile_sweep,
    group_elasticity_sweep_by_factor,
    resolve_cache_path as sweep_resolve_cache_path,
    run_command_hint,
)


# Default paths and settings
DEFAULT_BASE_DIR = Path("outputs") / "output_no_cet" / "future" / "green_grey"
DEFAULT_CACHE_DIR = DEFAULT_BASE_DIR / "cache"


# Default output folder (single-mode figures and sensitivity PDF): a resource_shuffling/ subfolder of
# the bundle folder, i.e. next to its cache/ folder rather than inside it.
OUTPUT_SUBDIR = "resource_shuffling"

# CBAM basis of the run(s) being plotted (ms.cbam_basis_title), added as a second title line
# to every figure. Set from the cache's meta (single mode) or --cbam-basis (sensitivity mode).
_POLICY_TITLE = ""


def _with_policy(title: str) -> str:
    return f"{title}\n{_POLICY_TITLE}" if _POLICY_TITLE else title


def default_output_dir(input_path: Path, subdir: str = OUTPUT_SUBDIR) -> Path:
    """<bundle>/<subdir>/ for a cache at <bundle>/cache/<key>.pkl (else <input folder>/<subdir>/)."""
    parent = Path(input_path).parent
    bundle_dir = parent.parent if parent.name == "cache" else parent
    return bundle_dir / subdir

# Maps --run-model (sensitivity mode) to the bundle folder run_future_scenarios.py
# wrote it to (see that script's module docstring). single-res/single-fossil/
# single-scrap share one "single_tech" folder, namespaced by cache key. Used to
# auto-resolve --cache-dir from --run-model alone -- --cache-dir still overrides this
# when given explicitly. This module's plotting logic itself stays fossil/RES-only
# (see TECH_ORDER below) regardless of which bundle's cache is read.
_BUNDLE_FOLDER_BY_RUN_MODEL = {
    "green-grey": "green_grey",
    "green-grey-scrap": "green_grey_scrap",
    "single-res": "single_tech",
    "single-fossil": "single_tech",
    "single-scrap": "single_tech",
}


def _default_cache_dir_for_run_model(run_model: str) -> Path:
    folder = _BUNDLE_FOLDER_BY_RUN_MODEL.get(run_model, "green_grey")
    return Path("outputs") / "output_no_cet" / "future" / folder / "cache"


TECH_ORDER = ["fossil", "RES"]
LANDSCAPE_FIGSIZE = (16.0, 9.0)
MAX_ABS_PCT = 30.0  # Maximum absolute percentage for color scale
RES_COLOR = "#91CDCD"  # Green (matches create_grouped_bar_chart_absolute_changes)
FOSSIL_COLOR = "#8E908E"  # Grey (matches create_grouped_bar_chart_absolute_changes)
RES_TEXT_COLOR = "#1E8449"  # Darker green for text annotations -- RES_COLOR is too pale to read as text


def pct_change(value: float, base: float) -> float:
    """Calculate percentage change from base to value."""
    if base == 0:
        return np.nan
    return (value - base) / base * 100.0


def load_pickle(path: Path) -> dict:
    """Load a pickle file and return its contents."""
    with open(path, "rb") as fh:
        return pickle.load(fh)


def find_default_cache_file() -> Path | None:
    """Find the most recent cache file in the default cache directory."""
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


def extract_scenario_data(results_cache: dict, scenario_pattern: str) -> dict | None:
    """Extract scenario data matching a pattern.
    
    Parameters
    ----------
    results_cache : dict
        Loaded pickle cache with 'scenarios_dfs' key
    scenario_pattern : str
        Pattern to match in scenario names (e.g., 'NO_CO2PRICE', 'DOMESTIC', 'CBAM')
        
    Returns
    -------
    dict or None
        The scenario data dict containing DataFrames, or None if not found
    """
    scenarios_dfs = results_cache.get("scenarios_dfs", {})
    
    # Try to find scenario containing the pattern
    for scenario_name, scenario_data in scenarios_dfs.items():
        if scenario_pattern.upper() in scenario_name.upper():
            return scenario_data
    
    return None


def bilateral_trade_change_table(
    baseline_run: dict,
    target_run: dict,
    tech: str | None = None,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Calculate percentage change in bilateral trade flows between two scenarios.
    
    This is adapted from src/report_tables.py:bilateral_trade_change_table()
    
    Parameters
    ----------
    baseline_run : dict
        Baseline scenario data with 'q_ij_e' DataFrame
    target_run : dict
        Target scenario data with 'q_ij_e' DataFrame
    tech : str or None
        Technology filter ('fossil' or 'RES'), or None for total (sum of both)
    years : Iterable[int] or None
        Years to include, or None for all years
        
    Returns
    -------
    pd.DataFrame
        Matrix with importing regions as index, exporting regions as columns,
        values are percentage changes. Includes a "Total" column showing percentage
        change in total imports for each importing region, and a "Total" row showing
        percentage change in total exports for each exporting region. The bottom-
        right cell shows the overall percentage change.
    """
    baseline_qij = baseline_run.get("q_ij_e", pd.DataFrame())
    target_qij = target_run.get("q_ij_e", pd.DataFrame())
    
    if baseline_qij.empty or target_qij.empty:
        return pd.DataFrame()

    def prep(frame: pd.DataFrame) -> pd.DataFrame:
        data = frame.copy()
        
        # Filter by year
        if years is not None and "year" in data.columns:
            data = data[data["year"].isin(set(years))]
        
        # Filter by technology
        if tech is not None and "e" in data.columns:
            data = data[data["e"] == tech]
        
        if data.empty:
            return pd.DataFrame()
        
        # Ensure we have quantity in Mt
        if "quantity_e_Mt" not in data.columns:
            data["quantity_e_Mt"] = data["quantity_e"] / 1e6
        
        # Aggregate by importing and exporting region
        grouped = data.groupby(["j", "i"], as_index=False)["quantity_e_Mt"].sum()
        
        # Pivot to matrix format
        matrix = grouped.pivot(index="j", columns="i", values="quantity_e_Mt")
        return matrix

    baseline_mat = prep(baseline_qij)
    target_mat = prep(target_qij)
    
    if baseline_mat.empty or target_mat.empty:
        return pd.DataFrame()

    # Get all regions from both matrices
    regions = sorted(
        set(baseline_mat.index) | set(baseline_mat.columns) |
        set(target_mat.index) | set(target_mat.columns)
    )
    
    # Reindex to ensure all regions are present
    baseline_mat = baseline_mat.reindex(index=regions, columns=regions)
    target_mat = target_mat.reindex(index=regions, columns=regions)
    
    # Calculate percentage change for bilateral flows
    # Avoid division by zero by replacing 0 with NaN
    pct = (target_mat - baseline_mat) / baseline_mat.replace(0.0, np.nan) * 100.0
    
    # Calculate totals from absolute quantities for Total column and row
    # Total column: sum of imports for each importing region (sum across columns)
    baseline_row_totals = baseline_mat.sum(axis=1)
    target_row_totals = target_mat.sum(axis=1)
    row_totals_pct = (target_row_totals - baseline_row_totals) / baseline_row_totals.replace(0.0, np.nan) * 100.0
    
    # Total row: sum of exports for each exporting region (sum across rows)
    baseline_col_totals = baseline_mat.sum(axis=0)
    target_col_totals = target_mat.sum(axis=0)
    col_totals_pct = (target_col_totals - baseline_col_totals) / baseline_col_totals.replace(0.0, np.nan) * 100.0
    
    # Grand total: overall sum
    baseline_grand_total = float(baseline_mat.sum().sum())
    target_grand_total = float(target_mat.sum().sum())
    grand_total_pct = pct_change(target_grand_total, baseline_grand_total)
    
    # Add Total column to the percentage change matrix
    pct["Total"] = row_totals_pct
    
    # Add Total row to the percentage change matrix
    total_row = pd.Series(col_totals_pct, index=regions, name="Total")
    total_row["Total"] = grand_total_pct
    pct = pd.concat([pct, pd.DataFrame([total_row])])
    
    pct.index.name = "import_region"
    pct.columns.name = "export_region"
    
    return pct


def total_trade_change_table(
    baseline_run: dict,
    target_run: dict,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Calculate percentage change in total (fossil + RES) bilateral trade flows.
    
    Parameters
    ----------
    baseline_run : dict
        Baseline scenario data
    target_run : dict
        Target scenario data
    years : Iterable[int] or None
        Years to include
        
    Returns
    -------
    pd.DataFrame
        Matrix with percentage changes for total trade (sum of fossil and RES).
        Includes a "Total" column showing percentage change in total imports for each
        importing region, and a "Total" row showing percentage change in total exports
        for each exporting region. The bottom-right cell shows the overall percentage change.
    """
    baseline_qij = baseline_run.get("q_ij_e", pd.DataFrame())
    target_qij = target_run.get("q_ij_e", pd.DataFrame())
    
    if baseline_qij.empty or target_qij.empty:
        return pd.DataFrame()

    def prep_total(frame: pd.DataFrame) -> pd.DataFrame:
        data = frame.copy()
        
        if years is not None and "year" in data.columns:
            data = data[data["year"].isin(set(years))]
        
        if data.empty:
            return pd.DataFrame()
        
        if "quantity_e_Mt" not in data.columns:
            data["quantity_e_Mt"] = data["quantity_e"] / 1e6
        
        # Aggregate by importing and exporting region, summing across all technologies
        grouped = data.groupby(["j", "i"], as_index=False)["quantity_e_Mt"].sum()
        matrix = grouped.pivot(index="j", columns="i", values="quantity_e_Mt")
        return matrix

    baseline_mat = prep_total(baseline_qij)
    target_mat = prep_total(target_qij)
    
    if baseline_mat.empty or target_mat.empty:
        return pd.DataFrame()

    regions = sorted(
        set(baseline_mat.index) | set(baseline_mat.columns) |
        set(target_mat.index) | set(target_mat.columns)
    )
    
    baseline_mat = baseline_mat.reindex(index=regions, columns=regions)
    target_mat = target_mat.reindex(index=regions, columns=regions)
    
    # Calculate percentage change for bilateral flows
    # Avoid division by zero by replacing 0 with NaN
    pct = (target_mat - baseline_mat) / baseline_mat.replace(0.0, np.nan) * 100.0
    
    # Calculate totals from absolute quantities for Total column and row
    # Total column: sum of imports for each importing region (sum across columns)
    baseline_row_totals = baseline_mat.sum(axis=1)
    target_row_totals = target_mat.sum(axis=1)
    row_totals_pct = (target_row_totals - baseline_row_totals) / baseline_row_totals.replace(0.0, np.nan) * 100.0
    
    # Total row: sum of exports for each exporting region (sum across rows)
    baseline_col_totals = baseline_mat.sum(axis=0)
    target_col_totals = target_mat.sum(axis=0)
    col_totals_pct = (target_col_totals - baseline_col_totals) / baseline_col_totals.replace(0.0, np.nan) * 100.0
    
    # Grand total: overall sum
    baseline_grand_total = float(baseline_mat.sum().sum())
    target_grand_total = float(target_mat.sum().sum())
    grand_total_pct = pct_change(target_grand_total, baseline_grand_total)
    
    # Add Total column to the percentage change matrix
    pct["Total"] = row_totals_pct
    
    # Add Total row to the percentage change matrix
    total_row = pd.Series(col_totals_pct, index=regions, name="Total")
    total_row["Total"] = grand_total_pct
    pct = pd.concat([pct, pd.DataFrame([total_row])])
    
    pct.index.name = "import_region"
    pct.columns.name = "export_region"
    
    return pct


def build_supply_demand_pct_table(
    baseline_run: dict,
    target_run: dict,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Build percentage change table for supply, demand, and net export by region and technology.
    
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
        qsc, qsc_RES, qsc_fossil, qd, qd_RES, qd_fossil, qe, qe_RES, qe_fossil
        where qe = qsc - qd (net export)
    """
    # Get the dataframes
    baseline_qsc_e = baseline_run.get("qsc_e", pd.DataFrame())
    target_qsc_e = target_run.get("qsc_e", pd.DataFrame())
    baseline_qd_e = baseline_run.get("qd_e", pd.DataFrame())
    target_qd_e = target_run.get("qd_e", pd.DataFrame())
    
    if baseline_qsc_e.empty or target_qsc_e.empty or baseline_qd_e.empty or target_qd_e.empty:
        return pd.DataFrame()
    
    # Filter by year if specified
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
    
    # Get all regions from both scenarios
    all_regions = sorted(
        set(baseline_qsc_e["region"].unique()) |
        set(target_qsc_e["region"].unique()) |
        set(baseline_qd_e["region"].unique()) |
        set(target_qd_e["region"].unique())
    )
    
    # Initialize result dictionary
    result_data = {}
    
    for region in all_regions:
        row = {"region": region}
        
        # Process production (qsc) - by technology and total
        for tech in TECH_ORDER:
            # Get baseline and target values for production
            baseline_prod = baseline_qsc_e[(baseline_qsc_e["region"] == region) & (baseline_qsc_e["e"] == tech)]
            target_prod = target_qsc_e[(target_qsc_e["region"] == region) & (target_qsc_e["e"] == tech)]
            
            baseline_val = float(baseline_prod["production_e"].sum()) if not baseline_prod.empty else 0.0
            target_val = float(target_prod["production_e"].sum()) if not target_prod.empty else 0.0
            
            row[f"qsc_{tech}"] = pct_change(target_val, baseline_val)
        
        # Calculate total production (sum of fossil + RES)
        qsc_fossil_val = baseline_qsc_e[(baseline_qsc_e["region"] == region) & (baseline_qsc_e["e"] == "fossil")]["production_e"].sum()
        qsc_res_val = baseline_qsc_e[(baseline_qsc_e["region"] == region) & (baseline_qsc_e["e"] == "RES")]["production_e"].sum()
        baseline_qsc_total = float(qsc_fossil_val + qsc_res_val) if not baseline_qsc_e.empty else 0.0
        
        target_qsc_fossil_val = target_qsc_e[(target_qsc_e["region"] == region) & (target_qsc_e["e"] == "fossil")]["production_e"].sum()
        target_qsc_res_val = target_qsc_e[(target_qsc_e["region"] == region) & (target_qsc_e["e"] == "RES")]["production_e"].sum()
        target_qsc_total = float(target_qsc_fossil_val + target_qsc_res_val) if not target_qsc_e.empty else 0.0
        
        row["qsc"] = pct_change(target_qsc_total, baseline_qsc_total)
        
        # Process demand (qd) - by technology and total
        for tech in TECH_ORDER:
            baseline_dem = baseline_qd_e[(baseline_qd_e["region"] == region) & (baseline_qd_e["e"] == tech)]
            target_dem = target_qd_e[(target_qd_e["region"] == region) & (target_qd_e["e"] == tech)]
            
            baseline_val = float(baseline_dem["q_dom_e"].sum()) if not baseline_dem.empty else 0.0
            target_val = float(target_dem["q_dom_e"].sum()) if not target_dem.empty else 0.0
            
            row[f"qd_{tech}"] = pct_change(target_val, baseline_val)
        
        # Calculate total demand (sum of fossil + RES)
        qd_fossil_val = baseline_qd_e[(baseline_qd_e["region"] == region) & (baseline_qd_e["e"] == "fossil")]["q_dom_e"].sum()
        qd_res_val = baseline_qd_e[(baseline_qd_e["region"] == region) & (baseline_qd_e["e"] == "RES")]["q_dom_e"].sum()
        baseline_qd_total = float(qd_fossil_val + qd_res_val) if not baseline_qd_e.empty else 0.0
        
        target_qd_fossil_val = target_qd_e[(target_qd_e["region"] == region) & (target_qd_e["e"] == "fossil")]["q_dom_e"].sum()
        target_qd_res_val = target_qd_e[(target_qd_e["region"] == region) & (target_qd_e["e"] == "RES")]["q_dom_e"].sum()
        target_qd_total = float(target_qd_fossil_val + target_qd_res_val) if not target_qd_e.empty else 0.0
        
        row["qd"] = pct_change(target_qd_total, baseline_qd_total)
        
        # Calculate net export (qe) - Option A: calculate qe for both scenarios first, then compute pct change
        baseline_qe_total = baseline_qsc_total - baseline_qd_total
        target_qe_total = target_qsc_total - target_qd_total
        row["qe"] = pct_change(target_qe_total, baseline_qe_total)
        
        # Calculate qe by technology
        baseline_qe_fossil = float(qsc_fossil_val - qd_fossil_val)
        baseline_qe_res = float(qsc_res_val - qd_res_val)
        
        target_qe_fossil = float(target_qsc_fossil_val - target_qd_fossil_val)
        target_qe_res = float(target_qsc_res_val - target_qd_res_val)
        
        row["qe_fossil"] = pct_change(target_qe_fossil, baseline_qe_fossil)
        row["qe_RES"] = pct_change(target_qe_res, baseline_qe_res)
        
        result_data[region] = row
    
    if not result_data:
        return pd.DataFrame()
    
    result_df = pd.DataFrame.from_dict(result_data, orient="index")
    
    # Reorder columns as specified
    column_order = ["qsc", "qsc_RES", "qsc_fossil", "qd", "qd_RES", "qd_fossil", "qe", "qe_RES", "qe_fossil"]
    # Only include columns that exist
    column_order = [col for col in column_order if col in result_df.columns]
    result_df = result_df[column_order]
    
    return result_df


def create_heatmap(
    df: pd.DataFrame,
    title: str,
    subtitle: str | None = None,
    output_path: Path | None = None,
    max_abs: float = MAX_ABS_PCT,
    figsize: tuple[float, float] = LANDSCAPE_FIGSIZE,
    fontsize: int = 6,
    table_scale: tuple[float, float] = (0.85, 0.95),
) -> plt.Figure:
    """Create a heatmap visualization of a percentage change matrix.
    
    This is adapted from the now-retired run/analyze_sensitivity_results.py:render_two_heatmap_tables()
    
    Parameters
    ----------
    df : pd.DataFrame
        Matrix to visualize
    title : str
        Title for the figure
    subtitle : str or None
        Optional subtitle
    output_path : Path or None
        Path to save the figure, or None to not save
    max_abs : float
        Maximum absolute value for color scale
    figsize : tuple
        Figure size
    fontsize : int
        Font size for table cells
    table_scale : tuple
        Scaling factors for table
        
    Returns
    -------
    matplotlib.figure.Figure
        The generated figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    
    if df.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=12)
    else:
        # Create color map
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "pct_change_legend",
            ["#c61b1f", "#ffffff", "#2166ac"],
            N=256
        )
        
        def shade_value(v: float) -> str:
            if pd.isna(v):
                return "#ffffff"
            normalized = float(np.clip(v / max_abs, -1.0, 1.0))
            if normalized == 0:
                return "#ffffff"
            if normalized > 0:
                base = np.array([33, 102, 172], dtype=float)
                mix = normalized
            else:
                base = np.array([198, 27, 31], dtype=float)
                mix = abs(normalized)
            rgb = (255.0 * (1.0 - mix) + base * mix).astype(int)
            rgb = np.clip(rgb, 255 * 0.55, 255).astype(int)
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
        
        # Format values to one decimal place for display
        formatted_values = df.round(1).fillna(np.nan).values
        
        # Create table
        table = ax.table(
            cellText=formatted_values,
            colLabels=df.columns,
            rowLabels=df.index,
            cellLoc="center",
            loc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(fontsize)
        table.scale(*table_scale)
        
        # Color cells
        body_rows = list(df.index)
        body_cols = list(df.columns)
        
        for row_idx, _ in enumerate(body_rows, start=1):
            for col_idx, _ in enumerate(body_cols):
                try:
                    cell_value = float(df.iloc[row_idx - 1, col_idx])
                except (TypeError, ValueError):
                    continue
                cell = table[row_idx, col_idx]
                cell.set_facecolor(shade_value(cell_value))
                cell.set_edgecolor("#666666")
                cell.get_text().set_color("#000000")
                cell.get_text().set_weight("normal")
        
        # Color header
        for col_idx in range(len(body_cols)):
            header_cell = table[0, col_idx]
            header_cell.set_facecolor("#f0f0f0")
            header_cell.set_edgecolor("#666666")
            header_cell.get_text().set_color("#000000")
        
        # Color row headers
        for row_idx in range(len(body_rows)):
            row_header = table[row_idx + 1, -1]  # The row label cell
            row_header.set_facecolor("#f0f0f0")
            row_header.set_edgecolor("#666666")
            row_header.get_text().set_color("#000000")
    
    # Add title
    fig.suptitle(_with_policy(title), fontsize=14, weight="bold", y=0.99)
    
    # Add subtitle if provided
    if subtitle:
        fig.text(0.5, 0.925, subtitle, ha="center", fontsize=9)
    
    # Add colorbar
    norm = mcolors.Normalize(vmin=-max_abs, vmax=max_abs)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.25, 0.048, 0.50, 0.018])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Percentage change (red = decrease, blue = increase)", fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    
    # Adjust layout
    fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.12)
    
    # Save if output path provided
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {output_path}")
    
    return fig


DOMESTIC_CBAM_COLUMN_ORDER = [
    "qsc_RES", "qsc_fossil",
    "qe_EUR_RES", "qe_EUR_fossil",
    "qd_RES", "qd_fossil",
    "qe_nonEUR_RES", "qe_nonEUR_fossil",
]


def _domestic_cbam_region_value_pairs(
    domestic_run: dict,
    cbam_run: dict,
    years: Iterable[int] | None = None,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Per-region, per-metric (domestic_val, cbam_val) Mt pairs for the 8
    DOMESTIC/CBAM resource-shuffling metrics (qsc, qe_EUR, qd, qe_nonEUR x
    RES/fossil), excluding EUR.

    Shared data-gathering core for calculate_domestic_cbam_absolute_changes()
    and calculate_domestic_cbam_pct_changes() — each applies a different final
    operation (difference vs percentage) to the same underlying values.
    """
    # Filter data by year if specified
    def filter_year(df: pd.DataFrame) -> pd.DataFrame:
        if years is not None and "year" in df.columns:
            return df[df["year"].isin(set(years))]
        return df

    # Get dataframes from both scenarios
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

    # Helper function to ensure Mt columns exist
    def ensure_mt_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
        df = dataframe.copy()
        if "quantity_e_Mt" not in df.columns and "quantity_e" in df.columns:
            df["quantity_e_Mt"] = df["quantity_e"] / 1e6
        if "production_e_Mt" not in df.columns and "production_e" in df.columns:
            df["production_e_Mt"] = df["production_e"] / 1e6
        if "q_dom_e_Mt" not in df.columns and "q_dom_e" in df.columns:
            df["q_dom_e_Mt"] = df["q_dom_e"] / 1e6
        return df

    # Ensure quantity columns are in Mt
    domestic_qsc_e = ensure_mt_columns(domestic_qsc_e)
    cbam_qsc_e = ensure_mt_columns(cbam_qsc_e)
    domestic_qd_e = ensure_mt_columns(domestic_qd_e)
    cbam_qd_e = ensure_mt_columns(cbam_qd_e)
    domestic_qij_e = ensure_mt_columns(domestic_qij_e)
    cbam_qij_e = ensure_mt_columns(cbam_qij_e)

    # Get all regions, excluding EUR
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

    # Remove EUR region from analysis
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


TECH_LABELS = {"RES": "green", "fossil": "grey"}


def _fmt_shuffling_factor(value: float | None) -> str:
    """Format a shuffling-factor value for on-chart annotation; 'n/a' when undefined (zero denominator)."""
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.2f}"


def compute_shuffling_factors(
    domestic_run: dict,
    cbam_run: dict,
    years: Iterable[int] | None = None,
) -> dict:
    """(grey/green) shuffling factor: |change in the "domestic side"| divided
    by |change in exports to EUR|, DOMESTIC->CBAM, per technology --
    restricted to regions where the two moved in OPPOSITE directions.

    The "domestic side" is everything that is NOT an EU export: domestic
    demand for domestic production PLUS exports to non-EUR destinations
    (Δdomestic_side = Δqd + Δqe_nonEUR). A region counts as "shuffling" only
    if:
      - exports to EUR increased AND the domestic side decreased (production
        diverted away from domestic use/non-EU export, toward the EU), or
      - exports to EUR decreased AND the domestic side increased (production
        that would have gone to EU absorbed domestically or redirected to
        non-EU markets instead, e.g. grey steel deflected by CBAM).
    Same-direction moves (both up or both down) reflect the policy's intended
    effect rather than reshuffling, so those regions are excluded entirely
    (not merely zeroed) from both the per-region and aggregate calculation.

    Returns
    -------
    dict
        {
          "per_region": {region: {"green": factor_or_nan, "grey": factor_or_nan}},
          "aggregate": {"green": factor_or_nan, "grey": factor_or_nan},
        }
        "per_region" is NaN for regions excluded by the above rule (or with a
        ~zero export-change denominator). "aggregate" is the weighted average
        of the per-region factors, weighted by each region's own |change in
        exports to EUR| -- which algebraically reduces to
        Σ|Δdomestic_side| / Σ|Δqe_EUR| over the *same* included-region subset
        (since weight_i * factor_i = |Δqe_EUR_i| * |Δdomestic_side_i| / |Δqe_EUR_i| = |Δdomestic_side_i|).
    """
    pairs_by_region = _domestic_cbam_region_value_pairs(domestic_run, cbam_run, years)
    per_region: dict[str, dict[str, float]] = {}
    abs_domestic_side_sum = {"RES": 0.0, "fossil": 0.0}
    abs_qeeur_sum = {"RES": 0.0, "fossil": 0.0}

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
        DataFrame with regions as index and columns for 8 metrics:
        qsc_RES, qsc_fossil, qe_EUR_RES, qe_EUR_fossil, qd_RES, qd_fossil, qe_nonEUR_RES, qe_nonEUR_fossil
        Values are absolute differences (CBAM - DOMESTIC) in Mt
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

    Mirrors calculate_domestic_cbam_absolute_changes() (same 8 metrics, same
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
    """Create a grouped bar chart showing absolute changes between DOMESTIC and CBAM.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with regions as index and 8 metric columns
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
        aggregate (grey/green) shuffling factor near the title, and the
        per-region factor below each region's x-tick, in the same colors
        used for the RES/fossil bars.
    whisker_dfs : list[pd.DataFrame] or None
        Optional: same-shaped changes_df tables from other sensitivity runs
        (e.g. a calib-year/elasticity-profile sweep, typically including this
        df's own run too). When provided, overlays that region/metric's
        spread across all of them on top of the existing bar -- purely
        additive; omitting this parameter leaves the chart pixel-identical
        to before.
    whisker_style : str
        "minmax" (default): error-bar whisker spanning the full min-max
        range across whisker_dfs. "violin": a violin (KDE) showing the
        actual shape of the distribution instead of just its extremes --
        more informative when the min-max range is wide relative to where
        most runs actually land. Regions with fewer than 2 distinct values
        across whisker_dfs are silently skipped (no meaningful KDE exists).
    whisker_note : str
        Short description of what whisker_dfs spans, shown in the sensitivity
        caption (e.g. "sigma_dom sweep" for a single-factor sub-chapter summary).
        Ignored unless whisker_dfs is given.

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

    # Define colors
    RES_COLOR = "#91CDCD"  # Green
    FOSSIL_COLOR = "#8E908E"  # Grey

    # Define hatch patterns for different metric types
    HATCH_PRODUCTION = "..."  # Dotted for production (qsc)
    HATCH_EXPORTS_EUR = "||||"  # Vertical stripes for exports to EUR
    HATCH_DEMAND = "---"  # Horizontal stripes for demand for domestic production
    HATCH_EXPORTS_NON_EUR = ""  # Empty for exports to non-EUR (just outline)

    # Get regions and prepare data
    regions = list(df.index)

    # Define the 8 metric names in the exact order
    metric_columns = [
        "qsc_RES", "qsc_fossil",
        "qe_EUR_RES", "qe_EUR_fossil",
        "qd_RES", "qd_fossil",
        "qe_nonEUR_RES", "qe_nonEUR_fossil"
    ]

    # Filter to only include available columns
    available_metrics = [col for col in metric_columns if col in df.columns]
    if not available_metrics:
        if standalone:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        ax.text(0.5, 0.5, "No metric data available", ha="center", va="center", fontsize=14)
        return fig

    # Create figure
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Set up x-axis positions
    x = np.arange(len(regions))
    
    # Define bar width and positions for grouped bars
    # Fit all metric bars of one region into a fixed share of the 1.0-wide x slot,
    # so groups never spill into the neighbouring region.
    group_width = 0.88
    slot_width = group_width / len(available_metrics)
    bar_width = slot_width * 0.85  # Width for each individual bar
    bar_spacing = slot_width - bar_width  # Space between bars within a group

    # Create positions for each of the 8 bars per region
    positions = []
    for i in range(len(available_metrics)):
        offset = (i - len(available_metrics)/2 + 0.5) * (bar_width + bar_spacing)
        positions.append(x + offset)
    
    # Define colors and hatch patterns for each metric
    metric_colors = []
    metric_hatches = []
    for metric in available_metrics:
        if "RES" in metric:
            color = RES_COLOR
        else:
            color = FOSSIL_COLOR
        
        # Determine hatch pattern based on metric type
        if "qsc" in metric:  # Production
            hatch = HATCH_PRODUCTION
        elif "qe_EUR" in metric:  # Exports to EUR
            hatch = HATCH_EXPORTS_EUR
        elif "qd" in metric:  # Demand for domestic production
            hatch = HATCH_DEMAND
        else:  # Exports to non-EUR
            hatch = HATCH_EXPORTS_NON_EUR
        
        metric_colors.append(color)
        metric_hatches.append(hatch)
    
    # Plot each metric as a separate set of bars with appropriate styling
    bars_list = []
    for i, (metric, position, color, hatch) in enumerate(zip(available_metrics, positions, metric_colors, metric_hatches)):
        values = [float(df.loc[region, metric]) if not pd.isna(df.loc[region, metric]) else 0.0 for region in regions]
        
        # For non-EUR exports, use empty bars with colored outline
        if "qe_nonEUR" in metric:
            edgecolor = color
            facecolor = 'none'
            linewidth = 1.5
        else:
            edgecolor = 'black'
            facecolor = color
            linewidth = 1.0
        
        bar = ax.bar(position, values, width=bar_width,
                    facecolor=facecolor, edgecolor=edgecolor,
                    hatch=hatch, linewidth=linewidth, alpha=0.9)
        bars_list.append(bar)

        # Sensitivity-range layer (additive; no-op unless whisker_dfs given)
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

    # Add dotted separation lines between each region
    for i in range(len(regions) - 1):
        sep_x = x[i] + 0.5  # Position between regions
        ax.axvline(x=sep_x, color='black', linestyle=':', linewidth=1.0, alpha=0.7)
    
    # Customize the plot
    ax.set_ylabel('Absolute Change (Mt)', fontsize=18, weight='bold')
    title_pad = 20 + (25 if shuffling_factors else 0) + (25 if whisker_dfs else 0)
    ax.set_title(_with_policy(title), fontsize=16, weight='bold', pad=title_pad)
    ax.axhline(0, color='black', linewidth=1.5)  # Zero reference line
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Set x-axis ticks and labels
    ax.set_xticks(x)
    ax.set_xticklabels(regions, rotation=45, ha='right', fontsize=14)

    # Adjust y-axis formatting
    ax.tick_params(axis='y', labelsize=16)
    
    # Create legend
    legend_labels = []
    legend_handles = []
    
    # Add technology labels
    res_patch = plt.Rectangle((0,0), 1, 1, fc=RES_COLOR, edgecolor='black', hatch='', alpha=0.9)
    legend_handles.append(res_patch)
    legend_labels.append('RES')
    
    fossil_patch = plt.Rectangle((0,0), 1, 1, fc=FOSSIL_COLOR, edgecolor='black', hatch='', alpha=0.9)
    legend_handles.append(fossil_patch)
    legend_labels.append('Fossil')
    
    # Add metric type labels with patterns
    metric_groups = [
        ("Production", ["qsc_RES", "qsc_fossil"], HATCH_PRODUCTION),
        ("Exports to EUR", ["qe_EUR_RES", "qe_EUR_fossil"], HATCH_EXPORTS_EUR),
        ("Demand for domestic production", ["qd_RES", "qd_fossil"], HATCH_DEMAND),
        ("Exports to non-EUR", ["qe_nonEUR_RES", "qe_nonEUR_fossil"], HATCH_EXPORTS_NON_EUR)
    ]
    
    for group_name, metrics, hatch in metric_groups:
        if any(metric in available_metrics for metric in metrics):
            # Use RES color for the group label
            group_color = RES_COLOR if "RES" in metrics[0] else FOSSIL_COLOR
            if hatch:  # If there's a hatch pattern, show it
                group_patch = plt.Rectangle((0,0), 1, 1, fc=group_color, edgecolor='black', 
                                          hatch=hatch, alpha=0.9)
            else:  # For non-EUR exports (empty bars with outline)
                group_patch = plt.Rectangle((0,0), 1, 1, fc='none', edgecolor=group_color, 
                                          hatch=hatch, linewidth=1.5, alpha=0.9)
            legend_handles.append(group_patch)
            legend_labels.append(group_name)
    
    ax.legend(legend_handles, legend_labels, loc='lower center', fontsize=12, framealpha=0.0)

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

    # Annotate the (grey/green) shuffling factor: aggregate next to the
    # title, per-region below each region's x-tick, in matching bar colors.
    if shuffling_factors:
        aggregate = shuffling_factors.get("aggregate", {})
        ax.text(
            0.30, 1.02, "Σ shuffling factor:", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=14, style="italic", color="#333333",
        )
        ax.text(
            0.32, 1.02, f"green={_fmt_shuffling_factor(aggregate.get('green'))}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=15, weight="bold", color=RES_TEXT_COLOR,
        )
        ax.text(
            0.50, 1.02, f"grey={_fmt_shuffling_factor(aggregate.get('grey'))}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=15, weight="bold", color=FOSSIL_COLOR,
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

    # Adjust layout (standalone figures only -- embedded axes leave layout to the caller)
    if standalone:
        plt.tight_layout()
        if shuffling_factors:
            fig.subplots_adjust(bottom=0.24)

        # Save if output path provided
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
    """Create a frame of individual plots, one per region, with 3x4 grid layout.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with regions as index and 8 metric columns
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
    
    # Define colors
    RES_COLOR = "#91CDCD"  # Green
    FOSSIL_COLOR = "#8E908E"  # Grey
    
    # Define hatch patterns for different metric types
    HATCH_PRODUCTION = "..."  # Dotted for production (qsc)
    HATCH_EXPORTS_EUR = "||||"  # Vertical stripes for exports to EUR
    HATCH_DEMAND = "---"  # Horizontal stripes for demand for domestic production
    HATCH_EXPORTS_NON_EUR = ""  # Empty for exports to non-EUR (just outline)
    
    # Get regions
    regions = list(df.index)
    
    # Define the 8 metric names in the exact order
    metric_columns = [
        "qsc_RES", "qsc_fossil", 
        "qe_EUR_RES", "qe_EUR_fossil", 
        "qd_RES", "qd_fossil", 
        "qe_nonEUR_RES", "qe_nonEUR_fossil"
    ]
    
    # Filter to only include available columns
    available_metrics = [col for col in metric_columns if col in df.columns]
    if not available_metrics:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No metric data available", ha="center", va="center", fontsize=14)
        return fig
    
    # 3x4 grid (11 regions + legend) for REMIND; for more regions (ATLAS: 27) a wider grid
    # with one panel per region plus the legend in the last cell, scaled from `figsize`.
    if len(regions) <= 11:
        nrows, ncols = 3, 4
    else:
        ncols = 6
        nrows = int(np.ceil((len(regions) + 1) / ncols))
        figsize = (figsize[0] * ncols / 4, figsize[1] * nrows / 3)
    n_cells = nrows * ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    
    # Flatten axes for easier indexing
    axes_flat = axes.flatten()
    
    # Every region gets a panel; the last cell holds the legend
    max_regions = min(len(regions), n_cells - 1)
    
    # Define bar width and spacing for individual plots
    bar_width = 0.7  # Wider bars for individual plots
    bar_spacing = 0.01
    
    # Define colors and hatch patterns for each metric
    metric_colors = []
    metric_hatches = []
    for metric in available_metrics:
        if "RES" in metric:
            color = RES_COLOR
        else:
            color = FOSSIL_COLOR
        
        # Determine hatch pattern based on metric type
        if "qsc" in metric:  # Production
            hatch = HATCH_PRODUCTION
        elif "qe_EUR" in metric:  # Exports to EUR
            hatch = HATCH_EXPORTS_EUR
        elif "qd" in metric:  # Demand for domestic production
            hatch = HATCH_DEMAND
        else:  # Exports to non-EUR
            hatch = HATCH_EXPORTS_NON_EUR
        
        metric_colors.append(color)
        metric_hatches.append(hatch)
    
    # Create individual plots for each region
    for i, region in enumerate(regions[:max_regions]):
        ax = axes_flat[i]
        
        # Set up x-axis positions for this region's 8 bars
        x_local = np.arange(len(available_metrics))
        
        # Plot each metric as a separate bar
        for j, (metric, color, hatch) in enumerate(zip(available_metrics, metric_colors, metric_hatches)):
            value = float(df.loc[region, metric]) if not pd.isna(df.loc[region, metric]) else 0.0
            
            # For non-EUR exports, use empty bars with colored outline
            if "qe_nonEUR" in metric:
                edgecolor = color
                facecolor = 'none'
                linewidth = 1.5
            else:
                edgecolor = 'black'
                facecolor = color
                linewidth = 1.0
            
            ax.bar(x_local[j], value, width=bar_width, 
                   facecolor=facecolor, edgecolor=edgecolor,
                   hatch=hatch, linewidth=linewidth, alpha=0.9)
        
        # Customize the individual subplot
        ax.set_title(region, fontsize=12, weight='bold')
        ax.axhline(0, color='black', linewidth=1.0)  # Zero reference line
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Set y-axis label only for leftmost plots
        if i % ncols == 0:  # First column
            ax.set_ylabel('Change (Mt)', fontsize=10, weight='bold')
        
        # Set x-axis ticks and labels only for bottom row
        if i + ncols >= max_regions:  # No panel below this one
            ax.set_xticks(x_local)
            ax.set_xticklabels([m.replace('_', ' ').title() for m in available_metrics], 
                              rotation=45, ha='right', fontsize=8)
        else:
            ax.set_xticks([])
            ax.set_xticklabels([])
        
    # Hide unused subplots
    for i in range(max_regions, n_cells):
        axes_flat[i].axis('off')
    
    # Create legend in the bottom right subplot (last cell)
    legend_ax = axes_flat[n_cells - 1]
    legend_ax.axis('off')
    
    # Add technology labels
    legend_labels = []
    legend_handles = []
    
    res_patch = plt.Rectangle((0,0), 1, 1, fc=RES_COLOR, edgecolor='black', hatch='', linewidth=2.0, alpha=0.9)
    legend_handles.append(res_patch)
    legend_labels.append('green')
    
    fossil_patch = plt.Rectangle((0,0), 1, 1, fc=FOSSIL_COLOR, edgecolor='black', hatch='', linewidth=2.0, alpha=0.9)
    legend_handles.append(fossil_patch)
    legend_labels.append('grey')
    
    # Add metric type labels with patterns
    metric_groups = [
        ("Production", HATCH_PRODUCTION),
        ("Exports to EUR", HATCH_EXPORTS_EUR),
        ("Demand for domestic production", HATCH_DEMAND),
        ("Exports to non-EUR", HATCH_EXPORTS_NON_EUR)
    ]
    
    for group_name, hatch in metric_groups:
        # Use RES color for the group label
        group_color = RES_COLOR
        if hatch:  # If there's a hatch pattern, show it
            group_patch = plt.Rectangle((0,0), 1, 1, fc=group_color, edgecolor='black', 
                                      hatch=hatch, linewidth=2.0, alpha=0.9)
        else:  # For non-EUR exports (empty bars with outline)
            group_patch = plt.Rectangle((0,0), 1, 1, fc='none', edgecolor=group_color, 
                                      hatch=hatch, linewidth=3.0, alpha=0.9)
        legend_handles.append(group_patch)
        legend_labels.append(group_name)
    
    # Create the legend in the bottom right subplot
    legend_ax.legend(legend_handles, legend_labels, loc='center', fontsize=20, framealpha=1.0)
    
    # Add main title
    fig.suptitle(_with_policy(title), fontsize=16, weight='bold', y=0.98)
    
    # Adjust layout with reduced row spacing
    plt.subplots_adjust(hspace=0.1, wspace=0.2)
    
    # Save if output path provided
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {output_path}")
    
    return fig


def get_available_years(scenario_data: dict) -> list[int]:
    """Get available years from a scenario's q_ij_e data."""
    qij = scenario_data.get("q_ij_e", pd.DataFrame())
    if qij.empty or "year" not in qij.columns:
        return []
    years = sorted(qij["year"].unique())
    # Convert to int if they're numpy types
    return [int(y) if hasattr(y, 'item') else y for y in years]


# =============================================================================
# Shuffling sensitivity report (PDF)
# =============================================================================
# Page 1: config summary. Page 2: the reference cache's own chart (matching
# DEFAULT_ELAS + FUTURE_BASE_CALIB_YEAR). Then, in rows-per-page
# grids: the calib-year sweep, then the elasticity-profile sweep (one factor
# at a time, mirroring run/analyze_policy_sensitivity.py). Final page(s): a
# summary table of the (grey/green) shuffling factor across every run shown.

ROWS_PER_PAGE = 4
SUMMARY_TABLE_ROWS_PER_PAGE = 20


def _make_text_summary_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(16.0, 9.0))
    fig.text(0.5, 0.94, title, ha="center", fontsize=18, weight="bold")
    fig.text(0.06, 0.85, "\n".join(lines), family="monospace", fontsize=10, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def _load_domestic_cbam_pair(cache_path: Path) -> tuple[dict, dict] | None:
    results_cache = load_pickle(cache_path)
    domestic_data = extract_scenario_data(results_cache, "DOMESTIC")
    cbam_data = extract_scenario_data(results_cache, "CBAM")
    if domestic_data is None or cbam_data is None:
        return None
    return domestic_data, cbam_data


def _load_domestic_cbam_subsidy_pair(cache_path: Path) -> tuple[dict, dict] | None:
    """Like _load_domestic_cbam_pair(), but pairs DOMESTIC with CBAM+ExportSubsidy
    instead of plain CBAM. "CBAM_EXPORTSUBSIDY100" is specific enough to be
    unambiguous against plain "CBAM" scenario keys."""
    results_cache = load_pickle(cache_path)
    domestic_data = extract_scenario_data(results_cache, "DOMESTIC")
    cbam_subsidy_data = extract_scenario_data(results_cache, "CBAM_EXPORTSUBSIDY100")
    if domestic_data is None or cbam_subsidy_data is None:
        return None
    return domestic_data, cbam_subsidy_data


def _render_shuffling_summary_table(pdf: PdfPages, rows: list[dict]) -> None:
    """One row per run: label, calib-year, elasticity profile, sigma_dom/imp/tech,
    and the aggregate (sum of |per-region changes|) green/grey shuffling factor.

    Paginated at SUMMARY_TABLE_ROWS_PER_PAGE rows/page -- table.scale()'s fixed
    row-height multiplier overflows a single page once there are more than a
    handful of sensitivity runs, so rows beyond the cap spill onto extra pages
    instead of being squeezed or clipped off the bottom.
    """
    columns = ["Policy", "Run", "Sweep", "Calib-year", "Elasticity profile", "Bound", "Grey source", "sigma_dom", "sigma_imp", "sigma_tech", "Green factor (Σ)", "Grey factor (Σ)"]
    green_col = columns.index("Green factor (Σ)")
    grey_col = columns.index("Grey factor (Σ)")

    def row_data(r: dict) -> list[str]:
        return [
            r.get("policy", "CBAM"), r["label"], r["sweep"], r["calib_year"], r["elasticity_profile"],
            r["carbon_price_bound"], r["grey_supply_source"],
            f"{r['sigma_dom']:.1f}", f"{r['sigma_imp']:.1f}", f"{r['sigma_tech']:.1f}",
            _fmt_shuffling_factor(r["aggregate"].get("green")), _fmt_shuffling_factor(r["aggregate"].get("grey")),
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

        title = "(Grey/Green) Shuffling Factor — Summary Across Sensitivities"
        if n_pages > 1:
            title += f" (page {page + 1}/{n_pages})"
        fig.suptitle(_with_policy(title), fontsize=14, weight="bold", y=0.98)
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
    missing either scenario, rather than failing -- the caller decides whether an
    empty result is fatal (the primary CBAM analysis) or best-effort (the
    CBAM+ExportSubsidy analysis, absent from older caches)."""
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
    dimension (its own reference+violin summary figure, then rows_per_page per-run
    mini-charts). Shared by the primary CBAM section and the best-effort
    CBAM+ExportSubsidy section."""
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

    # Sub-chapters: one per sensitivity dimension (calib-year, then each single
    # elasticity factor on its own), each opening with its own reference+violin
    # summary figure (scoped to just that dimension's own runs, unlike the
    # all-combined overlay above) before the rows_per_page per-run mini-charts.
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
    run_model: str = "green-grey",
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
    """Build the shuffling-sensitivity PDF report.

    Page 1: config summary. Page 2: the reference run's own chart (matching
    DEFAULT_ELAS + FUTURE_BASE_CALIB_YEAR by default). Then the
    calib-year sweep and the elasticity-profile sweep, each as `rows_per_page`
    stacked mini-charts per page. Final page: summary table of the aggregate
    (grey/green) shuffling factor across every run shown.

    Raises FileNotFoundError (listing the exact run_future_scenarios.py
    commands to fill the gaps) if any required cache is missing -- this
    function never falls back to "whatever cache happens to exist".
    """
    if base_calib_year is None:
        base_calib_year = str(ms.FUTURE_BASE_CALIB_YEAR)
    global _POLICY_TITLE
    _POLICY_TITLE = ms.cbam_basis_title(ms.CBAM_BASIS, ms.CBAM_IMPORT_WEIGHT)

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

    # Primary analysis: DOMESTIC vs CBAM. This is the report's core content, so an
    # empty result is fatal.
    results = _build_sensitivity_results(specs, _load_domestic_cbam_pair, year)
    if not results:
        raise ValueError("No cached run had both a DOMESTIC and a CBAM scenario -- nothing to report.")

    # Best-effort second analysis: DOMESTIC vs CBAM+ExportSubsidy. Some caches
    # legitimately won't have the export-subsidy scenario, so an empty result here
    # just skips the second section rather than failing the whole report.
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
            pdf, "Resource-Shuffling Sensitivity Report",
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Generate heatmap visualizations of bilateral trade flow percentage changes between CO2 pricing scenarios'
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
                              'outputs/output_no_cet/future/green_grey/cache).')
    parser.add_argument('--output-pdf', default=None,
                         help='[sensitivity mode] Output PDF path (default: <cache-dir>/../resource_shuffling/ShufflingSensitivityReport_<year>.pdf).')
    parser.add_argument('--run-model', default='green-grey', choices=sorted(_BUNDLE_FOLDER_BY_RUN_MODEL.keys()),
                         help="[sensitivity mode] Which bundle to read (and, via cache-key matching, "
                              "which run_future_scenarios.py run to compare against). Also selects the "
                              "default --cache-dir when that flag isn't given explicitly -- each bundle "
                              "reads from its own outputs/<variant>/future/<bundle>/cache folder.")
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
    DOMESTIC->CBAM absolute-Mt bar charts) for one cache file.

    Best-effort: if a CBAM_EXPORTSUBSIDY100 scenario is also present, all of the
    above is additionally produced for DOMESTIC vs CBAM+ExportSubsidy.

    This is the reusable core previously inlined in main(): main() calls it
    with argparse-derived values; run/analyze_policy_sensitivity.py calls it
    directly with a resolved calib-year/elasticity-profile cache path instead
    of relying on find_default_cache_file()'s "newest file" fallback.
    """
    if scenario_patterns is None:
        scenario_patterns = ['NO_CO2PRICE', 'DOMESTIC', 'CBAM']

    # Find input file
    if input_path is None:
        default_cache = find_default_cache_file()
        if default_cache is None:
            print("ERROR: Could not find pickle cache file")
            print("Please specify with --input or ensure files exist in outputs/output_no_cet/future/green_grey/cache/")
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
    
    global _POLICY_TITLE
    _POLICY_TITLE = ms.cbam_basis_title(results_cache.get("meta") or {})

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
        # Use first available year from first scenario
        years = get_available_years(scenario_data[0])
        if years:
            year = years[0]
        else:
            year = None
    
    print(f"\nUsing year: {year}")
    years_filter = [year] if year is not None else None
    
    # Define comparison pairs
    # We want: NO_CO2PRICE vs DOMESTIC, NO_CO2PRICE vs CBAM, DOMESTIC vs CBAM
    # But we need to match by pattern, not by index
    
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

    # Best-effort: also look up the CBAM+ExportSubsidy scenario directly against the
    # full cache (not just the pattern-matched scenario_names), since it isn't one of
    # the default scenario_patterns. "CBAM_EXPORTSUBSIDY100" is specific enough to be
    # unambiguous against plain "CBAM" scenario keys.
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
        
        # Generate bilateral trade flow absolute quantity tables
        for tech in TECH_ORDER + ["total"]:
            if tech == "total":
                # Get total trade matrix (sum of all technologies)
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
                # Get trade matrix for specific technology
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
            
            # Get all regions
            regions = sorted(set(matrix.index) | set(matrix.columns))
            matrix = matrix.reindex(index=regions, columns=regions).fillna(0.0)
            
            # Add Total column and row
            matrix["Total"] = matrix.sum(axis=1)
            total_row = matrix.sum(axis=0)
            total_row["Total"] = float(matrix.sum().sum())
            total_df = pd.DataFrame([total_row])
            total_df.index = ["Total"]
            matrix = pd.concat([matrix, total_df])
            
            # Create filename
            clean_tech = tech.replace("_", "").replace(" ", "")
            clean_name = no_co2_name.replace("_", "").replace(" ", "")
            filename = output_dir / f"Absolute_TradeFlow_{clean_name}_{clean_tech}.png"
            
            # Create and save plain table
            fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
            ax = fig.add_subplot(111)
            ax.axis("off")
            
            # Format values to 2 decimal places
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
            
            # Style the table with top 30 values highlighted
            body_rows = list(matrix.index)
            body_cols = list(matrix.columns)
            
            # Get the matrix without Total row and column for finding top values
            if "Total" in matrix.index and "Total" in matrix.columns:
                no_total_matrix = matrix.drop(index="Total", columns="Total")
            elif "Total" in matrix.index:
                no_total_matrix = matrix.drop(index="Total")
            elif "Total" in matrix.columns:
                no_total_matrix = matrix.drop(columns="Total")
            else:
                no_total_matrix = matrix.copy()
            
            # Find top 30 values and their positions
            if not no_total_matrix.empty:
                # Get all values and sort them
                values_flat = no_total_matrix.values.flatten()
                sorted_values = np.sort(values_flat)[::-1]  # Descending order
                if len(sorted_values) > 30:
                    top_30_values = sorted_values[:30]
                    threshold = top_30_values[-1]  # 30th highest value
                else:
                    top_30_values = sorted_values
                    threshold = sorted_values[-1] if len(sorted_values) > 0 else 0
                
                # Create normalized values for coloring (1.0 for highest, down to ~0.0 for 30th)
                # Only color cells that are in the top 30
                top_value = float(top_30_values[0]) if len(top_30_values) > 0 else 1.0
                if top_value > 0:
                    # Clamp to [0, 1] and create color mapping
                    color_map = {}
                    for v in top_30_values:
                        norm = max(0.0, min(1.0, (float(v) - threshold) / (top_value - threshold))) if top_value != threshold else 1.0
                        # Use 1-norm so highest value gets cornflower blue, 30th gets very light blue
                        inv_norm = 1.0 - norm
                        # Cornflower blue (#6495ED) for highest, to very light blue (#E6F0FF) for 30th
                        r = int(100 + (230 - 100) * inv_norm)  # 100 when inv_norm=0, 230 when inv_norm=1
                        g = int(149 + (240 - 149) * inv_norm)  # 149 when inv_norm=0, 240 when inv_norm=1
                        b = int(237 + (255 - 237) * inv_norm)  # 237 when inv_norm=0, 255 when inv_norm=1
                        r = max(0, min(255, r))
                        g = max(0, min(255, g))
                        b = max(0, min(255, b))
                        color_map[float(v)] = f"#{r:02x}{g:02x}{b:02x}"
                else:
                    color_map = {}
                
                # Track which values we've already colored to handle duplicates
                colored_values = {}
                for v in top_30_values:
                    fv = float(v)
                    if fv not in colored_values:
                        colored_values[fv] = color_map.get(fv, "#ffffff")
            else:
                colored_values = {}
            
            # Apply colors to cells
            for row_idx in range(len(body_rows)):
                row_label = body_rows[row_idx]
                for col_idx in range(len(body_cols)):
                    col_label = body_cols[col_idx]
                    cell = table[row_idx + 1, col_idx]
                    cell.set_edgecolor("#666666")
                    cell.get_text().set_color("#000000")
                    
                    # Skip Total row and Total column for coloring
                    if row_label == "Total" or col_label == "Total":
                        cell.set_facecolor("#f0f0f0")
                    else:
                        # Get the value for this cell
                        cell_value = float(matrix.iloc[row_idx, col_idx])
                        # Check if this value is in our top 30
                        if cell_value in colored_values:
                            cell.set_facecolor(colored_values[cell_value])
                        else:
                            cell.set_facecolor("#ffffff")
            
            # Color header
            for col_idx in range(len(body_cols)):
                header_cell = table[0, col_idx]
                header_cell.set_facecolor("#f0f0f0")
                header_cell.set_edgecolor("#666666")
                header_cell.get_text().set_color("#000000")
            
            # Color row headers
            for row_idx in range(len(body_rows)):
                row_header = table[row_idx + 1, -1]
                row_header.set_facecolor("#f0f0f0")
                row_header.set_edgecolor("#666666")
                row_header.get_text().set_color("#000000")
            
            fig.suptitle(_with_policy(f"Absolute Bilateral Trade Flows: {no_co2_name} ({tech_label})"), fontsize=14, weight="bold", y=0.99)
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
            # Filter by year
            if years_filter is not None:
                if "year" in qsc_e.columns:
                    qsc_e = qsc_e[qsc_e["year"].isin(set(years_filter))]
                if "year" in qd_e.columns:
                    qd_e = qd_e[qd_e["year"].isin(set(years_filter))]
            
            # Get all regions
            all_regions = sorted(
                set(qsc_e["region"].unique()) |
                set(qd_e["region"].unique())
            )
            
            result_data = {}
            for region in all_regions:
                row = {"region": region}
                
                # Production by technology
                for tech in TECH_ORDER:
                    qsc_tech = qsc_e[(qsc_e["region"] == region) & (qsc_e["e"] == tech)]
                    row[f"qsc_{tech}"] = float(qsc_tech["production_e"].sum()) / 1e6 if not qsc_tech.empty else 0.0
                
                # Total production
                qsc_data = qsc_e[qsc_e["region"] == region]
                row["qsc"] = float(qsc_data["production_e"].sum()) / 1e6 if not qsc_data.empty else 0.0
                
                # Demand by technology
                for tech in TECH_ORDER:
                    qd_tech = qd_e[(qd_e["region"] == region) & (qd_e["e"] == tech)]
                    row[f"qd_{tech}"] = float(qd_tech["q_dom_e"].sum()) / 1e6 if not qd_tech.empty else 0.0
                
                # Total demand
                qd_data = qd_e[qd_e["region"] == region]
                row["qd"] = float(qd_data["q_dom_e"].sum()) / 1e6 if not qd_data.empty else 0.0
                
                # Net export (qe = qsc - qd)
                row["qe"] = row["qsc"] - row["qd"]
                
                # Net export by technology
                for tech in TECH_ORDER:
                    qsc_val = row[f"qsc_{tech}"]
                    qd_val = row[f"qd_{tech}"]
                    row[f"qe_{tech}"] = qsc_val - qd_val
                
                result_data[region] = row
            
            if result_data:
                result_df = pd.DataFrame.from_dict(result_data, orient="index")
                
                # Reorder columns
                column_order = ["qsc", "qsc_RES", "qsc_fossil", "qd", "qd_RES", "qd_fossil", "qe", "qe_RES", "qe_fossil"]
                column_order = [col for col in column_order if col in result_df.columns]
                result_df = result_df[column_order]
                
                # Add Total row
                sum_row = {"region": "Total"}
                for col in result_df.columns:
                    sum_row[col] = float(result_df[col].sum())
                result_df = pd.concat([result_df, pd.DataFrame([sum_row]).set_index("region")])
                
                # Create filename
                clean_name = no_co2_name.replace("_", "").replace(" ", "")
                filename = output_dir / f"Absolute_SupplyDemand_{clean_name}.png"
                
                # Create and save plain table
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
                table.scale(0.5, 0.95)  # Wider to accommodate 9 columns
                
                # Style the table
                body_rows = list(result_df.index)
                body_cols = list(result_df.columns)
                for row_idx in range(len(body_rows)):
                    for col_idx in range(len(body_cols)):
                        cell = table[row_idx + 1, col_idx]
                        cell.set_facecolor("#ffffff")
                        cell.set_edgecolor("#666666")
                        cell.get_text().set_color("#000000")
                
                # Color header
                for col_idx in range(len(body_cols)):
                    header_cell = table[0, col_idx]
                    header_cell.set_facecolor("#f0f0f0")
                    header_cell.set_edgecolor("#666666")
                    header_cell.get_text().set_color("#000000")
                
                # Color row headers
                for row_idx in range(len(body_rows)):
                    row_header = table[row_idx + 1, -1]
                    row_header.set_facecolor("#f0f0f0")
                    row_header.set_edgecolor("#666666")
                    row_header.get_text().set_color("#000000")
                
                fig.suptitle(_with_policy(f"Absolute Supply/Demand: {no_co2_name}"), fontsize=14, weight="bold", y=0.99)
                subtitle = "Rows are regions. Columns: qsc, qsc_RES, qsc_fossil, qd, qd_RES, qd_fossil, qe, qe_RES, qe_fossil (all in Mt)."
                fig.text(0.5, 0.925, subtitle, ha="center", fontsize=9)
                fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.12)
                fig.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"  Saved: {filename}")
                plt.close(fig)
    
    # Generate visualizations
    print("\nGenerating heatmaps...")
    
    for baseline_data, target_data, b_name, t_name, comp_label in comparisons:
        # Generate for each technology + total
        for tech in TECH_ORDER + ["total"]:
            if tech == "total":
                # Calculate total trade (sum of fossil and RES)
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
            
            # Create title and filename
            title = f"Bilateral Trade Flow % Change: {b_name} → {t_name} ({tech_label})"
            subtitle = "Rows are importing regions; columns are exporting regions. Cells show percentage changes in bilateral trade quantities."
            
            # Clean up label for filename
            clean_tech = tech.replace("_", "").replace(" ", "")
            clean_comp = comp_label.replace("_", "").replace(" ", "")
            filename = output_dir / f"TradeFlow_pctChange_{clean_comp}_{clean_tech}.png"
            
            # Create and save heatmap
            fig = create_heatmap(
                pct_table,
                title=title,
                subtitle=subtitle,
                output_path=filename,
                max_abs=MAX_ABS_PCT,
                table_scale=(0.425, 0.95),  # Halved the width scale from 0.85 to 0.425
            )
            plt.close(fig)
    
    # Generate supply/demand comparison tables
    print("\nGenerating supply/demand tables...")
    
    for baseline_data, target_data, b_name, t_name, comp_label in comparisons:
        # Build supply/demand percentage change table
        supply_demand_table = build_supply_demand_pct_table(
            baseline_data, target_data, years=years_filter
        )
        
        if supply_demand_table.empty:
            print(f"  WARNING: No supply/demand data for {comp_label}")
            continue
        
        # Create title and filename
        title = f"Supply/Demand % Change: {b_name} → {t_name}"
        subtitle = (
            "Rows are regions. Columns show percentage changes for: "
            "qsc (total production), qsc_RES, qsc_fossil, qd (total demand), qd_RES, qd_fossil, "
            "qe (net export = qsc-qd), qe_RES, qe_fossil."
        )
        
        # Clean up label for filename
        clean_comp = comp_label.replace("_", "").replace(" ", "")
        filename = output_dir / f"SupplyDemand_pctChange_{clean_comp}.png"
        
        # Create and save heatmap with adjusted table scale for more columns
        fig = create_heatmap(
            supply_demand_table,
            title=title,
            subtitle=subtitle,
            output_path=filename,
            max_abs=MAX_ABS_PCT,
            table_scale=(0.5, 0.95),  # Wider table to accommodate 9 columns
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




if __name__ == '__main__':
    main()
