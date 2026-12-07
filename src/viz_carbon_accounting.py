"""
viz_carbon_accounting.py — CO2 Emissions Waterfall Diagrams
==================================================================

Generates waterfall diagrams comparing CO2 emissions across different carbon
pricing scenarios (NO_CO2PRICE, DOMESTIC_CO2PRICE, CBAM) and export subsidy variants.

Input:
    - future_results_cache_*.pkl (from run/run_future_scenarios.py, under a bundle's
      cache/ folder) — per-region CO2 emissions are reconstructed from it via
      build_region_diagnostics_from_cache(). A legacy region_diagnostics.csv from an
      older run is also accepted for backward compatibility.

Output:
    Standard diagrams (always generated):
      1. NO_CO2PRICE vs DOMESTIC_CO2PRICE
      2. NO_CO2PRICE vs CBAM
      3. NO_CO2PRICE -> DOMESTIC -> CBAM (combined waterfall)
      
    Export subsidy diagrams (generated if export subsidy scenarios are found):
      4. DOMESTIC vs DOMESTIC+ExportSubsidy
      5. CBAM vs CBAM+ExportSubsidy
      6. NO_CO2PRICE -> DOMESTIC -> DOMESTIC+ExportSubsidy (combined)
      7. NO_CO2PRICE -> DOMESTIC -> CBAM -> CBAM+ExportSubsidy (three-stage, 4 bars, 3 transitions)
      
    Normalized versions of all above are also generated.
    
    Each diagram shows:
      * Baseline: Total emissions for baseline scenario (leftmost bar)
      * Regional changes: EU first, then alphabetically
        (each bar represents the change from baseline to target scenario)
      * Final total: Target scenario total emissions (rightmost bar)

Usage:
    python src/viz_carbon_accounting.py --input outputs/output_cet/future/green_grey/cache/future_results_cache_<key>.pkl

    Or with default path (most recently modified future_results_cache_*.pkl):
    python src/viz_carbon_accounting.py

The waterfall works as:
    baseline_total -> [EU_change] -> [region2_change] -> ... -> final_total
    
    Where each bar's height = (target_scenario_region_emissions - baseline_region_emissions)
    Positive bars go up, negative bars go down from the previous cumulative level.

Scenario suffixes detected:
    - _NO_CO2PRICE, _DOMESTIC_CO2PRICE, _CBAM
    - _DOMESTIC_CO2PRICE_EXPORTSUBSIDY100, _CBAM_EXPORTSUBSIDY100
    (with fallbacks for variations without leading underscore or different subsidy suffixes)
"""

import argparse
import pickle
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
if str(_root / "run") not in sys.path:
    sys.path.insert(0, str(_root / "run"))

from config import model_settings as ms
from run_future_scenarios import create_region_diagnostics_df
from viz_sweep_common import build_run_specs, default_report_pdf, group_elasticity_sweep_by_factor, run_command_hint

DEFAULT_CACHE_DIR = Path("outputs") / "output_no_cet" / "future" / "green_grey" / "cache"


# Default output folder (single-mode figures and sensitivity PDF): a carbon_shuffling/ subfolder of
# the bundle folder, i.e. next to its cache/ folder rather than inside it.
OUTPUT_SUBDIR = "carbon_shuffling"

# CBAM basis of the run(s) being plotted (ms.cbam_basis_title), added as a second title line
# to every waterfall. Set from the cache's meta (single mode) or --cbam-basis (sensitivity mode).
_POLICY_TITLE = ""


def _with_policy(title: str) -> str:
    return f"{title}\n{_POLICY_TITLE}" if _POLICY_TITLE else title


def default_output_dir(input_path: Path, subdir: str = OUTPUT_SUBDIR) -> Path:
    """<bundle>/<subdir>/ for a cache at <bundle>/cache/<key>.pkl (else <input folder>/<subdir>/)."""
    parent = Path(input_path).parent
    bundle_dir = parent.parent if parent.name == "cache" else parent
    return bundle_dir / subdir

# Maps --run-model to the bundle folder run_future_scenarios.py wrote it to (see that
# script's module docstring). single-res/single-fossil/single-scrap share one
# "single_tech" folder, namespaced by cache key. Used to auto-resolve --cache-dir from
# --run-model alone, so switching between tech configurations doesn't require typing
# out the folder path -- --cache-dir still overrides this when given explicitly.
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


ROWS_PER_PAGE = 3
SUMMARY_TABLE_ROWS_PER_PAGE = 20

# Display names for the total-bar x-axis ticks (Baseline/mid/stage/Final) in every
# waterfall chart -- keyed by the raw scenario label strings passed as baseline_label/
# target_label/mid_label/stage1_label/stage2_label/final_label. Falls back to the raw
# label for any scenario name not listed here.
_SCENARIO_DISPLAY_NAMES = {
    'NO_CO2PRICE': 'No CO2-Price',
    'DOMESTIC': 'EU ETS',
    'CBAM': 'CBAM',
    'DOMESTIC+ExportSubsidy': 'EU ETS + Export Rebate',
    'CBAM+ExportSubsidy': 'CBAM + Export Rebate',
}


def _scenario_display_name(label: str) -> str:
    return _SCENARIO_DISPLAY_NAMES.get(label, label)


def _bold_total_ticks(ax, total_indices: set) -> None:
    """Bold just the total-bar x-axis tick labels (Baseline/mid/stage/Final),
    leaving the per-region tick labels (EUR, CHA, ...) at normal weight."""
    for i, tick_label in enumerate(ax.get_xticklabels()):
        if i in total_indices:
            tick_label.set_fontweight('bold')


def load_region_diagnostics(input_path):
    """Load and preprocess region diagnostics CSV.
    
    Parameters
    ----------
    input_path : str or Path
        Path to region_diagnostics.csv file
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns including: scenario, region, co2_emissions, year
    """
    df = pd.read_csv(input_path, index_col=0)
    
    # The first column is the region index (unnamed in CSV), which becomes the DataFrame index
    # Reset index to make it a regular column
    df = df.reset_index()
    
    # Rename the index column to 'region' if it's unnamed
    if df.columns[0] == 'index' or df.columns[0] == 'Unnamed: 0':
        df = df.rename(columns={df.columns[0]: 'region'})
    elif 'i' in df.columns:
        df = df.rename(columns={'i': 'region'})
    elif 'region' not in df.columns:
        # If first column is still unnamed, name it 'region'
        df = df.rename(columns={df.columns[0]: 'region'})
    
    # Ensure we have the required columns
    required_cols = ['region', 'scenario', 'co2_emissions']
    for col in required_cols:
        if col not in df.columns:
            # Try alternative column names
            if col == 'co2_emissions' and 'CO2' in df.columns:
                df = df.rename(columns={'CO2': 'co2_emissions'})
            elif col == 'co2_emissions' and 'co2_emissions' not in df.columns:
                # Try to find any column containing 'co2' or 'CO2'
                co2_cols = [c for c in df.columns if 'co2' in c.lower()]
                if co2_cols:
                    df = df.rename(columns={co2_cols[0]: 'co2_emissions'})
                else:
                    raise ValueError(f"Required column '{col}' not found in {input_path}")
            else:
                raise ValueError(f"Required column '{col}' not found in {input_path}")

    return df


def build_region_diagnostics_from_cache(cache_path: Path, year: int | None = None) -> pd.DataFrame:
    """Build the same shape load_region_diagnostics() produces (region, scenario,
    co2_emissions, ...), directly from a future_results_cache_*.pkl (calib-year/
    elasticity-profile keyed) instead of a region_diagnostics.csv — this is the
    primary path now that run_future_scenarios.py no longer writes that CSV.

    Applies create_region_diagnostics_df(fdfs) per scenario, tagged with the
    scenario name, and concatenates. The result is a drop-in substitute for
    load_region_diagnostics()'s return value.

    year: for a multi-year cache, the projection year to build the table for (tagged
    as a "year" column). create_region_diagnostics_df() otherwise keeps only the
    cache's last projection year. None keeps that behavior (single-year caches).
    """
    with open(cache_path, "rb") as fh:
        data = pickle.load(fh)
    scenarios_dfs = data.get("scenarios_dfs", {})
    if not scenarios_dfs:
        raise ValueError(f"No scenarios_dfs found in {cache_path}")
    global _POLICY_TITLE
    _POLICY_TITLE = ms.cbam_basis_title(data.get("meta") or {})

    region_dfs = []
    for scenario_key, fdfs in scenarios_dfs.items():
        if year is not None:
            fdfs = {
                k: (v[v["year"] == year] if isinstance(v, pd.DataFrame) and "year" in v.columns else v)
                for k, v in fdfs.items()
            }
            if fdfs.get("qsc") is None or fdfs["qsc"].empty:
                raise ValueError(f"Year {year} not in {cache_path.name} (scenario {scenario_key})")
        region_df = create_region_diagnostics_df(fdfs)
        region_df["scenario"] = scenario_key
        if year is not None:
            region_df["year"] = year
        region_dfs.append(region_df)

    combined = pd.concat(region_dfs)
    combined = combined.reset_index().rename(columns={combined.reset_index().columns[0]: "region"})
    return combined


WATERFALL_MAX_REGIONS = 12   # above this (ATLAS: 27) the smallest movers are pooled into "Other"


def collapse_minor_regions(df: pd.DataFrame, max_regions: int = WATERFALL_MAX_REGIONS) -> pd.DataFrame:
    """Keep EUR and the regions whose emissions move most across scenarios; sum the rest.

    For region sets with more than `max_regions` regions, the waterfalls get one bar per kept
    region plus "Other (n)". Regions are ranked by the range of co2_emissions over all scenarios
    (and years), so the bars that remain are the ones that carry the policy effect. Returns only
    the columns the waterfalls read (scenario, region, co2_emissions, year if present).
    """
    df = df[df["region"] != "TOTAL"]   # a sum row, not a region (extract_scenario_data drops it too)
    if df["region"].nunique() <= max_regions:
        return df
    keys = [c for c in ("scenario", "year") if c in df.columns]
    spread = df.groupby("region")["co2_emissions"].agg(lambda s: s.max() - s.min())
    keep = ["EUR"] if "EUR" in spread.index else []
    keep += [r for r in spread.drop(keep, errors="ignore").sort_values(ascending=False).index[: max_regions - 1 - len(keep)]]
    n_other = spread.size - len(keep)
    out = df[keys + ["region", "co2_emissions"]].copy()
    out.loc[~out["region"].isin(keep), "region"] = f"Other ({n_other})"
    out = out.groupby(keys + ["region"], as_index=False, sort=False)["co2_emissions"].sum()
    print(f"  {spread.size} regions: waterfalls show {', '.join(keep)} and Other ({n_other}).")
    return out


def region_emissions_delta(
    df: pd.DataFrame, baseline_suffix: str, target_suffix: str, year: int | None = None
) -> pd.Series:
    """Per-region CO2 emissions delta (target - baseline) for one policy transition.

    This is the waterfall "bar height" per region for a single transition —
    the metric swept across calib-years/elasticity-profiles for sensitivity
    comparison (see run/analyze_policy_sensitivity.py).
    """
    baseline_data = extract_scenario_data(df, baseline_suffix, year)
    target_data = extract_scenario_data(df, target_suffix, year)
    baseline_series = baseline_data.set_index("region")["co2_emissions"]
    target_series = target_data.set_index("region")["co2_emissions"]
    return target_series.sub(baseline_series, fill_value=0.0)


def extract_scenario_data(df, scenario_suffix, year=None, allow_no_match=False):
    """Extract CO2 emissions data for a specific scenario suffix.
    
    Handles both base suffixes and export subsidy variants (e.g., '_EXPORTSUBSIDY100').
    
    Parameters
    ----------
    df : pd.DataFrame
        Region diagnostics DataFrame
    scenario_suffix : str
        One of: '_NO_CO2PRICE', '_DOMESTIC_CO2PRICE', '_CBAM', 
               '_DOMESTIC_CO2PRICE_EXPORTSUBSIDY100', '_CBAM_EXPORTSUBSIDY100'
    year : int or None
        Specific year to extract, or None for all years
    allow_no_match : bool
        If True, return empty DataFrame instead of raising error when no match found
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: region, co2_emissions
    """
    # List of possible suffixes to try (in order of preference)
    possible_suffixes = [scenario_suffix, scenario_suffix.lstrip('_')]
    
    # If the suffix doesn't contain EXPORTSUBSIDY, also try with export subsidy variants
    if 'EXPORTSUBSIDY' not in scenario_suffix:
        possible_suffixes.extend([
            f"{scenario_suffix}_EXPORTSUBSIDY100",
            f"{scenario_suffix.lstrip('_')}_EXPORTSUBSIDY100",
            f"{scenario_suffix}_EXPORTSUBSIDY",
            f"{scenario_suffix.lstrip('_')}_EXPORTSUBSIDY",
        ])
    
    matching = pd.DataFrame()
    for suffix in possible_suffixes:
        matching = df[df['scenario'].str.endswith(suffix)].copy()
        if not matching.empty:
            break
    
    if matching.empty:
        if allow_no_match:
            # Return empty DataFrame with correct columns
            region_col = 'region' if 'region' in df.columns else ('i' if 'i' in df.columns else df.columns[0])
            return pd.DataFrame(columns=[region_col, 'co2_emissions'])
        raise ValueError(f"No scenarios found with suffix '{scenario_suffix}' or its variants")
    
    if year is not None:
        year_col = 'year' if 'year' in matching.columns else 'Year' if 'Year' in matching.columns else None
        if year_col:
            matching = matching[matching[year_col] == year]
    
    # Filter out TOTAL row if present (it's a sum, not a real region)
    region_col = 'region' if 'region' in matching.columns else 'i' if 'i' in matching.columns else matching.columns[0]
    if region_col in matching.columns:
        matching = matching[matching[region_col] != 'TOTAL']
    
    # Get the first matching scenario (in case there are multiple years)
    # Aggregate by region, taking the first value if multiple
    result = matching.groupby(region_col, as_index=False).first()
    
    return result[[region_col, 'co2_emissions']].rename(columns={region_col: 'region'})


def get_scenario_total(df, scenario_suffix, year=None):
    """Get total CO2 emissions for a scenario.
    
    Parameters
    ----------
    df : pd.DataFrame
        Region diagnostics DataFrame
    scenario_suffix : str
        Scenario suffix to filter by
    year : int or None
        Specific year, or None for all
        
    Returns
    -------
    float
        Total CO2 emissions across all regions
    """
    data = extract_scenario_data(df, scenario_suffix, year)
    return float(data['co2_emissions'].sum())


def get_region_emissions(df, scenario_suffix, region, year=None):
    """Get CO2 emissions for a specific region and scenario.
    
    Parameters
    ----------
    df : pd.DataFrame
        Region diagnostics DataFrame
    scenario_suffix : str
        Scenario suffix to filter by
    region : str
        Region code (e.g., 'EUR', 'CHA', 'IND')
    year : int or None
        Specific year, or None for all
        
    Returns
    -------
    float
        CO2 emissions for the region
    """
    data = extract_scenario_data(df, scenario_suffix, year)
    region_data = data[data['region'] == region]
    if region_data.empty:
        return 0.0
    return float(region_data.iloc[0]['co2_emissions'])


def create_waterfall_diagram(baseline_data, target_data, baseline_label, target_label, 
                            output_path, regions_order=None):
    """Create a waterfall diagram comparing CO2 emissions between scenarios.
    
    Parameters
    ----------
    baseline_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for baseline scenario
    target_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for target scenario
    baseline_label : str
        Label for baseline scenario (e.g., 'NO_CO2PRICE')
    target_label : str
        Label for target scenario (e.g., 'DOMESTIC_CO2PRICE')
    output_path : Path
        Where to save the figure
    regions_order : list or None
        Order of regions to display. If None, uses EU first then alphabetical.
        
    Returns
    -------
    matplotlib.figure.Figure
        The generated figure
    """
    # Merge the two datasets
    merged = pd.merge(baseline_data, target_data, on='region', suffixes=('_baseline', '_target'))
    
    # Calculate changes for each region
    merged['change'] = merged['co2_emissions_target'] - merged['co2_emissions_baseline']
    
    # Get baseline total
    baseline_total = float(merged['co2_emissions_baseline'].sum())
    target_total = float(merged['co2_emissions_target'].sum())
    
    # Determine region order: EU first, then alphabetically
    if regions_order is None:
        all_regions = sorted(merged['region'].unique())
        if 'EUR' in all_regions:
            all_regions.remove('EUR')
            regions_order = ['EUR'] + all_regions
        else:
            regions_order = all_regions
    
    # Filter and order by regions_order
    merged = merged[merged['region'].isin(regions_order)].copy()
    merged['region_order'] = merged['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged = merged.sort_values('region_order').reset_index(drop=True)
    
    # Set up the figure
    n_regions = len(merged)
    # Halves the gap between bars vs spacing=1 (spacing = width + (1-width)/2), keeping
    # bar width itself unchanged; figsize is scaled the same way so bars still render at
    # their original physical width instead of matplotlib's autoscale stretching them.
    bar_spacing = 0.8
    fig, ax = plt.subplots(figsize=(14 * bar_spacing, 8))

    # Calculate cumulative values for positioning
    cumulative = [baseline_total]
    for i in range(n_regions):
        cumulative.append(cumulative[-1] + merged.iloc[i]['change'])

    # Set y-axis limits: 5-10 points above/below baseline to accommodate drops
    y_min = min(cumulative) - 10
    y_max = max(cumulative) + 5
    ax.set_ylim(y_min, y_max)
    
    # Plot baseline bar (starting point)
    baseline_color = '#4a90d9'
    ax.bar(0, baseline_total, color=baseline_color, width=0.6, 
           edgecolor='black', linewidth=1, label=f'{baseline_label} Total')
    
    # Plot region change bars
    colors = []
    for i in range(n_regions):
        change = merged.iloc[i]['change']
        region = merged.iloc[i]['region']
        
        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases
        colors.append(color)
        
        # Bar goes from cumulative[i] to cumulative[i+1]
        # The height is the absolute change
        bottom = cumulative[i] if change > 0 else cumulative[i+1]
        height = abs(change)
        
        ax.bar((i+1) * bar_spacing, height, bottom=bottom, color=color, width=0.6,
               edgecolor='black', linewidth=1,
               label=f'{region}: {change:+.1f} MtCO2')

    # Plot final total bar
    final_color = '#d9924a'
    ax.bar((n_regions+1) * bar_spacing, target_total, color=final_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{target_label} Total')
    
    # Add value labels on top of each bar
    # Baseline
    ax.text(0, baseline_total, f'{baseline_total:,.1f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Region changes
    for i in range(n_regions):
        change = merged.iloc[i]['change']
        region = merged.iloc[i]['region']
        x_pos = (i + 1) * bar_spacing
        y_pos = cumulative[i+1]

        # Position label above or below depending on change direction
        if change > 0:
            va = 'bottom'
            label_y = y_pos + 2
        else:
            va = 'top'
            label_y = y_pos - 2

        # For EUR decrease, make the label more prominent below the drop
        if region == 'EUR' and change < 0:
            ax.text(x_pos, label_y - 8, f'EUR decrease: {change:.1f} MtCO2',
                    ha='center', va='top', fontweight='bold', fontsize=10,
                    color='black', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2))

        ax.text(x_pos, label_y, f'{change:+.1f}',
                ha='center', va=va, fontweight='bold', fontsize=9,
                color='white' if abs(change) > 10 else 'black')

    # Final total
    ax.text((n_regions+1) * bar_spacing, target_total, f'{target_total:,.1f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Customize the plot
    region_labels = [_scenario_display_name(baseline_label)] + [r for r in merged['region']] + [_scenario_display_name(target_label)]
    ax.set_xticks([k * bar_spacing for k in range(n_regions + 2)])
    ax.set_xticklabels(region_labels, rotation=45, ha='right', fontsize=20)
    _bold_total_ticks(ax, {0, n_regions + 1})
    ax.tick_params(axis='y', labelsize=10)

    ax.set_ylabel('CO2 Emissions (MtCO2)', fontsize=12, fontweight='bold')
    ax.set_title(_with_policy(f'CO2 Emissions Waterfall: {baseline_label} → {target_label}'),
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add horizontal line at baseline for reference
    ax.axhline(baseline_total, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    # Add grid
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
    # Add legend
    # ax.legend(loc='upper right', fontsize=8)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save and return
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved waterfall diagram: {output_path}")
    
    return fig


def create_combined_waterfall_diagram(baseline_data, mid_data, final_data, 
                                       baseline_label, mid_label, final_label,
                                       output_path, regions_order=None):
    """Create a combined waterfall diagram with an intermediate total.
    
    Shows: Baseline → [baseline→mid regional changes] → Mid Total → [mid→final regional changes] → Final Total
    
    Parameters
    ----------
    baseline_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for baseline scenario
    mid_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for intermediate scenario
    final_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for final scenario
    baseline_label : str
        Label for baseline scenario (e.g., 'NO_CO2PRICE')
    mid_label : str
        Label for intermediate scenario (e.g., 'DOMESTIC')
    final_label : str
        Label for final scenario (e.g., 'CBAM')
    output_path : Path
        Where to save the figure
    regions_order : list or None
        Order of regions to display. If None, uses EU first then alphabetical.
        
    Returns
    -------
    matplotlib.figure.Figure
        The generated figure
    """
    # Calculate changes from baseline to mid
    merged1 = pd.merge(baseline_data, mid_data, on='region', suffixes=('_baseline', '_mid'))
    merged1['change'] = merged1['co2_emissions_mid'] - merged1['co2_emissions_baseline']
    
    # Calculate changes from mid to final
    merged2 = pd.merge(mid_data, final_data, on='region', suffixes=('_mid', '_final'))
    merged2['change'] = merged2['co2_emissions_final'] - merged2['co2_emissions_mid']
    
    # Get totals
    baseline_total = float(merged1['co2_emissions_baseline'].sum())
    mid_total = float(merged1['co2_emissions_mid'].sum())
    final_total = float(merged2['co2_emissions_final'].sum())
    
    # Determine region order: EU first, then alphabetically
    if regions_order is None:
        all_regions = sorted(merged1['region'].unique())
        if 'EUR' in all_regions:
            all_regions.remove('EUR')
            regions_order = ['EUR'] + all_regions
        else:
            regions_order = all_regions
    
    # Filter and order by regions_order
    merged1 = merged1[merged1['region'].isin(regions_order)].copy()
    merged1['region_order'] = merged1['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged1 = merged1.sort_values('region_order').reset_index(drop=True)
    
    merged2 = merged2[merged2['region'].isin(regions_order)].copy()
    merged2['region_order'] = merged2['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged2 = merged2.sort_values('region_order').reset_index(drop=True)
    
    # Set up the figure
    n_regions = len(regions_order)
    # Halves the gap between bars vs spacing=1 (spacing = width + (1-width)/2), keeping
    # bar width itself unchanged; figsize is scaled the same way so bars still render at
    # their original physical width instead of matplotlib's autoscale stretching them.
    bar_spacing = 0.8
    fig, ax = plt.subplots(figsize=(16 * bar_spacing, 8))

    # Calculate cumulative values
    # Part 1: baseline -> mid
    cumulative1 = [baseline_total]
    for i in range(n_regions):
        cumulative1.append(cumulative1[-1] + merged1.iloc[i]['change'])

    # Part 2: mid -> final (starts from mid_total)
    cumulative2 = [mid_total]
    for i in range(n_regions):
        cumulative2.append(cumulative2[-1] + merged2.iloc[i]['change'])

    # Combine all cumulative values for y-axis limits
    all_cumulative = cumulative1 + cumulative2
    y_min = min(all_cumulative) - 10
    y_max = max(all_cumulative) + 5
    ax.set_ylim(y_min, y_max)

    # Position tracking (current_pos stays a plain integer counter; bar_spacing is
    # only applied at each point of use so the final tick count below stays exact)
    current_pos = 0

    # Plot baseline bar
    baseline_color = '#4a90d9'
    ax.bar(current_pos * bar_spacing, baseline_total, color=baseline_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{baseline_label} Total')
    ax.text(current_pos * bar_spacing, baseline_total, f'{baseline_total:,.1f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)
    current_pos += 1

    # Plot first set of regional changes (baseline -> mid)
    for i in range(n_regions):
        change = merged1.iloc[i]['change']
        region = merged1.iloc[i]['region']

        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases

        bottom = cumulative1[i] if change > 0 else cumulative1[i+1]
        height = abs(change)

        ax.bar(current_pos * bar_spacing, height, bottom=bottom, color=color, width=0.6,
               edgecolor='black', linewidth=1,
               label=f'{region}: {change:+.1f} MtCO2')

        # Add value label
        y_pos = cumulative1[i+1]
        if change > 0:
            va = 'bottom'
            label_y = y_pos + 2
        else:
            va = 'top'
            label_y = y_pos - 2

        # For EUR decrease, make the label more prominent below the drop
        if region == 'EUR' and change < 0:
            ax.text(current_pos * bar_spacing, label_y - 1, f'{change:.1f}',
                    ha='center', va='top', fontweight='bold', fontsize=10,
                    color='black', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2))

        ax.text(current_pos * bar_spacing, label_y, f'{change:+.1f}',
                ha='center', va=va, fontweight='bold', fontsize=9,
                color='white' if abs(change) > 10 else 'black')
        current_pos += 1

    # Plot mid total bar
    mid_color = '#d9924a'
    ax.bar(current_pos * bar_spacing, mid_total, color=mid_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{mid_label} Total')
    ax.text(current_pos * bar_spacing, mid_total, f'{mid_total:,.1f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)
    current_pos += 1

    # Plot second set of regional changes (mid -> final)
    for i in range(n_regions):
        change = merged2.iloc[i]['change']
        region = merged2.iloc[i]['region']

        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases

        bottom = cumulative2[i] if change > 0 else cumulative2[i+1]
        height = abs(change)

        ax.bar(current_pos * bar_spacing, height, bottom=bottom, color=color, width=0.6,
               edgecolor='black', linewidth=1,
               label=f'{region}: {change:+.1f} MtCO2')

        # Add value label
        y_pos = cumulative2[i+1]
        if change > 0:
            va = 'bottom'
            label_y = y_pos + 2
        else:
            va = 'top'
            label_y = y_pos - 2

        ax.text(current_pos * bar_spacing, label_y, f'{change:+.1f}',
                ha='center', va=va, fontweight='bold', fontsize=9,
                color='white' if abs(change) > 10 else 'black')
        current_pos += 1

    # Plot final total bar
    final_color = '#8a4ad9'
    ax.bar(current_pos * bar_spacing, final_total, color=final_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{final_label} Total')
    ax.text(current_pos * bar_spacing, final_total, f'{final_total:,.1f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Customize the plot
    # Build labels: baseline, [regions part 1], mid total, [regions part 2], final total
    region_labels = [_scenario_display_name(baseline_label)] + [r for r in regions_order] + [_scenario_display_name(mid_label)] + [r for r in regions_order] + [_scenario_display_name(final_label)]
    ax.set_xticks([k * bar_spacing for k in range(current_pos + 1)])
    ax.set_xticklabels(region_labels, rotation=45, ha='right', fontsize=16)
    _bold_total_ticks(ax, {0, n_regions + 1, 2 * n_regions + 2})
    ax.tick_params(axis='y', labelsize=10)

    ax.set_ylabel('CO2 Emissions (MtCO2)', fontsize=12, fontweight='bold')
    ax.set_title(_with_policy(f'CO2 Emissions Waterfall: {baseline_label} → {mid_label} → {final_label}'),
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add horizontal line at baseline for reference
    ax.axhline(baseline_total, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    # Add grid
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
    # Add legend with 2 columns
    #ax.legend(loc='upper right', fontsize=8, ncol=2)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save and return
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved combined waterfall diagram: {output_path}")
    
    return fig


def create_normalized_waterfall_diagram(baseline_data, target_data, baseline_label, target_label,
                                         output_path, regions_order=None):
    """Create a normalized waterfall diagram comparing CO2 emissions between scenarios.
    
    Baseline total is normalized to 100, all other values are percentage points relative to baseline.

    Parameters
    ----------
    baseline_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for baseline scenario
    target_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for target scenario
    baseline_label : str
        Label for baseline scenario (e.g., 'NO_CO2PRICE')
    target_label : str
        Label for target scenario (e.g., 'DOMESTIC_CO2PRICE')
    output_path : Path
        Where to save the figure
    regions_order : list or None
        Order of regions to display. If None, uses EU first then alphabetical.
        
    Returns
    -------
    matplotlib.figure.Figure
        The generated figure
    """
    # Merge the two datasets
    merged = pd.merge(baseline_data, target_data, on='region', suffixes=('_baseline', '_target'))
    
    # Calculate changes for each region
    merged['change'] = merged['co2_emissions_target'] - merged['co2_emissions_baseline']
    
    # Get baseline total and calculate normalization factor
    baseline_total = float(merged['co2_emissions_baseline'].sum())
    target_total = float(merged['co2_emissions_target'].sum())
    scale_factor = 100.0 / baseline_total
    
    # Normalize all values
    merged['co2_emissions_baseline'] = merged['co2_emissions_baseline'] * scale_factor
    merged['co2_emissions_target'] = merged['co2_emissions_target'] * scale_factor
    merged['change'] = merged['co2_emissions_target'] - merged['co2_emissions_baseline']
    
    # Recalculate totals after normalization
    baseline_total = 100.0  # Should be exactly 100 after normalization
    target_total = float(merged['co2_emissions_target'].sum())
    
    # Determine region order: EU first, then alphabetically
    if regions_order is None:
        all_regions = sorted(merged['region'].unique())
        if 'EUR' in all_regions:
            all_regions.remove('EUR')
            regions_order = ['EUR'] + all_regions
        else:
            regions_order = all_regions
    
    # Filter and order by regions_order
    merged = merged[merged['region'].isin(regions_order)].copy()
    merged['region_order'] = merged['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged = merged.sort_values('region_order').reset_index(drop=True)
    
    # Set up the figure
    n_regions = len(merged)
    # Halves the gap between bars vs spacing=1 (spacing = width + (1-width)/2), keeping
    # bar width itself unchanged; figsize is scaled the same way so bars still render at
    # their original physical width instead of matplotlib's autoscale stretching them.
    bar_spacing = 0.8
    fig, ax = plt.subplots(figsize=(14 * bar_spacing, 8))

    # Calculate cumulative values for positioning
    cumulative = [baseline_total]
    for i in range(n_regions):
        cumulative.append(cumulative[-1] + merged.iloc[i]['change'])

    # Set y-axis limits: accommodate drops
    y_min = min(cumulative) - 1
    y_max = max(cumulative) + 1
    ax.set_ylim(y_min, y_max)

    # Plot baseline bar (starting point) - always 100
    baseline_color = '#4a90d9'
    ax.bar(0, baseline_total, color=baseline_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{baseline_label} Total')

    # Plot region change bars
    for i in range(n_regions):
        change = merged.iloc[i]['change']
        region = merged.iloc[i]['region']

        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases

        # Bar goes from cumulative[i] to cumulative[i+1]
        # The height is the absolute change
        bottom = cumulative[i] if change > 0 else cumulative[i+1]
        height = abs(change)

        ax.bar((i+1) * bar_spacing, height, bottom=bottom, color=color, width=0.6,
               edgecolor='black', linewidth=1,
               label=f'{region}: {change:+.2f}')

    # Plot final total bar (absolute percentage of baseline)
    final_color = '#d9924a'
    ax.bar((n_regions+1) * bar_spacing, target_total, color=final_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{target_label} Total')

    # Add value labels on top of each bar
    # Baseline
    ax.text(0, baseline_total, f'{baseline_total:.2f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Region changes
    for i in range(n_regions):
        change = merged.iloc[i]['change']
        region = merged.iloc[i]['region']
        x_pos = (i + 1) * bar_spacing
        y_pos = cumulative[i+1]
        
        # Position label above or below depending on change direction
        if change > 0:
            va = 'bottom'
            label_y = y_pos + 0.2
        else:
            va = 'top'
            label_y = y_pos - 0.2
        
        # For EUR decrease, make the label more prominent below the drop
        if region == 'EUR' and change < 0:
            ax.text(x_pos, label_y - 8, f'EUR decrease: {change:.2f}',
                    ha='center', va='top', fontweight='bold', fontsize=10,
                    color='black', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2))
        
        ax.text(x_pos, label_y, f'{change:+.2f}',
                ha='center', va=va, fontweight='bold', fontsize=9,
                color='white' if abs(change) > 10 else 'black')
    
    # Final total
    ax.text((n_regions+1) * bar_spacing, target_total, f'{target_total:.2f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Customize the plot
    region_labels = [_scenario_display_name(baseline_label)] + [r for r in merged['region']] + [_scenario_display_name(target_label)]
    ax.set_xticks([k * bar_spacing for k in range(n_regions + 2)])
    ax.set_xticklabels(region_labels, rotation=45, ha='right', fontsize=20)
    _bold_total_ticks(ax, {0, n_regions + 1})
    ax.tick_params(axis='y', labelsize=10)

    ax.set_ylabel('CO2 Emissions (% relative to baseline)', fontsize=12, fontweight='bold')
    ax.set_title(_with_policy(f'CO2 Emissions Waterfall [Normalized]: {baseline_label} → {target_label}'),
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add horizontal line at baseline for reference
    ax.axhline(baseline_total, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    # Add grid
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save and return
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved normalized waterfall diagram: {output_path}")
    
    return fig


def _three_stage_series(baseline_data, stage1_data, stage2_data, final_data) -> dict:
    """Totals and per-region change Series for one baseline->stage1->stage2->final
    run -- the same computation create_three_stage_waterfall_diagram does for the
    run it plots, factored out so sensitivity-overlay runs can reuse it without
    duplicating the merge/sum logic. Order-independent (indexed by region label).
    """
    merged1 = pd.merge(baseline_data, stage1_data, on='region', suffixes=('_baseline', '_stage1'))
    merged1['change'] = merged1['co2_emissions_stage1'] - merged1['co2_emissions_baseline']

    merged2 = pd.merge(stage1_data, stage2_data, on='region', suffixes=('_stage1', '_stage2'))
    merged2['change'] = merged2['co2_emissions_stage2'] - merged2['co2_emissions_stage1']

    merged3 = pd.merge(stage2_data, final_data, on='region', suffixes=('_stage2', '_final'))
    merged3['change'] = merged3['co2_emissions_final'] - merged3['co2_emissions_stage2']

    return {
        "baseline_total": float(merged1['co2_emissions_baseline'].sum()),
        "stage1_total": float(merged1['co2_emissions_stage1'].sum()),
        "stage2_total": float(merged2['co2_emissions_stage2'].sum()),
        "final_total": float(merged3['co2_emissions_final'].sum()),
        "changes1": merged1.set_index('region')['change'],
        "changes2": merged2.set_index('region')['change'],
        "changes3": merged3.set_index('region')['change'],
    }


def create_three_stage_waterfall_diagram(baseline_data, stage1_data, stage2_data, final_data,
                                               baseline_label, stage1_label, stage2_label, final_label,
                                               output_path=None, regions_order=None, y_padding=(10, 5), decimal_places=1, is_normalized=False, label_offset=2,
                                               ax: plt.Axes | None = None,
                                               whisker_runs: list[tuple] | None = None,
                                               whisker_style: str = "minmax",
                                               whisker_note: str = "calib-year + elasticity-profile sweeps"):
    """Create a three-stage waterfall diagram with three transitions.
    
    Shows: Baseline → [baseline→stage1 regional changes] → Stage1 Total → 
           [stage1→stage2 regional changes] → Stage2 Total → 
           [stage2→final regional changes] → Final Total
    
    This creates a 4-bar waterfall with 3 transitions, perfect for showing
    cumulative effects like: NO_CO2PRICE → DOMESTIC → CBAM → CBAM+ExportSubsidy
    
    Parameters
    ----------
    baseline_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for baseline scenario
    stage1_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for first intermediate scenario
    stage2_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for second intermediate scenario
    final_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for final scenario
    baseline_label : str
        Label for baseline scenario (e.g., 'NO_CO2PRICE')
    stage1_label : str
        Label for first intermediate scenario (e.g., 'DOMESTIC')
    stage2_label : str
        Label for second intermediate scenario (e.g., 'CBAM')
    final_label : str
        Label for final scenario (e.g., 'CBAM+ExportSubsidy')
    output_path : Path or None
        Where to save the figure. Ignored when `ax` is provided -- the caller
        owns saving/closing the parent figure.
    regions_order : list or None
        Order of regions to display. If None, uses EU first then alphabetical.
    y_padding : tuple
        (bottom_padding, top_padding) for y-axis limits. Default: (10, 5)
    decimal_places : int
        Number of decimal places for value labels. Default: 1
    is_normalized : bool
        If True, uses percentage formatting. Default: False
    label_offset : float
        Distance of value labels from bars. Default: 2 (for absolute), 0.1 for normalized
    ax : matplotlib.axes.Axes or None
        If provided, draw into this existing Axes instead of creating a new
        standalone figure -- used to embed several sensitivity runs as stacked
        rows on one PDF page.
    whisker_runs : list of (baseline_data, stage1_data, stage2_data, final_data) tuples, or None
        Optional: other sensitivity runs (e.g. a calib-year/elasticity-profile
        sweep, typically including this run's own data too), same shape as the
        4 positional DataFrames above. When provided, overlays each bar's
        spread across all of them -- purely additive; omitting this parameter
        leaves the chart pixel-identical to before. Applied to all bars,
        including the 4 stage-total bars.
    whisker_style : str
        "minmax" (default): error-bar whisker spanning the full min-max range
        across whisker_runs. "violin": a violin (KDE) showing the actual shape
        of the distribution. Bars with fewer than 2 distinct values across
        whisker_runs are silently skipped (no meaningful KDE/whisker exists).
    whisker_note : str
        Short description of what whisker_runs spans, shown in the sensitivity
        caption (e.g. "sigma_dom sweep" for a single-factor sub-chapter summary).
        Ignored unless whisker_runs is given.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure
    """
    standalone = ax is None

    # Calculate changes for each transition
    merged1 = pd.merge(baseline_data, stage1_data, on='region', suffixes=('_baseline', '_stage1'))
    merged1['change'] = merged1['co2_emissions_stage1'] - merged1['co2_emissions_baseline']
    
    merged2 = pd.merge(stage1_data, stage2_data, on='region', suffixes=('_stage1', '_stage2'))
    merged2['change'] = merged2['co2_emissions_stage2'] - merged2['co2_emissions_stage1']
    
    merged3 = pd.merge(stage2_data, final_data, on='region', suffixes=('_stage2', '_final'))
    merged3['change'] = merged3['co2_emissions_final'] - merged3['co2_emissions_stage2']
    
    # Get totals
    baseline_total = float(merged1['co2_emissions_baseline'].sum())
    stage1_total = float(merged1['co2_emissions_stage1'].sum())
    stage2_total = float(merged2['co2_emissions_stage2'].sum())
    final_total = float(merged3['co2_emissions_final'].sum())
    
    # Determine region order: EU first, then alphabetically
    if regions_order is None:
        all_regions = sorted(merged1['region'].unique())
        if 'EUR' in all_regions:
            all_regions.remove('EUR')
            regions_order = ['EUR'] + all_regions
        else:
            regions_order = all_regions
    
    # Filter and order by regions_order
    merged1 = merged1[merged1['region'].isin(regions_order)].copy()
    merged1['region_order'] = merged1['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged1 = merged1.sort_values('region_order').reset_index(drop=True)
    
    merged2 = merged2[merged2['region'].isin(regions_order)].copy()
    merged2['region_order'] = merged2['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged2 = merged2.sort_values('region_order').reset_index(drop=True)
    
    merged3 = merged3[merged3['region'].isin(regions_order)].copy()
    merged3['region_order'] = merged3['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged3 = merged3.sort_values('region_order').reset_index(drop=True)
    
    # Set up the figure - wider for 4 stages
    n_regions = len(regions_order)
    # Halves the gap between bars vs spacing=1 (spacing = width + (1-width)/2), keeping
    # bar width itself unchanged; figsize is scaled the same way so bars still render at
    # their original physical width instead of matplotlib's autoscale stretching them.
    bar_spacing = 0.75
    if standalone:
        fig, ax = plt.subplots(figsize=(20 * bar_spacing, 8))
    else:
        fig = ax.figure

    # Pre-compute each whisker run's totals/per-region changes once (order-independent,
    # looked up by region label below -- no-op unless whisker_runs given)
    whisker_series = (
        [_three_stage_series(wb, w1, w2, wf) for wb, w1, w2, wf in whisker_runs]
        if whisker_runs else None
    )
    bar_width = 0.5

    def _overlay_sensitivity(x_pos: float, own_value: float, other_values: list[float], color: str) -> None:
        """Additive sensitivity-spread overlay at one bar's x position -- no-op
        unless whisker_series was given. `own_value` is this run's own value at
        that bar (a total, or a rebased cumulative level for region-change bars);
        `other_values` are the equivalent values from every whisker run."""
        if whisker_series is None:
            return
        run_values = [v for v in other_values if v is not None and not pd.isna(v)]
        run_values.append(own_value)
        if whisker_style == "violin":
            if len(set(run_values)) >= 2:
                vp = ax.violinplot(
                    [run_values], positions=[x_pos], widths=bar_width * 0.85,
                    showmeans=False, showmedians=False, showextrema=False,
                )
                for body in vp["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor("black")
                    body.set_linewidth(0.6)
                    body.set_alpha(0.55)
                    body.set_zorder(6)
        else:
            low_err = own_value - min(run_values)
            high_err = max(run_values) - own_value
            ax.errorbar(
                [x_pos], [own_value], yerr=[[low_err], [high_err]], fmt="none",
                ecolor="black", elinewidth=1.0, capsize=2.5, zorder=5,
            )

    # Calculate cumulative values for each transition
    # Transition 1: baseline -> stage1
    cumulative1 = [baseline_total]
    for i in range(n_regions):
        cumulative1.append(cumulative1[-1] + merged1.iloc[i]['change'])
    
    # Transition 2: stage1 -> stage2
    cumulative2 = [stage1_total]
    for i in range(n_regions):
        cumulative2.append(cumulative2[-1] + merged2.iloc[i]['change'])
    
    # Transition 3: stage2 -> final
    cumulative3 = [stage2_total]
    for i in range(n_regions):
        cumulative3.append(cumulative3[-1] + merged3.iloc[i]['change'])
    
    # Combine all cumulative values for y-axis limits
    all_cumulative = cumulative1 + cumulative2 + cumulative3
    if whisker_series:
        # Extend the range to cover every whisker/violin overlay too (same
        # totals + rebased-cumulative values _overlay_sensitivity computes
        # below), so sensitivity spread on the total bars isn't clipped.
        for w in whisker_series:
            all_cumulative += [w["baseline_total"], w["stage1_total"], w["stage2_total"], w["final_total"]]
        for i in range(n_regions):
            r1, r2, r3 = merged1.iloc[i]['region'], merged2.iloc[i]['region'], merged3.iloc[i]['region']
            for w in whisker_series:
                all_cumulative += [
                    v for v in (
                        cumulative1[i] + w["changes1"].get(r1, np.nan),
                        cumulative2[i] + w["changes2"].get(r2, np.nan),
                        cumulative3[i] + w["changes3"].get(r3, np.nan),
                    ) if not pd.isna(v)
                ]
    y_min = min(all_cumulative) - y_padding[0]
    y_max = max(all_cumulative) + y_padding[1]
    ax.set_ylim(y_min, y_max)
    
    # Position tracking (current_pos stays a plain integer counter; bar_spacing is
    # only applied at each point of use so the final tick count below stays exact)
    current_pos = 0

    # Colors for different stages
    baseline_color = '#4a90d9'
    stage1_color = '#d9924a'
    stage2_color = '#8a4ad9'
    final_color = '#4ad94a'

    # Plot baseline bar
    ax.bar(current_pos * bar_spacing, baseline_total, color=baseline_color, width=0.5,
           edgecolor='black', linewidth=1, label=f'{baseline_label} Total')
    dec_fmt_total = decimal_places
    ax.text(current_pos * bar_spacing, baseline_total, f'{baseline_total:,.{dec_fmt_total}f}',
            ha='center', va='bottom', fontweight='bold', fontsize=8)
    _overlay_sensitivity(
        current_pos * bar_spacing, baseline_total,
        [w["baseline_total"] for w in whisker_series] if whisker_series else [],
        baseline_color,
    )
    current_pos += 1

    # Plot first transition: baseline -> stage1 (regional changes)
    for i in range(n_regions):
        change = merged1.iloc[i]['change']
        region = merged1.iloc[i]['region']

        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases

        bottom = cumulative1[i] if change > 0 else cumulative1[i+1]
        height = abs(change)

        ax.bar(current_pos * bar_spacing, height, bottom=bottom, color=color, width=0.5,
               edgecolor='black', linewidth=1)

        # Add value label
        y_pos = cumulative1[i+1]
        if change > 0:
            va = 'bottom'
            label_y = y_pos + label_offset
        else:
            va = 'top'
            label_y = y_pos - label_offset

        # Format decimal places
        dec_fmt = decimal_places if not is_normalized else decimal_places
        ax.text(current_pos * bar_spacing, label_y, f'{change:+.{dec_fmt}f}',
                ha='center', va=va, fontweight='bold', fontsize=8,
                color='white' if abs(change) > 10 else 'black')
        _overlay_sensitivity(
            current_pos * bar_spacing, y_pos,
            [cumulative1[i] + w["changes1"].get(region, np.nan) for w in whisker_series] if whisker_series else [],
            color,
        )
        current_pos += 1

    # Plot stage1 total bar
    ax.bar(current_pos * bar_spacing, stage1_total, color=stage1_color, width=0.5,
           edgecolor='black', linewidth=1, label=f'{stage1_label} Total')
    ax.text(current_pos * bar_spacing, stage1_total, f'{stage1_total:,.{decimal_places}f}',
            ha='center', va='bottom', fontweight='bold', fontsize=8)
    _overlay_sensitivity(
        current_pos * bar_spacing, stage1_total,
        [w["stage1_total"] for w in whisker_series] if whisker_series else [],
        stage1_color,
    )
    current_pos += 1

    # Plot second transition: stage1 -> stage2 (regional changes)
    for i in range(n_regions):
        change = merged2.iloc[i]['change']
        region = merged2.iloc[i]['region']

        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases

        bottom = cumulative2[i] if change > 0 else cumulative2[i+1]
        height = abs(change)

        ax.bar(current_pos * bar_spacing, height, bottom=bottom, color=color, width=0.5,
               edgecolor='black', linewidth=1)

        # Add value label
        y_pos = cumulative2[i+1]
        if change > 0:
            va = 'bottom'
            label_y = y_pos + label_offset
        else:
            va = 'top'
            label_y = y_pos - label_offset

        ax.text(current_pos * bar_spacing, label_y, f'{change:+.{decimal_places}f}',
                ha='center', va=va, fontweight='bold', fontsize=8,
                color='white' if abs(change) > 10 else 'black')
        _overlay_sensitivity(
            current_pos * bar_spacing, y_pos,
            [cumulative2[i] + w["changes2"].get(region, np.nan) for w in whisker_series] if whisker_series else [],
            color,
        )
        current_pos += 1

    # Plot stage2 total bar
    ax.bar(current_pos * bar_spacing, stage2_total, color=stage2_color, width=0.5,
           edgecolor='black', linewidth=1, label=f'{stage2_label} Total')
    ax.text(current_pos * bar_spacing, stage2_total, f'{stage2_total:,.{decimal_places}f}',
            ha='center', va='bottom', fontweight='bold', fontsize=8)
    _overlay_sensitivity(
        current_pos * bar_spacing, stage2_total,
        [w["stage2_total"] for w in whisker_series] if whisker_series else [],
        stage2_color,
    )
    current_pos += 1

    # Plot third transition: stage2 -> final (regional changes)
    for i in range(n_regions):
        change = merged3.iloc[i]['change']
        region = merged3.iloc[i]['region']

        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases

        bottom = cumulative3[i] if change > 0 else cumulative3[i+1]
        height = abs(change)

        ax.bar(current_pos * bar_spacing, height, bottom=bottom, color=color, width=0.5,
               edgecolor='black', linewidth=1)

        # Add value label
        y_pos = cumulative3[i+1]
        if change > 0:
            va = 'bottom'
            label_y = y_pos + label_offset
        else:
            va = 'top'
            label_y = y_pos - label_offset

        ax.text(current_pos * bar_spacing, label_y, f'{change:+.{decimal_places}f}',
                ha='center', va=va, fontweight='bold', fontsize=8,
                color='white' if abs(change) > 10 else 'black')
        _overlay_sensitivity(
            current_pos * bar_spacing, y_pos,
            [cumulative3[i] + w["changes3"].get(region, np.nan) for w in whisker_series] if whisker_series else [],
            color,
        )
        current_pos += 1

    # Plot final total bar
    ax.bar(current_pos * bar_spacing, final_total, color=final_color, width=0.5,
           edgecolor='black', linewidth=1, label=f'{final_label} Total')
    ax.text(current_pos * bar_spacing, final_total, f'{final_total:,.{decimal_places}f}',
            ha='center', va='bottom', fontweight='bold', fontsize=8)
    _overlay_sensitivity(
        current_pos * bar_spacing, final_total,
        [w["final_total"] for w in whisker_series] if whisker_series else [],
        final_color,
    )

    # Customize the plot
    # Build labels: baseline, [regions part 1], stage1 total, [regions part 2], stage2 total, [regions part 3], final total
    region_labels = [_scenario_display_name(baseline_label)] + [r for r in regions_order] + \
                   [_scenario_display_name(stage1_label)] + [r for r in regions_order] + \
                   [_scenario_display_name(stage2_label)] + [r for r in regions_order] + \
                   [_scenario_display_name(final_label)]

    # We have: 1 baseline + n_regions + 1 stage1 total + n_regions + 1 stage2 total + n_regions + 1 final = 1 + n*3 + 3 = 3n + 4 bars
    ax.set_xticks([k * bar_spacing for k in range(current_pos + 1)])
    ax.set_xticklabels(region_labels, rotation=45, ha='right', fontsize=12)
    _bold_total_ticks(ax, {0, n_regions + 1, 2 * n_regions + 2, 3 * n_regions + 3})
    ax.tick_params(axis='y', labelsize=10)
    
    ax.set_ylabel('CO2 Emissions (MtCO2)', fontsize=12, fontweight='bold')
    title_pad = 20 + (25 if whisker_series else 0)
    ax.set_title(_with_policy(f'CO2 Emissions Waterfall: {baseline_label} → {stage1_label} → {stage2_label} → {final_label}'),
                 fontsize=14, fontweight='bold', pad=title_pad)

    # Add horizontal line at baseline for reference
    ax.axhline(baseline_total, color='gray', linestyle='--', alpha=0.5, linewidth=1)

    # Add grid
    ax.grid(axis='y', linestyle='--', alpha=0.3)

    if whisker_series:
        sensitivity_caption = (
            f"violin: distribution across {len(whisker_series)} sensitivity runs ({whisker_note})"
            if whisker_style == "violin" else
            f"black whiskers: min–max across {len(whisker_series)} sensitivity runs ({whisker_note})"
        )
        ax.text(
            0.5, 1.06, sensitivity_caption,
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9, style="italic", color="#333333",
        )

    # Adjust layout (standalone figures only -- embedded axes leave layout to the caller)
    if standalone:
        plt.tight_layout()

        # Save if output path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"  Saved three-stage waterfall diagram: {output_path}")

    return fig


def _normalize_stage_data(baseline_data, stage1_data, stage2_data, final_data):
    """Rescale one run's 4 stage DataFrames so its own baseline total = 100."""
    scale_factor = 100.0 / float(baseline_data['co2_emissions'].sum())
    out = []
    for data in (baseline_data, stage1_data, stage2_data, final_data):
        data_norm = data.copy()
        data_norm['co2_emissions'] = data_norm['co2_emissions'] * scale_factor
        out.append(data_norm)
    return tuple(out)


def create_normalized_three_stage_waterfall_diagram(baseline_data, stage1_data, stage2_data, final_data,
                                                       baseline_label, stage1_label, stage2_label, final_label,
                                                       output_path=None, regions_order=None,
                                                       ax: plt.Axes | None = None,
                                                       whisker_runs: list[tuple] | None = None,
                                                       whisker_style: str = "minmax",
                                                       whisker_note: str = "calib-year + elasticity-profile sweeps"):
    """Create a normalized three-stage waterfall diagram with three transitions.

    All values are normalized so baseline total = 100.

    Parameters
    ----------
    baseline_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for baseline scenario
    stage1_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for first intermediate scenario
    stage2_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for second intermediate scenario
    final_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for final scenario
    baseline_label : str
        Label for baseline scenario
    stage1_label : str
        Label for first intermediate scenario
    stage2_label : str
        Label for second intermediate scenario
    final_label : str
        Label for final scenario
    output_path : Path or None
        Where to save the figure. Ignored when `ax` is provided.
    regions_order : list or None
        Order of regions to display. If None, uses EU first then alphabetical.
    ax : matplotlib.axes.Axes or None
        If provided, draw into this existing Axes instead of creating a new
        standalone figure. See create_three_stage_waterfall_diagram.
    whisker_runs : list of (baseline_data, stage1_data, stage2_data, final_data) tuples, or None
        Same as create_three_stage_waterfall_diagram, but each run is
        normalized to its *own* baseline total = 100 before being overlaid,
        matching how this run's own data is normalized.
    whisker_style : str
        "minmax" (default) or "violin". See create_three_stage_waterfall_diagram.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure
    """
    baseline_data_norm, stage1_data_norm, stage2_data_norm, final_data_norm = _normalize_stage_data(
        baseline_data, stage1_data, stage2_data, final_data
    )
    whisker_runs_norm = (
        [_normalize_stage_data(*run) for run in whisker_runs] if whisker_runs else None
    )

    # Use smaller y-axis padding, more decimal places, and closer labels for normalized version
    fig = create_three_stage_waterfall_diagram(
        baseline_data_norm, stage1_data_norm, stage2_data_norm, final_data_norm,
        baseline_label, stage1_label, stage2_label, final_label,
        output_path=None, regions_order=regions_order, y_padding=(3, 2), decimal_places=2,
        is_normalized=True, label_offset=0.1, ax=ax, whisker_runs=whisker_runs_norm, whisker_style=whisker_style,
        whisker_note=whisker_note,
    )

    # Update the title to indicate normalization
    plot_ax = ax if ax is not None else fig.axes[0]
    title_pad = 20 + (25 if whisker_runs_norm else 0)
    plot_ax.set_title(_with_policy(f'CO2 Emissions Waterfall [Normalized]: {baseline_label} → {stage1_label} → {stage2_label} → {final_label}'),
                       fontsize=14, fontweight='bold', pad=title_pad)
    plot_ax.set_ylabel('CO2 Emissions (% relative to baseline)', fontsize=12, fontweight='bold')

    # Save again with updated title (standalone only -- embedded axes leave saving to the caller)
    if ax is None and output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved normalized three-stage waterfall diagram: {output_path}")

    return fig


def create_normalized_combined_waterfall_diagram(baseline_data, mid_data, final_data,
                                                  baseline_label, mid_label, final_label,
                                                  output_path, regions_order=None):
    """Create a normalized combined waterfall diagram with an intermediate total.
    
    Shows: Baseline (100) → [baseline→mid regional changes] → Mid Total (% of baseline) → 
           [mid→final regional changes] → Final Total (% of baseline)
    
    All values are normalized so baseline total = 100.

    Parameters
    ----------
    baseline_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for baseline scenario
    mid_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for intermediate scenario
    final_data : pd.DataFrame
        DataFrame with columns: region, co2_emissions for final scenario
    baseline_label : str
        Label for baseline scenario (e.g., 'NO_CO2PRICE')
    mid_label : str
        Label for intermediate scenario (e.g., 'DOMESTIC')
    final_label : str
        Label for final scenario (e.g., 'CBAM')
    output_path : Path
        Where to save the figure
    regions_order : list or None
        Order of regions to display. If None, uses EU first then alphabetical.
        
    Returns
    -------
    matplotlib.figure.Figure
        The generated figure
    """
    # Calculate baseline total for normalization
    baseline_total_abs = float(baseline_data['co2_emissions'].sum())
    scale_factor = 100.0 / baseline_total_abs
    
    # Normalize all data
    baseline_data_norm = baseline_data.copy()
    baseline_data_norm['co2_emissions'] = baseline_data_norm['co2_emissions'] * scale_factor
    
    mid_data_norm = mid_data.copy()
    mid_data_norm['co2_emissions'] = mid_data_norm['co2_emissions'] * scale_factor
    
    final_data_norm = final_data.copy()
    final_data_norm['co2_emissions'] = final_data_norm['co2_emissions'] * scale_factor
    
    # Calculate changes from baseline to mid
    merged1 = pd.merge(baseline_data_norm, mid_data_norm, on='region', suffixes=('_baseline', '_mid'))
    merged1['change'] = merged1['co2_emissions_mid'] - merged1['co2_emissions_baseline']
    
    # Calculate changes from mid to final
    merged2 = pd.merge(mid_data_norm, final_data_norm, on='region', suffixes=('_mid', '_final'))
    merged2['change'] = merged2['co2_emissions_final'] - merged2['co2_emissions_mid']
    
    # Get totals (after normalization)
    baseline_total = 100.0  # Should be exactly 100
    mid_total = float(merged1['co2_emissions_mid'].sum())
    final_total = float(merged2['co2_emissions_final'].sum())
    
    # Determine region order: EU first, then alphabetically
    if regions_order is None:
        all_regions = sorted(merged1['region'].unique())
        if 'EUR' in all_regions:
            all_regions.remove('EUR')
            regions_order = ['EUR'] + all_regions
        else:
            regions_order = all_regions
    
    # Filter and order by regions_order
    merged1 = merged1[merged1['region'].isin(regions_order)].copy()
    merged1['region_order'] = merged1['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged1 = merged1.sort_values('region_order').reset_index(drop=True)
    
    merged2 = merged2[merged2['region'].isin(regions_order)].copy()
    merged2['region_order'] = merged2['region'].apply(lambda x: regions_order.index(x) if x in regions_order else len(regions_order))
    merged2 = merged2.sort_values('region_order').reset_index(drop=True)
    
    # Set up the figure
    n_regions = len(regions_order)
    # Halves the gap between bars vs spacing=1 (spacing = width + (1-width)/2), keeping
    # bar width itself unchanged; figsize is scaled the same way so bars still render at
    # their original physical width instead of matplotlib's autoscale stretching them.
    bar_spacing = 0.8
    fig, ax = plt.subplots(figsize=(16 * bar_spacing, 8))

    # Calculate cumulative values
    # Part 1: baseline -> mid
    cumulative1 = [baseline_total]
    for i in range(n_regions):
        cumulative1.append(cumulative1[-1] + merged1.iloc[i]['change'])

    # Part 2: mid -> final (starts from mid_total)
    cumulative2 = [mid_total]
    for i in range(n_regions):
        cumulative2.append(cumulative2[-1] + merged2.iloc[i]['change'])

    # Combine all cumulative values for y-axis limits
    all_cumulative = cumulative1 + cumulative2
    y_min = min(all_cumulative) - 1
    y_max = max(all_cumulative) + 1
    ax.set_ylim(y_min, y_max)

    # Position tracking (current_pos stays a plain integer counter; bar_spacing is
    # only applied at each point of use so the final tick count below stays exact)
    current_pos = 0

    # Plot baseline bar (always 100)
    baseline_color = '#4a90d9'
    ax.bar(current_pos * bar_spacing, baseline_total, color=baseline_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{baseline_label} Total')
    ax.text(current_pos * bar_spacing, baseline_total, f'{baseline_total:.2f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)
    current_pos += 1

    # Plot first set of regional changes (baseline -> mid)
    for i in range(n_regions):
        change = merged1.iloc[i]['change']
        region = merged1.iloc[i]['region']

        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases

        bottom = cumulative1[i] if change > 0 else cumulative1[i+1]
        height = abs(change)

        ax.bar(current_pos * bar_spacing, height, bottom=bottom, color=color, width=0.6,
               edgecolor='black', linewidth=1,
               label=f'{region}: {change:+.2f}')

        # Add value label
        y_pos = cumulative1[i+1]
        if change > 0:
            va = 'bottom'
            label_y = y_pos + 0.2
        else:
            va = 'top'
            label_y = y_pos - 0.2

        ax.text(current_pos * bar_spacing, label_y, f'{change:+.2f}',
                ha='center', va=va, fontweight='bold', fontsize=9,
                color='white' if abs(change) > 10 else 'black')
        current_pos += 1

    # Plot mid total bar
    mid_color = '#d9924a'
    ax.bar(current_pos * bar_spacing, mid_total, color=mid_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{mid_label} Total')
    ax.text(current_pos * bar_spacing, mid_total, f'{mid_total:.2f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)
    current_pos += 1

    # Plot second set of regional changes (mid -> final)
    for i in range(n_regions):
        change = merged2.iloc[i]['change']
        region = merged2.iloc[i]['region']

        if change < 0:
            color = '#4ad94a'  # Green for decreases
        else:
            color = '#d94a4a'  # Red for increases

        bottom = cumulative2[i] if change > 0 else cumulative2[i+1]
        height = abs(change)

        ax.bar(current_pos * bar_spacing, height, bottom=bottom, color=color, width=0.6,
               edgecolor='black', linewidth=1,
               label=f'{region}: {change:+.2f}')

        # Add value label
        y_pos = cumulative2[i+1]
        if change > 0:
            va = 'bottom'
            label_y = y_pos + 0.2
        else:
            va = 'top'
            label_y = y_pos - 0.2

        ax.text(current_pos * bar_spacing, label_y, f'{change:+.2f}',
                ha='center', va=va, fontweight='bold', fontsize=9,
                color='white' if abs(change) > 10 else 'black')
        current_pos += 1

    # Plot final total bar
    final_color = '#8a4ad9'
    ax.bar(current_pos * bar_spacing, final_total, color=final_color, width=0.6,
           edgecolor='black', linewidth=1, label=f'{final_label} Total')
    ax.text(current_pos * bar_spacing, final_total, f'{final_total:.2f}',
            ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Customize the plot
    # Build labels: baseline, [regions part 1], mid total, [regions part 2], final total
    region_labels = [_scenario_display_name(baseline_label)] + [r for r in regions_order] + [_scenario_display_name(mid_label)] + [r for r in regions_order] + [_scenario_display_name(final_label)]
    ax.set_xticks([k * bar_spacing for k in range(current_pos + 1)])
    ax.set_xticklabels(region_labels, rotation=45, ha='right', fontsize=16)
    _bold_total_ticks(ax, {0, n_regions + 1, 2 * n_regions + 2})
    ax.tick_params(axis='y', labelsize=10)

    ax.set_ylabel('CO2 Emissions (% relative to baseline)', fontsize=12, fontweight='bold')
    ax.set_title(_with_policy(f'CO2 Emissions Waterfall [Normalized]: {baseline_label} → {mid_label} → {final_label}'),
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add horizontal line at baseline for reference
    ax.axhline(baseline_total, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    # Add grid
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save and return
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved normalized combined waterfall diagram: {output_path}")
    
    return fig


def find_default_input_path():
    """Find a default input for --mode single: a region_diagnostics.csv from an
    older run, or (current runs no longer write that CSV — see run_future_scenarios.py)
    the most recently modified future_results_cache_*.pkl.

    Returns
    -------
    Path or None
        Path to a region_diagnostics.csv or future_results_cache_*.pkl, or None if
        neither is found. Callers dispatch on the suffix (see main()).
    """
    # Common patterns based on the model structure
    base_dir = Path(__file__).resolve().parents[1]  # Repository root

    # Prefer a legacy CSV if one is still lying around from an older run.
    possible_paths = [
        base_dir / "outputs" / "cet" / "future" / "green_grey" / "region_diagnostics.csv",
        base_dir / "outputs" / "no_cet" / "future" / "green_grey" / "region_diagnostics.csv",
        base_dir / "outputs" / "cet" / "future" / "green_grey" / "cache" / "region_diagnostics.csv",
        base_dir / "outputs" / "no_cet" / "future" / "green_grey" / "cache" / "region_diagnostics.csv",
    ]
    for path in possible_paths:
        if path.exists():
            return path
    for pattern in base_dir.rglob("region_diagnostics.csv"):
        return pattern

    # No CSV anywhere: fall back to the newest pkl cache from any bundle/variant.
    # future_results_cache_*.pkl filenames no longer carry that prefix (dropped to
    # help keep paths under Windows' 260-char MAX_PATH -- see run_future_scenarios.py's
    # _get_human_cache_key), so scope by directory instead: every bundle writes its
    # cache pkls directly into a folder literally named "cache", which only the
    # climate-club bundle also uses for a differently-shaped pickle (still prefixed
    # "climate_club_cache_", so it's excluded explicitly here).
    candidates = []
    for p in base_dir.rglob("*.pkl"):
        if p.parent.name != "cache" or p.name.startswith("climate_club_cache_"):
            continue
        try:
            candidates.append((p.stat().st_mtime, p))
        except OSError:
            # A pre-existing cache whose full path exceeds Windows' 260-char MAX_PATH --
            # skip it rather than crash the whole lookup.
            continue
    if candidates:
        candidates.sort(key=lambda t: t[0], reverse=True)
        return candidates[0][1]

    return None


def main():
    parser = argparse.ArgumentParser(
        description='Generate CO2 emissions waterfall diagrams from a future_results_cache_*.pkl '
                     '(or a legacy region_diagnostics.csv)'
    )
    parser.add_argument(
        '--mode',
        choices=['single', 'sensitivity'],
        default='single',
        help="'single' (default): the original per-input PNG outputs, via --input/--year/--output-dir. "
             "'sensitivity': the CO2-waterfall sensitivity PDF report (--output-pdf and the "
             "calib-year/elasticity-profile flags below)."
    )
    parser.add_argument(
        '--input', '-i',
        type=str,
        default=None,
        help='[single mode] Path to a region_diagnostics.csv (legacy runs) or a '
             'future_results_cache_*.pkl (current runs; auto-detected by .pkl suffix)'
    )
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help='[single mode] Directory to save output figures (default: <bundle>/carbon_shuffling/, next to the cache/ folder)'
    )
    parser.add_argument(
        '--year', '-y',
        type=int,
        default=None,
        help='[single mode] Specific year to plot (default: uses first available year). '
             '[sensitivity mode] Projection year to compare (default: 2035).'
    )

    # --- sensitivity mode only ---
    parser.add_argument('--cache-dir', default=None,
                         help='[sensitivity mode] Directory containing future_results_cache_*.pkl files '
                              '(default: derived from --run-model, e.g. '
                              'outputs/output_no_cet/future/green_grey/cache).')
    parser.add_argument('--output-pdf', default=None,
                         help='[sensitivity mode] Output PDF path (default: <cache-dir>/../carbon_shuffling/CarbonWaterfallSensitivityReport_<year>.pdf).')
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
                         help='[sensitivity mode] Default True: the CBAM+ExportSubsidy final stage only exists '
                              'in caches generated with --export-subsidy.')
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
        output_pdf = Path(args.output_pdf) if args.output_pdf else default_report_pdf(cache_dir, OUTPUT_SUBDIR, "CarbonWaterfallSensitivityReport", year)
        generate_carbon_waterfall_sensitivity_report(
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

    # Find input file: a region_diagnostics.csv (legacy runs) or a
    # future_results_cache_*.pkl (current runs no longer write the CSV).
    input_path = args.input
    if input_path is None:
        default_path = find_default_input_path()
        if default_path is not None:
            input_path = str(default_path)
            print(f"Using default input: {input_path}")
        else:
            print("ERROR: Could not find a region_diagnostics.csv or future_results_cache_*.pkl")
            print("Please specify with --input, or run run_future_scenarios.py --model first.")
            sys.exit(1)

    input_path = Path(input_path)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    # Determine output directory
    if args.output_dir is None:
        output_dir = default_output_dir(input_path)
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\nLoading region diagnostics data...")
    if input_path.suffix == ".pkl":
        df = build_region_diagnostics_from_cache(input_path, year=args.year)
    else:
        df = load_region_diagnostics(input_path)
    df = collapse_minor_regions(df)

    try:
        generate_all_waterfalls(df, output_dir, year=args.year)
    except ValueError as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)


def generate_all_waterfalls(df: pd.DataFrame, output_dir: Path, year: int | None = None) -> None:
    """Produce the full standard set of CO2 waterfall diagrams (all transitions,
    normalized variants, export-subsidy chains where available) from an
    already-loaded region-diagnostics-shaped DataFrame (columns: region,
    scenario, co2_emissions[, year]).

    This is the reusable core previously inlined in main(): main() calls it
    after loading region_diagnostics.csv; run/analyze_policy_sensitivity.py
    calls it after building the same DataFrame shape from a pkl cache via
    build_region_diagnostics_from_cache().
    """
    # Get available scenarios
    all_scenarios = df['scenario'].unique()
    print(f"Available scenarios: {sorted(all_scenarios)}")

    # Find scenarios with our suffixes
    suffixes = ['_NO_CO2PRICE', '_DOMESTIC_CO2PRICE', '_CBAM']
    scenario_map = {}
    for suffix in suffixes:
        matching = [s for s in all_scenarios if s.endswith(suffix)]
        if matching:
            scenario_map[suffix] = matching[0]
            print(f"  Found {suffix}: {matching[0]}")
        else:
            print(f"  WARNING: No scenario found with suffix {suffix}")

    # Find export subsidy variants
    export_suffixes = ['_DOMESTIC_CO2PRICE_EXPORTSUBSIDY100', '_CBAM_EXPORTSUBSIDY100']
    for suffix in export_suffixes:
        matching = [s for s in all_scenarios if s.endswith(suffix)]
        if matching:
            scenario_map[suffix] = matching[0]
            print(f"  Found {suffix}: {matching[0]}")
        else:
            # Try without the leading underscore or with different variations
            alt_suffixes = [
                suffix.lstrip('_'),
                suffix.replace('_EXPORTSUBSIDY100', '_EXPORTSUBSIDY'),
                suffix.lstrip('_').replace('_EXPORTSUBSIDY100', '_EXPORTSUBSIDY'),
                suffix.replace('_EXPORTSUBSIDY100', ''),
                suffix.lstrip('_').replace('_EXPORTSUBSIDY100', ''),
            ]
            for alt in alt_suffixes:
                matching = [s for s in all_scenarios if s.endswith(alt)]
                if matching:
                    scenario_map[suffix] = matching[0]
                    print(f"  Found {suffix} (alt {alt}): {matching[0]}")
                    break
            else:
                print(f"  WARNING: No scenario found with suffix {suffix} or its variants")

    if len(scenario_map) < 3:
        raise ValueError("Need at least NO_CO2PRICE and one other scenario for comparison")

    # Get available years (if year column exists)
    year_col = 'year' if 'year' in df.columns else 'Year' if 'Year' in df.columns else None

    requested_year = year
    if year_col and requested_year is None:
        available_years = sorted(df[year_col].unique())
        year = available_years[0]
        print(f"\nUsing year: {year}")
    elif year_col:
        year = requested_year
        if year not in df[year_col].unique():
            available_years = sorted(df[year_col].unique())
            print(f"\nWARNING: Year {year} not found in data, available: {available_years}")
            year = available_years[0]
    else:
        year = None
        print("\nNo year column found - using all data")

    # Extract data for each scenario
    print("\nExtracting CO2 emissions data...")
    baseline_data = extract_scenario_data(df, scenario_map['_NO_CO2PRICE'], year)
    domestic_data = extract_scenario_data(df, scenario_map['_DOMESTIC_CO2PRICE'], year)
    cbam_data = extract_scenario_data(df, scenario_map['_CBAM'], year)

    baseline_total = float(baseline_data['co2_emissions'].sum())
    domestic_total = float(domestic_data['co2_emissions'].sum())
    cbam_total = float(cbam_data['co2_emissions'].sum())

    print(f"  NO_CO2PRICE total: {baseline_total:,.1f} MtCO2")
    print(f"  DOMESTIC_CO2PRICE total: {domestic_total:,.1f} MtCO2")
    print(f"  CBAM total: {cbam_total:,.1f} MtCO2")

    # Extract export subsidy variants if available
    domestic_subsidy_data = None
    cbam_subsidy_data = None
    domestic_subsidy_total = None
    cbam_subsidy_total = None

    if '_DOMESTIC_CO2PRICE_EXPORTSUBSIDY100' in scenario_map:
        domestic_subsidy_data = extract_scenario_data(df, scenario_map['_DOMESTIC_CO2PRICE_EXPORTSUBSIDY100'], year)
        domestic_subsidy_total = float(domestic_subsidy_data['co2_emissions'].sum())
        print(f"  DOMESTIC_CO2PRICE + Export Subsidy total: {domestic_subsidy_total:,.1f} MtCO2")
    else:
        print("  WARNING: No DOMESTIC_CO2PRICE + Export Subsidy scenario found")

    if '_CBAM_EXPORTSUBSIDY100' in scenario_map:
        cbam_subsidy_data = extract_scenario_data(df, scenario_map['_CBAM_EXPORTSUBSIDY100'], year)
        cbam_subsidy_total = float(cbam_subsidy_data['co2_emissions'].sum())
        print(f"  CBAM + Export Subsidy total: {cbam_subsidy_total:,.1f} MtCO2")
    else:
        print("  WARNING: No CBAM + Export Subsidy scenario found")

    # Create waterfall diagrams
    print("\nGenerating waterfall diagrams...")

    # Diagram 1: NO_CO2PRICE -> DOMESTIC_CO2PRICE
    fig1 = create_waterfall_diagram(
        baseline_data, domestic_data,
        baseline_label='NO_CO2PRICE',
        target_label='DOMESTIC',
        output_path=output_dir / f"CO2_Waterfall_NO_CO2PRICE_to_DOMESTIC_{year}.png"
    )
    
    # Diagram 2: NO_CO2PRICE -> CBAM
    fig2 = create_waterfall_diagram(
        baseline_data, cbam_data,
        baseline_label='NO_CO2PRICE',
        target_label='CBAM',
        output_path=output_dir / f"CO2_Waterfall_NO_CO2PRICE_to_CBAM_{year}.png"
    )
    
    # Diagram 3: Combined - NO_CO2PRICE -> DOMESTIC -> CBAM
    fig3 = create_combined_waterfall_diagram(
        baseline_data, domestic_data, cbam_data,
        baseline_label='NO_CO2PRICE',
        mid_label='DOMESTIC',
        final_label='CBAM',
        output_path=output_dir / f"CO2_Waterfall_NO_CO2PRICE_to_DOMESTIC_to_CBAM_{year}.png"
    )
    
    # Generate normalized waterfall diagrams
    print("\nGenerating normalized waterfall diagrams...")
    
    # Normalized Diagram 1: NO_CO2PRICE -> DOMESTIC (baseline = 100)
    fig4 = create_normalized_waterfall_diagram(
        baseline_data, domestic_data,
        baseline_label='NO_CO2PRICE',
        target_label='DOMESTIC',
        output_path=output_dir / f"CO2_Waterfall_NORMALIZED_NO_CO2PRICE_to_DOMESTIC_{year}.png"
    )
    
    # Normalized Diagram 2: NO_CO2PRICE -> CBAM
    fig5 = create_normalized_waterfall_diagram(
        baseline_data, cbam_data,
        baseline_label='NO_CO2PRICE',
        target_label='CBAM',
        output_path=output_dir / f"CO2_Waterfall_NORMALIZED_NO_CO2PRICE_to_CBAM_{year}.png"
    )
    
    # Normalized Diagram 3: Combined - NO_CO2PRICE -> DOMESTIC -> CBAM
    fig6 = create_normalized_combined_waterfall_diagram(
        baseline_data, domestic_data, cbam_data,
        baseline_label='NO_CO2PRICE',
        mid_label='DOMESTIC',
        final_label='CBAM',
        output_path=output_dir / f"CO2_Waterfall_NORMALIZED_NO_CO2PRICE_to_DOMESTIC_to_CBAM_{year}.png"
    )
    
    # Generate export subsidy comparison diagrams
    # Only create these if we have the export subsidy data
    if domestic_subsidy_data is not None or cbam_subsidy_data is not None:
        print("\nGenerating export subsidy comparison diagrams...")
        
        # 1. Domestic with vs without subsidy (as requested: "domestic with and without subsidy")
        if domestic_subsidy_data is not None:
            print("  Creating Domestic vs Domestic+ExportSubsidy comparison...")
            fig7 = create_waterfall_diagram(
                domestic_data, domestic_subsidy_data,
                baseline_label='DOMESTIC',
                target_label='DOMESTIC+ExportSubsidy',
                output_path=output_dir / f"CO2_Waterfall_DOMESTIC_to_DOMESTIC_EXPORTSubsidy_{year}.png"
            )
            
            # Normalized version
            fig7n = create_normalized_waterfall_diagram(
                domestic_data, domestic_subsidy_data,
                baseline_label='DOMESTIC',
                target_label='DOMESTIC+ExportSubsidy',
                output_path=output_dir / f"CO2_Waterfall_NORMALIZED_DOMESTIC_to_DOMESTIC_EXPORTSubsidy_{year}.png"
            )
        
        # 2. CBAM with vs without subsidy (as requested: "CBAM with and without subsidy")
        if cbam_subsidy_data is not None:
            print("  Creating CBAM vs CBAM+ExportSubsidy comparison...")
            fig8 = create_waterfall_diagram(
                cbam_data, cbam_subsidy_data,
                baseline_label='CBAM',
                target_label='CBAM+ExportSubsidy',
                output_path=output_dir / f"CO2_Waterfall_CBAM_to_CBAM_EXPORTSubsidy_{year}.png"
            )
            
            # Normalized version
            fig8n = create_normalized_waterfall_diagram(
                cbam_data, cbam_subsidy_data,
                baseline_label='CBAM',
                target_label='CBAM+ExportSubsidy',
                output_path=output_dir / f"CO2_Waterfall_NORMALIZED_CBAM_to_CBAM_EXPORTSubsidy_{year}.png"
            )
        
        # 3. Combined chain: Baseline -> Domestic CO2 price -> CBAM -> export subsidy
        #    This is a true 4-stage waterfall with 3 transitions: Baseline -> Domestic -> CBAM -> CBAM+ExportSubsidy
        if cbam_subsidy_data is not None:
            print("  Creating three-stage chain: Baseline -> Domestic -> CBAM -> CBAM+ExportSubsidy...")
            fig9 = create_three_stage_waterfall_diagram(
                baseline_data, domestic_data, cbam_data, cbam_subsidy_data,
                baseline_label='NO_CO2PRICE',
                stage1_label='DOMESTIC',
                stage2_label='CBAM',
                final_label='CBAM+ExportSubsidy',
                output_path=output_dir / f"CO2_Waterfall_NO_CO2PRICE_to_DOMESTIC_to_CBAM_to_CBAM_EXPORTSubsidy_{year}.png"
            )
            
            # Normalized version
            fig9n = create_normalized_three_stage_waterfall_diagram(
                baseline_data, domestic_data, cbam_data, cbam_subsidy_data,
                baseline_label='NO_CO2PRICE',
                stage1_label='DOMESTIC',
                stage2_label='CBAM',
                final_label='CBAM+ExportSubsidy',
                output_path=output_dir / f"CO2_Waterfall_NORMALIZED_NO_CO2PRICE_to_DOMESTIC_to_CBAM_to_CBAM_EXPORTSubsidy_{year}.png"
            )
        
        # 4. Combined chain: Baseline -> Domestic CO2 price -> export subsidy
        #    (as requested: "as well as Baseline -> Domestic CO2 price -> export subsidy")
        #    This is implemented as Baseline -> Domestic -> Domestic+ExportSubsidy
        if domestic_subsidy_data is not None:
            print("  Creating combined chain: Baseline -> Domestic -> Domestic+ExportSubsidy...")
            fig10 = create_combined_waterfall_diagram(
                baseline_data, domestic_data, domestic_subsidy_data,
                baseline_label='NO_CO2PRICE',
                mid_label='DOMESTIC',
                final_label='DOMESTIC+ExportSubsidy',
                output_path=output_dir / f"CO2_Waterfall_NO_CO2PRICE_to_DOMESTIC_to_DOMESTIC_EXPORTSubsidy_{year}.png"
            )
            
            # Normalized version
            fig10n = create_normalized_combined_waterfall_diagram(
                baseline_data, domestic_data, domestic_subsidy_data,
                baseline_label='NO_CO2PRICE',
                mid_label='DOMESTIC',
                final_label='DOMESTIC+ExportSubsidy',
                output_path=output_dir / f"CO2_Waterfall_NORMALIZED_NO_CO2PRICE_to_DOMESTIC_to_DOMESTIC_EXPORTSubsidy_{year}.png"
            )
    
    plt.close('all')
    print("\nDone!")


# ---------------------------------------------------------------------------
# CO2 waterfall sensitivity report (PDF)
# ---------------------------------------------------------------------------

def _make_carbon_summary_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(16.0, 9.0))
    fig.text(0.5, 0.94, title, ha="center", fontsize=18, weight="bold")
    fig.text(0.06, 0.85, "\n".join(lines), family="monospace", fontsize=10, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def _load_carbon_stage_data(cache_path: Path, year: int | None):
    """Load the 4 stage DataFrames (NO_CO2PRICE, DOMESTIC, CBAM,
    CBAM+ExportSubsidy100) the three-stage waterfall needs, from one
    future_results_cache_*.pkl. Returns None if any of the 4 is missing."""
    df = build_region_diagnostics_from_cache(cache_path)
    baseline_data = extract_scenario_data(df, '_NO_CO2PRICE', year, allow_no_match=True)
    stage1_data = extract_scenario_data(df, '_DOMESTIC_CO2PRICE', year, allow_no_match=True)
    stage2_data = extract_scenario_data(df, '_CBAM', year, allow_no_match=True)
    final_data = extract_scenario_data(df, '_CBAM_EXPORTSUBSIDY100', year, allow_no_match=True)
    if any(d.empty for d in (baseline_data, stage1_data, stage2_data, final_data)):
        return None
    return baseline_data, stage1_data, stage2_data, final_data


def _render_carbon_summary_table(pdf: PdfPages, rows: list[dict]) -> None:
    """One row per run: label, calib-year, elasticity profile, sigma_dom/imp/tech,
    and the 4 stage totals plus final-vs-baseline % change.

    Paginated at SUMMARY_TABLE_ROWS_PER_PAGE rows/page -- table.scale()'s fixed
    row-height multiplier overflows a single page once there are more than a
    handful of sensitivity runs, so rows beyond the cap spill onto extra pages
    instead of being squeezed or clipped off the bottom.
    """
    columns = [
        "Run", "Sweep", "Calib-year", "Elasticity profile", "Bound", "Grey source", "sigma_dom", "sigma_imp", "sigma_tech",
        "Baseline (Mt)", "Stage1 (Mt)", "Stage2 (Mt)", "Final (Mt)", "Final vs baseline (%)",
    ]

    def row_data(r: dict) -> list[str]:
        s = r["series"]
        pct = f"{(s['final_total'] / s['baseline_total'] - 1) * 100:+.1f}" if s['baseline_total'] else "n/a"
        return [
            r["label"], r["sweep"], r["calib_year"], r["elasticity_profile"], r["carbon_price_bound"],
            r["grey_supply_source"],
            f"{r['sigma_dom']:.1f}", f"{r['sigma_imp']:.1f}", f"{r['sigma_tech']:.1f}",
            f"{s['baseline_total']:,.1f}", f"{s['stage1_total']:,.1f}", f"{s['stage2_total']:,.1f}",
            f"{s['final_total']:,.1f}", pct,
        ]

    n_pages = -(-len(rows) // SUMMARY_TABLE_ROWS_PER_PAGE)  # ceil div
    for page in range(n_pages):
        chunk = rows[page * SUMMARY_TABLE_ROWS_PER_PAGE:(page + 1) * SUMMARY_TABLE_ROWS_PER_PAGE]
        table_data = [row_data(r) for r in chunk]

        fig = plt.figure(figsize=(16.0, 9.0))
        ax = fig.add_subplot(111)
        ax.axis("off")
        table = ax.table(cellText=table_data, colLabels=columns, cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.auto_set_column_width(col=list(range(len(columns))))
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

        title = "CO2 Waterfall Sensitivity — Summary Across Runs"
        if n_pages > 1:
            title += f" (page {page + 1}/{n_pages})"
        fig.suptitle(_with_policy(title), fontsize=14, weight="bold", y=0.98)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.05)
        pdf.savefig(fig)
        plt.close(fig)


def generate_carbon_waterfall_sensitivity_report(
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
    """Build the CO2-waterfall sensitivity PDF for the 4-stage
    NO_CO2PRICE -> DOMESTIC -> CBAM -> CBAM+ExportSubsidy chain, covering both
    the absolute (Mt) and normalized (baseline=100) variants.

    Pages 2-3: reference run's own absolute/normalized charts (plain). Pages
    4-5: the same, with a violin overlay of the spread across every
    sensitivity run. Then the calib-year sweep and the elasticity-profile
    sweep, each as `rows_per_page` stacked mini-charts per page (absolute,
    then normalized). Final page: summary table of totals across every run.

    export_subsidy defaults to True (unlike the resource-shuffling sensitivity
    report) because the CBAM+ExportSubsidy final stage only exists in caches
    generated with --export-subsidy.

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
        lines = [f"Missing {len(missing)} of {len(specs)} required cache(s) for the carbon waterfall sensitivity report:"]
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

    # Load every run's 4 stage DataFrames, and compute its totals/changes.
    results: list[dict] = []
    for spec in specs:
        stage_data = _load_carbon_stage_data(spec["cache_path"], year)
        if stage_data is None:
            print(f"  WARNING: {spec['label']} cache is missing one of the 4 required scenarios -- skipping")
            continue
        elas = ms.ELASTICITY_PROFILES[spec["elasticity_profile"]]
        results.append({
            **spec,
            "stage_data": stage_data,
            "series": _three_stage_series(*stage_data),
            "sigma_dom": elas.get("sigma_dom", float("nan")),
            "sigma_imp": elas.get("sigma_imp", float("nan")),
            "sigma_tech": elas.get("sigma_tech", float("nan")),
        })

    if not results:
        raise ValueError("No cached run had all 4 required scenarios -- nothing to report.")

    reference = next(r for r in results if r["sweep"] == "reference")
    calib_sweep_results = [r for r in results if r["sweep"] == "calib-year"]
    elasticity_sweep_results = [r for r in results if r["sweep"] == "elasticity"]
    elasticity_groups = group_elasticity_sweep_by_factor(elasticity_sweep_results)
    bound_sweep_results = [r for r in results if r["sweep"] == "co2price-bound"]
    grey_source_sweep_results = [r for r in results if r["sweep"] == "grey-supply-source"]

    output_pdf = Path(output_pdf)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_pdf) as pdf:
        _make_carbon_summary_page(
            pdf, "CO2 Waterfall Sensitivity Report",
            [
                f"Year: {year}",
                f"Config: run-model={run_model}, co2price={co2price_mode}, co2price-bound={carbon_price_bound}, "
                f"alpha-green={alpha_green}, "
                f"green-grey-share-mode={green_grey_share_mode}, scenario-PkBudg={scenario_pkbudg}, "
                f"export-subsidy={export_subsidy} (pct={export_subsidy_pct}), grey-supply-source={grey_supply_source}",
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
                "",
                "Pages 2-3: reference run, absolute then normalized (plain).",
                "Pages 4-5: reference run, absolute then normalized, with sensitivity-distribution overlay "
                "across every sweep run combined.",
                "Then one sub-chapter per dimension (calib-year, sigma_dom, sigma_imp, sigma_tech, "
                "co2price-bound, grey-supply-source): its own reference+violin summary figure (scoped to just "
                f"that dimension), then individual runs, absolute then normalized ({rows_per_page} runs per page). "
                "Final page: summary table.",
            ],
        )

        waterfall_kwargs = dict(
            baseline_label='NO_CO2PRICE', stage1_label='DOMESTIC', stage2_label='CBAM', final_label='CBAM+ExportSubsidy',
        )

        # Pages 2-3: reference, plain (item 1)
        fig = create_three_stage_waterfall_diagram(*reference["stage_data"], **waterfall_kwargs)
        pdf.savefig(fig)
        plt.close(fig)

        fig = create_normalized_three_stage_waterfall_diagram(*reference["stage_data"], **waterfall_kwargs)
        pdf.savefig(fig)
        plt.close(fig)

        # Pages 4-5: reference, with sensitivity-distribution overlay (item 2)
        whisker_runs = [r["stage_data"] for r in results]
        fig = create_three_stage_waterfall_diagram(
            *reference["stage_data"], **waterfall_kwargs, whisker_runs=whisker_runs, whisker_style="violin",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = create_normalized_three_stage_waterfall_diagram(
            *reference["stage_data"], **waterfall_kwargs, whisker_runs=whisker_runs, whisker_style="violin",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Sub-chapters: one per sensitivity dimension (calib-year, then each single
        # elasticity factor on its own), each opening with its own reference+violin
        # summary figure (scoped to just that dimension's own runs, unlike pages
        # 4-5's all-combined overlay) before the rows_per_page per-run mini-charts.
        def render_sub_chapter(section_title: str, sweep_label: str, sweep_results: list[dict]) -> None:
            if not sweep_results:
                return
            _make_carbon_summary_page(
                pdf, section_title,
                [
                    f"{len(sweep_results)} runs, {rows_per_page} per page.",
                    "Summary figures below: reference chart with a violin overlay of just this sub-chapter's runs.",
                ],
            )

            sub_whisker_runs = [r["stage_data"] for r in sweep_results]
            fig = create_three_stage_waterfall_diagram(
                *reference["stage_data"], **waterfall_kwargs,
                whisker_runs=sub_whisker_runs, whisker_style="violin", whisker_note=f"{sweep_label} sweep",
            )
            pdf.savefig(fig)
            plt.close(fig)

            fig = create_normalized_three_stage_waterfall_diagram(
                *reference["stage_data"], **waterfall_kwargs,
                whisker_runs=sub_whisker_runs, whisker_style="violin", whisker_note=f"{sweep_label} sweep",
            )
            pdf.savefig(fig)
            plt.close(fig)

            for normalized in (False, True):
                builder = create_normalized_three_stage_waterfall_diagram if normalized else create_three_stage_waterfall_diagram
                variant = "normalized" if normalized else "absolute"
                _make_carbon_summary_page(
                    pdf, f"{section_title} ({variant}) -- individual runs",
                    [f"{len(sweep_results)} runs, {rows_per_page} per page."],
                )
                for start in range(0, len(sweep_results), rows_per_page):
                    chunk = sweep_results[start:start + rows_per_page]
                    fig, axes = plt.subplots(rows_per_page, 1, figsize=(24.0, 6.0 * rows_per_page))
                    axes = np.atleast_1d(axes)
                    for row_ax, run in zip(axes, chunk):
                        builder(*run["stage_data"], **waterfall_kwargs, ax=row_ax)
                        row_ax.set_title(f"{run['label']}: {row_ax.get_title()}", fontsize=11, fontweight='bold')
                    for row_ax in axes[len(chunk):]:
                        row_ax.set_visible(False)
                    fig.subplots_adjust(left=0.03, right=0.97, top=0.94, bottom=0.08, hspace=1.0)
                    pdf.savefig(fig)
                    plt.close(fig)

        render_sub_chapter("Calib-Year Sensitivity", "calib-year", calib_sweep_results)
        render_sub_chapter("sigma_dom Sensitivity", "sigma_dom", elasticity_groups["sigma_dom"])
        render_sub_chapter("sigma_imp Sensitivity", "sigma_imp", elasticity_groups["sigma_imp"])
        render_sub_chapter("sigma_tech Sensitivity", "sigma_tech", elasticity_groups["sigma_tech"])
        render_sub_chapter("CO2-Price-Bound Sensitivity", "co2price-bound", bound_sweep_results)
        render_sub_chapter("Grey-Supply-Source Sensitivity", "grey-supply-source", grey_source_sweep_results)

        _render_carbon_summary_table(pdf, results)

    print(f"  Saved: {output_pdf}")
    return output_pdf


if __name__ == '__main__':
    main()
