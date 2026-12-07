"""
run/visualize_calib_year_trade_sweep.py — Calib-year sensitivity: trade flows to a target region
====================================================================================================

Visualizes how bilateral steel trade flows into a target region (default:
Europe, "EUR") change as --calib-year varies, for an otherwise-fixed CLI
configuration. Loads pre-existing `future_results_cache_*.pkl` files saved by
`run_future_scenarios.py` — it does NOT run the model. If a required cache is
missing, the error message prints the exact command to generate it.

Designed around this CLI sweep (run once per --calib-year first):

    pixi run python run/run_future_scenarios.py --run-model green-grey \
        --alpha-green historic --projection-years 2035 \
        --green-grey-share-mode equal --co2price all --model --calib-year <calib-year>

...for calib-year in 2018..2023 and average-2018..average-2023, then:

    pixi run python run/visualize_calib_year_trade_sweep.py

Output: one PDF with, per CO2-pricing configuration and per technology
(fossil/RES), a "sweep" bar chart (calib-year on the x-axis, one bar group per
exporting partner region) of the absolute (Mt) and relative (%) change in
imports to the target region versus the baseline calib-year (default: 2022).

Reuses cache-key/carbon-config logic from run_future_scenarios.py (so paths
and scenario keys always match what that script actually wrote) and plotting
conventions (PdfPages report, LANDSCAPE_FIGSIZE, TECH_ORDER) from
src/report_tables.py.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import model_settings as ms
from run_future_scenarios import _get_human_cache_key, _get_carbon_configs
import report_tables as rt
import viz_resource_shuffling as vrs
from viz_sweep_common import build_region_colors, default_calib_year_sweep, plot_sweep_swarm


def resolve_cache_path(cache_dir: Path, calib_year: str, args: argparse.Namespace) -> Path:
    elasticities = ms.ELASTICITY_PROFILES[args.elasticity_profile]
    cache_key = _get_human_cache_key(
        args.run_model, args.co2price, args.alpha_green, args.green_grey_share_mode,
        [args.year], args.export_subsidy, args.export_subsidy_pct, args.scenario_pkbudg,
        calib_year, elasticities, args.co2price_bound,
    )
    return cache_dir / f"{cache_key}.pkl"


def load_scenarios_dfs(cache_path: Path) -> dict:
    with open(cache_path, "rb") as fh:
        data = pickle.load(fh)
    return data.get("scenarios_dfs", {})


def variant_label(suffix: str, carbon_tax_enabled: bool, cbam_enabled: bool) -> str:
    if suffix:
        return suffix.strip("_")
    if cbam_enabled:
        return "CBAM"
    if carbon_tax_enabled:
        return "DOMESTIC_CO2PRICE"
    return "NO_CO2PRICE"


def extract_partner_tech_mt(scenarios_dfs: dict, scenario_key: str, target_region: str, year: int) -> pd.Series:
    """Return a Series indexed by (partner_region, tech) -> Mt imported into target_region."""
    fdfs = scenarios_dfs.get(scenario_key)
    if fdfs is None:
        return pd.Series(dtype=float)
    qij = fdfs.get("q_ij_e", pd.DataFrame())
    if qij.empty:
        return pd.Series(dtype=float)
    data = qij[(qij["j"] == target_region) & (qij["year"] == year) & (qij["i"] != target_region)]
    if data.empty:
        return pd.Series(dtype=float)
    if "quantity_e_Mt" not in data.columns:
        data = data.copy()
        data["quantity_e_Mt"] = data["quantity_e"] / 1e6
    return data.groupby(["i", "e"])["quantity_e_Mt"].sum()


def region_series_for_tech(series: pd.Series, tech: str, regions: list[str]) -> pd.Series:
    if series.empty or tech not in series.index.get_level_values(1):
        return pd.Series(0.0, index=regions)
    return series.xs(tech, level=1).reindex(regions, fill_value=0.0)


def make_summary_page(pdf: PdfPages, args: argparse.Namespace, calib_years: list[str]):
    fig = plt.figure(figsize=rt.LANDSCAPE_FIGSIZE)
    fig.text(0.5, 0.94, "Calibration-Year Sensitivity: Trade Flows to Target Region", ha="center", fontsize=18, weight="bold")
    lines = [
        f"Target region: {args.target_region}",
        f"Projection year: {args.year}",
        f"Baseline calib-year: {args.baseline_calib_year}",
        f"Calib-year sweep ({len(calib_years)}): {', '.join(calib_years)}",
        "",
        f"run-model={args.run_model}  alpha-green={args.alpha_green}  "
        f"green-grey-share-mode={args.green_grey_share_mode}",
        f"co2price={args.co2price}  scenario-PkBudg={args.scenario_pkbudg}  "
        f"elasticity-profile={args.elasticity_profile}",
        f"export-subsidy={args.export_subsidy}  export-subsidy-pct={args.export_subsidy_pct}",
    ]
    fig.text(0.06, 0.85, "\n".join(lines), family="monospace", fontsize=10, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize how calibration year affects steel trade flows into a target region "
                     "(default: Europe) across a --calib-year sweep vs a baseline year. "
                     "Loads existing run_future_scenarios.py caches; does not run the model."
    )
    parser.add_argument("--run-model", default="green-grey", choices=sorted(vrs._BUNDLE_FOLDER_BY_RUN_MODEL.keys()),
                         help="Which bundle to read. Also selects the default --cache-dir when that flag "
                              "isn't given explicitly -- each bundle reads from its own "
                              "outputs/<variant>/future/<bundle>/cache folder.")
    parser.add_argument("--alpha-green", default="historic", choices=["historic", "homogeneous"])
    parser.add_argument("--green-grey-share-mode", default="equal",
                         choices=["equal", "shares", "single-RES", "single-fossil", "single-scrap"])
    parser.add_argument("--co2price", default="all", choices=["all", "cbam", "domestic", "none"])
    parser.add_argument("--co2price-bound", dest="co2price_bound", default=ms.CARBON_PRICE_BOUND,
                         choices=ms.CARBON_PRICE_BOUNDS,
                         help="EU ETS price trajectory (Bound) used by the caches to load: LOW, MID (default), HIGH, or MAX.")
    parser.add_argument("--scenario-PkBudg", dest="scenario_pkbudg", default="1000", choices=["650", "1000", "both"])
    parser.add_argument("--elasticity-profile", default="default", choices=sorted(ms.ELASTICITY_PROFILES.keys()))
    parser.add_argument("--export-subsidy", action="store_true", default=False)
    parser.add_argument("--export-subsidy-pct", type=float, default=1.0)
    parser.add_argument("--year", type=int, default=2035,
                         help="Projection year to compare (must match a --projection-years value used when the caches were generated).")
    parser.add_argument("--target-region", default="EUR")
    parser.add_argument("--baseline-calib-year", default=str(ms.FUTURE_BASE_CALIB_YEAR))
    parser.add_argument("--calib-year-start", type=int, default=2018)
    parser.add_argument("--calib-year-end", type=int, default=2023)
    parser.add_argument("--no-average-years", action="store_true",
                         help="Exclude average-<year> calib-years from the sweep.")
    parser.add_argument("--cache-dir", default=None,
                         help="Directory containing future_results_cache_*.pkl files "
                              "(default: outputs/output_no_cet/future/green_grey/cache).")
    parser.add_argument("--output-pdf", default=None)
    args = parser.parse_args()

    cache_dir = (
        Path(args.cache_dir) if args.cache_dir
        else ms.model_output_root(ms.MODEL_VARIANT_DEFAULT) / "future" / vrs._BUNDLE_FOLDER_BY_RUN_MODEL.get(args.run_model, "green_grey") / "cache"
    )

    calib_years = default_calib_year_sweep(args.calib_year_start, args.calib_year_end, not args.no_average_years)
    if args.baseline_calib_year not in calib_years:
        calib_years = [args.baseline_calib_year] + calib_years

    # Visualize-only: verify every required cache exists up front and fail loud
    # with the exact command to regenerate it, rather than silently skipping.
    cache_paths: dict[str, Path] = {}
    missing: list[tuple[str, Path]] = []
    for calib_year in calib_years:
        path = resolve_cache_path(cache_dir, calib_year, args)
        if path.exists():
            cache_paths[calib_year] = path
        else:
            missing.append((calib_year, path))
    if missing:
        lines = [f"Missing {len(missing)} of {len(calib_years)} required caches in {cache_dir}:"]
        for calib_year, path in missing:
            lines.append(f"  calib-year={calib_year}: expected {path.name}")
            lines.append(
                "    -> pixi run python run/run_future_scenarios.py "
                f"--run-model {args.run_model} --alpha-green {args.alpha_green} "
                f"--projection-years {args.year} --green-grey-share-mode {args.green_grey_share_mode} "
                f"--co2price {args.co2price} --co2price-bound {args.co2price_bound} --scenario-PkBudg {args.scenario_pkbudg} "
                f"--elasticity-profile {args.elasticity_profile} --model --calib-year {calib_year}"
            )
        raise FileNotFoundError("\n".join(lines))

    scenarios_by_calib_year = {cy: load_scenarios_dfs(p) for cy, p in cache_paths.items()}

    carbon_configs = _get_carbon_configs(args.co2price, args.export_subsidy, args.export_subsidy_pct)
    scenario_prefix = f"PkBudg{args.scenario_pkbudg}"

    per_variant_series: dict[str, dict[str, pd.Series]] = {}
    all_regions: set[str] = set()
    for suffix, carbon_tax_enabled, cbam_enabled, *_rest in carbon_configs:
        label = variant_label(suffix, carbon_tax_enabled, cbam_enabled)
        scenario_key = f"{scenario_prefix}{suffix}"
        series_by_calib_year = {}
        for cy, sdfs in scenarios_by_calib_year.items():
            series = extract_partner_tech_mt(sdfs, scenario_key, args.target_region, args.year)
            series_by_calib_year[cy] = series
            if not series.empty:
                all_regions.update(series.index.get_level_values(0))
        per_variant_series[label] = series_by_calib_year

    all_regions.discard(args.target_region)
    regions = sorted(all_regions)
    region_colors = build_region_colors(regions)
    sweep_order = [cy for cy in calib_years if cy != args.baseline_calib_year]

    output_pdf = Path(args.output_pdf) if args.output_pdf else (
        cache_dir.parent / f"CalibYearSweep_TradeTo{args.target_region}_{args.year}.pdf"
    )
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(output_pdf) as pdf:
        make_summary_page(pdf, args, calib_years)

        for label, series_by_calib_year in per_variant_series.items():
            baseline_by_region = {
                tech: region_series_for_tech(series_by_calib_year.get(args.baseline_calib_year, pd.Series(dtype=float)), tech, regions)
                for tech in rt.TECH_ORDER
            }

            for tech in rt.TECH_ORDER:
                base_by_region = baseline_by_region[tech]
                abs_change = pd.DataFrame(index=regions, columns=sweep_order, dtype=float)
                rel_change = pd.DataFrame(index=regions, columns=sweep_order, dtype=float)
                for cy in sweep_order:
                    by_region = region_series_for_tech(series_by_calib_year.get(cy, pd.Series(dtype=float)), tech, regions)
                    abs_change[cy] = by_region - base_by_region
                    rel_change[cy] = np.where(
                        base_by_region != 0, (by_region - base_by_region) / base_by_region * 100.0, np.nan
                    )

                plot_sweep_swarm(
                    pdf, abs_change, sweep_order, args.baseline_calib_year,
                    title=f"{label}: absolute change in {tech} imports to {args.target_region} ({args.year})",
                    ylabel="Change vs baseline (Mt)", region_colors=region_colors,
                )
                plot_sweep_swarm(
                    pdf, rel_change, sweep_order, args.baseline_calib_year,
                    title=f"{label}: relative change in {tech} imports to {args.target_region} ({args.year})",
                    ylabel="Change vs baseline (%)", region_colors=region_colors,
                )

    print(f"Saved report to {output_pdf}")


if __name__ == "__main__":
    main()
