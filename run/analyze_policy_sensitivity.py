"""
run/analyze_policy_sensitivity.py — Policy-sensitivity orchestrator
=======================================================================

Single entry point for:
  1. producing the full standard set of CO2 waterfall diagrams
     (src/viz_carbon_accounting.py) and/or resource-shuffling outputs
     (src/viz_resource_shuffling.py) for one base calib-year/elasticity-profile
     configuration, and
  2. optionally sweeping calib-year and/or elasticity-profile (one-factor-at-a-
     time) to see how either sensitivity affects those same two analyses.

Visualize-only: loads pre-existing future_results_cache_*.pkl files saved by
run_future_scenarios.py. Does NOT run the model — if a required cache is
missing, the error lists the exact command to generate it.

Examples
    # Just the default figures (calib-year=2022, elasticity=default), both analyses:
    pixi run python run/analyze_policy_sensitivity.py

    # Only carbon-accounting waterfalls:
    pixi run python run/analyze_policy_sensitivity.py --viz carbon

    # Calib-year sensitivity sweep (all 12 preset years):
    pixi run python run/analyze_policy_sensitivity.py --compare-calib-years all

    # Elasticity sensitivity sweep (all non-default profiles from model_settings.py):
    pixi run python run/analyze_policy_sensitivity.py --compare-elasticity-profiles all

    # Both sweeps in one run:
    pixi run python run/analyze_policy_sensitivity.py --compare-calib-years all --compare-elasticity-profiles all
"""

from __future__ import annotations

import argparse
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
from viz_sweep_common import (
    build_region_colors,
    default_calib_year_sweep,
    default_elasticity_profile_sweep,
    plot_sweep_swarm,
    resolve_cache_path as sweep_resolve_cache_path,
    run_command_hint,
)
import viz_carbon_accounting as vca
import viz_resource_shuffling as vrs

TRANSITIONS = [
    ("_NO_CO2PRICE", "_DOMESTIC_CO2PRICE"),
    ("_DOMESTIC_CO2PRICE", "_CBAM"),
    ("_NO_CO2PRICE", "_CBAM"),
]
SHUFFLING_METRICS = [
    "qsc_RES", "qsc_fossil",
    "qe_EUR_RES", "qe_EUR_fossil",
    "qd_RES", "qd_fossil",
    "qe_nonEUR_RES", "qe_nonEUR_fossil",
]


def resolve_cache_path(cache_dir: Path, calib_year: str, elasticity_profile: str, args: argparse.Namespace) -> Path:
    return sweep_resolve_cache_path(
        cache_dir, calib_year, elasticity_profile,
        run_model=args.run_model, co2price_mode=args.co2price, alpha_green=args.alpha_green,
        green_grey_share_mode=args.green_grey_share_mode, projection_years=[args.year],
        export_subsidy=args.export_subsidy, export_subsidy_pct=args.export_subsidy_pct,
        scenario_pkbudg=args.scenario_pkbudg, carbon_price_bound=args.co2price_bound,
    )


def resolve_sweep_values(raw: str | None, kind: str, args: argparse.Namespace) -> list[str] | None:
    if raw is None:
        return None
    if raw.strip().lower() == "all":
        if kind == "calib_year":
            return default_calib_year_sweep(args.calib_year_start, args.calib_year_end, True)
        return default_elasticity_profile_sweep()
    return [v.strip() for v in raw.split(",") if v.strip()]


def fail_loud_if_missing(required: dict[tuple[str, str], Path], args: argparse.Namespace) -> None:
    missing = {key: path for key, path in required.items() if not path.exists()}
    if not missing:
        return
    lines = [f"Missing {len(missing)} of {len(required)} required cache(s):"]
    for (calib_year, elasticity_profile), path in sorted(missing.items()):
        lines.append(f"  calib-year={calib_year}, elasticity-profile={elasticity_profile}: expected {path.name}")
        lines.append(
            "    -> " + run_command_hint(
                calib_year, elasticity_profile,
                run_model=args.run_model, co2price_mode=args.co2price, alpha_green=args.alpha_green,
                green_grey_share_mode=args.green_grey_share_mode, scenario_pkbudg=args.scenario_pkbudg,
                year=args.year, export_subsidy=args.export_subsidy, export_subsidy_pct=args.export_subsidy_pct,
                carbon_price_bound=args.co2price_bound,
            )
        )
    raise FileNotFoundError("\n".join(lines))


def make_summary_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(16.0, 9.0))
    fig.text(0.5, 0.94, title, ha="center", fontsize=18, weight="bold")
    fig.text(0.06, 0.85, "\n".join(lines), family="monospace", fontsize=10, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def run_waterfall_sweep(
    pdf: PdfPages,
    sweep_label: str,
    swept_values: list[str],
    reference_value: str,
    reference_cache_path: Path,
    cache_paths: dict[str, Path],
    args: argparse.Namespace,
) -> None:
    """Four pages per transition: absolute Mt, relative %, vs-reference Mt,
    vs-reference %. x-axis = swept value, one bar group per region.

    The first two chart types show each swept configuration's own transition
    magnitude in isolation (target scenario minus baseline scenario, both
    evaluated at that configuration's own calib-year/elasticity) — they
    answer "how big is this transition's impact at this configuration."
    The "vs-reference" charts additionally subtract the reference
    configuration's (2022/default) own transition magnitude, answering "how
    much does this transition's regional impact change because of the
    calib-year/elasticity choice" — the comparison this sweep is actually
    meant to show.
    """
    make_summary_page(
        pdf, f"CO2 Waterfall Sensitivity: {sweep_label}",
        [f"Swept values ({len(swept_values)}): {', '.join(swept_values)}", f"Reference: {reference_value}"],
    )

    df_by_value = {value: vca.build_region_diagnostics_from_cache(cache_paths[value]) for value in swept_values}
    reference_df = vca.build_region_diagnostics_from_cache(reference_cache_path)
    # Include the reference itself too (its own vs-reference value is trivially
    # zero, but showing it keeps the x-axis consistent with the raw-magnitude
    # charts and gives a visible "zero" anchor point).
    sweep_order_vs_ref = list(swept_values)

    for baseline_suffix, target_suffix in TRANSITIONS:
        try:
            reference_delta = vca.region_emissions_delta(reference_df, baseline_suffix, target_suffix, args.year)
        except ValueError:
            reference_delta = pd.Series(dtype=float)

        abs_by_value: dict[str, pd.Series] = {}
        rel_by_value: dict[str, pd.Series] = {}
        all_regions: set[str] = set(reference_delta.index)
        for value in swept_values:
            df = df_by_value[value]
            try:
                delta = vca.region_emissions_delta(df, baseline_suffix, target_suffix, args.year)
                baseline_totals = (
                    vca.extract_scenario_data(df, baseline_suffix, args.year)
                    .set_index("region")["co2_emissions"]
                )
            except ValueError:
                delta = pd.Series(dtype=float)
                baseline_totals = pd.Series(dtype=float)
            abs_by_value[value] = delta
            rel_by_value[value] = delta / baseline_totals.replace(0.0, np.nan) * 100.0
            all_regions.update(delta.index)

        regions = sorted(all_regions)
        region_colors = build_region_colors(regions)
        reference_delta = reference_delta.reindex(regions)

        abs_df = pd.DataFrame({v: abs_by_value[v].reindex(regions) for v in swept_values}, index=regions)
        rel_df = pd.DataFrame({v: rel_by_value[v].reindex(regions) for v in swept_values}, index=regions)
        vs_ref_abs_df = pd.DataFrame(
            {v: abs_by_value[v].reindex(regions) - reference_delta for v in sweep_order_vs_ref}, index=regions
        )
        vs_ref_rel_df = pd.DataFrame(
            {
                v: (abs_by_value[v].reindex(regions) - reference_delta)
                / reference_delta.abs().replace(0.0, np.nan) * 100.0
                for v in sweep_order_vs_ref
            },
            index=regions,
        )

        label = f"{baseline_suffix.lstrip('_')}_to_{target_suffix.lstrip('_')}"
        plot_sweep_swarm(
            pdf, abs_df, swept_values, reference_value,
            title=f"{label}: regional emissions delta ({args.year})",
            ylabel="Emissions delta (MtCO2)", region_colors=region_colors, sweep_label=sweep_label,
        )
        plot_sweep_swarm(
            pdf, rel_df, swept_values, reference_value,
            title=f"{label}: regional emissions delta, % of baseline scenario ({args.year})",
            ylabel="Emissions delta (% of baseline-scenario regional emissions)",
            region_colors=region_colors, sweep_label=sweep_label,
        )
        plot_sweep_swarm(
            pdf, vs_ref_abs_df, sweep_order_vs_ref, reference_value,
            title=f"{label}: change in transition impact vs {sweep_label}={reference_value} ({args.year})",
            ylabel=f"Change in transition delta vs {reference_value} (MtCO2)",
            region_colors=region_colors, sweep_label=sweep_label,
        )
        plot_sweep_swarm(
            pdf, vs_ref_rel_df, sweep_order_vs_ref, reference_value,
            title=f"{label}: change in transition impact vs {sweep_label}={reference_value}, % ({args.year})",
            ylabel=f"Change vs {reference_value} (% of |{reference_value} delta|)",
            region_colors=region_colors, sweep_label=sweep_label,
        )


def run_shuffling_sweep(
    pdf: PdfPages,
    sweep_label: str,
    swept_values: list[str],
    reference_value: str,
    reference_cache_path: Path,
    cache_paths: dict[str, Path],
    args: argparse.Namespace,
) -> None:
    """Four pages per metric (8 metrics): absolute Mt, % change, vs-reference
    Mt, vs-reference %. x-axis = swept value, one point per region.

    The first two chart types show each swept configuration's own DOMESTIC->
    CBAM shift in isolation (absolute Mt, and as a % change relative to that
    configuration's own DOMESTIC baseline value). The "vs-reference" charts
    additionally subtract the reference configuration's (2022/default) own
    DOMESTIC->CBAM shift — in Mt, and as a % of the reference's own shift —
    answering "how much does the resource-shuffling effect change because of
    the calib-year/elasticity choice" rather than just "how big is it."
    """
    make_summary_page(
        pdf, f"Resource-Shuffling Sensitivity (DOMESTIC->CBAM): {sweep_label}",
        [f"Swept values ({len(swept_values)}): {', '.join(swept_values)}", f"Reference: {reference_value}"],
    )

    def load_changes(cache_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        results_cache = vrs.load_pickle(cache_path)
        domestic_data = vrs.extract_scenario_data(results_cache, "DOMESTIC")
        cbam_data = vrs.extract_scenario_data(results_cache, "CBAM")
        if domestic_data is None or cbam_data is None:
            return pd.DataFrame(), pd.DataFrame()
        abs_changes = vrs.calculate_domestic_cbam_absolute_changes(domestic_data, cbam_data, years=[args.year])
        pct_changes = vrs.calculate_domestic_cbam_pct_changes(domestic_data, cbam_data, years=[args.year])
        return abs_changes, pct_changes

    reference_abs, reference_pct = load_changes(reference_cache_path)
    # Include the reference itself too (its own vs-reference value is trivially
    # zero, but showing it keeps the x-axis consistent with the raw-magnitude
    # charts and gives a visible "zero" anchor point).
    sweep_order_vs_ref = list(swept_values)

    abs_by_value: dict[str, pd.DataFrame] = {}
    pct_by_value: dict[str, pd.DataFrame] = {}
    all_regions: set[str] = set(reference_abs.index)
    for value in swept_values:
        abs_changes, pct_changes = load_changes(cache_paths[value])
        abs_by_value[value] = abs_changes
        pct_by_value[value] = pct_changes
        all_regions.update(abs_changes.index)

    regions = sorted(all_regions)
    region_colors = build_region_colors(regions)

    def metric_series(changes: pd.DataFrame, metric: str) -> pd.Series:
        if metric in changes.columns:
            return changes[metric].reindex(regions)
        return pd.Series(index=regions, dtype=float)

    for metric in SHUFFLING_METRICS:
        reference_abs_metric = metric_series(reference_abs, metric)

        abs_df = pd.DataFrame(
            {value: metric_series(abs_by_value[value], metric) for value in swept_values}, index=regions
        )
        pct_df = pd.DataFrame(
            {value: metric_series(pct_by_value[value], metric) for value in swept_values}, index=regions
        )
        vs_ref_abs_df = pd.DataFrame(
            {
                value: metric_series(abs_by_value[value], metric) - reference_abs_metric
                for value in sweep_order_vs_ref
            },
            index=regions,
        )
        vs_ref_pct_df = pd.DataFrame(
            {
                value: (metric_series(abs_by_value[value], metric) - reference_abs_metric)
                / reference_abs_metric.abs().replace(0.0, np.nan) * 100.0
                for value in sweep_order_vs_ref
            },
            index=regions,
        )

        plot_sweep_swarm(
            pdf, abs_df, swept_values, reference_value,
            title=f"{metric}: DOMESTIC→CBAM absolute change ({args.year})",
            ylabel="Change vs DOMESTIC (Mt)", region_colors=region_colors, sweep_label=sweep_label,
        )
        plot_sweep_swarm(
            pdf, pct_df, swept_values, reference_value,
            title=f"{metric}: DOMESTIC→CBAM % change ({args.year})",
            ylabel="Change vs DOMESTIC (%)", region_colors=region_colors, sweep_label=sweep_label,
        )
        plot_sweep_swarm(
            pdf, vs_ref_abs_df, sweep_order_vs_ref, reference_value,
            title=f"{metric}: change in DOMESTIC→CBAM shift vs {sweep_label}={reference_value} ({args.year})",
            ylabel=f"Change vs {reference_value} (Mt)", region_colors=region_colors, sweep_label=sweep_label,
        )
        plot_sweep_swarm(
            pdf, vs_ref_pct_df, sweep_order_vs_ref, reference_value,
            title=f"{metric}: change in DOMESTIC→CBAM shift vs {sweep_label}={reference_value}, % ({args.year})",
            ylabel=f"Change vs {reference_value} (% of |{reference_value} shift|)",
            region_colors=region_colors, sweep_label=sweep_label,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Orchestrate CO2-waterfall and resource-shuffling analysis, optionally swept "
                     "over --calib-year and/or --elasticity-profile (one-factor-at-a-time). "
                     "Visualize-only: loads existing run_future_scenarios.py caches."
    )
    parser.add_argument("--viz", choices=["carbon", "shuffling", "both"], default="both")
    parser.add_argument("--compare-calib-years", default=None,
                         help="Comma-separated calib-years to sweep, or 'all' for 2018-2023 + average-2018..2023 "
                              "(the base/reference year is always included even if omitted).")
    parser.add_argument("--compare-elasticity-profiles", default=None,
                         help="Comma-separated elasticity profiles to sweep, or 'all' for every profile "
                              "(the base/reference profile is always included even if omitted).")
    parser.add_argument("--base-calib-year", default=str(ms.FUTURE_BASE_CALIB_YEAR))
    parser.add_argument("--base-elasticity-profile", default="default", choices=sorted(ms.ELASTICITY_PROFILES.keys()))
    parser.add_argument("--calib-year-start", type=int, default=2018)
    parser.add_argument("--calib-year-end", type=int, default=2024)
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
    parser.add_argument("--export-subsidy", dest="export_subsidy", action="store_true", default=True,
                         help="Default True: shares the same cache viz_carbon_accounting.py --mode sensitivity "
                              "already requires by default (a superset that also satisfies resource-shuffling).")
    parser.add_argument("--no-export-subsidy", dest="export_subsidy", action="store_false")
    parser.add_argument("--export-subsidy-pct", type=float, default=1.0)
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cache_dir = (
        Path(args.cache_dir) if args.cache_dir
        else ms.model_output_root(ms.MODEL_VARIANT_DEFAULT) / "future" / vrs._BUNDLE_FOLDER_BY_RUN_MODEL.get(args.run_model, "green_grey") / "cache"
    )
    output_dir = (
        Path(args.output_dir) if args.output_dir
        else cache_dir.parent / "policy_sensitivity"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    sweeps_dir = output_dir / "sweeps"

    calib_sweep = resolve_sweep_values(args.compare_calib_years, "calib_year", args)
    elasticity_sweep = resolve_sweep_values(args.compare_elasticity_profiles, "elasticity_profile", args)

    # Always show the reference config itself as a bar too (it's the natural
    # "zero" anchor point on the vs-reference charts) — regardless of whether
    # it happened to fall inside the resolved sweep list already.
    if calib_sweep and args.base_calib_year not in calib_sweep:
        calib_sweep = [args.base_calib_year] + calib_sweep
    if elasticity_sweep and args.base_elasticity_profile not in elasticity_sweep:
        elasticity_sweep = [args.base_elasticity_profile] + elasticity_sweep

    # Resolve every cache path this invocation could need, and fail loud up front.
    required: dict[tuple[str, str], Path] = {
        (args.base_calib_year, args.base_elasticity_profile): resolve_cache_path(
            cache_dir, args.base_calib_year, args.base_elasticity_profile, args
        )
    }
    if calib_sweep:
        for cy in calib_sweep:
            required[(cy, args.base_elasticity_profile)] = resolve_cache_path(cache_dir, cy, args.base_elasticity_profile, args)
    if elasticity_sweep:
        for ep in elasticity_sweep:
            required[(args.base_calib_year, ep)] = resolve_cache_path(cache_dir, args.base_calib_year, ep, args)
    fail_loud_if_missing(required, args)

    base_cache = required[(args.base_calib_year, args.base_elasticity_profile)]

    # --- Base figures (always generated) ---
    print(f"\nGenerating base figures (calib-year={args.base_calib_year}, elasticity-profile={args.base_elasticity_profile})...")
    if args.viz in {"carbon", "both"}:
        df = vca.build_region_diagnostics_from_cache(base_cache)
        vca.generate_all_waterfalls(df, output_dir, year=args.year)
    if args.viz in {"shuffling", "both"}:
        vrs.generate_default_shuffling_outputs(input_path=str(base_cache), output_dir=str(output_dir), year=args.year)

    # --- Sweep figures (only if requested) ---
    if calib_sweep or elasticity_sweep:
        sweeps_dir.mkdir(parents=True, exist_ok=True)

    if calib_sweep:
        cache_paths = {cy: required[(cy, args.base_elasticity_profile)] for cy in calib_sweep}
        if args.viz in {"carbon", "both"}:
            print(f"\nGenerating calib-year waterfall sensitivity sweep ({len(calib_sweep)} values)...")
            out = sweeps_dir / f"CalibYearSweep_CO2Waterfall_{args.year}.pdf"
            with PdfPages(out) as pdf:
                run_waterfall_sweep(pdf, "calib-year", calib_sweep, args.base_calib_year, base_cache, cache_paths, args)
            print(f"  Saved {out}")
        if args.viz in {"shuffling", "both"}:
            print(f"\nGenerating calib-year resource-shuffling sensitivity sweep ({len(calib_sweep)} values)...")
            out = sweeps_dir / f"CalibYearSweep_ResourceShuffling_{args.year}.pdf"
            with PdfPages(out) as pdf:
                run_shuffling_sweep(pdf, "calib-year", calib_sweep, args.base_calib_year, base_cache, cache_paths, args)
            print(f"  Saved {out}")

    if elasticity_sweep:
        cache_paths = {ep: required[(args.base_calib_year, ep)] for ep in elasticity_sweep}
        if args.viz in {"carbon", "both"}:
            print(f"\nGenerating elasticity-profile waterfall sensitivity sweep ({len(elasticity_sweep)} values)...")
            out = sweeps_dir / f"ElasticitySweep_CO2Waterfall_{args.year}.pdf"
            with PdfPages(out) as pdf:
                run_waterfall_sweep(pdf, "elasticity-profile", elasticity_sweep, args.base_elasticity_profile, base_cache, cache_paths, args)
            print(f"  Saved {out}")
        if args.viz in {"shuffling", "both"}:
            print(f"\nGenerating elasticity-profile resource-shuffling sensitivity sweep ({len(elasticity_sweep)} values)...")
            out = sweeps_dir / f"ElasticitySweep_ResourceShuffling_{args.year}.pdf"
            with PdfPages(out) as pdf:
                run_shuffling_sweep(pdf, "elasticity-profile", elasticity_sweep, args.base_elasticity_profile, base_cache, cache_paths, args)
            print(f"  Saved {out}")

    print("\nDone.")


if __name__ == "__main__":
    main()
