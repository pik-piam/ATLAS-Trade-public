"""Build bilateral quantity and net-trade tables from the A_3f REMIND parquet, optionally
followed by the same tables for selected years of single-tech fossil baseline projections
using the gsct and steel_iq grey-supply-curve sources, plus a delta comparison between them.

Historic section: reads A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet,
filters to a single product category and year range, and renders one PDF with, per
year, an absolute-quantity matrix and a net-trade (export - import) matrix. Rows are
importing regions, columns are exporting regions, with a Total row/column appended.

Future sections: auto-detects, under FUTURE_SINGLE_TECH_CACHE_DIR, the most recent
future_results_cache_*.pkl produced by `run_future_scenarios.py --run-model single-fossil`
for each of the gsct (baseline, via --future-cache/--no-future) and steel_iq grey-supply
sources, and renders the same two table types for the requested projection years (default
2025, 2030, 2035) from each run's q_ij (bilateral trade, single-tech legacy model has no tech
dimension). If both are available, also renders a delta section (steel_iq minus gsct) per
year. The steel_iq cache has no CLI override -- it is always the most recently modified
steel_iq-tagged cache in the same directory, or skipped (with a warning) if none exists yet.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from config import model_settings as ms

LANDSCAPE_FIGSIZE = (16.0, 9.0)
DEFAULT_INPUT = "A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet"
FUTURE_SINGLE_TECH_CACHE_DIR = ms.OUTPUTS_DIR / "output_no_cet" / "future" / "single_tech" / "cache"
UNIT_DIVISOR = {"Mt": 1e6, "tonnes": 1.0}
TOTAL_LABEL = "Total"


def load_trade_data(input_path: Path, category: str, year_start: int, year_end: int) -> pd.DataFrame:
    df = pd.read_parquet(input_path)
    df = df[(df["category"] == category) & (df["year"].between(year_start, year_end))]
    df = df[df["exp_region"] != df["imp_region"]]
    if df.empty:
        raise ValueError(
            f"No cross-border rows found for category={category!r}, years {year_start}-{year_end} in {input_path}"
        )
    return df


def _long_path(path: Path) -> str:
    """Windows long-path-safe string for `path` (str(path) unchanged elsewhere).

    Duplicated from run_future_scenarios.py's `_long_path` (see its docstring for the
    full rationale): future_results_cache_*.pkl filenames under this repo's
    outputs/output_no_cet/future/single_tech/cache/ layout are long by design -- every
    CLI switch that affects results is encoded for provenance -- and some
    configurations cross Windows' classic 260-character MAX_PATH. stat()/open() on such
    a path fails with "WinError 3: The system cannot find the path specified" even
    though the file exists; prefixing with \\\\?\\ opts into the Win32 extended-length
    path API (up to ~32,767 chars) instead.
    """
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def _grey_supply_source_from_filename(cache_path: Path) -> str:
    """Infer grey_supply_source from its segment in the cache filename.

    Mirrors run_future_scenarios.py's current _get_human_cache_key(), which always
    includes this segment (underscores replaced with hyphens, no "grey-" label --
    position in the key identifies it) immediately before the trailing region_set
    segment -- but also recognizes the older `_grey-{source}` form (pre-dating the
    cache-key shortening) still found on caches generated before that change, so
    long-lived cache directories with a mix of both don't get silently misread as
    all-default-source. An untagged/unmatched filename means the default source was used.
    """
    stem = cache_path.stem
    for source in ms.GREY_SUPPLY_SOURCES:
        if source == ms.GREY_SUPPLY_SOURCE_DEFAULT:
            continue
        display = source.replace("_", "-")
        if f"_{display}_" in stem or f"_grey-{source}" in stem:
            return source
    return ms.GREY_SUPPLY_SOURCE_DEFAULT


def find_default_future_cache(grey_supply_source: str = ms.GREY_SUPPLY_SOURCE_DEFAULT) -> Path | None:
    """Most recently modified single-tech cache under FUTURE_SINGLE_TECH_CACHE_DIR matching
    grey_supply_source (inferred from filename), if any."""
    if not FUTURE_SINGLE_TECH_CACHE_DIR.exists():
        return None
    candidates = sorted(
        (
            p for p in FUTURE_SINGLE_TECH_CACHE_DIR.glob("*.pkl")
            if _grey_supply_source_from_filename(p) == grey_supply_source
        ),
        key=lambda p: os.stat(_long_path(p)).st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_future_trade_data(cache_path: Path, scenario: str | None, years: list[int]) -> tuple[pd.DataFrame, str, dict]:
    """Load bilateral trade rows for a single-tech run's q_ij table.

    Returns (df, scenario_key, meta) where df has columns exp_region/imp_region/q/year,
    matching the historic A_3f schema so the same matrix builders can be reused. q_ij has no
    tech ('e') column: single-tech runs use a legacy solver that only produces one aggregate
    trade flow per (i, j, year), so it is 100% the run's technology by construction.
    """
    with open(_long_path(cache_path), "rb") as fh:
        cache = pickle.load(fh)
    scenarios_dfs = cache.get("scenarios_dfs", {})
    if not scenarios_dfs:
        raise ValueError(f"No scenarios found in {cache_path}")

    if scenario is not None:
        matches = [key for key in scenarios_dfs if scenario in key]
        if not matches:
            raise ValueError(f"--future-scenario {scenario!r} matched none of {sorted(scenarios_dfs)} in {cache_path}")
        if len(matches) > 1:
            raise ValueError(f"--future-scenario {scenario!r} matched multiple scenarios {matches} in {cache_path}; be more specific")
        scenario_key = matches[0]
    elif len(scenarios_dfs) == 1:
        scenario_key = next(iter(scenarios_dfs))
    else:
        raise ValueError(f"Cache {cache_path} has multiple scenarios {sorted(scenarios_dfs)}; pass --future-scenario to pick one")

    q_ij = scenarios_dfs[scenario_key].get("q_ij", pd.DataFrame())
    if q_ij.empty:
        raise ValueError(f"Scenario {scenario_key!r} in {cache_path} has no q_ij bilateral trade data")

    df = q_ij.rename(columns={"i": "exp_region", "j": "imp_region", "quantity": "q"})
    df = df[df["year"].isin(set(years))]
    df = df[df["exp_region"] != df["imp_region"]]
    if df.empty:
        raise ValueError(f"No cross-border q_ij rows for years {years} in scenario {scenario_key!r} of {cache_path}")
    return df, scenario_key, cache.get("meta", {}) or {}


def region_universe(df: pd.DataFrame) -> list[str]:
    return sorted(set(df["exp_region"]) | set(df["imp_region"]))


def exports_matrix(df_year: pd.DataFrame, regions: list[str]) -> pd.DataFrame:
    """Square matrix[row=imp_region, col=exp_region] = quantity exported col -> row."""
    grouped = df_year.groupby(["imp_region", "exp_region"], as_index=False)["q"].sum()
    pivot = grouped.pivot(index="imp_region", columns="exp_region", values="q")
    pivot = pivot.reindex(index=regions, columns=regions).fillna(0.0)
    pivot.index.name = "import_region"
    pivot.columns.name = "export_region"
    return pivot


def with_totals(matrix: pd.DataFrame) -> pd.DataFrame:
    out = matrix.copy()
    out[TOTAL_LABEL] = out.sum(axis=1)
    out.loc[TOTAL_LABEL] = out.sum(axis=0)
    return out


def union_regions(*region_lists: list[str]) -> list[str]:
    return sorted(set().union(*region_lists))


def build_delta_table(baseline_table: pd.DataFrame, steel_iq_table: pd.DataFrame, regions: list[str]) -> pd.DataFrame:
    """Element-wise steel_iq_table - baseline_table, both reindexed to regions + Total first.

    Both inputs are expected to already be with_totals() output of the same kind (both
    quantity, or both net-trade) in the same units. Reindexing an already-totaled matrix to
    a superset of regions and zero-filling is equivalent to having built it against that
    superset from the start (by linearity of summation), so no Total-recomputation is needed.
    """
    index = regions + [TOTAL_LABEL]
    baseline_aligned = baseline_table.reindex(index=index, columns=index, fill_value=0.0)
    steel_iq_aligned = steel_iq_table.reindex(index=index, columns=index, fill_value=0.0)
    return steel_iq_aligned - baseline_aligned


def build_quantity_table(df_year: pd.DataFrame, regions: list[str], divisor: float) -> pd.DataFrame:
    matrix = exports_matrix(df_year, regions) / divisor
    return with_totals(matrix)


def build_net_trade_table(df_year: pd.DataFrame, regions: list[str], divisor: float) -> pd.DataFrame:
    """matrix[row, col] = net trade of col vs row = exports(col->row) - exports(row->col).

    Antisymmetric by construction (matrix[r, c] == -matrix[c, r]); the diagonal is 0.
    """
    exports = exports_matrix(df_year, regions).T  # exports[row=exp_region, col=imp_region]
    exports = exports.reindex(index=regions, columns=regions)
    net = (exports.T - exports) / divisor
    net.index.name = "region"
    net.columns.name = "partner_region"
    return with_totals(net)


def render_table_page(
    pdf: PdfPages,
    df: pd.DataFrame,
    title: str,
    subtitle: str | None = None,
    fontsize: int = 8,
    table_scale: tuple[float, float] = (1.0, 1.3),
):
    fig, ax = plt.subplots(figsize=LANDSCAPE_FIGSIZE)
    ax.axis("off")

    display_df = df.round(3)
    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        rowLabels=display_df.index,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(*table_scale)

    body_rows = list(display_df.index)
    body_cols = list(display_df.columns)
    for row_idx, row_label in enumerate(body_rows, start=1):
        for col_idx, col_label in enumerate(body_cols):
            cell = table[row_idx, col_idx]
            if row_label == TOTAL_LABEL or col_label == TOTAL_LABEL:
                cell.set_facecolor("#e8e8e8")
                cell.get_text().set_weight("bold")
    for col_idx in range(len(body_cols)):
        header_cell = table[0, col_idx]
        header_cell.set_facecolor("#f0f0f0")

    fig.suptitle(title, fontsize=14, weight="bold", y=0.98)
    if subtitle:
        fig.text(0.5, 0.90, subtitle, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def render_title_page(pdf: PdfPages, args: argparse.Namespace, regions: list[str]):
    fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
    fig.text(0.5, 0.85, "Bilateral Trade Tables", ha="center", fontsize=20, weight="bold")
    lines = [
        f"Source: {args.input}",
        f"Category: {args.category}",
        f"Years: {args.year_start}-{args.year_end}",
        f"Units: {args.units}",
        f"Regions ({len(regions)}): {', '.join(regions)}",
        "",
        "Domestic flows (exp_region == imp_region) are excluded from both tables and totals.",
        "Table 1 (quantities): rows = importing region, columns = exporting region, cell = quantity exported col -> row.",
        "Table 2 (net trade): rows = reference region, columns = partner region, cell = exports(col->row) - exports(row->col), i.e. net exports of the column region to the row region.",
        "Table 2 is antisymmetric (cell[r,c] == -cell[c,r]). Its Total column = each row region's overall net import balance"
        " (positive = net importer); its Total row is the mirror image (negated) of the Total column.",
    ]
    fig.text(0.08, 0.72, "\n".join(lines), fontsize=11, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def render_future_section_title(
    pdf: PdfPages,
    cache_path: Path,
    scenario_key: str,
    meta: dict,
    years: list[int],
    regions: list[str],
    units: str,
    available_years: list[int],
):
    grey_supply_source = meta.get("grey_supply_source") or ms.GREY_SUPPLY_SOURCE_DEFAULT
    fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
    fig.text(
        0.5, 0.85, f"Single-Tech Fossil Baseline: Model Projection ({grey_supply_source})",
        ha="center", fontsize=20, weight="bold",
    )
    missing_years = [y for y in years if y not in available_years]
    lines = [
        f"Source: {cache_path}",
        f"Scenario: {scenario_key}",
        f"Years requested: {years}" + (f"  (missing from cache: {missing_years})" if missing_years else ""),
        f"Units: {units}",
        f"Regions ({len(regions)}): {', '.join(regions)}",
        "",
        f"grey_supply_source={grey_supply_source}, calib_year={meta.get('calib_year')}, "
        f"scenario_pkbudg={meta.get('scenario_pkbudg')}, co2price_mode={meta.get('co2price_mode')}, "
        f"elasticity_profile={meta.get('elasticity_profile')}",
        "",
        "This is a model projection (single-tech fossil legacy solver, no CO2 price), not observed customs data —",
        "not directly comparable in magnitude to the historic A_3f tables above. q_ij has no tech dimension: the",
        "single-tech legacy solver only produces one aggregate bilateral flow per (origin, destination, year), which",
        "is 100% fossil by construction. Domestic (i == j) flows are excluded, same convention as the historic tables.",
    ]
    fig.text(0.08, 0.72, "\n".join(lines), fontsize=11, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def render_future_year_tables(
    pdf: PdfPages,
    df_year: pd.DataFrame,
    regions: list[str],
    divisor: float,
    units: str,
    year: int,
    scenario_key: str,
    section_label: str,
):
    qty_table = build_quantity_table(df_year, regions, divisor)
    render_table_page(
        pdf,
        qty_table,
        f"Single-tech fossil baseline ({section_label}): bilateral trade quantities ({year})",
        subtitle=f"Rows = importing region, columns = exporting region. Values in {units}. Scenario: {scenario_key}.",
    )

    net_table = build_net_trade_table(df_year, regions, divisor)
    render_table_page(
        pdf,
        net_table,
        f"Single-tech fossil baseline ({section_label}): net trade ({year})",
        subtitle=f"Cell = net exports of column region to row region (export - import), in {units}. Scenario: {scenario_key}.",
    )


def render_delta_section_title(
    pdf: PdfPages,
    baseline_cache_path: Path,
    steel_iq_cache_path: Path,
    baseline_meta: dict,
    steel_iq_meta: dict,
    baseline_scenario_key: str,
    steel_iq_scenario_key: str,
    years: list[int],
    regions: list[str],
    units: str,
    baseline_available_years: list[int],
    steel_iq_available_years: list[int],
    baseline_regions: list[str],
    steel_iq_regions: list[str],
):
    baseline_source = baseline_meta.get("grey_supply_source") or ms.GREY_SUPPLY_SOURCE_DEFAULT
    steel_iq_source = steel_iq_meta.get("grey_supply_source") or ms.GREY_SUPPLY_SOURCE_DEFAULT

    fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
    fig.text(0.5, 0.85, "Steel-IQ vs GSCT Baseline: Trade Delta", ha="center", fontsize=20, weight="bold")

    baseline_missing = [y for y in years if y not in baseline_available_years]
    steel_iq_missing = [y for y in years if y not in steel_iq_available_years]

    only_baseline = sorted(set(baseline_regions) - set(steel_iq_regions))
    only_steel_iq = sorted(set(steel_iq_regions) - set(baseline_regions))

    lines = [
        f"Baseline ({baseline_source}) source: {baseline_cache_path}",
        f"  Scenario: {baseline_scenario_key}"
        + (f"  (missing years: {baseline_missing})" if baseline_missing else ""),
        f"Steel-IQ ({steel_iq_source}) source: {steel_iq_cache_path}",
        f"  Scenario: {steel_iq_scenario_key}"
        + (f"  (missing years: {steel_iq_missing})" if steel_iq_missing else ""),
        "",
        f"Years: {years}. Units: {units}. Regions (union, {len(regions)}): {', '.join(regions)}.",
    ]
    if only_baseline:
        lines.append(f"Regions only in baseline cache: {', '.join(only_baseline)}")
    if only_steel_iq:
        lines.append(f"Regions only in steel_iq cache: {', '.join(only_steel_iq)}")
    lines.append("Regions present in only one run's cache are treated as zero trade in the other for this comparison.")
    lines.append("")

    if baseline_source == steel_iq_source:
        lines.append(
            f"[WARN] Both caches report grey_supply_source={baseline_source!r} — this delta may be degenerate (all zero)."
        )

    drift_keys = ["calib_year", "elasticity_profile", "co2price_mode", "scenario_pkbudg", "projection_years"]
    drifted = [k for k in drift_keys if baseline_meta.get(k) != steel_iq_meta.get(k)]
    if drifted:
        baseline_drift_values = {k: baseline_meta.get(k) for k in drifted}
        steel_iq_drift_values = {k: steel_iq_meta.get(k) for k in drifted}
        lines.append(
            "[WARN] The two runs differ in more than grey_supply_source, so this delta is not an isolated "
            f"grey-supply-source effect. Differing keys: {', '.join(drifted)} "
            f"(baseline={baseline_drift_values}, steel_iq={steel_iq_drift_values})."
        )
    lines.append("")
    lines.append("Delta = Steel-IQ minus GSCT baseline. Positive = Steel-IQ projects more trade than the baseline for")
    lines.append("that cell; negative = less.")

    fig.text(0.08, 0.72, "\n".join(lines), fontsize=11, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bilateral quantity and net-trade PDF tables from an A_3f parquet.")
    parser.add_argument("--input", default=str(ms.model_input_path(DEFAULT_INPUT)))
    parser.add_argument("--category", default="HS72_core")
    parser.add_argument("--year-start", type=int, default=2018)
    parser.add_argument("--year-end", type=int, default=2024)
    parser.add_argument("--units", choices=["Mt", "tonnes"], default="Mt")
    parser.add_argument("--output-pdf", default=None)
    parser.add_argument(
        "--future-cache",
        default=None,
        help="Path to a future_results_cache_*.pkl from `run_future_scenarios.py --run-model single-fossil`. "
             "If omitted, the most recently modified cache under "
             f"{FUTURE_SINGLE_TECH_CACHE_DIR} is used if one exists; pass --no-future to skip this section entirely.",
    )
    parser.add_argument("--no-future", action="store_true", help="Skip the single-tech fossil projection section.")
    parser.add_argument("--future-scenario", default=None, help="Substring to pick a scenario key if the cache has more than one.")
    parser.add_argument(
        "--future-years", default="2025,2030,2035",
        help="Comma-separated projection years to render from --future-cache (default: 2025,2030,2035).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_pdf = (
        Path(args.output_pdf)
        if args.output_pdf
        else ms.OUTPUTS_DIR / f"bilateral_trade_tables_{args.category}_{args.year_start}-{args.year_end}.pdf"
    )
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    df = load_trade_data(input_path, args.category, args.year_start, args.year_end)
    regions = region_universe(df)
    divisor = UNIT_DIVISOR[args.units]

    future_cache_path = Path(args.future_cache) if args.future_cache else (None if args.no_future else find_default_future_cache(ms.GREY_SUPPLY_SOURCE_DEFAULT))
    steel_iq_cache_path = find_default_future_cache("steel_iq")
    if steel_iq_cache_path is None:
        print(
            f"[WARN] no steel_iq-tagged cache found in {FUTURE_SINGLE_TECH_CACHE_DIR}; "
            "run `run_future_scenarios.py --run-model single-fossil --grey-supply-source steel_iq` to produce one. "
            "Skipping steel_iq section and delta section."
        )
    future_years = [int(y.strip()) for y in args.future_years.split(",") if y.strip()]

    baseline_future = (
        load_future_trade_data(future_cache_path, args.future_scenario, future_years)
        if future_cache_path is not None else None
    )
    steel_iq_future = (
        load_future_trade_data(steel_iq_cache_path, args.future_scenario, future_years)
        if steel_iq_cache_path is not None else None
    )

    with PdfPages(output_pdf) as pdf:
        render_title_page(pdf, args, regions)
        for year in range(args.year_start, args.year_end + 1):
            df_year = df[df["year"] == year]
            if df_year.empty:
                continue

            qty_table = build_quantity_table(df_year, regions, divisor)
            render_table_page(
                pdf,
                qty_table,
                f"{args.category} bilateral trade quantities ({year})",
                subtitle=f"Rows = importing region, columns = exporting region. Values in {args.units}.",
            )

            net_table = build_net_trade_table(df_year, regions, divisor)
            render_table_page(
                pdf,
                net_table,
                f"{args.category} net trade ({year})",
                subtitle=f"Cell = net exports of column region to row region (export - import), in {args.units}. Negative values allowed.",
            )

        for cache_path, future, section_label in (
            (future_cache_path, baseline_future, ms.GREY_SUPPLY_SOURCE_DEFAULT),
            (steel_iq_cache_path, steel_iq_future, "steel_iq"),
        ):
            if future is None:
                continue
            future_df, scenario_key, meta = future
            future_regions = region_universe(future_df)
            available_years = sorted(future_df["year"].unique())
            render_future_section_title(pdf, cache_path, scenario_key, meta, future_years, future_regions, args.units, available_years)

            for year in future_years:
                df_year = future_df[future_df["year"] == year]
                if df_year.empty:
                    print(f"[WARN] year {year} not present in {cache_path} scenario {scenario_key!r}; skipping.")
                    continue
                render_future_year_tables(pdf, df_year, future_regions, divisor, args.units, year, scenario_key, section_label)

        if baseline_future is not None and steel_iq_future is not None:
            baseline_df, baseline_scenario_key, baseline_meta = baseline_future
            steel_iq_df, steel_iq_scenario_key, steel_iq_meta = steel_iq_future
            baseline_regions = region_universe(baseline_df)
            steel_iq_regions = region_universe(steel_iq_df)
            delta_regions = union_regions(baseline_regions, steel_iq_regions)
            baseline_available_years = sorted(baseline_df["year"].unique())
            steel_iq_available_years = sorted(steel_iq_df["year"].unique())

            render_delta_section_title(
                pdf, future_cache_path, steel_iq_cache_path, baseline_meta, steel_iq_meta,
                baseline_scenario_key, steel_iq_scenario_key, future_years, delta_regions, args.units,
                baseline_available_years, steel_iq_available_years, baseline_regions, steel_iq_regions,
            )

            for year in future_years:
                base_year_df = baseline_df[baseline_df["year"] == year]
                siq_year_df = steel_iq_df[steel_iq_df["year"] == year]
                if base_year_df.empty or siq_year_df.empty:
                    print(f"[WARN] year {year} missing from baseline and/or steel_iq cache; skipping delta.")
                    continue

                base_qty = build_quantity_table(base_year_df, delta_regions, divisor)
                siq_qty = build_quantity_table(siq_year_df, delta_regions, divisor)
                delta_qty = build_delta_table(base_qty, siq_qty, delta_regions)
                render_table_page(
                    pdf,
                    delta_qty,
                    f"Steel-IQ vs GSCT baseline: trade quantity delta ({year})",
                    subtitle=(
                        f"Cell = Steel-IQ quantity minus GSCT baseline quantity (col export -> row import), in {args.units}. "
                        f"Positive = Steel-IQ higher. Baseline scenario: {baseline_scenario_key}; Steel-IQ scenario: {steel_iq_scenario_key}."
                    ),
                )

                base_net = build_net_trade_table(base_year_df, delta_regions, divisor)
                siq_net = build_net_trade_table(siq_year_df, delta_regions, divisor)
                delta_net = build_delta_table(base_net, siq_net, delta_regions)
                render_table_page(
                    pdf,
                    delta_net,
                    f"Steel-IQ vs GSCT baseline: net trade delta ({year})",
                    subtitle=(
                        f"Cell = Steel-IQ net trade (col vs row) minus GSCT baseline net trade, in {args.units}. "
                        f"Positive = Steel-IQ higher. Baseline scenario: {baseline_scenario_key}; Steel-IQ scenario: {steel_iq_scenario_key}."
                    ),
                )
        elif baseline_future is None and steel_iq_future is not None:
            print("[WARN] no gsct baseline cache available; skipping steel_iq-vs-gsct delta section.")
        elif baseline_future is not None and steel_iq_future is None:
            print("[WARN] no steel_iq cache available; skipping steel_iq-vs-gsct delta section.")

    print(f"Wrote {output_pdf}")


if __name__ == "__main__":
    main()
