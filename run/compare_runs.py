"""
run/compare_runs.py — Compare two or more saved future-scenario run caches
============================================================================

Loads `future_results_cache_*.pkl` files as saved by
`run_future_scenarios.py`'s `_save_bundle_outputs`, and renders a PDF
comparing global metrics, regional trade, and bilateral trade flows between a
baseline run (the first --cache) and each additional run. Reuses the shared
trade/metric table and PDF-page helpers in `src/report_tables.py`, applied
here across independently-invoked runs instead of within a single sweep.

Typical use: compare two runs that differ only in --calib-year and/or
--elasticity-profile (or any other CLI configuration).

How to run:
    python run/compare_runs.py --cache <run1.pkl> --cache <run2.pkl> --year 2035
    python run/compare_runs.py --cache <run1.pkl> --cache <run2.pkl> --cache <run3.pkl> \
        --label "calib=base" --label "calib=2020" --label "calib=average-2020"
"""

from __future__ import annotations

import argparse
import os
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

import report_tables as rt
from viz_projection import ALL_REGIONS_ORDER


def _long_path(path: Path) -> str:
    """Windows long-path-safe string for `path`: cache filenames can push the full path past
    the 260-character MAX_PATH (see run_future_scenarios.py's _long_path)."""
    resolved = str(Path(path).resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def load_run(cache_path: Path) -> tuple[dict, dict]:
    """Load a saved bundle cache; return (scenarios_dfs, meta)."""
    with open(_long_path(cache_path), "rb") as fh:
        data = pickle.load(fh)
    scenarios_dfs = data.get("scenarios_dfs", {})
    if not scenarios_dfs:
        raise ValueError(f"No scenarios_dfs found in {cache_path}")
    meta = data.get("meta") or {}
    if not meta:
        print(f"[WARN] {cache_path.name} has no 'meta' (pre-fix cache) — labeling from filename only.")
    return scenarios_dfs, meta


def run_label(cache_path: Path, meta: dict, override: str | None) -> str:
    if override:
        return override
    if meta.get("calib_year") is not None or meta.get("elasticity_profile") is not None:
        label = f"calib={meta.get('calib_year', '?')}, elas={meta.get('elasticity_profile', '?')}"
        if meta.get("grey_supply_source") is not None:
            label += f", grey={meta['grey_supply_source']}"
        return label
    return cache_path.stem


def dedupe_labels(labels: list[str]) -> list[str]:
    """Append #2, #3, ... to repeated labels so each run keeps its own entry."""
    seen: dict[str, int] = {}
    out = []
    for label in labels:
        seen[label] = seen.get(label, 0) + 1
        out.append(label if seen[label] == 1 else f"{label} #{seen[label]}")
    return out


def pick_common_scenario(all_scenarios_dfs: list[dict], requested: str | None) -> str:
    common = set(all_scenarios_dfs[0].keys())
    for sdfs in all_scenarios_dfs[1:]:
        common &= set(sdfs.keys())
    if not common:
        raise ValueError(
            "No scenario key is common to all loaded caches. Check that the runs used the same "
            "--co2price/--run-model/--scenario-PkBudg configuration, or pass --scenario explicitly."
        )
    if requested is not None:
        if requested not in common:
            raise ValueError(f"--scenario {requested!r} not found in all loaded caches. Common scenarios: {sorted(common)}")
        return requested
    chosen = sorted(common)[0]
    print(f"No --scenario given; using first common scenario key: {chosen!r} (common: {sorted(common)})")
    return chosen


def make_meta_summary_page(pdf: PdfPages, year: int, target_region: str, runs: list[tuple[str, Path, dict]]):
    fig = plt.figure(figsize=rt.LANDSCAPE_FIGSIZE)
    fig.text(0.5, 0.94, f"Run Comparison ({year})", ha="center", fontsize=18, weight="bold")
    lines = [f"Target region: {target_region}", ""]
    meta_keys = [
        "calib_year", "elasticity_profile", "elasticities", "co2price_mode", "alpha_green",
        "green_grey_share_mode", "scenario_pkbudg", "run_model", "grey_supply_source",
        "price_wedge", "timestamp", "git_commit",
    ]
    for label, cache_path, meta in runs:
        lines.append(f"[{label}]")
        lines.append(f"  cache: {cache_path.name}")
        for key in meta_keys:
            if key in meta:
                value = meta[key]
                if isinstance(value, dict):
                    value = ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in value.items())
                lines.append(f"  {key}: {value}")
        lines.append("")
    fig.text(0.06, 0.85, "\n".join(lines), family="monospace", fontsize=9, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def compare_pair(
    pdf: PdfPages,
    baseline_label: str,
    baseline_fdfs: dict,
    other_label: str,
    other_fdfs: dict,
    year: int,
    target_region: str,
):
    years = [year]

    # --- Global metrics ---
    base_metrics = rt.global_metrics(baseline_fdfs, years=years)
    other_metrics = rt.global_metrics(other_fdfs, years=years)
    rows = []
    for metric_name in ["supply", "demand", "gap"]:
        rows.append(
            {
                "metric": metric_name,
                baseline_label: base_metrics[metric_name],
                other_label: other_metrics[metric_name],
                "% change": rt.pct_change(other_metrics[metric_name], base_metrics[metric_name]),
            }
        )
    metrics_df = pd.DataFrame(rows).set_index("metric").round(3)
    rt.render_table_page(
        pdf, metrics_df,
        title=f"Global metrics: {baseline_label} vs {other_label}",
        subtitle=f"Year {year}",
    )

    # --- Regional trade to target_region ---
    base_trade = rt.trade_to_region_by_tech(baseline_fdfs, target_region, years=years).set_index("region")
    other_trade = rt.trade_to_region_by_tech(other_fdfs, target_region, years=years).set_index("region")
    if not base_trade.empty or not other_trade.empty:
        base_cols = base_trade[["fossil", "RES", "total_Mt"]].add_suffix(f" [{baseline_label}]")
        other_cols = other_trade[["fossil", "RES", "total_Mt"]].add_suffix(f" [{other_label}]")
        combined = base_cols.join(other_cols, how="outer").fillna(0.0)
        base_total_col = f"total_Mt [{baseline_label}]"
        other_total_col = f"total_Mt [{other_label}]"
        combined["% change (total)"] = np.where(
            combined[base_total_col] != 0,
            (combined[other_total_col] - combined[base_total_col]) / combined[base_total_col] * 100.0,
            np.nan,
        )
        rt.render_table_page(
            pdf, combined.round(3),
            title=f"Trade to {target_region} by technology ({year})",
            subtitle=f"{baseline_label} vs {other_label}",
        )
    else:
        rt.render_table_page(
            pdf, pd.DataFrame(),
            title=f"Trade to {target_region} by technology ({year})",
            subtitle="No data",
        )

    # --- Bilateral trade % change, per technology ---
    for tech in rt.TECH_ORDER:
        pct_table = rt.bilateral_trade_change_table(baseline_fdfs, other_fdfs, tech, years=years)
        if pct_table is None or pct_table.empty:
            continue
        rt.render_table_page(
            pdf, pct_table.round(1),
            title=f"Bilateral {tech} trade % change: {other_label} vs {baseline_label} ({year})",
            subtitle="rows = importer, columns = exporter",
            heatmap=True,
        )


# ---------------------------------------------------------------------------
# Chart pages: all runs in one figure, baseline (first --cache) drawn in grey
# ---------------------------------------------------------------------------

def run_colors(labels: list[str]) -> dict[str, tuple]:
    palette = plt.cm.tab10.colors
    colors = {labels[0]: (0.45, 0.45, 0.45)}
    for i, label in enumerate(labels[1:]):
        colors[label] = palette[i % len(palette)]
    return colors


def regional_series(fdfs: dict, table: str, value_col: str, year: int | None = None) -> pd.Series:
    """Region-indexed values of one table column (summed over technologies), optionally for one year."""
    df = fdfs.get(table, pd.DataFrame())
    if df.empty:
        return pd.Series(dtype=float)
    if year is not None:
        df = df[df["year"] == year]
    region_col = "region" if "region" in df.columns else "i"
    return df.groupby(region_col, observed=True)[value_col].sum()


def cross_border_flows(fdfs: dict) -> pd.DataFrame:
    """q_ij [Mt] without domestic flows (i = exporter, j = importer)."""
    qij = fdfs.get("q_ij", pd.DataFrame())
    if qij.empty:
        return pd.DataFrame(columns=["i", "j", "year", "quantity_Mt"])
    return qij[qij["i"] != qij["j"]]


def plot_region_grid(pdf: PdfPages, regions: list[str], series_fn, colors: dict, title: str,
                     ylabel: str, styles: dict[str, str]):
    """3x4 grid, one subplot per region. series_fn(region) -> {run label: {style key: year-indexed Series}}."""
    fig, axes = plt.subplots(3, 4, figsize=rt.LANDSCAPE_FIGSIZE, sharex=True)
    years = set()
    for ax, region in zip(axes.flat, regions):
        for label, lines in series_fn(region).items():
            for key, series in lines.items():
                ax.plot(series.index, series.values, linestyle=styles[key], marker="o",
                        markersize=3, color=colors[label])
                years.update(series.index)
        ax.set_title(region, fontsize=10)
        ax.grid(alpha=0.3)
    axes.flat[0].set_xticks(sorted(years))
    for ax in axes.flat[len(regions):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles = [plt.Line2D([], [], color=c, label=lab) for lab, c in colors.items()]
    if len(styles) > 1:
        handles += [plt.Line2D([], [], color="black", linestyle=ls, label=key) for key, ls in styles.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9)
    fig.suptitle(title, fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)


def plot_imports_exports(pdf: PdfPages, fdfs_by_label: dict, colors: dict):
    flows = {label: cross_border_flows(f) for label, f in fdfs_by_label.items()}

    def series_fn(region):
        return {
            label: {
                "imports": qij[qij["j"] == region].groupby("year")["quantity_Mt"].sum(),
                "exports": qij[qij["i"] == region].groupby("year")["quantity_Mt"].sum(),
            }
            for label, qij in flows.items()
        }

    plot_region_grid(pdf, ALL_REGIONS_ORDER, series_fn, colors,
                     "Imports and exports by region", "Mt", {"imports": "-", "exports": "--"})


def plot_target_imports_by_origin(pdf: PdfPages, fdfs_by_label: dict, colors: dict, target_region: str):
    flows = {label: cross_border_flows(f) for label, f in fdfs_by_label.items()}
    origins = [r for r in ALL_REGIONS_ORDER if r != target_region]

    def series_fn(origin):
        return {
            label: {"imports": qij[(qij["i"] == origin) & (qij["j"] == target_region)]
                    .groupby("year")["quantity_Mt"].sum()}
            for label, qij in flows.items()
        }

    plot_region_grid(pdf, origins, series_fn, colors,
                     f"Imports into {target_region} by exporting region", "Mt", {"imports": "-"})


def plot_global_trends(pdf: PdfPages, fdfs_by_label: dict, colors: dict):
    panels = [
        ("qsc", "production_Mt", "Global production [Mt]"),
        ("qdc", "q_tot_Mt", "Global demand [Mt]"),
        ("co2_emissions", "co2_emissions", "Global CO2 emissions"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=rt.LANDSCAPE_FIGSIZE)
    for ax, (table, col, title) in zip(axes, panels):
        for label, fdfs in fdfs_by_label.items():
            df = fdfs.get(table, pd.DataFrame())
            if df.empty:
                continue
            series = df.groupby("year")[col].sum()
            ax.plot(series.index, series.values, marker="o", color=colors[label], label=label)
        ax.set_title(title)
        ax.set_xlabel("year")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.suptitle("Global totals over time", fontsize=16, weight="bold")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_production_by_tech(pdf: PdfPages, fdfs_by_label: dict, colors: dict, year: int):
    labels = list(fdfs_by_label)
    n_runs = len(labels)
    width = 0.8 / n_runs
    x = np.arange(len(ALL_REGIONS_ORDER))
    hatches = ["", "//", ".."]
    fig, ax = plt.subplots(figsize=rt.LANDSCAPE_FIGSIZE)
    for k, label in enumerate(labels):
        df = fdfs_by_label[label].get("qsc_e", pd.DataFrame())
        if df.empty:
            continue
        df = df[df["year"] == year]
        pivot = df.pivot_table(index="region", columns="e", values="production_e_Mt",
                               aggfunc="sum", observed=True).reindex(ALL_REGIONS_ORDER).fillna(0.0)
        bottom = np.zeros(len(ALL_REGIONS_ORDER))
        for t, tech in enumerate(rt.TECH_ORDER):
            if tech not in pivot.columns:
                continue
            vals = pivot[tech].to_numpy()
            ax.bar(x + (k - (n_runs - 1) / 2) * width, vals, width, bottom=bottom,
                   color=colors[label], alpha=1.0 - 0.35 * t, hatch=hatches[t % len(hatches)],
                   edgecolor="white", label=f"{label} – {tech}")
            bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_REGIONS_ORDER)
    ax.set_ylabel("production [Mt]")
    ax.set_title(f"Production by region and technology ({year})", fontsize=16, weight="bold")
    ax.legend(fontsize=8, ncol=n_runs)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_grouped_regional_bars(pdf: PdfPages, panels: list[tuple[str, dict[str, pd.Series]]],
                               colors: dict, title: str):
    """One subplot per panel; each panel maps run label -> region-indexed series."""
    fig, axes = plt.subplots(len(panels), 1, figsize=rt.LANDSCAPE_FIGSIZE, squeeze=False)
    x = np.arange(len(ALL_REGIONS_ORDER))
    for ax, (ylabel, series_by_label) in zip(axes[:, 0], panels):
        n_runs = len(series_by_label)
        width = 0.8 / n_runs
        for k, (label, series) in enumerate(series_by_label.items()):
            vals = series.reindex(ALL_REGIONS_ORDER).to_numpy(dtype=float)
            ax.bar(x + (k - (n_runs - 1) / 2) * width, vals, width, color=colors[label], label=label)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(ALL_REGIONS_ORDER)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(title, fontsize=16, weight="bold")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_pct_change_heatmap(pdf: PdfPages, fdfs_by_label: dict, year: int):
    """Region x variable % change of each non-baseline run vs. the baseline."""
    variables = [
        ("production", "qsc", "production_Mt"),
        ("demand", "qdc", "q_tot_Mt"),
        ("imports", "qm", "q_imp_Mt"),
        ("domestic price", "pd", "price_dom"),
        ("import price", "pm", "price_imp"),
        ("CO2", "co2_emissions", "co2_emissions"),
    ]
    labels = list(fdfs_by_label)
    base = fdfs_by_label[labels[0]]
    others = labels[1:]
    fig, axes = plt.subplots(1, len(others), figsize=rt.LANDSCAPE_FIGSIZE, squeeze=False)
    tables = {}
    for other in others:
        table = pd.DataFrame(index=ALL_REGIONS_ORDER)
        for name, tab, col in variables:
            b = regional_series(base, tab, col, year).reindex(ALL_REGIONS_ORDER)
            o = regional_series(fdfs_by_label[other], tab, col, year).reindex(ALL_REGIONS_ORDER)
            table[name] = [rt.pct_change(ov, bv) for ov, bv in zip(o, b)]
        tables[other] = table
    vmax = max(np.nanmax(np.abs(t.to_numpy())) for t in tables.values())
    vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
    for ax, other in zip(axes[0], others):
        table = tables[other]
        im = ax.imshow(table.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(table.columns)))
        ax.set_xticklabels(table.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(table.index)))
        ax.set_yticklabels(table.index)
        for r in range(table.shape[0]):
            for c in range(table.shape[1]):
                v = table.iat[r, c]
                if np.isfinite(v):
                    ax.text(c, r, f"{round(v, 1) + 0.0:.1f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"{other}\nvs {labels[0]}", fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), label="% change")
    fig.suptitle(f"% change vs. baseline run ({year})", fontsize=16, weight="bold")
    pdf.savefig(fig)
    plt.close(fig)


def make_chart_pages(pdf: PdfPages, fdfs_by_label: dict, year: int, target_region: str):
    colors = run_colors(list(fdfs_by_label))
    plot_global_trends(pdf, fdfs_by_label, colors)
    plot_production_by_tech(pdf, fdfs_by_label, colors, year)
    plot_grouped_regional_bars(
        pdf,
        [
            ("domestic price", {lab: regional_series(f, "pd", "price_dom", year) for lab, f in fdfs_by_label.items()}),
            ("import price", {lab: regional_series(f, "pm", "price_imp", year) for lab, f in fdfs_by_label.items()}),
        ],
        colors, f"Prices by region ({year})",
    )
    plot_imports_exports(pdf, fdfs_by_label, colors)
    plot_target_imports_by_origin(pdf, fdfs_by_label, colors, target_region)
    plot_pct_change_heatmap(pdf, fdfs_by_label, year)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two or more saved future-scenario run caches "
                     "(e.g. different --calib-year or --elasticity-profile)."
    )
    parser.add_argument(
        "--cache", action="append", required=True,
        help="Path to a future_results_cache_*.pkl (repeatable; the first is treated as the baseline).",
    )
    parser.add_argument(
        "--label", action="append", default=None,
        help="Optional label per --cache, same order/count as --cache "
             "(default: derived from the cache's meta, or its filename).",
    )
    parser.add_argument("--scenario", default=None, help="Scenario key to compare (default: first common scenario key).")
    parser.add_argument("--year", type=int, default=rt.DEFAULT_YEAR)
    parser.add_argument("--target-region", default="EUR")
    parser.add_argument("--output-pdf", default=None)
    parser.add_argument("--no-tables", action="store_true", help="Write only the chart pages, skip the table pages.")
    args = parser.parse_args()

    cache_paths = [Path(p) for p in args.cache]
    if len(cache_paths) < 2:
        raise ValueError("Provide at least two --cache paths (the first is treated as the baseline).")
    if args.label is not None and len(args.label) != len(cache_paths):
        raise ValueError("--label must be given the same number of times as --cache, or not at all.")

    loaded = [load_run(p) for p in cache_paths]
    labels = dedupe_labels([
        run_label(cache_paths[i], loaded[i][1], args.label[i] if args.label else None)
        for i in range(len(cache_paths))
    ])

    scenario = pick_common_scenario([sdfs for sdfs, _meta in loaded], args.scenario)
    print(f"Comparing scenario '{scenario}' across {len(cache_paths)} runs: {labels}")

    runs = [(labels[i], cache_paths[i], loaded[i][1]) for i in range(len(cache_paths))]
    fdfs_by_label = {labels[i]: loaded[i][0][scenario] for i in range(len(cache_paths))}

    if args.output_pdf:
        output_pdf = Path(args.output_pdf)
    else:
        safe_labels = [label.replace(" ", "").replace(",", "-") for label in labels]
        output_pdf = cache_paths[0].parent / f"compare_{'_vs_'.join(safe_labels)}_{args.year}.pdf"
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    baseline_label = labels[0]
    baseline_fdfs = fdfs_by_label[baseline_label]

    with PdfPages(output_pdf) as pdf:
        make_meta_summary_page(pdf, args.year, args.target_region, runs)
        make_chart_pages(pdf, fdfs_by_label, args.year, args.target_region)
        for other_label in ([] if args.no_tables else labels[1:]):
            compare_pair(
                pdf, baseline_label, baseline_fdfs, other_label, fdfs_by_label[other_label],
                args.year, args.target_region,
            )

    print(f"Saved comparison report to {output_pdf}")


if __name__ == "__main__":
    main()
