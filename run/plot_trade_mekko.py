"""
plot_trade_mekko.py — Mekko-style chart of steel trade (exports / imports / volume) by good and region
=============================================================================

What this script does:
  For a future scenario and year, draws one column per traded good (grey/fossil, scrap,
  green/RES, left to right). The x axis is the good's share of global trade (0-100%), so
  column widths sum to 100%; the y axis is global trade in Mt, and every column spans it
  in full. A region's segment height is its share of that good's trade times global trade,
  so tile area (height x width) equals the region's Mt (e.g. global 500 Mt, green 20% of
  it, EUR 20% of green trade -> a 100 Mt-tall, 20%-wide tile = 20 Mt). Within a column
  regions are stacked EUR on top, then the remaining regions by descending green (RES)
  trade of the plotted flow -- the same order in every column of a scenario, re-sorted
  per scenario so rank switches between scenarios show up.

  Flows (cross-border only; within-region flows i == j are dropped):
    exports       sum over destinations j != i of q_ij_e, per exporter i
    imports       sum over origins i != j of q_ij_e, per importer j
    trade_volume  exports + imports per region (y axis doubles, proportions unchanged)

  Tiles carry their Mt value (inside, or on the tile's top border if it doesn't fit);
  tiles under 2% of the scenario's global flow total get no number. Region colors are
  flag-inspired hues, shaded dark (grey) -> mid (scrap) -> light (green); a legend table
  maps regions to colors. The good (grey/scrap/green) of each column is named in a
  strip under the x axis, in the same tech colors as run/plot_production_share_mekko.py.

  --layout regions draws the same data production-mekko style instead (cf.
  run/plot_production_share_mekko.py --orientation rows): one horizontal band per region,
  thickness = the region's total Mt, split left to right by its own grey/scrap/green
  shares. Same region order, colors, numbers and good strip, so the two layouts compare
  directly. --layout both (default) writes both; the regions files carry "_by-region".

  --all-scenarios additionally draws one combined figure with every scenario side by
  side on a shared Mt axis.

How to run:
  python run/plot_trade_mekko.py
  python run/plot_trade_mekko.py --flow exports --all-scenarios
  python run/plot_trade_mekko.py --run-model green-grey-scrap --all-scenarios
  python run/plot_trade_mekko.py --cache <path.pkl> --scenario CBAM

Inputs:
  Future cache from run_future_scenarios.py (scenarios_dfs[<scenario>].q_ij_e); default
  cache selection as in run/plot_production_share_mekko.py.

Outputs:
  <cache folder>/../trade_mekko/{exports,imports,trade_volume}/
  (e.g. outputs/output_no_cet/future/green_grey_scrap/trade_mekko/exports/)
"""

import argparse
import colorsys
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from plot_production_share_mekko import (  # noqa: E402  (sibling script in run/)
    RUN_MODELS,
    TECH_COLORS,
    TECH_ORDER,
    _long_path,
    _short_scenario,
    find_default_cache,
    resolve_scenario,
)

PINNED_REGION = "EUR"
GREEN_TECH = "RES"
FLOWS = ["exports", "imports", "trade_volume"]
FLOW_LABELS = {"exports": "Exports", "imports": "Imports", "trade_volume": "Trade volume (exports + imports)"}
GOOD_NAMES = {"fossil": "Grey (fossil)", "scrap": "Scrap (EAF)", "RES": "Green (RES)"}
GOOD_TEXT_COLORS = {"fossil": "white", "scrap": "#222222", "RES": "#222222"}
# Tiles below this fraction of the scenario's global flow total get no number.
MIN_LABEL_FRACTION = 0.02
LABEL_FONTSIZE = 7

# REMIND regions -> flag-inspired hue (degrees on the color wheel), spread 30 deg apart.
REGION_HUES = {
    "CHA": 0,    # China red
    "IND": 28,   # saffron
    "LAM": 50,   # Brazil gold
    "SSA": 80,   # pan-African olive green
    "MEA": 115,  # Arab green
    "NEU": 150,  # Nordic sea green
    "CAZ": 180,  # Australia/ocean teal
    "EUR": 210,  # EU blue
    "USA": 240,  # navy/indigo
    "REF": 270,  # purple
    "OAS": 300,  # magenta
    "JPN": 330,  # crimson
}
# Lightness per good: dark grey, mid scrap, light green (constant across regions, so the
# good is readable from brightness and the region from hue).
GOOD_LIGHTNESS = {"fossil": 0.36, "scrap": 0.56, "RES": 0.80}
REGION_SATURATION = 0.75
REMIND_REGION_HUES = dict(REGION_HUES)

# ATLAS's 27 regions: evenly spaced hues (~13 deg apart), ordered around the wheel by parent
# REMIND region so neighbours on the wheel are neighbours on the map and CHA/EUR/USA stay
# close to their REMIND hues. Every other region is desaturated so adjacent hues separate.
ATLAS_REGION_WHEEL = [
    "CHA", "IND",
    "BRA", "MEX", "CAM", "SAM", "SSM",   # LAM
    "SAF", "EAF", "WSA",                 # SSA
    "GCC", "NAC", "RME",                 # MEA
    "TUR", "NEU",                        # NEU
    "CAN", "OZE",                        # CAZ
    "EUR", "USA",
    "RUS", "UKR", "REF",                 # REF
    "IDN", "KOR", "SEA", "WAS",          # OAS
    "JPN",
]
ATLAS_REGION_HUES = {r: round(i * 360 / len(ATLAS_REGION_WHEEL)) for i, r in enumerate(ATLAS_REGION_WHEEL)}
REGION_SATURATIONS: dict[str, float] = {}


def set_region_palette(regions) -> None:
    """Switch REGION_HUES (in place, so importers see it) to the ATLAS palette when `regions`
    contains any code outside the REMIND set; back to REMIND otherwise."""
    atlas = bool(set(regions) - set(REMIND_REGION_HUES))
    REGION_HUES.clear()
    REGION_HUES.update(ATLAS_REGION_HUES if atlas else REMIND_REGION_HUES)
    REGION_SATURATIONS.clear()
    if atlas:
        REGION_SATURATIONS.update({r: (0.80 if i % 2 == 0 else 0.45) for i, r in enumerate(ATLAS_REGION_WHEEL)})


def set_region_palette_from_scenarios(scenarios_dfs: dict) -> None:
    """set_region_palette() from the model regions in a future cache's scenarios_dfs."""
    regions = set()
    for dfs in (scenarios_dfs or {}).values():
        qsc = dfs.get("qsc") if isinstance(dfs, dict) else None
        if isinstance(qsc, pd.DataFrame):
            col = "i" if "i" in qsc.columns else "region" if "region" in qsc.columns else None
            if col:
                regions |= set(qsc[col])
    set_region_palette(regions)


def region_color(region: str, tech: str) -> str:
    hue = REGION_HUES.get(region)
    lightness = GOOD_LIGHTNESS.get(tech, 0.5)
    if hue is None:
        return to_hex((lightness,) * 3)
    return to_hex(colorsys.hls_to_rgb(hue / 360, lightness, REGION_SATURATIONS.get(region, REGION_SATURATION)))


def _text_color(tech: str) -> str:
    return "white" if GOOD_LIGHTNESS.get(tech, 0.5) < 0.45 else "#222222"


def trade_by_tech(scenario_dfs: dict, year: int, flow: str) -> pd.DataFrame:
    """Region x tech cross-border trade table (Mt) for one scenario and flow."""
    q = scenario_dfs["q_ij_e"]
    q = q[(q["year"] == year) & (q["i"] != q["j"])]
    if q.empty:
        raise ValueError(f"No cross-border q_ij_e rows for year {year}")
    exp = q.pivot_table(index="i", columns="e", values="quantity_e_Mt", aggfunc="sum")
    imp = q.pivot_table(index="j", columns="e", values="quantity_e_Mt", aggfunc="sum")
    regions = sorted(set(exp.index) | set(imp.index))
    exp = exp.reindex(regions).fillna(0.0)
    imp = imp.reindex(index=regions, columns=exp.columns).fillna(0.0)
    table = {"exports": exp, "imports": imp, "trade_volume": exp + imp}[flow]
    techs = [t for t in TECH_ORDER if t in table.columns] + [t for t in table.columns if t not in TECH_ORDER]
    table = table[techs]
    table.index.name = "region"
    return table


def region_order(table: pd.DataFrame) -> list[str]:
    """EUR first, then by descending green trade (total trade breaks ties, e.g. no RES)."""
    green = table[GREEN_TECH] if GREEN_TECH in table.columns else 0.0
    ranked = table.assign(_g=green, _t=table.sum(axis=1)).sort_values(["_g", "_t"], ascending=False).index
    return ([PINNED_REGION] if PINNED_REGION in table.index else []) + [r for r in ranked if r != PINNED_REGION]


def draw_columns(ax, table: pd.DataFrame, order: list[str]) -> list[tuple]:
    """Draw one scenario's good columns; returns (x, y_top, w, h, value, tech) per tile for labelling."""
    good_totals = table.sum()
    grand_total = good_totals.sum()
    tiles = []
    x = 0.0
    for tech in table.columns:
        width = good_totals[tech] / grand_total * 100
        if width <= 0:
            continue
        # Every column spans the full global total; a region's height is its share of this
        # good's trade times that total, so height x width (share of global) = its Mt.
        scale = grand_total / good_totals[tech]
        top = grand_total
        for region in order:  # EUR at the top of the column, downward from there
            value = table.at[region, tech]
            if value <= 0:
                continue
            h = value * scale
            ax.add_patch(Rectangle((x, top - h), width, h, facecolor=region_color(region, tech),
                                   edgecolor="white", linewidth=0.8))
            tiles.append((x, top, width, h, value, tech))
            top -= h
        x += width
    ax.set_xlim(0, 100)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return tiles


def draw_region_bands(ax, table: pd.DataFrame, order: list[str]) -> list[tuple]:
    """Production-mekko layout: one horizontal band per region (thickness = its total Mt),
    split left to right by the region's own good shares. Same tile tuples as draw_columns."""
    totals = table.sum(axis=1)
    tiles = []
    top = totals.sum()
    for region in order:  # EUR at the top, downward from there
        h = totals[region]
        if h <= 0:
            continue
        x = 0.0
        for tech in table.columns:
            value = table.at[region, tech]
            if value <= 0:
                continue
            width = value / h * 100
            ax.add_patch(Rectangle((x, top - h), width, h, facecolor=region_color(region, tech),
                                   edgecolor="white", linewidth=0.8))
            tiles.append((x, top, width, h, value, tech))
            x += width
        top -= h
    ax.set_xlim(0, 100)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return tiles


LAYOUTS = {"goods": draw_columns, "regions": draw_region_bands}


def label_tiles(fig, ax, tiles: list[tuple], grand_total: float, fmt: str = "{:,.0f}") -> None:
    """Write each tile's value inside if it fits (horizontally, else rotated), else on its top border."""
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    for x, top, w, h, value, tech in tiles:
        if value < MIN_LABEL_FRACTION * grand_total:
            continue
        text = fmt.format(value)
        (x0, y0), (x1, y1) = to_px((x, top - h)), to_px((x + w, top))
        tile_w, tile_h = abs(x1 - x0), abs(y1 - y0)
        probe = ax.text(0, 0, text, fontsize=LABEL_FONTSIZE, weight="bold")
        bb = probe.get_window_extent(renderer)
        probe.remove()
        tw, th = bb.width + 2, bb.height + 1
        kwargs = dict(fontsize=LABEL_FONTSIZE, weight="bold", ha="center", va="center")
        if tw <= tile_w and th <= tile_h:
            ax.text(x + w / 2, top - h / 2, text, color=_text_color(tech), **kwargs)
        elif th <= tile_w and tw <= tile_h:
            ax.text(x + w / 2, top - h / 2, text, color=_text_color(tech), rotation=90, **kwargs)
        else:
            ax.text(x + w / 2, top, text, color="#222222", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85), **kwargs)


def draw_good_strip(ax, table: pd.DataFrame) -> None:
    """Strip under the x axis naming each column's good, its Mt and share of global trade."""
    good_totals = table.sum()
    grand_total = good_totals.sum()
    x = 0.0
    for tech, total in good_totals.items():
        width = total / grand_total * 100
        if width <= 0:
            continue
        ax.barh(0, width, left=x, height=1, color=TECH_COLORS.get(tech, "#999999"), edgecolor="white", linewidth=1.5)
        name = GOOD_NAMES.get(tech, tech).split(" ")[0]
        label = f"{name}\n{total:,.0f} Mt ({width:.0f}%)"
        # Narrow columns (typically green): write the label rotated next to the strip instead.
        if width >= 14:
            ax.text(x + width / 2, 0, label, ha="center", va="center", fontsize=7.5, weight="bold",
                    color=GOOD_TEXT_COLORS.get(tech, "white"))
        else:
            ax.text(x + width / 2, -0.6, label.replace("\n", " "), ha="right", va="top", fontsize=7,
                    rotation=35, color="#222222")
        x += width
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_region_legend(ax, regions: list[str], techs: list[str]) -> None:
    """Table: one row per region, one swatch column per good."""
    ax.set_xlim(0, len(techs) + 1)
    ax.set_ylim(len(regions) + 0.5, -1.2)
    for c, tech in enumerate(techs):
        ax.text(c + 1.5, -0.6, GOOD_NAMES.get(tech, tech).split(" ")[0], ha="center", va="center",
                fontsize=7, weight="bold", rotation=45)
    for r, region in enumerate(regions):
        ax.text(0.9, r + 0.5, region, ha="right", va="center", fontsize=8)
        for c, tech in enumerate(techs):
            ax.add_patch(Rectangle((c + 1.05, r + 0.08), 0.9, 0.84, facecolor=region_color(region, tech),
                                   edgecolor="white", linewidth=0.8))
    ax.axis("off")


def plot_scenarios(tables: dict[str, pd.DataFrame], flow: str, title: str, layout: str = "goods") -> plt.Figure:
    """Scenarios side by side on a shared Mt axis, good strip under each, region legend at right.
    layout "goods": one full-height column per good; "regions": one band per region."""
    n = len(tables)
    techs = list(next(iter(tables.values())).columns)
    y_max = max(t.values.sum() for t in tables.values())
    fig = plt.figure(figsize=(3.0 * n + 3.0, 9.5))
    gs = fig.add_gridspec(2, n + 1, height_ratios=[24, 1.3], width_ratios=[3.0] * n + [2.0],
                          hspace=0.08, wspace=0.12)
    axes, all_tiles = [], []
    for k, (key, table) in enumerate(tables.items()):
        ax = fig.add_subplot(gs[0, k], sharey=axes[0] if axes else None)
        order = region_order(table)
        all_tiles.append((ax, LAYOUTS[layout](ax, table, order), table.values.sum()))
        ax.set_ylim(0, y_max * 1.02)
        ax.set_xticks([])
        ax.set_title(f"{_short_scenario(key)}\nglobal {table.values.sum():,.0f} Mt", fontsize=9.5)
        if k == 0:
            ax.set_ylabel(f"Global {FLOW_LABELS[flow][0].lower()}{FLOW_LABELS[flow][1:]} (Mt)")
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        draw_good_strip(fig.add_subplot(gs[1, k]), table)
        axes.append(ax)
    regions = [PINNED_REGION] + sorted(r for r in REGION_HUES if r != PINNED_REGION)
    regions += sorted(set().union(*(t.index for t in tables.values())) - set(regions))
    draw_region_legend(fig.add_subplot(gs[0, n]), regions, techs)
    fig.suptitle(title, fontsize=11.5, weight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 1.25 / fig.get_figheight(), bottom=0.08)
    for ax, tiles, total in all_tiles:
        label_tiles(fig, ax, tiles, total)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-model", choices=sorted(RUN_MODELS), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache", default=None, help="Path to a future cache .pkl. Default: the default-configuration cache for --run-model/--year.")
    parser.add_argument("--scenario", default="NO_CO2PRICE", help="Scenario for the single-scenario figure (exact key or unique suffix/substring).")
    parser.add_argument("--all-scenarios", action="store_true", help="Also plot every scenario individually plus a combined side-by-side figure.")
    parser.add_argument("--flow", choices=FLOWS + ["all"], default="all")
    parser.add_argument("--layout", choices=list(LAYOUTS) + ["both"], default="both",
                        help="goods: one full-height column per good; regions: production-mekko style, one band per region split by good shares.")
    parser.add_argument("--output-dir", default=None, help="Output folder. Default: <cache folder>/../trade_mekko/")
    parser.add_argument("--suffix", default="", help="Appended to every output filename as _<suffix> (e.g. a tag marking a run variant). Default: none.")
    args = parser.parse_args()

    cache_path = Path(args.cache) if args.cache else find_default_cache(args.run_model, args.year)
    if cache_path is None:
        raise SystemExit(f"No default {args.run_model} cache for {args.year} found; pass --cache.")
    with open(_long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    scenarios_dfs = fut.get("scenarios_dfs", {})
    set_region_palette_from_scenarios(scenarios_dfs)
    run_model = (fut.get("meta") or {}).get("run_model", args.run_model)
    ref_key = resolve_scenario(scenarios_dfs, args.scenario)
    keys = list(scenarios_dfs) if args.all_scenarios else [ref_key]
    base_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent / "trade_mekko"
    sfx = f"_{args.suffix}" if args.suffix else ""
    print(f"Cache: {cache_path.name}")

    for flow in FLOWS if args.flow == "all" else [args.flow]:
        output_dir = base_dir / flow
        output_dir.mkdir(parents=True, exist_ok=True)
        tables = {k: trade_by_tech(scenarios_dfs[k], args.year, flow) for k in keys}
        for key, table in tables.items():
            print(f"\n{flow} / {key}\n{table.loc[region_order(table)].assign(total=table.sum(axis=1)).round(1).to_string()}")
        for layout in list(LAYOUTS) if args.layout == "both" else [args.layout]:
            subtitle = (
                "Column width = good's share of global trade; tile area = Mt. "
                if layout == "goods" else
                "Band thickness = region's total Mt; split by the region's good shares; tile area = Mt. "
            ) + f"Regions: EUR on top, then by green {flow.replace('_', ' ')}"
            # The goods layout keeps the original filenames; the regions layout gets a suffix.
            tag = "" if layout == "goods" else "_by-region"
            for key, table in tables.items():
                title = f"Steel {FLOW_LABELS[flow].lower()} by good and region, {args.year} ({run_model}, {key})\n{subtitle}"
                fig = plot_scenarios({key: table}, flow, title, layout)
                out = output_dir / f"trade_mekko_{flow}{tag}_{key}_{args.year}{sfx}.png"
                fig.savefig(out, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"Saved {out}")
            if args.all_scenarios:
                title = f"Steel {FLOW_LABELS[flow].lower()} by good and region across scenarios, {args.year} ({run_model})\n{subtitle}"
                fig = plot_scenarios(tables, flow, title, layout)
                out = output_dir / f"trade_mekko_{flow}{tag}_all-scenarios_{args.year}{sfx}.png"
                fig.savefig(out, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"Saved {out}")


if __name__ == "__main__":
    main()
