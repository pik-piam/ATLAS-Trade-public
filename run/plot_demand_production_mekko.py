"""
plot_demand_production_mekko.py — Mekko charts of regional steel demand by source and production by use
=============================================================================

What this script does:
  Production-mekko style (run/plot_production_share_mekko.py --orientation rows): one
  horizontal band per region, band thickness = the region's total Mt, the band split left
  to right into shares, every tile's area proportional to Mt. Scenarios side by side on a
  shared Mt axis.

  --kind demand:            band = total demand (consumption) of region j, split into
                            domestic supply (q_jj) and imports (sum_{i != j} q_ij), each by
                            good (grey/fossil, scrap, green/RES).
  --kind production-split:  band = total production of region i, split into domestic
                            consumption (q_ii) and exports (sum_{j != i} q_ij), each by good.
                            Complements -- does not replace -- the production mekko.
  --kind both (default):    both of the above.

  Colors per good as in the production mekko; source/use is shown by hatching, following
  src/viz_resource_shuffling.py: "---" domestically produced and consumed, "||||" exports,
  solid imports. Tiles carry their Mt (inside if it fits, else on the tile's top border);
  tiles under 2% of the scenario's global total get no number. Under each panel a "World"
  bar shows the same split for all regions together, in % of the global total.

  Regions: the top --top-n by the reference scenario's (--scenario) total, plus EUR if
  not among them, plus ROW for the rest. Selection and order (EUR on top, then descending)
  are fixed from the reference scenario so panels stay comparable, as in the production
  mekko; band sizes are each scenario's own.

How to run:
  python run/plot_demand_production_mekko.py
  python run/plot_demand_production_mekko.py --run-model green-grey-scrap --kind demand
  python run/plot_demand_production_mekko.py --top-n 8 --cache <path.pkl>

Inputs:
  Future cache from run_future_scenarios.py (scenarios_dfs[<scenario>].q_ij_e); default
  cache selection as in run/plot_production_share_mekko.py.

Outputs:
  <cache folder>/../demand_mekko/            demand_mekko_<scenario|all-scenarios>_<year>_top<n>.png
  <cache folder>/../production_split_mekko/  production_split_mekko_<...>.png
"""

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch, Rectangle

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from plot_production_share_mekko import (  # noqa: E402  (sibling script in run/)
    PINNED_REGION,
    ROW_LABEL,
    RUN_MODELS,
    TECH_COLORS,
    TECH_ORDER,
    _long_path,
    _short_scenario,
    find_default_cache,
    resolve_scenario,
)
from plot_trade_mekko import GOOD_NAMES, label_tiles  # noqa: E402

# Hatching as in src/viz_resource_shuffling.py (HATCH_DEMAND / HATCH_EXPORTS_EUR).
HATCH_DOMESTIC = "---"
HATCH_EXPORTS = "||||"
HATCH_IMPORTS = ""
HATCH_COLOR = "#333333"

KINDS = {
    # kind -> (first part, second part) as (label, hatch); first part is always i == j.
    "demand": (("Domestic supply", HATCH_DOMESTIC), ("Imports", HATCH_IMPORTS)),
    "production-split": (("Domestic consumption", HATCH_DOMESTIC), ("Exports", HATCH_EXPORTS)),
}
KIND_TITLES = {
    "demand": ("Steel demand by region, source and technology", "Demand"),
    "production-split": ("Steel production by region, use and technology", "Production"),
}
OUTPUT_SUBDIRS = {"demand": "demand_mekko", "production-split": "production_split_mekko"}


def source_split(scenario_dfs: dict, year: int, kind: str) -> pd.DataFrame:
    """Region x (part, tech) table in Mt: part 0 = domestic supply to the own market
    (qd_e; q_ij_e's i == j entries are empty), part 1 = cross-border flows from q_ij_e,
    imports by importer j (kind demand) or exports by exporter i (kind production-split)."""
    q = scenario_dfs["q_ij_e"]
    q = q[(q["year"] == year) & (q["i"] != q["j"])]
    qd = scenario_dfs["qd_e"]
    qd = qd[qd["year"] == year]
    if q.empty or qd.empty:
        raise ValueError(f"No q_ij_e/qd_e rows for year {year}")
    cross = q.rename(columns={"j" if kind == "demand" else "i": "region"})[["region", "e", "quantity_e_Mt"]].assign(part=1)
    dom = qd.rename(columns={"q_dom_e_Mt": "quantity_e_Mt"})[["region", "e", "quantity_e_Mt"]].assign(part=0)
    table = pd.concat([dom, cross]).pivot_table(index="region", columns=["part", "e"], values="quantity_e_Mt",
                                                aggfunc="sum").fillna(0.0)
    techs = [t for t in TECH_ORDER if t in table.columns.get_level_values("e")]
    techs += [t for t in table.columns.get_level_values("e").unique() if t not in techs]
    table = table.reindex(columns=pd.MultiIndex.from_product([[0, 1], techs], names=["part", "e"]), fill_value=0.0)
    table.index.name = "region"
    return table


def band_order(table: pd.DataFrame, top_n: int) -> list[str]:
    """Top `top_n` regions by total (EUR always included): EUR first, rest descending."""
    totals = table.sum(axis=1).sort_values(ascending=False)
    named = list(totals.index[:top_n])
    if PINNED_REGION in table.index and PINNED_REGION not in named:
        named.append(PINNED_REGION)
    return [PINNED_REGION] + [r for r in totals.index if r in named and r != PINNED_REGION]


def select_bands(table: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    bands = table.reindex(order).fillna(0.0)
    rest = table.drop(index=[r for r in order if r in table.index])
    if not rest.empty:
        bands.loc[ROW_LABEL] = rest.sum()
    return bands


def _tile(ax, x, y, w, h, tech, hatch):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=TECH_COLORS.get(tech, "#999999"), edgecolor="white", linewidth=0.8))
    if hatch:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, hatch=hatch, edgecolor=HATCH_COLOR, linewidth=0, alpha=0.55))


def draw_bands(ax, bands: pd.DataFrame, kind: str) -> list[tuple]:
    """One band per region (EUR on top), split by (part, tech) shares; returns tile tuples
    (x, y_top, w, h, value, tech) for label_tiles, and sets region tick labels."""
    totals = bands.sum(axis=1)
    hatches = [p[1] for p in KINDS[kind]]
    tiles, ticks, labels = [], [], []
    top = totals.sum()
    for region in bands.index:
        h = totals[region]
        if h <= 0:
            continue
        x = 0.0
        for (part, tech), value in bands.loc[region].items():
            if value <= 0:
                continue
            w = value / h * 100
            _tile(ax, x, top - h, w, h, tech, hatches[part])
            tiles.append((x, top, w, h, value, tech))
            x += w
        ticks.append(top - h / 2)
        labels.append(f"{region}\n{h:,.0f} Mt")
        top -= h
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"], fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return tiles


def draw_world_bar(ax, bands: pd.DataFrame, kind: str) -> None:
    """All regions together: global split by (part, tech) in % of the global total."""
    shares = bands.sum() / bands.values.sum() * 100
    hatches = [p[1] for p in KINDS[kind]]
    x = 0.0
    for (part, tech), s in shares.items():
        if s <= 0:
            continue
        _tile(ax, x, -0.5, s, 1, tech, hatches[part])
        if s >= 8:
            ax.text(x + s / 2, 0, f"{s:.0f}%", ha="center", va="center", fontsize=7, weight="bold",
                    color="white" if tech == "fossil" else "#222222",
                    bbox=dict(boxstyle="round,pad=0.1", facecolor=TECH_COLORS.get(tech), edgecolor="none"))
        x += s
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([0], ["World"], fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_scenarios(bands_by_scenario: dict[str, pd.DataFrame], kind: str, title: str) -> plt.Figure:
    n = len(bands_by_scenario)
    y_max = max(b.values.sum() for b in bands_by_scenario.values())
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n + 0.8, 10), squeeze=False,
                             gridspec_kw={"height_ratios": [24, 1], "hspace": 0.12, "wspace": 0.38})
    all_tiles = []
    for k, (key, bands) in enumerate(bands_by_scenario.items()):
        ax = axes[0, k]
        all_tiles.append((ax, draw_bands(ax, bands, kind), bands.values.sum()))
        ax.set_ylim(0, y_max * 1.01)
        ax.set_title(f"{_short_scenario(key)}\nglobal {bands.values.sum():,.0f} Mt", fontsize=9.5)
        ax.set_xlabel(f"Share of regional {KIND_TITLES[kind][1].lower()} (%)", fontsize=8)
        draw_world_bar(axes[1, k], bands, kind)

    techs = list(dict.fromkeys(bands.columns.get_level_values("e")))
    handles = [Patch(facecolor=TECH_COLORS.get(t, "#999999"), label=GOOD_NAMES.get(t, t)) for t in techs]
    handles += [Patch(facecolor="white", edgecolor=HATCH_COLOR, hatch=hatch or None, label=label)
                for label, hatch in KINDS[kind]]
    fig.suptitle(title, fontsize=11.5, weight="bold")
    height = fig.get_figheight()
    fig.subplots_adjust(left=0.07, right=0.99, top=1 - 1.45 / height, bottom=0.04)
    fig.legend(handles=handles, ncol=len(handles), frameon=False, fontsize=8.5,
               loc="upper center", bbox_to_anchor=(0.5, 1 - 0.62 / height))
    for ax, tiles, total in all_tiles:
        label_tiles(fig, ax, tiles, total)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-model", choices=sorted(RUN_MODELS), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache", default=None, help="Path to a future cache .pkl. Default: the default-configuration cache for --run-model/--year.")
    parser.add_argument("--scenario", default="NO_CO2PRICE", help="Reference scenario fixing region selection and order (exact key or unique suffix/substring).")
    parser.add_argument("--kind", choices=list(KINDS) + ["both"], default="both")
    parser.add_argument("--top-n", type=int, default=5, help="Number of named regions (EUR is always added); the rest form ROW.")
    parser.add_argument("--output-dir", default=None, help="Base output folder. Default: <cache folder>/../")
    args = parser.parse_args()

    cache_path = Path(args.cache) if args.cache else find_default_cache(args.run_model, args.year)
    if cache_path is None:
        raise SystemExit(f"No default {args.run_model} cache for {args.year} found; pass --cache.")
    with open(_long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    scenarios_dfs = fut.get("scenarios_dfs", {})
    run_model = (fut.get("meta") or {}).get("run_model", args.run_model)
    ref_key = resolve_scenario(scenarios_dfs, args.scenario)
    base_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent
    print(f"Cache: {cache_path.name}")

    for kind in list(KINDS) if args.kind == "both" else [args.kind]:
        output_dir = base_dir / OUTPUT_SUBDIRS[kind]
        output_dir.mkdir(parents=True, exist_ok=True)
        tables = {k: source_split(scenarios_dfs[k], args.year, kind) for k in scenarios_dfs}
        order = band_order(tables[ref_key], args.top_n)
        bands_by_scenario = {k: select_bands(t, order) for k, t in tables.items()}
        name, _ = KIND_TITLES[kind]
        parts = " / ".join(p[0].lower() for p in KINDS[kind])
        subtitle = (f"Band thickness = Mt, split into {parts} by technology; tile area = Mt. "
                    f"Regions and order fixed from {_short_scenario(ref_key)}")
        stem = OUTPUT_SUBDIRS[kind]
        suffix = f"{args.year}_top{args.top_n}"
        for key, bands in bands_by_scenario.items():
            fig = plot_scenarios({key: bands}, kind, f"{name}, {args.year} ({run_model}, {key})\n{subtitle}")
            out = output_dir / f"{stem}_{key}_{suffix}.png"
            fig.savefig(out, dpi=150, bbox_inches="tight")
            plt.close(fig)
            flat = bands.copy()
            flat.columns = [f"{KINDS[kind][p][0].split()[0][:3].lower()}_{e}" for p, e in bands.columns]
            print(f"\n{kind} / {key}\n{flat.assign(total=flat.sum(axis=1)).round(1).to_string()}\nSaved {out}")
        fig = plot_scenarios(bands_by_scenario, kind, f"{name} across scenarios, {args.year} ({run_model})\n{subtitle}")
        out = output_dir / f"{stem}_all-scenarios_{suffix}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
