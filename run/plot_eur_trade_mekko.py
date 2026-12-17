"""
plot_eur_trade_mekko.py — Mekko-style chart of EUR's steel imports and exports by good and partner region
=============================================================================

What this script does:
  For a future cache and year, draws one panel per scenario (baseline, domestic_CO2price,
  CBAM, exp_rebate) with EUR's imports on the left and exports on the right, each half
  laid out like run/plot_trade_mekko.py at half its width: one column per good (grey/fossil,
  scrap, green/RES); a column's width is the good's share of that flow (the two halves are
  equally wide), and every column spans the flow's total Mt in height. A partner's segment
  height is its share of the good's flow times the flow total, so tile area equals the
  partner's Mt -- in both halves, since the halves have the same width and their heights
  are their own totals (e.g. EUR imports 40 Mt, green 25% of it, CHA 50% of green imports
  -> a 20 Mt-tall tile a quarter of the half wide = 5 Mt).

  Flows (cross-border only, EUR's own i == j flow is dropped):
    imports  q_ij_e with j == EUR, by origin i
    exports  q_ij_e with i == EUR, by destination j

  Within a panel, partners are stacked by descending green trade with EUR (imports +
  exports), the same order in both halves, re-sorted per scenario as in
  run/plot_trade_mekko.py. Region colors, tile labels and the region legend come from that
  script; a strip under each half names its goods with Mt and share of the flow.

  Scenarios: NO_CO2PRICE (baseline), DOMESTIC_CO2PRICE (domestic_CO2price), CBAM, and
  CBAM_EXPORTSUBSIDY<pct> (exp_rebate, <pct> from --rebate-pct, default
  ms.EXPORT_SUBSIDY_PCT). Scenarios missing from the cache are skipped with a warning.

How to run:
  python run/plot_eur_trade_mekko.py
  python run/plot_eur_trade_mekko.py --run-model green-grey-scrap
  python run/plot_eur_trade_mekko.py --cache <path.pkl> --year 2035

Inputs:
  Future cache from run_future_scenarios.py (scenarios_dfs[<scenario>].q_ij_e); default
  cache selection as in run/plot_production_share_mekko.py.

Outputs:
  <cache folder>/../EUR-figures/eur_trade_mekko/
    eur_trade_mekko_<scenario>_<year>.png        one panel per scenario
    eur_trade_mekko_all-scenarios_<year>.png     all scenarios side by side, shared Mt axis
"""

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from config import model_settings as ms  # noqa: E402
from plot_production_share_mekko import (  # noqa: E402  (sibling script in run/)
    RUN_MODELS,
    TECH_COLORS,
    TECH_ORDER,
    _long_path,
    find_default_cache,
    resolve_scenario,
)
from plot_trade_mekko import (  # noqa: E402  (sibling script in run/)
    GOOD_NAMES,
    GOOD_TEXT_COLORS,
    PINNED_REGION,
    REGION_HUES,
    draw_region_legend,
    label_tiles,
    region_color,
    set_region_palette_from_scenarios,
    region_order,
)

FOCUS = PINNED_REGION  # "EUR"
FLOWS = ["imports", "exports"]
# Each flow gets half of the 0-100 panel width (minus a small gap between the halves).
HALF_WIDTH = 48.0
HALF_X = {"imports": 0.0, "exports": 100.0 - HALF_WIDTH}
# Strip segments narrower than this (panel units, 0-100) get their label below the strip.
MIN_STRIP_LABEL_WIDTH = 15.0
PANEL_WIDTH = 3.8


def scenario_specs(rebate_pct: float) -> list[tuple[str, str]]:
    """(label, scenario-key suffix) in plotting order."""
    return [
        ("baseline", "NO_CO2PRICE"),
        ("domestic_CO2price", "DOMESTIC_CO2PRICE"),
        ("CBAM", "CBAM"),
        ("exp_rebate", f"CBAM_EXPORTSUBSIDY{int(round(rebate_pct * 100))}"),
    ]


def resolve_scenarios(scenario_keys, rebate_pct: float, required: bool = False) -> dict[str, str]:
    """label -> cache scenario key. Missing scenarios are skipped, or abort if `required`."""
    resolved = {}
    for label, suffix in scenario_specs(rebate_pct):
        try:
            resolved[label] = resolve_scenario(scenario_keys, suffix)
        except ValueError as exc:
            if required:
                raise SystemExit(f"{label} scenario (*{suffix}) not usable: {exc}")
            print(f"Warning: skipping {label} scenario (*{suffix}): {exc}")
    return resolved


def eur_trade_by_partner(scenario_dfs: dict, year: int) -> dict[str, pd.DataFrame]:
    """{"imports", "exports"} -> partner x tech table (Mt) of EUR's cross-border trade."""
    q = scenario_dfs["q_ij_e"]
    q = q[(q["year"] == year) & (q["i"] != q["j"])]
    if q.empty:
        raise ValueError(f"No cross-border q_ij_e rows for year {year}")
    partners = sorted((set(q["i"]) | set(q["j"])) - {FOCUS})
    techs = [t for t in TECH_ORDER if t in set(q["e"])] + sorted(set(q["e"]) - set(TECH_ORDER))
    raw = {
        "imports": q[q["j"] == FOCUS].pivot_table(index="i", columns="e", values="quantity_e_Mt", aggfunc="sum"),
        "exports": q[q["i"] == FOCUS].pivot_table(index="j", columns="e", values="quantity_e_Mt", aggfunc="sum"),
    }
    tables = {}
    for flow, table in raw.items():
        table = table.reindex(index=partners, columns=techs).fillna(0.0)
        table.index.name = "partner"
        tables[flow] = table
    return tables


def draw_flow_columns(ax, table: pd.DataFrame, order: list[str], x0: float) -> list[tuple]:
    """One flow's good columns in [x0, x0 + HALF_WIDTH]; returns (x, y_top, w, h, value, tech) per tile."""
    good_totals = table.sum()
    flow_total = good_totals.sum()
    tiles = []
    if flow_total <= 0:
        return tiles
    x = x0
    for tech in table.columns:
        width = good_totals[tech] / flow_total * HALF_WIDTH
        if width <= 0:
            continue
        # Every column spans the flow total; height x width is then proportional to Mt.
        scale = flow_total / good_totals[tech]
        top = flow_total
        for region in order:
            value = table.at[region, tech]
            if value <= 0:
                continue
            h = value * scale
            ax.add_patch(Rectangle((x, top - h), width, h, facecolor=region_color(region, tech),
                                   edgecolor="white", linewidth=0.8))
            tiles.append((x, top, width, h, value, tech))
            top -= h
        x += width
    return tiles


def draw_good_strip(ax, tables: dict[str, pd.DataFrame]) -> None:
    """Strip under each half naming its goods and their Mt; goods too narrow to hold their
    label inside are listed (with share of the flow) in lines below the half instead."""
    for flow in FLOWS:
        good_totals = tables[flow].sum()
        flow_total = good_totals.sum()
        if flow_total <= 0:
            continue
        x = HALF_X[flow]
        below = []
        for tech, total in good_totals.items():
            width = total / flow_total * HALF_WIDTH
            if width <= 0:
                continue
            ax.barh(0, width, left=x, height=1, color=TECH_COLORS.get(tech, "#999999"), edgecolor="white", linewidth=1.5)
            name = GOOD_NAMES.get(tech, tech).split(" ")[0]
            if width >= MIN_STRIP_LABEL_WIDTH:
                ax.text(x + width / 2, 0, f"{name}\n{total:,.0f} Mt", ha="center", va="center",
                        fontsize=7, weight="bold", color=GOOD_TEXT_COLORS.get(tech, "white"))
            else:
                below.append(f"{name} {total:,.1f} Mt ({total / flow_total:.0%})")
            x += width
        if below:
            ax.text(HALF_X[flow] + HALF_WIDTH / 2, -0.7, "\n".join(below), ha="center", va="top",
                    fontsize=6.5, color="#222222")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_scenarios(tables_by_label: dict[str, dict[str, pd.DataFrame]], title: str) -> plt.Figure:
    """Scenario panels side by side on a shared Mt axis, good strip under each, region legend at right."""
    n = len(tables_by_label)
    first = next(iter(tables_by_label.values()))
    techs = list(first["imports"].columns)
    y_max = max(t[flow].values.sum() for t in tables_by_label.values() for flow in FLOWS)
    fig = plt.figure(figsize=(PANEL_WIDTH * n + 3.0, 9.5))
    gs = fig.add_gridspec(2, n + 1, height_ratios=[24, 1.3], width_ratios=[PANEL_WIDTH] * n + [2.0],
                          hspace=0.08, wspace=0.12)
    axes, all_tiles = [], []
    for k, (label, tables) in enumerate(tables_by_label.items()):
        ax = fig.add_subplot(gs[0, k], sharey=axes[0] if axes else None)
        order = region_order(tables["imports"] + tables["exports"])
        tiles = []
        totals = {flow: tables[flow].values.sum() for flow in FLOWS}
        for flow in FLOWS:
            tiles += draw_flow_columns(ax, tables[flow], order, HALF_X[flow])
            ax.text(HALF_X[flow] + HALF_WIDTH / 2, totals[flow] + 0.025 * y_max,
                    f"{flow.capitalize()}\n{totals[flow]:,.1f} Mt", ha="center", va="bottom", fontsize=8.5, weight="bold")
        all_tiles.append((ax, tiles, sum(totals.values())))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, y_max * 1.15)
        ax.set_xticks([])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{label}\nnet imports {totals['imports'] - totals['exports']:+,.1f} Mt", fontsize=9.5)
        if k == 0:
            ax.set_ylabel(f"{FOCUS} trade with other regions (Mt)")
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        draw_good_strip(fig.add_subplot(gs[1, k]), tables)
        axes.append(ax)
    regions = sorted(r for r in REGION_HUES if r != FOCUS)
    regions += sorted(set().union(*(t["imports"].index for t in tables_by_label.values())) - set(regions))
    draw_region_legend(fig.add_subplot(gs[0, n]), regions, techs)
    fig.suptitle(title, fontsize=11.5, weight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 1.25 / fig.get_figheight(), bottom=0.08)
    for ax, tiles, total in all_tiles:
        label_tiles(fig, ax, tiles, total)
    return fig


def load_cache_with_meta(args) -> tuple[Path, dict, str, dict]:
    """load_cache() plus the cache's "meta" dict (e.g. for its CBAM basis)."""
    cache_path = Path(args.cache) if args.cache else find_default_cache(args.run_model, args.year)
    if cache_path is None:
        raise SystemExit(f"No default {args.run_model} cache for {args.year} found; pass --cache.")
    with open(_long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    meta = fut.get("meta") or {}
    return cache_path, fut.get("scenarios_dfs", {}), meta.get("run_model", args.run_model), meta


def load_cache(args) -> tuple[Path, dict, str]:
    return load_cache_with_meta(args)[:3]


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-model", choices=sorted(RUN_MODELS), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache", default=None, help="Path to a future cache .pkl. Default: the default-configuration cache for --run-model/--year.")
    parser.add_argument("--rebate-pct", type=float, default=ms.EXPORT_SUBSIDY_PCT,
                        help="Export-rebate share of the carbon price picking the exp_rebate scenario (1.0 -> *_CBAM_EXPORTSUBSIDY100).")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--suffix", default="", help="Appended to every output filename as _<suffix> (e.g. a tag marking a run variant). Default: none.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    cache_path, scenarios_dfs, run_model, meta = load_cache_with_meta(args)
    set_region_palette_from_scenarios(scenarios_dfs)
    policy = ms.cbam_basis_title(meta)
    scenarios = resolve_scenarios(scenarios_dfs, args.rebate_pct)
    output_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent / "EUR-figures" / "eur_trade_mekko"
    sfx = f"_{args.suffix}" if args.suffix else ""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cache: {cache_path.name}")

    tables = {label: eur_trade_by_partner(scenarios_dfs[key], args.year) for label, key in scenarios.items()}
    for label, flows in tables.items():
        for flow, table in flows.items():
            print(f"\n{label} ({scenarios[label]}) / {FOCUS} {flow}\n"
                  f"{table.assign(total=table.sum(axis=1)).round(2).to_string()}")

    subtitle = (f"{policy}. Imports left, exports right; column width = good's share of the flow, tile area = Mt. "
                f"Partners ordered by descending green trade with {FOCUS}")
    for label, flows in tables.items():
        title = f"{FOCUS} steel imports and exports by good and partner region, {args.year} ({run_model}, {scenarios[label]})\n{subtitle}"
        fig = plot_scenarios({label: flows}, title)
        out = output_dir / f"eur_trade_mekko_{label}_{args.year}{sfx}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")
    title = f"{FOCUS} steel imports and exports by good and partner region across scenarios, {args.year} ({run_model})\n{subtitle}"
    fig = plot_scenarios(tables, title)
    out = output_dir / f"eur_trade_mekko_all-scenarios_{args.year}{sfx}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
