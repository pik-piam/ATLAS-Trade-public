"""
plot_eur_shuffling.py — How EUR's production, domestic demand, exports and imports shift between scenarios
=============================================================================

What this script does:
  Grouped bar chart in the spirit of src/viz_resource_shuffling.py's absolute-change bars,
  but from EUR's perspective. For each scenario comparison and each good (grey/fossil,
  scrap, green/RES) it shows the absolute change (Mt) in:
    production       qsc_e[EUR]
    domestic demand  qd_e[EUR] (EUR demand served by EUR production)
    exports          q_ij_e with i == EUR, j != EUR, stacked by destination region
    imports          q_ij_e with i != EUR, j == EUR, stacked by origin region
  (production = domestic demand + exports, per good). Partner segments are stacked
  positive changes upward and negative changes downward from zero; a black tick marks each
  bar's net change, written above/below it. Colors follow run/plot_trade_mekko.py: hue =
  region, lightness = good; production and domestic demand are drawn in EUR's color.

  Two rows on one PNG:
    row 1, step by step:      domestic_CO2price - baseline, CBAM - domestic_CO2price,
                              exp_rebate - CBAM
    row 2, against baseline:  domestic_CO2price - baseline, CBAM - baseline,
                              exp_rebate - baseline
  Scenarios as in run/plot_eur_trade_mekko.py (exp_rebate = *_CBAM_EXPORTSUBSIDY<pct>,
  <pct> from --rebate-pct); all four must be in the cache.

How to run:
  python run/plot_eur_shuffling.py
  python run/plot_eur_shuffling.py --run-model green-grey-scrap
  python run/plot_eur_shuffling.py --cache <path.pkl> --year 2035

Inputs:
  Future cache from run_future_scenarios.py (scenarios_dfs[<scenario>].q_ij_e / qsc_e /
  qd_e); default cache selection as in run/plot_production_share_mekko.py.

Outputs:
  <cache folder>/../EUR-figures/eur_shuffling/eur_shuffling_<year>.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.transforms import blended_transform_factory

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from plot_eur_trade_mekko import (  # noqa: E402  (sibling script in run/)
    FOCUS,
    add_common_args,
    eur_trade_by_partner,
    load_cache,
    resolve_scenarios,
)
from plot_trade_mekko import GOOD_NAMES, REGION_HUES, draw_region_legend, region_color  # noqa: E402

METRICS = ["production", "domestic", "exports", "imports"]
METRIC_LABELS = {
    "production": "Production",
    "domestic": "Domestic demand\nfor own production",
    "exports": "Exports to\nother regions",
    "imports": "Imports from\nother regions",
}
ROWS = {
    "Step by step: each scenario vs the previous one": [
        ("domestic_CO2price", "baseline"), ("CBAM", "domestic_CO2price"), ("exp_rebate", "CBAM")],
    "Each scenario vs baseline": [
        ("domestic_CO2price", "baseline"), ("CBAM", "baseline"), ("exp_rebate", "baseline")],
}
# Bar layout in x units (one bar = 1).
METRIC_GAP = 0.8
COMPARISON_GAP = 2.0
# Net changes smaller than this (Mt) get no number.
MIN_NET_LABEL = 0.05


def eur_quantities(scenario_dfs: dict, year: int) -> dict[str, pd.DataFrame]:
    """metric -> (component x tech) Mt table. Components: EUR for production / domestic
    demand, partner regions for exports / imports."""
    trade = eur_trade_by_partner(scenario_dfs, year)
    techs = list(trade["imports"].columns)
    qsc = scenario_dfs["qsc_e"]
    qd = scenario_dfs["qd_e"]
    own = {
        "production": qsc[(qsc["year"] == year) & (qsc["region"] == FOCUS)].groupby("e")["production_e_Mt"].sum(),
        "domestic": qd[(qd["year"] == year) & (qd["region"] == FOCUS)].groupby("e")["q_dom_e_Mt"].sum(),
    }
    out = {m: s.reindex(techs).fillna(0.0).to_frame(FOCUS).T for m, s in own.items()}
    out.update(trade)
    return out


def change(target: dict[str, pd.DataFrame], base: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {m: target[m].sub(base[m], fill_value=0.0) for m in METRICS}


def bar_positions(n_comparisons: int, n_techs: int) -> dict[tuple[int, str, str], float]:
    """(comparison index, metric, tech position) -> bar center."""
    metric_width = n_techs + METRIC_GAP
    group_width = len(METRICS) * metric_width - METRIC_GAP
    return {
        (c, m, t): c * (group_width + COMPARISON_GAP) + k * metric_width + t
        for c in range(n_comparisons) for k, m in enumerate(METRICS) for t in range(n_techs)
    }


def draw_row(ax, changes: list[tuple[str, dict[str, pd.DataFrame]]], techs: list[str], order: list[str]) -> list:
    """Stacked change bars for one row; returns the net-label texts (placed after y limits are set)."""
    pos = bar_positions(len(changes), len(techs))
    labels = []
    for c, (_, delta) in enumerate(changes):
        for m in METRICS:
            table = delta[m]
            for t, tech in enumerate(techs):
                x = pos[(c, m, t)]
                up = down = 0.0
                components = [r for r in order if r in table.index] + [r for r in table.index if r not in order]
                for region in components:
                    v = table.at[region, tech] if tech in table.columns else 0.0
                    if v == 0:
                        continue
                    bottom = up if v > 0 else down
                    ax.bar(x, v, bottom=bottom, width=0.9, color=region_color(region, tech),
                           edgecolor="white", linewidth=0.5, zorder=3)
                    if v > 0:
                        up += v
                    else:
                        down += v
                net = table[tech].sum() if tech in table.columns else 0.0
                ax.plot([x - 0.45, x + 0.45], [net, net], color="black", linewidth=1.4, zorder=4)
                if abs(net) >= MIN_NET_LABEL:
                    labels.append((x, up if net > 0 else down, net))
    ax.axhline(0, color="#444444", linewidth=0.8, zorder=2)

    # Bar ticks name the good; metric names below them; comparison names above each group.
    ax.set_xticks([pos[k] for k in pos], [GOOD_NAMES.get(techs[k[2]], techs[k[2]]).split(" ")[0] for k in pos],
                  fontsize=6.5, rotation=90)
    ax.tick_params(axis="x", length=0)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for c, (label, _) in enumerate(changes):
        for m in METRICS:
            mid = (pos[(c, m, 0)] + pos[(c, m, len(techs) - 1)]) / 2
            ax.text(mid, -0.13, METRIC_LABELS[m], transform=trans, ha="center", va="top", fontsize=7.5)
        lo, hi = pos[(c, METRICS[0], 0)], pos[(c, METRICS[-1], len(techs) - 1)]
        ax.text((lo + hi) / 2, 1.01, label, transform=trans, ha="center", va="bottom", fontsize=9.5, weight="bold")
        if c > 0:
            ax.axvline(lo - COMPARISON_GAP / 2 - 0.5, color="#bbbbbb", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_xlim(-1, max(pos.values()) + 1)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return labels


def label_nets(ax, labels: list, pad: float) -> None:
    for x, edge, net in labels:
        ax.text(x, edge + (pad if net > 0 else -pad), f"{net:+.1f}", ha="center", va="bottom" if net > 0 else "top",
                fontsize=6, zorder=5)


def plot_shuffling(changes_by_row: dict[str, list], techs: list[str], order: list[str], title: str) -> plt.Figure:
    fig = plt.figure(figsize=(22, 13))
    gs = fig.add_gridspec(2, 2, width_ratios=[20, 1.6], hspace=0.55, wspace=0.04)
    axes, all_labels = [], []
    for r, (row_title, changes) in enumerate(changes_by_row.items()):
        ax = fig.add_subplot(gs[r, 0], sharey=axes[0] if axes else None)
        all_labels.append(draw_row(ax, changes, techs, order))
        ax.set_ylabel("Change (Mt)")
        ax.set_title(row_title, fontsize=11, loc="left", pad=22)
        axes.append(ax)
    # Leave room for the net labels above/below the tallest stacks.
    lo, hi = axes[0].get_ylim()
    span = hi - lo
    axes[0].set_ylim(lo - 0.06 * span, hi + 0.06 * span)
    for ax, labels in zip(axes, all_labels):
        label_nets(ax, labels, 0.01 * span)
    draw_region_legend(fig.add_subplot(gs[:, 1]), [FOCUS] + sorted(r for r in REGION_HUES if r != FOCUS), techs)
    fig.suptitle(title, fontsize=12.5, weight="bold")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.9, bottom=0.1)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    cache_path, scenarios_dfs, run_model = load_cache(args)
    scenarios = resolve_scenarios(scenarios_dfs, args.rebate_pct, required=True)
    output_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent / "EUR-figures" / "eur_shuffling"
    sfx = f"_{args.suffix}" if args.suffix else ""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cache: {cache_path.name}")

    quantities = {label: eur_quantities(scenarios_dfs[key], args.year) for label, key in scenarios.items()}
    techs = list(quantities["baseline"]["imports"].columns)
    # Partner stacking order: largest baseline trade with EUR nearest zero.
    base_trade = quantities["baseline"]["imports"].sum(axis=1) + quantities["baseline"]["exports"].sum(axis=1)
    order = [FOCUS] + list(base_trade.sort_values(ascending=False).index)

    changes_by_row = {
        row_title: [(f"{tgt} − {ref}", change(quantities[tgt], quantities[ref])) for tgt, ref in pairs]
        for row_title, pairs in ROWS.items()
    }
    for row_title, changes in changes_by_row.items():
        # ASCII minus in the console table (the Windows console codepage lacks U+2212).
        net = pd.DataFrame({label.replace("−", "-"): {(m, t): delta[m][t].sum() for m in METRICS for t in techs}
                            for label, delta in changes})
        print(f"\n{row_title} -- net change (Mt)\n{net.round(2).to_string()}")

    title = (f"{FOCUS}: change in production, domestic demand and trade by good, {args.year} ({run_model})\n"
             "Exports/imports stacked by partner region (hue = region, lightness = good); "
             f"production/domestic demand in {FOCUS} color; black tick = net change")
    fig = plot_shuffling(changes_by_row, techs, order, title)
    out = output_dir / f"eur_shuffling_{args.year}{sfx}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
