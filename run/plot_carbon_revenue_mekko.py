"""
plot_carbon_revenue_mekko.py — Mekko chart of carbon-policy money flows: EU ETS revenue, CBAM revenue, export rebate
=============================================================================

What this script does:
  For every carbon-policy scenario in a future cache (all but NO_CO2PRICE), draws one
  panel with up to three columns, laid out like run/plot_trade_mekko.py's goods layout:

    EU ETS revenue   carbon tax on carbon-priced regions' own production,
                     cp_e[r] * qsc_e[e, r], stacked by region and good
    CBAM revenue     border charge on imports into carbon-priced regions,
                     cbam_e[i, j] * q_ij_e[e, i, j], stacked by origin region i and good
    Export rebate    export subsidy paid on exports from carbon-priced regions,
                     export_subsidy_e[i, j] * q_ij_e[e, i, j], stacked by destination j and good

  Column width = the stream's share of the panel's gross total (ETS + CBAM + rebate);
  every column spans the full gross total in height, a segment's height being its share of
  the stream times that total -- so tile area equals bn EUR. Scenarios side by side on a
  shared bn EUR axis; each panel's title also gives net revenue (ETS + CBAM - rebate).
  Under the REMIND carbon-price file only EUR carries a CO2 price, so ETS revenue is EUR's
  own, CBAM is charged on EUR's imports and the rebate is paid on EUR's exports -- plus
  those of any --coalition members the run recorded in its meta, which share EUR's price.

  The per-flow rates are rebuilt with src/policy.py's compute_carbon_policy() from the
  cache's meta (carbon-price bound, export-subsidy pct, grey-supply source -> Steel-IQ
  emission factors, as in src/projection.py) and the scenario's flags (suffix _CBAM ->
  CBAM on, _EXPORTSUBSIDY -> rebate on), the same policy the solve used; the money
  accounting matches src/club/club_payoff.py (domestic_tax_component, cbam_revenue,
  subsidy_outlay). RES carries no carbon price, CBAM or rebate. Region colors, legend and
  tile labels come from run/plot_trade_mekko.py; tiles under 2% of the panel's gross
  total get no number.

How to run:
  python run/plot_carbon_revenue_mekko.py
  python run/plot_carbon_revenue_mekko.py --run-model green-grey-scrap
  python run/plot_carbon_revenue_mekko.py --cache <path.pkl> --year 2035

Inputs:
  Future cache from run_future_scenarios.py (scenarios_dfs[<scenario>].qsc_e / q_ij_e,
  meta); EU ETS price trajectory and Steel-IQ CO2 intensities from data/model_inputs.

Outputs:
  <cache folder>/../carbon_revenue_mekko/
    carbon_revenue_mekko_<scenario|all-scenarios>_<year>.png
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
from plot_production_share_mekko import (  # noqa: E402  (sibling scripts in run/)
    RUN_MODELS,
    TECH_ORDER,
    _long_path,
    _short_scenario,
    find_default_cache,
)
from plot_trade_mekko import (  # noqa: E402
    PINNED_REGION,
    REGION_HUES,
    draw_region_legend,
    label_tiles,
    region_color,
    set_region_palette_from_scenarios,
)
from src.policy import compute_carbon_policy  # noqa: E402
from src.projection import load_steel_iq_emission_factors  # noqa: E402

STREAMS = ["ets", "cbam", "rebate"]
STREAM_LABELS = {"ets": "EU ETS revenue", "cbam": "CBAM revenue", "rebate": "Export rebate"}
STREAM_STRIP_COLORS = {"ets": "#3C6E9E", "cbam": "#7FA7CC", "rebate": "#C0504D"}


def scenario_flags(key: str) -> dict:
    """carbon_tax / cbam / export_subsidy flags of a scenario key (see
    run_future_scenarios.py's scenario configs: _NO_CO2PRICE, _DOMESTIC_CO2PRICE, _CBAM,
    each optionally with _EXPORTSUBSIDY<pct>)."""
    return {
        "carbon_tax_enabled": "NO_CO2PRICE" not in key,
        "cbam_enabled": "CBAM" in key,
        "export_subsidy_enabled": "EXPORTSUBSIDY" in key,
    }


def emission_factors(meta: dict) -> tuple[dict | None, dict | None]:
    """Steel-IQ grey/scrap CO2 intensities the run used (src/projection.py), or (None,
    None) for --co2-int-src remind, which leaves compute_carbon_policy on A_7."""
    if meta.get("co2_int_source", ms.CO2_INT_SOURCE) != "steel-iq":
        return None, None
    region_set = meta.get("region_set", ms.REGION_SET)
    scenario = ms.steel_iq_co2_scenario(
        ms.resolve_grey_supply_scenario(meta.get("grey_supply_source", ms.GREY_SUPPLY_SOURCE_DEFAULT))
    )
    include_scrap = meta.get("run_model") == "green-grey-scrap"
    grey_ef = load_steel_iq_emission_factors(ms.resolve_grey_route_group(include_scrap), region_set, scenario)
    scrap_ef = load_steel_iq_emission_factors("scrap_eaf", region_set, scenario) if include_scrap else None
    return grey_ef, scrap_ef


def carbon_flows(scenario_dfs: dict, key: str, year: int, meta: dict, efs: tuple) -> pd.DataFrame:
    """Long table (stream, region, e, bn_eur): ETS by producing region, CBAM by origin,
    rebate by destination."""
    qsc_e = scenario_dfs["qsc_e"]
    qsc_e = qsc_e[qsc_e["year"] == year]
    q = scenario_dfs["q_ij_e"]
    q = q[(q["year"] == year) & (q["i"] != q["j"])]
    regions = sorted(set(qsc_e["region"]))
    grey_ef, scrap_ef = efs
    drivers = {
        **scenario_flags(key),
        "export_subsidy_pct": meta.get("export_subsidy_pct", 1.0),
        "carbon_price_bound": meta.get("carbon_price_bound"),
        "region_set": meta.get("region_set", ms.REGION_SET),
        "coalition": meta.get("coalition") or [],
    }
    if grey_ef:
        drivers["emission_factor"] = grey_ef
    if scrap_ef:
        drivers["emission_factor_scrap"] = scrap_ef
    cp, cbam, _, rebate, scrap = compute_carbon_policy(drivers, regions, None, year=year, scenario=key)
    # Per-tech (carbon price, CBAM, rebate) dicts; RES is carbon-exempt in the solver.
    policy = {"fossil": (cp, cbam, rebate),
              "scrap": (scrap["carbon_price"], scrap["cbam_matrix"], scrap["export_subsidy"])}

    # CBAM/rebate: the per-flow rates the solve actually charged (p_ij_e, every tech) when
    # the cache has them -- the only source that is right under an averaged CBAM basis
    # (--cbam-basis import_mix/production_mix, where RES pays too). Older caches without
    # p_ij_e fall back to the per-tech rates rebuilt above.
    charged = scenario_dfs.get("p_ij_e")
    if charged is not None and "year" in charged.columns:
        charged = charged[(charged["year"] == year) & (charged["i"] != charged["j"])]
    else:
        charged = None

    rows = []
    for tech, (tech_cp, tech_cbam, tech_rebate) in policy.items():
        prod = qsc_e[qsc_e["e"] == tech]
        for r, t in zip(prod["region"], prod["production_e"]):
            rows.append(("ets", r, tech, tech_cp.get(r, 0.0) * t))
        if charged is not None:
            continue
        flows = q[q["e"] == tech]
        for i, j, t in zip(flows["i"], flows["j"], flows["quantity_e"]):
            rows.append(("cbam", i, tech, tech_cbam.get((i, j), 0.0) * t))
            rows.append(("rebate", j, tech, tech_rebate.get((i, j), 0.0) * t))
    if charged is not None:
        for tech, i, j, t, cb, rb in zip(charged["e"], charged["i"], charged["j"], charged["quantity"],
                                         charged["p_cbam"], charged["p_rebate"]):
            rows.append(("cbam", i, tech, cb * t))
            rows.append(("rebate", j, tech, rb * t))
    df = pd.DataFrame(rows, columns=["stream", "region", "e", "eur"])
    df = df.groupby(["stream", "region", "e"], as_index=False)["eur"].sum()
    df["bn_eur"] = df["eur"] / 1e9
    return df[df["bn_eur"] > 1e-9].drop(columns="eur")


def stack_order(df: pd.DataFrame) -> list[str]:
    """EUR first, then regions by descending total across all streams."""
    totals = df.groupby("region")["bn_eur"].sum().sort_values(ascending=False)
    return ([PINNED_REGION] if PINNED_REGION in totals.index else []) + [r for r in totals.index if r != PINNED_REGION]


def draw_streams(ax, df: pd.DataFrame) -> list[tuple]:
    """Full-height column per stream, segments by (region, good); tile area = bn EUR."""
    stream_totals = df.groupby("stream")["bn_eur"].sum()
    gross = stream_totals.sum()
    order = stack_order(df)
    tiles = []
    x = 0.0
    for stream in STREAMS:
        total = stream_totals.get(stream, 0.0)
        if total <= 0:
            continue
        width = total / gross * 100
        sub = df[df["stream"] == stream].set_index(["region", "e"])["bn_eur"]
        top = gross
        for region in order:
            for tech in TECH_ORDER:
                value = sub.get((region, tech), 0.0)
                if value <= 0:
                    continue
                h = value / total * gross
                ax.add_patch(Rectangle((x, top - h), width, h, facecolor=region_color(region, tech),
                                       edgecolor="white", linewidth=0.8))
                tiles.append((x, top, width, h, value, tech))
                top -= h
        x += width
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return tiles


def draw_stream_strip(ax, df: pd.DataFrame) -> None:
    stream_totals = df.groupby("stream")["bn_eur"].sum()
    gross = stream_totals.sum()
    x = 0.0
    for stream in STREAMS:
        total = stream_totals.get(stream, 0.0)
        if total <= 0:
            continue
        width = total / gross * 100
        ax.barh(0, width, left=x, height=1, color=STREAM_STRIP_COLORS[stream], edgecolor="white", linewidth=1.5)
        label = f"{STREAM_LABELS[stream]}\n{total:,.1f} bn EUR"
        if width >= 22:
            ax.text(x + width / 2, 0, label, ha="center", va="center", fontsize=7, weight="bold", color="white")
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


def plot_scenarios(flows: dict[str, pd.DataFrame], title: str) -> plt.Figure:
    n = len(flows)
    y_max = max(df["bn_eur"].sum() for df in flows.values())
    fig = plt.figure(figsize=(3.0 * n + 3.0, 9.5))
    gs = fig.add_gridspec(2, n + 1, height_ratios=[24, 1.3], width_ratios=[3.0] * n + [2.0],
                          hspace=0.08, wspace=0.12)
    axes, all_tiles = [], []
    for k, (key, df) in enumerate(flows.items()):
        ax = fig.add_subplot(gs[0, k], sharey=axes[0] if axes else None)
        all_tiles.append((ax, draw_streams(ax, df), df["bn_eur"].sum()))
        ax.set_ylim(0, y_max * 1.02)
        s = df.groupby("stream")["bn_eur"].sum()
        net = s.get("ets", 0.0) + s.get("cbam", 0.0) - s.get("rebate", 0.0)
        ax.set_title(f"{_short_scenario(key)}\ngross {df['bn_eur'].sum():,.1f} | net {net:,.1f} bn EUR", fontsize=9.5)
        if k == 0:
            ax.set_ylabel("Carbon-policy money flows, gross (bn EUR)")
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        draw_stream_strip(fig.add_subplot(gs[1, k]), df)
        axes.append(ax)
    techs = [t for t in TECH_ORDER if any((df["e"] == t).any() for df in flows.values())]
    regions = [PINNED_REGION] + sorted(r for r in REGION_HUES if r != PINNED_REGION)
    draw_region_legend(fig.add_subplot(gs[0, n]), regions, techs)
    fig.suptitle(title, fontsize=11.5, weight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 1.25 / fig.get_figheight(), bottom=0.08)
    for ax, tiles, total in all_tiles:
        label_tiles(fig, ax, tiles, total, fmt="{:,.1f}")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-model", choices=sorted(RUN_MODELS), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache", default=None, help="Path to a future cache .pkl. Default: the default-configuration cache for --run-model/--year.")
    parser.add_argument("--output-dir", default=None, help="Output folder. Default: <cache folder>/../carbon_revenue_mekko/")
    args = parser.parse_args()

    cache_path = Path(args.cache) if args.cache else find_default_cache(args.run_model, args.year)
    if cache_path is None:
        raise SystemExit(f"No default {args.run_model} cache for {args.year} found; pass --cache.")
    with open(_long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    scenarios_dfs = fut.get("scenarios_dfs", {})
    set_region_palette_from_scenarios(scenarios_dfs)
    meta = fut.get("meta") or {}
    meta.setdefault("run_model", args.run_model)
    efs = emission_factors(meta)
    keys = [k for k in scenarios_dfs if scenario_flags(k)["carbon_tax_enabled"]]
    flows = {k: carbon_flows(scenarios_dfs[k], k, args.year, meta, efs) for k in keys}
    flows = {k: df for k, df in flows.items() if not df.empty}
    if not flows:
        raise SystemExit("No carbon-policy money flows in this cache (no carbon-priced scenario).")
    output_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent / "carbon_revenue_mekko"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cache: {cache_path.name}")

    subtitle = ("Column width = stream's share of gross flows; tile area = bn EUR. "
                "ETS by producer, CBAM by origin, rebate by destination; EUR on top")
    for key, df in flows.items():
        fig = plot_scenarios({key: df}, f"Carbon-policy revenue and rebates, {args.year} ({meta['run_model']}, {key})\n{subtitle}")
        out = output_dir / f"carbon_revenue_mekko_{key}_{args.year}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        table = df.pivot_table(index="region", columns=["stream", "e"], values="bn_eur", aggfunc="sum").fillna(0.0)
        print(f"\n{key} (bn EUR)\n{table.round(2).to_string()}\nSaved {out}")
    fig = plot_scenarios(flows, f"Carbon-policy revenue and rebates across scenarios, {args.year} ({meta['run_model']})\n{subtitle}")
    out = output_dir / f"carbon_revenue_mekko_all-scenarios_{args.year}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
