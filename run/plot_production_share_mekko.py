"""
plot_production_share_mekko.py — Proportional-area (Marimekko) chart of steel production by region and tech
=============================================================================

What this script does:
  For a future scenario and year, draws one band per region (top --top-n producers,
  plus EUR if it isn't among them, plus a "ROW" band aggregating everything else). Each
  band's thickness is proportional to the region's total production, and the band is
  split by production technology share (fossil / green, plus scrap for a
  green-grey-scrap cache), so every tile's area is proportional to Mt produced.

  Band order: EUR first, then the remaining named regions by descending production,
  ROW last.

  --orientation columns (default): x = cumulative production (Mt), y = tech share (%);
                                   EUR leftmost.
  --orientation rows:              y = cumulative production (Mt), x = tech share (%);
                                   EUR on top, ROW at the bottom.

  --all-scenarios additionally draws every scenario in the cache as its own chart, plus
  one combined figure with one panel per scenario (stacked vertically for columns, side
  by side for rows) on a shared Mt axis. Region selection and order are fixed from the
  reference scenario (--scenario) so panels stay comparable; band sizes are each
  scenario's own production, so they shift between panels. In the combined figure the
  region name and its production are written inside the band's fossil tile.

How to run:
  python run/plot_production_share_mekko.py
  python run/plot_production_share_mekko.py --orientation rows --top-n 6
  python run/plot_production_share_mekko.py --all-scenarios --top-n 6
  python run/plot_production_share_mekko.py --run-model green-grey-scrap --all-scenarios
  python run/plot_production_share_mekko.py --cache <path.pkl> --scenario CBAM

Inputs:
  Future cache from run_future_scenarios.py (scenarios_dfs[<scenario>].qsc_e). Default:
  the default-configuration cache for --year (co2price all, alpha historic, equal share
  mode, cal-FUTURE_BASE_CALIB_YEAR, DEFAULT_ELAS, CO2-MID, steel-iq, REGION_SET); the most
  recently modified match wins if several exist.

Outputs:
  <cache folder>/../production_share_mekko/ (e.g. outputs/output_no_cet/future/green_grey/production_share_mekko/)
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from config import model_settings as ms

PINNED_REGION = "EUR"
ROW_LABEL = "ROW"

# Same tech colors as src/viz_resource_shuffling_scrap.py.
TECH_COLORS = {"fossil": "#5A5D5A", "scrap": "#C7C9C7", "RES": "#91CDCD"}
TECH_LABELS = {"fossil": "Fossil (grey)", "scrap": "Scrap (EAF)", "RES": "Green (RES)"}
# Stacking order within a band, from the share axis' origin outward.
TECH_ORDER = ["fossil", "scrap", "RES"]
# Bands under this fraction of total production get a compact one-line label.
SMALL_BAND_FRACTION = 0.05
# Combined figure: in-band labels go in the fossil tile if it holds at least this share of
# the band, else in the band's largest tile; text color chosen for contrast with that tile.
MIN_LABEL_TILE_SHARE = 0.24
LABEL_TEXT_COLORS = {"fossil": "white", "scrap": "#222222", "RES": "#222222"}

RUN_MODELS = {
    # run_model -> (bundle folder, cache-key prefix; see run_future_scenarios._get_human_cache_key)
    "green-grey": ("green_grey", "green-grey"),
    "green-grey-scrap": ("green_grey_scrap", "grn-gry-scrp"),
}


def _long_path(path: Path) -> str:
    """Windows long-path-safe string for `path` (cache filenames can exceed MAX_PATH;
    see run_future_scenarios.py's `_long_path`)."""
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def find_default_cache(run_model: str, year: int) -> Path | None:
    """Most recently modified default-configuration cache for `run_model` and `year`."""
    bundle, prefix = RUN_MODELS[run_model]
    cache_dir = ms.model_output_root() / "future" / bundle / "cache"
    elas = ms.DEFAULT_ELAS
    # Default calibration price basis (and wedge settings) and, for the 3-tech model, the
    # default scrap cap -- the tags run_future_scenarios.py appends for its own defaults.
    tags = ms.calib_price_key_tag(ms.CALIB_PRICE_BASIS_DEFAULT, ms.PRICE_WEDGE_PATH_DEFAULT,
                                  False, 1.0, "mean", "mult")
    if run_model == "green-grey-scrap" and ms.SCRAP_CAP:
        tags += ms.SCRAP_CAP_KEY_TAG
    pattern = (
        f"{prefix}_all_hist_equal_*_{year}_cal-{str(ms.FUTURE_BASE_CALIB_YEAR)[-2:]}"
        f"_sdom{elas['sigma_dom']:.1f}_simp{elas['sigma_imp']:.1f}_stech{elas['sigma_tech']:.1f}"
        f"_CO2-MID_steel-iq_{ms.REGION_SET}{tags}.pkl"
    )
    candidates = sorted(cache_dir.glob(pattern), key=lambda p: os.stat(_long_path(p)).st_mtime, reverse=True)
    return candidates[0] if candidates else None


def resolve_scenario(scenario_keys, name: str) -> str:
    """Exact key, else the unique key ending in `name`, else the unique key containing it
    (so "CBAM" picks PkBudg1000_CBAM, not ..._CBAM_EXPORTSUBSIDY100)."""
    keys = list(scenario_keys)
    for matches in ([k for k in keys if k == name], [k for k in keys if k.endswith(name)], [k for k in keys if name in k]):
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"--scenario {name!r} is ambiguous among {matches}")
    raise ValueError(f"--scenario {name!r} matched none of {keys}")


def production_by_tech(scenario_dfs: dict, year: int) -> pd.DataFrame:
    """Region x tech production table (Mt) for one scenario."""
    qsc_e = scenario_dfs["qsc_e"]
    qsc_e = qsc_e[qsc_e["year"] == year]
    if qsc_e.empty:
        raise ValueError(f"No qsc_e rows for year {year}")
    table = qsc_e.pivot_table(index="region", columns="e", values="production_e_Mt", aggfunc="sum").fillna(0.0)
    techs = [t for t in TECH_ORDER if t in table.columns] + [t for t in table.columns if t not in TECH_ORDER]
    return table[techs]


def band_order(table: pd.DataFrame, top_n: int) -> list[str]:
    """Top `top_n` regions (EUR always included): EUR first, rest by descending production."""
    totals = table.sum(axis=1).sort_values(ascending=False)
    named = list(totals.index[:top_n])
    if PINNED_REGION in table.index and PINNED_REGION not in named:
        named.append(PINNED_REGION)
    order = [PINNED_REGION] if PINNED_REGION in named else []
    return order + [r for r in totals.index if r in named and r != PINNED_REGION]


def select_bands(table: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Rows of `table` in `order`, plus a ROW row summing every other region."""
    bands = table.loc[order].copy()
    rest = table.drop(index=order)
    if not rest.empty:
        bands.loc[ROW_LABEL] = rest.sum()
    return bands


def _spread(positions: list[float], min_gap: float, lo: float, hi: float) -> list[float]:
    """Positions moved apart to at least `min_gap`, as little as possible, kept in [lo, hi]
    (order preserved): a forward pass pushes right, a backward pass pulls back from `hi`."""
    out = list(positions)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + min_gap)
    if out and out[-1] > hi:
        out[-1] = hi
        for i in range(len(out) - 2, -1, -1):
            out[i] = min(out[i], out[i + 1] - min_gap)
    return [max(p, lo) for p in out]


# A band thinner than this (points, along the Mt axis) can't hold its label; the label then
# goes outside the axis on a leader line -- below it in "columns" mode, right of it in "rows"
# mode -- spread to OUTSIDE_LABEL_GAP_PT.
MIN_INSIDE_LABEL_PT = 11.0
OUTSIDE_LABEL_GAP_PT = 10.5
OUTSIDE_LABEL_FONTSIZE = 7.5


def _needs_outside(bands: pd.DataFrame, pt_per_unit: float) -> bool:
    """True if some band is too narrow for an inside/rotated label at `pt_per_unit`."""
    return bool((bands.sum(axis=1) * pt_per_unit < MIN_INSIDE_LABEL_PT).any())


def _needs_outside_at_length(bands: pd.DataFrame, length_in: float, axis_max: float | None = None) -> bool:
    """_needs_outside() before a figure exists, for an Mt axis `length_in` inches long."""
    return _needs_outside(bands, length_in * 72 / (axis_max or bands.values.sum()))


# Columns: extra figure height (inches) per panel for the outside labels below the axis.
OUTSIDE_LABEL_HEIGHT_IN = 1.2
# Rows: figure height when bands need it (vs. the default), and extra width per panel for the
# outside labels right of the axis.
ROWS_TALL_HEIGHT_IN = 18.0
OUTSIDE_LABEL_WIDTH_IN = 1.1


def _points_per_unit(ax, axis_max: float, orientation: str = "columns") -> float:
    """Points per Mt along the Mt axis (x for columns, y for rows) at the axes' current size."""
    fig = ax.get_figure()
    extent = ax.get_window_extent()
    length = extent.width if orientation == "columns" else extent.height
    return length * 72 / fig.dpi / axis_max


def _outside_labels(ax, mids: list[float], texts: list[str], axis_max: float, fontsize: float,
                    orientation: str = "columns") -> None:
    """Labels outside the axis (rotated below it for columns, right of it for rows), spread
    apart along the Mt axis, each on a leader line to its band."""
    if not mids:
        return
    gap = OUTSIDE_LABEL_GAP_PT / _points_per_unit(ax, axis_max, orientation)
    order = sorted(range(len(mids)), key=lambda i: mids[i])
    spread = _spread([mids[i] for i in order], gap, 0.0, axis_max)
    pos = [0.0] * len(mids)
    for i, p in zip(order, spread):
        pos[i] = p
    line = dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=0, shrinkB=1)
    for mid, p, text in zip(mids, pos, texts):
        if orientation == "columns":
            trans = ax.get_xaxis_transform()  # x in data, y in axes fraction
            ax.annotate(text, xy=(mid, 0.0), xycoords=trans, xytext=(p, -0.13), textcoords=trans,
                        rotation=90, ha="center", va="top", fontsize=fontsize, annotation_clip=False,
                        arrowprops=dict(line, connectionstyle="angle,angleA=90,angleB=0,rad=0"))
        else:
            trans = ax.get_yaxis_transform()  # x in axes fraction, y in data
            ax.annotate(text, xy=(1.0, mid), xycoords=trans, xytext=(1.06, p), textcoords=trans,
                        ha="left", va="center", fontsize=fontsize, annotation_clip=False,
                        arrowprops=dict(line, connectionstyle="angle,angleA=0,angleB=90,rad=0"))


def draw_bands(ax, bands: pd.DataFrame, orientation: str, label_mode: str, axis_max: float | None = None) -> None:
    """Draw one Marimekko onto `ax`.

    label_mode "ticks": region name, Mt, share of total and green share as axis tick labels.
    label_mode "inside": region name and Mt in white bold inside each band's fossil tile,
    leaving a plain numeric Mt axis (used for the combined multi-scenario figure).
    Bands too thin for their label (many named regions, e.g. ATLAS --top-n 20) get it outside
    the axis on a leader line instead: below it (columns) or right of it (rows). `axis_max`:
    the Mt axis' extent if wider than this panel's total (combined figure's shared axis).
    """
    totals = bands.sum(axis=1)
    shares = bands.div(totals, axis=0)
    grand_total = totals.sum()
    techs = list(bands.columns)
    green_col = "RES" if "RES" in techs else None
    pt_per_unit = _points_per_unit(ax, axis_max or grand_total, orientation)
    out_mids, out_texts = [], []

    # In "rows" mode the first band (EUR) goes on top, so it starts at the far end of the axis.
    start = 0.0 if orientation == "columns" else grand_total
    tick_pos, tick_labels, small_flags = [], [], []
    for region in bands.index:
        size = totals[region]
        lo = start if orientation == "columns" else start - size
        share_lo = 0.0
        for tech in techs:
            s = shares.at[region, tech] * 100
            if s <= 0:
                continue
            color = TECH_COLORS.get(tech, "#999999")
            if orientation == "columns":
                ax.bar(lo, s, width=size, bottom=share_lo, align="edge", color=color, edgecolor="white", linewidth=1.5)
            else:
                ax.barh(lo, s, height=size, left=share_lo, align="edge", color=color, edgecolor="white", linewidth=1.5)
            share_lo += s

        small = size / grand_total < SMALL_BAND_FRACTION
        mid = lo + size / 2
        too_thin = size * pt_per_unit < MIN_INSIDE_LABEL_PT
        # Ticks mode, columns: once any band needs an outside label, all thin (rotated) ones go
        # outside too, so they are spread as one set and can't collide with each other.
        if label_mode == "ticks" and orientation == "columns" and small and _needs_outside(bands, pt_per_unit):
            too_thin = True
        if too_thin:
            label = f"{region} {size:,.0f} Mt"
            if label_mode == "ticks" and green_col:
                label += f"  green {shares.at[region, green_col]:.1%}"
            out_mids.append(mid)
            out_texts.append(label)
        elif label_mode == "inside":
            # Label in the fossil tile, unless it's too thin to hold the text (e.g. EUR under a
            # CO2 price in green-grey-scrap), then in the band's largest tile instead.
            label_tech = "fossil" if "fossil" in techs else shares.loc[region].idxmax()
            if shares.at[region, label_tech] < MIN_LABEL_TILE_SHARE:
                label_tech = shares.loc[region].idxmax()
            tile_lo = shares.loc[region, techs[:techs.index(label_tech)]].sum() * 100
            tile_mid = tile_lo + shares.at[region, label_tech] * 100 / 2
            text = f"{region} {size:,.0f} Mt" if small else f"{region}\n{size:,.0f} Mt"
            xy = (mid, tile_mid) if orientation == "columns" else (tile_mid, mid)
            rotation = 90 if (small and orientation == "columns") else 0
            ax.text(*xy, text, color=LABEL_TEXT_COLORS.get(label_tech, "white"), weight="bold",
                    fontsize=8 if small else 9, ha="center", va="center", rotation=rotation)
        else:
            # Thin bands get a compact one-liner (rotated in "columns" mode, see below).
            sep = "  " if small else "\n"
            label = f"{region}{sep}{size:,.0f} Mt" + ("" if small else f" ({size / grand_total:.0%})")
            if green_col:
                label += f"{sep}green {shares.at[region, green_col]:.1%}"
            tick_pos.append(mid)
            tick_labels.append(label)
            small_flags.append(small)
        start = lo + size if orientation == "columns" else lo

    share_axis = ax.set_ylim if orientation == "columns" else ax.set_xlim
    share_axis(0, 100)
    if label_mode == "ticks":
        if orientation == "columns":
            ax.set_xlim(0, grand_total)
            ax.set_xticks(tick_pos, tick_labels, fontsize=9)
            tick_texts = ax.get_xticklabels()
        else:
            ax.set_ylim(0, grand_total)
            ax.set_yticks(tick_pos, tick_labels, fontsize=9)
            tick_texts = ax.get_yticklabels()
        for text, small in zip(tick_texts, small_flags):
            if small:
                text.set_fontsize(8)
                if orientation == "columns":
                    text.set_rotation(90)
                    text.set_verticalalignment("top")
    _outside_labels(ax, out_mids, out_texts, axis_max or grand_total, OUTSIDE_LABEL_FONTSIZE, orientation)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _tech_legend(fig, techs, **kwargs) -> None:
    handles = [Patch(color=TECH_COLORS.get(t, "#999999"), label=TECH_LABELS.get(t, t)) for t in reversed(techs)]
    fig.legend(handles=handles, ncol=len(techs), frameon=False, **kwargs)


QTY_LABEL = "Steel production (Mt, cumulative across regions)"
SHARE_LABEL = "Share of regional production (%)"


def plot_single(bands: pd.DataFrame, orientation: str, title: str) -> plt.Figure:
    if orientation == "columns":
        outside = _needs_outside_at_length(bands, 12 * 0.9)
        fig, ax = plt.subplots(figsize=(12, 7 + (OUTSIDE_LABEL_HEIGHT_IN if outside else 0.0)))
        if outside:  # fix the axes' final size first, so outside labels are spaced in final points
            fig.subplots_adjust(left=0.07, right=0.98)
    else:
        outside = _needs_outside_at_length(bands, 9 * 0.8)
        fig, ax = plt.subplots(figsize=(10 + OUTSIDE_LABEL_WIDTH_IN, ROWS_TALL_HEIGHT_IN) if outside else (10, 9))
        if outside:
            fig.subplots_adjust(left=0.22, right=0.86, top=0.94, bottom=0.05)
    draw_bands(ax, bands, orientation, label_mode="ticks")
    ax.set_xlabel(QTY_LABEL if orientation == "columns" else SHARE_LABEL)
    ax.set_ylabel(SHARE_LABEL if orientation == "columns" else QTY_LABEL)
    ax.legend(handles=[Patch(color=TECH_COLORS.get(t, "#999999"), label=TECH_LABELS.get(t, t)) for t in reversed(bands.columns)],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(bands.columns), frameon=False)
    if outside:  # title and legend bands in fixed inches on the taller figure
        height = fig.get_figheight()
        fig.suptitle(title, fontsize=12, weight="bold", y=1 - 0.05 / height, va="top")
        fig.tight_layout(rect=[0, 0, 1, 1 - 0.45 / height])
    else:
        fig.suptitle(title, fontsize=12, weight="bold")
        fig.tight_layout()
    return fig


def _short_scenario(key: str) -> str:
    return key.split("_", 1)[1] if key.startswith("PkBudg") and "_" in key else key


GLOBAL_TECH_NAMES = {"fossil": "grey", "scrap": "scrap", "RES": "green"}
# Global-bar segments narrower than this get no inside label (the text line below has all).
MIN_GLOBAL_LABEL_SHARE = 12.0


def draw_global_share_bar(ax, bands: pd.DataFrame) -> None:
    """One 0-100% bar of world production shares by tech, values written out underneath."""
    shares = bands.sum() / bands.values.sum() * 100
    lo = 0.0
    for tech, s in shares.items():
        if s <= 0:
            continue
        ax.barh(0, s, left=lo, height=1, color=TECH_COLORS.get(tech, "#999999"), edgecolor="white", linewidth=1.5)
        if s >= MIN_GLOBAL_LABEL_SHARE:
            ax.text(lo + s / 2, 0, f"{s:.1f}%", ha="center", va="center", fontsize=8, weight="bold",
                    color=LABEL_TEXT_COLORS.get(tech, "white"))
        lo += s
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    parts = "  ".join(f"{GLOBAL_TECH_NAMES.get(t, t)} {s:.1f}%" for t, s in shares.items())
    ax.set_xlabel(f"Global production share:\n{parts}", fontsize=8)


def plot_combined(bands_by_scenario: dict[str, pd.DataFrame], orientation: str, title: str) -> plt.Figure:
    """One panel per scenario on a shared Mt axis: stacked vertically (columns) or side by side (rows)."""
    n = len(bands_by_scenario)
    qty_max = max(b.values.sum() for b in bands_by_scenario.values())
    if orientation == "columns":
        extra = OUTSIDE_LABEL_HEIGHT_IN if any(_needs_outside_at_length(b, 13 * 0.9, qty_max) for b in bands_by_scenario.values()) else 0.0
        fig, axes = plt.subplots(n, 1, figsize=(13, (2.5 + extra) * n + 1.2), sharex=True, squeeze=False)
        if extra:
            fig.subplots_adjust(left=0.06, right=0.98)
    else:
        # Second, detached row: one global-share bar under each scenario panel (a share of
        # world production, so deliberately not on the Mt axis).
        # Many named regions (ATLAS): a taller figure so thin bands keep a readable height, and
        # room right of each panel for the labels of bands still too thin.
        outside = any(_needs_outside_at_length(b, 10 * 0.75, qty_max) for b in bands_by_scenario.values())
        fig_h = ROWS_TALL_HEIGHT_IN if outside else 10
        panel_w = 3.3 + (OUTSIDE_LABEL_WIDTH_IN if outside else 0.0)
        fig, all_axes = plt.subplots(2, n, figsize=(panel_w * n + 1.2, fig_h), squeeze=False, sharey="row",
                                     gridspec_kw={"height_ratios": [24 * fig_h / 10, 1], "hspace": 0.16 * 10 / fig_h,
                                                  "wspace": 0.45 if outside else 0.2})
        for ax_g, bands in zip(all_axes[1], bands_by_scenario.values()):
            draw_global_share_bar(ax_g, bands)
        all_axes[1, 0].set_ylabel("World", rotation=0, ha="right", va="center", fontsize=9)
        axes = all_axes[0]
    axes = axes.flatten()

    for ax, (key, bands) in zip(axes, bands_by_scenario.items()):
        draw_bands(ax, bands, orientation, label_mode="inside", axis_max=qty_max)
        if orientation == "columns":
            ax.set_xlim(0, qty_max)
            ax.set_title(_short_scenario(key), fontsize=10, loc="left")
            ax.set_ylabel("Share (%)", fontsize=9)
            ax.set_yticks([0, 50, 100])
        else:
            ax.set_ylim(0, qty_max)
            ax.set_title(_short_scenario(key), fontsize=10)
            ax.set_xlabel("Share of regional production (%)", fontsize=9)
            ax.set_xticks([0, 50, 100])
    if orientation == "columns":
        axes[-1].set_xlabel(QTY_LABEL)
    else:
        axes[0].set_ylabel(QTY_LABEL)

    techs = list(next(iter(bands_by_scenario.values())).columns)
    # Reserve fixed inches (not a fraction) for the two-line title + legend, so both
    # orientations' figure heights leave them clear of each other and the panels.
    height = fig.get_figheight()
    fig.suptitle(title, fontsize=12, weight="bold", y=1 - 0.05 / height, va="top")
    fig.tight_layout(rect=[0, 0, 1, 1 - 1.05 / height])
    _tech_legend(fig, techs, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.62 / height))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-model", choices=sorted(RUN_MODELS), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache", default=None, help="Path to a future cache .pkl. Default: the default-configuration cache for --run-model/--year.")
    parser.add_argument("--scenario", default="NO_CO2PRICE", help="Scenario to plot (exact key or unique suffix/substring, default NO_CO2PRICE). With --all-scenarios, the reference that fixes region selection and order.")
    parser.add_argument("--all-scenarios", action="store_true", help="Plot every scenario in the cache individually, plus a combined multi-panel figure.")
    parser.add_argument("--top-n", type=int, default=5, help="Number of named regions by production (EUR is always added); the rest form ROW.")
    parser.add_argument("--orientation", choices=["columns", "rows"], default="columns")
    parser.add_argument("--output-dir", default=None, help="Output folder. Default: <cache folder>/../production_share_mekko/")
    parser.add_argument("--suffix", default="", help="Appended to every output filename as _<suffix> (e.g. a tag marking a run variant). Default: none.")
    args = parser.parse_args()

    cache_path = Path(args.cache) if args.cache else find_default_cache(args.run_model, args.year)
    if cache_path is None:
        raise SystemExit(f"No default {args.run_model} cache for {args.year} found; pass --cache.")
    with open(_long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    scenarios_dfs = fut.get("scenarios_dfs", {})
    run_model = (fut.get("meta") or {}).get("run_model", args.run_model)
    policy = ms.cbam_basis_title(fut.get("meta") or {})

    ref_key = resolve_scenario(scenarios_dfs, args.scenario)
    order = band_order(production_by_tech(scenarios_dfs[ref_key], args.year), args.top_n)
    keys = list(scenarios_dfs) if args.all_scenarios else [ref_key]
    bands_by_scenario = {k: select_bands(production_by_tech(scenarios_dfs[k], args.year), order) for k in keys}

    output_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent / "production_share_mekko"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.year}_{args.orientation}_top{args.top_n}" + (f"_{args.suffix}" if args.suffix else "")
    print(f"Cache: {cache_path.name}")

    for key, bands in bands_by_scenario.items():
        title = (
            f"Steel production by region and technology, {args.year} ({run_model}, {key})\n"
            f"{policy}; tile area proportional to production (Mt)"
        )
        fig = plot_single(bands, args.orientation, title)
        out = output_dir / f"production_share_mekko_{key}_{suffix}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n{key}\n{bands.assign(total=bands.sum(axis=1)).round(1).to_string()}\nSaved {out}")

    if args.all_scenarios:
        title = (
            f"Steel production by region and technology across scenarios, {args.year} ({run_model})\n"
            f"{policy}; tile area proportional to production (Mt); regions and order fixed from {_short_scenario(ref_key)}"
        )
        fig = plot_combined(bands_by_scenario, args.orientation, title)
        out = output_dir / f"production_share_mekko_all-scenarios_{suffix}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
