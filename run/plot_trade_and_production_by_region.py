"""
plot_trade_and_production_by_region.py — Total imports, exports, and production per region
=============================================================================

What this script does:
  Combines run_history_validation.py's calibration cache (historical, observed +
  model-simulated) with a future cache from run_future_scenarios.py into one figure:
  one panel per region, each showing total imports/exports (left axis) and total
  production/demand (right axis, independent scale) over time. The model's total
  imports/exports run as one dashed line through the historical fit and the projection
  (like production and demand). For the projected period, imports/exports are
  additionally split by technology -- fossil (grey), RES (green) and, in a
  green-grey-scrap cache, scrap -- since BACI's historical trade data has no such
  split to show for the observed period.

  Defaults to a --run-model green-grey --green-grey-share-mode single-fossil cache
  (the CES-nest model with RES forced to zero everywhere -- real A_11d supply
  curves, full unscaled demand). Pass --future-cache to point at a different cache,
  e.g. one from the older --run-model single-fossil legacy path (BF_BOF_Share-scaled
  demand, isoelastic supply) -- the aggregate q_ij/qsc/qdc tables this script reads
  are schema-compatible with both, since a green-grey cache with RES pinned to zero
  has aggregate totals identical to its fossil-only per-tech totals. Note that this
  default cache makes the fossil/RES trade split trivial (all fossil, RES == 0) --
  point --future-cache at a real two-tech green-grey run to see a non-trivial split
  (the script warns at runtime if it detects RES is zero everywhere). Technologies
  that are zero everywhere in the projection are not drawn.

  --good plastics works the same way: plastics runs are always green-grey
  single-fossil (fossil only, --co2price none), so the projected trade is shown as the
  fossil series alone, and the default scenario falls back to the cache's sole key.

How to run:
  python run/plot_trade_and_production_by_region.py
  python run/plot_trade_and_production_by_region.py --good plastics
  python run/plot_trade_and_production_by_region.py --future-scenario CBAM --region-set REMIND

Inputs:
  Future cache:      most recently modified green-grey single-fossil-override cache under
                      outputs/<variant>/future[_<good>]/green_grey/cache/ for --calib-price-basis
                      (default: Option 2, mix_adjusted, '_pb-mixw' caches) and, if given,
                      --region-set, unless --future-cache is given
                      (scenarios_dfs[<matched scenario>].q_ij / .q_ij_e / .qsc / .qdc)
  Validation cache: outputs/<variant>/<ms.validation_subdir(...)>/full_results_cache*.pkl
                      (dfs.q_fixed, dfs.qsc_fixed), paired with the future cache via its
                      recorded region_set / good / elasticity_profile (meta), unless
                      --validation-cache, --region-set or --elasticity-profile is given.

Calibration price basis: the validation cache is always calibrated at observed unit values
(run_history_validation.py has no price-basis option); the projection is calibrated at
its cache's calib_price_basis (Option 2 = mix_adjusted recalibrates the calibration year at
run time). The historical and projected model lines therefore come from different
calibrations whenever the projection basis is not unit_value; the figure title states both.
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from config import model_settings as ms

MODEL_VARIANT = ms.MODEL_VARIANT_DEFAULT

# Okabe-Ito colorblind-safe hues, fixed order (imports, exports, production, demand).
COLOR_IMPORTS = "#0072B2"
COLOR_EXPORTS = "#D55E00"
COLOR_PRODUCTION = "#009E73"
COLOR_DEMAND = "#CC79A7"

# Same fossil/RES colors and labels as run/plot_production_share_mekko.py and
# src/viz_resource_shuffling_scrap.py, so grey/green mean the same thing across every
# trade-and-production figure in this repo.
TECH_COLOR = {"fossil": "#5A5D5A", "scrap": "#C7C9C7", "RES": "#91CDCD"}
TECH_LABEL = {"fossil": "Fossil (grey)", "scrap": "Scrap (EAF)", "RES": "Green (RES)"}


def _long_path(path: Path) -> str:
    """Windows long-path-safe string for `path` (see run_future_scenarios.py's `_long_path`
    for the full rationale -- cache filenames under this repo's output layout encode every
    CLI switch for provenance and can exceed Windows' 260-char MAX_PATH)."""
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def green_grey_cache_dir(good: str) -> Path:
    """Green-grey cache folder for `good`. Steel stays at the historical future/ path;
    other goods get their own future_<good>/ tree (mirrors run_future_scenarios.py)."""
    future_subdir = "future" if good == "steel" else f"future_{good}"
    return ms.model_output_root(MODEL_VARIANT) / future_subdir / "green_grey" / "cache"


def _has_price_tag(stem: str, price_tag: str) -> bool:
    """True if a cache stem carries exactly this calibration-price tag ("" = unit_value, untagged)."""
    if not price_tag:
        return "_pb-" not in stem
    return stem.endswith(price_tag) or f"{price_tag}_" in stem


def find_latest_green_grey_single_fossil_cache(cache_dir: Path, region_set: str | None = None,
                                               price_tag: str | None = None) -> Path | None:
    """Most recently modified green-grey --green-grey-share-mode single-fossil cache
    under `cache_dir`, if any (filename pattern: green-grey_<co2price>_<alpha>_single-fossil_...pkl,
    see run_future_scenarios.py's _get_human_cache_key; older caches carry an extra
    future_results_cache_ prefix and are matched too). `region_set` / `price_tag` (see
    ms.calib_price_key_tag), when given, keep only caches for that region set / calibration
    price basis."""
    if not cache_dir.exists():
        return None
    candidates = sorted(
        (p for p in cache_dir.glob("*green-grey_*_single-fossil_*.pkl")
         if (region_set is None or f"_{region_set}" in p.stem)
         and (price_tag is None or _has_price_tag(p.stem, price_tag))),
        key=lambda p: os.stat(_long_path(p)).st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_validation_totals(cache_path: Path):
    """Return (regions, hist_exp, hist_imp, hist_prod, hist_demand) from a validation cache.

    hist_exp/hist_imp/hist_prod are DataFrames with columns [region, year, sim_*, obs_*],
    values in Mt (converted from the cache's tonnes). The validation cache carries no
    direct total-demand series, so it's derived from the regional mass balance
    (production = domestic consumption of domestic production + exports):
    hist_demand = production - exports + imports (total demand, domestic + imported),
    applied separately to the sim and obs columns so each stays internally consistent.
    """
    with open(_long_path(cache_path), "rb") as fh:
        val = pickle.load(fh)
    regions = sorted(val["regions"])
    q_fixed = val["dfs"]["q_fixed"]  # i, j, sim_q, obs_q, t (tonnes)
    qsc_fixed = val["dfs"]["qsc_fixed"]  # i, sim_qsc, obs_qsc, t (tonnes)

    hist_exp = q_fixed.groupby(["i", "t"])[["sim_q", "obs_q"]].sum().reset_index()
    hist_exp = hist_exp.rename(columns={"i": "region", "t": "year"})
    hist_imp = q_fixed.groupby(["j", "t"])[["sim_q", "obs_q"]].sum().reset_index()
    hist_imp = hist_imp.rename(columns={"j": "region", "t": "year"})
    for df_ in (hist_exp, hist_imp):
        df_["sim_q"] /= 1e6
        df_["obs_q"] /= 1e6

    hist_prod = qsc_fixed.rename(columns={"i": "region", "t": "year"}).copy()
    hist_prod["sim_qsc"] /= 1e6
    hist_prod["obs_qsc"] /= 1e6

    hist_demand = hist_prod.merge(hist_exp, on=["region", "year"], suffixes=("", "_exp")).merge(
        hist_imp, on=["region", "year"], suffixes=("", "_imp")
    )
    hist_demand["sim_qdc"] = hist_demand["sim_qsc"] - hist_demand["sim_q"] + hist_demand["sim_q_imp"]
    hist_demand["obs_qdc"] = hist_demand["obs_qsc"] - hist_demand["obs_q"] + hist_demand["obs_q_imp"]
    hist_demand = hist_demand[["region", "year", "sim_qdc", "obs_qdc"]]
    return regions, hist_exp, hist_imp, hist_prod, hist_demand


def resolve_scenario_key(scenarios_dfs: dict, scenario_substring: str | None, cache_path: Path) -> str:
    """Scenario key in `scenarios_dfs` matching `scenario_substring` (must be unique).

    With no substring given: the unique NO_CO2PRICE key, else the cache's sole key
    (e.g. a --co2price none cache -- always the case for plastics -- whose single
    scenario key carries no CO2 suffix at all).
    """
    keys = sorted(scenarios_dfs)
    if scenario_substring is None:
        matches = [key for key in keys if "NO_CO2PRICE" in key] or keys
        if len(matches) != 1:
            raise ValueError(f"No --future-scenario given and no unique default (NO_CO2PRICE or sole key) among {keys} in {cache_path}; pass --future-scenario")
        return matches[0]
    matches = [key for key in keys if scenario_substring in key]
    if not matches:
        raise ValueError(f"--future-scenario {scenario_substring!r} matched none of {keys} in {cache_path}")
    if len(matches) > 1:
        raise ValueError(f"--future-scenario {scenario_substring!r} matched multiple scenarios {matches} in {cache_path}; be more specific")
    return matches[0]


def load_future_totals(cache_path: Path, scenario_substring: str | None):
    """Return (scenario_key, fut_exp, fut_imp, fut_prod, fut_demand, fut_exp_tech,
    fut_imp_tech, meta) from a future cache (green-grey with RES pinned to zero, by
    default, or the older single-tech legacy cache).

    Domestic (i == j) bilateral flows are excluded before aggregating. Values already
    in Mt (the future cache carries quantity_Mt / production_Mt / q_tot_Mt alongside raw
    tonnes). fut_demand is the model's own total-demand variable (qdc), read directly,
    unlike the validation cache where it's derived.

    fut_exp_tech/fut_imp_tech are the same exports/imports split by technology (column
    "e" == "fossil"/"RES", values in "quantity_e_Mt") from q_ij_e -- there is no
    historical counterpart to this (BACI's observed trade isn't broken down by
    technology), so the fossil/RES split only exists for the projected period.
    """
    with open(_long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    scenarios_dfs = fut.get("scenarios_dfs", {})
    scenario_key = resolve_scenario_key(scenarios_dfs, scenario_substring, cache_path)

    q_ij = scenarios_dfs[scenario_key]["q_ij"]
    q_ij = q_ij[q_ij["i"] != q_ij["j"]]
    fut_exp = q_ij.groupby(["i", "year"])["quantity_Mt"].sum().reset_index().rename(columns={"i": "region"})
    fut_imp = q_ij.groupby(["j", "year"])["quantity_Mt"].sum().reset_index().rename(columns={"j": "region"})

    q_ij_e = scenarios_dfs[scenario_key].get("q_ij_e")
    if q_ij_e is not None and not q_ij_e.empty:
        q_ij_e = q_ij_e[q_ij_e["i"] != q_ij_e["j"]]
        fut_exp_tech = q_ij_e.groupby(["i", "year", "e"])["quantity_e_Mt"].sum().reset_index().rename(columns={"i": "region"})
        fut_imp_tech = q_ij_e.groupby(["j", "year", "e"])["quantity_e_Mt"].sum().reset_index().rename(columns={"j": "region"})
    else:
        fut_exp_tech = pd.DataFrame(columns=["region", "year", "e", "quantity_e_Mt"])
        fut_imp_tech = pd.DataFrame(columns=["region", "year", "e", "quantity_e_Mt"])

    qsc = scenarios_dfs[scenario_key]["qsc"]
    fut_prod = qsc.rename(columns={"i": "region"})[["region", "year", "production_Mt"]]

    qdc = scenarios_dfs[scenario_key]["qdc"]
    fut_demand = qdc.rename(columns={"i": "region"})[["region", "year", "q_tot_Mt"]]

    return scenario_key, fut_exp, fut_imp, fut_prod, fut_demand, fut_exp_tech, fut_imp_tech, fut.get("meta", {}) or {}


def plot_trade_and_production(regions, hist_exp, hist_imp, hist_prod, hist_demand, fut_exp, fut_imp, fut_prod, fut_demand, fut_exp_tech, fut_imp_tech, title: str) -> plt.Figure:
    n = len(regions)
    ncols = 3
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows), sharex=True)
    axes = axes.flatten()

    # Only draw technologies with any projected trade (plastics and single-fossil steel
    # caches have RES == 0 everywhere, which would otherwise add flat zero lines).
    techs = [
        tech for tech in TECH_COLOR
        if fut_imp_tech.loc[fut_imp_tech["e"] == tech, "quantity_e_Mt"].abs().sum()
        + fut_exp_tech.loc[fut_exp_tech["e"] == tech, "quantity_e_Mt"].abs().sum() > 0
    ]

    first_twin_ax = None
    for ax, region in zip(axes, regions):
        he = hist_exp[hist_exp["region"] == region].sort_values("year")
        hi = hist_imp[hist_imp["region"] == region].sort_values("year")
        hp = hist_prod[hist_prod["region"] == region].sort_values("year")
        fp = fut_prod[fut_prod["region"] == region].sort_values("year")
        hd = hist_demand[hist_demand["region"] == region].sort_values("year")
        fd = fut_demand[fut_demand["region"] == region].sort_values("year")

        fi = fut_imp[fut_imp["region"] == region].sort_values("year")
        fe = fut_exp[fut_exp["region"] == region].sort_values("year")

        ax.plot(hi["year"], hi["obs_q"], color=COLOR_IMPORTS, linestyle="-", marker="o", markersize=4, linewidth=1.6, label="Imports (observed)")
        ax.plot(he["year"], he["obs_q"], color=COLOR_EXPORTS, linestyle="-", marker="o", markersize=4, linewidth=1.6, label="Exports (observed)")
        # Model totals: historical fit continued by the projection in one dashed line, as for
        # production and demand on the right axis.
        ax.plot(list(hi["year"]) + list(fi["year"]), list(hi["sim_q"]) + list(fi["quantity_Mt"]),
                color=COLOR_IMPORTS, linestyle="--", linewidth=1.6, label="Imports, total (model: validation + projection)")
        ax.plot(list(he["year"]) + list(fe["year"]), list(he["sim_q"]) + list(fe["quantity_Mt"]),
                color=COLOR_EXPORTS, linestyle="--", linewidth=1.6, label="Exports, total (model: validation + projection)")

        # Split by technology for the projected period only -- BACI's historical trade isn't
        # observed by technology, so there's no historical counterpart to fork these from
        # (see load_future_totals's docstring). Technologies with no projected trade are skipped.
        for tech in techs:
            color = TECH_COLOR[tech]
            ti = fut_imp_tech[(fut_imp_tech["region"] == region) & (fut_imp_tech["e"] == tech)].sort_values("year")
            te = fut_exp_tech[(fut_exp_tech["region"] == region) & (fut_exp_tech["e"] == tech)].sort_values("year")
            if not (fut_imp_tech["e"] == tech).any():
                continue
            ax.plot(ti["year"], ti["quantity_e_Mt"], color=color, linestyle="-", linewidth=1.6,
                    label=f"Imports, {TECH_LABEL[tech]} (projection)")
            ax.plot(te["year"], te["quantity_e_Mt"], color=color, linestyle="--", linewidth=1.6,
                    label=f"Exports, {TECH_LABEL[tech]} (projection)")

        ax.axvline(hi["year"].max() + 0.5, color="gray", linestyle=":", linewidth=1, alpha=0.6)
        ax.set_title(region, fontsize=11, weight="bold")
        ax.grid(True, alpha=0.25)
        ax.set_ylabel("Trade (Mt)")
        ax.set_ylim(bottom=0)

        # Secondary axis: production and total demand, independent scale from trade (Mt in
        # both, but very different magnitude for large producers -- see the script
        # docstring / chat notes on why this is a deliberate dual-axis choice, not the
        # single-axis default). Production and demand share this axis because they are
        # naturally the same order of magnitude (demand ~= production - exports + imports),
        # unlike trade vs. production for a large net exporter/importer.
        ax2 = ax.twinx()
        ax2.plot(hp["year"], hp["obs_qsc"], color=COLOR_PRODUCTION, linestyle="-", marker="s", markersize=4, linewidth=1.4, label="Production (observed)")
        model_prod_years = list(hp["year"]) + list(fp["year"])
        model_prod_vals = list(hp["sim_qsc"]) + list(fp["production_Mt"])
        ax2.plot(model_prod_years, model_prod_vals, color=COLOR_PRODUCTION, linestyle="--", linewidth=1.4, label="Production (model: validation + projection)")

        ax2.plot(hd["year"], hd["obs_qdc"], color=COLOR_DEMAND, linestyle="-", marker="^", markersize=4, linewidth=1.4, label="Demand (observed, derived)")
        model_dem_years = list(hd["year"]) + list(fd["year"])
        model_dem_vals = list(hd["sim_qdc"]) + list(fd["q_tot_Mt"])
        ax2.plot(model_dem_years, model_dem_vals, color=COLOR_DEMAND, linestyle="--", linewidth=1.4, label="Demand (model: validation + projection)")

        ax2.set_ylabel("Production & demand (Mt)")
        ax2.set_ylim(bottom=0)
        if first_twin_ax is None:
            first_twin_ax = ax2

    for ax in axes[n:]:
        ax.axis("off")

    trade_handles, trade_labels = axes[0].get_legend_handles_labels()
    prod_handles, prod_labels = first_twin_ax.get_legend_handles_labels()
    # Title and legend bands in fixed inches, so they stay tight for any number of region rows.
    height = fig.get_figheight()
    fig.legend(trade_handles + prod_handles, trade_labels + prod_labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=13, weight="bold", y=1 - 0.1 / height)
    fig.tight_layout(rect=[0, 1.5 / height, 1, 1 - 1.0 / height])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--good", choices=ms.GOODS, default="steel", help="Traded good to plot (default: steel).")
    parser.add_argument("--region-set", choices=ms.REGION_SETS, default=None, help="Region set of the future and validation caches. Default: any for the future cache, then its recorded region_set (meta), else the configured default.")
    parser.add_argument("--elasticity-profile", default=None,
                        help="Elasticity profile whose validation cache to read (validation__<profile>/ for "
                             "profiles that change a calibration elasticity, see ms.validation_subdir). "
                             "Default: the future cache's recorded elasticity_profile (meta), else 'default'.")
    parser.add_argument("--validation-cache", default=None, help="Path to a full_results_cache*.pkl from run_history_validation.py. Default: the one matching the future cache's region_set / good / elasticity profile (meta).")
    parser.add_argument("--calib-price-basis", choices=ms.CALIB_PRICE_BASES, default=None,
                        help=f"Calibration price basis of the default future cache (default: {ms.CALIB_PRICE_BASIS_DEFAULT} "
                             "for goods with supply curves, else unit_value). Ignored when --future-cache is given.")
    parser.add_argument("--price-wedge-path", default=ms.PRICE_WEDGE_PATH_DEFAULT,
                        help="'mix_adjusted' wedge path of the default future cache (default: constant). Ignored when --future-cache is given.")
    parser.add_argument("--future-cache", default=None, help="Path to a future cache from run_future_scenarios.py. Default: most recently modified green-grey --green-grey-share-mode single-fossil cache under outputs/<variant>/future[_<good>]/green_grey/cache for --calib-price-basis (and --region-set, if given).")
    parser.add_argument("--future-scenario", default=None, help="Substring to pick a scenario key from the future cache (default: the NO_CO2PRICE key, else the cache's sole key -- e.g. a --co2price none cache, always the case for plastics; also try DOMESTIC_CO2PRICE, CBAM, or the bare PkBudg scenario name, e.g. PkBudg1000).")
    parser.add_argument("--output", default=None, help="Output PNG path. Default: outputs/<variant>/future[_<good>]/green_grey/total_imports_exports_production_by_region_<scenario><price tag>.png")
    args = parser.parse_args()
    # Mirrors run_future_scenarios.py: goods without supply cost curves (plastics) always
    # run at the observed unit value, so their caches carry no price-basis tag.
    if args.calib_price_basis is None:
        args.calib_price_basis = (ms.CALIB_PRICE_BASIS_DEFAULT if ms.good_has_supply_curves(args.good)
                                  else "unit_value")

    cache_dir = green_grey_cache_dir(args.good)
    price_tag = ms.calib_price_key_tag(args.calib_price_basis, args.price_wedge_path)
    future_cache_path = Path(args.future_cache) if args.future_cache else find_latest_green_grey_single_fossil_cache(
        cache_dir, args.region_set, price_tag)
    if future_cache_path is None:
        raise SystemExit(
            f"No green-grey single-fossil-override cache for calibration price basis "
            f"{args.calib_price_basis}" + (f" and region set {args.region_set}" if args.region_set else "")
            + f" found under {cache_dir}; run "
            f"`run_future_scenarios.py --good {args.good} --run-model green-grey --green-grey-share-mode single-fossil --model` "
            "first, or pass --future-cache."
        )
    print(f"Future cache:     {future_cache_path}")

    scenario_key, fut_exp, fut_imp, fut_prod, fut_demand, fut_exp_tech, fut_imp_tech, meta = load_future_totals(future_cache_path, args.future_scenario)
    print(f"Scenario:         {scenario_key}")

    # Pair the historic side with the validation cache the future cache was actually built
    # against: run_future_scenarios.py records region_set / good / elasticity_profile in meta.
    cache_good = meta.get("good")
    if cache_good is not None and cache_good != args.good:
        print(f"  [WARN] --good={args.good} but the future cache was built for good={cache_good} ({future_cache_path.name}).")
    good = cache_good or args.good
    if args.validation_cache:
        validation_cache_path = Path(args.validation_cache)
    else:
        region_set = args.region_set or meta.get("region_set") or ms.REGION_SET
        elasticity_profile = args.elasticity_profile or meta.get("elasticity_profile") or "default"
        validation_cache_path = (
            ms.model_output_root(MODEL_VARIANT)
            / ms.validation_subdir(region_set, elasticity_profile, good=good)
            / ms.validation_cache_filename(region_set)
        )
    print(f"Validation cache: {validation_cache_path}")

    regions, hist_exp, hist_imp, hist_prod, hist_demand = load_validation_totals(validation_cache_path)

    if good == "steel" and fut_imp_tech.loc[fut_imp_tech["e"] == "RES", "quantity_e_Mt"].sum() == 0:
        print(
            "  [WARN] RES imports/exports are zero everywhere in this cache -- likely a "
            "--green-grey-share-mode single-fossil cache (this script's default). Pass "
            "--future-cache pointing at a real two-tech green-grey run to see a non-trivial "
            "fossil/RES split."
        )

    scenario_label = args.future_scenario or ("NO_CO2PRICE" if "NO_CO2PRICE" in scenario_key else scenario_key)
    out_tag = ms.calib_price_key_tag(meta.get("calib_price_basis", "unit_value"), meta.get("price_wedge_path"))
    output_path = Path(args.output) if args.output else (
        cache_dir.parent / f"total_imports_exports_production_by_region_{scenario_label}{out_tag}.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_model = meta.get("run_model", "?")
    share_mode = meta.get("green_grey_share_mode")
    run_desc = f"{run_model} projection" + (f", share-mode={share_mode}" if share_mode else "")
    # Caches written before the price-basis option existed carry no calib_price_basis: unit_value.
    fut_basis = meta.get("calib_price_basis", "unit_value")
    if fut_basis == "mix_adjusted":
        fut_basis += f", wedge {meta.get('price_wedge_path', ms.PRICE_WEDGE_PATH_DEFAULT)}"
    title = (
        f"Total {good} imports, exports, production, and demand by region\n"
        f"Historical (validation cache, calibrated at unit_value prices) + {run_desc} ({scenario_key}, "
        f"calibrated at {fut_basis} prices)\n"
        "Left axis: trade (Mt), total and, for the projection, split by technology. "
        "Right axis (independent scale): production & demand (Mt)."
    )
    fig = plot_trade_and_production(regions, hist_exp, hist_imp, hist_prod, hist_demand, fut_exp, fut_imp,
                                    fut_prod, fut_demand, fut_exp_tech, fut_imp_tech, title)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
