"""
src/viz_sweep_common.py — Shared "sweep" plotting utilities
=============================================================

Small, dependency-light helpers reused by every script that renders a
"x-axis = swept configuration, one point per region" comparison chart:
`run/visualize_calib_year_trade_sweep.py`, `run/analyze_policy_sensitivity.py`,
and the sweep-mode additions to `src/viz_carbon_accounting.py` /
`src/viz_resource_shuffling.py`.

Originally defined only in `run/visualize_calib_year_trade_sweep.py`; extracted
here once a second and third consumer needed the identical chart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
if str(_root / "run") not in sys.path:
    sys.path.insert(0, str(_root / "run"))

from config import model_settings as ms


def resolve_cache_path(
    cache_dir: Path, calib_year: str, elasticity_profile: str, *,
    run_model: str, co2price_mode: str, alpha_green: str, green_grey_share_mode: str,
    projection_years: list[int], export_subsidy: bool = False, export_subsidy_pct: float = 1.0,
    scenario_pkbudg: str = "both", carbon_price_bound: str = "MID",
    grey_supply_source: str | None = None, region_set: str | None = None,
) -> Path:
    """Deterministic cache path for one (calib_year, elasticity_profile) config.

    Shared by every sweep-comparison script so the filename format only has to
    stay in sync with `run/run_future_scenarios.py::_get_human_cache_key` in
    one place (see run/analyze_policy_sensitivity.py and
    run/visualize_calib_year_trade_sweep.py, which predate this shared copy
    and keep their own near-identical local versions).

    `region_set` defaults to config.model_settings.REGION_SET ("REMIND") if not given,
    matching _get_human_cache_key's own default -- pass it explicitly to resolve an
    ATLAS-mode run's cache path.
    """
    from run_future_scenarios import _get_human_cache_key

    elasticities = ms.ELASTICITY_PROFILES[elasticity_profile]
    cache_key = _get_human_cache_key(
        run_model, co2price_mode, alpha_green, green_grey_share_mode,
        projection_years, export_subsidy, export_subsidy_pct, scenario_pkbudg,
        calib_year, elasticities, carbon_price_bound, grey_supply_source, region_set,
    )
    return cache_dir / f"{cache_key}.pkl"


def default_calib_year_sweep(start_year: int, end_year: int, include_average: bool) -> list[str]:
    years = [str(y) for y in range(start_year, end_year + 1)]
    if include_average:
        years += [f"average-{y}" for y in range(start_year, end_year + 1)]
    return years


def default_elasticity_profile_sweep(exclude_default: bool = True) -> list[str]:
    # Cross-factor profiles (ms.CROSS_ELASTICITY_PROFILES) are opt-in: naming them explicitly is
    # how they enter a sweep, so "all" keeps meaning the one-at-a-time profiles.
    profiles = sorted(p for p in ms.ELASTICITY_PROFILES if p not in ms.CROSS_ELASTICITY_PROFILES)
    if exclude_default:
        profiles = [p for p in profiles if p != "default"]
    return profiles


def single_factor_elasticity_profiles(exclude_default: bool = True) -> list[str]:
    """Elasticity profiles that vary at most one key away from ms.DEFAULT_ELAS.

    Every profile in ms.ELASTICITY_PROFILES except ms.CROSS_ELASTICITY_PROFILES is
    single-factor by construction today (each is `{**DEFAULT_ELAS, "sigma_X": value}`),
    so this currently returns the same list as default_elasticity_profile_sweep() -- it exists so a future
    multi-factor profile can't silently contaminate a one-factor-at-a-time
    "effect of changing one elasticity" chart.
    """
    def is_single_factor(name: str) -> bool:
        profile = ms.ELASTICITY_PROFILES[name]
        changed = sum(1 for key, value in profile.items() if ms.DEFAULT_ELAS.get(key) != value)
        return changed <= 1

    return [p for p in default_elasticity_profile_sweep(exclude_default) if is_single_factor(p)]


def build_run_specs(
    cache_dir: Path, *, run_model: str, co2price_mode: str, alpha_green: str, green_grey_share_mode: str,
    scenario_pkbudg: str, export_subsidy: bool, export_subsidy_pct: float, year: int,
    base_calib_year: str, base_elasticity_profile: str, calib_year_start: int, calib_year_end: int,
    carbon_price_bound: str = "MID",
    grey_supply_source: str = ms.GREY_SUPPLY_SOURCE_DEFAULT,
) -> list[dict]:
    """One spec dict per run to show: {label, sweep, calib_year, elasticity_profile,
    carbon_price_bound, grey_supply_source, cache_path}.

    "sweep" is "reference", "calib-year", "elasticity", "co2price-bound", or
    "grey-supply-source" -- one-factor-at-a-time, matching
    run/analyze_policy_sensitivity.py's --compare-calib-years /
    --compare-elasticity-profiles sweeps. Shared by every sensitivity-PDF
    report that needs the same reference + sweep run list
    (src/viz_resource_shuffling.py, src/viz_carbon_accounting.py).

    The elasticity sweep is only built when base_calib_year is the canonical
    reference year (ms.FUTURE_BASE_CALIB_YEAR, "2022") -- elsewhere it's an empty
    list, so callers see only the calib-year sweep. This keeps "effect of
    changing one elasticity" charts anchored to the one calib-year the elasticity
    profiles were designed against, rather than mixing that with an unrelated
    calib-year choice. It's also restricted to single_factor_elasticity_profiles()
    rather than every non-default profile, for the same reason.

    The co2price-bound and grey-supply-source sweeps have no such gating --
    each is an independent axis (a different row/column of the same input
    tables), not coupled to calib-year or elasticity calibration, so both are
    always included.
    """
    def cache_path(
        calib_year: str, elasticity_profile: str, bound: str | None = None, source: str | None = None,
    ) -> Path:
        return resolve_cache_path(
            cache_dir, calib_year, elasticity_profile,
            run_model=run_model, co2price_mode=co2price_mode, alpha_green=alpha_green,
            green_grey_share_mode=green_grey_share_mode, projection_years=[year],
            export_subsidy=export_subsidy, export_subsidy_pct=export_subsidy_pct,
            scenario_pkbudg=scenario_pkbudg,
            carbon_price_bound=bound if bound is not None else carbon_price_bound,
            grey_supply_source=source if source is not None else grey_supply_source,
        )

    specs = [{
        "label": "reference",
        "sweep": "reference",
        "calib_year": base_calib_year,
        "elasticity_profile": base_elasticity_profile,
        "carbon_price_bound": carbon_price_bound,
        "grey_supply_source": grey_supply_source,
        "cache_path": cache_path(base_calib_year, base_elasticity_profile),
    }]

    # Multi-year "average-Y" calibrations exist only for the unit_value price basis:
    # run_future_scenarios.py's price-basis recalibration needs a single --calib-year.
    include_average = ms.CALIB_PRICE_BASIS == "unit_value"
    calib_year_sweep = [cy for cy in default_calib_year_sweep(calib_year_start, calib_year_end, include_average)
                        if cy != base_calib_year]
    for cy in calib_year_sweep:
        specs.append({
            "label": f"calib-year={cy}",
            "sweep": "calib-year",
            "calib_year": cy,
            "elasticity_profile": base_elasticity_profile,
            "carbon_price_bound": carbon_price_bound,
            "grey_supply_source": grey_supply_source,
            "cache_path": cache_path(cy, base_elasticity_profile),
        })

    if base_calib_year == str(ms.FUTURE_BASE_CALIB_YEAR):
        elasticity_sweep = [ep for ep in single_factor_elasticity_profiles() if ep != base_elasticity_profile]
    else:
        elasticity_sweep = []
    for ep in elasticity_sweep:
        specs.append({
            "label": f"elasticity={ep}",
            "sweep": "elasticity",
            "calib_year": base_calib_year,
            "elasticity_profile": ep,
            "carbon_price_bound": carbon_price_bound,
            "grey_supply_source": grey_supply_source,
            "cache_path": cache_path(base_calib_year, ep),
        })

    bound_sweep = [b for b in ms.CARBON_PRICE_BOUNDS if b != carbon_price_bound]
    for b in bound_sweep:
        specs.append({
            "label": f"co2price-bound={b}",
            "sweep": "co2price-bound",
            "calib_year": base_calib_year,
            "elasticity_profile": base_elasticity_profile,
            "carbon_price_bound": b,
            "grey_supply_source": grey_supply_source,
            "cache_path": cache_path(base_calib_year, base_elasticity_profile, b),
        })

    grey_supply_source_sweep = [
        g for g in (ms.GREY_SUPPLY_SOURCE_DEFAULT, *ms.GREY_SUPPLY_SWEEP_SOURCES) if g != grey_supply_source
    ]
    for g in grey_supply_source_sweep:
        specs.append({
            "label": f"grey-supply-source={g}",
            "sweep": "grey-supply-source",
            "calib_year": base_calib_year,
            "elasticity_profile": base_elasticity_profile,
            "carbon_price_bound": carbon_price_bound,
            "grey_supply_source": g,
            "cache_path": cache_path(base_calib_year, base_elasticity_profile, source=g),
        })

    return specs


def group_elasticity_sweep_by_factor(elasticity_sweep_results: list[dict]) -> dict[str, list[dict]]:
    """Split elasticity-sweep run-spec dicts (build_run_specs entries with
    sweep=="elasticity") into sigma_dom / sigma_imp / sigma_tech groups, by their
    elasticity_profile name prefix -- so a sensitivity report can show "the effect
    of varying just this one elasticity" per factor in its own sub-chapter, rather
    than lumping every non-default profile into a single section.
    """
    groups: dict[str, list[dict]] = {"sigma_dom": [], "sigma_imp": [], "sigma_tech": []}
    # "eps_d": [],  # enable once eps_d_* profiles are uncommented in ELASTICITY_PROFILES (config/model_settings.py)
    for r in elasticity_sweep_results:
        for factor in groups:
            if r["elasticity_profile"].startswith(factor):
                groups[factor].append(r)
                break
    return groups


def default_report_pdf(cache_dir: Path, subdir: str, stem: str, year: int) -> Path:
    """Default path of a --mode sensitivity report: <bundle>/<subdir>/<stem>_<year>.pdf for REMIND;
    any other region set goes to <bundle>/<region set>/<subdir>/<stem>_<year>_<region set>.pdf so
    the two never overwrite each other."""
    rs = ms.REGION_SET
    if rs == "REMIND":
        return cache_dir.parent / subdir / f"{stem}_{year}.pdf"
    return cache_dir.parent / rs / subdir / f"{stem}_{year}_{rs}.pdf"


def run_command_hint(
    calib_year: str, elasticity_profile: str, *, run_model: str, co2price_mode: str, alpha_green: str,
    green_grey_share_mode: str, scenario_pkbudg: str, year: int, export_subsidy: bool, export_subsidy_pct: float,
    carbon_price_bound: str = "MID",
    grey_supply_source: str = ms.GREY_SUPPLY_SOURCE_DEFAULT,
) -> str:
    """The exact run_future_scenarios.py command that produces the cache for one
    (calib_year, elasticity_profile) config -- used in fail-loud missing-cache
    errors so the user knows exactly what to run."""
    hint = (
        "pixi run python run/run_future_scenarios.py "
        f"--run-model {run_model} --alpha-green {alpha_green} "
        f"--projection-years {year} --green-grey-share-mode {green_grey_share_mode} "
        f"--co2price {co2price_mode} --co2price-bound {carbon_price_bound} --scenario-PkBudg {scenario_pkbudg} "
        f"--elasticity-profile {elasticity_profile} --calib-year {calib_year} "
        f"--grey-supply-source {grey_supply_source} --model"
    )
    if export_subsidy:
        hint += f" --export-subsidy --export-subsidy-pct {export_subsidy_pct}"
    if ms.REGION_SET != "REMIND":
        hint += f" --region-set {ms.REGION_SET}"
    if ms.CO2_INT_SOURCE != ms.CO2_INT_SOURCE_DEFAULT:
        hint += f" --co2-int-src {ms.CO2_INT_SOURCE}"
    if ms.CBAM_BASIS != ms.CBAM_BASIS_DEFAULT:
        hint += f" --cbam-basis {ms.CBAM_BASIS}"
    if ms.CBAM_IMPORT_WEIGHT > 0:
        hint += f" --cbam-import-weight {ms.CBAM_IMPORT_WEIGHT:g}"
    return hint


def build_region_colors(regions: list[str]) -> dict[str, tuple]:
    cmap = plt.get_cmap("tab20")
    return {region: cmap(idx % 20) for idx, region in enumerate(regions)}


def plot_sweep_swarm(
    pdf: PdfPages,
    change_df: pd.DataFrame,
    calib_year_order: list[str],
    baseline_label: str,
    title: str,
    ylabel: str,
    region_colors: dict,
    sweep_label: str = "calib-year",
):
    """change_df: index=region, columns=swept value (baseline excluded).

    Draws one swarm (non-overlapping dot cluster) per swept value, with one
    dot per region, colored consistently per region across every sweep chart
    via region_colors.
    """
    fig, ax = plt.subplots(figsize=(16.0, 9.0))
    regions = list(change_df.index)
    if change_df.empty or bool(change_df.isna().all().all()):
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
    else:
        long_df = (
            change_df.reindex(columns=calib_year_order)
            .rename_axis("region")
            .reset_index()
            .melt(id_vars="region", var_name="swept_value", value_name="value")
            .dropna(subset=["value"])
        )
        sns.swarmplot(
            data=long_df, x="swept_value", y="value", hue="region",
            order=calib_year_order, hue_order=regions, palette=region_colors,
            size=6, edgecolor="black", linewidth=0.5, ax=ax, legend=False,
        )
        ax.axhline(0, color="black", linewidth=0.8)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)

        # Manual legend: one entry per region present in change_df's index,
        # regardless of whether every one of its values happened to be NaN
        # (matches the prior bar-chart's legend behavior).
        handles = [
            Line2D([0], [0], marker="o", linestyle="", markerfacecolor=region_colors.get(r, "gray"),
                   markeredgecolor="black", markersize=7, label=r)
            for r in regions
        ]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.suptitle(f"Baseline: {sweep_label} = {baseline_label}", fontsize=9, y=0.995)
    fig.tight_layout(rect=[0, 0, 0.86, 0.95])
    pdf.savefig(fig)
    plt.close(fig)
