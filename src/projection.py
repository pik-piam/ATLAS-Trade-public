from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import model_settings as ms
from supply_curves import ElasticitySupplyCurve, build_curve_from_fit_row, registered_fit_models


# Shared file paths and projection settings used to build future scenario drivers.
# NOTE: region-set-dependent file paths (fab demand, HBI share, HBI exp supply, grey
# supply) are resolved inside load_raw_future_inputs() at call time, not as module-level
# constants here -- resolving them at import time would freeze them to whatever
# ms.REGION_SET was when this module was first imported, making a runtime --region-set
# flag silently ineffective.
BASE_DIR = ms.BASE_DIR
PROJ_YEARS = ms.PROJ_YEARS
FUTURE_HBI_SCENARIOS = ms.FUTURE_HBI_SCENARIOS
HBI_CURVE_REGION_MAP = ms.HBI_CURVE_REGION_MAP
HBI_CURVE_COST_TO_MODEL_PRICE = ms.HBI_CURVE_COST_TO_MODEL_PRICE
REMIND_DEMAND_REGION_MAP = ms.REMIND_DEMAND_REGION_MAP


# Raw future inputs loaded directly from external files.
@dataclass
class FutureRawInputs:
    fab_demand_df: pd.DataFrame | None
    # None for a good with no REMIND technology shares / no fitted supply curves
    # (plastics) -- see load_raw_future_inputs' `good` argument.
    remind_hbi_share_df: pd.DataFrame | None
    hbi_exp_curve_fits: pd.DataFrame | None
    grey_exp_curve_fits: pd.DataFrame | None
    # Populated only when load_raw_future_inputs(include_scrap=True) is used: the
    # fossil-only ("fossil_unabated") route-group curve fits for the 3-tech model
    # (distinct from grey_exp_curve_fits above, which stays on the "combined" route
    # group -- BF-BOF + scrap-EAF blended -- for 2-tech/legacy single-tech callers),
    # and scrap-EAF's own curve fits. None when scrap isn't being modeled.
    grey_exp_curve_fits_3tech: pd.DataFrame | None = None
    scrap_exp_curve_fits: pd.DataFrame | None = None
    # Steel-IQ CO2 intensities {region: tCO2/t}, one per curve above and loaded with the
    # same route group and Steel-IQ scenario (see load_steel_iq_emission_factors):
    # grey_ef <-> grey_exp_curve_fits, grey_ef_3tech <-> grey_exp_curve_fits_3tech,
    # scrap_ef <-> scrap_exp_curve_fits. All None under --co2-int-src remind, in which case
    # src/policy.py falls back to A_7.
    grey_ef: dict[str, float] | None = None
    grey_ef_3tech: dict[str, float] | None = None
    scrap_ef: dict[str, float] | None = None


# Model-ready demand drivers and projection horizon derived from raw inputs.
@dataclass
class FutureScenarioDrivers:
    demand_by_scenario: dict[str, pd.DataFrame]
    scenario_run_order: list[str]
    projection_years: list[int]


# Shared calibration state passed from the validation cache into future runs.
@dataclass
class CalibrationState:
    params_base_yr: tuple
    base_levels_base_yr: dict
    regions: list[str]
    common_regions: list[str]
    cache_path: Path


# =============================================================
# COMMON INPUT HELPERS
# =============================================================
# Shared utilities used by both demand-side and supply-side projection inputs.

def _load_fab_demand_driver(fpath: Path) -> pd.DataFrame:
    raw = pd.read_parquet(fpath)
    # value_mt is in Mt; rescale to tonnes to match the raw-tonnes convention
    # used throughout the rest of the pipeline (e.g. Q_SCALE in core_equation.py).
    pv = raw.pivot(index="region", columns="Time", values="value_mt") * 1e6
    pv.columns = [int(c) for c in pv.columns]
    return pv


# =============================================================
# DEMAND-SIDE PROJECTION
# =============================================================
# Build future HBI demand from fabrication demand and REMIND technology shares.

def _load_remind_hbi_share_driver(fpath: Path, region_col: str = "remind_region") -> pd.DataFrame:
    raw = pd.read_parquet(fpath)
    # Require the identifying columns and optionally include any of the
    # available share columns. Prefer to keep the loader flexible so callers
    # can choose which share column to use (e.g. the DRI_plus_BF_BOF_Share).
    # `region_col` is "remind_region" for the REMIND file, "atlas_region" for the
    # ATLAS mirror file -- both columns exist in the ATLAS file simultaneously (for
    # traceability), so this must be explicit rather than auto-detected.
    required_cols = {"scenario", "Year", region_col}
    potential_extra = {
        "raw_steel_demand_mt",
        "SCRAP_Share",
        "BF_BOF_Share",
        "DRI_Share",
        "DRI_plus_BF_BOF_Share",
    }
    extra_cols = potential_extra & set(raw.columns)
    df = raw[list(required_cols | extra_cols)].copy()
    df = df.rename(columns={"Year": "year", region_col: "region"})

    # Drop aggregate rows such as World and align remaining REMIND regions to model regions.
    df["region"] = df["region"].replace(REMIND_DEMAND_REGION_MAP)
    df = df.dropna(subset=["region"]).copy()
    df["year"] = df["year"].astype(int)
    for col in [
        "DRI_Share",
        "DRI_plus_BF_BOF_Share",
        "SCRAP_Share",
        "BF_BOF_Share",
        "raw_steel_demand_mt",
    ]:
        if col in df.columns:
            df[col] = df[col].astype(float)
    df = df.sort_values(["scenario", "region", "year"]).reset_index(drop=True)
    return df


def _build_total_demand_driver(
    fab_demand_df: pd.DataFrame | None,
    regions: list[str],
) -> pd.DataFrame | None:
    """Total exogenous demand (all technologies combined) for the multi-tech CES model.

    Previously (when the model only ever represented fossil+RES), this scaled
    fabrication demand by A_5b's DRI_plus_BF_BOF_Share -- which excludes scrap-EAF
    demand by construction, silently dropping it before it ever reached the solver
    (A_5b shows scrap rising to ~70-90% of some regions' demand by 2050-2100). The
    full A_6b fabrication-demand value is used directly now; splitting total demand
    across technologies happens downstream, in core_equation.py's per-technology
    share table (see config.model_settings.GREEN_GREY_SHARE_MODE).

    Fabrication demand doesn't vary by REMIND carbon-policy scenario (only the
    technology split does), so this returns the same total for every scenario --
    kept as a per-call function (rather than computed once) so callers that key
    demand by scenario name don't need restructuring.
    """
    if fab_demand_df is None:
        return None
    target_years = sorted(int(y) for y in fab_demand_df.columns)
    fab_aligned = fab_demand_df.reindex(index=regions, columns=target_years).astype(float)
    valid_cols = [c for c in fab_aligned.columns if fab_aligned[c].notna().any()]
    if not valid_cols:
        raise ValueError("Total demand driver has no valid years")
    return fab_aligned[valid_cols]

def _resolve_projection_years(
    fab_demand_df: pd.DataFrame | None,
    scenario_driver_map: dict[str, pd.DataFrame],
) -> list[int]:
    # Keep only years covered by both the configured horizon and the scenario drivers.
    years_from_fab = [int(y) for y in PROJ_YEARS if fab_demand_df is not None and y in fab_demand_df.columns]
    proj_years = years_from_fab or list(PROJ_YEARS)
    all_scenario_years = sorted({int(y) for df_ in scenario_driver_map.values() for y in df_.columns})
    return [y for y in proj_years if y in all_scenario_years] or all_scenario_years


def build_future_demand_drivers(raw_inputs: FutureRawInputs, regions: list[str], scenarios: list[str] | None = None) -> FutureScenarioDrivers:
    target_scenarios = scenarios or FUTURE_HBI_SCENARIOS
    scenario_driver_map = {
        scen: _build_total_demand_driver(raw_inputs.fab_demand_df, regions)
        for scen in target_scenarios
    }
    scenario_run_order = [
        scen for scen in target_scenarios
        if scen in scenario_driver_map
    ] or list(scenario_driver_map.keys())
    return FutureScenarioDrivers(
        demand_by_scenario=scenario_driver_map,
        scenario_run_order=scenario_run_order,
        projection_years=_resolve_projection_years(raw_inputs.fab_demand_df, scenario_driver_map),
    )

def _build_single_tech_demand_driver(
    fab_demand_df: pd.DataFrame | None,
    remind_df: pd.DataFrame,
    share_col: str,
    scenario_name: str,
    regions: list[str],
    full_demand: bool = False,
) -> pd.DataFrame | None:
    """Build demand driver for a single-technology projection (e.g. RES or fossil).

    This multiplies fabrication demand by the requested REMIND share column
    (e.g. DRI_Share for HBI/RES or BF_BOF_Share for BF/grey) to create a
    per-region, per-year demand driver for the selected scenario.

    full_demand: when True, bypass the share_col lookup/multiplication entirely
    and return the full (unscaled) fabrication demand -- equivalent to treating
    this technology's share as 1.0 for every region/year/scenario, regardless of
    what A_5b's data says. Unrelated to config.model_settings.GREEN_GREY_SHARE_MODE
    / --green-grey-share-mode, which only affects the separate CES-nest model in
    core_equation.py.
    """
    target_years = sorted(int(y) for y in (fab_demand_df.columns if fab_demand_df is not None else []))

    if fab_demand_df is None:
        # no fabrication driver available — return None to indicate missing demand
        return None

    if full_demand:
        demand_df = fab_demand_df.reindex(index=regions, columns=target_years).astype(float)
    else:
        if share_col not in remind_df.columns:
            raise ValueError(f"Share column '{share_col}' not present in REMIND driver")
        sub = remind_df[remind_df["scenario"] == scenario_name].copy()
        pivot_share = sub.pivot(index="region", columns="year", values=share_col).sort_index(axis=1)
        pivot_share = pivot_share.reindex(index=regions, columns=target_years)
        pivot_share = pivot_share.interpolate(axis=1, limit_direction="both")
        fab_aligned = fab_demand_df.reindex(index=regions, columns=target_years).astype(float)
        demand_df = fab_aligned.mul(pivot_share)

    valid_cols = [c for c in demand_df.columns if demand_df[c].notna().any()]
    if not valid_cols:
        raise ValueError(f"Single-tech demand driver for {scenario_name} has no valid years")
    return demand_df[valid_cols]


def build_single_tech_future_drivers(
    raw_inputs: FutureRawInputs,
    regions: list[str],
    tech: str = "RES",
    share_col: str | None = None,
    scenarios: list[str] | None = None,
    full_demand: bool = False,
) -> FutureScenarioDrivers:
    """Build demand drivers for a single-technology (legacy) projection.

    This function constructs scenario-specific demand drivers for a single technology,
    applying a technology-specific REMIND share to the base fabrication demand.

    Used by _run_single_tech_bundle() to generate independent RES-only or fossil-only
    scenarios without cross-technology substitution.

    Parameters
        raw_inputs (FutureRawInputs): Loaded fabrication demand and REMIND HBI share data.
        regions (list[str]): Region codes.
        tech (str, optional): Technology code: "RES" or "hbi" for green, "fossil" or "grey"
            for grey, "scrap" or "eaf" for scrap-EAF. Default: "RES".
        share_col (str, optional): REMIND share column name. If None, auto-selects:
            - "DRI_Share" for RES/HBI (direct reduction iron)
            - "SCRAP_Share" for scrap/EAF
            - "BF_BOF_Share" for fossil/grey (blast furnace - basic oxygen furnace)
        full_demand (bool, optional): When True, bypass share_col entirely and use the
            full (unscaled) fabrication demand as this technology's demand driver --
            i.e. treat its share as 1.0 everywhere, regardless of A_5b's data. Default:
            False (unchanged share-scaled behavior). Unrelated to --green-grey-share-mode
            (which only affects the separate CES-nest model in core_equation.py).

    Returns
        FutureScenarioDrivers: Object with:
            - demand_by_scenario: Dict mapping scenario name → demand driver DataFrame
            - scenario_run_order: List of scenario names in preferred order
            - projection_years: List of available projection years

    Example
        drivers = build_single_tech_future_drivers(raw_inputs, regions, tech="RES")
        for scen in drivers.scenario_run_order:
            demand_df = drivers.demand_by_scenario[scen]
            # Use demand_df as exogenous QDC in model solver
    """
    tech_key = tech.lower()
    if share_col is None:
        if tech_key in ("res", "hbi"):
            share_col = "DRI_Share"
        elif tech_key in ("scrap", "eaf", "scrap_eaf"):
            share_col = "SCRAP_Share"
        else:
            share_col = "BF_BOF_Share"

    target_scenarios = scenarios or FUTURE_HBI_SCENARIOS
    scenario_driver_map = {
        scen: _build_single_tech_demand_driver(
            raw_inputs.fab_demand_df,
            raw_inputs.remind_hbi_share_df,
            share_col,
            scen,
            regions,
            full_demand=full_demand,
        )
        for scen in target_scenarios
    }
    scenario_run_order = [scen for scen in target_scenarios if scen in scenario_driver_map] or list(scenario_driver_map.keys())
    return FutureScenarioDrivers(
        demand_by_scenario=scenario_driver_map,
        scenario_run_order=scenario_run_order,
        projection_years=_resolve_projection_years(raw_inputs.fab_demand_df, scenario_driver_map),
    )


def build_single_tech_supply_driver(
    raw_inputs: FutureRawInputs, regions: list[str], tech: str = "RES", year: int | None = None
) -> dict:
    """Return a supply-curve driver dict for a single-technology projection.

    Selects technology-specific exponential supply curve fits and formats them
    as a standard supply driver dict for use in the model solver.

    Used alongside build_single_tech_future_drivers() to run single-tech scenarios
    (RES-only or fossil-only) without cross-technology competition.

    Parameters
        raw_inputs (FutureRawInputs): Contains HBI and grey supply curve fits (pre-fitted,
            multiple functional forms -- see src/supply_curves.py).
        regions (list[str]): Region codes.
        tech (str, optional): Technology: "RES", "hbi" for green; "fossil", "grey", "bf_bof" for
            grey; "scrap", "eaf", "scrap_eaf" for scrap-EAF. Default: "RES".
        year (int, optional): Projection year to select curve fits for (nearest available
            fit year is used, for both HBI and grey/fossil sources that carry multiple
            fit years; a no-op for single-fit-year sources).

    Returns
        dict: Formatted supply driver {region: {"type": str, "params": dict}, ...} -- a plain
            tagged dict per region, dispatched via the SupplyCurve registry.

    Raises
        ValueError: If tech not recognized.

    Example
        supply_driver = build_single_tech_supply_driver(raw_inputs, regions, tech="fossil")
        # Use in solver: solve_trade_model(..., drivers={"supply_curves_by_tech": {"fossil": supply_driver}})
    """
    t = tech.lower()
    if t in ("res", "hbi"):
        return build_hbi_exp_supply_curve_driver(raw_inputs.hbi_exp_curve_fits, regions, year=year)
    if t in ("scrap", "eaf", "scrap_eaf"):
        if raw_inputs.scrap_exp_curve_fits is None:
            raise ValueError(
                "raw_inputs.scrap_exp_curve_fits is None -- call load_raw_future_inputs("
                "include_scrap=True) to load scrap-EAF supply curve fits before requesting "
                "a single-scrap supply driver."
            )
        return build_grey_exp_supply_curve_driver(raw_inputs.scrap_exp_curve_fits, regions, year=year)
    if t in ("fossil", "grey", "bf_bof"):
        return build_grey_exp_supply_curve_driver(raw_inputs.grey_exp_curve_fits, regions, year=year)
    raise ValueError(f"Unknown tech '{tech}' for single-tech supply driver")


def resolve_exogenous_qdc(driver_qdc: pd.DataFrame | None, year: int, regions: list[str]) -> dict[str, float]:
    # The solver expects one exogenous demand value per region for the current year.
    return {reg: float(driver_qdc.loc[reg, year]) for reg in regions}


# =============================================================
# SUPPLY-SIDE PROJECTION
# =============================================================
# Build future supply-curve drivers from pre-fitted curves (multiple functional forms
# -- see src/supply_curves.py), dispatched per region via the SupplyCurve registry
# rather than assuming every region uses the same (exponential) form.

# Per-source column spellings for the plain linear fit, mapped to LinearSupplyCurve's
# canonical field names -- keeps src/supply_curves.py decoupled from upstream schema.
_LINEAR_COLUMN_ALIASES = {
    "linear_intercept_eur_per_t": "_intercept",       # A_9b / A_11b (grey)
    "linear_slope_eur_per_t_per_Mt": "_slope",
    "curve_intercept_EUR_p_t": "_intercept",           # A_10a ("ols")
    "curve_slope_EUR_p_t_per_Mt": "_slope",
}


def _normalize_linear_columns(df: pd.DataFrame) -> pd.DataFrame:
    present = {k: v for k, v in _LINEAR_COLUMN_ALIASES.items() if k in df.columns}
    return df.rename(columns=present) if present else df


def _select_one_fit_per_region(
    df: pd.DataFrame,
    group_cols: list[str],
    preferred_fit_model: str | dict[str, str] | None = "exp",
) -> pd.DataFrame:
    """Enforce "exactly one supply-curve fit per region": which functional form applies
    to a region is a decision made upstream, in the data-pipeline repo -- not something
    this model should pick by itself (e.g. no auto-select-by-r^2 here). Today's raw fit
    files still carry multiple candidate fit_model rows per region though, so
    `preferred_fit_model` is an explicit, temporary stopgap for disambiguating among
    them (a fixed string applied everywhere, or a {region: fit_model} dict for
    per-region overrides) -- it becomes a no-op once the pipeline filters to one row
    per region itself.

    Rows whose fit_model isn't in the SupplyCurve registry (e.g. "sigma",
    "sigma_anchored") are silently dropped -- that's an out-of-scope functional form,
    not a data error. Raises ValueError naming the region(s) if ambiguity remains after
    the registry filter and the preferred_fit_model stopgap are both applied.
    """
    supported = registered_fit_models()
    df = df[df["fit_model"].isin(supported)].copy()
    if df.empty:
        return df
    keep_idx = []
    ambiguous = []
    for key, group in df.groupby(group_cols, sort=False):
        if len(group) == 1:
            keep_idx.append(group.index[0])
            continue
        region = group["region"].iloc[0] if "region" in group.columns else key
        pref = preferred_fit_model.get(region) if isinstance(preferred_fit_model, dict) else preferred_fit_model
        matches = group[group["fit_model"] == pref] if pref is not None else group.iloc[0:0]
        if len(matches) == 1:
            keep_idx.append(matches.index[0])
        else:
            ambiguous.append((key, sorted(group["fit_model"].unique())))
    if ambiguous:
        raise ValueError(
            f"Multiple supply-curve fits found with no way to pick one (region, candidate "
            f"fit_models): {ambiguous}. Pass preferred_fit_model to disambiguate, or wait "
            f"for the data-pipeline repo to filter to one row per region."
        )
    return df.loc[keep_idx]


def _load_hbi_exp_supply_fits(
    fpath: Path,
    region_col: str = "REMIND_region",
    exclude: set[tuple[str, int]] | None = None,
    product: str = "combined",
) -> pd.DataFrame:
    """Load the A_10a TRACE fits of one product: "combined" (integrated green steel, the RES
    curve) or "hbi" (the HBI stage alone, for the HBI market -- see src/hbi_market.py)."""
    raw = pd.read_parquet(fpath)
    df = raw.loc[raw["product"] == product].copy()
    if "selected_fit_model" in df.columns and "fit_model" not in df.columns:
        # A_10a's "selected_fit" file carries the data-pipeline's pre-chosen best fit per
        # region/year under this column name (one row per region/year, so there's no
        # ambiguity left to disambiguate here). Its values include "sigma"/"sigma_anchored"
        # in addition to "log_linear" -- those aren't in the SupplyCurve registry, so
        # _select_one_fit_per_region's registry filter drops those rows and the caller's
        # elasticity fallback (base_levels/eta_fallback) takes over for that region/year.
        df = df.rename(columns={"selected_fit_model": "fit_model"})
    df = _normalize_linear_columns(df)

    # Supply curves come in REMIND or ATLAS regions and cost units; map them here so
    # the solver sees a single region code. Keep all fit years (2030/2035/2050, ...)
    # and all fit_model types -- the caller picks the year (nearest-fit-year matching)
    # and, via _select_one_fit_per_region, the functional form.
    # `region_col` is "REMIND_region" for the REMIND file, "region_atlas" for the
    # ATLAS file -- a third distinct spelling from the other ATLAS sibling files.
    df["region"] = df[region_col].replace(HBI_CURVE_REGION_MAP)
    df = df.dropna(subset=["region"]).copy()
    if exclude and "year" in df.columns:
        # Known-bad sparse-data extrapolations (see docs/atlas_region_expansion_plan.md),
        # e.g. ATLAS's RUS/2050 and CAM/2050 fits -- drop before they reach the solver.
        df = df[~df.apply(lambda r: (r["region"], int(r["year"])) in exclude, axis=1)].copy()
    return df


def nearest_fit_year(available_years, target_year: int) -> int:
    """Return whichever of `available_years` is numerically closest to `target_year`."""
    return min(available_years, key=lambda y: abs(y - target_year))


def build_hbi_exp_supply_curve_driver(
    curve_fits: pd.DataFrame,
    regions: list[str],
    year: int | None = None,
    base_levels: dict | None = None,
    eta_fallback: float | None = None,
    preferred_fit_model: str | dict[str, str] = "exp",
) -> dict:
    if year is not None and "year" in curve_fits.columns and not curve_fits.empty:
        use_year = nearest_fit_year(curve_fits["year"].unique().tolist(), year)
        curve_fits = curve_fits.loc[curve_fits["year"] == use_year]
    # Restrict to the caller's regions before disambiguating -- otherwise an ambiguous
    # fit for a region the caller doesn't even want would needlessly raise here.
    curve_fits = curve_fits.loc[curve_fits["region"].isin(regions)]
    curve_fits = _select_one_fit_per_region(curve_fits, group_cols=["region"], preferred_fit_model=preferred_fit_model)
    by_region = {
        row["region"]: build_curve_from_fit_row(row, price_scale=HBI_CURVE_COST_TO_MODEL_PRICE)
        for _, row in curve_fits.iterrows()
    }
    # Any region with no fit row at all (e.g. the documented CAM gap, or the regions
    # historically listed in ms.FUTURE_RES_FALLBACK_REGIONS) falls back to a stylised
    # elasticity curve from the region's own base-year (price, qty) point, superseding
    # the old cross-region-average fallback -- averaging scale/rate stopped being
    # well-defined once regions can have different functional forms.
    out = {}
    for reg in regions:
        if reg in by_region:
            curve = by_region[reg]
        elif base_levels is not None and eta_fallback is not None and reg in base_levels.get("QSC0", {}):
            curve = ElasticitySupplyCurve.from_base_year(
                base_price=float(base_levels["PD0"][reg]),
                base_qty_mt=float(base_levels["QSC0"][reg]) / ms.Q_SCALE,
                eta=float(eta_fallback),
            )
        else:
            continue
        out[reg] = {"type": curve.fit_model, "params": dataclasses.asdict(curve)}
    return out


def _load_grey_exp_supply_fits(
    fpath: Path, year: int | None = None, region_col: str = "remind_region",
    scenario: str = ms.STEEL_IQ_BASELINE_SCENARIO,
) -> pd.DataFrame:
    """Load grey steel supply-curve fits from parquet file (all registry-supported
    functional forms, not just exponential -- see src/supply_curves.py).

    If `year` is given, filters to that exact fit year -- required for multi-year
    source files where the caller wants a single fixed year (e.g. the GSCT fit, which
    carries one row per (year, region) for 2015-2021, selected via --grey-supply-source
    gsct-YYYY); omit (None) to keep all fit years, e.g. for the steel_iq source, whose
    year-matching happens downstream in build_grey_exp_supply_curve_driver instead
    (mirroring the HBI/green side's nearest_fit_year matching).

    `region_col` is "remind_region" for the REMIND A_9b/A_11d files, "ATLAS_CODE"
    for their ATLAS siblings.

    `scenario`: which A_11d scenario track to keep (its "scenario" column), default the
    baseline. Ignored for files with no "scenario" column (the GSCT source). Unknown
    names raise rather than silently yielding an empty frame; the scenarios selectable
    from the CLI are config.model_settings.STEEL_IQ_SCENARIOS.
    """
    raw = pd.read_parquet(fpath)
    mask = pd.Series(True, index=raw.index)
    if year is not None and "year" in raw.columns:
        mask &= (raw["year"] == year)
    if "mode" in raw.columns:
        # The older A_11b steel_iq source carried one row per region *per sensitivity
        # variant* (e.g. "steel-iq_default", "steel-iq_iron_ore_up10", ...) tagged via a
        # "mode" column -- without this, _select_one_fit_per_region's per-region grouping
        # downstream would see multiple rows per (region, fit_model) pair. Keep only the
        # baseline variant. (Superseded by A_11d's "scenario" column below, kept here in
        # case an older-style source file is ever pointed at again.)
        mask &= raw["mode"].astype(str).str.endswith("_default")
    if "scenario" in raw.columns:
        # A_11d carries the same (region, year) sensitivity-variant structure as the old
        # "mode" column, but scenario-keyed. baseline_2026 and the registered input-cost
        # shocks (config.model_settings.STEEL_IQ_SCENARIOS) have a real multi-year track
        # (2030/2035/2040/2045/2050 plus a "baseline" row). Keep the requested track.
        available = sorted(raw["scenario"].unique())
        if scenario not in available:
            raise ValueError(f"No scenario '{scenario}' in {fpath} (available: {available})")
        mask &= (raw["scenario"] == scenario)
    df = raw.loc[mask].copy()
    if year is not None and df.empty:
        raise ValueError(f"No fit rows found for year={year} in {fpath}")

    if "selected_fit_model" in df.columns and "fit_model" not in df.columns:
        # A_11d spells its winning fit as e.g. "power_free"/"power_anchored"/"ols_free"/
        # "ols_anchored"/"exp_free" -- the _free/_anchored suffix reflects a fitting-
        # routine variant (whether the curve was pinned through the base-year anchor
        # point), not a different functional form, so it collapses to the same
        # SupplyCurve registry key ("power"/"ols"/"exp").
        df["fit_model"] = df["selected_fit_model"].str.replace(r"_(free|anchored)$", "", regex=True)

    if "year" in df.columns and pd.api.types.is_string_dtype(df["year"]):
        # A_11d's "year" column carries a non-numeric "baseline" sentinel row per
        # scenario alongside the real fit years. The sentinel is scenario-agnostic
        # upstream (every scenario's current-day curve gets "baseline"), so it is
        # remapped to calendar year 2026 -- instead of dropped -- so the base-year anchor
        # point reaches nearest_fit_year's numeric comparison like any other fit year.
        df["year"] = df["year"].replace({"baseline": "2026"}).astype(int)

    df = _normalize_linear_columns(df)
    # Map REMIND regions to model regions; grey file may already have correct names
    df["region"] = df[region_col].replace(HBI_CURVE_REGION_MAP)
    df = df.dropna(subset=["region"]).copy()
    return df


def _read_steel_iq_co2(route_group: str, region_set: str, scenario: str) -> dict[str, float]:
    """{region: tCO2/t} from one A_7b file, for mode "steel-iq_<scenario>" at STEEL_IQ_CO2_YEAR."""
    fpath = ms.model_input_path(ms.steel_iq_co2_file(route_group, region_set))
    raw = pd.read_parquet(fpath)
    mode = f"{ms.STEEL_IQ_CO2_MODE_PREFIX}{scenario}"
    available = sorted(raw["mode"].unique())
    if mode not in available:
        raise ValueError(f"No mode '{mode}' in {fpath} (available: {available})")
    df = raw[(raw["mode"] == mode) & (raw["year"] == ms.STEEL_IQ_CO2_YEAR)]
    if df.empty:
        raise ValueError(f"No rows for mode '{mode}', year={ms.STEEL_IQ_CO2_YEAR} in {fpath}")
    regions = df[ms.GREY_SUPPLY_REGION_COL[region_set]].replace(HBI_CURVE_REGION_MAP)
    return dict(zip(regions, df["Weighted_CO2_intensity"].astype(float)))


def _atlas_to_remind_region_map() -> dict[str, str]:
    """ATLAS region -> parent REMIND (H12) region, from A_7_CBAM_merged_ATLAS's
    ATLAS_REGION/REGION columns (the codebase has no other ATLAS->REMIND map)."""
    df = pd.read_parquet(
        ms.model_input_path(ms.region_set_file("CBAM", "ATLAS")),
        columns=[ms.region_set_column("CBAM", "ATLAS"), ms.region_set_column("CBAM", "REMIND")],
    ).drop_duplicates()
    return dict(zip(df.iloc[:, 0], df.iloc[:, 1]))


def load_steel_iq_emission_factors(route_group: str, region_set: str | None = None,
                                   scenario: str = ms.STEEL_IQ_BASELINE_SCENARIO) -> dict[str, float]:
    """Steel-IQ CO2 intensities {region: tCO2/t steel} for one route group
    ("combined"/"fossil_unabated"/"scrap_eaf") and Steel-IQ scenario track.

    Uses the A_7b row for STEEL_IQ_CO2_YEAR, held constant over all projection years
    (there is no multi-year track). The scenario follows the supply curve's
    (config.model_settings.resolve_grey_supply_scenario), so e.g. a "steel_iq-iron_ore_up10"
    run gets the iron_ore_up10 intensities.

    Under ATLAS, regions the A_7b file lacks (e.g. CAM/WSA for fossil_unabated) take their
    parent REMIND region's value from the REMIND file of the same route group/scenario.
    """
    rs = region_set or ms.REGION_SET
    ef = _read_steel_iq_co2(route_group, rs, scenario)
    if rs == "ATLAS":
        parent = _atlas_to_remind_region_map()
        missing = sorted(set(parent) - set(ef))
        if missing:
            ef_remind = _read_steel_iq_co2(route_group, "REMIND", scenario)
            for reg in missing:
                p = parent[reg]
                if p in ef_remind:
                    ef[reg] = ef_remind[p]
                    print(f"  [INFO] Steel-IQ CO2 intensity ({route_group}): {reg} missing, "
                          f"using parent REMIND region {p} = {ef_remind[p]:.3f} tCO2/t")
    return ef


def build_grey_exp_supply_curve_driver(
    curve_fits: pd.DataFrame,
    regions: list[str],
    year: int | None = None,
    base_levels: dict | None = None,
    eta_fallback: float | None = None,
    preferred_fit_model: str | dict[str, str] = "exp",
) -> dict:
    """Build grey supply curve driver dict in same format as green.

    Deliberately does NOT fall back to a cross-region average for a region with no
    fit -- only the elasticity fallback (when base_levels/eta_fallback are supplied)
    or omission, preserving this function's long-standing "do not average grey
    curves" contract.

    `year`: as in build_hbi_exp_supply_curve_driver, matches each projection year to
    the nearest available fit year when curve_fits carries more than one (e.g. the
    steel_iq source's 2030/2035/2040/2045/2050 track). A no-op for single-year sources
    (e.g. a GSCT year already selected at load time), where curve_fits has no "year"
    column left to match against.
    """
    if year is not None and "year" in curve_fits.columns and not curve_fits.empty:
        use_year = nearest_fit_year(curve_fits["year"].unique().tolist(), year)
        curve_fits = curve_fits.loc[curve_fits["year"] == use_year]
    curve_fits = curve_fits.loc[curve_fits["region"].isin(regions)]
    curve_fits = _select_one_fit_per_region(curve_fits, group_cols=["region"], preferred_fit_model=preferred_fit_model)
    by_region = {
        row["region"]: build_curve_from_fit_row(row, price_scale=HBI_CURVE_COST_TO_MODEL_PRICE)
        for _, row in curve_fits.iterrows()
    }
    out = {}
    for reg in regions:
        if reg in by_region:
            curve = by_region[reg]
        elif base_levels is not None and eta_fallback is not None and reg in base_levels.get("QSC0", {}):
            curve = ElasticitySupplyCurve.from_base_year(
                base_price=float(base_levels["PD0"][reg]),
                base_qty_mt=float(base_levels["QSC0"][reg]) / ms.Q_SCALE,
                eta=float(eta_fallback),
            )
        else:
            continue
        out[reg] = {"type": curve.fit_model, "params": dataclasses.asdict(curve)}
    return out


def build_tech_supply_curve_drivers(
    hbi_curves: pd.DataFrame,
    grey_curves: pd.DataFrame,
    regions: list[str],
    year: int | None = None,
    base_levels: dict | None = None,
    eta_fallback: float | None = None,
    scrap_curves: pd.DataFrame | None = None,
) -> dict:
    """Build technology-specific supply curve drivers for multi-technology model.

    Organizes HBI/RES, grey/fossil, and (optionally) scrap-EAF supply curves into
    per-technology dicts, suitable for use in the multi-tech CES model.

    Used by build_future_scenario_drivers() to construct supply_curves_by_tech, which
    enables the solver to apply a different supply-curve functional form to each
    (technology, region) pair.

    Parameters
        hbi_curves (pd.DataFrame): Pre-fitted supply-curve fits for HBI/RES steel,
            loaded from HBI_EXP_SUPPLY_FILE (multiple fit_model types per region/year).
        grey_curves (pd.DataFrame): Pre-fitted supply-curve fits for fossil/grey steel,
            loaded per config.model_settings.GREY_SUPPLY_SOURCES. Caller chooses which
            route-group file this came from (the "combined" curve for a 2-tech run, or
            "fossil_unabated" when `scrap_curves` is also supplied for a 3-tech run --
            see config.model_settings.resolve_grey_supply_file(); these two choices must
            be made together, not independently).
        regions (list[str]): Region codes.
        base_levels, eta_fallback: base-year (price, qty) levels and a scalar supply
            elasticity, used to construct an ElasticitySupplyCurve fallback for any
            region with no fit row at all. Omit to preserve the old "silently omit a
            region with no fit" behavior.
        scrap_curves (pd.DataFrame, optional): Pre-fitted supply-curve fits for
            scrap-EAF steel, loaded per config.model_settings.SCRAP_SUPPLY_SOURCES.
            When supplied, the returned dict gains a "scrap" key and `grey_curves`
            should be the "fossil_unabated" (not "combined") route-group file. When
            omitted (default), the returned dict has just "RES"/"fossil" -- the
            original 2-tech shape, unchanged.

    Returns
        dict: Nested dict {tech_code: supply_driver, ...} with keys "RES" and
            "fossil" (always), plus "scrap" when `scrap_curves` is given. Each supply
            driver is {region: {"type": str, "params": dict}, ...} -- a plain tagged
            dict, not a SupplyCurve instance; see src/supply_curves.py's module
            docstring for the params schema per type.

    Note
        The returned dict is used as drivers["supply_curves_by_tech"] in the model
        solver, enabling per-tech, per-region supply-curve selection in the multi-tech
        CES nest. Its keys also determine which technologies the solver builds -- see
        core_equation.py's `e` Set construction.
    """
    out = {
        "RES": build_hbi_exp_supply_curve_driver(hbi_curves, regions, year=year,
                                                  base_levels=base_levels, eta_fallback=eta_fallback),
        "fossil": build_grey_exp_supply_curve_driver(grey_curves, regions, year=year,
                                                       base_levels=base_levels, eta_fallback=eta_fallback),
    }
    if scrap_curves is not None:
        out["scrap"] = build_grey_exp_supply_curve_driver(scrap_curves, regions, year=year,
                                                            base_levels=base_levels, eta_fallback=eta_fallback)
    return out


def build_plastics_supply_curve_drivers(
    regions: list[str],
    base_levels: dict,
    eta: float,
    techs: tuple[str, ...] = ("fossil", "RES"),
) -> dict:
    """Per-technology supply drivers for a good with no fitted supply cost curves.

    Plastics has no equivalent of steel's TRACE/GSCT/Steel-IQ curve fits, so every
    (tech, region) gets a stylised ElasticitySupplyCurve anchored at that region's own
    calibrated base-year point: qsc = QSC0 * ((price - carbon_price) / PD0) ** eta.
    This is the same construction the steel path already uses as a per-region fallback
    (see build_hbi_exp_supply_curve_driver / build_grey_exp_supply_curve_driver), just
    applied to every region rather than only the ones missing a fit.

    The curves are year-invariant by construction (anchored at the calibration base
    point), so unlike the steel builders this takes no `year` argument.

    `techs` must cover whatever core_equation.py's CES nest requires (it demands both
    "fossil" and "RES" even when a run collapses the nest to one technology via
    drivers["tech_share_override"]). Both technologies are anchored at the same base
    point: for plastics they are not physically distinct, and the share override -- not
    the supply side -- is what selects the single active technology.

    Parameters
        regions (list[str]): Region codes.
        base_levels (dict): Calibrated base-year levels; needs "PD0" and "QSC0" (tonnes).
        eta (float): Supply price elasticity (config.model_settings' plastics eta_s).
        techs (tuple[str, ...]): Technology keys to populate. Default ("fossil", "RES").

    Returns
        dict: {tech: {region: {"type": "elasticity", "params": {...}}}} -- the same plain
            tagged-dict shape as build_tech_supply_curve_drivers, suitable for use as
            drivers["supply_curves_by_tech"].
    """
    missing = [reg for reg in regions if reg not in base_levels.get("QSC0", {}) or reg not in base_levels.get("PD0", {})]
    if missing:
        raise ValueError(
            "Isoelastic (no-cost-curve) supply drivers need a calibrated base-year "
            f"(PD0, QSC0) point for every region. Missing: {missing}."
        )
    out: dict[str, dict] = {}
    for tech in techs:
        per_region = {}
        for reg in regions:
            curve = ElasticitySupplyCurve.from_base_year(
                base_price=float(base_levels["PD0"][reg]),
                base_qty_mt=float(base_levels["QSC0"][reg]) / ms.Q_SCALE,
                eta=float(eta),
            )
            per_region[reg] = {"type": curve.fit_model, "params": dataclasses.asdict(curve)}
        out[tech] = per_region
    return out


# =============================================================
# COMBINED FUTURE INPUT LOADING
# =============================================================
# Load raw demand-side and supply-side inputs together for future scenario runs.

def load_raw_future_inputs(
    grey_supply_source: str = ms.GREY_SUPPLY_SOURCE_DEFAULT,
    region_set: str | None = None,
    include_scrap: bool = False,
    good: str | None = None,
    co2_int_source: str | None = None,
    grey_total_curve: bool = False,
) -> FutureRawInputs:
    """Load all raw future-scenario inputs for the given region set.

    `grey_total_curve`: load the 2-tech fossil curve (`grey_exp_curve_fits`) from the A_11d
    "total" route group instead of "combined" (see config.model_settings
    .grey_total_curve_active; single-fossil CES runs). Its CO2 intensities stay "combined"
    (same plants); the 3-tech curves are unaffected.

    `co2_int_source` (default: config.model_settings.CO2_INT_SOURCE, set from
    --co2-int-src): "steel-iq" also loads the Steel-IQ CO2 intensities matching each loaded
    grey/scrap curve (grey_ef/grey_ef_3tech/scrap_ef); "remind" leaves them None so the
    carbon policy uses A_7 instead.

    `region_set` defaults to `config.model_settings.REGION_SET` ("REMIND"). Resolving
    file paths and region-column names here (rather than at module import time) is what
    makes a runtime --region-set flag actually take effect.

    `include_scrap`: when False (default), behavior is unchanged from before scrap-EAF
    support -- `grey_exp_curve_fits` resolves to the "combined" route group (for
    "steel_iq") exactly as today, and the two new FutureRawInputs fields stay None.
    When True, also loads the "fossil_unabated" route-group grey curves (into
    `grey_exp_curve_fits_3tech`) and scrap-EAF's own curves (into
    `scrap_exp_curve_fits`) -- required for a 3-tech (green-grey-scrap) or
    single-scrap run. Raises whatever config.model_settings.resolve_scrap_supply_file
    raises (a KeyError) if `grey_supply_source` has no scrap-EAF equivalent (e.g. any
    "gsct-YYYY" source -- only "steel_iq" carries scrap-EAF fits).

    `good` defaults to `config.model_settings.GOOD` ("steel"). For a good with no fitted
    supply cost curves and no REMIND technology-share data (plastics), the three
    steel-only inputs -- the A_5b technology shares and both supply-curve fit files --
    are skipped and left None; the caller builds isoelastic supply drivers instead (see
    build_plastics_supply_curve_drivers) and splits demand via a technology-share
    override rather than A_5b. Only the fabrication-demand file is still loaded, resolved
    per good through config.model_settings.GOOD_FILE_OVERRIDES.
    """
    rs = region_set or ms.REGION_SET
    g = good or ms.GOOD
    fab_demand_file = ms.model_input_path(ms.region_set_file("FAB_DEMAND", rs, g))
    if not ms.good_has_supply_curves(g):
        return FutureRawInputs(
            fab_demand_df=_load_fab_demand_driver(fab_demand_file),
            remind_hbi_share_df=None,
            hbi_exp_curve_fits=None,
            grey_exp_curve_fits=None,
        )
    hbi_share_file = ms.model_input_path(ms.region_set_file("HBI_SHARE", rs))
    hbi_exp_supply_file = ms.model_input_path(ms.region_set_file("HBI_EXP_SUPPLY", rs))
    hbi_exclude = ms.ATLAS_HBI_EXCLUDE if rs == "ATLAS" else None

    grey_supply_filename, grey_supply_year = ms.resolve_grey_supply_file(
        grey_supply_source, rs, scrap_active=False, total=grey_total_curve
    )
    if grey_total_curve:
        print(f"Single-fossil: fossil supply curve from the 'total' route group ({grey_supply_filename}).")
    grey_supply_file = ms.model_input_path(grey_supply_filename)
    # Same scenario track for fossil, its 3-tech route group and scrap, so a "steel_iq-<scenario>"
    # source shocks every grey-side curve consistently.
    grey_scenario = ms.resolve_grey_supply_scenario(grey_supply_source)

    grey_exp_curve_fits_3tech = None
    scrap_exp_curve_fits = None
    if include_scrap:
        grey_3tech_filename, grey_3tech_year = ms.resolve_grey_supply_file(grey_supply_source, rs, scrap_active=True)
        grey_exp_curve_fits_3tech = _load_grey_exp_supply_fits(
            ms.model_input_path(grey_3tech_filename), year=grey_3tech_year,
            region_col=ms.GREY_SUPPLY_REGION_COL[rs], scenario=grey_scenario,
        )
        scrap_filename, scrap_year = ms.resolve_scrap_supply_file(grey_supply_source, rs)
        scrap_exp_curve_fits = _load_grey_exp_supply_fits(
            ms.model_input_path(scrap_filename), year=scrap_year,
            region_col=ms.GREY_SUPPLY_REGION_COL[rs], scenario=grey_scenario,
        )

    co2_int_source = co2_int_source or ms.CO2_INT_SOURCE
    if co2_int_source not in ms.CO2_INT_SOURCES:
        raise ValueError(f"Unknown co2_int_source '{co2_int_source}' (choose from {ms.CO2_INT_SOURCES})")
    grey_ef = grey_ef_3tech = scrap_ef = None
    if co2_int_source == "steel-iq":
        # Same route group / scenario decisions as the curves above (MIC3 tracks -> baseline).
        co2_scenario = ms.steel_iq_co2_scenario(grey_scenario)
        grey_ef = load_steel_iq_emission_factors(ms.resolve_grey_route_group(False), rs, co2_scenario)
        if include_scrap:
            grey_ef_3tech = load_steel_iq_emission_factors(ms.resolve_grey_route_group(True), rs, co2_scenario)
            scrap_ef = load_steel_iq_emission_factors("scrap_eaf", rs, co2_scenario)

    return FutureRawInputs(
        fab_demand_df=_load_fab_demand_driver(fab_demand_file),
        remind_hbi_share_df=_load_remind_hbi_share_driver(
            hbi_share_file, region_col=ms.region_set_column("HBI_SHARE", rs)
        ),
        hbi_exp_curve_fits=_load_hbi_exp_supply_fits(
            hbi_exp_supply_file, region_col=ms.region_set_column("HBI_EXP_SUPPLY", rs), exclude=hbi_exclude
        ),
        grey_exp_curve_fits=_load_grey_exp_supply_fits(
            grey_supply_file, year=grey_supply_year, region_col=ms.GREY_SUPPLY_REGION_COL[rs],
            scenario=grey_scenario,
        ),
        grey_exp_curve_fits_3tech=grey_exp_curve_fits_3tech,
        scrap_exp_curve_fits=scrap_exp_curve_fits,
        grey_ef=grey_ef,
        grey_ef_3tech=grey_ef_3tech,
        scrap_ef=scrap_ef,
    )


def build_future_scenario_drivers(raw_inputs: FutureRawInputs, regions: list[str], scenarios: list[str] | None = None) -> FutureScenarioDrivers:
    return build_future_demand_drivers(raw_inputs, regions, scenarios)
