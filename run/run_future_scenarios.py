"""
run_future_scenarios.py — Steel Trade Model: Future Projections
====================================================================

Driver for future projection runs. This script supports three logical
bundles and three execution stages so you can avoid re-running expensive
steps when not needed:

Bundles (select with `--run-model`):
    - green-grey       : the 2-tech (fossil vs RES) model runs; grey's supply curve is
                         the "combined" route group (scrap-EAF cost folded into fossil's)
    - green-grey-scrap : the 3-tech (fossil vs RES vs scrap) model runs; grey switches to
                         the "fossil_unabated" route group, scrap gets its own curve.
                         Not included in "both"/"all" -- select explicitly.
    - single-res       : single-technology legacy run for RES (HBI)
    - single-fossil    : single-technology legacy run for fossil/grey
    - single-scrap     : single-technology legacy run for scrap-EAF. Not included in
                         "both"/"all" -- select explicitly.
    - both             : run green-grey + single-res + single-fossil (default; historical
                         scope, unchanged by the addition of scrap)

Each bundle writes to its own outputs/<variant>/future/<bundle>/ folder (single-res/
single-fossil/single-scrap all share one "single_tech" folder, namespaced by cache key),
so running this script once per --run-model value accumulates every configuration's
results side by side rather than overwriting the previous one.

Stages (select with flags; when omitted default is to run all stages):
    - --model       : run the model and produce per-variable tables (cache)
    - --sensitivity : run the model + sensitivity sweeps (applies to green-grey only)
    - --viz         : only generate figures from an existing saved bundle
    - --all         : run model, sensitivity and visualization (same as no flags)

Carbon Pricing (select with --co2price):
    - --co2price all     : run all three configurations (none, domestic, cbam) (default)
    - --co2price cbam    : run with CBAM and CO2 price only
    - --co2price domestic : run with domestic CO2 price only
    - --co2price none     : run with no CO2 price

Export Subsidy (optional):
    - --export-subsidy     : Enable export subsidy for fossil steel from regions with CO2 pricing
    - --export-subsidy-pct : Percentage of carbon price to use as export subsidy (default: 1.0 = 100%)

Single-Tech Full Demand (optional; single-res/single-fossil/single-scrap only):
    - --single-tech-full-demand : use the full, unscaled A_6b fabrication demand as the
                                  selected technology's demand driver instead of A_5b's
                                  share-scaled value (i.e. treat its share as 1.0
                                  everywhere). Unrelated to --green-grey-share-mode.

PKBudg Scenario Selection (select with --scenario-PkBudg):
    - --scenario-PkBudg 650    : run only PkBudg650 scenario
    - --scenario-PkBudg 1000   : run only PkBudg1000 scenario (default)
    - --scenario-PkBudg both   : run both PkBudg650 and PkBudg1000 scenarios

Examples
    # Run only the green-grey model (no sensitivity, no figures):
    python run/run_future_scenarios.py --run-model green-grey --model

    # Run green-grey model and sensitivity sweeps:
    python run/run_future_scenarios.py --run-model green-grey --sensitivity

    # Generate visualization only from previously saved green-grey bundle:
    python run/run_future_scenarios.py --run-model green-grey --viz

    # Run only the single-RES legacy model and produce figures:
    python run/run_future_scenarios.py --run-model single-res --all

    # Run single-fossil using full fabrication demand instead of A_5b's BF_BOF_Share:
    python run/run_future_scenarios.py --run-model single-fossil --model --single-tech-full-demand

    # Run the 3-tech (green-grey-scrap) model:
    python run/run_future_scenarios.py --run-model green-grey-scrap --model

    # Run with export subsidy (100% of carbon price) for fossil exports:
    python run/run_future_scenarios.py --run-model green-grey --model --export-subsidy

    # Run with custom export subsidy (50% of carbon price):
    python run/run_future_scenarios.py --run-model green-grey --model --export-subsidy --export-subsidy-pct 0.5

    # Run only PkBudg1000 scenario:
    python run/run_future_scenarios.py --run-model green-grey --model --scenario-PkBudg 1000

    # Run only PkBudg650 scenario:
    python run/run_future_scenarios.py --run-model green-grey --model --scenario-PkBudg 650

Notes
    - Default behavior (no stage flags) runs model + sensitivity + viz for
        the selected bundle(s).
    - Outputs are written to the model variant output root under
        `outputs/<variant>/future/green_grey`, `.../green_grey_scrap`, and `.../single_tech`.
    - The --sensitivity elasticity sweep is only applied to single-tech runs
        (--run-model single-res/single-fossil/single-scrap/both). For green-grey sensitivity,
        generate caches at several --calib-year/--elasticity-profile values and
        compare them with run/analyze_policy_sensitivity.py or
        src/viz_carbon_accounting.py / src/viz_resource_shuffling.py --mode sensitivity.

Prerequisites:
    Run `run_history_validation.py` first to generate:
        outputs/<variant>/validation/full_results_cache.pkl

Configuration
    Quick settings are in `config/model_settings.py`:
        - `MODEL_VARIANT_DEFAULT` ("cet" or "no_cet")
        - `GENERATE_FIGURES` (bool)
"""

# =============================================================
# IMPORTS
# =============================================================
import sys
import os
import copy
import argparse
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
from src.projection import (
    build_future_scenario_drivers,
    build_hbi_exp_supply_curve_driver,
    build_grey_exp_supply_curve_driver,
    build_plastics_supply_curve_drivers,
    build_tech_supply_curve_drivers,
    load_raw_future_inputs,
    resolve_exogenous_qdc,
    build_single_tech_future_drivers,
)
from src.variants import resolve_variant
import calib_prices
from hbi_market import build_hbi_market_driver, load_hbi_market_inputs

# =============================================================
# CONFIGURATION
# =============================================================
MODEL_VARIANT = ms.MODEL_VARIANT_DEFAULT
variant       = resolve_variant(MODEL_VARIANT)
LEVELS_IDX    = variant.levels_idx

# Traded good for this run, set from --good in main(). Module-level (like ELAS and
# ms.REGION_SET) so the cache-key/meta helpers stay consistent across every call site
# without threading a parameter through each one.
GOOD = ms.GOOD

BASE_DIR   = ms.BASE_DIR
_model_dir = ms.model_output_root(MODEL_VARIANT)
output_dir = _model_dir / "future"
os.makedirs(output_dir, exist_ok=True)

# Per-region supply-curve wedge Gamma_i of the "mix_adjusted" calibration price basis, set in
# main() by calib_prices.recalibrate(); empty for every other basis (no curve scaling).
PRICE_WEDGE: dict = {}
PRICE_WEDGE_CALIB_YEAR: int | None = None
# Years the HBI market's DRI trade costs were averaged over (--hbi-market; set in main()).
HBI_TRADE_COST_YEARS: list[int] = []

REGION_CSV    = ms.model_input_path(ms.FILE_REGION_MAPPING)
GEOJSON_CACHE = BASE_DIR / "outputs" / "world_countries_110m.geojson"

ELAS               = ms.ELAS_FUTURE.copy()
GENERATE_FIGURES   = ms.GENERATE_FIGURES
SENSITIVITY_VALUES = ms.SENSITIVITY_VALUES  # single-tech elasticity sweep only (see --sensitivity); green-grey now uses --elasticity-profile

# Set on the first solve_trade_model() call across the whole script run (see _run_scenario),
# so the LaTeX/PDF equation export -- structural, not data-dependent -- is refreshed exactly
# once per run rather than once per scenario/carbon-config/year.
_DIAGNOSTICS_EXPORTED = False


# =============================================================
# CARBON CONFIGURATION HELPERS
# =============================================================


def _get_selected_scenarios(scenario_selection):
    """Return list of scenario names based on CLI selection.
    
    Parameters
    ----------
    scenario_selection : str
        One of: "650", "1000", "both"
        - "650": Run only PkBudg650 scenario
        - "1000": Run only PkBudg1000 scenario  
        - "both": Run both PkBudg650 and PkBudg1000 scenarios
    
    Returns
    -------
    list[str]
        List of scenario names to run
    """
    if scenario_selection == "both":
        return ["PkBudg650", "PkBudg1000"]
    elif scenario_selection == "650":
        return ["PkBudg650"]
    elif scenario_selection == "1000":
        return ["PkBudg1000"]
    else:
        return ["PkBudg650", "PkBudg1000"]  # fallback


def _get_carbon_configs(co2price_mode, export_subsidy_enabled=False, export_subsidy_pct=1.0):
    """Get carbon pricing configurations based on co2price mode and export subsidy settings.
    
    When export_subsidy_enabled=True, generates PAIRS of configurations for each base config:
    - One WITHOUT export subsidy
    - One WITH export subsidy (only for configs where carbon_tax=True)
    
    Parameters
    ----------
    co2price_mode : str
        One of: "all" (default), "cbam", "domestic", "none"
        - "all": Run all three configurations (none, domestic, cbam)
        - "cbam": Run only CBAM with CO2 price (carbon_tax=True, cbam=True)
        - "domestic": Run only domestic CO2 price (carbon_tax=True, cbam=False)
        - "none": Run only no CO2 price (carbon_tax=False, cbam=False)
    export_subsidy_enabled : bool
        Whether to include export subsidy variants
    export_subsidy_pct : float
        Percentage of carbon price to use as export subsidy
    
    Returns
    -------
    list[tuple]
        Each tuple: (suffix, carbon_tax_enabled, cbam_enabled, export_subsidy_enabled, export_subsidy_pct)
    """
    # Define base configurations based on co2price_mode
    if co2price_mode == "all":
        base_configs = [
            ("_NO_CO2PRICE", False, False),
            ("_DOMESTIC_CO2PRICE", True, False),
            ("_CBAM", True, True),
        ]
    elif co2price_mode == "cbam":
        base_configs = [("", True, True)]
    elif co2price_mode == "domestic":
        base_configs = [("", True, False)]
    elif co2price_mode == "none":
        base_configs = [("", False, False)]
    else:
        raise ValueError(f"Unknown co2price mode: {co2price_mode}. Use 'all', 'cbam', 'domestic', or 'none'.")
    
    configs = []
    
    for suffix, carbon_tax, cbam in base_configs:
        # Always add the base configuration (without export subsidy)
        configs.append((suffix, carbon_tax, cbam, False, 0.0))
        
        # If export subsidy is enabled AND this config has carbon tax,
        # add a variant WITH export subsidy
        if export_subsidy_enabled and carbon_tax:
            pct_int = int(export_subsidy_pct * 100)
            export_suffix = f"{suffix}_EXPORTSUBSIDY{pct_int}"
            configs.append((export_suffix, carbon_tax, cbam, True, export_subsidy_pct))
    
    return configs


# =============================================================
# CACHE KEY GENERATION
# =============================================================

def _long_path(path: Path) -> str:
    """Windows long-path-safe string for `path` (str(path) unchanged elsewhere).

    future_results_cache_*.pkl filenames are long by design -- every CLI switch
    that affects results is encoded for provenance (see _get_human_cache_key) --
    and combined with this repo's outputs/output_no_cet/future/<bundle>/cache/
    layout, some configurations (particularly single_tech and green-grey-scrap,
    whose bundle/run-model names are themselves longer) cross Windows' classic
    260-character MAX_PATH. open()/os.rename() on a path past that limit fails
    with "WinError 3: The system cannot find the path specified" even though the
    path is well-formed -- prefixing with \\\\?\\ opts into the Win32
    extended-length path API (up to ~32,767 chars) instead of truncating the
    (human-readable, provenance-bearing) filename to fit.
    """
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def _cache_exists(path: Path) -> bool:
    """Long-path-safe existence check -- Path.exists() silently returns False
    (not an error) for a path past MAX_PATH without the \\\\?\\ prefix, even
    when the file is genuinely there. Confirmed empirically: Path.glob() on the
    parent directory lists such files fine (directory enumeration isn't subject
    to the same limit), but a direct Path.exists()/open() on the full path is.
    """
    return os.path.exists(_long_path(path))


# Fixed, one-way display abbreviations used by _get_human_cache_key() below --
# every other value for these two parameters is shown unabbreviated.
_RUN_MODEL_KEY_ABBREV = {"green-grey-scrap": "grn-gry-scrp"}
_ALPHA_GREEN_KEY_ABBREV = {"historic": "hist", "homogeneous": "homog"}


def _shorten_calib_tag(calib_year) -> str:
    """'2022' -> '22', 'average-2022' -> 'avg-22', 'base' -> 'base' (non-numeric
    values pass through unchanged after the "average-" prefix check). Safe because
    every calib_year in use falls in 1995-2024 (see --calib-year's help), so the
    trailing 2 digits are never ambiguous within that range."""
    s = str(calib_year) if calib_year is not None else "none"
    prefix = ""
    if s.startswith("average-"):
        prefix, s = "avg-", s[len("average-"):]
    if s.isdigit() and len(s) == 4:
        s = s[-2:]
    return prefix + s


def _get_human_cache_key(run_model, co2price_mode, alpha_green, green_grey_share_mode, projection_years,
                         export_subsidy=False, export_subsidy_pct=1.0, scenario_pkbudg="both",
                         calib_year="base", elasticities=None, carbon_price_bound="MID",
                         grey_supply_source=None, region_set=None, single_tech_full_demand=False,
                         co2_int_source=None, cbam_basis=None):
    """Generate a deterministic, human-readable cache key from CLI parameters.

    The key is a pure function of the run's configuration (no timestamp), so
    rerunning with identical parameters reuses the same cache file instead of
    accumulating a new one. Run history/provenance is instead recorded inside
    the cache itself (see the "meta" dict in _save_bundle_outputs) and in the
    append-only outputs/run_manifest.csv.

    The elasticity segment encodes the actual sigma_dom/sigma_imp/sigma_tech
    values (not the profile name), so the filename itself shows what was used
    even for the "default" profile, and changes automatically if those values
    change later -- instead of two differently-configured runs both landing
    on an ambiguous "elas-default" filename.

    Several segments are abbreviated purely to keep the resulting path under
    Windows' 260-character MAX_PATH (see _long_path/_cache_exists below for the
    belt-and-suspenders fix on top of this) -- notably "green-grey-scrap" -> the
    17-char run_model value that, combined with the equally-long
    outputs/.../green_grey_scrap/cache/ folder it lives under, was the one
    combination that actually crossed the limit. Every abbreviation here is a
    fixed, one-way display transform (see the per-parameter docstrings below for
    which); nothing about the key is ever parsed back apart by code -- the "meta"
    dict inside the cache and outputs/run_manifest.csv are the authoritative,
    structured record of a run's configuration, so shortening the filename loses
    no information a caller actually depends on.

    Creates filenames like:
        green-grey_cbam_hist_equal_noexpsdy_1000_2050_cal-base_sdom2.5_simp6.0_stech6.0_CO2-MID_steel-iq_REMIND.pkl
        green-grey_domestic_hist_shares_expsdy100_both_2025-2070_cal-20_sdom2.5_simp6.0_stech6.0_CO2-LOW_gsct-2021_REMIND.pkl
        grn-gry-scrp_cbam_hist_equal_noexpsdy_1000_2050_cal-avg-22_sdom2.5_simp6.0_stech6.0_CO2-MID_steel-iq_ATLAS.pkl
        single-fossil-fulldem_all_hist_equal_noexpsdy_1000_2035-2050_cal-22_sdom6.0_simp8.0_stech8.0_CO2-MID_steel-iq_REMIND.pkl

    Parameters
    ----------
    run_model : str
        Model variant (e.g., "green-grey", "single-res", "both"). Displayed as-is
        except "green-grey-scrap", which is abbreviated to "grn-gry-scrp" in the key.
    co2price_mode : str
        CO2 price mode (e.g., "cbam", "domestic", "none")
    alpha_green : str
        Alpha green mode (e.g., "historic", "homogeneous"). Displayed abbreviated:
        "hist"/"homog".
    green_grey_share_mode : str
        Green/grey share mode (e.g., "equal", "shares")
    projection_years : list[int]
        List of projection years (e.g., [2035, 2040, 2050])
    export_subsidy : bool
        Whether export subsidy is enabled
    export_subsidy_pct : float
        Export subsidy percentage
    scenario_pkbudg : str
        PKBudg scenario selection (e.g., "650", "1000", "both")
    calib_year : str
        --calib-year CLI value (e.g., "base", "2020", "average-2020"). Displayed as
        "cal-{year}", with "average-" shortened to "avg-" and any 4-digit year
        shortened to its last 2 digits (e.g. "average-2020" -> "cal-avg-20") -- safe
        since every calib_year in use falls in 1995-2024 (see --calib-year's own
        help), so the trailing 2 digits are never ambiguous.
    elasticities : dict
        Resolved elasticities dict (e.g. config.model_settings.ELASTICITY_PROFILES[profile]);
        must contain "sigma_dom", "sigma_imp", "sigma_tech".
    carbon_price_bound : str
        --co2price-bound CLI value (e.g. "LOW", "MID", "HIGH", "MAX") -- which EU ETS
        price trajectory (Bound column) was used. Displayed as "CO2-{bound}".
    grey_supply_source : str, optional
        --grey-supply-source CLI value (e.g. "gsct-2017", "gsct-2021", "steel_iq") --
        which grey/fossil steel supply-curve data source was used (default:
        config.model_settings.GREY_SUPPLY_SOURCE_DEFAULT if not provided). Always
        appended to the cache key -- unlike an early version of this function, a
        no-suffix filename never existed here, so it can't be ambiguous about which
        source produced it even after GREY_SUPPLY_SOURCE_DEFAULT itself changes later
        (it already has, more than once). Displayed with underscores replaced by
        hyphens (e.g. "steel_iq" -> "steel-iq") and no "grey-" prefix -- position in
        the key is what identifies this segment, not a label.
    region_set : str, optional
        --region-set CLI value ("REMIND" or "ATLAS", default: config.model_settings.REGION_SET
        if not provided). Always appended to the cache key, for the same reason as
        grey_supply_source above -- so a REMIND and an ATLAS run of otherwise-identical
        configuration never collide, and the filename never depends on what REGION_SET
        happens to default to when it was created. Displayed as the bare value
        (e.g. "REMIND"), no "region-" prefix, since it's always the last segment.
    single_tech_full_demand : bool, optional
        --single-tech-full-demand CLI value -- only meaningful for single-tech
        run_model values ("single-res"/"single-fossil"/"single-scrap"). When True,
        appends a "-fulldem" suffix directly onto the run_model segment (e.g.
        "single-fossil-fulldem") so a full-demand run never collides with, or
        overwrites, the default A_5b-share-scaled cache for the same configuration.
        When False (default, and always for green-grey/green-grey-scrap runs),
        emits nothing -- existing filenames are completely unaffected.
    co2_int_source : str, optional
        --co2-int-src value ("steel-iq"/"remind", default: config.model_settings.CO2_INT_SOURCE).
        Appended as "_co2int-<source>" only for the non-default source.
    cbam_basis : str, optional
        --cbam-basis value (default: config.model_settings.CBAM_BASIS). Appended as
        "_cbam-imp"/"_cbam-prod" (ms.CBAM_BASIS_KEY_TAG) only for a non-default basis and
        a multi-tech run_model (single-tech runs ignore it); a tech/import-average blend
        (ms.CBAM_IMPORT_WEIGHT > 0, --cbam-import-weight) as "_cbam-impw<pct>"
        (ms.cbam_key_tag).

    The --coalition members (ms.COALITION) are appended as ms.COALITION_KEY_TAG, e.g.
    "_coal-CA-NE" (see config.model_settings.coalition_key_tag); nothing without --coalition.

    Returns
    -------
    str
        Human-readable, deterministic cache key string
    """
    def sanitize(s):
        """Replace problematic characters with underscores, preserve hyphens."""
        if s is None:
            return "none"
        return str(s).replace(" ", "_").replace("/", "_").replace(":", "_")

    grey_supply_source = grey_supply_source or ms.GREY_SUPPLY_SOURCE_DEFAULT

    # Format years: single year or range
    if projection_years:
        if len(projection_years) == 1:
            years_str = str(projection_years[0])
        else:
            years_str = f"{min(projection_years)}-{max(projection_years)}"
    else:
        years_str = "all"

    # Add export subsidy info to cache key
    subsidy_part = "noexpsdy" if not export_subsidy else f"expsdy{int(export_subsidy_pct*100)}"

    elasticities = elasticities or {}
    elas_tag = (
        f"sdom{float(elasticities.get('sigma_dom', 0.0)):.1f}_"
        f"simp{float(elasticities.get('sigma_imp', 0.0)):.1f}_"
        f"stech{float(elasticities.get('sigma_tech', 0.0)):.1f}"
    )

    region_set = region_set or ms.REGION_SET
    full_demand_tag = "-fulldem" if single_tech_full_demand else ""
    # CO2-intensity source (ms.CO2_INT_SOURCE, set from --co2-int-src): tagged only when it
    # isn't the default, keeping default paths short (MAX_PATH).
    co2_int_source = co2_int_source or ms.CO2_INT_SOURCE
    co2_int_tag = "" if co2_int_source == ms.CO2_INT_SOURCE_DEFAULT else f"_co2int-{sanitize(co2_int_source)}"
    # Single-tech runs ignore the CBAM basis (one good), so they never carry the tag.
    cbam_basis_tag = "" if str(run_model).startswith("single") else ms.cbam_key_tag(cbam_basis)
    # Global scrap cap: tagged only when it applies (green-grey-scrap with ms.SCRAP_CAP on),
    # so untagged green-grey-scrap caches are the uncapped runs.
    scrap_cap_tag = ms.SCRAP_CAP_KEY_TAG if (ms.SCRAP_CAP and _parse_run_model(str(run_model))[1]) else ""
    # HBI market (--hbi-market, only allowed with green-grey/green-grey-scrap): "_hbi", plus
    # "-s<EUR/t>" for a non-default import surcharge.
    hbi_tag = ms.hbi_market_key_tag()
    # Single-fossil green-grey runs on the A_11d "total" fossil curve (ms.grey_total_curve_active):
    # tagged so they never reuse a cache built on the "combined" curve.
    grey_total_tag = (
        ms.GREY_TOTAL_KEY_TAG
        if ms.grey_total_curve_active(green_grey_share_mode, grey_supply_source, _parse_run_model(str(run_model))[0])
        else ""
    )
    key = (
        f"{sanitize(_RUN_MODEL_KEY_ABBREV.get(run_model, run_model))}{full_demand_tag}_"
        f"{sanitize(co2price_mode)}_"
        f"{sanitize(_ALPHA_GREEN_KEY_ABBREV.get(alpha_green, alpha_green))}_"
        f"{sanitize(green_grey_share_mode)}_"
        f"{sanitize(subsidy_part)}_"
        f"{sanitize(scenario_pkbudg)}_"
        f"{years_str}_"
        f"cal-{_shorten_calib_tag(calib_year)}_"
        f"{elas_tag}_"
        f"CO2-{sanitize(carbon_price_bound)}_"
        f"{sanitize(grey_supply_source).replace('_', '-')}_"
        f"{sanitize(region_set)}"
        f"{co2_int_tag}"
        f"{cbam_basis_tag}"
        f"{ms.COALITION_KEY_TAG}"
        f"{ms.calib_price_key_tag()}"
        f"{scrap_cap_tag}"
        f"{hbi_tag}"
        f"{grey_total_tag}"
    )
    if grey_supply_source != ms.GREY_SUPPLY_SOURCE_DEFAULT:
        key += f"_grey-{sanitize(grey_supply_source)}"
    region_set = region_set or ms.REGION_SET
    if region_set != "REMIND":
        key += f"_region-{sanitize(region_set)}"
    # Only appended for a non-steel good, so every existing steel cache filename is
    # unchanged while steel and plastics runs of otherwise-identical configuration
    # never collide. eta_s is appended here too because the plastics elasticity
    # profiles differ only in eta_s (elas_tag above only encodes the sigmas), so
    # without it eta_s_0.5/1.0/1.5/3.0 would all share one cache file; steel profiles
    # never vary eta_s, so steel filenames stay unchanged.
    if GOOD != "steel":
        key += f"_good-{sanitize(GOOD)}"
        key += f"_etas{float(elasticities.get('eta_s', 0.0)):.1f}"
    return key


def _figures_subdir_name(cache_key: str) -> str:
    """Short, unique subfolder name for a run's figures, derived from its cache key.

    Full cache keys (now including calib-year/elasticity-profile segments) can be
    long enough that `bundle_dir / cache_key / <figure_name>.png` risks exceeding
    Windows' 260-character MAX_PATH once nested under the existing output tree.
    Truncate to a short human-readable prefix plus a hash for uniqueness; the full
    identity is always recoverable via the cache's "meta" dict or run_manifest.csv.
    """
    import hashlib
    short_hash = hashlib.sha1(cache_key.encode()).hexdigest()[:8]
    return f"{cache_key[:40].rstrip('_')}_{short_hash}"


def _get_git_commit_hash() -> str | None:
    """Best-effort short git commit hash for run provenance; never raises."""
    import subprocess
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_root, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _append_run_manifest(meta: dict, cache_path: Path) -> None:
    """Append one row describing this run to outputs/run_manifest.csv.

    This is the append-only index of every run's configuration; it lets you
    find/compare runs (e.g. by calib_year or elasticity_profile) without
    opening every pickle. Best-effort: a locked/open manifest file must never
    fail the run itself.
    """
    import csv
    import json
    try:
        manifest_path = ms.OUTPUTS_DIR / "run_manifest.csv"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp": meta.get("timestamp"),
            "cache_key": meta.get("cache_key"),
            "bundle_name": meta.get("bundle_name"),
            "calib_year": meta.get("calib_year"),
            "elasticity_profile": meta.get("elasticity_profile"),
            "elasticities": json.dumps(meta["elasticities"]) if meta.get("elasticities") else "",
            "alpha_green": meta.get("alpha_green"),
            "co2price_mode": meta.get("co2price_mode"),
            "green_grey_share_mode": meta.get("green_grey_share_mode"),
            "grey_supply_source": meta.get("grey_supply_source"),
            "scenario_pkbudg": meta.get("scenario_pkbudg"),
            "projection_years": json.dumps(meta["projection_years"]) if meta.get("projection_years") else "",
            "export_subsidy": meta.get("export_subsidy_enabled"),
            "export_subsidy_pct": meta.get("export_subsidy_pct"),
            "run_model": meta.get("run_model"),
            "single_tech_full_demand": meta.get("single_tech_full_demand", False),
            "git_commit": meta.get("git_commit") or "",
            "cache_path": str(cache_path),
            "figures_dir": meta.get("figures_dir") or "",
        }
        file_exists = manifest_path.exists()
        with open(manifest_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception as exc:
        print(f"  [WARN] Could not write run manifest: {exc}")


def create_region_diagnostics_df(fdfs): ####

    import pandas as pd
    """
    Build a region-level diagnostic DataFrame from model results.

    Input: fdfs dict from core_equation.py solve_trade_model()
    Output: DataFrame with index=region and columns:
      - qsc, psc (supply qty/price)
      - qsc_RES, psc_RES, qsc_fossil, psc_fossil (tech supply)
      - qdc, pdc (total demand qty/price)
      - qd, pd (domestic qty/price)
      - qd_RES, pd_RES, qd_fossil, pd_fossil (tech domestic)
      - qm, qm_RES, qm_fossil (imports qty)
      - value_supply, value_demand, value_dom (products)
      - value_dom_RES, value_dom_fossil (tech products)
    """

    # Standardize all DataFrames to use 'i' as region column
    def _std(df):
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        if 'region' in df.columns and 'i' not in df.columns:
            df = df.rename(columns={'region': 'i'})
        # Result tables stack every projection year (a 'year' column). This diagnostics
        # table is a per-region snapshot with prices/products that can't be summed over
        # years, so collapse to the final projection year (one row per region/tech).
        if 'year' in df.columns and not df['year'].dropna().empty:
            df = df[df['year'] == df['year'].max()]
        return df

    # Extract and standardize
    qsc   = _std(fdfs.get('qsc'  , pd.DataFrame()))
    psc   = _std(fdfs.get('psc'  , pd.DataFrame()))
    qdc   = _std(fdfs.get('qdc'  , pd.DataFrame()))
    pdc   = _std(fdfs.get('pdc'  , pd.DataFrame()))
    qd    = _std(fdfs.get('qd'   , pd.DataFrame()))
    pdom    = _std(fdfs.get('pd'   , pd.DataFrame()))
    qm    = _std(fdfs.get('qm'   , pd.DataFrame()))
    pm    = _std(fdfs.get('pm'   , pd.DataFrame()))
    qsc_e = _std(fdfs.get('qsc_e', pd.DataFrame()))
    psc_e = _std(fdfs.get('psc_e', pd.DataFrame()))
    qd_e  = _std(fdfs.get('qd_e' , pd.DataFrame()))
    pd_e  = _std(fdfs.get('pd_e' , pd.DataFrame()))
    qm_e  = _std(fdfs.get('qm_e' , pd.DataFrame()))
    pm_e  = _std(fdfs.get('pm_e' , pd.DataFrame()))
    q_ij_e = _std(fdfs.get('q_ij_e', pd.DataFrame()))
    co2_df = _std(fdfs.get('co2_emissions', pd.DataFrame()))  # NEW

    # Collect all regions
    regions = set()
    for df in [qsc, psc, qdc, pdc, qd, pdom, qm, pm, qsc_e, psc_e, qd_e, pd_e, qm_e, pm_e, q_ij_e]:
        if not df.empty and 'i' in df.columns:
            regions.update(df['i'].unique())
    regions = sorted(regions)

    out = pd.DataFrame(index=regions)

    # Helper: extract column from df, return Series with region index
    def _get(df, col, default=0.0):
        if df.empty or col not in df.columns:
            return pd.Series(default, index=regions)
        return df.set_index('i')[col].reindex(regions, fill_value=default)

    # Units: qsc*, qd_<tech>, q_i_imp*, q_j_exp* and qdc are physical tonnes (the model's
    # leaves; qdc = tonnes received). qd, qm and qm_<tech> are CES composites (index units)
    # and pd, pm, pm_<tech>, pdc their CES price indices -- composite x index is a valid
    # spending value, but a composite is never compared with tonnes below.
    techs = (
        [t for t in ms.TECH_ORDER_DEFAULT if not qsc_e.empty and t in set(qsc_e['e'])]
        or ['RES', 'fossil']
    )

    # Aggregate supply
    out['qsc'] = _get(qsc, 'production')
    out['psc'] = _get(psc, 'price_agg')

    # Tech-specific supply
    for tech in techs:
        mask = (qsc_e.get('e', '') == tech) if not qsc_e.empty else False
        out[f'qsc_{tech}'] = _get(qsc_e[mask] if not qsc_e.empty else pd.DataFrame(), 'production_e')
        mask = (psc_e.get('e', '') == tech) if not psc_e.empty else False
        out[f'psc_{tech}'] = _get(psc_e[mask] if not psc_e.empty else pd.DataFrame(), 'price_supply_e')

    # Demand: qdc in tonnes received (= exogenous demand under the tonnage closure);
    # qdc_composite is the CES composite that pairs with pdc.
    qdc_comp = _std(fdfs.get('qdc_composite', pd.DataFrame()))
    out['qdc'] = _get(qdc, 'q_tot')
    out['qdc_composite'] = _get(qdc_comp, 'q_comp', default=float('nan'))
    out['pdc'] = _get(pdc, 'price_comp')

    # Domestic demand (CES composite) and its price index
    out['qd'] = _get(qd, 'q_dom')
    out['pd'] = _get(pdom, 'price_dom')

    # Tech-specific domestic sales (tonnes) and producer prices (EUR/t)
    for tech in techs:
        mask = (qd_e.get('e', '') == tech) if not qd_e.empty else False
        out[f'qd_{tech}'] = _get(qd_e[mask] if not qd_e.empty else pd.DataFrame(), 'q_dom_e')
        mask = (pd_e.get('e', '') == tech) if not pd_e.empty else False
        out[f'pd_{tech}'] = _get(pd_e[mask] if not pd_e.empty else pd.DataFrame(), 'price_dom_e')

    # Imports (CES composite) and import price index
    out['qm'] = _get(qm, 'q_imp')
    out['pm'] = _get(pm, 'price_imp')

    # Tech-specific imports (CES composite) and import price indices
    for tech in techs:
        mask = (qm_e.get('e', '') == tech) if not qm_e.empty else False
        out[f'qm_{tech}'] = _get(qm_e[mask] if not qm_e.empty else pd.DataFrame(), 'q_imp_e')
        mask = (pm_e.get('e', '') == tech) if not pm_e.empty else False
        out[f'pm_{tech}'] = _get(pm_e[mask] if not pm_e.empty else pd.DataFrame(), 'price_imp_e')

    if not q_ij_e.empty:
        # Bilateral imports summed over exporters (i) for each importer (j)
        # Total across all techs
        total_qi_imp = q_ij_e.groupby('j')['quantity_e'].sum().reset_index()
        total_qi_imp = total_qi_imp.rename(columns={'j': 'i'})
        out['q_i_imp'] = _get(total_qi_imp, 'quantity_e')
        # By tech
        for tech in techs:
            tech_qi_imp = q_ij_e[q_ij_e['e'] == tech].groupby('j')['quantity_e'].sum().reset_index()
            tech_qi_imp = tech_qi_imp.rename(columns={'j': 'i'})
            out[f'q_i_imp_{tech}'] = _get(tech_qi_imp, 'quantity_e')

        # Bilateral exports summed over importers (j) for each exporter (i)
        total_qj_exp = q_ij_e.groupby('i')['quantity_e'].sum().reset_index()
        out['q_j_exp'] = _get(total_qj_exp, 'quantity_e')
        for tech in techs:
            tech_qj_exp = q_ij_e[q_ij_e['e'] == tech].groupby('i')['quantity_e'].sum().reset_index()
            out[f'q_j_exp_{tech}'] = _get(tech_qj_exp, 'quantity_e')
    else:
        # Initialize to zeros if q_ij_e is empty to prevent KeyErrors later
        out['q_i_imp'] = pd.Series(0.0, index=regions)
        out['q_j_exp'] = pd.Series(0.0, index=regions)
        for tech in techs:
            out[f'q_i_imp_{tech}'] = pd.Series(0.0, index=regions)
            out[f'q_j_exp_{tech}'] = pd.Series(0.0, index=regions)

    # --- Balance checks, all in tonnes (each should be ~0 except qsc-qdc = net exports) ---
    out['qsc-qdc'] = out['qsc'] - out['qdc']  # net exports (tonnes); sums to 0 globally
    out['qsc-sum(qsc_e)'] = out['qsc'] - sum(out[f'qsc_{t}'] for t in techs)
    # Tonnes received (domestic sales + imported tonnes) vs demand: the tonnage closure.
    out['qdc-(qd_e+q_i_imp)'] = out['qdc'] - (sum(out[f'qd_{t}'] for t in techs) + out['q_i_imp'])
    for tech in techs:
        # Per-tech market clearing: production = domestic sales + exports.
        out[f'qsc-qd-qexp_{tech}'] = out[f'qsc_{tech}'] - out[f'qd_{tech}'] - out[f'q_j_exp_{tech}']

    # --- Values (EUR) ---
    # Production value from per-tech producer prices (psc itself is not solved in the CES model).
    for tech in techs:
        out[f'vsc_{tech}'] = out[f'qsc_{tech}'] * out[f'psc_{tech}']
    out['vsc'] = sum(out[f'vsc_{t}'] for t in techs)
    # Spending: CES composite x its price index (exact CES expenditure identities).
    out['vdc'] = out['qdc_composite'] * out['pdc']
    out['vd']  = out['qd'] * out['pd']
    out['vm']  = out['qm'] * out['pm']
    for tech in techs:
        out[f'vd_{tech}'] = out[f'qd_{tech}'] * out[f'pd_{tech}']
        out[f'vm_{tech}'] = out[f'qm_{tech}'] * out[f'pm_{tech}']
    # Average delivered price per tonne = spending / tonnes received.
    out['p_avg_per_t'] = out['vdc'] / out['qdc'].where(out['qdc'] > 0)

    # CES expenditure identities (each should be ~0)
    out['vdc-vd-vm'] = out['vdc'] - out['vd'] - out['vm']
    out['vd-sum(vd_e)'] = out['vd'] - sum(out[f'vd_{t}'] for t in techs)
    out['vm-sum(vm_e)'] = out['vm'] - sum(out[f'vm_{t}'] for t in techs)
    # Supply value minus spending: not an identity (trade costs, CBAM, rebates sit in between).
    out['vsc-vdc'] = out['vsc'] - out['vdc']

    # Add CO2 emissions if available
    out['co2_emissions'] = _get(co2_df, 'co2_emissions')

    # Add total row summing all q* and v* columns
    qv_cols = [c for c in out.columns if c.startswith(('q', 'v', 'co2'))]
    total_values = out[qv_cols].sum().to_dict()
    if 'scenario' in out.columns:
        total_values['scenario'] = 'TOTAL'
    if 'co2_emissions' in out.columns:
        total_values['co2_emissions'] = float(out['co2_emissions'].sum())
    out.loc['TOTAL'] = total_values
    
    return out.fillna(0.0) ####


# =============================================================
# SCENARIO RUNNER
# =============================================================

# --green-grey-share-mode values that deliberately collapse the CES nest to a single
# technology everywhere, via drivers["tech_share_override"] (a per-tech share dict --
# see core_equation._build_green_grey_share_tables) -- distinct from --run-model
# single-res/single-fossil/single-scrap, which route to the older single-technology
# aggregate model instead of the CES nest. "single-scrap" is only meaningful for a
# --run-model green-grey-scrap run (the only bundle where "scrap" is a structurally
# active technology in the CES nest to begin with) -- _run_scenario raises a clear
# error if it's requested without scrap curves wired in.
_SINGLE_TECH_SHARE_MODE_OVERRIDES = {
    "single-RES": {"fossil": 0.0, "RES": 1.0},
    "single-fossil": {"fossil": 1.0, "RES": 0.0},
    "single-scrap": {"fossil": 0.0, "RES": 0.0, "scrap": 1.0},
}


def _run_scenario(
    scen_name,
    proj_yrs,
    params_base_yr,
    base_levels_base_yr,
    regions,
    hbi_exp_curve_fits=None,
    grey_exp_curve_fits=None,
    scrap_exp_curve_fits=None,
    driver_qdc=None,
    elas_override=None,
    green_grey_nest_override=None,
    supply_curves_override=None,
    supply_curves_by_tech_override=None,
    alpha_green_mode_override=None,
    trade_tech=None,
    cbam_enabled=True,
    carbon_tax_enabled=True,
    green_grey_share_mode_override=None,
    export_subsidy_enabled=False,
    export_subsidy_pct=1.0,
    carbon_price_bound=None,
    good=None,
    grey_ef=None,
    scrap_ef=None,
    cbam_basis=None,
    scrap_cap_by_year=None,
    hbi_inputs=None,
):
    """Solve the trade model and return per-variable result tables.

    grey_ef / scrap_ef: Steel-IQ CO2 intensities {region: tCO2/t} matching
    grey_exp_curve_fits / scrap_exp_curve_fits (FutureRawInputs.grey_ef[_3tech]/scrap_ef).
    Passed to the carbon policy as drivers["emission_factor"/"emission_factor_scrap"];
    None (--co2-int-src remind) leaves src/policy.py on A_7.
    cbam_basis: drivers["cbam_basis"]; None uses config.model_settings.CBAM_BASIS (set from
    --cbam-basis).
    scrap_cap_by_year: {year: Mt} global scrap cap (ms.scrap_cap_by_year()), passed as
    drivers["scrap_cap_Mt"]; None = no cap. A projection year missing from it is an error.
    hbi_inputs: src/hbi_market.HbiMarketInputs (--hbi-market); each year's drivers["hbi_market"]
    is built from it. None = no HBI market.
    """
    global _DIAGNOSTICS_EXPORTED
    _ELAS        = elas_override if elas_override is not None else ELAS
    _good        = good or GOOD
    struct_params = tuple(p.copy() for p in params_base_yr[:LEVELS_IDX])
    base_lev      = copy.deepcopy(base_levels_base_yr)
    # Allow callers to override the supply-curve dicts (useful for single-tech runs).
    use_dynamic_supply_curves = supply_curves_override is None and supply_curves_by_tech_override is None
    _eta_fallback = _ELAS.get("eta_s")

    def _supply_drivers_for_year(yr):
        """Build the HBI/grey supply-curve driver dicts for one projection year.

        HBI fit curves only exist for a handful of years (e.g. 2030/2035/2050), so each
        projection year is matched to its nearest available fit year here rather than
        reusing one fixed curve across the whole horizon. Any region with no fit at all
        (e.g. the documented CAM gap) falls back to a stylised elasticity curve built
        from that region's own base-year (price, qty) point -- see
        build_tech_supply_curve_drivers()'s docstring in src/projection.py.

        For a good with no fitted supply cost curves at all (plastics), every
        (tech, region) gets that same stylised elasticity curve instead. Building it
        here rather than once in main() is deliberate: the elasticity comes from
        `_ELAS` (i.e. honours elas_override), so an --elasticity-profile run actually
        changes the supply response rather than silently reusing the default eta_s.
        """
        if not use_dynamic_supply_curves:
            return supply_curves_override or {}, supply_curves_by_tech_override or {}
        if not ms.good_has_supply_curves(_good):
            return {}, build_plastics_supply_curve_drivers(
                regions, base_lev, _eta_fallback,
            )
        if trade_tech is not None:
            t = trade_tech.lower()
            if t in ("res", "hbi"):
                return build_hbi_exp_supply_curve_driver(
                    hbi_exp_curve_fits, regions, year=yr, base_levels=base_lev, eta_fallback=_eta_fallback,
                ), {}
            if t in ("scrap", "eaf", "scrap_eaf"):
                return build_grey_exp_supply_curve_driver(
                    scrap_exp_curve_fits, regions, year=yr, base_levels=base_lev, eta_fallback=_eta_fallback,
                ), {}
            if t in ("fossil", "grey", "bf_bof"):
                return build_grey_exp_supply_curve_driver(
                    grey_exp_curve_fits, regions, year=yr, base_levels=base_lev, eta_fallback=_eta_fallback,
                ), {}
            raise ValueError(f"Unknown tech '{trade_tech}' for single-tech supply driver")
        hbi   = build_hbi_exp_supply_curve_driver(
            hbi_exp_curve_fits, regions, year=yr, base_levels=base_lev, eta_fallback=_eta_fallback,
        )
        tech  = build_tech_supply_curve_drivers(
            hbi_exp_curve_fits, grey_exp_curve_fits, regions, year=yr,
            base_levels=base_lev, eta_fallback=_eta_fallback,
            scrap_curves=scrap_exp_curve_fits,
        )
        if PRICE_WEDGE:
            # "mix_adjusted" calibration price basis: every technology's curve of region i
            # is scaled by Gamma_i(yr) (carbon cost stays on top, unscaled).
            wedge = calib_prices.wedge_for_year(PRICE_WEDGE, yr, PRICE_WEDGE_CALIB_YEAR)
            hbi = calib_prices.apply_price_wedge({"RES": hbi}, wedge)["RES"]
            tech = calib_prices.apply_price_wedge(tech, wedge)
        return hbi, tech

    all_results = {}
    driver_log  = []

    for yr in proj_yrs:
        # If no demand driver was provided, skip this year
        if driver_qdc is None:
            print(f"    {yr}: SKIPPED – no demand driver provided")
            continue

        # Try to resolve exogenous demand for this year; if values are missing
        # or the total exogenous demand across regions is effectively zero,
        # skip the year to avoid the trivial (lower-bound) solution the MCP
        # returns when anchor demand is zero for the multi-tech decomposition.
        try:
            exog_qdc = resolve_exogenous_qdc(driver_qdc, yr, regions)
        except Exception as exc:
            print(f"    {yr}: SKIPPED – missing driver values for year {yr}: {exc}")
            continue

        total_qdc = sum(float(exog_qdc.get(r, 0.0) or 0.0) for r in regions)
        if total_qdc <= 1e-9:
            print(f"    {yr}: SKIPPED – exog_qdc all zero (sum={total_qdc:.3g}); skipping to avoid trivial solution")
            continue

        hbi_driver, tech_drivers = _supply_drivers_for_year(yr)

        drivers = {}
        drivers["exog_qdc"] = exog_qdc
        drivers["green_grey_nest"] = (
            green_grey_nest_override if green_grey_nest_override is not None else ms.FUTURE_GREEN_GREY_NEST
        )
        drivers["alpha_green_mode"] = alpha_green_mode_override or "historic"
        drivers["scenario"] = scen_name
        drivers["cbam_enabled"] = cbam_enabled
        drivers["carbon_tax_enabled"] = carbon_tax_enabled
        drivers["export_subsidy_enabled"] = export_subsidy_enabled
        drivers["export_subsidy_pct"] = export_subsidy_pct
        drivers["cbam_basis"] = cbam_basis or ms.CBAM_BASIS
        drivers["cbam_import_weight"] = ms.CBAM_IMPORT_WEIGHT
        drivers["cbam_rebate_import_weight"] = ms.CBAM_REBATE_IMPORT_WEIGHT  # None = same as the CBAM
        drivers["cbam_blend_basis"] = ms.CBAM_BLEND_BASIS
        if ms.COALITION:
            drivers["coalition"] = list(ms.COALITION)
        if carbon_price_bound is not None:
            drivers["carbon_price_bound"] = carbon_price_bound
        if grey_ef:
            drivers["emission_factor"] = grey_ef
        if scrap_ef:
            drivers["emission_factor_scrap"] = scrap_ef
        if scrap_cap_by_year is not None:
            if yr not in scrap_cap_by_year:
                raise ValueError(f"No global scrap cap (A_6d) for projection year {yr}.")
            drivers["scrap_cap_Mt"] = scrap_cap_by_year[yr]
        if hbi_inputs is not None:
            wedge = calib_prices.wedge_for_year(PRICE_WEDGE, yr, PRICE_WEDGE_CALIB_YEAR) if PRICE_WEDGE else None
            drivers["hbi_market"] = build_hbi_market_driver(hbi_inputs, regions, yr, price_wedge=wedge)
        if green_grey_share_mode_override is not None:
            if green_grey_share_mode_override in _SINGLE_TECH_SHARE_MODE_OVERRIDES:
                # "single-RES"/"single-fossil"/"single-scrap": force a uniform per-tech
                # share via the override, which takes precedence over green_grey_share_mode
                # inside _build_green_grey_share_tables() regardless of its value -- "equal"
                # here is just a sensible, unambiguous value for logging/cache-key purposes.
                if green_grey_share_mode_override == "single-scrap" and "scrap" not in tech_drivers:
                    raise ValueError(
                        "--green-grey-share-mode single-scrap requires scrap to be an active "
                        "technology (i.e. drivers['supply_curves_by_tech'] must include a "
                        "'scrap' entry) -- pass --run-model green-grey-scrap."
                    )
                drivers["green_grey_share_mode"] = "equal"
                drivers["tech_share_override"] = _SINGLE_TECH_SHARE_MODE_OVERRIDES[green_grey_share_mode_override]
            else:
                drivers["green_grey_share_mode"] = green_grey_share_mode_override
        if trade_tech is not None:
            drivers["trade_tech"] = trade_tech
        # supply curve drivers (either auto-built or supplied by caller)
        drivers["supply_curves_by_tech"] = tech_drivers

        driver_log.extend(
            {"year": yr, "region": r, "exog_qdc_Mt": exog_qdc[r] / 1e6,
             "qsc0_source": "hbi_exp_curve" if r in hbi_driver else "cache"}
            for r in regions
        )

        try:
            export_now = not _DIAGNOSTICS_EXPORTED
            _DIAGNOSTICS_EXPORTED = True
            res = variant.solve_trade_model(yr, regions, struct_params + (base_lev,), drivers, _ELAS.copy(),
                                             export_diagnostics=export_now)
            all_results[yr] = res
            print(f"    {yr}: OK  (status={res['status']})")
        except Exception as exc:
            print(f"    {yr}: ERROR – {exc}")
            all_results[yr] = None

    # Collect per-year results into single DataFrames
    qty_keys   = ["qsc", "qd", "qm", "qdc", "qsc_e", "qd_e", "qm_e", "qdc_e", "co2_emissions",
                  "qdc_composite", "tonnage_residual"]
    price_keys = ["pd", "pdc", "pm", "pd_e", "pm_e", "psc_e", "psc",
                  # EUR/t prices and money flows (see core_equation._price_reporting)
                  "p_ij_e", "pm_avg_e", "price_per_tonne", "money_flows"] + (["pe"] if MODEL_VARIANT == "cet" else [])
    alpha_keys = ["alpha_imp", "alpha_imp_tech"]
    trade_rows, trade_e_rows = [], []
    qty_rows, price_rows = {k: [] for k in qty_keys}, {k: [] for k in price_keys}
    alpha_rows = {k: [] for k in alpha_keys}

    for yr, res in all_results.items():
        if res is None:
            continue
        if res.get("q_ij") is not None:
            df = res["q_ij"].copy(); df["year"] = yr; trade_rows.append(df)
        if res.get("q_ij_e") is not None:
            df = res["q_ij_e"].copy(); df["year"] = yr; trade_e_rows.append(df)
        for k in qty_keys:
            if res.get(k) is not None:
                df = res[k].copy(); df["year"] = yr; qty_rows[k].append(df)
        for k in price_keys:
            if res.get(k) is not None:
                df = res[k].copy(); df["year"] = yr; price_rows[k].append(df)
        for k in alpha_keys:
            if res.get(k) is not None:
                df = res[k].copy(); df["year"] = yr; alpha_rows[k].append(df)

    def _concat(lst):
        return pd.concat(lst, ignore_index=True) if lst else pd.DataFrame()

    fdfs = {
        "q_ij": _concat(trade_rows),
        "q_ij_e": _concat(trade_e_rows),
        **{k: _concat(qty_rows[k])   for k in qty_keys},
        **{k: _concat(price_rows[k]) for k in price_keys},
        **{k: _concat(alpha_rows[k]) for k in alpha_keys},
        "drivers": pd.DataFrame(driver_log),
    }
    # Global scrap cap per year and its scarcity rent (EUR/t); only for capped runs.
    scrap_cap_rows = [{"year": yr, "scrap_cap_Mt": res["scrap_cap_Mt"], "mu_scrap": res["mu_scrap"]}
                      for yr, res in all_results.items() if res is not None and res.get("scrap_cap_Mt") is not None]
    if scrap_cap_rows:
        fdfs["scrap_cap"] = pd.DataFrame(scrap_cap_rows)
    # HBI market: per-region HBI balance/prices and bilateral HBI flows (core_equation's
    # "hbi"/"qh_ij"); only for --hbi-market runs.
    for hbi_key in ("hbi", "qh_ij"):
        rows = [res[hbi_key].assign(year=yr) for yr, res in all_results.items()
                if res is not None and res.get(hbi_key) is not None]
        if rows:
            fdfs[hbi_key] = pd.concat(rows, ignore_index=True)

    # Add Mt convenience columns for quantity tables
    for tbl, col in {"q_ij": "quantity", "qsc": "production", "qd": "q_dom",
                     "qm": "q_imp", "qdc": "q_tot",
                     "q_ij_e": "quantity_e", "qsc_e": "production_e",
                     "qd_e": "q_dom_e", "qm_e": "q_imp_e", "qdc_e": "q_tot_e"}.items():
        if col in fdfs[tbl].columns:
            fdfs[tbl][col + "_Mt"] = fdfs[tbl][col] / 1e6

    return fdfs


def _run_green_grey_bundle(
    scenario_drivers,
    proj_yrs,
    params_base_yr,
    base_levels_base_yr,
    regions,
    raw_inputs,
    alpha_green_mode="historic",
    co2price_mode="cbam",
    green_grey_share_mode=None,
    export_subsidy_enabled=False,
    export_subsidy_pct=1.0,
    carbon_price_bound=None,
    include_scrap=False,
    good=None,
    hbi_inputs=None,
):
    """Run all scenarios in the green/grey (multi-tech) model bundle.

    hbi_inputs: src/hbi_market.HbiMarketInputs for --hbi-market runs (None = off).

    include_scrap: when True, runs the 3-tech (green-grey-scrap) model instead of the
    original 2-tech one -- grey's supply curve switches from raw_inputs.grey_exp_curve_fits
    ("combined" route group) to raw_inputs.grey_exp_curve_fits_3tech ("fossil_unabated"),
    and raw_inputs.scrap_exp_curve_fits is wired in as a third technology. Requires
    raw_inputs to have been loaded via load_raw_future_inputs(include_scrap=True).

    This function executes the multi-technology steel trade model across all
    scenarios defined in scenario_drivers. Each scenario run produces per-technology
    (green vs grey) bilateral trade flows, quantities, and prices.

    Parameters
        scenario_drivers (FutureScenarioDrivers): Loaded demand scenarios and projection years.
        proj_yrs (list[int]): Projection years (typically 2025, 2030, ..., 2070).
        params_base_yr (tuple): Calibrated model parameters from validation.
        base_levels_base_yr (dict): Base-year calibration state (prices, quantities, etc.).
        regions (list[str]): Region codes (e.g., ["CHA", "EUR", "USA"]).
        raw_inputs (FutureRawInputs): Supply curve fits, REMIND data, fabrication demand.

    Returns
        dict[str, dict]: Nested dict mapping scenario names to result tables:
            {
                "Baseline": {"q_ij": df, "qsc": df, "q_ij_e": df, "pd_e": df, ...},
                "RCP60": {...},
                ...
            }
            Each result dict contains aggregate and per-tech tables.

    Notes
        - Uses green_grey_nest="ces" to activate per-tech CES nesting.
        - Calls _run_scenario() for each scenario in order.
        - Results are aggregated into scenarios_dfs for later saving/visualization.
    """
    
    # Initialize dict to hold results for all scenarios
    scenarios_dfs = {}

    # Determine carbon configurations to run
    carbon_configs = _get_carbon_configs(
        co2price_mode,
        export_subsidy_enabled=export_subsidy_enabled,
        export_subsidy_pct=export_subsidy_pct
    )

    # Global scrap cap (green-grey-scrap only; see ms.SCRAP_CAP).
    scrap_cap = ms.scrap_cap_by_year() if (include_scrap and ms.SCRAP_CAP) else None
    if scrap_cap is not None:
        print("  Global scrap cap (Mt scrap-EAF steel): "
              + ", ".join(f"{y}: {scrap_cap[y]:,.0f}" for y in proj_yrs if y in scrap_cap))

    # Print diagnostics function (only meaningful for green-grey multi-tech runs).
    # Console-only: region_diagnostics.csv is no longer persisted to disk (it was a
    # fixed-name, non-cache-keyed file that every run silently overwrote). The same
    # per-region CO2 data is reconstructible from the parametrized .pkl cache via
    # viz_carbon_accounting.build_region_diagnostics_from_cache().
    def _print_scenario_diagnostics(scen_name: str, fdfs: dict) -> None:
        region_df = create_region_diagnostics_df(fdfs)
        region_df['scenario'] = scen_name  # Add scenario column
        print(f"\n--- Region Diagnostics for {scen_name} ---")
        print(region_df.head()) ####

        qsc = fdfs.get("qsc")
        qsc_e = fdfs.get("qsc_e")
        qd = fdfs.get("qd")
        qd_e = fdfs.get("qd_e")
        qm = fdfs.get("qm")
        qm_e = fdfs.get("qm_e")
        qdc = fdfs.get("qdc")
        qij_e = fdfs.get("q_ij_e")
        #psc = fdfs.get("psc")
        psc_e = fdfs.get("psc_e")
        pdom = fdfs.get("pd")
        pd_e = fdfs.get("pd_e")
        pm = fdfs.get("pm")
        pm_e = fdfs.get("pm_e")
        pdc = fdfs.get("pdc")

        # basic existence check
        required = {"qsc": qsc, "qsc_e": qsc_e, 
                    "qd": qd, "qd_e": qd_e, "qm": qm, "qm_e": qm_e, 
                    "qdc": qdc, "q_ij_e": qij_e, 
                    #"psc": psc, 
                    "psc_e": psc_e, 
                    "pd": pdom, "pd_e": pd_e, "pm": pm, "pm_e": pm_e, "pdc": pdc}
        missing = [name for name, df in required.items() if df is None or (hasattr(df, 'empty') and df.empty)]
        if missing:
            print(f"\nDiagnostics skipped for {scen_name}: missing/empty tables {missing}")
            return

        # All quantities below are physical tonnes (the model's leaves). qd/qm/qm_e are
        # CES composites and are deliberately not used here.
        offdiag = qij_e.loc[qij_e["i"] != qij_e["j"]]
        supply = float(qsc["production"].sum())
        supply_e = float(qsc_e["production_e"].sum())
        dom = float(qd_e["q_dom_e"].sum())
        imp = float(offdiag["quantity_e"].sum())
        received = dom + imp
        qdc_global = float(qdc["q_tot"].sum())
        demand_exog = float(fdfs["drivers"]["exog_qdc_Mt"].sum() * 1e6) if "drivers" in fdfs and "exog_qdc_Mt" in fdfs["drivers"] else float("nan")

        tech_supply = qsc_e.groupby("e", observed=False)["production_e"].sum()
        tech_dom = qd_e.groupby("e", observed=False)["q_dom_e"].sum()
        tech_imp = offdiag.groupby("e", observed=False)["quantity_e"].sum()

        print("\n--- Diagnostics ---")
        print("TECH PARAMETER SETTINGS")
        try:
            print(f"  sigma_dom:           {ELAS['sigma_dom']:.3f}")
            print(f"  sigma_imp:           {ELAS['sigma_imp']:.3f}")
            print(f"  sigma_tech:               {ELAS['sigma_tech']:.3f}")
            print(f"  beta_dom RES / fossil:    {ms.GREEN_GREY_RES_SHARE:.3f} / {1.0 - ms.GREEN_GREY_RES_SHARE:.3f}")
        except Exception:
            pass
        print("GLOBAL BALANCE (tonnes, all years)")
        print(f"  supply(sum qsc):                    {supply:,.3f}")
        print(f"  supply(sum qsc_e):                  {supply_e:,.3f}")
        print(f"  received(sum qd_e + imports):       {received:,.3f}  (dom={dom:,.3f}, imp={imp:,.3f})")
        print(f"  exogenous demand:                   {demand_exog:,.3f}")
        print(f"  gap supply - received:              {supply_e - received:,.3f}")
        print(f"  gap received - demand:             {received - demand_exog:,.3f}")
        print(f"  gap qdc(reported) - received:       {qdc_global - received:,.3f}")

        print("\nTECH AGGREGATES (global across regions, tonnes)")
        print("  supply by tech:")
        print(tech_supply.to_string())
        print("  domestic sales by tech:")
        print(tech_dom.to_string())
        print("  imported tonnes by tech:")
        print(tech_imp.to_string())
        print("  total received by tech (dom+imp):")
        print((tech_dom.add(tech_imp, fill_value=0.0)).to_string())

    for scen in scenario_drivers.scenario_run_order:
        for config in carbon_configs:
            # Handle both old 3-tuple (backward compat) and new 5-tuple
            if len(config) == 3:
                suffix, carbon_tax_enabled, cbam_enabled = config
                subsidy_enabled = False
                subsidy_pct = 0.0
            else:
                suffix, carbon_tax_enabled, cbam_enabled, subsidy_enabled, subsidy_pct = config
            
            scenario_key = f"{scen}{suffix}"
            print(f"\n{'='*60}\n  Scenario: {scenario_key} (Carbon Tax: {'ON' if carbon_tax_enabled else 'OFF'}, CBAM: {'ON' if cbam_enabled else 'OFF'}, Export Subsidy: {'ON' if subsidy_enabled else 'OFF'})\n{'='*60}")
            scenarios_dfs[scenario_key] = _run_scenario(
                scen,  # Keep original scen name for data loading
                proj_yrs,
                params_base_yr,
                base_levels_base_yr,
                regions,
                raw_inputs.hbi_exp_curve_fits,
                raw_inputs.grey_exp_curve_fits_3tech if include_scrap else raw_inputs.grey_exp_curve_fits,
                scrap_exp_curve_fits=raw_inputs.scrap_exp_curve_fits if include_scrap else None,
                # Same selection as the curves above, so each EF matches its curve's route group.
                grey_ef=raw_inputs.grey_ef_3tech if include_scrap else raw_inputs.grey_ef,
                scrap_ef=raw_inputs.scrap_ef if include_scrap else None,
                driver_qdc=scenario_drivers.demand_by_scenario[scen],
                alpha_green_mode_override=alpha_green_mode,
                cbam_enabled=cbam_enabled,
                carbon_tax_enabled=carbon_tax_enabled,
                green_grey_share_mode_override=green_grey_share_mode,
                export_subsidy_enabled=subsidy_enabled,
                export_subsidy_pct=subsidy_pct,
                carbon_price_bound=carbon_price_bound,
                good=good,
                scrap_cap_by_year=scrap_cap,
                hbi_inputs=hbi_inputs,
            )

            # Print diagnostics for this CBAM variant
            _print_scenario_diagnostics(scenario_key, scenarios_dfs[scenario_key])

    return scenarios_dfs


def _run_single_tech_bundle(
    raw_inputs,
    regions,
    params_base_yr,
    base_levels_base_yr,
    proj_yrs,
    techs=("RES", "fossil"),
    alpha_green_mode="historic",
    co2price_mode="cbam",
    green_grey_share_mode=None,
    export_subsidy_enabled=False,
    export_subsidy_pct=1.0,
    scenarios=None,
    carbon_price_bound=None,
    single_tech_full_demand=False,
):
    """Run legacy single-technology (technology-specific) projections.

    This function runs the model separately for each technology (RES/HBI and fossil)
    using single-tech supply drivers. This is a simpler mode (green_grey_nest="none")
    where each technology is solved independently without cross-technology substitution.

    Used for:
        - Sensitivity analysis on technology-specific supply curves
        - Comparison with historical single-tech benchmarks
        - Understanding per-technology behavior in isolation

    Parameters
        raw_inputs (FutureRawInputs): Contains HBI/RES and grey steel supply curve fits.
        regions (list[str]): Region codes.
        params_base_yr (tuple): Calibrated parameters from validation.
        base_levels_base_yr (dict): Base-year calibration state.
        proj_yrs (list[int]): Projection years.
        techs (tuple, optional): Technologies to run. Default: ("RES", "fossil").
        single_tech_full_demand (bool, optional): When True, bypass A_5b's share-scaled
            demand and use the full fabrication demand for every tech run instead. See
            build_single_tech_future_drivers's full_demand parameter. Default: False.

    Returns
        dict: Results keyed by "{scenario}_SINGLE_{tech}".
            Example: {"Baseline_SINGLE_RES": {...}, "Baseline_SINGLE_fossil": {...}}

    Notes
        - Each tech run uses green_grey_nest="none" (aggregate-only mode).
        - Supply driver is technology-specific; built per projection year inside _run_scenario
          (via trade_tech), matching each year to its nearest available HBI fit year.
        - Skips tech if drivers cannot be built (error handling).
        - Results stored separately from multi-tech bundle outputs.
    """
    scenarios_dfs = {}
    
    # Determine carbon configurations to run
    carbon_configs = _get_carbon_configs(
        co2price_mode,
        export_subsidy_enabled=export_subsidy_enabled,
        export_subsidy_pct=export_subsidy_pct
    )
    
    for tech in techs:
        print(f"\n{'='*60}\n  Running single-tech legacy mode: {tech}\n{'='*60}")
        try:
            st_drivers = build_single_tech_future_drivers(
                raw_inputs, regions, tech=tech, scenarios=scenarios,
                full_demand=single_tech_full_demand,
            )
        except Exception as exc:
            print(f"  Skipping single-tech {tech} (driver build failed): {exc}")
            continue
        if not st_drivers or not st_drivers.scenario_run_order:
            print(f"  No single-tech scenarios for {tech}; skipping.")
            continue
        for scen in st_drivers.scenario_run_order:
            for config in carbon_configs:
                # Handle both old 3-tuple (backward compat) and new 5-tuple
                if len(config) == 3:
                    suffix, carbon_tax_enabled, cbam_enabled = config
                    subsidy_enabled = False
                    subsidy_pct = 0.0
                else:
                    suffix, carbon_tax_enabled, cbam_enabled, subsidy_enabled, subsidy_pct = config
                
                key = f"{scen}_SINGLE_{tech}{suffix}"
                print(f"\n  Single-tech Scenario: {key} (Carbon Tax: {'ON' if carbon_tax_enabled else 'OFF'}, CBAM: {'ON' if cbam_enabled else 'OFF'}, Export Subsidy: {'ON' if subsidy_enabled else 'OFF'})")
                scenarios_dfs[key] = _run_scenario(
                    key,
                    st_drivers.projection_years,
                    params_base_yr,
                    base_levels_base_yr,
                    regions,
                    hbi_exp_curve_fits=raw_inputs.hbi_exp_curve_fits,
                    grey_exp_curve_fits=raw_inputs.grey_exp_curve_fits,
                    scrap_exp_curve_fits=raw_inputs.scrap_exp_curve_fits,
                    grey_ef=raw_inputs.grey_ef,  # single-fossil runs on the combined curve
                    scrap_ef=raw_inputs.scrap_ef,
                    driver_qdc=st_drivers.demand_by_scenario.get(scen),
                    green_grey_nest_override="none",
                    cbam_enabled=cbam_enabled,
                    carbon_tax_enabled=carbon_tax_enabled,
                    alpha_green_mode_override=alpha_green_mode,
                    trade_tech=tech,
                    green_grey_share_mode_override=green_grey_share_mode,
                    export_subsidy_enabled=subsidy_enabled,
                    export_subsidy_pct=subsidy_pct,
                    carbon_price_bound=carbon_price_bound,
            )
            # Print diagnostics for single-tech runs
            fdfs = scenarios_dfs[key]
            qsc = fdfs.get("qsc")
            qdc = fdfs.get("qdc")
            q_ij = fdfs.get("q_ij")
            qm = fdfs.get("qm")
            
            if all(df is not None and not df.empty for df in [qsc, qdc, q_ij, qm]):
                sum_qsc = float(qsc["production"].sum())
                sum_qdc = float(qdc["q_tot"].sum())
                sum_q_ij = float(q_ij["quantity"].sum())
                sum_qm = float(qm["q_imp"].sum())
                
                print(f"\n--- Diagnostics ---")
                print(f"  sum of all qsc:   {sum_qsc:,.3f}")
                print(f"  sum of all qdc:   {sum_qdc:,.3f}")
                print(f"  sum of all q_ij:  {sum_q_ij:,.3f}")
                print(f"  sum of all qm:    {sum_qm:,.3f}")
    return scenarios_dfs


def _save_bundle_outputs(
    bundle_name,
    scenarios_dfs,
    sensitivity_results,
    proj_yrs,
    regions,
    bundle_dir,
    cache_path,
    fab_file,
    region_csv,
    geojson_cache,
    model_variant,
    target_scenario,
    steel_exp_curve_fits=None,
    supply_base_levels=None,
    supply_eta=None,
    write_cache=True,
    write_excel=True,
    generate_figures=True,
    run_model=None,
    co2price_mode=None,
    alpha_green=None,
    green_grey_share_mode=None,
    projection_years=None,
    export_subsidy_enabled=False,
    export_subsidy_pct=1.0,
    scenario_pkbudg=None,
    calib_year=None,
    elasticity_profile=None,
    elasticities=None,
    carbon_price_bound=None,
    grey_supply_source=None,
    single_tech_full_demand=False,
):
    """Save bundle outputs: cache, Excel summary, and figures.

    Orchestrates three optional output stages for a scenario bundle (green-grey or single-tech):
    1. Pickle cache: Fast reload of scenarios_dfs + sensitivity_results
    2. Excel summary: Per-scenario tables with all quantities and prices
    3. Figure generation: Automatic plots (trade flows, prices, supply trends, etc.)

    Parameters
        bundle_name (str): Name of bundle (e.g., "green_grey", "single_tech_RES").
        scenarios_dfs (dict): Results from _run_*_bundle() (or empty if viz-only mode).
        sensitivity_results (dict): Always {} — retained cache-schema field from the retired
            in-model green-grey sweep. Single-tech's --sensitivity sweep results are written
            separately via _write_sensitivity_diagnostics(), not through this field.
        proj_yrs (list[int]): Projection years available.
        regions (list[str]): Region codes.
        bundle_dir (Path): Output directory for this bundle (e.g., .../future/green_grey/).
        cache_path (Path): Path to validation cache (for context).
        fab_file (str): Path to fabrication demand file.
        region_csv (str): Path to region mapping CSV.
        geojson_cache (str): Path to cached geojson for map generation.
        model_variant (str): "cet" or "no_cet".
        target_scenario (str): Primary scenario name (used in figure titles).
        steel_exp_curve_fits (dict, optional): Steel curve fits for supply trend plots.
        supply_base_levels (dict, optional): Calibrated base levels (PD0/QSC0), used to
            draw the isoelastic supply curves of a good that has no fitted cost curves.
        supply_eta (float, optional): Supply price elasticity for those curves.
        write_cache (bool): If True, pickle scenarios_dfs to bundle_cache.
        write_excel (bool): If True, write Excel summary.
        generate_figures (bool): If True, call fv.generate_future_figures().
        run_model (str, optional): CLI run-model parameter for cache key generation.
        co2price_mode (str, optional): CLI co2price-mode parameter for cache key generation.
        alpha_green (str, optional): CLI alpha-green parameter for cache key generation.
        green_grey_share_mode (str, optional): CLI green-grey-share-mode parameter for cache key generation.
        projection_years (list[int], optional): CLI projection-years parameter for cache key generation.
        export_subsidy_enabled (bool, optional): Whether export subsidy is enabled.
        export_subsidy_pct (float, optional): Export subsidy percentage.
        scenario_pkbudg (str, optional): PKBudg scenario selection for cache key generation.
        carbon_price_bound (str, optional): CLI co2price-bound parameter for cache key generation.
        grey_supply_source (str, optional): CLI grey-supply-source parameter for cache key generation.
        single_tech_full_demand (bool, optional): CLI --single-tech-full-demand parameter
            for cache key generation. Only meaningful for the single-tech bundle -- leave
            at its default False for the green-grey bundle.

    Notes
        - Creates bundle_dir if not present.
        - Adds Mt convenience columns to quantity tables (e.g., q_tot_Mt = q_tot / 1e6).
        - Excel sheet names are truncated to 31 chars (Excel limit).
        - If write_cache=False but generate_figures=True, figures are generated from
          currently loaded scenarios_dfs (useful for --viz-only mode).
        - PermissionError on Excel write is caught (file may be open in another app).
        - If CLI parameters are provided, cache filename includes human-readable configuration.

    Example Usage
        # Full save: model + sensitivity + figures
        _save_bundle_outputs("green_grey", scenarios_dfs, sensitivity_results, ..., 
                             write_cache=True, write_excel=True, generate_figures=True)
        
        # Cache only (model runs but no viz):
        _save_bundle_outputs("green_grey", scenarios_dfs, sensitivity_results, ...,
                             write_cache=True, write_excel=False, generate_figures=False)
        
        # Figures only (load existing cache and replot):
        _save_bundle_outputs("green_grey", {}, {}, ...,
                             write_cache=False, write_excel=False, generate_figures=True)
    """
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Generate a deterministic, human-readable cache key if CLI parameters are provided.
    # Identical parameters always yield the same key/filename (no timestamp), so
    # reruns of the same configuration refresh the same cache file instead of
    # accumulating new ones. Run history is preserved via meta.timestamp below
    # and the append-only outputs/run_manifest.csv.
    if run_model is not None and co2price_mode is not None and alpha_green is not None and green_grey_share_mode is not None and projection_years is not None:
        cache_key = _get_human_cache_key(
            run_model, co2price_mode, alpha_green, green_grey_share_mode,
            projection_years, export_subsidy_enabled, export_subsidy_pct, scenario_pkbudg or "both",
            calib_year or "base", elasticities or ms.ELASTICITY_PROFILES[elasticity_profile or "default"],
            carbon_price_bound or ms.CARBON_PRICE_BOUND,
            grey_supply_source,
            single_tech_full_demand=single_tech_full_demand,
        )
        bundle_cache = bundle_dir / f"{cache_key}.pkl"
    else:
        # Fallback to original behavior for backward compatibility
        cache_key = None
        bundle_cache = bundle_dir / f"future_results_cache_{bundle_name}.pkl"

    figures_dir = bundle_dir / _figures_subdir_name(cache_key) if cache_key else bundle_dir

    meta = {
        "calib_year": calib_year,
        "elasticity_profile": elasticity_profile,
        "elasticities": elasticities,
        "alpha_green": alpha_green,
        "co2price_mode": co2price_mode,
        "carbon_price_bound": carbon_price_bound,
        "grey_supply_source": grey_supply_source,
        "region_set": ms.REGION_SET,
        "good": GOOD,
        "co2_int_source": ms.CO2_INT_SOURCE,
        "cbam_basis": ms.CBAM_BASIS,
        "cbam_import_weight": ms.CBAM_IMPORT_WEIGHT,
        "cbam_rebate_import_weight": (
            ms.CBAM_IMPORT_WEIGHT
            if ms.CBAM_REBATE_IMPORT_WEIGHT is None
            else ms.CBAM_REBATE_IMPORT_WEIGHT
        ),
        "cbam_blend_basis": ms.CBAM_BLEND_BASIS,
        "coalition": list(ms.COALITION),
        "calib_price_basis": ms.CALIB_PRICE_BASIS,
        "scrap_cap": (
            bool(ms.SCRAP_CAP and _parse_run_model(str(run_model))[1]) if run_model else False
        ),
        "scrap_per_t_eaf": ms.SCRAP_PER_T_EAF,
        "hbi_market": ms.HBI_MARKET,
        "hbi_per_t_steel": ms.HBI_PER_T_STEEL if ms.HBI_MARKET else None,
        "hbi_import_surcharge": ms.HBI_IMPORT_SURCHARGE if ms.HBI_MARKET else None,
        "hbi_sigma_dom": ms.HBI_SIGMA_DOM if ms.HBI_MARKET else None,  # None = steel's sigma_dom
        "hbi_sigma_imp": ms.HBI_SIGMA_IMP if ms.HBI_MARKET else None,  # None = steel's sigma_imp
        "hbi_alpha": ms.HBI_ALPHA_MODE if ms.HBI_MARKET else None,
        "hbi_trade_cost_years": list(HBI_TRADE_COST_YEARS) if ms.HBI_MARKET else None,
        "price_wedge_path": ms.PRICE_WEDGE_PATH,
        "price_wedge_avg": bool(ms.CALIB_WEDGE_AVG and ms.CALIB_PRICE_BASIS == "mix_adjusted"),
        "price_wedge_lambda": float(ms.CALIB_WEDGE_LAMBDA) if ms.CALIB_PRICE_BASIS == "mix_adjusted" else None,
        "price_wedge": dict(PRICE_WEDGE),
        "green_grey_share_mode": green_grey_share_mode,
        "grey_total_curve": (
            ms.grey_total_curve_active(green_grey_share_mode, grey_supply_source, _parse_run_model(str(run_model))[0])
            if run_model else False
        ),
        "scenario_pkbudg": scenario_pkbudg,
        "projection_years": list(projection_years) if projection_years else None,
        "export_subsidy_enabled": export_subsidy_enabled,
        "export_subsidy_pct": export_subsidy_pct,
        "run_model": run_model,
        "single_tech_full_demand": single_tech_full_demand,
        "bundle_name": bundle_name,
        "cache_key": cache_key,
        "figures_dir": str(figures_dir),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _get_git_commit_hash(),
    }

    if write_cache:
        print(f"\nSaving {bundle_name} results to {bundle_cache} ...")
        with open(_long_path(bundle_cache), "wb") as fh:
            pickle.dump(
                {"scenarios_dfs": scenarios_dfs, "sensitivity_results": sensitivity_results, "meta": meta},
                fh,
            )
        _append_run_manifest(meta, bundle_cache)

    excel_out = bundle_dir / f"future_projections_summary_{bundle_name}.xlsx"
    if write_excel:
        print(f"Writing {bundle_name} Excel summary to {excel_out} ...")
        try:
            with pd.ExcelWriter(excel_out) as writer:
                for scen, tables in scenarios_dfs.items():
                    tag = scen[:12]
                    for name, df in tables.items():
                        if df.empty:
                            continue

                        # If this is the aggregate bilateral flows table, try to add per-tech columns
                        if name == "q_ij":
                            # Look for per-tech bilateral table
                            qij_e = tables.get("q_ij_e", pd.DataFrame())
                            if not qij_e.empty:
                                q = qij_e.copy()
                                # Ensure we have quantity and quantity_Mt columns
                                if "quantity_Mt" not in q.columns:
                                    if "quantity" in q.columns:
                                        q["quantity_Mt"] = q["quantity"] / 1e6
                                    elif "quantity_e" in q.columns:
                                        q["quantity_Mt"] = q["quantity_e"] / 1e6

                                # Pivot raw quantities if available
                                pivot_raw = None
                                if "quantity" in q.columns:
                                    pivot_raw = (
                                        q.pivot_table(index=[c for c in ["i", "j", "year"] if c in q.columns],
                                                      columns="e", values="quantity", aggfunc="sum", fill_value=0.0)
                                    )

                                # Pivot Mt quantities
                                pivot_mt = None
                                if "quantity_Mt" in q.columns:
                                    pivot_mt = (
                                        q.pivot_table(index=[c for c in ["i", "j", "year"] if c in q.columns],
                                                      columns="e", values="quantity_Mt", aggfunc="sum", fill_value=0.0)
                                    )

                                aug = df.copy()
                                # Merge raw pivots (RES/fossil) into aug
                                if pivot_raw is not None and not pivot_raw.empty:
                                    pr = pivot_raw.reset_index()
                                    # rename tech columns to quantity_<tech>
                                    pr.columns = [str(c) if c in ["i", "j", "year"] else f"quantity_{c}" for c in pr.columns]
                                    aug = aug.merge(pr, on=[c for c in ["i", "j", "year"] if c in aug.columns and c in pr.columns], how="left")
                                if pivot_mt is not None and not pivot_mt.empty:
                                    pm = pivot_mt.reset_index()
                                    pm.columns = [str(c) if c in ["i", "j", "year"] else f"quantity_{c}_Mt" for c in pm.columns]
                                    aug = aug.merge(pm, on=[c for c in ["i", "j", "year"] if c in aug.columns and c in pm.columns], how="left")

                                # Fill missing tech columns with zeros
                                for col in [c for c in aug.columns if c.startswith("quantity_") and "_Mt" not in c]:
                                    if aug[col].isna().any():
                                        aug[col] = aug[col].fillna(0.0)
                                for col in [c for c in aug.columns if c.startswith("quantity_") and c.endswith("_Mt")]:
                                    if aug[col].isna().any():
                                        aug[col] = aug[col].fillna(0.0)

                                # Write augmented bilateral table
                                aug.to_excel(writer, sheet_name=f"{tag}_{name}"[:31], index=False)
                                continue

                        # Default write for other tables
                        df.to_excel(writer, sheet_name=f"{tag}_{name}"[:31], index=False)
        except PermissionError:
            print("  [WARN] Cannot write Excel: file is open.")

    if generate_figures and GENERATE_FIGURES:
        import src.viz_projection as fv
        figures_dir.mkdir(parents=True, exist_ok=True)
        print(f"Writing {bundle_name} figures to {figures_dir} ...")
        fv.generate_future_figures(
            scenarios_dfs=scenarios_dfs,
            sensitivity_results=sensitivity_results,
            proj_years_avail=proj_yrs,
            regions=regions,
            output_dir=figures_dir,
            cache_file=cache_path,
            fab_file=fab_file,
            region_csv=region_csv,
            geojson_cache=geojson_cache,
            model_variant=model_variant,
            target_scenario=target_scenario,
            steel_exp_curve_fits=steel_exp_curve_fits,
            supply_base_levels=supply_base_levels,
            supply_eta=supply_eta,
        )

    return bundle_cache, excel_out


def _load_bundle_outputs(bundle_dir, bundle_name, run_model=None, co2price_mode=None, alpha_green=None, green_grey_share_mode=None, projection_years=None, export_subsidy_enabled=False, export_subsidy_pct=1.0, scenario_pkbudg=None, calib_year=None, elasticity_profile=None, elasticities=None, carbon_price_bound=None, grey_supply_source=None, single_tech_full_demand=False):
    """Load bundle outputs from cache.

    Parameters
    ----------
    bundle_dir : Path
        Output directory for this bundle (e.g., .../future/green_grey/).
    bundle_name : str
        Name of bundle (e.g., "green_grey", "single_tech").
    run_model : str, optional
        CLI run-model parameter for cache key generation.
    co2price_mode : str, optional
        CLI co2price-mode parameter for cache key generation.
    alpha_green : str, optional
        CLI alpha-green parameter for cache key generation.
    green_grey_share_mode : str, optional
        CLI green-grey-share-mode parameter for cache key generation.
    projection_years : list[int], optional
        CLI projection-years parameter for cache key generation.
    export_subsidy_enabled : bool, optional
        Whether export subsidy is enabled.
    export_subsidy_pct : float, optional
        Export subsidy percentage.
    scenario_pkbudg : str, optional
        PKBudg scenario selection for cache key generation.
    calib_year : str, optional
        --calib-year CLI value for cache key generation.
    elasticity_profile : str, optional
        --elasticity-profile CLI value for cache key generation (used only as a
        fallback to resolve elasticities if elasticities is not provided).
    elasticities : dict, optional
        Resolved elasticities dict for cache key generation (preferred over
        elasticity_profile; see _get_human_cache_key).
    carbon_price_bound : str, optional
        --co2price-bound CLI value for cache key generation (default: "MID"
        if not provided, matching config.model_settings.CARBON_PRICE_BOUND).
    grey_supply_source : str, optional
        --grey-supply-source CLI value for cache key generation (default: "steel_iq"
        if not provided, matching config.model_settings.GREY_SUPPLY_SOURCE_DEFAULT).
    single_tech_full_demand : bool, optional
        --single-tech-full-demand CLI value for cache key generation. Only meaningful
        for the single-tech bundle -- leave at its default False for green-grey.

    Returns
    -------
    tuple
        (scenarios_dfs, sensitivity_results)

    Raises
    ------
    FileNotFoundError
        If no cache matches the exact requested configuration. Does NOT fall
        back to an arbitrary cache file in the directory — with many runs
        accumulated under different calib-years/elasticity-profiles, silently
        loading "whatever was found first" risks plotting the wrong run.
    """
    # Try to find cache file with human-readable key first
    if run_model is not None and co2price_mode is not None and alpha_green is not None and green_grey_share_mode is not None and projection_years is not None:
        cache_key = _get_human_cache_key(
            run_model, co2price_mode, alpha_green, green_grey_share_mode, projection_years,
            export_subsidy_enabled, export_subsidy_pct, scenario_pkbudg or "both",
            calib_year or "base", elasticities or ms.ELASTICITY_PROFILES[elasticity_profile or "default"],
            carbon_price_bound or ms.CARBON_PRICE_BOUND,
            grey_supply_source,
            single_tech_full_demand=single_tech_full_demand,
        )
        bundle_cache = bundle_dir / f"{cache_key}.pkl"

        if not _cache_exists(bundle_cache):
            available = sorted(p.name for p in bundle_dir.glob("*.pkl"))
            raise FileNotFoundError(
                f"No cache found for key '{cache_key}' in {bundle_dir}\n"
                f"  looked for: {bundle_cache.name}\n"
                f"  available cache files ({len(available)}):\n    "
                + "\n    ".join(available or ["(none)"])
                + "\n  Check --calib-year/--elasticity-profile/--co2price/--co2price-bound/--alpha-green/"
                  "--green-grey-share-mode/--grey-supply-source/--scenario-PkBudg match an existing run, "
                  "or rerun with --model to regenerate this exact combination."
            )
    else:
        # Fallback to original behavior for backward compatibility
        bundle_cache = bundle_dir / f"future_results_cache_{bundle_name}.pkl"
        if not _cache_exists(bundle_cache):
            raise FileNotFoundError(f"Bundle cache not found: {bundle_cache}")

    with open(_long_path(bundle_cache), "rb") as fh:
        data = pickle.load(fh)
    return data.get("scenarios_dfs", {}), data.get("sensitivity_results", {})


def _parse_run_model(value: str) -> tuple[bool, bool, tuple[str, ...]]:
    """Returns (run_green_grey, run_green_grey_scrap, single_techs).

    "both"/"all" deliberately stays at its historical scope (the 2-tech green-grey
    bundle plus single-res/single-fossil) -- the newer, more expensive
    green-grey-scrap and single-scrap bundles require explicit opt-in rather than
    being silently added to the default "run everything" selection.
    """
    selection = value.strip().lower()
    if selection in {"both", "all"}:
        return True, False, ("RES", "fossil")
    if selection in {"green-grey", "green_grey", "greengrey"}:
        return True, False, ()
    if selection in {"green-grey-scrap", "green_grey_scrap", "greengreyscrap"}:
        return False, True, ()
    if selection in {"single-res", "res", "green", "hbi"}:
        return False, False, ("RES",)
    if selection in {"single-fossil", "fossil", "grey"}:
        return False, False, ("fossil",)
    if selection in {"single-scrap", "scrap", "eaf"}:
        return False, False, ("scrap",)
    raise ValueError(
        "Unknown run model. Use one of: green-grey, green-grey-scrap, single-res, "
        "single-fossil, single-scrap, both"
    )


def _parse_run_stage(args) -> tuple[bool, bool, bool]:
    """Resolve (run_model, run_sensitivity, run_viz) from the stage flags.

    The flags combine, so `--model --viz` runs the model and then draws the figures
    from its results. (This used to be an if-chain in which the first matching flag
    won and the rest were silently dropped, so `--model --viz` produced no figures.)

    `--sensitivity` implies the model stage, since the sweep re-solves the model.
    `--all`, or passing no stage flag at all, runs everything.
    """
    if args.all or not any([args.model, args.sensitivity, args.viz]):
        return True, True, True
    run_sensitivity = bool(args.sensitivity)
    run_model = bool(args.model) or run_sensitivity
    run_viz = bool(args.viz)
    return run_model, run_sensitivity, run_viz


# =============================================================
# MAIN
# =============================================================

def _load_calibration(elasticity_profile: str, calib_year: str, region_set: str, good: str | None = None):
    """Load the validation cache calibrated for `elasticity_profile` and pick `calib_year`'s params.

    Profiles that change a calibration elasticity (sigma_imp/sigma_dom/sigma_exp) read their own
    validation__<profile>/ cache (built by `run_history_validation.py --elasticity-profile`);
    every other profile reads the default one. A non-steel good reads from its own suffixed
    folder (e.g. validation_plastics/). Returns (cache, cache_path, params_base_yr).
    """
    good = good or ms.GOOD
    cache_filename = ms.validation_cache_filename(region_set)
    validation_dir = _model_dir / ms.validation_subdir(region_set, elasticity_profile, good=good)
    cache_path = validation_dir / cache_filename
    if not cache_path.exists() and ms.calibration_profile(elasticity_profile, good) == "default":
        cache_path = output_dir / cache_filename  # legacy location
    if not cache_path.exists():
        raise FileNotFoundError(
            f"No calibration cache at {validation_dir / cache_filename}. Run "
            f"`python run/run_history_validation.py --region-set {region_set} --good {good} "
            f"--elasticity-profile {elasticity_profile}` first."
        )
    print(f"Loading calibration cache from {cache_path} ...")
    with open(cache_path, "rb") as fh:
        cache = pickle.load(fh)
    cached_region_set = cache.get("region_set", "REMIND")
    if cached_region_set != region_set:
        print(
            f"[WARN] --region-set={region_set} but the loaded cache was built with "
            f"region_set={cached_region_set} ({cache_path}). Re-run run_history_validation.py "
            f"--region-set {region_set} first."
        )
    # Caches written before the good was stamped carry no "good" key at all; the
    # good-suffixed cache folder already picked the right file, so stay quiet in that
    # case and only warn on an explicit mismatch.
    cached_good = cache.get("good")
    if cached_good is not None and cached_good != good:
        print(
            f"[WARN] --good={good} but the loaded cache was built for "
            f"good={cached_good} ({cache_path}). Re-run run_history_validation.py "
            f"--good {good} first."
        )
    ms.check_calibration_elasticities(cache, ms.elasticity_profiles_for(good)[elasticity_profile], cache_path)

    # Handle calibration year selection via CLI switch
    # Changes made to allow selection of calibration year: base, specific year, or averaged
    if calib_year == "base":
        params_base_yr = cache[ms.CACHE_KEY_PARAMS_BASE]
    elif calib_year == "average":
        # Use most recent averaged year (VALID_YEAR_MAX)
        params_base_yr = cache[ms.CACHE_KEY_AVERAGED_PARAMS][ms.VALID_YEAR_MAX]
    elif calib_year.startswith("average-"):
        # Use averaged params for specific year
        year = int(calib_year.split("-")[1])
        params_base_yr = cache[ms.CACHE_KEY_AVERAGED_PARAMS][year]
    else:
        # Use raw parameters for specific year
        year = int(calib_year)
        params_base_yr = cache[ms.CACHE_KEY_YEARLY_PARAMS][year]

    print(f"Using calibration parameters from: {calib_year}")
    return cache, cache_path, params_base_yr


def main() -> None:
    parser = argparse.ArgumentParser(description="Run future scenarios (steel or plastics)")
    parser.add_argument(
        "--good",
        choices=ms.GOODS,
        default=ms.GOOD,
        help=f"Traded good to project (default: {ms.GOOD}). 'plastics' runs the "
             "primary_plastics composite good: demand from the A_6c remind-mfa "
             "fabrication file, isoelastic supply anchored at each region's calibrated "
             "base-year (price, quantity) point (no fitted cost curves exist), and the "
             "green/grey CES nest collapsed to a single technology. It requires "
             "--region-set REMIND and --co2price none, and defaults --run-model to "
             "green-grey and --green-grey-share-mode to single-fossil.",
    )
    parser.add_argument(
        "--run-model",
        default=None,
        help="Choose what to run: green-grey, green-grey-scrap, single-res, single-fossil, "
             "single-scrap, or both (default: both for steel, green-grey for plastics). "
             "'both' stays at its historical scope (green-grey plus "
             "single-res/single-fossil) -- green-grey-scrap and single-scrap require explicit "
             "selection. Each writes to its own outputs/<variant>/future/<bundle>/ folder, so "
             "running this script once per --run-model value accumulates every configuration's "
             "results side by side without overwriting.",
    )
    parser.add_argument(
        "--alpha-green",
        default="historic",
        choices=["historic", "homogeneous"],
        help="Alpha mode for green/RES trade shares.",
    )
    parser.add_argument(
        "--projection-years",
        default="2035,2040,2050",
        help="Comma-separated projection years, used for both the model bundle and "
             "the sensitivity sweeps (default: 2035,2040,2050). A reduced set: "
             "The demand drivers offer more (2025-2070 today, see config.model_settings.PROJ_YEARS) "
              "-- widen the horizon by listing those years explicitly.",
    )
    parser.add_argument(
        "--co2price",
        choices=["all", "cbam", "domestic", "none"],
        default="all",
        help="CO2 price mode: 'all' (runs none, domestic, cbam), 'cbam' (CBAM with CO2 price only), 'domestic' (domestic CO2 price only), 'none' (no CO2 price).",
    )
    parser.add_argument(
        "--co2price-bound",
        choices=ms.CARBON_PRICE_BOUNDS,
        default=ms.CARBON_PRICE_BOUND,
        help="Which EU ETS price trajectory (Bound column of A_8_EU_ETS_price_projections.parquet) "
             "to use: LOW, MID (default), HIGH, or MAX.",
    )
    parser.add_argument(
        "--region-set",
        choices=ms.REGION_SETS,
        default=ms.REGION_SET,
        help=f"Region taxonomy to run against: REMIND's 12-region (H12) mapping or ATLAS's "
             f"27-region mapping (default: {ms.REGION_SET}). Must match the region set used "
             "when the calibration cache being loaded was built (see run_history_validation.py "
             "--region-set).",
    )
    parser.add_argument(
        "--co2-int-src",
        dest="co2_int_src",
        choices=ms.CO2_INT_SOURCES,
        default=ms.CO2_INT_SOURCE_DEFAULT,
        help="CO2-intensity source for carbon tax/CBAM/export subsidy: 'steel-iq' (default) uses "
             "the Steel-IQ intensities (A_7b) of the same route group and Steel-IQ scenario as each "
             "technology's supply curve (2026 values, constant over years); 'remind' uses the older "
             "REMIND-share-weighted A_7 intensities.",
    )
    parser.add_argument(
        "--green-grey-share-mode",
        choices=["equal", "shares", "single-RES", "single-fossil", "single-scrap"],
        default=None,
        help="'equal' splits demand evenly among whichever technologies are active (0.5/0.5 for "
             "--run-model green-grey, 1/3 each for green-grey-scrap); 'shares' uses A_5b's "
             "DRI_Share/BF_BOF_Share/SCRAP_Share data instead. 'single-RES'/'single-fossil'/"
             "'single-scrap' deliberately collapse the CES nest to one technology everywhere "
             "(drivers['tech_share_override'] pins that tech's share to 1.0, the rest to 0.0) -- "
             "unlike --run-model single-res/single-fossil/single-scrap, this still uses the "
             "CES-nest model (green_grey_nest='ces'), not the older single-technology aggregate "
             "formulation. 'single-scrap' additionally requires --run-model green-grey-scrap, "
             "since scrap is only a structurally active technology in that bundle. "
             f"Default: {ms.GREEN_GREY_SHARE_MODE} for steel, single-fossil for plastics "
             "(which has no technology differentiation).",
    )
    parser.add_argument(
        "--single-tech-full-demand",
        action="store_true",
        default=False,
        help="For --run-model single-res/single-fossil/single-scrap only: use the full, "
             "unscaled A_6b fabrication demand as this technology's demand driver instead "
             "of multiplying by A_5b's DRI_Share/BF_BOF_Share/SCRAP_Share (i.e. treat this "
             "tech's share as 1.0 everywhere, regardless of what A_5b reports for that "
             "region/year/scenario). Unrelated to --green-grey-share-mode single-RES/"
             "single-fossil/single-scrap, which instead pins tech_share_override inside "
             "the CES-nest model (core_equation.py) for --run-model green-grey/"
             "green-grey-scrap runs. Default: off (unchanged share-scaled behavior).",
    )
    parser.add_argument(
        "--grey-supply-source",
        choices=sorted(ms.GREY_SUPPLY_SOURCES.keys()),
        default=None,
        help="Grey/fossil steel supply-curve data source: 'steel_iq' (Steel-IQ fit, baseline_2026 "
             "track; route group depends on --run-model, see above), 'steel_iq-<scenario>' (same "
             "fit files, but an input-cost sensitivity scenario with its own 2030-2050 track, "
             "e.g. steel_iq-iron_ore_up10 -- see config.model_settings.STEEL_IQ_SCENARIOS), "
             "'steel_iq-mic3_<track>' (baseline_2026 shifted in parallel by MIC3 industry-model "
             "cost changes for EUR, e.g. steel_iq-mic3_policy; intended for --green-grey-share-mode "
             "single-fossil -- see config.model_settings.MIC3_SCENARIOS), "
             "or 'gsct-YYYY' for YYYY in 2015-2021 "
             "(Transition Zero GSCT fit for that year; no scrap-EAF equivalent). "
             f"Default: '{ms.GREY_SUPPLY_SOURCE_DEFAULT}'. Under --region-set ATLAS, 'gsct-2021' "
             "only covers 12 non-H12 region codes -- use a Steel-IQ source for full ATLAS "
             "coverage (27 of 27 regions).",
        metavar="SOURCE",
    )
    parser.add_argument(
        "--export-subsidy",
        action="store_true",
        default=ms.EXPORT_SUBSIDY_ENABLED,
        help="Enable export subsidy for fossil steel from regions with CO2 pricing.",
    )
    parser.add_argument(
        "--export-subsidy-pct",
        type=float,
        default=ms.EXPORT_SUBSIDY_PCT,
        help="Percentage of carbon price to use as export subsidy (default: 1.0 = 100%%).",
    )
    parser.add_argument(
        "--cbam-basis",
        dest="cbam_basis",
        choices=ms.CBAM_BASES,
        default=ms.CBAM_BASIS_DEFAULT,
        help="Emission intensity the CBAM (and the export rebate) is charged on: 'tech' (default) "
             "-- each technology its own (RES exempt); 'import_mix' -- every tonne i->j pays the "
             "average intensity of i's shipments to j; 'production_mix' -- every tonne from i pays "
             "the average intensity of i's production. Averages are solved inside the model. "
             "Green-grey(-scrap) runs only; single-tech runs ignore it.",
    )
    parser.add_argument(
        "--cbam-import-weight",
        dest="cbam_import_weight",
        type=float,
        default=ms.CBAM_IMPORT_WEIGHT_DEFAULT,
        metavar="W",
        help="With --cbam-basis tech: share W in [0, 1] of the import-average CBAM in a blend with "
             "the per-tech one -- every tonne of tech e from i to j pays gap * [(1-W) * ef_e,i + "
             "W * ef_imp,ij], the export rebate blended alike (0 = per tech, default; 1 = import_mix). "
             "Adds '_cbam-impw<pct>' to the cache key. See run/run_cbam_mix_sweep.py.",
    )
    parser.add_argument(
        "--cbam-rebate-import-weight",
        dest="cbam_rebate_import_weight",
        type=float,
        default=None,
        metavar="W_R",
        help="The export rebate's own import-average weight W_R in [0, 1]: rebate = rgap * "
             "[(1-W_R) * ef_e,i + W_R * ef_imp,ij]. Default: the same as --cbam-import-weight. "
             "A value different from it adds '_cbam-impw<pct>-rbw<pct>' to the cache key.",
    )
    parser.add_argument(
        "--cbam-blend-basis",
        dest="cbam_blend_basis",
        choices=ms.CBAM_BLEND_BASES,
        default=ms.CBAM_BLEND_BASIS_DEFAULT,
        help="Which average --cbam-import-weight / --cbam-rebate-import-weight blend the per-tech "
             "CBAM and rebate with: 'import_mix' (default, each exporter's shipments to the importer) "
             "or 'production_mix' (the exporter's production). 'production_mix' tags the cache key "
             "'_cbam-prodw<pct>' instead of '_cbam-impw<pct>'.",
    )
    parser.add_argument(
        "--calib-price-basis",
        dest="calib_price_basis",
        choices=ms.CALIB_PRICE_BASES,
        default=None,
        help="Base-year price per region the demand side is calibrated at (R3 experiment, see "
             "src/calib_prices.py). Default: 'mix_adjusted' for steel, 'unit_value' for goods "
             "without supply cost curves (plastics), which only support 'unit_value'. "
             "'mix_adjusted' -- product-mix-adjusted relative prices "
             "(A_3h) on the cost-curve level, with a per-region wedge on the supply curves; "
             "'unit_value' -- observed export unit value, validation-cache params (the old default); "
             "'mix_adjusted_uv' -- world unit value x those relative prices; 'cost' -- grey Steel-IQ "
             "cost at observed output. Every basis but 'unit_value' recalibrates --calib-year (a "
             "specific year) at run time and adds '_pb-<basis>' to the cache key.",
    )
    parser.add_argument(
        "--price-wedge-path",
        dest="price_wedge_path",
        default=ms.PRICE_WEDGE_PATH_DEFAULT,
        help="Path of the 'mix_adjusted' supply-curve wedge: 'constant' (default) or "
             "'linear_to_<YYYY>' (fades to 1 by that year). Ignored by the other bases.",
    )
    parser.add_argument(
        "--wedge-avg",
        dest="wedge_avg",
        action="store_true",
        help="'mix_adjusted' only: Gamma_i (and G) as the geometric mean of the yearly wedges over "
             "PRICE_REF_YEARS (each year with its own production), instead of the calibration year's; "
             "P0_i = Gamma_i * c_i at the calibration year. Adds '-gavg' to the cache key.",
    )
    parser.add_argument(
        "--wedge-lambda", dest="wedge_lambda", type=float, default=1.0, metavar="LAMBDA",
        help="'mix_adjusted' only: keep Gamma_i**LAMBDA in base prices and curves; the rest goes into "
             "alpha/theta (1 = Option 2, default; 0 = Option 3 / cost). Adds '-l<100*LAMBDA>' to the cache key.",
    )
    parser.add_argument(
        "--coalition",
        nargs="+",
        default=[],
        metavar="REGION",
        help=f"Regions that join {ms.COALITION_ANCHOR}'s carbon-policy regime, e.g. --coalition NEU CAZ JPN: "
             f"each adopts {ms.COALITION_ANCHOR}'s CO2 price, so it pays the domestic carbon cost, charges "
             "CBAM on imports and (with --export-subsidy) rebates exports exactly like "
             f"{ms.COALITION_ANCHOR}, with no CBAM/rebate among members. Still subject to --co2price "
             "(none/domestic/cbam). Appended to the cache key as '_coal-<2-letter codes>'.",
    )
    parser.add_argument(
        "--scrap-cap",
        action=argparse.BooleanOptionalAction,
        default=ms.SCRAP_CAP,
        help="Global scrap availability cap on scrap-EAF output (A_6d: BOF + EAF + excess scrap, "
             f"/ {ms.SCRAP_PER_T_EAF} t scrap per t steel). Applies to green-grey-scrap only; "
             "default on. Capped runs carry '_scap' in the cache key; --no-scrap-cap gives the "
             "uncapped model.",
    )
    parser.add_argument(
        "--hbi-market",
        action="store_true",
        help="Trade HBI on its own Armington market (domestic vs imported HBI) upstream of green "
             "steel: green steel = TRACE EAF conversion cost + HBI bought, with each region's TRACE "
             "'hbi' curve shared by its own green steel and its HBI exports. DRI ('driron') freight "
             "and tariffs at the --calib-year. green-grey / green-grey-scrap only; adds '_hbi' to "
             "the cache key.",
    )
    parser.add_argument(
        "--hbi-import-surcharge",
        type=float,
        default=ms.HBI_IMPORT_SURCHARGE_DEFAULT,
        help=f"Surcharge per t of imported HBI used in green steel, EUR/t, on top of freight and "
             f"tariff (default {ms.HBI_IMPORT_SURCHARGE_DEFAULT:g}). A non-default value adds "
             "'-s<value>' to the '_hbi' cache-key tag.",
    )
    parser.add_argument(
        "--hbi-sigma-dom", type=float, default=None, metavar="SIGMA",
        help="HBI only: CES elasticity between domestic and imported HBI (default: the steel "
             "sigma_dom of the elasticity profile). A set value adds '-sd<value>' to the '_hbi' tag.",
    )
    parser.add_argument(
        "--hbi-sigma-imp", type=float, default=None, metavar="SIGMA",
        help="HBI only: CES elasticity between HBI import origins (default: the steel sigma_imp of "
             "the elasticity profile). A set value adds '-si<value>' to the '_hbi' tag.",
    )
    parser.add_argument(
        "--hbi-alpha",
        choices=ms.HBI_ALPHA_MODES,
        default="equal",
        help="HBI import shares by origin: 'equal' (1/(n-1) for every origin, default) or 'steel' "
        "(the calibrated steel shares of the run, so HBI trade follows base-year steel trade). "
        "'steel' adds '-asteel' to the '_hbi' cache-key tag.",
    )
    parser.add_argument(
        "--calib-year",
        default=str(ms.FUTURE_BASE_CALIB_YEAR),
        help=f"Calibration year: '{ms.FUTURE_BASE_CALIB_YEAR}' (default, FUTURE_BASE_CALIB_YEAR) "
             "is the most recent year with complete input data, 'base' for VALID_BASE_YEAR "
             "(the calibration/validation-range anchor, not recommended for projections), "
             "any specific year (1995-2024), 'average' for most recent smoothed params, "
             "or 'average-YEAR' for smoothed at specific year.",
    )
    parser.add_argument(
        "--elasticity-profile",
        default="default",
        # --good is itself a parser argument, so the selected good is unknown when the
        # parser is built. Accept the union of every good's profiles here; the actual
        # per-good validity is enforced below against ELASTICITY_PROFILES_BY_GOOD[good].
        choices=sorted({
            name
            for profiles in ms.ELASTICITY_PROFILES_BY_GOOD.values()
            for name in profiles
        }),
        help="Named elasticity profile. The valid set is good-dependent, taken from "
             "config/model_settings.ELASTICITY_PROFILES_BY_GOOD[<good>] (steel: "
             "ELASTICITY_PROFILES; plastics: ELASTICITY_PROFILES_PLASTICS). "
             "'default' uses that good's DEFAULT_ELAS (unchanged behavior).",
    )
    parser.add_argument(
        "--scenario-PkBudg",
        choices=["650", "1000", "both"],
        default="1000",
        help="Select PKBudg scenario: '650', '1000', or 'both'. Default is '1000'.",
    )
    parser.add_argument(
        "--model", action="store_true",
        help="Run the model bundle. Combine with --viz to also draw the figures from "
             "this run's results.",
    )
    parser.add_argument(
        "--sensitivity", action="store_true",
        help="Run the model bundle and the single-tech (single-res/single-fossil) elasticity "
             "sensitivity sweep. Green-grey has no in-model sweep; for green-grey sensitivity, "
             "generate caches at several --calib-year/--elasticity-profile values and compare them "
             "with run/analyze_policy_sensitivity.py or src/viz_carbon_accounting.py/"
             "src/viz_resource_shuffling.py --mode sensitivity.",
    )
    parser.add_argument(
        "--viz", action="store_true",
        help="Generate the figures. On its own they come from an existing saved bundle; "
             "combined with --model/--sensitivity they come from the run just performed.",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run model, sensitivity and visualization (the same as passing no stage flag).",
    )
    parser.add_argument(
        "--excel",
        action="store_true",
        help="Also write the multi-sheet future_projections_summary_<bundle>.xlsx to the cache/ "
             "folder. Off by default: unlike the .pkl cache, its filename is not keyed to the run "
             "configuration (co2price/calib-year/elasticity-profile/etc.), so it is silently "
             "overwritten by every run and adds real write time. Prefer --viz to regenerate figures "
             "from the parametrized .pkl cache instead.",
    )
    args = parser.parse_args()

    # Resolve the two per-good CLI defaults. Both flags default to None above purely so
    # an explicitly-passed value can be told apart from "not given"; steel's historical
    # defaults are unchanged.
    if args.run_model is None:
        args.run_model = "green-grey" if args.good != "steel" else "both"
        print(f"--run-model not given; defaulting to '{args.run_model}' for good='{args.good}'.")
    if args.green_grey_share_mode is None:
        args.green_grey_share_mode = (
            "single-fossil" if args.good != "steel" else ms.GREEN_GREY_SHARE_MODE
        )
        print(
            f"--green-grey-share-mode not given; defaulting to "
            f"'{args.green_grey_share_mode}' for good='{args.good}'."
        )

    # Set the process-wide good for this run (read by _get_human_cache_key and the run
    # meta dict), then reject option combinations the good cannot support before any
    # input is loaded.
    global GOOD, output_dir
    GOOD = args.good
    if args.good != "steel":
        # Keep each good's bundles/caches/figures in their own tree; steel stays at the
        # historical outputs/<variant>/future/ path.
        output_dir = _model_dir / f"future_{args.good}"
        os.makedirs(output_dir, exist_ok=True)
    ms.check_region_set_for_good(args.region_set, args.good)
    ms.check_future_options_for_good(
        args.run_model, args.green_grey_share_mode, args.co2price, good=args.good
    )

    # Same idea for the good, so the viz layer labels figures with the good that was
    # actually run rather than assuming steel.
    ms.GOOD = args.good

    # Set the process-wide region-set default from the CLI flag. compute_carbon_policy()
    # and other callers that don't receive an explicit region_set fall back to
    # ms.REGION_SET, so this one assignment is enough to make the whole run region-set-
    # aware without threading a new parameter through every intervening function.
    ms.REGION_SET = args.region_set
    # Same pattern for the CO2-intensity source (load_raw_future_inputs, cache key, meta).
    ms.CO2_INT_SOURCE = args.co2_int_src
    print(f"CO2-intensity source: {ms.CO2_INT_SOURCE}")
    # And for the CBAM basis (solve drivers, cache key, meta).
    ms.CBAM_BASIS = args.cbam_basis
    if not 0.0 <= args.cbam_import_weight <= 1.0:
        parser.error("--cbam-import-weight must be in [0, 1]")
    if args.cbam_import_weight > 0 and args.cbam_basis != "tech":
        parser.error("--cbam-import-weight blends the per-tech and the import-average CBAM; it needs "
                     "--cbam-basis tech (--cbam-basis import_mix is the weight-1 case)")
    ms.CBAM_IMPORT_WEIGHT = args.cbam_import_weight
    w_r = args.cbam_rebate_import_weight
    if w_r is not None:
        if not 0.0 <= w_r <= 1.0:
            parser.error("--cbam-rebate-import-weight must be in [0, 1]")
        if w_r > 0 and args.cbam_basis != "tech":
            parser.error("--cbam-rebate-import-weight needs --cbam-basis tech")
    ms.CBAM_REBATE_IMPORT_WEIGHT = w_r
    ms.CBAM_BLEND_BASIS = args.cbam_blend_basis
    print(f"CBAM basis: {ms.CBAM_BASIS}"
          + (f" (import-average weight {ms.CBAM_IMPORT_WEIGHT:g})" if ms.CBAM_IMPORT_WEIGHT > 0 else "")
          + (f", rebate import-average weight {w_r:g}" if w_r is not None else ""))
    # And for the calibration price basis (recalibration below, cache key, meta).
    # calib_prices.recalibrate is steel-only (A_3h steel mix index, grey Steel-IQ curves),
    # so goods without supply cost curves keep the observed unit value.
    if not ms.good_has_supply_curves(args.good):
        if args.calib_price_basis not in (None, "unit_value"):
            raise ValueError(
                f"--calib-price-basis {args.calib_price_basis} is not supported for good='{args.good}' "
                "(it needs the steel export mix index and supply cost curves); use 'unit_value'."
            )
        args.calib_price_basis = "unit_value"
    elif args.calib_price_basis is None:
        args.calib_price_basis = ms.CALIB_PRICE_BASIS_DEFAULT
    ms.CALIB_PRICE_BASIS = args.calib_price_basis
    if args.wedge_avg and args.calib_price_basis != "mix_adjusted":
        parser.error("--wedge-avg needs --calib-price-basis mix_adjusted")
    ms.CALIB_WEDGE_AVG = args.wedge_avg
    if args.wedge_lambda != 1.0 and args.calib_price_basis != "mix_adjusted":
        parser.error("--wedge-lambda needs --calib-price-basis mix_adjusted")
    if not 0.0 <= args.wedge_lambda <= 1.0:
        parser.error("--wedge-lambda must be in [0, 1]")
    ms.CALIB_WEDGE_LAMBDA = args.wedge_lambda
    ms.SCRAP_CAP = args.scrap_cap
    ms.HBI_MARKET = args.hbi_market
    if args.hbi_import_surcharge < 0:
        parser.error("--hbi-import-surcharge must be >= 0")
    ms.HBI_IMPORT_SURCHARGE = args.hbi_import_surcharge
    for name, v in (("--hbi-sigma-dom", args.hbi_sigma_dom), ("--hbi-sigma-imp", args.hbi_sigma_imp)):
        if v is not None and (v <= 1.0):
            parser.error(f"{name} must be > 1 (CES price index needs sigma != 1)")
        if v is not None and not args.hbi_market:
            parser.error(f"{name} needs --hbi-market")
    ms.HBI_SIGMA_DOM = args.hbi_sigma_dom
    ms.HBI_SIGMA_IMP = args.hbi_sigma_imp
    if args.hbi_alpha != "equal" and not args.hbi_market:
        parser.error("--hbi-alpha needs --hbi-market")
    ms.HBI_ALPHA_MODE = args.hbi_alpha
    calib_prices.wedge_factor(args.price_wedge_path, 2030, 2022)  # fail early on a malformed path
    ms.PRICE_WEDGE_PATH = args.price_wedge_path
    print(f"Calibration price basis: {ms.CALIB_PRICE_BASIS}"
          + (f" (wedge path: {ms.PRICE_WEDGE_PATH})" if ms.CALIB_PRICE_BASIS == "mix_adjusted" else ""))

    global ELAS, PRICE_WEDGE, PRICE_WEDGE_CALIB_YEAR, HBI_TRADE_COST_YEARS
    _profiles = ms.ELASTICITY_PROFILES_BY_GOOD[args.good]
    if args.elasticity_profile not in _profiles:
        raise ValueError(
            f"--elasticity-profile {args.elasticity_profile} is not defined for "
            f"good='{args.good}'. Available: {sorted(_profiles)}."
        )
    ELAS = copy.deepcopy(_profiles[args.elasticity_profile])
    print(f"Using elasticity profile '{args.elasticity_profile}' for good='{args.good}': {ELAS}")

    run_green_grey, run_green_grey_scrap, single_techs = _parse_run_model(args.run_model)
    if ms.HBI_MARKET and (single_techs or not (run_green_grey or run_green_grey_scrap)):
        parser.error("--hbi-market needs --run-model green-grey or green-grey-scrap (single-tech "
                     "runs have no HBI market).")
    # Both the (2-tech) green-grey and (3-tech) green-grey-scrap bundles share the same
    # _run_green_grey_bundle()/_save_bundle_outputs() machinery below, distinguished only
    # by this folder name and the include_scrap flag -- they're never both requested in
    # the same invocation (_parse_run_model returns them mutually exclusively), so each
    # accumulates in its own outputs/<variant>/future/<bundle_name>/ folder across
    # separate runs rather than overwriting the other.
    run_green_grey_bundle = run_green_grey or run_green_grey_scrap
    green_grey_bundle_name = "green_grey_scrap" if run_green_grey_scrap else "green_grey"
    run_model_stage, run_sensitivity_stage, run_viz_stage = _parse_run_stage(args)

    projection_years = [int(year.strip()) for year in str(args.projection_years).split(",") if year.strip()]
    if not projection_years:
        raise ValueError("--projection-years must contain at least one year")

    if run_sensitivity_stage and not single_techs:
        print("[WARN] The --sensitivity sweep only applies to single-tech runs (--run-model single-res/single-fossil/single-scrap/both); a green-grey-only run will be model-only.")

    # --- Load calibration cache (for this good's and elasticity profile's own calibration, if it has one) ---
    cache, cache_path, params_base_yr = _load_calibration(
        args.elasticity_profile, args.calib_year, args.region_set, good=args.good
    )

    # Apply scenario filtering based on CLI selection. The REMIND carbon-budget
    # scenarios only ever drove steel's technology split, so a good without that data
    # (plastics) runs its own single scenario instead.
    if args.good != "steel":
        selected_scenarios = ms.future_scenarios_for(args.good)
    else:
        selected_scenarios = _get_selected_scenarios(args.scenario_PkBudg)
    print(f"Running scenarios: {selected_scenarios}")

    # Sanity check: ensure cached parameter tuple matches expected variant shape
    if not isinstance(params_base_yr, (list, tuple)):
        raise RuntimeError(f"Unexpected cache structure: {cache_path} -> {type(params_base_yr)}")
    if len(params_base_yr) <= LEVELS_IDX:
        raise RuntimeError(
            "Calibration cache does not contain the expected parameter tuple for the chosen "
            f"model variant '{MODEL_VARIANT}'. Cache at {cache_path} contains a tuple of length "
            f"{len(params_base_yr)} but variant '{MODEL_VARIANT}' expects at least {LEVELS_IDX + 1} "
            "elements (alpha, theta, ... , base_levels).\n"
            "Please run run_history_validation.py with MODEL_VARIANT set to the desired variant "
            "(or set MODEL_VARIANT_DEFAULT accordingly) so the validation cache is created for that variant."
        )
    base_levels_base_yr = params_base_yr[LEVELS_IDX]
    regions             = cache[ms.CACHE_KEY_REGIONS]
    print(f"Model regions ({len(regions)}): {sorted(regions)}")

    # --coalition: validated against the model regions, then set process-wide like
    # CBAM_BASIS (solve drivers, cache key, meta).
    coalition = sorted({r.strip().upper() for r in args.coalition if r.strip()})
    unknown = [r for r in coalition if r not in regions]
    if unknown:
        raise ValueError(f"--coalition: unknown region(s) {unknown} for --region-set {args.region_set}; "
                         f"choose from {sorted(regions)}.")
    if ms.COALITION_ANCHOR not in regions and coalition:
        raise ValueError(f"--coalition needs the anchor region {ms.COALITION_ANCHOR} in the model regions.")
    if ms.COALITION_ANCHOR in coalition:
        print(f"[WARN] --coalition: {ms.COALITION_ANCHOR} is the anchor and always in the regime; ignoring it.")
        coalition.remove(ms.COALITION_ANCHOR)
    ms.COALITION = tuple(coalition)
    ms.COALITION_KEY_TAG = ms.coalition_key_tag(coalition, regions)
    if coalition:
        print(f"Carbon-policy coalition with {ms.COALITION_ANCHOR}: {coalition} (cache-key tag '{ms.COALITION_KEY_TAG}')")

    # --- Load drivers ---
    needs_scrap = run_green_grey_scrap or "scrap" in single_techs
    if args.grey_supply_source is None and ms.good_has_supply_curves(args.good):
        # Scrap-EAF has no GSCT equivalent, so a scrap-including run needs a Steel-IQ source
        # -- auto-select 'steel_iq' rather than defaulting to GREY_SUPPLY_SOURCE_DEFAULT
        # and failing, should that ever be a GSCT source again. An explicit
        # --grey-supply-source always wins.
        args.grey_supply_source = "steel_iq" if needs_scrap else ms.GREY_SUPPLY_SOURCE_DEFAULT
        print(f"--grey-supply-source not given; defaulting to '{args.grey_supply_source}'.")
    # For a good with no fitted supply cost curves (supply is isoelastic from the
    # calibrated base point) the flag deliberately stays None: load_raw_future_inputs
    # returns before opening any curve file
    raw_inputs = load_raw_future_inputs(
        grey_supply_source=args.grey_supply_source, region_set=args.region_set, include_scrap=needs_scrap,
        good=args.good,
        grey_total_curve=ms.grey_total_curve_active(args.green_grey_share_mode, args.grey_supply_source, run_green_grey),
    )
    # --- Calibration price basis (R3 experiment): recalibrate the calibration year ---
    if ms.CALIB_PRICE_BASIS != "unit_value":
        if not str(args.calib_year).isdigit():
            raise ValueError(f"--calib-price-basis {ms.CALIB_PRICE_BASIS} needs a specific --calib-year "
                             f"(e.g. 2022), not '{args.calib_year}'.")
        if run_sensitivity_stage:
            print("[WARN] --sensitivity sweeps load their own validation-cache calibrations and do not "
                  f"apply --calib-price-basis {ms.CALIB_PRICE_BASIS}.")
        calib_year_int = int(args.calib_year)
        recal = calib_prices.recalibrate(
            ms.CALIB_PRICE_BASIS, calib_year=calib_year_int, region_set=args.region_set,
            regions=regions, elasticities=ELAS, variant=MODEL_VARIANT,
            grey_fits=raw_inputs.grey_exp_curve_fits,
        )
        params_base_yr = recal.params
        base_levels_base_yr = params_base_yr[LEVELS_IDX]
        if ms.CALIB_PRICE_BASIS == "mix_adjusted":
            PRICE_WEDGE = recal.wedge
            PRICE_WEDGE_CALIB_YEAR = calib_year_int
        diag_dir = output_dir / "calib_prices"
        os.makedirs(diag_dir, exist_ok=True)
        # Tag non-default grey supply sources: the costs c_i (and so Gamma_i) depend on them, and
        # without the tag a --grey-supply-source sweep overwrites the baseline diagnostics.
        gs_tag = "" if args.grey_supply_source == ms.GREY_SUPPLY_SOURCE_DEFAULT else f"_gs-{args.grey_supply_source}"
        avg_tag = "_gavg" if ms.CALIB_WEDGE_AVG and ms.CALIB_PRICE_BASIS == "mix_adjusted" else ""
        if ms.CALIB_PRICE_BASIS == "mix_adjusted" and ms.CALIB_WEDGE_LAMBDA != 1.0:
            avg_tag += f"_l{round(ms.CALIB_WEDGE_LAMBDA * 100):03d}"
        diag_path = diag_dir / f"calib_prices_{ms.CALIB_PRICE_BASIS}_{args.region_set}_cal-{calib_year_int}{gs_tag}{avg_tag}.csv"
        recal.diagnostics.to_csv(diag_path)
        print(f"\nRecalibrated {calib_year_int} at '{ms.CALIB_PRICE_BASIS}' prices (diagnostics: {diag_path}):")
        print(recal.diagnostics.round(3).to_string())

    # --- HBI market inputs (--hbi-market): HBI curves, EAF cost, DRI trade costs ---
    hbi_inputs = None
    if ms.HBI_MARKET:
        hbi_inputs = load_hbi_market_inputs(args.region_set, regions, args.calib_year)
        HBI_TRADE_COST_YEARS = hbi_inputs.trade_cost_years
        tct = hbi_inputs.trade_cost_table
        print(f"\nHBI market on: DRI trade costs from {HBI_TRADE_COST_YEARS} "
              f"(median {tct['tc'].median():.3f}; {int(tct['freight_filled'].sum())}/{len(tct)} pairs "
              f"with median-filled freight, {int(tct['tariff_filled'].sum())} with median-filled tariff); "
              f"import surcharge {ms.HBI_IMPORT_SURCHARGE:g} EUR/t; HBI sigma_dom "
              f"{ms.HBI_SIGMA_DOM if ms.HBI_SIGMA_DOM is not None else str(ELAS['sigma_dom']) + ' (steel)'}, "
              f"sigma_imp {ms.HBI_SIGMA_IMP if ms.HBI_SIGMA_IMP is not None else str(ELAS['sigma_imp']) + ' (steel)'}.")

    scenario_drivers = build_future_scenario_drivers(raw_inputs, regions, selected_scenarios)
    # The model bundle and the sensitivity sweeps share one horizon: whatever
    # --projection-years resolved to above. 
    proj_yrs = projection_years
    print(f"\nProjection years: {proj_yrs[0]}–{proj_yrs[-1]} ({len(proj_yrs)} steps)")

    # Reduced years for sensitivity sweeps to speed up execution
    PROJECTION_YEARS = projection_years

    def compute_sensitivity_diagnostics(fdfs, years=None):
        """Compute requested diagnostics from a single scenario fdfs dict.

        Returns a dict of DataFrames: supply/demand summary, import/domestic shares
        per region and per-technology, and import prices per region/tech.
        """
        yrs = years or PROJECTION_YEARS
        diag = {}
        try:
            qsc = fdfs.get("qsc", pd.DataFrame())
            qdc = fdfs.get("qdc", pd.DataFrame())
            qd = fdfs.get("qd", pd.DataFrame())
            qm = fdfs.get("qm", pd.DataFrame())
            qd_e = fdfs.get("qd_e", pd.DataFrame())
            qm_e = fdfs.get("qm_e", pd.DataFrame())
            pm_e = fdfs.get("pm_e", pd.DataFrame())

            # Absolute supply / demand and gap by year
            sup = (qsc[qsc["year"].isin(yrs)]["production"].groupby(qsc["year"]).sum()
                   .rename("supply").reset_index()) if not qsc.empty else pd.DataFrame()
            dem = (qdc[qdc["year"].isin(yrs)]["q_tot"].groupby(qdc["year"]).sum()
                   .rename("demand").reset_index()) if not qdc.empty else pd.DataFrame()
            if not sup.empty or not dem.empty:
                sd = pd.merge(sup, dem, left_on="year", right_on="year", how="outer").fillna(0.0)
                sd["gap_supply_minus_demand"] = sd["supply"] - sd["demand"]
            else:
                sd = pd.DataFrame()
            diag["supply_demand_gap"] = sd

            # import vs dom share per region per technology (from qd_e / qm_e)
            if qd_e is not None and not qd_e.empty and qm_e is not None and not qm_e.empty:
                qd_e_f = qd_e[qd_e["year"].isin(yrs)].rename(columns={"region": "i", "q_dom_e": "qd_e"})
                qm_e_f = qm_e[qm_e["year"].isin(yrs)].rename(columns={"region": "i", "q_imp_e": "qm_e"})
                merged = pd.merge(qd_e_f, qm_e_f, on=["e", "i", "year"], how="outer").fillna(0.0)
                merged["imp_share"] = merged["qm_e"] / (merged["qd_e"] + merged["qm_e"] + 1e-12)
                diag["imp_vs_dom_region_tech"] = merged
            else:
                diag["imp_vs_dom_region_tech"] = pd.DataFrame()

            # imp vs dom per region overall
            if qd is not None and not qd.empty and qm is not None and not qm.empty:
                qd_f = qd[qd["year"].isin(yrs)].rename(columns={"i": "region", "q_dom": "qd"})
                qm_f = qm[qm["year"].isin(yrs)].rename(columns={"i": "region", "q_imp": "qm"})
                merged2 = pd.merge(qd_f, qm_f, on=["region", "year"], how="outer").fillna(0.0)
                merged2["imp_share"] = merged2["qm"] / (merged2["qd"] + merged2["qm"] + 1e-12)
                diag["imp_vs_dom_region"] = merged2
            else:
                diag["imp_vs_dom_region"] = pd.DataFrame()

            # imp vs dom overall
            if not qd.empty and not qm.empty:
                total_qd = qd[qd["year"].isin(yrs)]["q_dom"].groupby(qd["year"]).sum().rename("qd").reset_index()
                total_qm = qm[qm["year"].isin(yrs)]["q_imp"].groupby(qm["year"]).sum().rename("qm").reset_index()
                totm = pd.merge(total_qd, total_qm, on="year", how="outer").fillna(0.0)
                totm["imp_share"] = totm["qm"] / (totm["qd"] + totm["qm"] + 1e-12)
                diag["imp_vs_dom_overall"] = totm
            else:
                diag["imp_vs_dom_overall"] = pd.DataFrame()

            # import price per region per technology
            if pm_e is not None and not pm_e.empty:
                pme = pm_e[pm_e["year"].isin(yrs)].rename(columns={"region": "i", "price_imp_e": "pm_e"})
                diag["imp_price_region_tech"] = pme
            else:
                diag["imp_price_region_tech"] = pd.DataFrame()
        except Exception as exc:
            print(f"  [WARN] compute_sensitivity_diagnostics failed: {exc}")
        return diag

    def _projection_year_suffix(years):
        yrs = sorted({int(year) for year in (years or PROJECTION_YEARS)})
        return "-" + "-".join(str(year) for year in yrs)

    def _flatten_sensitivity_diagnostics_for_csv(nested_diagnostics, metadata_columns):
        frames = []

        def walk(node, path):
            if isinstance(node, dict) and node and all(isinstance(value, pd.DataFrame) or value is None for value in node.values()):
                metadata = dict(zip(metadata_columns, path))
                for diagnostic_name, frame in node.items():
                    if isinstance(frame, pd.DataFrame) and not frame.empty:
                        flat = frame.copy()
                        for key, value in metadata.items():
                            flat[key] = value
                        flat["diagnostic_name"] = diagnostic_name
                        flat["diagnostic_row"] = range(len(flat))
                        frames.append(flat)
                    else:
                        frames.append(pd.DataFrame([{
                            **metadata,
                            "diagnostic_name": diagnostic_name,
                            "diagnostic_row": pd.NA,
                            "__empty__": True,
                        }]))
                return

            if isinstance(node, dict):
                for key, value in node.items():
                    walk(value, path + [key])

        walk(nested_diagnostics, [])
        if not frames:
            return pd.DataFrame()

        result = pd.concat(frames, ignore_index=True, sort=False)
        preferred = list(metadata_columns) + ["diagnostic_name", "diagnostic_row"]
        remaining = [column for column in result.columns if column not in preferred]
        return result[preferred + remaining]

    def _write_sensitivity_diagnostics(base_dir, stem, nested_diagnostics, years, metadata_columns):
        os.makedirs(base_dir, exist_ok=True)
        year_suffix = _projection_year_suffix(years)
        pkl_path = base_dir / f"sensitivity_diagnostics_{stem}{year_suffix}.pkl"
        csv_path = base_dir / f"sensitivity_diagnostics_{stem}{year_suffix}.csv"

        with open(pkl_path, "wb") as fh:
            pickle.dump(nested_diagnostics, fh)

        csv_frame = _flatten_sensitivity_diagnostics_for_csv(nested_diagnostics, metadata_columns)
        csv_frame.to_csv(csv_path, index=False)

        print(f"  Saved sensitivity diagnostics: {pkl_path}")
        print(f"  Saved sensitivity diagnostics CSV: {csv_path}")
        return pkl_path, csv_path

    green_grey_scenarios_dfs = {}
    green_grey_active_scenario = None
    green_grey_active_dfs = None
    sensitivity_results = {}
    if run_green_grey_bundle and run_model_stage:
        green_grey_proj_yrs = proj_yrs if run_model_stage else PROJECTION_YEARS
        if green_grey_proj_yrs != proj_yrs:
            print(f"Using reduced projection years for {green_grey_bundle_name} bundle: {green_grey_proj_yrs}")
        green_grey_scenarios_dfs = _run_green_grey_bundle(
            scenario_drivers=scenario_drivers,
            proj_yrs=green_grey_proj_yrs,
            params_base_yr=params_base_yr,
            base_levels_base_yr=base_levels_base_yr,
            regions=regions,
            raw_inputs=raw_inputs,
            alpha_green_mode=args.alpha_green,
            co2price_mode=args.co2price,
            green_grey_share_mode=args.green_grey_share_mode,
            export_subsidy_enabled=args.export_subsidy,
            export_subsidy_pct=args.export_subsidy_pct,
            carbon_price_bound=args.co2price_bound,
            include_scrap=run_green_grey_scrap,
            good=args.good,
            hbi_inputs=hbi_inputs,
        )
        # Find first available scenario (handles carbon pricing suffixes)
        green_grey_active_scenario = scenario_drivers.scenario_run_order[0]
        # If co2price mode is "all" or "cbam", scenarios may have suffixes like _NO_CO2PRICE, _DOMESTIC_CO2PRICE, _CBAM
        active_scenario_key = None
        for possible_key in [green_grey_active_scenario, f"{green_grey_active_scenario}_NO_CO2PRICE", f"{green_grey_active_scenario}_DOMESTIC_CO2PRICE", f"{green_grey_active_scenario}_CBAM"]:
            if possible_key in green_grey_scenarios_dfs:
                active_scenario_key = possible_key
                break

        if active_scenario_key is None:
            # Fallback: use first available scenario
            active_scenario_key = next(iter(green_grey_scenarios_dfs.keys()))

        green_grey_active_dfs = green_grey_scenarios_dfs[active_scenario_key]
        # Update the active scenario name to match what we found
        green_grey_active_scenario = active_scenario_key

    single_tech_scenarios_dfs = {}
    if single_techs and (run_model_stage or run_viz_stage):
        if run_viz_stage and not run_model_stage:
            single_tech_scenarios_dfs, _ = _load_bundle_outputs(
                output_dir / "single_tech" / "cache", "single_tech",
                run_model=args.run_model,
                co2price_mode=args.co2price,
                alpha_green=args.alpha_green,
                green_grey_share_mode=args.green_grey_share_mode,
                projection_years=projection_years,
                export_subsidy_enabled=args.export_subsidy,
                export_subsidy_pct=args.export_subsidy_pct,
                scenario_pkbudg=args.scenario_PkBudg,
                calib_year=args.calib_year,
                elasticity_profile=args.elasticity_profile,
                elasticities=ELAS,
                carbon_price_bound=args.co2price_bound,
                grey_supply_source=args.grey_supply_source,
                single_tech_full_demand=args.single_tech_full_demand,
            )
        else:
            single_tech_scenarios_dfs = _run_single_tech_bundle(
                raw_inputs=raw_inputs,
                regions=regions,
                params_base_yr=params_base_yr,
                base_levels_base_yr=base_levels_base_yr,
                proj_yrs=proj_yrs,
                techs=single_techs,
                alpha_green_mode=args.alpha_green,
                co2price_mode=args.co2price,
                green_grey_share_mode=args.green_grey_share_mode,
                export_subsidy_enabled=args.export_subsidy,
                export_subsidy_pct=args.export_subsidy_pct,
                scenarios=selected_scenarios,
                carbon_price_bound=args.co2price_bound,
                single_tech_full_demand=args.single_tech_full_demand,
            )

    # Single-tech sensitivity sweeps (reduced years) — run if requested
    if single_techs and run_sensitivity_stage:
        single_sens_results = {}
        single_sens_diags = {}
        _sweep_calibs: dict = {}  # profile name -> calibrated params tuple, loaded once per profile
        for tech in single_techs:
            try:
                st_drivers = build_single_tech_future_drivers(
                    raw_inputs, regions, tech=tech, scenarios=selected_scenarios,
                    full_demand=args.single_tech_full_demand,
                )
            except Exception as exc:
                print(f"  Skipping single-tech sensitivities for {tech} (driver build failed): {exc}")
                continue
            if not st_drivers or not st_drivers.scenario_run_order:
                print(f"  No single-tech scenarios for {tech}; skipping sensitivities.")
                continue
            st_active = st_drivers.scenario_run_order[0]
            single_sens_results[tech] = {}
            single_sens_diags[tech] = {}
            # Parameters to sweep for single-tech runs
            st_params = {
                "sigma_dom": SENSITIVITY_VALUES.get("sigma_dom", []),
                "sigma_imp": SENSITIVITY_VALUES.get("sigma_imp", []),
                "eta_s": SENSITIVITY_VALUES.get("eta_s", []),
                "eps_d": SENSITIVITY_VALUES.get("eps_d", []),
            }
            for param, values in st_params.items():
                single_sens_results[tech].setdefault(param, {})
                single_sens_diags[tech].setdefault(param, {})
                print(f"\n{'='*60}\n  Single-tech sensitivities: {tech}  param={param}  {values}\n{'='*60}")
                for val in values:
                    # reuse central if equals baseline
                    if param in ELAS and val == ELAS.get(param):
                        print(f"    {param}={val} → reuse central single-tech run if available")
                        single_sens_results[tech][param][val] = single_tech_scenarios_dfs.get(f"{st_active}_SINGLE_{tech}", {})
                        single_sens_diags[tech][param][val] = compute_sensitivity_diagnostics(single_sens_results[tech][param][val], years=PROJECTION_YEARS)
                        continue
                    elas_ov = {**ELAS, param: val} if param in ELAS else {**ELAS}
                    # A calibration-relevant elasticity (sigma_imp/sigma_dom) also changes the shares
                    # backed out from base-year data, so use that profile's own calibration; eps_d/eta_s
                    # don't enter the calibration and keep the current one.
                    sens_params, sens_base_levels = params_base_yr, base_levels_base_yr
                    if param in ms.CALIBRATION_ELASTICITY_KEYS:
                        sens_profile = next((n for n, p in ms.elasticity_profiles_for(args.good).items() if p == elas_ov), None)
                        if sens_profile is None:
                            print(f"    [WARN] No elasticity profile matches {param}={val} on top of '{args.elasticity_profile}'; "
                                  f"running on the current calibration (benchmark not preserved).")
                        else:
                            if sens_profile not in _sweep_calibs:
                                _sweep_calibs[sens_profile] = _load_calibration(sens_profile, args.calib_year, args.region_set, good=args.good)[2]
                            sens_params = _sweep_calibs[sens_profile]
                            sens_base_levels = sens_params[LEVELS_IDX]
                    key = f"{st_active}__{param}={val}__SINGLE_{tech}"
                    print(f"    Running {key} (years={PROJECTION_YEARS})")
                    res = _run_scenario(
                        key,
                        PROJECTION_YEARS,
                        sens_params,
                        sens_base_levels,
                        regions,
                        hbi_exp_curve_fits=raw_inputs.hbi_exp_curve_fits,
                        grey_exp_curve_fits=raw_inputs.grey_exp_curve_fits,
                        grey_ef=raw_inputs.grey_ef,
                        scrap_ef=raw_inputs.scrap_ef,
                        driver_qdc=st_drivers.demand_by_scenario.get(st_active),
                        green_grey_nest_override="none",
                        alpha_green_mode_override=args.alpha_green,
                        trade_tech=tech,
                        elas_override=elas_ov,
                        cbam_enabled=True,  # Sensitivity runs use CBAM by default
                        green_grey_share_mode_override=args.green_grey_share_mode,
                        export_subsidy_enabled=args.export_subsidy,
                        export_subsidy_pct=args.export_subsidy_pct,
                        carbon_price_bound=args.co2price_bound,
                    )
                    # Print diagnostics for single-tech sensitivity runs
                    qsc = res.get("qsc")
                    qdc = res.get("qdc")
                    q_ij = res.get("q_ij")
                    qm = res.get("qm")

                    if all(df is not None and not df.empty for df in [qsc, qdc, q_ij, qm]):
                        sum_qsc = float(qsc["production"].sum())
                        sum_qdc = float(qdc["q_tot"].sum())
                        sum_q_ij = float(q_ij["quantity"].sum())
                        sum_qm = float(qm["q_imp"].sum())

                        print(f"\n--- Diagnostics ---")
                        print(f"  sum of all qsc:   {sum_qsc:,.3f}")
                        print(f"  sum of all qdc:   {sum_qdc:,.3f}")
                        print(f"  sum of all q_ij:  {sum_q_ij:,.3f}")
                        print(f"  sum of all qm:    {sum_qm:,.3f}")

                    single_sens_results[tech][param][val] = res
                    single_sens_diags[tech][param][val] = compute_sensitivity_diagnostics(res, years=PROJECTION_YEARS)

        # persist single-tech diagnostics
        try:
            _write_sensitivity_diagnostics(
                output_dir / "single_tech",
                "single_tech",
                single_sens_diags,
                PROJECTION_YEARS,
                ["trade_tech", "sensitivity_parameter", "sensitivity_value"],
            )
        except Exception as exc:
            print(f"  [WARN] Could not write single-tech sensitivity diagnostics: {exc}")

    if run_viz_stage and not run_model_stage:
        if run_green_grey_bundle and not green_grey_scenarios_dfs:
            green_grey_scenarios_dfs, sensitivity_results = _load_bundle_outputs(
                output_dir / green_grey_bundle_name / "cache", green_grey_bundle_name,
                run_model=args.run_model,
                co2price_mode=args.co2price,
                alpha_green=args.alpha_green,
                green_grey_share_mode=args.green_grey_share_mode,
                projection_years=projection_years,
                export_subsidy_enabled=args.export_subsidy,
                export_subsidy_pct=args.export_subsidy_pct,
                scenario_pkbudg=args.scenario_PkBudg,
                calib_year=args.calib_year,
                elasticity_profile=args.elasticity_profile,
                elasticities=ELAS,
                carbon_price_bound=args.co2price_bound,
                grey_supply_source=args.grey_supply_source,
            )
            green_grey_active_scenario = next(iter(green_grey_scenarios_dfs), None)

    if green_grey_scenarios_dfs:
        _save_bundle_outputs(
            bundle_name=green_grey_bundle_name,
            scenarios_dfs=green_grey_scenarios_dfs,
            sensitivity_results=sensitivity_results,
            proj_yrs=proj_yrs,
            regions=regions,
            bundle_dir=output_dir / green_grey_bundle_name / "cache",
            cache_path=cache_path,
            fab_file=ms.model_input_path(
                ms.region_set_file("FAB_DEMAND", args.region_set, args.good)
            ),
            region_csv=REGION_CSV,
            geojson_cache=GEOJSON_CACHE,
            model_variant=MODEL_VARIANT,
            target_scenario=green_grey_active_scenario,
            steel_exp_curve_fits=raw_inputs.hbi_exp_curve_fits,
            supply_base_levels=(None if ms.good_has_supply_curves(args.good)
                                else base_levels_base_yr),
            supply_eta=ELAS.get("eta_s"),
            write_cache=run_model_stage,
            write_excel=run_model_stage and args.excel,
            generate_figures=run_viz_stage,
            run_model=args.run_model,
            co2price_mode=args.co2price,
            alpha_green=args.alpha_green,
            green_grey_share_mode=args.green_grey_share_mode,
            projection_years=projection_years,
            export_subsidy_enabled=args.export_subsidy,
            export_subsidy_pct=args.export_subsidy_pct,
            scenario_pkbudg=args.scenario_PkBudg,
            calib_year=args.calib_year,
            elasticity_profile=args.elasticity_profile,
            elasticities=ELAS,
            carbon_price_bound=args.co2price_bound,
            grey_supply_source=args.grey_supply_source,
        )

    if single_tech_scenarios_dfs:
        _save_bundle_outputs(
            bundle_name="single_tech",
            scenarios_dfs=single_tech_scenarios_dfs,
            sensitivity_results={},
            proj_yrs=proj_yrs,
            regions=regions,
            bundle_dir=output_dir / "single_tech" / "cache",
            cache_path=cache_path,
            fab_file=ms.model_input_path(
                ms.region_set_file("FAB_DEMAND", args.region_set, args.good)
            ),
            region_csv=REGION_CSV,
            geojson_cache=GEOJSON_CACHE,
            model_variant=MODEL_VARIANT,
            target_scenario=next(iter(single_tech_scenarios_dfs)),
            steel_exp_curve_fits=raw_inputs.hbi_exp_curve_fits,
            supply_base_levels=(None if ms.good_has_supply_curves(args.good)
                                else base_levels_base_yr),
            supply_eta=ELAS.get("eta_s"),
            write_cache=run_model_stage,
            write_excel=run_model_stage and args.excel,
            generate_figures=run_viz_stage,
            run_model=args.run_model,
            co2price_mode=args.co2price,
            alpha_green=args.alpha_green,
            green_grey_share_mode=args.green_grey_share_mode,
            projection_years=projection_years,
            export_subsidy_enabled=args.export_subsidy,
            export_subsidy_pct=args.export_subsidy_pct,
            scenario_pkbudg=args.scenario_PkBudg,
            calib_year=args.calib_year,
            elasticity_profile=args.elasticity_profile,
            elasticities=ELAS,
            carbon_price_bound=args.co2price_bound,
            grey_supply_source=args.grey_supply_source,
            single_tech_full_demand=args.single_tech_full_demand,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
