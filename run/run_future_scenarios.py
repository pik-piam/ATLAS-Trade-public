"""
run_future_scenarios.py — ATLAS Trade Model: Future Projections
====================================================================

Driver for future projection runs of the green/grey steel (or plastics) trade model.

Bundles (select with `--run-model`):
    - green-grey       : the 2-tech (fossil vs RES) model (default); grey's supply curve is
                         the "combined" route group (scrap-EAF cost folded into fossil's)
    - green-grey-scrap : the 3-tech (fossil vs RES vs scrap) model; grey switches to the
                         "fossil_unabated" route group, scrap gets its own curve and the
                         global scrap cap (--no-scrap-cap to drop it)

`--green-grey-share-mode single-fossil` / `single-RES` / `single-scrap` collapses the CES
nest to one technology everywhere (used for plastics, and for the MIC3 steel runs).

Each bundle writes to its own outputs/output_no_cet/future/<bundle>/ folder (plastics:
future_plastics/), with one cache file per configuration (see _get_human_cache_key), so
runs with different options accumulate side by side.

Stages (select with flags; when omitted, both run):
    - --model : run the model and write the cache
    - --viz   : draw the figures (from this run, or alone from an existing cache)
    - --all   : model and figures (same as no flag)

Carbon pricing (select with --co2price):
    - all      : run none, domestic and cbam (default)
    - cbam     : CBAM with CO2 price only
    - domestic : domestic CO2 price only
    - none     : no CO2 price

Examples
    # 2-tech steel model, model only:
    python run/run_future_scenarios.py --run-model green-grey --model

    # MIC3 steel run (fossil only, EUR costs shifted by the MIC3 policy track):
    python run/run_future_scenarios.py --green-grey-share-mode single-fossil \
        --grey-supply-source steel_iq-mic3_policy --model

    # Plastics (REMIND regions, no CO2 price; defaults to single-fossil):
    python run/run_future_scenarios.py --good plastics --region-set REMIND --co2price none --model

    # 3-tech model with export rebate:
    python run/run_future_scenarios.py --run-model green-grey-scrap --model --export-subsidy

    # Redraw figures from an existing cache:
    python run/run_future_scenarios.py --run-model green-grey --viz

Prerequisites:
    Run `run_history_validation.py` (same --region-set/--good/--elasticity-profile) first;
    it writes the calibration cache this script loads.

See docs/user_guide.md for every option.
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
    build_plastics_supply_curve_drivers,
    build_tech_supply_curve_drivers,
    load_raw_future_inputs,
    resolve_exogenous_qdc,
)
from core_equation import solve_trade_model
import calib_prices

# =============================================================
# CONFIGURATION
# =============================================================
# Calibrated parameter tuples are (df_alpha, df_theta_ces, base_levels).
LEVELS_IDX = 2

# Traded good for this run, set from --good in main(). Module-level (like ELAS and
# ms.REGION_SET) so the cache-key/meta helpers stay consistent across every call site
# without threading a parameter through each one.
GOOD = ms.GOOD

BASE_DIR   = ms.BASE_DIR
_model_dir = ms.model_output_root()
output_dir = _model_dir / "future"
os.makedirs(output_dir, exist_ok=True)

# Per-region supply-curve wedge Gamma_i of the "mix_adjusted" calibration price basis, set in
# main() by calib_prices.recalibrate(); empty for every other basis (no curve scaling).
PRICE_WEDGE: dict = {}
PRICE_WEDGE_CALIB_YEAR: int | None = None
# Calibration grey costs c_i (EUR/t), for the additive wedge form (--wedge-form add).
PRICE_WEDGE_COST: dict = {}

REGION_CSV    = ms.model_input_path(ms.FILE_REGION_MAPPING)
GEOJSON_CACHE = BASE_DIR / "outputs" / "world_countries_110m.geojson"

ELAS             = ms.ELAS_FUTURE.copy()
GENERATE_FIGURES = ms.GENERATE_FIGURES

# Set on the first solve_trade_model() call across the whole script run (see _run_scenario),
# so the LaTeX/PDF equation export -- structural, not data-dependent -- is refreshed exactly
# once per run rather than once per scenario/carbon-config/year.
_DIAGNOSTICS_EXPORTED = False
# Failed year solves of this process, as "<scenario> <year>: <reason>" strings: a solve that
# raises (e.g. GAMS "Node limit exceeded" when runs share a license) or ends with an
# infeasible/error model status. Any entry stops the bundle cache from being written and
# makes main() exit with code 1, so a broken run is never saved as a valid cache.
_SOLVE_FAILURES: list[str] = []
_BAD_STATUS_WORDS = ("Infeasible", "Unbounded", "NoSolution", "Error", "Interrupt")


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
    layout, some configurations (particularly green-grey-scrap, whose bundle and
    run-model names are themselves longer) cross Windows' classic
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
                         grey_supply_source=None, region_set=None,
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
        green-grey_domestic_hist_shares_expsdy100_both_2025-2070_cal-20_sdom2.5_simp6.0_stech6.0_CO2-LOW_steel-iq-iron-ore-up10_REMIND.pkl
        grn-gry-scrp_cbam_hist_equal_noexpsdy_1000_2050_cal-avg-22_sdom2.5_simp6.0_stech6.0_CO2-MID_steel-iq_ATLAS.pkl

    Parameters
    ----------
    run_model : str
        --run-model value ("green-grey" or "green-grey-scrap"). Displayed as-is except
        "green-grey-scrap", which is abbreviated to "grn-gry-scrp" in the key.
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
        --grey-supply-source CLI value (e.g. "steel_iq", "steel_iq-iron_ore_up10") --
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
    co2_int_source : str, optional
        --co2-int-src value ("steel-iq"/"remind", default: config.model_settings.CO2_INT_SOURCE).
        Appended as "_co2int-<source>" only for the non-default source.
    cbam_basis : str, optional
        --cbam-basis value (default: config.model_settings.CBAM_BASIS). Appended as
        "_cbam-imp"/"_cbam-prod" (ms.cbam_key_tag) only for a non-default basis.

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
    # CO2-intensity source (ms.CO2_INT_SOURCE, set from --co2-int-src): tagged only when it
    # isn't the default, keeping default paths short (MAX_PATH).
    co2_int_source = co2_int_source or ms.CO2_INT_SOURCE
    co2_int_tag = "" if co2_int_source == ms.CO2_INT_SOURCE_DEFAULT else f"_co2int-{sanitize(co2_int_source)}"
    cbam_basis_tag = ms.cbam_key_tag(cbam_basis)
    # Global scrap cap: tagged only when it applies (green-grey-scrap with ms.SCRAP_CAP on),
    # so untagged green-grey-scrap caches are the uncapped runs.
    scrap_cap_tag = ms.SCRAP_CAP_KEY_TAG if (ms.SCRAP_CAP and _parse_run_model(str(run_model))[1]) else ""
    # Single-fossil green-grey runs on the A_11d "total" fossil curve (ms.grey_total_curve_active):
    # tagged so they never reuse a cache built on the "combined" curve.
    grey_total_tag = (
        ms.GREY_TOTAL_KEY_TAG
        if ms.grey_total_curve_active(green_grey_share_mode, grey_supply_source, _parse_run_model(str(run_model))[0])
        else ""
    )
    key = (
        f"{sanitize(_RUN_MODEL_KEY_ABBREV.get(run_model, run_model))}_"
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
        f"{ms.calib_price_key_tag()}"
        f"{scrap_cap_tag}"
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
# see core_equation._build_green_grey_share_tables). "single-scrap" is only meaningful for a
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
    alpha_green_mode_override=None,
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
    """
    global _DIAGNOSTICS_EXPORTED
    _ELAS        = ELAS
    _good        = good or GOOD
    struct_params = tuple(p.copy() for p in params_base_yr[:LEVELS_IDX])
    base_lev      = copy.deepcopy(base_levels_base_yr)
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
        `_ELAS` (the --elasticity-profile in use), so an --elasticity-profile run actually
        changes the supply response rather than silently reusing the default eta_s.
        """
        if not ms.good_has_supply_curves(_good):
            return {}, build_plastics_supply_curve_drivers(
                regions, base_lev, _eta_fallback,
            )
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
            hbi = calib_prices.apply_price_wedge({"RES": hbi}, wedge, cost=PRICE_WEDGE_COST)["RES"]
            tech = calib_prices.apply_price_wedge(tech, wedge, cost=PRICE_WEDGE_COST)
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
        drivers["green_grey_nest"] = ms.FUTURE_GREEN_GREY_NEST
        drivers["alpha_green_mode"] = alpha_green_mode_override or "historic"
        drivers["scenario"] = scen_name
        drivers["cbam_enabled"] = cbam_enabled
        drivers["carbon_tax_enabled"] = carbon_tax_enabled
        drivers["export_subsidy_enabled"] = export_subsidy_enabled
        drivers["export_subsidy_pct"] = export_subsidy_pct
        drivers["cbam_basis"] = cbam_basis or ms.CBAM_BASIS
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
        # supply curve drivers
        drivers["supply_curves_by_tech"] = tech_drivers

        driver_log.extend(
            {"year": yr, "region": r, "exog_qdc_Mt": exog_qdc[r] / 1e6,
             "qsc0_source": "hbi_exp_curve" if r in hbi_driver else "cache"}
            for r in regions
        )

        try:
            export_now = not _DIAGNOSTICS_EXPORTED
            _DIAGNOSTICS_EXPORTED = True
            res = solve_trade_model(yr, regions, struct_params + (base_lev,), drivers, _ELAS.copy(),
                                    export_diagnostics=export_now)
            status = str(res.get("status"))
            if any(word in status for word in _BAD_STATUS_WORDS):
                print(f"    {yr}: FAILED  (status={status})")
                _SOLVE_FAILURES.append(f"{scen_name} {yr}: status {status}")
                all_results[yr] = None
            else:
                all_results[yr] = res
                print(f"    {yr}: OK  (status={status})")
        except Exception as exc:
            print(f"    {yr}: ERROR – {exc}")
            _SOLVE_FAILURES.append(f"{scen_name} {yr}: {exc}")
            all_results[yr] = None

    # Collect per-year results into single DataFrames
    qty_keys   = ["qsc", "qd", "qm", "qdc", "qsc_e", "qd_e", "qm_e", "qdc_e", "co2_emissions",
                  "qdc_composite", "tonnage_residual"]
    price_keys = ["pd", "pdc", "pm", "pd_e", "pm_e", "psc_e", "psc",
                  # EUR/t prices and money flows (see core_equation._price_reporting)
                  "p_ij_e", "pm_avg_e", "price_per_tonne", "money_flows"]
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
):
    """Run all scenarios in the green/grey (multi-tech) model bundle.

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
            )

            # Print diagnostics for this CBAM variant
            _print_scenario_diagnostics(scenario_key, scenarios_dfs[scenario_key])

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
):
    """Save bundle outputs: cache, Excel summary, and figures.

    Orchestrates three optional output stages for a scenario bundle (green-grey or green-grey-scrap):
    1. Pickle cache: Fast reload of scenarios_dfs + sensitivity_results
    2. Excel summary: Per-scenario tables with all quantities and prices
    3. Figure generation: Automatic plots (trade flows, prices, supply trends, etc.)

    Parameters
        bundle_name (str): Name of bundle ("green_grey" or "green_grey_scrap").
        scenarios_dfs (dict): Results from _run_*_bundle() (or empty if viz-only mode).
        sensitivity_results (dict): Always {} -- a retained cache-schema field (older caches
            stored an in-model sensitivity sweep here).
        proj_yrs (list[int]): Projection years available.
        regions (list[str]): Region codes.
        bundle_dir (Path): Output directory for this bundle (e.g., .../future/green_grey/).
        cache_path (Path): Path to validation cache (for context).
        fab_file (str): Path to fabrication demand file.
        region_csv (str): Path to region mapping CSV.
        geojson_cache (str): Path to cached geojson for map generation.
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
        "calib_price_basis": ms.CALIB_PRICE_BASIS,
        "scrap_cap": (
            bool(ms.SCRAP_CAP and _parse_run_model(str(run_model))[1]) if run_model else False
        ),
        "scrap_per_t_eaf": ms.SCRAP_PER_T_EAF,
        "price_wedge_path": ms.PRICE_WEDGE_PATH,
        "price_wedge_avg": bool(ms.CALIB_WEDGE_AVG and ms.CALIB_PRICE_BASIS == "mix_adjusted"),
        "price_wedge_lambda": float(ms.CALIB_WEDGE_LAMBDA) if ms.CALIB_PRICE_BASIS == "mix_adjusted" else None,
        "price_wedge": dict(PRICE_WEDGE),
        "price_wedge_benchmark": ms.CALIB_WEDGE_BENCHMARK if ms.CALIB_PRICE_BASIS == "mix_adjusted" else None,
        "price_wedge_form": ms.CALIB_WEDGE_FORM if ms.CALIB_PRICE_BASIS == "mix_adjusted" else None,
        "price_wedge_cost": dict(PRICE_WEDGE_COST),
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
        "bundle_name": bundle_name,
        "cache_key": cache_key,
        "figures_dir": str(figures_dir),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _get_git_commit_hash(),
    }

    if write_cache and _SOLVE_FAILURES:
        print(f"\n[ERROR] {len(_SOLVE_FAILURES)} solve(s) failed; not writing {bundle_cache}.")
        write_cache = False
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
            target_scenario=target_scenario,
            steel_exp_curve_fits=steel_exp_curve_fits,
            supply_base_levels=supply_base_levels,
            supply_eta=supply_eta,
        )

    return bundle_cache, excel_out


def _load_bundle_outputs(bundle_dir, bundle_name, run_model=None, co2price_mode=None, alpha_green=None, green_grey_share_mode=None, projection_years=None, export_subsidy_enabled=False, export_subsidy_pct=1.0, scenario_pkbudg=None, calib_year=None, elasticity_profile=None, elasticities=None, carbon_price_bound=None, grey_supply_source=None):
    """Load bundle outputs from cache.

    Parameters
    ----------
    bundle_dir : Path
        Output directory for this bundle (e.g., .../future/green_grey/).
    bundle_name : str
        Name of bundle ("green_grey" or "green_grey_scrap").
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


def _parse_run_model(value: str) -> tuple[bool, bool]:
    """Returns (run_green_grey, run_green_grey_scrap) for a --run-model value."""
    selection = value.strip().lower()
    if selection in {"green-grey", "green_grey", "greengrey"}:
        return True, False
    if selection in {"green-grey-scrap", "green_grey_scrap", "greengreyscrap"}:
        return False, True
    raise ValueError("Unknown run model. Use one of: green-grey, green-grey-scrap")


def _parse_run_stage(args) -> tuple[bool, bool]:
    """Resolve (run_model, run_viz) from the stage flags.

    The flags combine, so `--model --viz` runs the model and then draws the figures
    from its results. `--all`, or passing no stage flag at all, runs both.
    """
    if args.all or not any([args.model, args.viz]):
        return True, True
    return bool(args.model), bool(args.viz)


# =============================================================
# MAIN
# =============================================================

def _load_calibration(elasticity_profile: str, calib_year: str, region_set: str, good: str | None = None):
    """Load the validation cache calibrated for `elasticity_profile` and pick `calib_year`'s params.

    Profiles that change a calibration elasticity (sigma_imp/sigma_dom) read their own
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
             "--region-set REMIND, --co2price none and --run-model green-grey, and "
             "defaults --green-grey-share-mode to single-fossil.",
    )
    parser.add_argument(
        "--run-model",
        choices=["green-grey", "green-grey-scrap"],
        default="green-grey",
        help="Model to run: 'green-grey' (2-tech fossil/RES, default) or 'green-grey-scrap' "
             "(3-tech fossil/RES/scrap-EAF). Each writes to its own "
             "outputs/output_no_cet/future/<bundle>/ folder.",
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
        help="Comma-separated projection years (default: 2035,2040,2050). The demand drivers "
             "offer more (2025-2070 today, see config.model_settings.PROJ_YEARS) -- widen the "
             "horizon by listing those years explicitly.",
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
             "'single-scrap' collapse the CES nest to one technology everywhere "
             "(drivers['tech_share_override'] pins that tech's share to 1.0, the rest to 0.0). "
             "'single-scrap' additionally requires --run-model green-grey-scrap, "
             "since scrap is only a structurally active technology in that bundle. "
             f"Default: {ms.GREEN_GREY_SHARE_MODE} for steel, single-fossil for plastics "
             "(which has no technology differentiation).",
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
             "single-fossil -- see config.model_settings.MIC3_SCENARIOS). "
             f"Default: '{ms.GREY_SUPPLY_SOURCE_DEFAULT}'.",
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
             "Adds '_cbam-imp'/'_cbam-prod' to the cache key for a non-default basis.",
    )
    parser.add_argument(
        "--calib-price-basis",
        dest="calib_price_basis",
        choices=ms.CALIB_PRICE_BASES,
        default=None,
        help="Base-year price per region the demand side is calibrated at (see "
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
        "--wedge-benchmark", dest="wedge_benchmark", choices=ms.CALIB_WEDGE_BENCHMARKS, default="mean",
        help="'mix_adjusted' only: 'mean' (default) -- G = production-weighted mean of r_i/c_i, Gamma "
             "averages 1; 'median' -- Gamma divided by its production-weighted median, so the median "
             "region (China) is priced at its own cost. Adds '-gmed' to the cache key.",
    )
    parser.add_argument(
        "--wedge-form", dest="wedge_form", choices=ms.CALIB_WEDGE_FORMS, default="mult",
        help="'mix_adjusted' only: how the projection applies Gamma_i -- 'mult' (default) multiplies "
             "every technology's curve by Gamma_i; 'add' shifts every curve by (Gamma_i - 1) * c_i EUR/t "
             "(same base-year prices, cost-based green-grey gap). "
             "Adds '-add' to the cache key.",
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
        help="Run the model and write the cache. Combine with --viz to also draw the figures "
             "from this run's results.",
    )
    parser.add_argument(
        "--viz", action="store_true",
        help="Generate the figures. On its own they come from an existing saved bundle; "
             "combined with --model they come from the run just performed.",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run the model and draw the figures (the same as passing no stage flag).",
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

    # Resolve the per-good share-mode default. The flag defaults to None above purely so
    # an explicitly-passed value can be told apart from "not given".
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
        # Keep each good's bundles/caches/figures in their own tree; steel stays at
        # outputs/output_no_cet/future/.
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
    print(f"CBAM basis: {ms.CBAM_BASIS}")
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
    if args.calib_price_basis != "mix_adjusted":
        if args.wedge_benchmark != "mean":
            parser.error("--wedge-benchmark needs --calib-price-basis mix_adjusted")
        if args.wedge_form != "mult":
            parser.error("--wedge-form needs --calib-price-basis mix_adjusted")
    ms.CALIB_WEDGE_BENCHMARK = args.wedge_benchmark
    ms.CALIB_WEDGE_FORM = args.wedge_form
    ms.SCRAP_CAP = args.scrap_cap
    calib_prices.wedge_factor(args.price_wedge_path, 2030, 2022)  # fail early on a malformed path
    ms.PRICE_WEDGE_PATH = args.price_wedge_path
    print(f"Calibration price basis: {ms.CALIB_PRICE_BASIS}"
          + (f" (wedge path: {ms.PRICE_WEDGE_PATH}, benchmark: {ms.CALIB_WEDGE_BENCHMARK}, "
             f"form: {ms.CALIB_WEDGE_FORM})" if ms.CALIB_PRICE_BASIS == "mix_adjusted" else ""))

    global ELAS, PRICE_WEDGE, PRICE_WEDGE_CALIB_YEAR, PRICE_WEDGE_COST
    _profiles = ms.ELASTICITY_PROFILES_BY_GOOD[args.good]
    if args.elasticity_profile not in _profiles:
        raise ValueError(
            f"--elasticity-profile {args.elasticity_profile} is not defined for "
            f"good='{args.good}'. Available: {sorted(_profiles)}."
        )
    ELAS = copy.deepcopy(_profiles[args.elasticity_profile])
    print(f"Using elasticity profile '{args.elasticity_profile}' for good='{args.good}': {ELAS}")

    run_green_grey, run_green_grey_scrap = _parse_run_model(args.run_model)
    # The (2-tech) green-grey and (3-tech) green-grey-scrap bundles share the same
    # _run_green_grey_bundle()/_save_bundle_outputs() machinery below, distinguished only
    # by this folder name and the include_scrap flag, so each accumulates in its own
    # outputs/output_no_cet/future/<bundle_name>/ folder.
    green_grey_bundle_name = "green_grey_scrap" if run_green_grey_scrap else "green_grey"
    run_model_stage, run_viz_stage = _parse_run_stage(args)

    projection_years = [int(year.strip()) for year in str(args.projection_years).split(",") if year.strip()]
    if not projection_years:
        raise ValueError("--projection-years must contain at least one year")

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

    # Sanity check: the cached parameters are (alpha, theta_ces, base_levels).
    if not isinstance(params_base_yr, (list, tuple)) or len(params_base_yr) != LEVELS_IDX + 1:
        raise RuntimeError(
            f"Unexpected calibration parameters in {cache_path}: expected a (alpha, theta_ces, "
            "base_levels) tuple. Re-run run_history_validation.py to rebuild the cache."
        )
    base_levels_base_yr = params_base_yr[LEVELS_IDX]
    regions             = cache[ms.CACHE_KEY_REGIONS]
    print(f"Model regions ({len(regions)}): {sorted(regions)}")

    # --- Load drivers ---
    needs_scrap = run_green_grey_scrap
    if args.grey_supply_source is None and ms.good_has_supply_curves(args.good):
        # An explicit --grey-supply-source always wins.
        args.grey_supply_source = ms.GREY_SUPPLY_SOURCE_DEFAULT
        print(f"--grey-supply-source not given; defaulting to '{args.grey_supply_source}'.")
    # For a good with no fitted supply cost curves (supply is isoelastic from the
    # calibrated base point) the flag deliberately stays None: load_raw_future_inputs
    # returns before opening any curve file
    raw_inputs = load_raw_future_inputs(
        grey_supply_source=args.grey_supply_source, region_set=args.region_set, include_scrap=needs_scrap,
        good=args.good,
        grey_total_curve=ms.grey_total_curve_active(args.green_grey_share_mode, args.grey_supply_source, run_green_grey),
    )
    # --- Calibration price basis: recalibrate the calibration year ---
    if ms.CALIB_PRICE_BASIS != "unit_value":
        if not str(args.calib_year).isdigit():
            raise ValueError(f"--calib-price-basis {ms.CALIB_PRICE_BASIS} needs a specific --calib-year "
                             f"(e.g. 2022), not '{args.calib_year}'.")
        calib_year_int = int(args.calib_year)
        recal = calib_prices.recalibrate(
            ms.CALIB_PRICE_BASIS, calib_year=calib_year_int, region_set=args.region_set,
            regions=regions, elasticities=ELAS,
            grey_fits=raw_inputs.grey_exp_curve_fits,
        )
        params_base_yr = recal.params
        base_levels_base_yr = params_base_yr[LEVELS_IDX]
        if ms.CALIB_PRICE_BASIS == "mix_adjusted":
            PRICE_WEDGE = recal.wedge
            PRICE_WEDGE_CALIB_YEAR = calib_year_int
            PRICE_WEDGE_COST = recal.cost
        diag_dir = output_dir / "calib_prices"
        os.makedirs(diag_dir, exist_ok=True)
        # Tag non-default grey supply sources: the costs c_i (and so Gamma_i) depend on them, and
        # without the tag a --grey-supply-source sweep overwrites the baseline diagnostics.
        gs_tag = "" if args.grey_supply_source == ms.GREY_SUPPLY_SOURCE_DEFAULT else f"_gs-{args.grey_supply_source}"
        avg_tag = "_gavg" if ms.CALIB_WEDGE_AVG and ms.CALIB_PRICE_BASIS == "mix_adjusted" else ""
        if ms.CALIB_PRICE_BASIS == "mix_adjusted" and ms.CALIB_WEDGE_LAMBDA != 1.0:
            avg_tag += f"_l{round(ms.CALIB_WEDGE_LAMBDA * 100):03d}"
        if ms.CALIB_PRICE_BASIS == "mix_adjusted" and ms.CALIB_WEDGE_BENCHMARK == "median":
            avg_tag += "_gmed"
        if ms.CALIB_PRICE_BASIS == "mix_adjusted" and ms.CALIB_WEDGE_FORM == "add":
            avg_tag += "_add"
        diag_path = diag_dir / f"calib_prices_{ms.CALIB_PRICE_BASIS}_{args.region_set}_cal-{calib_year_int}{gs_tag}{avg_tag}.csv"
        recal.diagnostics.to_csv(diag_path)
        print(f"\nRecalibrated {calib_year_int} at '{ms.CALIB_PRICE_BASIS}' prices (diagnostics: {diag_path}):")
        print(recal.diagnostics.round(3).to_string())

    scenario_drivers = build_future_scenario_drivers(raw_inputs, regions, selected_scenarios)
    proj_yrs = projection_years
    print(f"\nProjection years: {proj_yrs[0]}–{proj_yrs[-1]} ({len(proj_yrs)} steps)")

    green_grey_scenarios_dfs = {}
    green_grey_active_scenario = None
    green_grey_active_dfs = None
    sensitivity_results = {}
    if run_model_stage:
        green_grey_scenarios_dfs = _run_green_grey_bundle(
            scenario_drivers=scenario_drivers,
            proj_yrs=proj_yrs,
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


    if run_viz_stage and not run_model_stage:
        if not green_grey_scenarios_dfs:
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

    if _SOLVE_FAILURES:
        print(f"\n[ERROR] {len(_SOLVE_FAILURES)} solve(s) failed; no bundle cache was written after the first failure:")
        for failure in _SOLVE_FAILURES:
            print(f"  - {failure}")
        sys.exit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
