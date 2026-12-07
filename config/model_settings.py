"""Central model settings by calibration/validation/future scripts.

Edit this file when you want to update common years, elasticities, or
standard input/output locations in one place.
"""

from __future__ import annotations

from pathlib import Path

from config import definitions as defs

# =============================================================
# Years
# =============================================================
# History calibration: full data range
CALIB_YEAR_MIN = 1995
CALIB_YEAR_MAX = 2024

# Validation: base year and window
# NOTE: VALID_BASE_YEAR anchors the run_history_calibration.py / run_history_validation.py
# range (1995-2024) and is what --calib-year base resolves to in run_future_scenarios.py.
# It is NOT the recommended calibration year for future-projection analysis -- see
# FUTURE_BASE_CALIB_YEAR below for that.
VALID_BASE_YEAR = 2015
VALID_YEAR_MIN  = 2015
VALID_YEAR_MAX  = 2024

AVG_WIN = 3

# Default --calib-year for run_future_scenarios.py future-projection runs, and the
# single source of truth for the reference/central calib-year used by every analysis
# script (run/analyze_policy_sensitivity.py, run/visualize_calib_year_trade_sweep.py,
# src/viz_resource_shuffling.py). 2022 is the most recent year where all input datasets
# (production, trade flows, transport and trade costs) are complete, so it is the
# recommended calibration year for analysis -- distinct from VALID_BASE_YEAR (2015),
# which is the validation-range anchor above.
FUTURE_BASE_CALIB_YEAR = 2022

# =============================================================
# Model settings
# =============================================================
TRADE_CATEGORY = "HS72_core"           # HS code classification for trade data
PROD_CATEGORY = "crude"                # steel production category
ACTIVE_SCENARIO = "baseline"           # active scenario label
TARGET_SCENARIO = "Baseline"           # target scenario label
PROJ_YEARS = list(range(2025, 2071, 5))  # projection years: 2025, 2030, ..., 2070

# Runtime switches used by future projection script
MODEL_VARIANT_DEFAULT = "no_cet"  # Choose "cet" (with CET module) or "no_cet" (without CET module).
REPLOT_ONLY = False               # If True, skip model runs and only regenerate figures from existing outputs.
GENERATE_FIGURES = True           # If False, skip figure generation (useful for debugging or if you only want raw outputs).

# Export subsidy configuration
EXPORT_SUBSIDY_ENABLED = False  # If True, apply export subsidy for fossil steel from carbon-pricing regions
EXPORT_SUBSIDY_PCT = 1.0        # Percentage of carbon price to use as export subsidy (1.0 = 100%)

# CBAM basis (--cbam-basis; drivers["cbam_basis"], see src/policy.py cbam_basis_from_drivers):
#   - "tech": each technology pays its own emission factor (fossil/scrap, RES exempt).
#   - "import_mix": every tonne i -> j pays the average EF of i's shipments to j.
#   - "production_mix": every tonne from i pays the average EF of i's production.
# The export rebate follows the same basis. Only the green/grey (multi-tech) model uses it.
CBAM_BASES = ("tech", "import_mix", "production_mix")
CBAM_BASIS_DEFAULT = "tech"
# Process-wide active basis, set from --cbam-basis by the run/viz CLIs (same pattern as
# CO2_INT_SOURCE), so the solve drivers and cache-key builders pick it up.
CBAM_BASIS = CBAM_BASIS_DEFAULT
# Cache-key tag per non-default basis (default adds nothing, so existing keys are unchanged).
CBAM_BASIS_KEY_TAG = {"import_mix": "_cbam-imp", "production_mix": "_cbam-prod"}
# Figure-title wording per basis (see cbam_basis_title).
CBAM_BASIS_TITLES = {
    "tech": "CBAM on CO2 intensity by technology",
    "import_mix": "CBAM on average CO2 intensity of imports (per exporter)",
    "production_mix": "CBAM on average CO2 intensity of the exporter's production",
}


# Import-average share w of a "tech"-basis CBAM blend (--cbam-import-weight; drivers
# ["cbam_import_weight"], see src/policy.py cbam_import_weight_from_drivers): every tonne of
# tech e shipped i -> j pays gap * [(1 - w) * ef_e,i + w * ef_imp,ij], rebate blended alike.
CBAM_IMPORT_WEIGHT_DEFAULT = 0.0
CBAM_IMPORT_WEIGHT = CBAM_IMPORT_WEIGHT_DEFAULT   # set from --cbam-import-weight (CBAM_BASIS pattern)
# The export rebate's own import-average weight (--cbam-rebate-import-weight; drivers
# ["cbam_rebate_import_weight"]). None (default) = the same as CBAM_IMPORT_WEIGHT.
CBAM_REBATE_IMPORT_WEIGHT = None
# Which average the two weights blend the per-tech CBAM/rebate with (--cbam-blend-basis;
# drivers["cbam_blend_basis"]): "import_mix" (default, per-exporter shipment mix) or
# "production_mix" (exporter's production mix).
CBAM_BLEND_BASES = ("import_mix", "production_mix")
CBAM_BLEND_BASIS_DEFAULT = "import_mix"
CBAM_BLEND_BASIS = CBAM_BLEND_BASIS_DEFAULT
_BLEND_KEY = {"import_mix": "imp", "production_mix": "prod"}
_BLEND_TEXT = {"import_mix": "average of imports (per exporter)", "production_mix": "average of the exporter's production"}


def _resolved_weights(import_weight=None, rebate_weight=None, *, use_globals=True):
    w = (CBAM_IMPORT_WEIGHT if use_globals else 0.0) if import_weight is None else float(import_weight)
    if rebate_weight is None and use_globals:
        rebate_weight = CBAM_REBATE_IMPORT_WEIGHT
    w_r = w if rebate_weight is None else float(rebate_weight)
    return w, w_r


def cbam_key_tag(basis=None, import_weight=None, rebate_weight=None, blend_basis=None) -> str:
    """Cache-key tag of a CBAM setting: "" for the plain "tech" basis, "_cbam-imp"/"_cbam-prod"
    for the averaged bases, "_cbam-impw<pct>" for a tech/import-average blend (w > 0), and
    "_cbam-impw<pct>-rbw<pct>" when the export rebate's weight differs from the CBAM's;
    "prodw" instead of "impw" when blending with the production average.
    Defaults to the process-wide CBAM_BASIS / CBAM_IMPORT_WEIGHT / CBAM_REBATE_IMPORT_WEIGHT /
    CBAM_BLEND_BASIS."""
    basis = basis or CBAM_BASIS
    w, w_r = _resolved_weights(import_weight, rebate_weight)
    b = _BLEND_KEY[blend_basis or CBAM_BLEND_BASIS]
    if basis == "tech" and w_r != w:
        return f"_cbam-{b}w{round(w * 100):d}-rbw{round(w_r * 100):d}"
    if basis == "tech" and w > 0:
        return f"_cbam-{b}w{round(w * 100):d}"
    return CBAM_BASIS_KEY_TAG.get(basis, "")


def cbam_basis_title(basis_or_meta=None, import_weight=None, rebate_weight=None, blend_basis=None) -> str:
    """Figure-title label of a CBAM setting. Accepts the basis string (plus the weights) or a
    cache's "meta" dict; caches written before the basis was recorded (no "cbam_basis" in
    meta) are "tech" runs, before the weights were recorded unblended ones, and before the
    blend basis was recorded import-average blends."""
    if isinstance(basis_or_meta, dict):
        basis = basis_or_meta.get("cbam_basis")
        import_weight = basis_or_meta.get("cbam_import_weight", import_weight)
        rebate_weight = basis_or_meta.get("cbam_rebate_import_weight", rebate_weight)
        blend_basis = basis_or_meta.get("cbam_blend_basis", blend_basis)
    else:
        basis = basis_or_meta
    basis = basis or CBAM_BASIS_DEFAULT
    blend_text = _BLEND_TEXT[blend_basis or CBAM_BLEND_BASIS_DEFAULT]
    w, w_r = _resolved_weights(import_weight or 0.0, rebate_weight, use_globals=False)
    if basis == "tech" and (w > 0 or w_r > 0):
        def mix(x):
            pct = round(x * 100)
            return f"{100 - pct}% by technology, {pct}% {blend_text}"
        if w_r == w:
            return f"CBAM on CO2 intensity: {mix(w)}"
        return f"CBAM on CO2 intensity: {mix(w)}; export rebate: {mix(w_r)}"
    return CBAM_BASIS_TITLES.get(basis, f"CBAM basis: {basis}")

# Calibration price basis for future runs (--calib-price-basis; src/calib_prices.py; the R3
# fix experiment in docs/model_review_and_fix_plan.md §3.1). Which base-year price per region
# alpha/theta/PM0 are calibrated at:
#   - "unit_value": observed export unit value of TRADE_CATEGORY (validation-cache params; the
#     default before the R3 fix).
#   - "mix_adjusted_uv": world average unit value x the region's product-mix-adjusted relative
#     price (A_3h price_idx_hs6, geometric mean over PRICE_REF_YEARS). Only the reference price
#     changes; projections still run on the cost curves.
#   - "mix_adjusted": the same relative prices put on the cost-curve level -- a per-region wedge
#     Gamma_i = (r_i / c_i) / G (production-weighted mean 1) multiplies every technology's supply
#     curve in projection, and P0_i = Gamma_i * c_i. Default.
#   - "cost": the grey Steel-IQ "combined" curve at observed calibration-year output, c_i.
# Every basis other than "unit_value" recalibrates at FUTURE run time from the calibration year's
# data and rescales the ad-valorem trade costs so their base-year EUR/t is unchanged.
# Cache-key tags stay per basis (not per default): "unit_value" is untagged, so caches written
# before "mix_adjusted" became the default keep their meaning.
CALIB_PRICE_BASES = ("unit_value", "mix_adjusted_uv", "mix_adjusted", "cost")
CALIB_PRICE_BASIS_DEFAULT = "mix_adjusted"   # Option 2 of the R3 fix
CALIB_PRICE_BASIS = CALIB_PRICE_BASIS_DEFAULT   # set from --calib-price-basis (CBAM_BASIS pattern)
CALIB_PRICE_BASIS_KEY_TAG = {"mix_adjusted_uv": "_pb-mixuv", "mix_adjusted": "_pb-mixw", "cost": "_pb-cost"}
# Years whose A_3h relative prices are averaged (geometric mean); the calibration year itself
# is set by --calib-year.
PRICE_REF_YEARS = (2019, 2020, 2021, 2022, 2023)
# Path of the "mix_adjusted" wedge over projection years (--price-wedge-path):
#   "constant" -- Gamma_i held at its calibration value;
#   "linear_to_<YYYY>" -- Gamma_i -> 1 linearly from the calibration year to YYYY, 1 afterwards.
PRICE_WEDGE_PATH_DEFAULT = "constant"
PRICE_WEDGE_PATH = PRICE_WEDGE_PATH_DEFAULT


# "mix_adjusted" only (--wedge-avg): Gamma_i (and so G) as the geometric mean over PRICE_REF_YEARS
# of the yearly wedges, each with that year's production (c_i at q_y, G_y weighted by q_y) and the
# same r_i; P0_i = Gamma_i * c_i(q_calib_year). False: Gamma_i from the calibration year alone.
CALIB_WEDGE_AVG = False
# lambda dial (--wedge-lambda): P0_i = Gamma_i**lambda * c_i and curves x Gamma_i**lambda;
# 1 = Option 2 (mix_adjusted), 0 = Option 3 (cost prices, wedge left in alpha). mix_adjusted only.
CALIB_WEDGE_LAMBDA = 1.0


def calib_price_key_tag(basis: str | None = None, wedge_path: str | None = None,
                        wedge_avg: bool | None = None, wedge_lambda: float | None = None) -> str:
    """Cache-key tag for the calibration price basis (and wedge path); "" for "unit_value"."""
    basis = basis or CALIB_PRICE_BASIS
    tag = CALIB_PRICE_BASIS_KEY_TAG.get(basis, "")
    wedge_path = wedge_path or PRICE_WEDGE_PATH
    wedge_avg = CALIB_WEDGE_AVG if wedge_avg is None else wedge_avg
    wedge_lambda = CALIB_WEDGE_LAMBDA if wedge_lambda is None else wedge_lambda
    if basis == "mix_adjusted" and wedge_avg:
        tag += "-gavg"
    if basis == "mix_adjusted" and abs(wedge_lambda - 1.0) > 1e-12:
        tag += f"-l{round(wedge_lambda * 100):03d}"
    if basis == "mix_adjusted" and wedge_path != PRICE_WEDGE_PATH_DEFAULT:
        tag += "-" + wedge_path.replace("linear_to_", "lin")
    return tag

# Global scrap availability cap on scrap-EAF output (--scrap-cap / --no-scrap-cap in
# run_future_scenarios.py; drivers["scrap_cap_Mt"], eq_scrap_cap in src/core_equation.py).
# Applied only when scrap is an active technology (green-grey-scrap). The cap per year is
# the world sum of A_6d's value_mt + excess_scrap_mt (all REMIND-MFA scrap: BOF + EAF use +
# excess) divided by SCRAP_PER_T_EAF; see docs/model_review_and_fix_plan.md section 3.3a.
SCRAP_CAP = True
SCRAP_PER_T_EAF = 1.1          # t scrap per t scrap-EAF crude steel
SCRAP_CAP_KEY_TAG = "_scap"    # cache-key tag, only when the cap is applied

# HBI market (--hbi-market in run_future_scenarios.py; drivers["hbi_market"] in
# src/core_equation.py, inputs from src/hbi_market.py). Green steel is then made from HBI
# bought on its own Armington market (domestic HBI vs imported HBI) plus a flat EAF
# conversion cost, instead of following the integrated TRACE "combined" curve. TRACE's
# combined curve is exactly its "hbi" curve plus the "steel" (EAF) cost on the same
# quantity axis, so the HBI curve is the one scarce resource shared by integrated green
# steel and HBI exports. Multi-tech (green-grey / green-grey-scrap) future runs only.
HBI_MARKET = False
HBI_MARKET_KEY_TAG = "_hbi"      # cache-key tag, only when the HBI market is on
HBI_PER_T_STEEL = 1.0            # t HBI per t green steel; 1:1 as in TRACE's curves
HBI_TRADE_CATEGORY = "driron"    # A_3f category for HBI freight and tariff rates (HS 720310/720390)
HBI_TRADE_COST_AVG_WINDOW = 3    # years averaged for --calib-year average[-Y], as for steel
# Surcharge per t of imported HBI used in green steel, EUR/t, on top of freight and tariff
# (--hbi-import-surcharge). Added to the delivered price, so it enters both the choice between
# own and imported HBI and green steel's HBI cost. Not scaled by the calibration price wedge.
HBI_IMPORT_SURCHARGE = 11.0
HBI_IMPORT_SURCHARGE_DEFAULT = 11.0
# HBI Armington elasticities (--hbi-sigma-dom / --hbi-sigma-imp): domestic vs imported HBI,
# and between HBI import origins. None = the steel values of the elasticity profile
# (sigma_dom / sigma_imp). Set values are tagged in the cache key ("-sd<v>", "-si<v>").
HBI_SIGMA_DOM: float | None = None
HBI_SIGMA_IMP: float | None = None
# HBI import shares by origin (--hbi-alpha): "equal" (1/(n-1), default) or "steel" (the
# calibrated steel alpha of the run, so HBI trade follows base-year steel trade). Tag "-asteel".
HBI_ALPHA_MODES = ("equal", "steel")
HBI_ALPHA_MODE = "equal"


def hbi_market_key_tag(
    enabled: bool | None = None,
    surcharge: float | None = None,
    sigma_dom: float | None = None,
    sigma_imp: float | None = None,
    alpha_mode: str | None = None,
) -> str:
    """Cache-key tag of an HBI-market run: "_hbi", plus "-s<EUR/t>" for a non-default surcharge
    and "-sd<v>" / "-si<v>" for HBI elasticities set apart from steel's. Arguments default to
    the process-wide HBI_* settings (run_future_scenarios.py); the club passes its own."""
    if not (HBI_MARKET if enabled is None else enabled):
        return ""
    surcharge = HBI_IMPORT_SURCHARGE if surcharge is None else float(surcharge)
    sigma_dom = HBI_SIGMA_DOM if sigma_dom is None else sigma_dom
    sigma_imp = HBI_SIGMA_IMP if sigma_imp is None else sigma_imp
    tag = HBI_MARKET_KEY_TAG
    if abs(surcharge - HBI_IMPORT_SURCHARGE_DEFAULT) > 1e-12:
        tag += f"-s{surcharge:g}"
    if sigma_dom is not None:
        tag += f"-sd{float(sigma_dom):g}"
    if sigma_imp is not None:
        tag += f"-si{float(sigma_imp):g}"
    mode = HBI_ALPHA_MODE if alpha_mode is None else alpha_mode
    if mode == "steel":
        tag += "-asteel"
    return tag


def scrap_cap_by_year(region_set: str | None = None, per_t: float | None = None) -> dict[int, float]:
    """Global scrap cap {year: Mt of scrap-EAF steel} from A_6d (see SCRAP_CAP above)."""
    import pandas as pd

    df = pd.read_parquet(model_input_path(region_set_file("SCRAP", region_set)))
    total = (df["value_mt"] + df["excess_scrap_mt"]).groupby(df["Time"]).sum()
    per_t = SCRAP_PER_T_EAF if per_t is None else per_t
    return {int(t): float(v) / per_t for t, v in total.items()}


# Carbon-policy coalition (--coalition; drivers["coalition"], see src/policy.py
# _resolve_carbon_prices): regions that adopt COALITION_ANCHOR's CO2 price and with it its
# whole policy regime -- domestic carbon cost, CBAM on imports, export rebate -- with no
# CBAM/rebate among members (zero price gap). Empty = only the anchor is priced.
COALITION_ANCHOR = "EUR"
# Process-wide active coalition (sorted tuple) and its cache-key tag, set by
# run_future_scenarios.py from --coalition (same pattern as CBAM_BASIS).
COALITION: tuple[str, ...] = ()
COALITION_KEY_TAG = ""
# Above this many members the cache-key tag becomes "_coal<n>-<hash>" (MAX_PATH).
COALITION_KEY_MAX_LISTED = 6


def coalition_key_tag(coalition, regions) -> str:
    """Cache-key tag for a coalition: "_coal-CA-JP-NE" (each member's first two letters,
    sorted), "" when empty. A member whose two-letter prefix is shared with another model
    region (ATLAS: CAM/CAN, SAF/SAM) keeps its full code, so the tag stays unambiguous.
    Coalitions larger than COALITION_KEY_MAX_LISTED become "_coal<n>-<6-char hash>"."""
    import hashlib

    members = sorted(coalition)
    if not members:
        return ""
    if len(members) > COALITION_KEY_MAX_LISTED:
        digest = hashlib.sha1("-".join(members).encode()).hexdigest()[:6]
        return f"_coal{len(members)}-{digest}"
    prefixes = [str(r)[:2] for r in regions]
    short = [m[:2] if prefixes.count(m[:2]) == 1 else m for m in members]
    return "_coal-" + "-".join(short)

# ===== Per-Technology (Green vs Grey Steel) Configuration =====
# Controls how per-technology trade flows are modeled and aggregated.
#
# VALIDATION_GREEN_GREY_NEST: How to handle green/grey split in validation runs.
#   - "none": Single-technology aggregate model (legacy); no per-tech split.
#   - Other values (if implemented): Alternative per-tech structures.
#
# FUTURE_GREEN_GREY_NEST: How to handle green/grey split in future projections.
#   - "ces": Multi-technology CES nest with per-technology supply/demand elasticities.
#           Creates separate bilateral flows q_ij_e[e,i,j] for each technology (RES, fossil).
#   - "none" or "perfect_substitutes": Alternative modes (if VALIDATION_GREEN_GREY_NEST is used).
#
# GREEN_GREY_RES_SHARE: Default RES (green) share used as fallback when per-region RES
#   share is not available (e.g., for regions not in REMIND data). Typical value: 0.5 (50%).
#
# GREEN_GREY_SHARE_MODE: Controls whether to use an equal split or data-driven A_5b shares.
#   - "equal": Split demand equally among whichever technologies are active for this solve
#     (0.5/0.5 for fossil+RES; 1/3 each for fossil+RES+scrap) -- default, no favoritism.
#   - "shares": Use A_5b's DRI_Share/BF_BOF_Share/SCRAP_Share, matched by scenario/year/region
#     (see config.model_settings.REGION_SET_FILES["HBI_SHARE"]). With only fossil+RES active,
#     fossil's share is 1 - DRI_Share (i.e. BF_BOF_Share + SCRAP_Share combined) rather than
#     BF_BOF_Share alone -- scrap's demand stays folded into fossil's when scrap isn't modeled
#     as its own technology, matching the supply-side "combined" curve (see GREY_SUPPLY_SOURCES
#     below). With fossil+RES+scrap active, each of the three A_5b columns is used directly.
#
# FUTURE_RES_FALLBACK_REGIONS: Regions that may lack explicit RES share data and will
#   use GREEN_GREY_RES_SHARE as a fallback. Example: ["NEU"] (Non-Annex-I countries).
VALIDATION_GREEN_GREY_NEST = "none"
FUTURE_GREEN_GREY_NEST = "ces"
GREEN_GREY_RES_SHARE = 0.5
GREEN_GREY_SHARE_MODE = "equal"  # "equal" or "shares"
FUTURE_RES_FALLBACK_REGIONS = ["NEU"]

# Canonical technology ordering, shared by core_equation.py's CES nest (which builds its
# `e` Set from whichever keys are present in drivers["supply_curves_by_tech"], in this
# order) and by reporting/viz modules that enumerate technologies (e.g. report_tables.py's
# TECH_ORDER). "scrap" is optional -- most call sites filter this down to whichever techs
# are actually active rather than assuming all three are always present.
TECH_ORDER_DEFAULT = ["fossil", "RES", "scrap"]

# Trade-cost construction for historical calibration:
# True  -> include ad-valorem tariff and freight in bilateral trade costs (tc0)
# False -> use freight only
INCLUDE_TARIFFS_IN_TC = True

# =============================================================
# Elasticities
# =============================================================
# Dictionary of substitution and supply elasticities used in model formulations.
#
# Key elasticities:
#   - sigma_dom: Substitution elasticity between domestic (supply) and imports.
#                Typical range: 2.0–4.0. Higher → more import sensitivity.
#   - sigma_imp: Substitution elasticity between import sources (origin countries).
#                Typical range: 3.0–8.0. Higher → more competition among exporters.
#   - sigma_exp: Supply elasticity for exports. Typical range: 1.0–3.0.
#   - eta_s: Supply-shift elasticity (response to price changes). Typical range: 0.4–2.0.
#   - eps_d: Demand-shift elasticity. Typical range: 0.0–0.3.
#
#   - sigma_tech: Substitution elasticity between technologies (RES vs fossil),
#                 shared by both the domestic and import demand nests (they are
#                 not modeled with independent elasticities).
DEFAULT_ELAS = {
    "sigma_dom": 6.0,
    "sigma_imp": 8.0,         # Changed from 4.0 to 3.3 as requested
    "sigma_exp": 2.0,
    "eta_s": 1.2,
    "eps_d": 0.1,
    "sigma_tech": 8.0,        # shared by dom + imp nests
}

# Plastics (primary_plastics composite good) elasticities.
# Sources:
#   - sigma_dom/sigma_imp: GTAP chemicals/rubber/plastics sector (domestic-vs-import 3.3,
#     among import origins 6.6). The USITC PET resin staff estimate of domestic-vs-import
#     substitution (4 to 7; USITC pub 5298, p. II-31f) supports the upper sigma_dom
#     sensitivity (5.5) in ELASTICITY_PROFILES_PLASTICS.
#   - eta_s: USITC PET resin domestic supply elasticity range 1 to 3 (pub 5298, p. II-31);
#     the midpoint 2.0 is used for the multi-year model step -- short-run polymer supply is
#     capacity-constrained (elasticity < ~1) while long-run regional cost curves are
#     near-flat (> ~3). No supply cost curves exist for plastics, so supply is isoelastic:
#     every (tech, region) gets a supply_curves.ElasticitySupplyCurve anchored at the
#     region's calibrated base-year (PD0, QSC0) point.
#   - eps_d: USITC PET resin demand elasticity -0.25 to -0.75 (inelastic); the steel
#     default 0.1 is consistent and kept.
#   - sigma_tech: unused -- plastics runs are single-tech (no green/grey nest, which
#     would require per-tech exp supply curves).
DEFAULT_ELAS_PLASTICS = {
    "sigma_dom": 3.3,
    "sigma_imp": 6.6,
    "sigma_exp": 2.0,
    "eta_s": 2.0,
    "eps_d": 0.1,
    "sigma_tech": 8.0,        # unused in single-tech plastics runs; kept for dict-shape parity
}


# Use separate dicts so future/validation can diverge later if needed.
ELAS_VALIDATION = DEFAULT_ELAS.copy()
ELAS_FUTURE = DEFAULT_ELAS.copy()


# =============================================================
# Numerical conventions
# =============================================================
# Q_SCALE: divisor applied to raw production/consumption quantities (tonnes, ~1e7-1e9)
# before they enter the solver, so PATH sees values of order 1-1000 rather than 1e6-1e9.
# Centralized here (was duplicated as a literal 3x inside core_equation.py) as the single
# source of truth -- passed explicitly into supply-curve equation builders rather than
# imported inside src/supply_curves.py, to keep that module GAMSPy/config-decoupled.
#
# IMPORTANT: this is not just a numerical-conditioning knob. Because Q_SCALE == 1e6
# exactly, the solver's internal (Q_SCALE-divided) quantity variables end up directly in
# Mt -- and every supply-curve fit parameter loaded from the data-pipeline repo's
# parquet files (exp_rate, power_a, loglin_b, etc.) is calibrated against quantities
# expressed in Mt. Changing this value would silently break that unit identity for every
# fitted curve unless the fit parameters were also re-derived in the new unit -- treat it
# as a fixed model convention, not a tunable.
Q_SCALE = 1e6

# Elasticities that enter src/parameters.py::calibrate_model_params. The calibrated shares
# (alpha, PM0, theta_ces, PDC0, theta_cet) are backed out from base-year data *conditional
# on these*, so a profile that changes any of them needs its own calibration to keep the
# benchmark intact: run `python run/run_history_validation.py --elasticity-profile <name>`
# before `run_future_scenarios.py --elasticity-profile <name>` (see validation_subdir()).
# sigma_tech, eta_s and eps_d do not enter calibration, so their profiles reuse the default one.
CALIBRATION_ELASTICITY_KEYS = ("sigma_imp", "sigma_dom", "sigma_exp")

# Named elasticity profiles selectable via --elasticity-profile in run_future_scenarios.py.
# "default" always resolves to DEFAULT_ELAS. The non-default profiles below mirror the
# SENSITIVITY_VALUES spread so calib-year/elasticity sensitivity comparisons (see
# run/analyze_policy_sensitivity.py) test values already validated elsewhere in the codebase.
ELASTICITY_PROFILES: dict[str, dict[str, float]] = {
    "default": DEFAULT_ELAS,
    "sigma_imp_4": {**DEFAULT_ELAS, "sigma_imp": 4.0},
    "sigma_imp_6": {**DEFAULT_ELAS, "sigma_imp": 6.0},
    "sigma_imp_8": {**DEFAULT_ELAS, "sigma_imp": 8.0},
    "sigma_imp_10": {**DEFAULT_ELAS, "sigma_imp": 10.0},
    "sigma_dom_2.5": {**DEFAULT_ELAS, "sigma_dom": 2.5},
    "sigma_dom_3.8": {**DEFAULT_ELAS, "sigma_dom": 3.8},
    "sigma_dom_4.5": {**DEFAULT_ELAS, "sigma_dom": 4.5},
    "sigma_dom_6.0": {**DEFAULT_ELAS, "sigma_dom": 6.0},
    "sigma_tech_4": {**DEFAULT_ELAS, "sigma_tech": 4.0},
    "sigma_tech_8": {**DEFAULT_ELAS, "sigma_tech": 8.0},
    "sigma_tech_10": {**DEFAULT_ELAS, "sigma_tech": 10.0},
    "sigma_tech_6": {**DEFAULT_ELAS, "sigma_tech": 6.0},
    # "eps_d_0.0": {**DEFAULT_ELAS, "eps_d": 0.0},
    # "eps_d_0.3": {**DEFAULT_ELAS, "eps_d": 0.3},
}

# Cross-factor profiles: sigma_dom, sigma_imp and sigma_tech moved together relative to DEFAULT_ELAS
# (the entries above vary one at a time). Low / mid / high substitutability across the
# SENSITIVITY_VALUES ranges; all_high keeps sigma_dom at its default because the tested range
# tops out there (6.0). Registered in ELASTICITY_PROFILES so every --elasticity-profile flag accepts
# them, but kept out of the one-at-a-time sweeps (viz_sweep_common.default_elasticity_profile_sweep /
# single_factor_elasticity_profiles) -- pass them explicitly, e.g. --compare-elasticity-profiles all_low,all_high.
CROSS_ELASTICITY_PROFILES: dict[str, dict[str, float]] = {
    "all_low": {**DEFAULT_ELAS, "sigma_dom": 2.5, "sigma_imp": 4.0, "sigma_tech": 4.0},
    "all_mid": {**DEFAULT_ELAS, "sigma_dom": 4.5, "sigma_imp": 6.0, "sigma_tech": 6.0},
    "all_high": {**DEFAULT_ELAS, "sigma_dom": 6.0, "sigma_imp": 10.0, "sigma_tech": 10.0},
}
ELASTICITY_PROFILES.update(CROSS_ELASTICITY_PROFILES)

# Plastics elasticity profiles. The eta_s spread (0.5 / 1.0 / 1.5 / 3.0 around the 2.0
# default) brackets the USITC PET resin supply-elasticity range (1-3) plus a short-run
# capacity-constrained stress case (0.5); sigma_dom_5.5 is the midpoint of the USITC
# domestic-vs-import substitution range (4-7).
ELASTICITY_PROFILES_PLASTICS: dict[str, dict[str, float]] = {
    "default": DEFAULT_ELAS_PLASTICS,
    "eta_s_0.5": {**DEFAULT_ELAS_PLASTICS, "eta_s": 0.5},
    "eta_s_1.0": {**DEFAULT_ELAS_PLASTICS, "eta_s": 1.0},
    "eta_s_1.5": {**DEFAULT_ELAS_PLASTICS, "eta_s": 1.5},
    "eta_s_3.0": {**DEFAULT_ELAS_PLASTICS, "eta_s": 3.0},
    "sigma_dom_5.5": {**DEFAULT_ELAS_PLASTICS, "sigma_dom": 5.5},
}

ELASTICITY_PROFILES_BY_GOOD: dict[str, dict[str, dict[str, float]]] = {
    "steel": ELASTICITY_PROFILES,
    "plastics": ELASTICITY_PROFILES_PLASTICS,
}

# =============================================================
# Traded good (steel vs plastics)
# =============================================================
# Which good the model runs on. "steel" is the historical default; "plastics" runs the
# same Armington core on the primary_plastics composite good (UNEP NGP primary codes:
# polymers in primary forms excl. 3913, plus synthetic rubber), with:
#   - trade flows/prices from the same A_3f input (category='primary_plastics'),
#   - production from A_4c (remind-mfa output, REMIND-H12 resolution only),
#   - fabrication demand from A_6c (remind-mfa output),
#   - isoelastic supply: no fitted supply cost curves exist for plastics, so every
#     (tech, region) gets an ElasticitySupplyCurve anchored at its calibrated base-year
#     (PD0, QSC0) point (see projection.build_plastics_supply_curve_drivers), and
#   - no technology differentiation: future runs keep the full-featured green/grey CES
#     nest but collapse it to one technology everywhere via drivers["tech_share_override"]
#     (--green-grey-share-mode single-fossil), rather than the legacy aggregate model.
# Selectable via --good on the run scripts; this is only the default.
GOOD = "steel"
GOODS = ["steel", "plastics"]

GOOD_SETTINGS: dict[str, dict] = {
    "steel": {
        "TRADE_CATEGORY": TRADE_CATEGORY,
        "PROD_CATEGORY": PROD_CATEGORY,
        "ELAS": DEFAULT_ELAS,
        "REGION_SETS": ["REMIND", "ATLAS"],
        "HAS_SUPPLY_CURVES": True,
        "HAS_CARBON_INTENSITIES": True,
        "FUTURE_RUN_MODELS": None,   # None = no restriction
        "FUTURE_SHARE_MODES": None,
        "FUTURE_SCENARIOS": None,    # None = use FUTURE_HBI_SCENARIOS
    },
    "plastics": {
        "TRADE_CATEGORY": "primary_plastics",
        "PROD_CATEGORY": "primary_plastics",
        "ELAS": DEFAULT_ELAS_PLASTICS,
        # remind-mfa production/demand only exist at REMIND-H12 resolution.
        "REGION_SETS": ["REMIND"],
        # No fitted supply cost curves and no REMIND technology shares exist for
        # plastics: supply is isoelastic from the calibrated base point, and the
        # technology split comes from a share override instead of A_5b.
        "HAS_SUPPLY_CURVES": False,
        "HAS_CARBON_INTENSITIES": False,
        # Future-run defaults enforced by run_future_scenarios.py for this good.
        "FUTURE_RUN_MODELS": ["green-grey"],
        "FUTURE_SHARE_MODES": ["single-fossil", "single-RES"],
        "FUTURE_SCENARIOS": ["Baseline"],
    },
}


def good_label(good: str | None = None, title: bool = False) -> str:
    """Display name of the traded good, for figure titles/labels and filenames.

    Defaults to the process-wide GOOD, which the run scripts set from --good (the
    same idiom as REGION_SET) so plotting code can label output without every
    figure function taking a `good` argument.
    """
    name = str(good or GOOD)
    return name.capitalize() if title else name


def good_setting(key: str, good: str | None = None):
    """Resolve a per-good setting (see GOOD_SETTINGS for the available keys)."""
    return GOOD_SETTINGS[good or GOOD][key]


def good_has_supply_curves(good: str | None = None) -> bool:
    """True when fitted supply cost curves exist for this good.

    False (plastics) means supply must be built isoelastically from the calibrated
    base-year point -- see projection.build_plastics_supply_curve_drivers -- and that
    the steel-only supply-curve and technology-share inputs should not be loaded.
    """
    return bool(good_setting("HAS_SUPPLY_CURVES", good))


def good_has_carbon_intensities(good: str | None = None) -> bool:
    """True when per-region CO2 emission intensities exist for this good.

    False (plastics): A_7's Weighted_CO2_intensity is steel-specific (t CO2 per t
    steel), so carbon pricing/CBAM must stay switched off (--co2price none) until
    plastics intensities are added as their own input.
    """
    return bool(good_setting("HAS_CARBON_INTENSITIES", good))


def future_scenarios_for(good: str | None = None) -> list[str]:
    """Scenario names to run in future projections for this good.

    Steel keys its future runs by REMIND carbon-budget scenario (FUTURE_HBI_SCENARIOS),
    which only ever affected the technology split; plastics has no such driver, so it
    runs a single unnamed-policy "Baseline".
    """
    return list(good_setting("FUTURE_SCENARIOS", good) or FUTURE_HBI_SCENARIOS)


def check_future_options_for_good(run_model: str, share_mode: str, co2price_mode: str,
                                  good: str | None = None) -> None:
    """Fail fast on future-run options a good cannot support.

    Keeps the "why" next to the restriction instead of failing deep inside the solver
    with a missing-input error.
    """
    g = good or GOOD
    allowed_models = good_setting("FUTURE_RUN_MODELS", g)
    if allowed_models is not None and run_model not in allowed_models:
        raise ValueError(
            f"--run-model {run_model} is not supported for good='{g}'; allowed: "
            f"{allowed_models}. The single-tech/'both' bundles derive demand from REMIND "
            "technology shares (A_5b) and the green-grey-scrap bundle needs scrap-EAF "
            f"supply curves -- neither exists for {g}. Use the collapsed CES nest "
            "(--run-model green-grey with --green-grey-share-mode single-fossil)."
        )
    allowed_modes = good_setting("FUTURE_SHARE_MODES", g)
    if allowed_modes is not None and share_mode not in allowed_modes:
        raise ValueError(
            f"--green-grey-share-mode {share_mode} is not supported for good='{g}'; "
            f"allowed: {allowed_modes}. '{g}' has no technology differentiation, so the "
            "CES nest must be collapsed to a single technology via a share override; "
            "'equal'/'shares' would split demand across technologies that do not exist "
            f"for {g} (and 'shares' needs A_5b data)."
        )
    if not good_has_carbon_intensities(g) and co2price_mode != "none":
        raise ValueError(
            f"--co2price {co2price_mode} is not supported for good='{g}': the CO2 "
            "intensities in A_7_CBAM_merged.parquet (Weighted_CO2_intensity) are t CO2 "
            f"per t steel and would be wrong for {g}. Run with --co2price none until "
            f"{g} emission intensities are added (they can be passed through "
            "drivers['emission_factor'] -- see src/policy.py)."
        )


def elasticities_for(good: str | None = None) -> dict[str, float]:
    """Default elasticity set for a good (a copy, safe to mutate)."""
    return dict(good_setting("ELAS", good))


def check_region_set_for_good(region_set: str, good: str | None = None) -> None:
    """Fail fast when a good is not available at the requested region resolution."""
    g = good or GOOD
    allowed = good_setting("REGION_SETS", g)
    if region_set not in allowed:
        raise ValueError(
            f"good='{g}' is only available for region set(s) {allowed}, got '{region_set}'. "
            "The plastics production/demand inputs (remind-mfa) exist only at REMIND-H12 "
            "resolution."
        )


# Reference overview of the single-factor elasticity perturbations this model treats as
# meaningful — kept as documentation, not read by any code path. The machine-readable,
# actually-wired equivalent is ELASTICITY_PROFILES above (consumed via --elasticity-profile
# in run_future_scenarios.py and by the calib-year/elasticity-profile sweeps in
# src/viz_sweep_common.py). The two lists can drift; that's an accepted risk of keeping
# this as a human-readable summary rather than generating one from the other.
SENSITIVITY_VALUES = {
    "sigma_dom": [2.5, 3.8, 4.5, 6.0],
    "sigma_imp": [4.0, 6.0, 8.0, 10.0],
    # "sigma_exp": [1.0, 2.0, 3.0],
    # "eta_s": [0.4, 1.2, 2.0],
    "eps_d": [0.0, 0.1, 0.3],
    "sigma_tech": [4.0, 6.0, 8.0, 10.0],
}

# =============================================================
# Paths/files
# =============================================================
BASE_DIR = Path(defs.BASE_DIR)
MODEL_INPUT_DIR = BASE_DIR / "data" / "model_inputs"
OUTPUTS_DIR = BASE_DIR / "outputs"
DRI_SHARE_DATA_PATH = MODEL_INPUT_DIR / "A_7_CBAM_merged.parquet"

# Which region taxonomy to run the model against: REMIND's 12-region (H12) mapping, or
# ATLAS's 27-region mapping. Selectable via --region-set on the run scripts; this is only
# the default used when no flag is passed. See REGION_SET_FILES/REGION_SET_COLUMNS below
# for how each region-set-dependent input file (and its region-code column name) resolves.
REGION_SET = "REMIND"          # "REMIND" or "ATLAS"
REGION_SETS = ["REMIND", "ATLAS"]

# Input files: Names (resolved to MODEL_INPUT_DIR by model_input_path()).
FILE_A3F = "A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet"  # Trade flows and costs
FILE_A4 = "A_4_steel_production_categorised_region_REMIND.parquet"                        # Production by region
FILE_FAB_DEMAND = "A_6b_MFA_fabrication_data_REMIND.parquet"                       # Fabrication (steel end-use) demand
FILE_REGION_MAPPING = "regionmappingH12.csv"                                       # Region code mapping
FILE_REMIND_PRIMARY = "REMIND_generic_FastTransition-PkBudg650.mif"               # REMIND output (primary file)
FILE_HBI_EXP_SUPPLY = "A_10a_trace_supply_curves_selected_fit_REMIND.parquet"     # HBI/DRI supply curve fits (multi-year: 2030/2035/2040/2045/2050); one pre-selected fit per region/year (mostly log_linear, some sigma/sigma_anchored -- see src/supply_curves.py registry note)
FILE_REMIND_HBI_SHARE = "A_5b_REMIND_regional_dri_share_and_steel_demand.parquet" # REMIND: regional HBI/RES share
FILE_CBAM_EMISSIONS = "A_7_CBAM_merged.parquet"                                   # CBAM emission intensity data
FILE_CARBON_PRICES = "A_8_EU_ETS_price_projections.parquet"                     # Carbon price projections
FUTURE_HBI_SCENARIOS = ["PkBudg1000", "PkBudg650"]                                # Scenarios used in future runs

# Region-set-dependent file/column resolution. The REMIND entries just restate the
# constants above (kept as separate constants too, since existing call sites read them
# directly and REMIND remains the default region set). The ATLAS entries point at the
# ATLAS-resolution sibling files already produced by the data-pipeline repo. Each ATLAS
# file spells its region-code column differently (confirmed empirically -- there is no
# single shared column name across datasets), hence a per-dataset column map rather than
# one global toggle.
REGION_SET_FILES: dict[str, dict[str, str]] = {
    "REMIND": {
        "A3F": FILE_A3F,
        "A4": FILE_A4,
        "FAB_DEMAND": FILE_FAB_DEMAND,
        "HBI_SHARE": FILE_REMIND_HBI_SHARE,
        "CBAM": FILE_CBAM_EMISSIONS,
        "HBI_EXP_SUPPLY": FILE_HBI_EXP_SUPPLY,
        "HBI_SUPPLY_POINTS": "A_10a_trace_supply_curves_aggregated_REMIND.parquet",
        "A3H": "A_3h_export_mix_index_REMIND.parquet",
        "SCRAP": "A_6d_REMIND-MFA_available_scrap_REMIND.parquet",
    },
    "ATLAS": {
        "A3F": "A_3f_categorised_regional_bilateral_trade_and_transport_costs_ATLAS.parquet",
        "A4": "A_4_steel_production_categorised_region_ATLAS.parquet",
        "FAB_DEMAND": "A_6b_MFA_fabrication_data_ATLAS.parquet",
        "HBI_SHARE": "A_5b_ATLAS_regional_dri_share_and_steel_demand.parquet",
        "CBAM": "A_7_CBAM_merged_ATLAS.parquet",
        "HBI_EXP_SUPPLY": "A_10a_trace_supply_curves_selected_fit_ATLAS.parquet",
        "HBI_SUPPLY_POINTS": "A_10a_trace_supply_curves_aggregated_ATLAS.parquet",
        "A3H": "A_3h_export_mix_index_ATLAS.parquet",
        "SCRAP": "A_6d_REMIND-MFA_available_scrap_ATLAS.parquet",
    },
}

REGION_SET_COLUMNS: dict[str, dict[str, str]] = {
    "REMIND": {
        "HBI_SHARE": "remind_region",
        "CBAM": "REGION",
        "HBI_EXP_SUPPLY": "REMIND_region",
        "HBI_SUPPLY_POINTS": "REMIND_region",
    },
    "ATLAS": {
        "HBI_SHARE": "atlas_region",
        "CBAM": "ATLAS_REGION",
        "HBI_EXP_SUPPLY": "region_atlas",
        "HBI_SUPPLY_POINTS": "region_atlas",
    },
}


# Per-good file overrides on top of REGION_SET_FILES. Datasets not listed here fall
# through to the steel defaults (notably A3F: plastics trade rows live in the same
# A_3f parquet, selected by category='primary_plastics').
GOOD_FILE_OVERRIDES: dict[str, dict[str, dict[str, str]]] = {
    "plastics": {
        "REMIND": {
            "A4": "A_4c_plastics_production_REMIND.parquet",
            "FAB_DEMAND": "A_6c_plastics_fabrication_data_REMIND.parquet",
        },
    },
}


def region_set_file(dataset: str, region_set: str | None = None, good: str | None = None) -> str:
    """Resolve a region-set- and good-dependent dataset's filename.

    `dataset` is one of the keys in REGION_SET_FILES's per-region-set dicts
    (A3F/A4/FAB_DEMAND/HBI_SHARE/CBAM/HBI_EXP_SUPPLY). Defaults to REGION_SET / GOOD.
    Per-good overrides (GOOD_FILE_OVERRIDES) win over the region-set defaults.
    """
    rs = region_set or REGION_SET
    g = good or GOOD
    override = GOOD_FILE_OVERRIDES.get(g, {}).get(rs, {})
    if dataset in override:
        return override[dataset]
    return REGION_SET_FILES[rs][dataset]


def region_set_column(dataset: str, region_set: str | None = None) -> str:
    """Resolve a region-set-dependent dataset's region-code column name.

    `dataset` is one of the keys in REGION_SET_COLUMNS's per-region-set dicts
    (HBI_SHARE/CBAM/HBI_EXP_SUPPLY). Defaults to REGION_SET.
    """
    return REGION_SET_COLUMNS[region_set or REGION_SET][dataset]


# A_10a green (RES) supply-curve fits known to be bad under ATLAS resolution -- excluded at
# load time (the region then falls back to an elasticity curve). Each entry is
# (atlas_region, fit_year). Empty since 2026-10-23: the RUS/CAM 2050 entries targeted the
# August fit file (RUS flat at ~4,800 EUR/t, CAM at negative prices); the regenerated file
# (2026-10-12) fits both like their other years.
ATLAS_HBI_EXCLUDE: set[tuple[str, int]] = set()

# Selectable grey-supply-curve data sources (--grey-supply-source in run_future_scenarios.py).
# Each value is (filename, year_to_select_or_None):
#   - "gsct-YYYY" (2015-2021): Transition Zero GSCT fit for that year, from the multi-year
#     GSCT_MULTI_YEAR_FILE (filtered to year=YYYY at load time). Fossil/grey only -- no
#     scrap-EAF equivalent exists in the GSCT data.
#   - "steel_iq": Steel-IQ fit, one pre-selected fit per region/year (mostly power, some
#     exp/ols -- see src/supply_curves.py registry note). Multi-year (2030/2035/2040/2045/
#     2050, "baseline_2026" scenario track): None here means "don't filter at load time";
#     build_grey_exp_supply_curve_driver picks the nearest fit year per projection year,
#     same as the HBI/green side.
#
#     The route group this resolves to depends on whether scrap is modeled as its own
#     technology for this solve -- see resolve_grey_supply_file() below:
#       - fossil+RES only (scrap not active): "combined" route group (BF-BOF + scrap-EAF
#         cost blended) -- scrap production is folded into fossil's supply by design, since
#         there's no separate scrap technology in this configuration to absorb it.
#       - fossil+RES+scrap (scrap active): "fossil_unabated" route group (fossil-only cost).
#         Using "combined" here would double-count scrap's cost, once in fossil's curve and
#         once in its own dedicated scrap_eaf curve.
#   - "steel_iq-<scenario>": the same file / route-group logic as "steel_iq", but selecting one
#     of the input-cost sensitivity scenarios the A_11d files carry alongside the baseline
#     (iron-ore and/or coking-coal price shocks; see STEEL_IQ_SCENARIOS_* below) instead of the
#     "baseline_2026" track. These are the grey-supply-curve sensitivity dimension swept by the
#     --mode sensitivity reports (GREY_SUPPLY_SWEEP_SOURCES). Unlike "gsct-YYYY", they exist
#     for every route group, so they also work for scrap-including runs.
# NOTE: the default is "steel_iq" (full ATLAS coverage, 27 of 27 regions, including CAM --
# the one previously-documented gap in the older A_11b steel_iq source). "gsct-YYYY" sources
# remain selectable via --grey-supply-source, but under REGION_SET="ATLAS" they only cover 12
# non-H12 region codes -- a real, pre-existing data gap, not something this default choice
# fixes. Scrap's own "steel_iq" source (SCRAP_SUPPLY_SOURCES below) covers 26 of 27 ATLAS
# regions; the missing region falls back to the elasticity-based stylized supply curve (see
# src/supply_curves.py's ElasticitySupplyCurve and its use for HBI/green region gaps).
GSCT_MULTI_YEAR_FILE ="A_9b_gsct_supply_curve_params_REMIND.parquet"
GSCT_MULTI_YEAR_FILE_ATLAS = "A_9b_gsct_supply_curve_params_ATLAS.parquet"
GSCT_YEARS = list(range(2015, 2022))  # 2015..2021 inclusive, matches data available today

# Steel-IQ scenario tracks in the A_11d selected-fit files (identical scenario names in every
# route group -- combined / fossil_unabated / scrap_eaf -- and in both region sets).
# "baseline_2026" is what plain "steel_iq" resolves to; the input-cost shocks below are
# selectable as "steel_iq-<scenario>".
STEEL_IQ_BASELINE_SCENARIO = "baseline_2026"
STEEL_IQ_SOURCE_PREFIX = "steel_iq-"
# Only scenarios with a full multi-year track are registered: fits for 2030/2035/2040/2045/2050
# plus the 2026 "baseline" row, the same structure as baseline_2026 -- so a projection year is
# matched to its own fit year exactly as in the baseline, and the difference to baseline
# isolates the price shock. The files carry further single-"baseline"-year (snapshot) tracks,
# e.g. baseline_2035, which would give one static curve for every projection year; those are
# deliberately not registered. tests/test_grey_supply_scenarios.py checks every entry here
# against the data, so re-run it whenever A_11d is regenerated.
STEEL_IQ_SCENARIOS = (
    "iron_ore_up5", "iron_ore_up10", "iron_ore_up15", "iron_ore_up37_5", "iron_ore_up50",
    "coking_coal_and_coal_up10", "coking_coal_and_coal_up20", "coking_coal_and_coal_up30",
    "coking_coal_and_coal_up50", "coking_coal_and_coal_up75", "coking_coal_and_coal_up100",
    "combined_iron5_coal10", "combined_iron10_coal20", "combined_iron15_coal30",
    "combined_iron25_coal50", "combined_iron37_5_coal75", "combined_iron50_coal100",
)


# MIC3 (FORECAST industry model) tracks in the same A_11d files: baseline_2026 plant costs plus
# one additive EUR/t shift per route-group file and year (combined <- MIC3 total cost,
# fossil_unabated <- raw, scrap_eaf <- secondary), added uniformly to all plants in MIC3
# countries (REMIND EUR; in the ATLAS region set this includes the GBR plants in NEU). Data
# pipeline A_12a/A_11d, config.yaml `mic3:`. mic3_baseline = MIC3 baseline trend,
# mic3_policy = trend + policy-vs-baseline difference, mic3_policy_notrend = difference only.
# MIC3's costs include its route switches (e.g. to CCS/DRI), so the shifted fossil curve stands
# for all EU steel: intended for --green-grey-share-mode single-fossil runs.
# Selectable as "steel_iq-<track>" but not part of GREY_SUPPLY_SWEEP_SOURCES.
MIC3_SCENARIOS = ("mic3_baseline", "mic3_policy", "mic3_policy_notrend")
MIC3_SCENARIO_PREFIX = "mic3_"


def steel_iq_co2_scenario(scenario: str) -> str:
    """A_7b CO2-intensity track for a Steel-IQ supply-curve track. MIC3 tracks only shift
    plant costs (same plant fleet), so they use the baseline_2026 intensities."""
    if scenario.startswith(MIC3_SCENARIO_PREFIX):
        return STEEL_IQ_BASELINE_SCENARIO
    return scenario


def _steel_iq_scenario_sources(filename: str) -> dict[str, tuple[str, int | None]]:
    return {
        f"{STEEL_IQ_SOURCE_PREFIX}{s}": (filename, None)
        for s in STEEL_IQ_SCENARIOS + MIC3_SCENARIOS
    }


GREY_SUPPLY_SOURCES: dict[str, tuple[str, int | None]] = {
    **{f"gsct-{y}": (GSCT_MULTI_YEAR_FILE, y) for y in GSCT_YEARS},
    "steel_iq": ("A_11d_steel_iq_supply_curve_selected_fit_REMIND_combined.parquet", None),
    **_steel_iq_scenario_sources("A_11d_steel_iq_supply_curve_selected_fit_REMIND_combined.parquet"),
}
GREY_SUPPLY_SOURCES_ATLAS: dict[str, tuple[str, int | None]] = {
    **{f"gsct-{y}": (GSCT_MULTI_YEAR_FILE_ATLAS, y) for y in GSCT_YEARS},
    "steel_iq": ("A_11d_steel_iq_supply_curve_selected_fit_ATLAS_combined.parquet", None),
    **_steel_iq_scenario_sources("A_11d_steel_iq_supply_curve_selected_fit_ATLAS_combined.parquet"),
}
GREY_SUPPLY_SOURCES_BY_REGION_SET: dict[str, dict[str, tuple[str, int | None]]] = {
    "REMIND": GREY_SUPPLY_SOURCES,
    "ATLAS": GREY_SUPPLY_SOURCES_ATLAS,
}
GREY_SUPPLY_REGION_COL: dict[str, str] = {"REMIND": "remind_region", "ATLAS": "ATLAS_CODE"}
GREY_SUPPLY_SOURCE_DEFAULT = "steel_iq"

# Grey-supply-source values swept as the grey-curve sensitivity dimension by the
# --mode sensitivity reports (src/viz_sweep_common.py build_run_specs), in addition to
# GREY_SUPPLY_SOURCE_DEFAULT whenever that isn't the reference. Each entry needs its own
# cached run per sweep configuration, so this is all 17 STEEL_IQ_SCENARIOS, i.e. 17 extra
# runs per sweep configuration. Replace with an explicit subset (e.g. the iron_ore_up* /
# coking_coal_and_coal_up* ladders only) to sweep fewer; append "gsct-YYYY" sources to
# include those.
GREY_SUPPLY_SWEEP_SOURCES: tuple[str, ...] = tuple(
    f"{STEEL_IQ_SOURCE_PREFIX}{s}" for s in STEEL_IQ_SCENARIOS
)

# Scrap-EAF's own supply-curve source, mirroring GREY_SUPPLY_SOURCES' "steel_iq" entry --
# only "steel_iq"/A_11 has scrap-EAF fits (no GSCT equivalent). Only used when scrap is
# modeled as its own technology.
SCRAP_SUPPLY_SOURCES: dict[str, tuple[str, int | None]] = {
    "steel_iq": ("A_11d_steel_iq_supply_curve_selected_fit_REMIND_scrap_eaf.parquet", None),
}
SCRAP_SUPPLY_SOURCES_ATLAS: dict[str, tuple[str, int | None]] = {
    "steel_iq": ("A_11d_steel_iq_supply_curve_selected_fit_ATLAS_scrap_eaf.parquet", None),
}
SCRAP_SUPPLY_SOURCES_BY_REGION_SET: dict[str, dict[str, tuple[str, int | None]]] = {
    "REMIND": SCRAP_SUPPLY_SOURCES,
    "ATLAS": SCRAP_SUPPLY_SOURCES_ATLAS,
}


def is_steel_iq_source(source: str) -> bool:
    """True for "steel_iq" and every "steel_iq-<scenario>" source."""
    return source == "steel_iq" or source.startswith(STEEL_IQ_SOURCE_PREFIX)


def resolve_grey_supply_scenario(source: str) -> str:
    """Steel-IQ scenario track (the A_11d "scenario" column) a --grey-supply-source selects.

    "steel_iq-<scenario>" -> "<scenario>"; plain "steel_iq" -> STEEL_IQ_BASELINE_SCENARIO.
    "gsct-YYYY" files carry no scenario dimension, so the value is moot for them.
    """
    if source.startswith(STEEL_IQ_SOURCE_PREFIX):
        return source[len(STEEL_IQ_SOURCE_PREFIX):]
    return STEEL_IQ_BASELINE_SCENARIO


def resolve_grey_route_group(scrap_active: bool) -> str:
    """Steel-IQ route group for fossil/grey: "fossil_unabated" when scrap is its own
    technology (so scrap isn't double-counted), else "combined". The single decision
    point shared by the fossil supply curve (resolve_grey_supply_file) and its CO2
    intensity (src/projection.py's Steel-IQ emission-factor loader), so the two can't
    drift apart."""
    return "fossil_unabated" if scrap_active else "combined"


# Single-fossil CES runs (--run-model green-grey --green-grey-share-mode single-fossil): fossil
# serves ALL demand, including the DRI share REMIND assigns to DRI routes. The "combined" curve
# is stretched only to REMIND's non-DRI production growth, so there it would be too short.
# With this on, such runs use the A_11d "total" curve instead: the same Steel-IQ plants as
# "combined" (so the same CO2 intensities, A_7b "combined"), stretched to REMIND's whole
# production. Only Steel-IQ sources have it; every other run is unaffected.
SINGLE_FOSSIL_TOTAL_CURVE = True
GREY_TOTAL_ROUTE_GROUP = "total"
GREY_TOTAL_KEY_TAG = "_gtot"


def grey_total_curve_active(green_grey_share_mode: str | None, grey_supply_source: str | None,
                            run_green_grey: bool, good: str | None = None) -> bool:
    """True when the 2-tech green-grey bundle's fossil curve is the "total" route group:
    SINGLE_FOSSIL_TOTAL_CURVE on, --green-grey-share-mode single-fossil, a Steel-IQ source,
    and a good with fitted supply curves (`good`, default: the process-wide GOOD set from
    --good). Goods without curves (plastics) never read a curve file, so they are never
    "total" runs and their caches carry no GREY_TOTAL_KEY_TAG."""
    return bool(
        SINGLE_FOSSIL_TOTAL_CURVE
        and good_has_supply_curves(good)
        and run_green_grey
        and green_grey_share_mode == "single-fossil"
        and is_steel_iq_source(grey_supply_source or GREY_SUPPLY_SOURCE_DEFAULT)
    )


def resolve_grey_supply_file(source: str, region_set: str | None = None, scrap_active: bool = False,
                             total: bool = False) -> tuple[str, int | None]:
    """Resolve a --grey-supply-source name to (filename, year_or_None) for fossil/grey.

    Identical to a plain GREY_SUPPLY_SOURCES_BY_REGION_SET lookup, except for the
    Steel-IQ sources ("steel_iq" and "steel_iq-<scenario>") when scrap is being modeled
    as its own technology (`scrap_active=True`): the filename's route group is swapped
    from "combined" to "fossil_unabated" so scrap's cost isn't double-counted (see the
    GREY_SUPPLY_SOURCES comment above). "gsct-YYYY" sources have no route-group
    distinction and are returned unchanged. Which scenario track to read from the file
    is a separate question -- see resolve_grey_supply_scenario().

    `total=True` (2-tech only, see grey_total_curve_active) swaps "combined" for the
    "total" route group instead -- same plants, stretched to REMIND's whole production.
    """
    filename, year = GREY_SUPPLY_SOURCES_BY_REGION_SET[region_set or REGION_SET][source]
    if is_steel_iq_source(source):
        if total and scrap_active:
            raise ValueError("The 'total' grey curve is only defined for 2-tech runs (no scrap technology).")
        group = GREY_TOTAL_ROUTE_GROUP if total else resolve_grey_route_group(scrap_active)
        filename = filename.replace("_combined.parquet", f"_{group}.parquet")
    return filename, year


def resolve_scrap_supply_file(source: str, region_set: str | None = None) -> tuple[str, int | None]:
    """Resolve a --grey-supply-source name to (filename, year_or_None) for scrap-EAF.

    Mirrors resolve_grey_supply_file(); only the Steel-IQ sources ("steel_iq" and
    "steel_iq-<scenario>", which share one scrap file -- the scenario is picked at load
    time via resolve_grey_supply_scenario()) are available for scrap (no GSCT
    equivalent -- GREY_SUPPLY_SOURCE_DEFAULT is "steel_iq", so this is the common case
    when scrap is requested without an explicit --grey-supply-source). Raises a clear,
    actionable ValueError rather than a bare KeyError for any other source.
    """
    sources = SCRAP_SUPPLY_SOURCES_BY_REGION_SET[region_set or REGION_SET]
    key = "steel_iq" if is_steel_iq_source(source) else source
    if key not in sources:
        raise ValueError(
            f"Scrap-EAF has no supply-curve data for --grey-supply-source '{source}' "
            "(only 'steel_iq' and its 'steel_iq-<scenario>' variants are available -- there "
            "is no GSCT equivalent for scrap-EAF). Pass --grey-supply-source steel_iq (or a "
            "steel_iq-<scenario>) when requesting scrap as an active technology "
            "(--run-model green-grey-scrap / single-scrap, or --include-scrap)."
        )
    return sources[key]

# CO2-intensity (emission-factor) source for future-run carbon tax/CBAM/export subsidy
# (--co2-int-src):
#   - "steel-iq": Steel-IQ plant-level intensities (A_7b), same route group and Steel-IQ
#     scenario as the supply curve each technology uses -- fossil "combined" or
#     "fossil_unabated" (see resolve_grey_route_group), scrap "scrap_eaf". Only the
#     STEEL_IQ_CO2_YEAR snapshot is used, held constant over all projection years. Independent
#     of the REMIND scenario (NPi/PkBudg).
#   - "remind": the older REMIND-route-share-weighted CBAM intensities from A_7
#     (Weighted_CO2_intensity / SCRAP-EAF columns), varying by REMIND scenario and year.
# History validation runs without any carbon policy (run_history_validation.py sets
# carbon_tax_enabled=False), so neither source applies there.
CO2_INT_SOURCES = ("steel-iq", "remind")
CO2_INT_SOURCE_DEFAULT = "steel-iq"
# Process-wide active source, set from --co2-int-src by the run/viz CLIs (same pattern as
# REGION_SET), so load_raw_future_inputs() and the cache-key builders pick it up without
# threading a parameter through every intervening function.
CO2_INT_SOURCE = CO2_INT_SOURCE_DEFAULT
STEEL_IQ_CO2_FILE = "A_7b_steel_iq_CO2_intensity_{region_set}_{route_group}.parquet"
STEEL_IQ_CO2_MODE_PREFIX = "steel-iq_"   # A_7b "mode" = prefix + Steel-IQ scenario name
STEEL_IQ_CO2_YEAR = 2026


def steel_iq_co2_file(route_group: str, region_set: str | None = None) -> str:
    """A_7b Steel-IQ CO2-intensity filename for a route group ("combined"/"fossil_unabated"/"scrap_eaf")."""
    return STEEL_IQ_CO2_FILE.format(region_set=region_set or REGION_SET, route_group=route_group)


CARBON_PRICE_BOUND = "MID"                                                        # Carbon price bound to use for projections
CARBON_PRICE_BOUNDS = ["LOW", "MID", "HIGH", "MAX"]                               # Selectable via --co2price-bound (MIN excluded: too data-sparse)

# Region-code and filter mappings for REMIND-derived inputs.
#   Used to align REMIND region codes with internal H12 model region codes.
HBI_CURVE_REGION_MAP      = {"CHN": "CHA"}     # Map REMIND region → internal H12 code
# NOTE: HBI supply-curve fits are only available for a handful of fit years (e.g. 2030/2035/2050).
# Each projection year is matched to its nearest available fit year at build time
# (see projection.nearest_fit_year / build_hbi_exp_supply_curve_driver) rather than a fixed anchor.
HBI_CURVE_COST_TO_MODEL_PRICE = 1.0            # No-op: A_9b/A_10a/A_11b curve fits are already EUR, matching model prices
REMIND_DEMAND_REGION_MAP  = {"World": None}    # Drop aggregate rows after replacement

# Cache keys for storing intermediate dataframes in the model cache.
#   Used to enable faster re-runs and sharing of calibration/validation/future outputs.
CACHE_KEY_PARAMS_BASE = "params_base_year"
CACHE_KEY_REGIONS = "regions"
CACHE_KEY_DFS = "dfs"
# Added to support multi-year calibration: save all yearly params and smoothed averages
CACHE_KEY_YEARLY_PARAMS = "yearly_params"      # All yearly calibrated parameters (1995-2024)
CACHE_KEY_AVERAGED_PARAMS = "averaged_params"  # Rolling-window averaged parameters


def model_variant_output_dir(model_variant: str) -> str:
    """Return canonical output folder name for a model variant."""
    return "output_cet" if model_variant == "cet" else "output_no_cet"


def model_output_root(model_variant: str) -> Path:
    """Root output directory for the selected model variant."""
    return OUTPUTS_DIR / model_variant_output_dir(model_variant)


def model_input_path(filename: str) -> Path:
    """Path under the shared model input directory."""
    return MODEL_INPUT_DIR / filename


def validation_cache_filename(region_set: str | None = None) -> str:
    """Filename for the calibration/validation cache, region-set-aware.

    REMIND (the default) keeps the original unsuffixed filename, so existing REMIND
    workflows and cache files are unaffected. Any other region set gets its own
    suffixed filename so a REMIND run and an ATLAS run never silently overwrite each
    other's cache. Shared by run_history_validation.py (writer) and
    run_future_scenarios.py/run_climate_club.py (readers) -- keep them in sync by
    always going through this function rather than hardcoding the filename.
    """
    rs = region_set or REGION_SET
    return "full_results_cache.pkl" if rs == "REMIND" else f"full_results_cache_{rs}.pkl"


def elasticity_profiles_for(good: str | None = None) -> dict[str, dict[str, float]]:
    """Named elasticity profiles available for a good (see ELASTICITY_PROFILES_BY_GOOD).

    Steel resolves ELASTICITY_PROFILES at call time rather than through the BY_GOOD dict,
    so monkeypatching ELASTICITY_PROFILES (as the tests do) still takes effect.
    """
    g = good or GOOD
    return ELASTICITY_PROFILES if g == "steel" else ELASTICITY_PROFILES_BY_GOOD[g]


def validation_elasticities(good: str | None = None, elasticity_profile: str = "default") -> dict[str, float]:
    """Elasticities the validation/calibration runs at (a copy, safe to mutate).

    The default profile uses ELAS_VALIDATION for steel (so validation can diverge from the
    projection's elasticities on purpose) and the good's default set otherwise; any other
    profile calibrates at its own values.
    """
    g = good or GOOD
    if elasticity_profile == "default":
        return dict(ELAS_VALIDATION if g == "steel" else elasticities_for(g))
    return dict(elasticity_profiles_for(g)[elasticity_profile])


def calibration_profile(elasticity_profile: str = "default", good: str | None = None) -> str:
    """Name of the profile whose calibration `elasticity_profile` uses.

    "default" if the profile leaves every CALIBRATION_ELASTICITY_KEYS value at the good's
    default calibration (validation_elasticities(good)); otherwise the profile's own name.
    """
    profile = elasticity_profiles_for(good)[elasticity_profile]
    default = validation_elasticities(good)
    if all(profile.get(k) == default.get(k) for k in CALIBRATION_ELASTICITY_KEYS):
        return "default"
    return elasticity_profile


def validation_subdir(region_set: str | None = None, elasticity_profile: str = "default",
                      stem: str = "validation", good: str | None = None) -> str:
    """Folder name (under the model output root) for validation/calibration artefacts.

    Unchanged for the default calibration ("validation", "validation_ATLAS"; stem="calibration"
    gives the calibration-plot equivalents). A non-steel good gets a `_<good>` suffix
    ("validation_plastics") so its cache never collides with steel's. A profile that changes a
    calibration-relevant elasticity gets its own `__<profile>` suffix so its cache, metrics and
    plots never overwrite the default ones. Shared by run_history_validation.py (writer) and the
    future/club runners.
    """
    rs = region_set or REGION_SET
    g = good or GOOD
    base = stem if rs == "REMIND" else f"{stem}_{rs}"
    if g != "steel":
        base = f"{base}_{g}"
    calib_profile = calibration_profile(elasticity_profile, g)
    return base if calib_profile == "default" else f"{base}__{calib_profile}"


def check_calibration_elasticities(cache: dict, elasticities: dict, cache_path=None) -> bool:
    """Warn if a loaded validation cache was calibrated at different elasticities than the run.

    Compares only CALIBRATION_ELASTICITY_KEYS. Caches written before the `elasticities` key
    existed are skipped (returns True). Returns False, after printing a [WARN], on a mismatch.
    """
    stored = cache.get("elasticities")
    if stored is None:
        return True
    diffs = {
        k: (stored.get(k), elasticities.get(k))
        for k in CALIBRATION_ELASTICITY_KEYS if stored.get(k) != elasticities.get(k)
    }
    if diffs:
        detail = ", ".join(f"{k}: calibrated {a} vs run {b}" for k, (a, b) in diffs.items())
        print(
            f"[WARN] Calibration cache{f' {cache_path}' if cache_path else ''} was built at different "
            f"elasticities than this run ({detail}). Re-run run_history_validation.py with the matching "
            f"--elasticity-profile so the shares reproduce the benchmark."
        )
        return False
    return True
