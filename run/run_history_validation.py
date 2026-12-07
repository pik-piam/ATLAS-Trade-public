"""
run_history_validation.py — ATLAS Trade Model: Historical Validation
=============================================================================

What this script does (in order):
  1. Load production and trade data for the selected good (--good steel|plastics)
     from parquet inputs (A4/A_4c, A3f).
  2. Calibrate structural parameters (alpha, theta) for BASE_YEAR..YEAR_MAX.
  3. Run the trade model year-by-year using fixed BASE_YEAR parameters.
  4. Compare simulated results against observed data and compute fit metrics.
  5. Save validation plots and a calibration cache for run_future_scenarios.py.

How to run:
  python run/run_history_validation.py

Year range settings:  config/model_settings.py  (VALID_BASE_YEAR, VALID_YEAR_MIN, VALID_YEAR_MAX)
Key output folder:    outputs/<variant>/validation/
Calibration plots:    outputs/<variant>/calibration/
Cache file:           outputs/<variant>/validation/full_results_cache.pkl
"""

# =============================================================
# IMPORTS
# =============================================================
import argparse
import sys
import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# Make the repo root and src/ importable regardless of where Python is launched
_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
from processing import load_and_process_data
from variants import resolve_variant

# =============================================================
# CLI
# =============================================================
_parser = argparse.ArgumentParser(description="Historical validation run for the trade model.")
_parser.add_argument(
    "--region-set", choices=ms.REGION_SETS, default=ms.REGION_SET,
    help=f"Region taxonomy to validate against: REMIND's 12-region (H12) mapping or "
         f"ATLAS's 27-region mapping (default: {ms.REGION_SET}).",
)
_parser.add_argument(
    "--good", choices=ms.GOODS, default=ms.GOOD,
    help=f"Traded good to validate: 'steel' or 'plastics' (primary_plastics composite; "
         f"REMIND region set only). Default: {ms.GOOD}.",
)
_parser.add_argument(
    # --good is itself a parser argument, so accept the union of every good's profiles here;
    # per-good validity is enforced right after parsing (as in run_future_scenarios.py).
    "--elasticity-profile",
    choices=sorted({name for profiles in ms.ELASTICITY_PROFILES_BY_GOOD.values() for name in profiles}),
    default="default",
    help="Calibrate (and validate) at this elasticity profile's substitution elasticities, so an "
         "elasticity-sensitivity projection run with the same --elasticity-profile starts from shares "
         "that reproduce the benchmark. Outputs go to their own validation__<profile>/ folder. "
         "Profiles that only change sigma_tech/eta_s/eps_d share the default calibration and are a no-op here.",
)
args = _parser.parse_args()

if args.elasticity_profile not in ms.elasticity_profiles_for(args.good):
    _parser.error(
        f"--elasticity-profile {args.elasticity_profile} is not defined for good='{args.good}'. "
        f"Available: {sorted(ms.elasticity_profiles_for(args.good))}."
    )

if args.elasticity_profile != "default" and ms.calibration_profile(args.elasticity_profile, args.good) == "default":
    print(
        f"Elasticity profile '{args.elasticity_profile}' does not change any calibration elasticity "
        f"({', '.join(ms.CALIBRATION_ELASTICITY_KEYS)}) -- it reuses the default calibration. Nothing to do."
    )
    sys.exit(0)

# =============================================================
# STEP 0 — CONFIGURATION
# =============================================================
REGION_SET = args.region_set
GOOD = args.good
# Process-wide default so downstream modules (e.g. the viz layer's labels) follow
# the good being run, mirroring how REGION_SET is handled.
ms.GOOD = GOOD
ms.check_region_set_for_good(REGION_SET, GOOD)
ELASTICITY_PROFILE = args.elasticity_profile
# Choose model variant:
#   "cet"    — CET supply nest (producers can substitute between domestic
#               and export markets); 4-element params tuple.
#   "no_cet" — Single producer price; simpler 3-element params tuple.
MODEL_VARIANT = ms.MODEL_VARIANT_DEFAULT
variant = resolve_variant(MODEL_VARIANT)
compute_yearly_params_and_avg = variant.compute_yearly_params_and_avg
plot_regional_parameters_comparison = variant.plot_regional_parameters_comparison
solve_trade_model = variant.solve_trade_model
LEVELS_IDX = variant.levels_idx

from viz_validation import save_validation_plots


def _compute_metrics_table(dfs: dict) -> pd.DataFrame:
    """
    Build year-by-year validation metrics for the fixed-base-year run.

    Output columns:
      method, variable, year, n, r2, mape, rmse
    """
    specs = [
        ("q", "q", "sim_q", "obs_q"),
        ("pd", "pe", "sim_pe", "obs_pe"),
        ("qsc", "qsc", "sim_qsc", "obs_qsc"),
    ]
    rows = []

    method = "fixed"
    for variable_name, key_prefix, sim_col, obs_col in specs:
        df_key = f"{key_prefix}_{method}"
        df = dfs.get(df_key, pd.DataFrame())
        if df.empty or "t" not in df.columns:
            continue

        for year, grp in df.groupby("t"):
            valid = grp[[sim_col, obs_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if valid.empty:
                continue

            obs = valid[obs_col].to_numpy(dtype=float)
            sim = valid[sim_col].to_numpy(dtype=float)
            err = sim - obs

            n = int(valid.shape[0])
            ss_res = float(np.sum(err ** 2))
            ss_tot = float(np.sum((obs - obs.mean()) ** 2))
            r2 = np.nan if ss_tot <= 1e-12 else (1.0 - ss_res / ss_tot)
            rmse = float(np.sqrt(np.mean(err ** 2)))

            # MAPE is only defined for non-zero observed values.
            mask = np.abs(obs) > 1e-12
            if np.any(mask):
                mape = float(np.mean(np.abs(err[mask] / obs[mask])) * 100.0)
            else:
                mape = np.nan

            rows.append(
                {
                    "method": method,
                    "variable": variable_name,
                    "year": int(year),
                    "n": n,
                    "r2": r2,
                    "mape": mape,
                    "rmse": rmse,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["method", "variable", "year", "n", "r2", "mape", "rmse"])

    out = pd.DataFrame(rows)
    out = out.sort_values(["variable", "method", "year"]).reset_index(drop=True)
    return out

# --- Paths ---
BASE_DIR = ms.BASE_DIR
input_dir = ms.MODEL_INPUT_DIR
_model_dir = ms.model_output_root(MODEL_VARIANT)
output_subdir = ms.validation_subdir(REGION_SET, ELASTICITY_PROFILE, good=GOOD)
output_dir = _model_dir / output_subdir
os.makedirs(output_dir, exist_ok=True)

path_prod = ms.model_input_path(ms.region_set_file("A4", REGION_SET, GOOD))
PATH_TRADE = ms.model_input_path(ms.region_set_file("A3F", REGION_SET, GOOD))

# --- Year range (sourced from config/model_settings.py) ---
# BASE_YEAR: the year whose calibrated parameters serve as the "fixed" baseline.
# YEAR_MIN–YEAR_MAX: data range loaded and calibrated.
BASE_YEAR = ms.VALID_BASE_YEAR
YEAR_MIN  = ms.VALID_YEAR_MIN
YEAR_MAX  = ms.VALID_YEAR_MAX

# Validation window: one year after the base year through the end of the data range.
VALID_YEAR_MIN = BASE_YEAR + 1
VALID_YEAR_MAX = YEAR_MAX

# --- Elasticities ---
# The default profile keeps using ELAS_VALIDATION for steel (so validation can still diverge
# from the projection's elasticities on purpose) and the good's own defaults otherwise; any
# other profile calibrates at its own values.
ELAS = ms.validation_elasticities(GOOD, ELASTICITY_PROFILE)
print(f"Elasticity profile '{ELASTICITY_PROFILE}' for good='{GOOD}': {ELAS}")

# =============================================================
# STEP 1 — LOAD DATA
# =============================================================
print(f"Loading data from {input_dir}... (region set: {REGION_SET}, good: {GOOD})")
f_prod  = pd.read_parquet(path_prod)
f_trade = pd.read_parquet(PATH_TRADE)

data = load_and_process_data(
    f_prod,
    f_trade,
    year_min=YEAR_MIN,
    year_max=YEAR_MAX,
    trade_category=ms.good_setting("TRADE_CATEGORY", GOOD),
    prod_category=ms.good_setting("PROD_CATEGORY", GOOD),
    include_tariffs_in_tc=getattr(ms, "INCLUDE_TARIFFS_IN_TC", False),
)

# =============================================================
# STEP 2 — CALIBRATE STRUCTURAL PARAMETERS
# =============================================================
# For each year, calibrate:
#   • alpha       — how imports are shared across source countries (CES shares)
#   • theta_ces   — domestic vs import share in consumption (Armington)
#   • theta_cet   — domestic vs export share in production (CET, if applicable)
#   • base_levels — calibrated price and quantity levels (QSC0, QDC0, tc0, ...)
#
print(f"Calibrating structural parameters (MODEL_VARIANT='{MODEL_VARIANT}')...")
# Calibrate across BASE_YEAR..YEAR_MAX so later diagnostics and plots
# can still inspect parameter evolution after the anchor year.
calib_years = [y for y in data["years"] if BASE_YEAR <= y <= YEAR_MAX]
yearly_params, averaged_params, params_summary = compute_yearly_params_and_avg(
    data,
    calib_years,
    elasticities=ELAS,
    avg_window=3
)

# Save plots of how calibrated parameters evolve over time
calibration_subdir = ms.validation_subdir(REGION_SET, ELASTICITY_PROFILE, stem="calibration", good=GOOD)
calibration_dir = _model_dir / calibration_subdir
os.makedirs(calibration_dir, exist_ok=True)
plot_regional_parameters_comparison(yearly_params, averaged_params, calib_years, data,
                                    output_dir=calibration_dir)

# =============================================================
# STEP 3 — VALIDATION LOOP
# =============================================================
# For each year from VALID_YEAR_MIN to VALID_YEAR_MAX, we run the trade model
# using the BASE_YEAR structural parameters.
#
# Observed physical demand is passed in as fixed tonnes (the model's tonnage closure,
# eq_tonnes), so we are testing whether the structural parameters (alpha, theta) predict
# trade flows correctly — not whether the model can forecast demand levels.

print(f"\nStarting Validation ({VALID_YEAR_MIN}–{VALID_YEAR_MAX})...")
print(f"  Fixed base-year mode: calibrated on {BASE_YEAR}, "
      f"simulating {VALID_YEAR_MIN}–{VALID_YEAR_MAX}")

regions = data["regions"]

# Fixed structural parameters: always use BASE_YEAR as anchor
if BASE_YEAR not in yearly_params:
    raise KeyError(
        f"BASE_YEAR={BASE_YEAR} is not available in calibrated yearly_params. "
        f"Available years: {sorted(yearly_params.keys())}"
    )
params_fixed_structure = yearly_params[BASE_YEAR]

results_container = {
    "fixed": {"q": [], "pe": [], "qsc": []}
}

validation_years = [y for y in data["years"] if VALID_YEAR_MIN <= y <= VALID_YEAR_MAX]

for yr in validation_years:
    print(f"  Processing Year {yr}...")

    prod_yr   = data["production"][data["production"]["t"] == yr].set_index("i")

    # Observed tonnes received per region = domestic sales of own production + imports,
    # i.e. exactly the leaf quantities the calibration fits (not consumption_qty, which
    # nets out re-exports differently). Imposed via the tonnage closure (eq_tonnes).
    received_t = (prod_yr["domestic_qty"] + prod_yr["total_import_qty"]).reindex(regions).fillna(0.0)

    drivers = {
        "exog_qdc": received_t.to_dict(),
        "green_grey_nest": ms.VALIDATION_GREEN_GREY_NEST,
        # No carbon policy in historical years. Without this, compute_carbon_policy()'s
        # defaults (carbon tax + CBAM on) pick up A_8's EU ETS prices for any year that has
        # them (2023) and apply them with the hard-coded default emission factors -- a
        # hypothetical CBAM the observed trade never faced. CBAM is gated on this flag too.
        "carbon_tax_enabled": False,
    }

    # --- Fixed: BASE_YEAR parameters throughout ---
    # export_diagnostics on the first year only: the LaTeX/PDF equation export is
    # structural (depends on the model variant/nest, not on the year's data), so
    # refreshing it once per run is enough -- doing it on every year would just
    # rewrite the same file repeatedly.
    res_fixed = solve_trade_model(
        yr, regions, params_fixed_structure, drivers, ELAS,
        export_diagnostics=(yr == validation_years[0]),
    )

    # Observed values for this year (used to assess model fit)
    obs_trade = (data["trade"][data["trade"]["t"] == yr][["i", "j", "weight"]]
                 .rename(columns={"weight": "obs_q"}))
    # Fair price comparison across variants: compare domestic producer price (pd)
    # against observed reference price for both CET and no-CET.
    obs_pe    = prod_yr.reset_index()[["i", "ref_price"]].rename(columns={"ref_price": "obs_pe"})
    obs_qsc   = prod_yr.reset_index()[["i", "prod"]].rename(columns={"prod": "obs_qsc"})

    _status = getattr(res_fixed["status"], "name", str(res_fixed["status"]))
    if _status not in ("OptimalGlobal", "OptimalLocal", "Solved", "SolvedUnique"):
        print(f"    [Warn] fixed solve abnormal: {res_fixed['status']}")

    if res_fixed["q_ij"] is not None:
        sim_q = res_fixed["q_ij"].copy().rename(columns={"quantity": "sim_q"})
        merged_q = pd.merge(sim_q, obs_trade, on=["i", "j"], how="inner")
        merged_q["t"] = yr
        results_container["fixed"]["q"].append(merged_q)

    sim_pe = res_fixed["pd"].copy().rename(columns={"price_dom": "sim_pe"})
    merged_pe = pd.merge(sim_pe, obs_pe, on="i", how="inner")
    merged_pe["t"] = yr
    results_container["fixed"]["pe"].append(merged_pe)

    sim_qsc = res_fixed["qsc"].copy().rename(columns={"production": "sim_qsc"})
    merged_qs = pd.merge(sim_qsc, obs_qsc, on="i", how="inner")
    merged_qs["t"] = yr
    results_container["fixed"]["qsc"].append(merged_qs)

# =============================================================
# STEP 4 — CONCATENATE ALL YEARS INTO SINGLE DATAFRAMES
# =============================================================
dfs = {}
for m in ["fixed"]:
    dfs[f"q_{m}"]   = pd.concat(results_container[m]["q"])   if results_container[m]["q"]   else pd.DataFrame()
    dfs[f"pe_{m}"]  = pd.concat(results_container[m]["pe"])  if results_container[m]["pe"]  else pd.DataFrame()
    dfs[f"qsc_{m}"] = pd.concat(results_container[m]["qsc"]) if results_container[m]["qsc"] else pd.DataFrame()

# =============================================================
# STEP 5 — SAVE YEAR-BY-YEAR METRICS TABLE
# =============================================================
metrics_df = _compute_metrics_table(dfs)
METRICS_FILE = output_dir / "Validation_Yearly_Metrics.csv"
metrics_df.to_csv(METRICS_FILE, index=False)
print(f"Year-by-year metrics saved to {METRICS_FILE}")

# =============================================================
# STEP 6 — SAVE VALIDATION PLOTS
# =============================================================
save_validation_plots(dfs, output_dir, variant_label=MODEL_VARIANT, base_year=BASE_YEAR)

# =============================================================
# STEP 7 — SAVE CALIBRATION CACHE
# =============================================================
# run_future_scenarios.py reads this cache to start projections from
# the BASE_YEAR parameter set.
# 
# Changes made to include further calibration years and five-year averages in the cache:
# - Saves all yearly_params (1995-2024) under CACHE_KEY_YEARLY_PARAMS
# - Saves averaged_params (3-year rolling window smoothed) under CACHE_KEY_AVERAGED_PARAMS
# - Preserves existing behavior by still saving params_base_yr (BASE_YEAR) under CACHE_KEY_PARAMS_BASE
SCENARIO_YEAR = BASE_YEAR
params_base_yr = yearly_params[SCENARIO_YEAR]

CACHE_FILE = output_dir / ms.validation_cache_filename(REGION_SET)
with open(CACHE_FILE, "wb") as fh:
    pickle.dump(
        {
            ms.CACHE_KEY_PARAMS_BASE: params_base_yr,
            ms.CACHE_KEY_YEARLY_PARAMS: yearly_params,      # All years 1995-2024
            ms.CACHE_KEY_AVERAGED_PARAMS: averaged_params,   # 3-year smoothed parameters
            ms.CACHE_KEY_REGIONS: regions,
            ms.CACHE_KEY_DFS: dfs,
            "region_set": REGION_SET,
            "good": GOOD,
            "elasticities": ELAS,                     # what the shares were calibrated at (checked by the readers)
            "elasticity_profile": ELASTICITY_PROFILE,
        },
        fh,
    )
print(f"Calibration cache saved to {CACHE_FILE}")

print("\nAll tasks completed.")

