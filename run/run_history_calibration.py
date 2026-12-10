"""
Calibrate the ATLAS trade model from CALIB_YEAR_MIN to CALIB_YEAR_MAX.
Runs on the good selected with --good (steel or plastics).
================================================================================
Calibrates the Armington-CES share parameters for every year (and their rolling
average) and saves parameter plots, as a visual check on parameter stability
over time. The calibration that future runs use is stored by
run_history_validation.py; this script only plots it.

Outputs:
  outputs/output_no_cet/calibration[_<region set>][_<good>]/ — yearly and averaged
                                                              parameter plots
"""

import argparse
import sys
import os
import pandas as pd
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import definitions as defs
from config import model_settings as ms
from processing import load_and_process_data
import parameters
import viz_calibration as vzc

# =============================================================
# CLI
# =============================================================
_parser = argparse.ArgumentParser(description="Calibrate trade model from CALIB_YEAR_MIN to CALIB_YEAR_MAX.")
_parser.add_argument(
    "--region-set", choices=ms.REGION_SETS, default=ms.REGION_SET,
    help=f"Region taxonomy to calibrate against: REMIND's 12-region (H12) mapping or "
         f"ATLAS's 27-region mapping (default: {ms.REGION_SET}).",
)
_parser.add_argument(
    "--good", choices=ms.GOODS, default=ms.GOOD,
    help=f"Traded good to calibrate: 'steel' or 'plastics' (primary_plastics composite; "
         f"REMIND region set only). Default: {ms.GOOD}.",
)
args = _parser.parse_args()

# =============================================================
# CONFIGURATION
# =============================================================
REGION_SET = args.region_set
GOOD = args.good
# Process-wide default so downstream modules (e.g. the viz layer's labels) follow
# the good being run, mirroring how REGION_SET is handled.
ms.GOOD = GOOD
ms.check_region_set_for_good(REGION_SET, GOOD)
TRADE_CATEGORY = ms.good_setting("TRADE_CATEGORY", GOOD)
PROD_CATEGORY = ms.good_setting("PROD_CATEGORY", GOOD)
YEAR_MIN = ms.CALIB_YEAR_MIN
YEAR_MAX = ms.CALIB_YEAR_MAX
AVG_WIN = ms.AVG_WIN                  # rolling window for smoothing calibrated params
ELAS = ms.elasticities_for(GOOD)      # copy so local mutations don't affect ms


# =============================================================
# STEP 1 — LOAD AND PROCESS DATA
# =============================================================
print(f"Loading parquet data ({YEAR_MIN}–{YEAR_MAX})...")
print(f"  Good           : {GOOD}")
print(f"  Region set     : {REGION_SET}")
print(f"  Trade category : {TRADE_CATEGORY}")
print(f"  Production cat : {PROD_CATEGORY}")

df_prod_raw = pd.read_parquet(ms.model_input_path(ms.region_set_file("A4", REGION_SET, GOOD)))
df_trade_raw = pd.read_parquet(ms.model_input_path(ms.region_set_file("A3F", REGION_SET, GOOD)))

data_dict = load_and_process_data(
    df_prod_raw,
    df_trade_raw,
    year_min=YEAR_MIN,
    year_max=YEAR_MAX,
    trade_category=TRADE_CATEGORY,
    prod_category=PROD_CATEGORY,
    include_tariffs_in_tc=getattr(ms, "INCLUDE_TARIFFS_IN_TC", False),
)

years   = data_dict["years"]
regions = data_dict["regions"]
print(f"  Regions ({len(regions)}): {regions}")
print(f"  Years   ({len(years)}): {years[0]}–{years[-1]}")

# Respect a preferred region ordering (defined in definitions.ALL_REGIONS_ORDER if present)
# so that plot colours are consistent across scripts and runs.
_regions_pref = getattr(defs, "ALL_REGIONS_ORDER", regions)
regions_ordered = [r for r in _regions_pref if r in regions]
if not regions_ordered:
    regions_ordered = regions
colors = vzc.build_region_colors(regions_ordered)


# =============================================================
# STEP 2 — CALIBRATION
# =============================================================
print(f"\n{'='*60}")
print(f"Running calibration ({YEAR_MIN}–{YEAR_MAX})...")
print(f"{'='*60}")

output_subdir = "calibration" if REGION_SET == "REMIND" else f"calibration_{REGION_SET}"
if GOOD != "steel":
    output_subdir = f"{output_subdir}_{GOOD}"
output_dir = ms.model_output_root() / output_subdir
os.makedirs(output_dir, exist_ok=True)

yearly_params, averaged_params, summary = parameters.compute_yearly_params_and_avg(
    data_dict, years, elasticities=ELAS, avg_window=AVG_WIN
)
print("Calibration complete.")
print(summary.to_string(index=False))

print(f"\nSaving plots to {output_dir} ...")
parameters.plot_regional_parameters_comparison(
    yearly_params, averaged_params, years, data_dict, output_dir=str(output_dir)
)
vzc.save_summary_plots(
    yearly_params,
    averaged_params,
    years,
    regions_ordered,
    colors,
    output_dir=output_dir,
    trade_category=TRADE_CATEGORY,
    prod_category=PROD_CATEGORY,
    year_min=YEAR_MIN,
    data_dict=data_dict,
)

# =============================================================
# DONE
# =============================================================
print(f"\n{'='*60}")
print("All done.")
