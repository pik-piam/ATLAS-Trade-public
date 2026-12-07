"""
run/check_elasticity_calibyear_grid.py — Elasticity x calib-year cache coverage check
=======================================================================================

Read-only diagnostic: enumerates the full crossover grid of calib-year x elasticity-profile
(every key in ELASTICITY_PROFILES, config/model_settings.py) at both export-subsidy states,
and reports which future_results_cache_*.pkl files already exist for the standard
green-grey/PkBudg1000/year=2035 configuration. Never runs the model.

Usage:
    pixi run python run/check_elasticity_calibyear_grid.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import model_settings as ms
from viz_sweep_common import default_calib_year_sweep, resolve_cache_path

CACHE_DIR = ms.model_output_root(ms.MODEL_VARIANT_DEFAULT) / "future" / "green_grey" / "cache"
OUTPUT_CSV = CACHE_DIR.parent / "policy_sensitivity" / "elasticity_calibyear_grid_status.csv"

RUN_MODEL = "green-grey"
CO2PRICE_MODE = "all"
ALPHA_GREEN = "historic"
GREEN_GREY_SHARE_MODE = "fixed"
SCENARIO_PKBUDG = "1000"
YEAR = 2035
CALIB_YEAR_START = 2018
CALIB_YEAR_END = 2024


def main() -> None:
    calib_years = default_calib_year_sweep(CALIB_YEAR_START, CALIB_YEAR_END, True)
    profiles = sorted(ms.ELASTICITY_PROFILES.keys())

    rows = []
    counts = {False: [0, 0], True: [0, 0]}  # export_subsidy -> [present, missing]
    for calib_year in calib_years:
        for profile in profiles:
            for export_subsidy in (False, True):
                cache_path = resolve_cache_path(
                    CACHE_DIR, calib_year, profile,
                    run_model=RUN_MODEL, co2price_mode=CO2PRICE_MODE, alpha_green=ALPHA_GREEN,
                    green_grey_share_mode=GREEN_GREY_SHARE_MODE, projection_years=[YEAR],
                    export_subsidy=export_subsidy, export_subsidy_pct=1.0, scenario_pkbudg=SCENARIO_PKBUDG,
                )
                present = cache_path.exists()
                counts[export_subsidy][0 if present else 1] += 1
                rows.append({
                    "calib_year": calib_year,
                    "elasticity_profile": profile,
                    "export_subsidy": export_subsidy,
                    "status": "cached" if present else "missing",
                    "cache_filename": cache_path.name,
                })

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["calib_year", "elasticity_profile", "export_subsidy", "status", "cache_filename"]
        )
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    print(
        f"Grid: {len(calib_years)} calib-years x {len(profiles)} elasticity-profiles "
        f"x 2 export-subsidy states = {total} cells"
    )
    for export_subsidy in (False, True):
        present, missing = counts[export_subsidy]
        label = "export-subsidy" if export_subsidy else "no export-subsidy"
        print(f"  {label}: {present} cached, {missing} missing (of {present + missing})")
    print(f"Total: {sum(c[0] for c in counts.values())} cached, {sum(c[1] for c in counts.values())} missing")
    print(f"Saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
