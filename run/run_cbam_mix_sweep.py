"""
run_cbam_mix_sweep.py — Future runs across blends of the per-tech and the import-average CBAM
=============================================================================

What this script does:
  Runs run_future_scenarios.py once per import-average CBAM weight w (--cbam-import-weight,
  with --cbam-basis tech): every tonne of tech e shipped i -> j pays
  gap * [(1 - w) * ef_e,i + w * ef_imp,ij], the export rebate blended the same way. w = 0 is
  the per-tech CBAM, w = 1 the import-average one (= --cbam-basis import_mix). Each run is a
  full "--co2price all --export-subsidy" bundle for one projection year (NO_CO2PRICE,
  DOMESTIC_CO2PRICE(+EXPORTSUBSIDY100), CBAM, CBAM_EXPORTSUBSIDY100), so every cache carries
  its own DOMESTIC reference. Weights whose cache already exists are skipped (--rerun to
  recompute). Plot the result with run/plot_cbam_mix_sweep.py.

How to run:
  python run/run_cbam_mix_sweep.py                       # 2035, w = 0, 0.1, ..., 1
  python run/run_cbam_mix_sweep.py --weights 0,0.5,1 --year 2050
  python run/run_cbam_mix_sweep.py -n                    # list the runs, run nothing
  python run/run_cbam_mix_sweep.py --weights 0,0.2,0.4,0.6,0.8,1 --rebate-weights 0,0.2,0.4,0.6,0.8,1
      # grid of CBAM weight w x export-rebate weight w_r (--cbam-rebate-import-weight); the
      # equal-weight cases are the 1-D sweep's caches and are reused
  python run/run_cbam_mix_sweep.py --blend-basis production_mix   # blend with the production average

Inputs / outputs:
  The usual future-run inputs; one cache per weight in
  outputs/<variant>/future/<bundle>/cache/, keys tagged "_cbam-impw<pct>" (none for w = 0).
"""

import argparse
import subprocess
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "run"))

from config import model_settings as ms  # noqa: E402

BUNDLES = {"green-grey": "green_grey", "green-grey-scrap": "green_grey_scrap"}
DEFAULT_WEIGHTS = [round(k / 10, 2) for k in range(11)]


def parse_weights(text: str) -> list[float]:
    weights = sorted({round(float(w), 4) for w in text.split(",") if w.strip()})
    if not weights or any(not 0.0 <= w <= 1.0 for w in weights):
        raise argparse.ArgumentTypeError("--weights must be comma-separated values in [0, 1]")
    return weights


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Run configuration shared by the sweep and its plot script (they must agree on it to
    find the same caches)."""
    parser.add_argument("--run-model", choices=sorted(BUNDLES), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--weights", type=parse_weights, default=DEFAULT_WEIGHTS,
                        help="Comma-separated import-average weights in [0, 1] (default 0, 0.1, ..., 1).")
    parser.add_argument("--rebate-weights", type=parse_weights, default=None,
                        help="Comma-separated import-average weights of the export rebate. Given, the "
                             "sweep is the grid --weights x --rebate-weights (the CBAM weight w, the "
                             "rebate weight w_r); default: none, w_r = w (the 1-D sweep).")
    parser.add_argument("--blend-basis", choices=ms.CBAM_BLEND_BASES, default=ms.CBAM_BLEND_BASIS_DEFAULT,
                        help="Average the weights blend the per-tech CBAM/rebate with (run_future_scenarios.py "
                             "--cbam-blend-basis): import_mix (default) or production_mix.")
    parser.add_argument("--calib-year", default=str(ms.FUTURE_BASE_CALIB_YEAR))
    parser.add_argument("--elasticity-profile", default="default", choices=sorted(ms.ELASTICITY_PROFILES))
    parser.add_argument("--co2price-bound", default=ms.CARBON_PRICE_BOUND, choices=ms.CARBON_PRICE_BOUNDS)
    parser.add_argument("--calib-price-basis", default=ms.CALIB_PRICE_BASIS_DEFAULT, choices=ms.CALIB_PRICE_BASES)
    parser.add_argument("--price-wedge-path", default=ms.PRICE_WEDGE_PATH_DEFAULT)


def sweep_points(args) -> list[tuple[float, float]]:
    """(CBAM weight, rebate weight) pairs: the grid if --rebate-weights is given, else w_r = w."""
    if args.rebate_weights is None:
        return [(w, w) for w in args.weights]
    return [(w, w_r) for w in args.weights for w_r in args.rebate_weights]


def sweep_cache_path(weight: float, args, rebate_weight: float | None = None) -> Path:
    """Cache run_future_scenarios.py writes for this weight (and rebate weight, default: the
    same) and configuration. Equal weights give the 1-D sweep's cache, so grids reuse it."""
    import run_future_scenarios as rfs

    ms.CBAM_BASIS = "tech"
    ms.CBAM_IMPORT_WEIGHT = weight
    ms.CBAM_REBATE_IMPORT_WEIGHT = rebate_weight
    ms.CBAM_BLEND_BASIS = args.blend_basis
    ms.CALIB_PRICE_BASIS = args.calib_price_basis
    ms.PRICE_WEDGE_PATH = args.price_wedge_path
    key = rfs._get_human_cache_key(
        args.run_model, "all", "historic", ms.GREEN_GREY_SHARE_MODE, [args.year],
        True, 1.0, "1000", args.calib_year, ms.ELASTICITY_PROFILES[args.elasticity_profile],
        args.co2price_bound, None,
    )
    return ms.model_output_root(ms.MODEL_VARIANT_DEFAULT) / "future" / BUNDLES[args.run_model] / "cache" / f"{key}.pkl"


def run_command(weight: float, args, rebate_weight: float | None = None) -> list[str]:
    extra = [] if rebate_weight is None or rebate_weight == weight else ["--cbam-rebate-import-weight", f"{rebate_weight:g}"]
    return [
        sys.executable, str(_root / "run" / "run_future_scenarios.py"),
        "--run-model", args.run_model, "--projection-years", str(args.year),
        "--co2price", "all", "--export-subsidy", "--export-subsidy-pct", "1.0",
        "--alpha-green", "historic", "--green-grey-share-mode", ms.GREEN_GREY_SHARE_MODE,
        "--scenario-PkBudg", "1000", "--calib-year", args.calib_year,
        "--elasticity-profile", args.elasticity_profile, "--co2price-bound", args.co2price_bound,
        "--calib-price-basis", args.calib_price_basis, "--price-wedge-path", args.price_wedge_path,
        "--cbam-basis", "tech", "--cbam-import-weight", f"{weight:g}", "--cbam-blend-basis", args.blend_basis,
        "--model",
    ] + extra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--rerun", action="store_true", help="Recompute weights whose cache already exists.")
    parser.add_argument("-n", "--dry-run", action="store_true", help="List the runs and their caches, run nothing.")
    args = parser.parse_args()

    import run_future_scenarios as rfs

    failed = []
    points = sweep_points(args)
    for w, w_r in points:
        path = sweep_cache_path(w, args, w_r)
        exists = rfs._cache_exists(path)
        action = "skip (cache exists)" if exists and not args.rerun else "run"
        print(f"w={w:<4g} w_r={w_r:<4g} {action:20} {path.name}", flush=True)
        if args.dry_run or action != "run":
            continue
        result = subprocess.run(run_command(w, args, w_r), cwd=_root)
        if result.returncode != 0 or not rfs._cache_exists(path):
            print(f"  [ERROR] w={w:g} w_r={w_r:g}: run_future_scenarios.py exited {result.returncode}; "
                  f"expected cache {path.name}")
            failed.append((w, w_r))
    if failed:
        raise SystemExit(f"Failed weights: {failed}")


if __name__ == "__main__":
    main()
