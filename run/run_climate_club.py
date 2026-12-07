"""
run_climate_club.py -- Climate Club Agent-Based Model
====================================================================

Simulates a climate club forming around EUR's carbon-policy bundle: each
candidate region decides, round by round, whether to join (adopt EUR's carbon
price, and optionally CBAM/export-rebate) or leave, based on the payoff the
existing steel trade model predicts under each configuration. See
docs/climate_club_guide.md for the full write-up (myopic decision model, payoff
formula, caching, output locations).

This is a strictly opt-in add-on: it only runs `no_cet`/`green_grey_nest="ces"`
solves, reuses run_history_validation.py's calibration cache (with --calib-price-basis
unit_value; any other basis, including the default mix_adjusted, recalibrates --calib-year
at run time exactly as run_future_scenarios.py does, see src/calib_prices.py), and never touches
the existing run_future_scenarios.py / run_history_validation.py pipelines.

Prerequisites
    Run `run_history_validation.py` first (same as run_future_scenarios.py) to
    generate: outputs/output_no_cet/validation/full_results_cache.pkl

How to run
    python run/run_climate_club.py --target-year 2035 --club-levers cbam,export_subsidy
    python run/run_climate_club.py --payoff-indicators total,sales_revenue,producer_surplus         --indicator-aggregation majority
    python run/run_climate_club.py --game price --co2price-bound MID      # members pick their own price
    python run/run_climate_club.py --game levers --club-levers cbam       # members pick CBAM / rebate / both
    python run/run_climate_club.py --game price_levers --co2price-bound MID --club-levers cbam,export_subsidy

Games (--game)
    membership  (default) join / stay out / leave EUR's fixed bundle; join phase, then leave phase
    price       each region: join at EUR's price or one step lower/higher, move its price one
                step on --price-levels, or leave -- one simultaneous phase per round
    levers      each region: join / switch between CBAM, rebate only, CBAM + rebate (at EUR's
                price), or leave -- one simultaneous phase per round
    price_levers  both at once: join with any lever set at EUR's price or one step lower/higher;
                members move one price step and/or switch lever set in one move, or leave

Output locations
    outputs/output_no_cet/future/climate_club/cache/          per club-state solves + payoff_components.parquet
    outputs/output_no_cet/future/climate_club/trajectories/   per-run trajectory parquet + JSON summary
                                                              (climate_club/<NAME>/ with --output-subdir NAME)
    outputs/output_no_cet/future/climate_club/logs/           PATH solver log (only with --export-diagnostics)
    outputs/climate_club_run_manifest.csv                     append-only run index
"""

import argparse
import copy
import pickle
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
from projection import build_future_scenario_drivers, build_tech_supply_curve_drivers, load_raw_future_inputs, resolve_exogenous_qdc
from variants import resolve_variant
import calib_prices
from hbi_market import build_hbi_market_driver, load_hbi_market_inputs

from club import club_cache, club_policy
from club.club_decision import AGGREGATIONS, NORMALIZATIONS, DecisionCriteria, build_decision_rule
from club.club_payoff import PAYOFF_INDICATORS
from club.club_game import run_climate_club_game
from club.club_policy_game import GAMES, run_policy_game
from club.club_state import ClubState, PolicyState, RegionPolicy

MODEL_VARIANT = "no_cet"  # the only variant with per-tech CBAM/CO2 accounting the club needs


def _resolve_calib_params(cache: dict, calib_year: str, levels_idx: int):
    """Mirror run_future_scenarios.py's --calib-year resolution exactly (base / average / average-YEAR / a specific year)."""
    if calib_year == "base":
        params_base_yr = cache[ms.CACHE_KEY_PARAMS_BASE]
    elif calib_year == "average":
        params_base_yr = cache[ms.CACHE_KEY_AVERAGED_PARAMS][ms.VALID_YEAR_MAX]
    elif calib_year.startswith("average-"):
        year = int(calib_year.split("-")[1])
        params_base_yr = cache[ms.CACHE_KEY_AVERAGED_PARAMS][year]
    else:
        year = int(calib_year)
        params_base_yr = cache[ms.CACHE_KEY_YEARLY_PARAMS][year]

    if len(params_base_yr) <= levels_idx:
        raise RuntimeError(
            "Calibration cache does not contain the expected parameter tuple for "
            f"variant '{MODEL_VARIANT}' (need at least {levels_idx + 1} elements, got "
            f"{len(params_base_yr)}). Run run_history_validation.py with "
            f"MODEL_VARIANT_DEFAULT='{MODEL_VARIANT}' to regenerate it."
        )
    return params_base_yr


def _parse_csv_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


DEFAULT_PRICE_LEVELS = "20,60,LOW,MID,HIGH,MAX"


def resolve_price_ladder(levels: str, *, year: int, regions: list[str]) -> list[tuple[str, float]]:
    """--price-levels -> [(label, EUR/tCO2)] sorted by price. A level is a number or an EU ETS
    bound (LOW/MID/HIGH/MAX, EUR's price at `year`); the order of the bounds' values varies by
    year (at 2035 HIGH < MID), hence the sort. Two levels at the same price are an error."""
    ladder = []
    for item in _parse_csv_list(levels):
        if item.upper() in ms.CARBON_PRICE_BOUNDS:
            ladder.append((item.upper(), club_policy.fetch_eur_carbon_price(year, regions, bound=item.upper())))
        else:
            try:
                ladder.append((item, float(item)))
            except ValueError:
                raise ValueError(f"--price-levels entry '{item}' is neither a number nor one of "
                                 f"{list(ms.CARBON_PRICE_BOUNDS)}.") from None
    ladder.sort(key=lambda lp: lp[1])
    for (l1, p1), (l2, p2) in zip(ladder, ladder[1:]):
        if abs(p1 - p2) < 1e-9:
            raise ValueError(f"--price-levels {l1} and {l2} are both {p1:g} EUR/tCO2 at {year}.")
    if len(ladder) < 2:
        raise ValueError("--price-levels needs at least two levels.")
    return ladder


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Climate-club coalition-formation ABM on top of the steel trade model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--game", choices=["membership", *GAMES], default="membership",
        help="Which game to play: 'membership' (default; join/stay out/leave EUR's bundle), 'price' "
             "(each member picks its own CO2 price on --price-levels, one step at a time) or 'levers' "
             "(each member picks CBAM, rebate only, or CBAM + rebate at EUR's price) or 'price_levers' (both: "
             "price step and lever set in one move). See the module "
             "docstring and docs/climate_club_guide.md.",
    )
    parser.add_argument(
        "--price-levels", default=DEFAULT_PRICE_LEVELS, metavar="LEVELS",
        help="--game price / price_levers only: comma-separated price levels, numbers (EUR/tCO2) and/or EU ETS bounds "
             f"at --target-year, sorted by value (default: {DEFAULT_PRICE_LEVELS}). EUR's price "
             "(--co2price-bound, or --co2price-value) must be one of them.",
    )
    parser.add_argument("--target-year", type=int, default=2035, help="Year to solve the club game at (default: 2035).")
    parser.add_argument(
        "--calib-year", default=str(ms.FUTURE_BASE_CALIB_YEAR),
        help="Calibration year, same semantics as run_future_scenarios.py --calib-year "
             f"(default: '{ms.FUTURE_BASE_CALIB_YEAR}').",
    )
    parser.add_argument(
        "--elasticity-profile", default="default", choices=sorted(ms.ELASTICITY_PROFILES.keys()),
        help="Named elasticity profile from config/model_settings.ELASTICITY_PROFILES.",
    )
    parser.add_argument(
        "--co2price-bound", dest="co2price_bound", default=ms.CARBON_PRICE_BOUND, choices=ms.CARBON_PRICE_BOUNDS,
        help=f"EU ETS price trajectory bound (default: {ms.CARBON_PRICE_BOUND}).",
    )
    parser.add_argument(
        "--co2price-value", dest="co2price_value", type=float, default=None, metavar="EUR_T",
        help="Fixed CO2 price (EUR/tCO2) for EUR and the club members instead of an EU ETS bound. "
             "Cache keys and state keys carry it as bound 'P<value>' (e.g. bound-P40).",
    )
    parser.add_argument(
        "--region-set", choices=ms.REGION_SETS, default=ms.REGION_SET,
        help=f"Region taxonomy to run against: REMIND's 12-region (H12) mapping or ATLAS's "
             f"27-region mapping (default: {ms.REGION_SET}). Must match the region set used "
             "when the calibration cache being loaded was built (see run_history_validation.py "
             "--region-set).",
    )
    parser.add_argument(
        "--grey-supply-source",
        choices=sorted(ms.GREY_SUPPLY_SOURCES.keys()),
        default=ms.GREY_SUPPLY_SOURCE_DEFAULT,
        help="Grey/fossil steel supply-curve data source, same semantics as "
             f"run_future_scenarios.py --grey-supply-source. Default: '{ms.GREY_SUPPLY_SOURCE_DEFAULT}', "
             "which has full ATLAS coverage (27 of 27 regions). The 'gsct-YYYY' sources only "
             "cover 12 non-H12 region codes under --region-set ATLAS -- the green-grey CES nest "
             "will refuse to solve for the missing regions if one of those is selected there. "
             "'steel_iq-<scenario>' selects one of the Steel-IQ input-cost sensitivity scenarios "
             "(e.g. steel_iq-iron_ore_up10) instead of the baseline.",
        metavar="SOURCE",
    )
    parser.add_argument(
        "--scenario", default=ms.FUTURE_HBI_SCENARIOS[0],
        help=f"REMIND/demand scenario name (default: {ms.FUTURE_HBI_SCENARIOS[0]}).",
    )
    parser.add_argument(
        "--include-scrap", action="store_true",
        help="Model scrap-EAF as a third technology alongside RES/fossil in the club game "
             "(default: off, i.e. the original 2-tech green-vs-grey nest, with scrap folded "
             "into grey's 'combined' supply curve). When set, grey switches to the "
             "'fossil_unabated' route-group curve and a separate scrap-EAF curve is added, "
             "matching run_future_scenarios.py --run-model green-grey-scrap. Requires "
             "a Steel-IQ --grey-supply-source, 'steel_iq' or 'steel_iq-<scenario>' (the only "
             "sources with scrap-EAF fits).",
    )
    parser.add_argument(
        "--scrap-cap",
        action=argparse.BooleanOptionalAction,
        default=ms.SCRAP_CAP,
        help="With --include-scrap: global scrap availability cap on scrap-EAF output at the target "
        "year (A_6d, as run_future_scenarios.py --scrap-cap; default on). Capped states carry "
        "'_scap' in their cache key; --no-scrap-cap gives the uncapped model (keys of earlier "
        "uncapped scrap runs).",
    )
    parser.add_argument(
        "--hbi-market", action="store_true",
        help="Trade HBI on its own Armington market upstream of green steel, same semantics as "
             "run_future_scenarios.py --hbi-market (green steel = EAF cost + HBI bought; each region's "
             "HBI curve shared by its own green steel and its HBI exports). Producer surplus then "
             "sits on the HBI curve (see docs/climate_club_guide.md). Adds '_hbi' to every state's "
             "cache key.",
    )
    parser.add_argument(
        "--hbi-import-surcharge", type=float, default=ms.HBI_IMPORT_SURCHARGE_DEFAULT, metavar="EUR_T",
        help=f"Surcharge per t of imported HBI (default {ms.HBI_IMPORT_SURCHARGE_DEFAULT:g}); with --hbi-market.",
    )
    parser.add_argument(
        "--hbi-sigma-dom", type=float, default=None, metavar="SIGMA",
        help="HBI only: elasticity between domestic and imported HBI (default: steel's sigma_dom).",
    )
    parser.add_argument(
        "--hbi-sigma-imp", type=float, default=None, metavar="SIGMA",
        help="HBI only: elasticity between HBI import origins (default: steel's sigma_imp).",
    )
    parser.add_argument(
        "--hbi-club-tariff", type=float, default=0.0, metavar="SHARE",
        help="Extra ad-valorem tariff (e.g. 0.10 = 10%%) that club members charge on HBI imported "
             "from non-members; with --hbi-market. Adds '-ct<percent>' to the '_hbi' cache-key tag.",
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
        "--co2-int-src", dest="co2_int_src", choices=ms.CO2_INT_SOURCES, default=ms.CO2_INT_SOURCE_DEFAULT,
        help="CO2-intensity source, same semantics as run_future_scenarios.py --co2-int-src: "
             "'steel-iq' (default, Steel-IQ intensities matching the supply curves) or 'remind' "
             "(REMIND-share-weighted A_7).",
    )
    parser.add_argument(
        "--cbam-basis", dest="cbam_basis", choices=ms.CBAM_BASES, default=ms.CBAM_BASIS_DEFAULT,
        help="Emission intensity the CBAM (and export rebate) is charged on, same semantics as "
             "run_future_scenarios.py --cbam-basis: 'tech' (default, per technology, RES exempt), "
             "'import_mix' (average of each exporter's shipments to the importer) or "
             "'production_mix' (average of each exporter's production).",
    )
    parser.add_argument(
        "--cbam-import-weight", dest="cbam_import_weight", type=float, default=ms.CBAM_IMPORT_WEIGHT_DEFAULT,
        metavar="W",
        help="With --cbam-basis tech: share W in [0, 1] of the average-intensity CBAM in a blend with the "
             "per-tech one, same semantics as run_future_scenarios.py --cbam-import-weight (0 = per tech, "
             "default). Part of the cache key.",
    )
    parser.add_argument(
        "--cbam-rebate-import-weight", dest="cbam_rebate_import_weight", type=float, default=None, metavar="W_R",
        help="The export rebate's own blend weight W_R in [0, 1] (default: the same as --cbam-import-weight), "
             "same semantics as run_future_scenarios.py.",
    )
    parser.add_argument(
        "--cbam-blend-basis", dest="cbam_blend_basis", choices=ms.CBAM_BLEND_BASES,
        default=ms.CBAM_BLEND_BASIS_DEFAULT,
        help="Which average the two weights blend with: 'import_mix' (default) or 'production_mix'.",
    )
    parser.add_argument(
        "--calib-price-basis", dest="calib_price_basis", choices=ms.CALIB_PRICE_BASES,
        default=ms.CALIB_PRICE_BASIS_DEFAULT,
        help="Base-year price the demand side is calibrated at, same semantics as "
             "run_future_scenarios.py --calib-price-basis (default: mix_adjusted). Every basis but "
             "unit_value (the validation-cache params) recalibrates --calib-year at run time and is "
             "part of every state's cache key.",
    )
    parser.add_argument(
        "--price-wedge-path", dest="price_wedge_path", default=ms.PRICE_WEDGE_PATH_DEFAULT,
        help="Path of the 'mix_adjusted' supply-curve wedge, as in run_future_scenarios.py "
             "(default: constant). Ignored by the other bases.",
    )
    parser.add_argument(
        "--wedge-avg", dest="wedge_avg", action="store_true",
        help="'mix_adjusted' only: Gamma_i and G averaged over PRICE_REF_YEARS, as run_future_scenarios.py "
             "--wedge-avg. Adds '-gavg' to every state's cache key.",
    )
    parser.add_argument(
        "--wedge-lambda", dest="wedge_lambda", type=float, default=1.0, metavar="LAMBDA",
        help="'mix_adjusted' only: keep Gamma_i**LAMBDA in prices and curves, as run_future_scenarios.py "
             "--wedge-lambda (1 = default). Adds '-l<100*LAMBDA>' to every state's cache key.",
    )
    parser.add_argument(
        "--club-levers", default="cbam", help="Comma-separated optional policy levers applied to club "
        "members in addition to the carbon price itself: any of 'cbam', 'export_subsidy' (default: 'cbam').",
    )
    parser.add_argument(
        "--candidate-regions", default=None,
        help="Comma-separated candidate region codes. Default: every model region except EUR.",
    )
    parser.add_argument(
        "--initial-members", default=None,
        help="Comma-separated candidate regions that are club members at the start of the game "
             "(the status quo), or 'all' for every candidate region. EUR is always in (the fixed "
             "anchor, never leaves); every other starting member is asked in each leave phase and "
             "may leave, and may rejoin later. Default: none (only EUR).",
    )
    parser.add_argument("--rounds", type=int, default=20, help="Maximum number of join/leave rounds (default: 20).")
    parser.add_argument(
        "--decision-rule", default="deterministic", choices=["logit", "deterministic"],
        help="Decision rule (default: deterministic; before 2026-11-12 the default was logit, which at "
             "--temperature 0.5 with absolute EUR payoffs gave the same decisions).",
    )
    parser.add_argument("--temperature", type=float, default=0.5, help="Logit temperature, in the units of the payoff difference (EUR under absolute, a share "
             "under relative normalization); ignored for 'deterministic' (default: 0.5).")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for the decision rule (default: unseeded).")
    parser.add_argument(
        "--payoff-indicators", default="total",
        help="Comma-separated payoff indicators each join/stay decision is based on, any of "
             f"{', '.join(PAYOFF_INDICATORS)} (default: total). 'total' = steel sales incl. domestic "
             "carbon tax + CBAM revenue - export-rebate outlay (the v1 payoff); 'sales_revenue' = steel "
             "sales at the producer price net of carbon tax; 'producer_surplus' = sales_revenue minus "
             "the area under the supply (marginal-cost) curves; 'production' = total steel output in tonnes "
             "(a region that wants to produce as much as possible); 'production_incl_hbi' = steel plus "
             "HBI tonnes exported to other regions (= production without --hbi-market); 'consumer_surplus' = minus what the "
             "region's steel buyers pay (demand is fixed in tonnes, so only changes are meaningful); "
             "'welfare' = consumer_surplus + producer_surplus + carbon tax + CBAM - rebates; "
             "'ps_plus_carbon_revenue' = producer_surplus + carbon tax + CBAM - rebates. "
             "See docs/climate_club_guide.md.",
    )
    parser.add_argument(
        "--indicator-aggregation", default="all", choices=[a.replace("_", "-") for a in AGGREGATIONS],
        help="How several --payoff-indicators combine into one decision: 'all' (every indicator must "
             "favor joining/staying in), 'majority' (more than half, e.g. 2 of 3), or 'at-least' "
             "(at least --min-indicators). Irrelevant with one indicator (default: all).",
    )
    parser.add_argument(
        "--min-indicators", type=int, default=None,
        help="Number of indicators that must favor joining/staying in; only with --indicator-aggregation at-least.",
    )
    parser.add_argument(
        "--payoff-normalization", default="absolute", choices=list(NORMALIZATIONS),
        help="'absolute' feeds raw in/out payoffs (EUR) to the decision rule (v1 behaviour); 'relative' "
             "feeds (in - out) / |out|, so one logit --temperature means the same for every indicator "
             "(default: absolute).",
    )
    parser.add_argument(
        "--in-tolerance", dest="in_tolerance", type=float, default=0.0, metavar="T",
        help="Share T of |OUT| by which joining / staying in may be worse and still be chosen: IN is "
             "compared against OUT - T*|OUT|, in both the join and the leave phase (e.g. 0.05 = a region "
             "accepts up to 5%% less). Not for consumer_surplus/welfare, whose levels are arbitrary "
             "(default: 0).",
    )
    parser.add_argument(
        "--export-diagnostics", action="store_true",
        help="Force one solve (the initial status-quo state) to also write the LaTeX/PDF equation "
             "export and a PATH solver log file. Off by default -- every other solve in the run never "
             "does this regardless of this flag; see docs/climate_club_guide.md for why that's safe.",
    )
    parser.add_argument(
        "--full-cache", action="store_true",
        help="Cache the complete solve_trade_model() return dict per club state instead of the slim "
             "payoff-relevant subset. Larger cache files; only needed if you want a climate-club cache "
             "file loadable by existing viz tools the way future_results_cache_*.pkl is.",
    )
    parser.add_argument(
        "--output-subdir", default=None, metavar="NAME",
        help="Write this run's trajectory parquet + summary JSON to climate_club/NAME/ instead of "
             "climate_club/trajectories/, e.g. to keep one study's runs together. The solve cache "
             "and payoff_components.parquet stay shared in climate_club/cache/.",
    )
    parser.add_argument(
        "--clear-club-cache", action="store_true",
        help="Delete every cached climate-club solve before running (safe -- fully regenerable).",
    )
    return parser


def main(argv=None) -> dict:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    # Validate the decision criteria before any expensive loading.
    try:
        criteria = DecisionCriteria(
            indicators=tuple(_parse_csv_list(args.payoff_indicators)),
            aggregation=args.indicator_aggregation.replace("-", "_"),
            min_k=args.min_indicators,
            normalization=args.payoff_normalization,
            in_tolerance=args.in_tolerance,
        )
    except ValueError as exc:
        parser.error(str(exc))
    for name, w in (("--cbam-import-weight", args.cbam_import_weight),
                    ("--cbam-rebate-import-weight", args.cbam_rebate_import_weight)):
        if w is not None and not 0.0 <= w <= 1.0:
            parser.error(f"{name} must be in [0, 1]")
        if w and args.cbam_basis != "tech":
            parser.error(f"{name} blends the per-tech and an average CBAM; it needs --cbam-basis tech")
    if args.hbi_import_surcharge < 0:
        parser.error("--hbi-import-surcharge must be >= 0")
    for name, v in (("--hbi-sigma-dom", args.hbi_sigma_dom), ("--hbi-sigma-imp", args.hbi_sigma_imp)):
        if v is not None and v <= 1.0:
            parser.error(f"{name} must be > 1")
    if not args.hbi_market and (args.hbi_sigma_dom is not None or args.hbi_sigma_imp is not None
                                or args.hbi_import_surcharge != ms.HBI_IMPORT_SURCHARGE_DEFAULT):
        parser.error("--hbi-import-surcharge / --hbi-sigma-dom / --hbi-sigma-imp need --hbi-market")
    # Read by hbi_market.build_hbi_market_driver below.
    ms.HBI_IMPORT_SURCHARGE = args.hbi_import_surcharge
    ms.HBI_SIGMA_DOM = args.hbi_sigma_dom
    ms.HBI_SIGMA_IMP = args.hbi_sigma_imp
    if args.hbi_club_tariff and not args.hbi_market:
        parser.error("--hbi-club-tariff needs --hbi-market")
    if args.hbi_club_tariff < 0:
        parser.error("--hbi-club-tariff must be >= 0")
    if args.hbi_alpha != "equal" and not args.hbi_market:
        parser.error("--hbi-alpha needs --hbi-market")
    ms.HBI_ALPHA_MODE = args.hbi_alpha

    # Set the process-wide region-set default from the CLI flag; compute_carbon_policy()
    # and other callers that don't receive an explicit region_set fall back to
    # ms.REGION_SET (see run_future_scenarios.py for the same pattern).
    ms.REGION_SET = args.region_set
    ms.CO2_INT_SOURCE = args.co2_int_src
    calib_prices.wedge_factor(args.price_wedge_path, 2030, 2022)  # fail early on a malformed path
    ms.CALIB_PRICE_BASIS = args.calib_price_basis
    ms.PRICE_WEDGE_PATH = args.price_wedge_path
    if (args.wedge_avg or args.wedge_lambda != 1.0) and args.calib_price_basis != "mix_adjusted":
        parser.error("--wedge-avg / --wedge-lambda need --calib-price-basis mix_adjusted")
    if not 0.0 <= args.wedge_lambda <= 1.0:
        parser.error("--wedge-lambda must be in [0, 1]")
    ms.CALIB_WEDGE_AVG = args.wedge_avg
    ms.CALIB_WEDGE_LAMBDA = args.wedge_lambda
    if args.calib_price_basis != "unit_value" and not str(args.calib_year).isdigit():
        parser.error(f"--calib-price-basis {args.calib_price_basis} needs a specific --calib-year, "
                     f"not '{args.calib_year}'.")

    variant = resolve_variant(MODEL_VARIANT)
    levels_idx = variant.levels_idx
    model_dir = ms.model_output_root(MODEL_VARIANT)
    club_dir = model_dir / "future" / "climate_club"

    if args.clear_club_cache:
        removed = club_cache.clear_cache(MODEL_VARIANT)
        print(f"Cleared climate-club cache: {removed} file(s) removed.")

    # --- Load calibration (reuses run_history_validation.py's cache; never recalibrates here) ---
    cache_filename = ms.validation_cache_filename(args.region_set)
    validation_dir = model_dir / ms.validation_subdir(args.region_set, args.elasticity_profile)
    cache_path = validation_dir / cache_filename
    if not cache_path.exists() and ms.calibration_profile(args.elasticity_profile) == "default":
        cache_path = (model_dir / "future") / cache_filename  # legacy location
    if not cache_path.exists():
        raise FileNotFoundError(
            f"No calibration cache found at {validation_dir / cache_filename}. "
            f"Run `python run/run_history_validation.py --region-set {args.region_set} "
            f"--elasticity-profile {args.elasticity_profile}` first "
            f"(with MODEL_VARIANT_DEFAULT='{MODEL_VARIANT}')."
        )
    print(f"Loading calibration cache from {cache_path} ...")
    with open(cache_path, "rb") as fh:
        calib_cache = pickle.load(fh)
    cached_region_set = calib_cache.get("region_set", "REMIND")
    if cached_region_set != args.region_set:
        print(
            f"[WARN] --region-set={args.region_set} but the loaded cache was built with "
            f"region_set={cached_region_set} ({cache_path}). Re-run run_history_validation.py "
            f"--region-set {args.region_set} first."
        )
    ms.check_calibration_elasticities(calib_cache, ms.ELASTICITY_PROFILES[args.elasticity_profile], cache_path)

    params_base_yr = _resolve_calib_params(calib_cache, args.calib_year, levels_idx)
    regions = calib_cache[ms.CACHE_KEY_REGIONS]
    print(f"Model regions ({len(regions)}): {sorted(regions)}")

    # --- Demand/supply drivers for the target year (same helpers run_future_scenarios.py uses) ---
    raw_inputs = load_raw_future_inputs(
        grey_supply_source=args.grey_supply_source, region_set=args.region_set, include_scrap=args.include_scrap,
    )

    # --- Calibration price basis (R3 experiment): recalibrate as run_future_scenarios.py does ---
    price_wedge = {}
    if args.calib_price_basis != "unit_value":
        recal = calib_prices.recalibrate(
            args.calib_price_basis, calib_year=int(args.calib_year), region_set=args.region_set,
            regions=regions, elasticities=ms.ELASTICITY_PROFILES[args.elasticity_profile],
            variant=MODEL_VARIANT, grey_fits=raw_inputs.grey_exp_curve_fits,
        )
        params_base_yr = recal.params
        if args.calib_price_basis == "mix_adjusted":
            price_wedge = calib_prices.wedge_for_year(recal.wedge, args.target_year, int(args.calib_year))
        print(f"Recalibrated {args.calib_year} at '{args.calib_price_basis}' prices:")
        print(recal.diagnostics[["unit_value", "ref_price", "wedge"]].round(3).to_string())
    base_levels_base_yr = params_base_yr[levels_idx]
    struct_params = tuple(p.copy() if hasattr(p, "copy") else p for p in params_base_yr[:levels_idx])
    params = struct_params + (copy.deepcopy(base_levels_base_yr),)
    scenario_drivers = build_future_scenario_drivers(raw_inputs, regions, [args.scenario])
    driver_qdc = scenario_drivers.demand_by_scenario[args.scenario]
    exog_qdc = resolve_exogenous_qdc(driver_qdc, args.target_year, regions)
    # base_levels_base_yr / eta_s feed the elasticity fallback for any region with no
    # fitted supply curve at all (e.g. the documented CAM gap) -- see
    # build_tech_supply_curve_drivers()'s docstring in src/projection.py.
    _eta_fallback = ms.ELASTICITY_PROFILES[args.elasticity_profile].get("eta_s")
    grey_curves_for_solve = raw_inputs.grey_exp_curve_fits_3tech if args.include_scrap else raw_inputs.grey_exp_curve_fits
    supply_curves_by_tech = build_tech_supply_curve_drivers(
        raw_inputs.hbi_exp_curve_fits, grey_curves_for_solve, regions, year=args.target_year,
        base_levels=base_levels_base_yr, eta_fallback=_eta_fallback,
        scrap_curves=raw_inputs.scrap_exp_curve_fits if args.include_scrap else None,
    )
    # "mix_adjusted": every technology's curve of region i scaled by Gamma_i (carbon on top).
    supply_curves_by_tech = calib_prices.apply_price_wedge(supply_curves_by_tech, price_wedge)

    base_drivers = club_policy.build_base_drivers(
        scenario=args.scenario, exog_qdc=exog_qdc, supply_curves_by_tech=supply_curves_by_tech,
        # Same include_scrap selection as grey_curves_for_solve, so each EF matches its curve.
        emission_factor=raw_inputs.grey_ef_3tech if args.include_scrap else raw_inputs.grey_ef,
        emission_factor_scrap=raw_inputs.scrap_ef if args.include_scrap else None,
        grey_supply_source=args.grey_supply_source, co2_int_source=args.co2_int_src,
        region_set=args.region_set, cbam_basis=args.cbam_basis,
        cbam_import_weight=args.cbam_import_weight, cbam_rebate_import_weight=args.cbam_rebate_import_weight,
        cbam_blend_basis=args.cbam_blend_basis,
    )
    # Recorded for the solve cache key only (club_cache.supply_tag); not read by the solver.
    base_drivers["calib_price_tag"] = ms.calib_price_key_tag(args.calib_price_basis, args.price_wedge_path,
                                                             args.wedge_avg, args.wedge_lambda)
    if args.include_scrap and args.scrap_cap:
        # Global scrap cap (Mt of scrap-EAF steel) at the target year, as in the future runs;
        # the solver adds a world scarcity rent to the scrap price when it binds.
        caps = ms.scrap_cap_by_year(args.region_set)
        if args.target_year not in caps:
            parser.error(f"No global scrap cap (A_6d) for --target-year {args.target_year}.")
        base_drivers["scrap_cap_Mt"] = caps[args.target_year]
        print(
            f"Global scrap cap at {args.target_year}: {caps[args.target_year]:,.0f} Mt scrap-EAF steel."
        )
    if args.hbi_market:
        # Same inputs as run_future_scenarios.py --hbi-market: HBI curves and EAF cost at the
        # target year (scaled by the same price wedge), DRI trade costs at --calib-year.
        hbi_inputs = load_hbi_market_inputs(args.region_set, regions, args.calib_year)
        base_drivers["hbi_market"] = build_hbi_market_driver(hbi_inputs, regions, args.target_year,
                                                             price_wedge=price_wedge or None)
        if args.hbi_club_tariff:
            base_drivers["hbi_market"]["club_tariff"] = args.hbi_club_tariff
        tct = hbi_inputs.trade_cost_table
        print(f"HBI market on: DRI trade costs from {hbi_inputs.trade_cost_years} (median {tct['tc'].median():.3f}), "
              f"import surcharge {ms.HBI_IMPORT_SURCHARGE:g} EUR/t, HBI sigma_dom "
              f"{args.hbi_sigma_dom or 'steel'}, sigma_imp {args.hbi_sigma_imp or 'steel'}.")
    if args.co2price_value is not None:
        # The club always overrides the parquet lookup (carbon_price_override), so the bound
        # string only labels the cache key; P<value> keeps fixed-price solves apart.
        if args.co2price_value < 0:
            parser.error("--co2price-value must be >= 0.")
        eur_carbon_price = float(args.co2price_value)
        args.co2price_bound = f"P{args.co2price_value:g}"
    else:
        eur_carbon_price = club_policy.fetch_eur_carbon_price(args.target_year, regions, bound=args.co2price_bound)
    print(f"EUR carbon price at {args.target_year} ({args.co2price_bound}): {eur_carbon_price:.2f} EUR/tCO2")
    price_ladder = None
    if args.game in ("price", "price_levers"):
        try:
            labelled = resolve_price_ladder(args.price_levels, year=args.target_year, regions=regions)
        except ValueError as exc:
            parser.error(str(exc))
        if not any(abs(p - eur_carbon_price) < 1e-9 for _, p in labelled):
            parser.error(f"EUR's price {eur_carbon_price:g} is not on --price-levels "
                         f"({', '.join(f'{l}={p:g}' for l, p in labelled)}).")
        price_ladder = [p for _, p in labelled]
        print("Price ladder: " + " < ".join(f"{p:g}" if l == f"{p:g}" or l.replace(".", "", 1).isdigit() else f"{l} {p:g}" for l, p in labelled))
    elif args.price_levels != DEFAULT_PRICE_LEVELS:
        parser.error("--price-levels needs --game price or price_levers")

    # --- Club configuration ---
    candidate_regions = _parse_csv_list(args.candidate_regions) or [r for r in regions if r != "EUR"]
    levers = _parse_csv_list(args.club_levers)
    if args.initial_members and args.initial_members.strip().lower() == "all":
        initial_members = list(candidate_regions)
    else:
        initial_members = [r for r in _parse_csv_list(args.initial_members) if r != "EUR"]
    bad = [r for r in initial_members if r not in candidate_regions]
    if bad:
        raise ValueError(f"--initial-members {bad} are not candidate regions ({candidate_regions}).")
    initial_state = ClubState(
        members=frozenset(initial_members), cbam_enabled=("cbam" in levers),
        export_subsidy_enabled=("export_subsidy" in levers),
    )
    print(f"Starting club: EUR + {sorted(initial_members) or '(nobody else)'}")
    decision_rule = build_decision_rule(args.decision_rule, temperature=args.temperature)
    print(f"Decision criteria: {criteria.as_dict()}")
    elasticities = copy.deepcopy(ms.ELASTICITY_PROFILES[args.elasticity_profile])

    if args.export_diagnostics:
        print("Forcing one diagnostics export (initial status-quo state) ...")
        initial_drivers = club_policy.build_club_drivers(
            initial_state, base_drivers=base_drivers, eur_carbon_price=eur_carbon_price,
            carbon_price_bound=args.co2price_bound, regions=regions,
        )
        club_cache.run_or_load_solve(
            year=args.target_year, regions=regions, params=params, drivers=initial_drivers, elasticities=elasticities,
            variant=MODEL_VARIANT, club_state=initial_state, scenario=args.scenario, calib_year=args.calib_year,
            carbon_price_bound=args.co2price_bound, full_cache=args.full_cache, force_recompute=True,
            export_diagnostics=True, log_dir=club_dir / "logs", verbose=True,
        )

    trajectory_dir = club_dir / (args.output_subdir or "trajectories")
    if args.game == "membership":
        result = run_climate_club_game(
            year=args.target_year, regions=regions, candidate_regions=candidate_regions, params=params,
            base_drivers=base_drivers, eur_carbon_price=eur_carbon_price, carbon_price_bound=args.co2price_bound,
            variant=MODEL_VARIANT, scenario=args.scenario, calib_year=args.calib_year, elasticities=elasticities,
            initial_state=initial_state, decision_rule=decision_rule, rounds=args.rounds, seed=args.seed,
            full_cache=args.full_cache, trajectory_dir=trajectory_dir, criteria=criteria,
        )
    else:
        # Starting members hold EUR's policy, so the initial state is the membership game's.
        anchor = RegionPolicy(price=eur_carbon_price, cbam=initial_state.cbam_enabled,
                              rebate=initial_state.export_subsidy_enabled)
        result = run_policy_game(
            game=args.game, year=args.target_year, regions=regions, candidate_regions=candidate_regions,
            params=params, base_drivers=base_drivers, anchor=anchor, carbon_price_bound=args.co2price_bound,
            variant=MODEL_VARIANT, scenario=args.scenario, calib_year=args.calib_year, elasticities=elasticities,
            initial_state=PolicyState(anchor=anchor, policies=tuple((r, anchor) for r in initial_members)),
            decision_rule=decision_rule, rounds=args.rounds, price_ladder=price_ladder, seed=args.seed,
            full_cache=args.full_cache, trajectory_dir=trajectory_dir, criteria=criteria,
        )

    print(f"\nRun {result['run_id']} finished after {result['rounds_run']} round(s).")
    print(f"  Final club members: {sorted(result['final_state'].members) or '(none)'}")
    if args.game != "membership":
        print(f"  Final policies: {result['final_state'].describe()}")
    print(f"  Stopped early (converged/cycle): {result['stopped_early']} (round {result['cycle_at_round']})")
    if result["end"] == "cycle":
        def _show(st):
            return st.describe() if args.game != "membership" else (",".join(st.sorted_members()) or "(none)")
        print(f"  Ended in a loop of {len(result['cycle_states'])} states (world steel CO2, Mt/yr):")
        for st, co2 in result["cycle_states"]:
            tags = [t for t, hit in (("final", st == result["final_state"]),
                                     ("loop cut here", st == result["loop_cut_state"])) if hit]
            print(f"    {co2:9.1f}  {_show(st)}" + (f"   <- {', '.join(tags)}" if tags else ""))
        if result["cycle_resolution"] == "lowest_co2":
            print("  Final state = the loop state with the lowest world steel CO2 emissions.")
        else:
            print("  Not every loop state has CO2 emissions: final state = where the loop was cut.")
    print(f"  Trajectory: {result['trajectory_path']}")
    print(f"  Summary:    {result['summary_path']}")
    print(f"  Payoff components table: {result['payoff_components_path']}")

    summary = club_cache.cache_summary(MODEL_VARIANT)
    print(f"  Climate-club cache: {summary['file_count']} file(s), {summary['total_bytes'] / 1e6:.2f} MB, at {summary['cache_dir']}")

    return result


if __name__ == "__main__":
    main()
