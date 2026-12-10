"""Tests for the Steel-IQ scenario sources of --grey-supply-source ("steel_iq-<scenario>").

Covers the source registry / resolvers in config/model_settings.py and the scenario filter
in src/projection.py's grey supply-curve loader. Tests that read the real A_11d parquet
files skip when the DVC-pulled model inputs aren't present.
"""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root))

from config import model_settings as ms
from projection import (
    _load_grey_exp_supply_fits,
    build_grey_exp_supply_curve_driver,
    load_raw_future_inputs,
)

_BASELINE_FILE = ms.model_input_path(ms.GREY_SUPPLY_SOURCES["steel_iq"][0])
needs_data = pytest.mark.skipif(not _BASELINE_FILE.exists(), reason="A_11d model inputs not available")

SCENARIO = ms.STEEL_IQ_SCENARIOS[0]


def test_scenario_resolution():
    assert ms.resolve_grey_supply_scenario("steel_iq") == ms.STEEL_IQ_BASELINE_SCENARIO
    assert ms.resolve_grey_supply_scenario("steel_iq-iron_ore_up10") == "iron_ore_up10"
    # GSCT files have no scenario dimension -- the baseline value is moot but must not raise.
    assert ms.resolve_grey_supply_scenario("gsct-2021") == ms.STEEL_IQ_BASELINE_SCENARIO


@pytest.mark.parametrize("region_set", ["REMIND", "ATLAS"])
def test_scenario_sources_follow_steel_iq_route_group_logic(region_set):
    src = "steel_iq-coking_coal_and_coal_up20"
    combined, _ = ms.resolve_grey_supply_file(src, region_set, scrap_active=False)
    fossil, _ = ms.resolve_grey_supply_file(src, region_set, scrap_active=True)
    assert combined == ms.resolve_grey_supply_file("steel_iq", region_set, scrap_active=False)[0]
    assert combined.endswith("_combined.parquet")
    assert fossil == combined.replace("_combined.parquet", "_fossil_unabated.parquet")
    # Scrap has a single file shared by "steel_iq" and every scenario variant.
    assert ms.resolve_scrap_supply_file(src, region_set) == ms.resolve_scrap_supply_file("steel_iq", region_set)
    # GSCT: no route-group swap, no scrap equivalent.
    assert ms.resolve_grey_supply_file("gsct-2021", region_set, scrap_active=True) == ms.resolve_grey_supply_file(
        "gsct-2021", region_set, scrap_active=False
    )
    with pytest.raises(ValueError, match="Scrap-EAF has no supply-curve data"):
        ms.resolve_scrap_supply_file("gsct-2021", region_set)


def test_sweep_sources_are_registered_in_every_region_set():
    assert ms.GREY_SUPPLY_SWEEP_SOURCES
    assert ms.GREY_SUPPLY_SOURCE_DEFAULT not in ms.GREY_SUPPLY_SWEEP_SOURCES
    for region_set, sources in ms.GREY_SUPPLY_SOURCES_BY_REGION_SET.items():
        missing = [s for s in ms.GREY_SUPPLY_SWEEP_SOURCES if s not in sources]
        assert not missing, f"{region_set}: sweep sources not registered: {missing}"


@pytest.mark.parametrize("region_set", ["REMIND", "ATLAS"])
def test_total_curve_only_for_single_fossil_green_grey(region_set):
    src = "steel_iq-coking_coal_and_coal_up20"
    total, _ = ms.resolve_grey_supply_file(src, region_set, total=True)
    assert total == ms.resolve_grey_supply_file(src, region_set)[0].replace("_combined.parquet", "_total.parquet")
    with pytest.raises(ValueError, match="only defined for 2-tech"):
        ms.resolve_grey_supply_file(src, region_set, scrap_active=True, total=True)
    # GSCT: no route groups, so `total` changes nothing.
    assert ms.resolve_grey_supply_file("gsct-2021", region_set, total=True) == ms.resolve_grey_supply_file(
        "gsct-2021", region_set
    )

    assert ms.grey_total_curve_active("single-fossil", "steel_iq", run_green_grey=True)
    assert ms.grey_total_curve_active("single-fossil", None, run_green_grey=True)  # default source
    assert not ms.grey_total_curve_active("single-fossil", "steel_iq", run_green_grey=False)
    assert not ms.grey_total_curve_active("equal", "steel_iq", run_green_grey=True)
    assert not ms.grey_total_curve_active("single-fossil", "gsct-2021", run_green_grey=True)
    # Goods without supply curves (plastics) never use (or get tagged for) the "total" curve.
    assert ms.grey_total_curve_active("single-fossil", None, run_green_grey=True, good="steel")
    assert not ms.grey_total_curve_active("single-fossil", None, run_green_grey=True, good="plastics")
    # Fit-variant sources only have a "total" curve if STEEL_IQ_FIT_VARIANT_ROUTES gives them one.
    for src in ms.STEEL_IQ_FIT_VARIANTS:
        assert ms.grey_total_curve_active("single-fossil", src, run_green_grey=True, good="steel") == (
            src in ms.STEEL_IQ_FIT_VARIANT_ROUTES)


@pytest.mark.parametrize("region_set", ["REMIND", "ATLAS"])
def test_fit_variant_route_groups(region_set):
    """Variants with all route groups (e.g. the "_recon" fits) resolve each route group to its own
    file; combined-only variants (min-utilisation fits) refuse scrap-active and total runs."""
    for src, routes in ms.STEEL_IQ_FIT_VARIANT_ROUTES.items():
        stem = f"A_11d_steel_iq_supply_curve_selected_fit_{region_set}_"
        assert ms.resolve_grey_supply_file(src, region_set)[0] == stem + routes["combined"] + ".parquet"
        assert ms.resolve_grey_supply_file(src, region_set, scrap_active=True)[0] == stem + routes["fossil_unabated"] + ".parquet"
        assert ms.resolve_grey_supply_file(src, region_set, total=True)[0] == stem + routes["total"] + ".parquet"
        assert ms.resolve_scrap_supply_file(src, region_set)[0] == stem + routes["scrap_eaf"] + ".parquet"
        with pytest.raises(ValueError, match="only defined for 2-tech"):
            ms.resolve_grey_supply_file(src, region_set, scrap_active=True, total=True)
    for src in set(ms.STEEL_IQ_FIT_VARIANTS) - set(ms.STEEL_IQ_FIT_VARIANT_ROUTES):
        with pytest.raises(ValueError, match="only has a 'combined' curve"):
            ms.resolve_grey_supply_file(src, region_set, scrap_active=True)


@pytest.mark.parametrize("route_group", ["combined", "fossil_unabated", "scrap_eaf", "total"])
@pytest.mark.parametrize("region_set", ["REMIND", "ATLAS"])
def test_registered_scenarios_are_full_tracks_in_the_data(region_set, route_group):
    """STEEL_IQ_SCENARIOS is hard-coded config; catch drift against the pulled A_11d data
    (re-run after every pipeline re-run), per file, since the resolvers assume identical
    scenario names and structure in every route group.

    Every registered scenario must carry exactly the baseline's (region, year) grid --
    otherwise nearest-fit-year matching silently falls back to a static curve or mixes
    tracks. Extra scenarios in the file (e.g. the single-year baseline_2035) are ignored.
    """
    import pandas as pd

    path = ms.model_input_path(f"A_11d_steel_iq_supply_curve_selected_fit_{region_set}_{route_group}.parquet")
    if not path.exists():
        pytest.skip(f"{path.name} not available")
    df = pd.read_parquet(path)
    df["year"] = df["year"].astype(str)
    region_col = ms.GREY_SUPPLY_REGION_COL[region_set]

    grids = {sc: set(zip(d[region_col], d["year"])) for sc, d in df.groupby("scenario")}
    baseline_grid = grids[ms.STEEL_IQ_BASELINE_SCENARIO]
    assert len({y for _, y in baseline_grid}) > 1

    for sc in ms.STEEL_IQ_SCENARIOS + ms.MIC3_SCENARIOS:
        assert sc in grids, f"{sc}: not in {path.name}"
        assert grids[sc] == baseline_grid, f"{sc}: (region, year) grid differs from the baseline's"


def test_mic3_tracks_are_sources_but_not_swept():
    for region_set, sources in ms.GREY_SUPPLY_SOURCES_BY_REGION_SET.items():
        for sc in ms.MIC3_SCENARIOS:
            assert f"steel_iq-{sc}" in sources, region_set
            assert f"steel_iq-{sc}" not in ms.GREY_SUPPLY_SWEEP_SOURCES


def test_mic3_tracks_use_baseline_co2_intensities():
    for sc in ms.MIC3_SCENARIOS:
        assert ms.steel_iq_co2_scenario(sc) == ms.STEEL_IQ_BASELINE_SCENARIO
    assert ms.steel_iq_co2_scenario("iron_ore_up10") == "iron_ore_up10"
    assert ms.steel_iq_co2_scenario(ms.STEEL_IQ_BASELINE_SCENARIO) == ms.STEEL_IQ_BASELINE_SCENARIO


@pytest.mark.parametrize("route_group", ["combined", "fossil_unabated", "scrap_eaf"])
def test_mic3_tracks_shift_only_eur(route_group):
    """MIC3 tracks: mic3_baseline's 2026 curve is the baseline's (zero shift at the anchor),
    and every track leaves all regions except EUR identical to baseline_2026."""
    import pandas as pd

    path = ms.model_input_path(f"A_11d_steel_iq_supply_curve_selected_fit_REMIND_{route_group}.parquet")
    if not path.exists():
        pytest.skip(f"{path.name} not available")
    df = pd.read_parquet(path)
    df["year"] = df["year"].astype(str)
    params = [c for c in df.columns if c.startswith(("linear_", "exp_", "power_", "anchor_"))]
    params += ["selected_fit_model", "max_supply_Mt", "min_cost_eur_per_t", "max_cost_eur_per_t"]
    key = ["remind_region", "year"]
    base = df[df["scenario"] == ms.STEEL_IQ_BASELINE_SCENARIO].set_index(key)[params].sort_index()

    for sc in ms.MIC3_SCENARIOS:
        track = df[df["scenario"] == sc].set_index(key)[params].sort_index()
        other = [i for i in base.index if i[0] != "EUR"]
        pd.testing.assert_frame_equal(track.loc[other], base.loc[other], obj=f"{sc} non-EUR regions")
    anchor = df[(df["scenario"] == "mic3_baseline") & (df["year"] == "baseline")].set_index(key)[params]
    pd.testing.assert_frame_equal(anchor.sort_index(), base.xs("baseline", level="year", drop_level=False))
    policy_eur = df[(df["scenario"] == "mic3_policy") & (df["remind_region"] == "EUR")]
    assert (policy_eur["min_cost_eur_per_t"].to_numpy() > base.xs("EUR")["min_cost_eur_per_t"].min()).all()
    # Parallel shift: a linear EUR curve keeps the baseline slope in every track and year. Not
    # bit-exact: a shift can make two plant costs float-identical, which merges them into one
    # ladder point and moves the OLS slope slightly (seen: up to 0.4 %).
    base_eur = base.xs("EUR")
    if (base_eur["selected_fit_model"] == "ols_free").all():
        for sc in ms.MIC3_SCENARIOS:
            track = df[(df["scenario"] == sc) & (df["remind_region"] == "EUR")].set_index("year")
            assert track["linear_slope_eur_per_t_per_Mt"].to_numpy() == pytest.approx(
                base_eur.loc[track.index, "linear_slope_eur_per_t_per_Mt"].to_numpy(), rel=1e-2
            ), sc


@needs_data
def test_loader_filters_to_requested_scenario_and_rejects_unknown():
    path = _BASELINE_FILE
    base = _load_grey_exp_supply_fits(path)
    shock = _load_grey_exp_supply_fits(path, scenario=SCENARIO)
    assert len(base) == len(shock) > 0  # same (region, year) grid as the baseline
    assert set(shock["year"]) == set(base["year"]) >= {2026, 2030, 2050}

    with pytest.raises(ValueError, match="No scenario 'nope'"):
        _load_grey_exp_supply_fits(path, scenario="nope")


@needs_data
def test_scenario_source_changes_curves_for_all_grey_side_technologies():
    """End to end through load_raw_future_inputs: a scenario source must differ from the
    baseline for fossil ("combined" and 3-tech "fossil_unabated") and scrap alike, and
    must track projection years (not one static curve) like the baseline does."""
    src = f"steel_iq-{SCENARIO}"
    base = load_raw_future_inputs("steel_iq", region_set="REMIND", include_scrap=True)
    shock = load_raw_future_inputs(src, region_set="REMIND", include_scrap=True)

    for attr in ("grey_exp_curve_fits", "grey_exp_curve_fits_3tech", "scrap_exp_curve_fits"):
        b, s = getattr(base, attr), getattr(shock, attr)
        regions = sorted(b["region"].unique())
        b_drv = build_grey_exp_supply_curve_driver(b, regions, year=2035)
        s_drv = build_grey_exp_supply_curve_driver(s, regions, year=2035)
        assert b_drv.keys() == s_drv.keys(), attr
        assert b_drv != s_drv, f"{attr}: scenario source produced the baseline curves"
        assert s_drv != build_grey_exp_supply_curve_driver(s, regions, year=2050), (
            f"{attr}: scenario curves are static across projection years"
        )


# A_11d fit-variant files (ms.STEEL_IQ_FIT_VARIANTS, e.g. the min-utilisation fits): one scenario
# track each, so test_registered_scenarios_are_full_tracks_in_the_data does not apply. Add other
# variant file suffixes here to give them the curve checks below.
A11D_CURVE_VARIANTS = sorted({suffix for suffix, _, _ in ms.STEEL_IQ_FIT_VARIANTS.values()}
                             | {s for routes in ms.STEEL_IQ_FIT_VARIANT_ROUTES.values() for s in routes.values()})

# How far a fitted curve may run outside the cost range of the points it was fitted to,
# over its own supply range. A coarse guard against blown-up or wrongly scaled fits, not
# a goodness-of-fit test (ATLAS min_util_0.75 reaches ~15%).
CURVE_COST_RANGE_TOL = 0.25


@pytest.mark.parametrize("variant", A11D_CURVE_VARIANTS)
@pytest.mark.parametrize("region_set", ["REMIND", "ATLAS"])
def test_a11d_variant_curves_are_well_formed(region_set, variant):
    """Curve-level checks on an A_11d variant file, per (region, year) row:

    - same regions as the plain file of the same route group, and within each scenario every region
      has the same fit years
    - one row per (scenario, region, year); a supported functional form with finite parameters
    - over [min_supply_Mt, max_supply_Mt] the curve is finite, positive and non-decreasing,
      and stays within CURVE_COST_RANGE_TOL of the [min_cost, max_cost] range it was fitted to
    - power fits pass through their anchor cost at min_supply_Mt; for "_anchored" fits the
      anchor also lies in the fitted cost range
    - the file loads through the model's own loader and gives a curve for every region and year
    """
    import numpy as np
    import pandas as pd
    from supply_curves import build_curve_from_fit_row, registered_fit_models

    path = ms.model_input_path(f"A_11d_steel_iq_supply_curve_selected_fit_{region_set}_{variant}.parquet")
    if not path.exists():
        pytest.skip(f"{path.name} not available")
    df = pd.read_parquet(path)
    df["year"] = df["year"].astype(str)
    region_col = ms.GREY_SUPPLY_REGION_COL[region_set]

    # Reference: the plain file of the same route group (a route group may lack regions without
    # such plants, e.g. ATLAS fossil_unabated has no CAM).
    group = next(g for g in ("combined", "fossil_unabated", "scrap_eaf", "total") if variant.startswith(g))
    reference = ms.model_input_path(f"A_11d_steel_iq_supply_curve_selected_fit_{region_set}_{group}.parquet")
    if reference.exists():
        ref_regions = set(pd.read_parquet(reference, columns=[region_col])[region_col])
        assert set(df[region_col]) == ref_regions, (
            f"regions differ from {reference.name}: "
            f"missing {sorted(ref_regions - set(df[region_col]))}, extra {sorted(set(df[region_col]) - ref_regions)}"
        )

    keys = ["scenario", region_col, "year"]
    assert not df.duplicated(keys).any(), f"duplicate {keys} rows"
    years_per_region = df.groupby(["scenario", region_col])["year"].apply(frozenset)
    uneven = [sc for sc, yrs in years_per_region.groupby(level="scenario") if yrs.nunique() > 1]
    assert not uneven, f"regions carry different fit years within scenario(s) {uneven}"

    df["fit_model"] = df["selected_fit_model"].str.replace(r"_(free|anchored)$", "", regex=True)
    unsupported = set(df["fit_model"]) - registered_fit_models()
    assert not unsupported, f"unsupported fit models: {sorted(unsupported)}"
    assert (df["max_supply_Mt"] > df["min_supply_Mt"]).all()
    assert (df["min_cost_eur_per_t"] > 0).all() and (df["max_cost_eur_per_t"] >= df["min_cost_eur_per_t"]).all()

    problems = []
    for _, row in df.iterrows():
        tag = f"{row['scenario']}/{row[region_col]}/{row['year']} ({row['selected_fit_model']})"
        curve = build_curve_from_fit_row(row)
        params = [v for v in vars(curve).values() if isinstance(v, float)]
        if not all(np.isfinite(params)):
            problems.append(f"{tag}: non-finite parameters {vars(curve)}")
            continue
        qty = np.linspace(row["min_supply_Mt"], row["max_supply_Mt"], 50)
        price = np.array([curve.evaluate(qty_mt=q) for q in qty])
        lo, hi = row["min_cost_eur_per_t"], row["max_cost_eur_per_t"]
        if not np.isfinite(price).all() or price.min() <= 0:
            problems.append(f"{tag}: non-finite or non-positive price (min {price.min():.1f})")
            continue
        if (np.diff(price) < -1e-9 * hi).any():
            problems.append(f"{tag}: price decreases with quantity")
        if price.max() > hi * (1 + CURVE_COST_RANGE_TOL) or price.min() < lo * (1 - CURVE_COST_RANGE_TOL):
            problems.append(f"{tag}: price {price.min():.0f}-{price.max():.0f} far outside fitted cost range {lo:.0f}-{hi:.0f}")
        if curve.fit_model == "power":
            anchor = row["anchor_cost_EUR_p_t"]
            # Only "_anchored" fits are pinned to an observed cost; a "_free" fit's anchor is a
            # fitted intercept that may sit below the data (the price-range check covers it).
            pinned = row["selected_fit_model"].endswith("_anchored")
            if pinned and not lo * (1 - 1e-3) <= anchor <= hi * (1 + 1e-3):
                problems.append(f"{tag}: anchor {anchor:.0f} outside fitted cost range {lo:.0f}-{hi:.0f}")
            if abs(curve.evaluate(qty_mt=row["min_supply_Mt"]) - anchor) > 1e-6 * anchor:
                problems.append(f"{tag}: curve does not pass through its anchor")
    assert not problems, f"{len(problems)} bad curve(s) in {path.name}:\n" + "\n".join(problems[:20])

    regions = sorted(df[region_col].unique())
    for scenario in df["scenario"].unique():
        fits = _load_grey_exp_supply_fits(path, region_col=region_col, scenario=scenario)
        for year in sorted(fits["year"].unique()):
            driver = build_grey_exp_supply_curve_driver(fits, regions, year=int(year))
            assert sorted(driver) == regions, f"{scenario}/{year}: no curve for {sorted(set(regions) - set(driver))}"
