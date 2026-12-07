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
