"""Tests for src/projection.py's supply-curve loading/dispatch logic:
_select_one_fit_per_region's pass-through/ambiguity/override/silent-drop behavior, and
the elasticity-fallback vs. no-fallback contract for the HBI vs. grey builders. Uses
small synthetic DataFrames (real, confirmed column names) rather than real parquet
files, so these stay fast and independent of data/model_inputs/ contents.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

from projection import (
    FutureRawInputs,
    _select_one_fit_per_region,
    build_grey_exp_supply_curve_driver,
    build_hbi_exp_supply_curve_driver,
    build_single_tech_supply_driver,
    build_tech_supply_curve_drivers,
)


def _fit_row(region, fit_model, **extra):
    row = {"region": region, "fit_model": fit_model, "product": "combined", "year": 2030}
    row.update(extra)
    return row


def test_select_one_fit_per_region_passes_through_single_candidate():
    df = pd.DataFrame([
        _fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001),
        _fit_row("B", "power", anchor_cost_EUR_p_t=800.0, power_a=5.0, power_exponent_p=0.5, min_supply_Mt=0.1),
    ])
    out = _select_one_fit_per_region(df, group_cols=["region"])
    assert set(out["region"]) == {"A", "B"}
    assert len(out) == 2


def test_select_one_fit_per_region_raises_on_multiple_candidates_without_override():
    df = pd.DataFrame([
        _fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001),
        _fit_row("A", "power", anchor_cost_EUR_p_t=800.0, power_a=5.0, power_exponent_p=0.5, min_supply_Mt=0.1),
    ])
    with pytest.raises(ValueError, match="A"):
        _select_one_fit_per_region(df, group_cols=["region"], preferred_fit_model=None)


def test_select_one_fit_per_region_disambiguates_with_string_override():
    df = pd.DataFrame([
        _fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001),
        _fit_row("A", "power", anchor_cost_EUR_p_t=800.0, power_a=5.0, power_exponent_p=0.5, min_supply_Mt=0.1),
    ])
    out = _select_one_fit_per_region(df, group_cols=["region"], preferred_fit_model="power")
    assert len(out) == 1
    assert out.iloc[0]["fit_model"] == "power"


def test_select_one_fit_per_region_disambiguates_with_per_region_dict_override():
    df = pd.DataFrame([
        _fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001),
        _fit_row("A", "power", anchor_cost_EUR_p_t=800.0, power_a=5.0, power_exponent_p=0.5, min_supply_Mt=0.1),
        _fit_row("B", "exp", exp_scale=900.0, exp_rate=0.002),
        _fit_row("B", "linear", _intercept=900.0, _slope=0.1),
    ])
    out = _select_one_fit_per_region(df, group_cols=["region"], preferred_fit_model={"A": "power", "B": "linear"})
    picked = dict(zip(out["region"], out["fit_model"]))
    assert picked == {"A": "power", "B": "linear"}


def test_select_one_fit_per_region_drops_unregistered_fit_models_silently():
    df = pd.DataFrame([
        _fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001),
        _fit_row("A", "quadratic", some_param=1.0),  # not in the registry -- dropped, not an error
    ])
    out = _select_one_fit_per_region(df, group_cols=["region"])
    assert len(out) == 1
    assert out.iloc[0]["fit_model"] == "exp"


def test_select_one_fit_per_region_zero_candidates_is_not_an_error():
    # A region with only unsupported fit types present simply doesn't appear in the
    # output -- that's a "missing data, caller should fall back" case, not ambiguity.
    df = pd.DataFrame([_fit_row("A", "quadratic", some_param=1.0)])
    out = _select_one_fit_per_region(df, group_cols=["region"])
    assert out.empty


def test_build_hbi_driver_falls_back_to_elasticity_for_missing_region_when_base_levels_given():
    curve_fits = pd.DataFrame([_fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001)])
    base_levels = {"QSC0": {"B": 50_000_000.0}, "PD0": {"B": 800.0}}
    out = build_hbi_exp_supply_curve_driver(
        curve_fits, ["A", "B"], base_levels=base_levels, eta_fallback=1.2,
    )
    assert out["A"]["type"] == "exp"
    assert out["B"]["type"] == "elasticity"
    assert out["B"]["params"]["base_price"] == pytest.approx(800.0)


def test_build_hbi_driver_omits_missing_region_without_fallback_data():
    curve_fits = pd.DataFrame([_fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001)])
    out = build_hbi_exp_supply_curve_driver(curve_fits, ["A", "B"])
    assert set(out.keys()) == {"A"}


def test_build_grey_driver_omits_missing_region_when_no_base_levels_given():
    """Preserves the grey builder's long-standing "do not average" contract: unlike
    the HBI builder, it has never had a cross-region-average fallback, and still
    shouldn't -- only the elasticity fallback (opt-in) or omission."""
    curve_fits = pd.DataFrame([_fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001)])
    out = build_grey_exp_supply_curve_driver(curve_fits, ["A", "B"])
    assert set(out.keys()) == {"A"}


def test_build_grey_driver_uses_elasticity_fallback_when_base_levels_given():
    curve_fits = pd.DataFrame([_fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001)])
    base_levels = {"QSC0": {"B": 50_000_000.0}, "PD0": {"B": 800.0}}
    out = build_grey_exp_supply_curve_driver(
        curve_fits, ["A", "B"], base_levels=base_levels, eta_fallback=1.2,
    )
    assert out["B"]["type"] == "elasticity"


def test_builders_ignore_ambiguity_outside_the_requested_regions():
    """A region the caller didn't ask for, left ambiguous in the source data, must not
    block building drivers for the regions that were actually requested."""
    curve_fits = pd.DataFrame([
        _fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001),
        _fit_row("Z", "exp", exp_scale=1.0, exp_rate=0.1),
        _fit_row("Z", "power", anchor_cost_EUR_p_t=1.0, power_a=1.0, power_exponent_p=0.5, min_supply_Mt=0.1),
    ])
    out = build_hbi_exp_supply_curve_driver(curve_fits, ["A"])
    assert set(out.keys()) == {"A"}


def test_build_tech_supply_curve_drivers_omits_scrap_by_default():
    """Without scrap_curves, the returned dict has exactly the original 2-tech shape
    -- confirms the 3rd-technology addition is fully backward compatible."""
    hbi = pd.DataFrame([_fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001)])
    grey = pd.DataFrame([_fit_row("A", "exp", exp_scale=900.0, exp_rate=0.002)])
    out = build_tech_supply_curve_drivers(hbi, grey, ["A"])
    assert set(out.keys()) == {"RES", "fossil"}


def test_build_tech_supply_curve_drivers_adds_scrap_when_given():
    hbi = pd.DataFrame([_fit_row("A", "exp", exp_scale=800.0, exp_rate=0.001)])
    grey = pd.DataFrame([_fit_row("A", "exp", exp_scale=900.0, exp_rate=0.002)])
    scrap = pd.DataFrame([_fit_row("A", "exp", exp_scale=700.0, exp_rate=0.003)])
    out = build_tech_supply_curve_drivers(hbi, grey, ["A"], scrap_curves=scrap)
    assert set(out.keys()) == {"RES", "fossil", "scrap"}
    assert out["scrap"]["A"]["type"] == "exp"


def test_build_single_tech_supply_driver_dispatches_scrap():
    scrap_fits = pd.DataFrame([_fit_row("A", "exp", exp_scale=700.0, exp_rate=0.003)])
    raw_inputs = FutureRawInputs(
        fab_demand_df=None,
        remind_hbi_share_df=pd.DataFrame(),
        hbi_exp_curve_fits=pd.DataFrame(),
        grey_exp_curve_fits=pd.DataFrame(),
        scrap_exp_curve_fits=scrap_fits,
    )
    out = build_single_tech_supply_driver(raw_inputs, ["A"], tech="scrap")
    assert out["A"]["type"] == "exp"


def test_build_single_tech_supply_driver_scrap_without_fits_raises():
    raw_inputs = FutureRawInputs(
        fab_demand_df=None,
        remind_hbi_share_df=pd.DataFrame(),
        hbi_exp_curve_fits=pd.DataFrame(),
        grey_exp_curve_fits=pd.DataFrame(),
    )
    with pytest.raises(ValueError, match="scrap"):
        build_single_tech_supply_driver(raw_inputs, ["A"], tech="scrap")
