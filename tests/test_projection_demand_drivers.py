"""Tests for src/projection.py's total-demand driver construction.

Covers the fix at the heart of the scrap/EAF addition: total exogenous demand (qdc)
must be the full A_6b fabrication-demand value, not fabrication demand scaled by
A_5b's DRI_plus_BF_BOF_Share (which excludes scrap-based demand by construction and
silently dropped it before it ever reached the solver). See config/model_settings.py's
GREEN_GREY_SHARE_MODE docstring and docs/model_documentation.md's Green/Grey/Scrap
Share Mode section for the full reasoning.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

from projection import (
    FutureRawInputs,
    _build_single_tech_demand_driver,
    _build_total_demand_driver,
    build_future_demand_drivers,
    build_single_tech_future_drivers,
)


def test_total_demand_driver_uses_full_fabrication_demand():
    """No DRI_plus_BF_BOF_Share (or any other share) multiplication -- the returned
    values equal fab_demand_df exactly, for every region and year."""
    fab_demand_df = pd.DataFrame(
        {2030: [1000.0, 2000.0], 2050: [1100.0, 1800.0]},
        index=["CHA", "EUR"],
    )

    out = _build_total_demand_driver(fab_demand_df, ["CHA", "EUR"])

    assert out.loc["CHA", 2030] == pytest.approx(1000.0)
    assert out.loc["EUR", 2030] == pytest.approx(2000.0)
    assert out.loc["CHA", 2050] == pytest.approx(1100.0)
    assert out.loc["EUR", 2050] == pytest.approx(1800.0)


def test_total_demand_driver_none_input_returns_none():
    assert _build_total_demand_driver(None, ["CHA"]) is None


def test_build_future_demand_drivers_is_scenario_invariant():
    """Total demand doesn't depend on the REMIND carbon-policy scenario (only the
    technology split does, downstream in core_equation.py) -- every requested scenario
    must get the identical total-demand table."""
    fab_demand_df = pd.DataFrame({2030: [1000.0], 2050: [1200.0]}, index=["CHA"])
    raw_inputs = FutureRawInputs(
        fab_demand_df=fab_demand_df,
        remind_hbi_share_df=pd.DataFrame(),
        hbi_exp_curve_fits=pd.DataFrame(),
        grey_exp_curve_fits=pd.DataFrame(),
    )

    drivers = build_future_demand_drivers(raw_inputs, ["CHA"], scenarios=["PkBudg1000", "PkBudg650"])

    assert set(drivers.demand_by_scenario.keys()) == {"PkBudg1000", "PkBudg650"}
    for scen in ("PkBudg1000", "PkBudg650"):
        assert drivers.demand_by_scenario[scen].loc["CHA", 2030] == pytest.approx(1000.0)
        assert drivers.demand_by_scenario[scen].loc["CHA", 2050] == pytest.approx(1200.0)


def test_single_tech_demand_driver_full_demand_bypasses_share():
    """full_demand=True must ignore share_col/remind_df entirely -- the returned
    values equal fab_demand_df exactly, even though the share here is deliberately
    not 1.0 (0.5, so a bug that still applied it would be caught)."""
    fab_demand_df = pd.DataFrame({2030: [1000.0], 2050: [1200.0]}, index=["CHA"])
    remind_df = pd.DataFrame({
        "scenario": ["PkBudg1000", "PkBudg1000"],
        "region": ["CHA", "CHA"],
        "year": [2030, 2050],
        "BF_BOF_Share": [0.5, 0.5],
    })

    out = _build_single_tech_demand_driver(
        fab_demand_df, remind_df, "BF_BOF_Share", "PkBudg1000", ["CHA"], full_demand=True,
    )

    assert out.loc["CHA", 2030] == pytest.approx(1000.0)
    assert out.loc["CHA", 2050] == pytest.approx(1200.0)


def test_single_tech_demand_driver_default_still_scales_by_share():
    """Default (full_demand=False) behavior is unchanged: fab_demand_df * share_col."""
    fab_demand_df = pd.DataFrame({2030: [1000.0], 2050: [1200.0]}, index=["CHA"])
    remind_df = pd.DataFrame({
        "scenario": ["PkBudg1000", "PkBudg1000"],
        "region": ["CHA", "CHA"],
        "year": [2030, 2050],
        "BF_BOF_Share": [0.5, 0.5],
    })

    out = _build_single_tech_demand_driver(fab_demand_df, remind_df, "BF_BOF_Share", "PkBudg1000", ["CHA"])

    assert out.loc["CHA", 2030] == pytest.approx(500.0)
    assert out.loc["CHA", 2050] == pytest.approx(600.0)


def test_build_single_tech_future_drivers_full_demand_is_scenario_invariant():
    """With full_demand=True, the demand driver no longer depends on the REMIND
    share data at all -- every scenario gets the identical, unscaled fabrication
    demand, even though the two scenarios' shares below deliberately differ."""
    fab_demand_df = pd.DataFrame({2030: [1000.0], 2050: [1200.0]}, index=["CHA"])
    remind_hbi_share_df = pd.DataFrame({
        "scenario": ["PkBudg1000", "PkBudg1000", "PkBudg650", "PkBudg650"],
        "region": ["CHA", "CHA", "CHA", "CHA"],
        "year": [2030, 2050, 2030, 2050],
        "BF_BOF_Share": [0.3, 0.3, 0.7, 0.7],
    })
    raw_inputs = FutureRawInputs(
        fab_demand_df=fab_demand_df,
        remind_hbi_share_df=remind_hbi_share_df,
        hbi_exp_curve_fits=pd.DataFrame(),
        grey_exp_curve_fits=pd.DataFrame(),
    )

    drivers = build_single_tech_future_drivers(
        raw_inputs, ["CHA"], tech="fossil", full_demand=True, scenarios=["PkBudg1000", "PkBudg650"],
    )

    for scen in ("PkBudg1000", "PkBudg650"):
        assert drivers.demand_by_scenario[scen].loc["CHA", 2030] == pytest.approx(1000.0)
        assert drivers.demand_by_scenario[scen].loc["CHA", 2050] == pytest.approx(1200.0)
