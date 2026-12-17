"""Tests for the plastics good's future-run wiring.

Covers the two pieces that make a plastics projection possible without any fitted
supply cost curves and without technology differentiation:

  - projection.build_plastics_supply_curve_drivers: per-(tech, region) isoelastic
    supply anchored at the calibrated base-year (PD0, QSC0) point, in the tagged-dict
    shape core_equation.py's CES nest consumes.
  - config.model_settings' per-good capability checks, which reject future-run option
    combinations plastics cannot support before any input is loaded.

Pure Python/pandas -- no GAMSPy container, no model_inputs/ files.
"""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
from projection import build_plastics_supply_curve_drivers
from supply_curves import ElasticitySupplyCurve, curve_class_for

REGIONS = ["EUR", "MEA"]
BASE_LEVELS = {
    "PD0": {"EUR": 2000.0, "MEA": 1000.0},
    "QSC0": {"EUR": 58.0e6, "MEA": 22.5e6},   # tonnes, as in a validation cache
}


def test_plastics_drivers_cover_both_required_techs_and_every_region():
    # core_equation.py's CES nest demands both "fossil" and "RES" for every region even
    # when a run collapses the nest to one technology, so the builder must populate both.
    out = build_plastics_supply_curve_drivers(REGIONS, BASE_LEVELS, eta=2.0)
    assert sorted(out) == ["RES", "fossil"]
    for tech in out:
        assert sorted(out[tech]) == sorted(REGIONS)
        for reg in REGIONS:
            assert out[tech][reg]["type"] == ElasticitySupplyCurve.fit_model


def test_plastics_driver_params_are_registry_constructible_and_hit_the_base_point():
    out = build_plastics_supply_curve_drivers(REGIONS, BASE_LEVELS, eta=2.0)
    tagged = out["fossil"]["EUR"]
    # Round-trip exactly as core_equation.py does when building the supply equation.
    curve = curve_class_for(tagged["type"])(**tagged["params"])
    assert curve.evaluate(price=BASE_LEVELS["PD0"]["EUR"]) == pytest.approx(58.0)


def test_plastics_driver_applies_the_supply_elasticity():
    # A 10% price rise must move quantity by (1.1**eta - 1); this is the whole point of
    # the isoelastic representation standing in for a fitted cost curve.
    for eta, expected in [(1.0, 1.10), (2.0, 1.21)]:
        out = build_plastics_supply_curve_drivers(REGIONS, BASE_LEVELS, eta=eta)
        curve = curve_class_for(out["fossil"]["MEA"]["type"])(**out["fossil"]["MEA"]["params"])
        base = curve.evaluate(price=1000.0)
        assert curve.evaluate(price=1100.0) / base == pytest.approx(expected, rel=1e-6)


def test_plastics_driver_scales_tonnes_to_mt():
    out = build_plastics_supply_curve_drivers(REGIONS, BASE_LEVELS, eta=2.0)
    assert out["fossil"]["MEA"]["params"]["base_qty_mt"] == pytest.approx(22.5)


def test_plastics_driver_requires_a_base_point_for_every_region():
    with pytest.raises(ValueError, match="base-year"):
        build_plastics_supply_curve_drivers(REGIONS + ["CHA"], BASE_LEVELS, eta=2.0)


def test_plastics_driver_honours_a_custom_tech_tuple():
    out = build_plastics_supply_curve_drivers(REGIONS, BASE_LEVELS, eta=2.0,
                                              techs=("fossil", "RES", "scrap"))
    assert sorted(out) == ["RES", "fossil", "scrap"]


def test_good_capability_flags():
    assert ms.good_has_supply_curves("steel") is True
    assert ms.good_has_supply_curves("plastics") is False
    assert ms.good_has_carbon_intensities("plastics") is False
    assert ms.future_scenarios_for("plastics") == ["Baseline"]
    assert ms.future_scenarios_for("steel") == ms.FUTURE_HBI_SCENARIOS


def test_plastics_accepts_the_collapsed_ces_nest_configuration():
    # The supported configuration: CES nest, collapsed to one technology, no carbon price.
    ms.check_future_options_for_good("green-grey", "single-fossil", "none", good="plastics")
    ms.check_future_options_for_good("green-grey", "single-RES", "none", good="plastics")


@pytest.mark.parametrize(
    "run_model, share_mode, co2price",
    [
        ("both", "single-fossil", "none"),          # needs A_5b technology shares
        ("single-fossil", "single-fossil", "none"),  # legacy aggregate model
        ("green-grey-scrap", "single-fossil", "none"),  # needs scrap-EAF curves
        ("green-grey", "equal", "none"),             # would split across techs
        ("green-grey", "shares", "none"),            # needs A_5b technology shares
        ("green-grey", "single-fossil", "all"),      # steel CO2 intensities
        ("green-grey", "single-fossil", "cbam"),
    ],
)
def test_plastics_rejects_unsupported_future_options(run_model, share_mode, co2price):
    with pytest.raises(ValueError):
        ms.check_future_options_for_good(run_model, share_mode, co2price, good="plastics")


def test_steel_future_options_stay_unrestricted():
    for run_model in ["both", "green-grey", "green-grey-scrap", "single-fossil"]:
        for share_mode in ["equal", "shares", "single-fossil"]:
            for co2price in ["all", "none", "cbam", "domestic"]:
                ms.check_future_options_for_good(run_model, share_mode, co2price, good="steel")


def test_plastics_is_remind_only():
    ms.check_region_set_for_good("REMIND", good="plastics")
    with pytest.raises(ValueError, match="region set"):
        ms.check_region_set_for_good("ATLAS", good="plastics")
