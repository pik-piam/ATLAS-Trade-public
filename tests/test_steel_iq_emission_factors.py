"""Tests for the Steel-IQ CO2-intensity source (--co2-int-src steel-iq).

Covers: each technology's emission factor comes from the same A_7b route group and Steel-IQ
scenario as its A_11d supply curve (config.model_settings.resolve_grey_route_group /
resolve_grey_supply_scenario), the fixed 2026 snapshot, the ATLAS parent-region fill,
drivers-over-A_7 precedence in src/policy.py, and single-tech carbon handling in
src/core_equation.py. Tests reading the real parquet files skip when the DVC-pulled
model inputs aren't present.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root))

from config import model_settings as ms
from core_equation import _single_tech_carbon_policy
from policy import compute_carbon_policy
from projection import load_raw_future_inputs, load_steel_iq_emission_factors

_A7B_FILE = ms.model_input_path(ms.steel_iq_co2_file("combined", "REMIND"))
needs_data = pytest.mark.skipif(not _A7B_FILE.exists(), reason="A_7b model inputs not available")


def _a7b(route_group, region_set, mode):
    df = pd.read_parquet(ms.model_input_path(ms.steel_iq_co2_file(route_group, region_set)))
    df = df[(df["mode"] == mode) & (df["year"] == ms.STEEL_IQ_CO2_YEAR)]
    return dict(zip(df[ms.GREY_SUPPLY_REGION_COL[region_set]], df["Weighted_CO2_intensity"]))


def test_route_group_is_shared_by_curve_and_emission_factor():
    for scrap_active in (False, True):
        group = ms.resolve_grey_route_group(scrap_active)
        for source in ("steel_iq", f"steel_iq-{ms.STEEL_IQ_SCENARIOS[0]}"):
            curve_file, _ = ms.resolve_grey_supply_file(source, "REMIND", scrap_active=scrap_active)
            assert curve_file.endswith(f"_{group}.parquet")
    assert ms.resolve_grey_route_group(False) == "combined"
    assert ms.resolve_grey_route_group(True) == "fossil_unabated"


@needs_data
@pytest.mark.parametrize("region_set", ms.REGION_SETS)
@pytest.mark.parametrize("include_scrap", [False, True])
def test_raw_inputs_carry_matching_emission_factors(region_set, include_scrap):
    raw = load_raw_future_inputs("steel_iq", region_set=region_set, include_scrap=include_scrap,
                                 co2_int_source="steel-iq")
    mode = f"{ms.STEEL_IQ_CO2_MODE_PREFIX}{ms.STEEL_IQ_BASELINE_SCENARIO}"
    expected = _a7b("combined", region_set, mode)
    assert {r: raw.grey_ef[r] for r in expected} == pytest.approx(expected)
    if include_scrap:
        expected_3 = _a7b("fossil_unabated", region_set, mode)
        assert {r: raw.grey_ef_3tech[r] for r in expected_3} == pytest.approx(expected_3)
        expected_s = _a7b("scrap_eaf", region_set, mode)
        assert {r: raw.scrap_ef[r] for r in expected_s} == pytest.approx(expected_s)
    else:
        assert raw.grey_ef_3tech is None and raw.scrap_ef is None


@needs_data
def test_remind_source_leaves_emission_factors_to_a7():
    raw = load_raw_future_inputs("steel_iq", region_set="REMIND", include_scrap=True, co2_int_source="remind")
    assert raw.grey_ef is None and raw.grey_ef_3tech is None and raw.scrap_ef is None


@needs_data
def test_emission_factor_follows_steel_iq_scenario():
    shock = "iron_ore_up10"
    ef = load_steel_iq_emission_factors("combined", "REMIND", shock)
    assert ef == pytest.approx(_a7b("combined", "REMIND", f"{ms.STEEL_IQ_CO2_MODE_PREFIX}{shock}"))
    base = load_steel_iq_emission_factors("combined", "REMIND", ms.STEEL_IQ_BASELINE_SCENARIO)
    assert ef != pytest.approx(base)


@needs_data
def test_unknown_scenario_raises():
    with pytest.raises(ValueError, match="No mode"):
        load_steel_iq_emission_factors("combined", "REMIND", "no_such_scenario")


@needs_data
def test_atlas_gaps_filled_from_parent_remind_region():
    atlas = load_steel_iq_emission_factors("fossil_unabated", "ATLAS", ms.STEEL_IQ_BASELINE_SCENARIO)
    remind = load_steel_iq_emission_factors("fossil_unabated", "REMIND", ms.STEEL_IQ_BASELINE_SCENARIO)
    raw_atlas = _a7b("fossil_unabated", "ATLAS", f"{ms.STEEL_IQ_CO2_MODE_PREFIX}{ms.STEEL_IQ_BASELINE_SCENARIO}")
    for reg, parent in (("CAM", "LAM"), ("WSA", "SSA")):
        if reg not in raw_atlas:
            assert atlas[reg] == pytest.approx(remind[parent])


# ---- Policy precedence and single-tech handling (no file I/O needed) ----

def _drivers(**overrides):
    base = {
        "emission_factor": {"CHA": 2.7, "EUR": 1.75},
        "emission_factor_scrap": {"CHA": 0.4, "EUR": 0.3},
        "carbon_price_override": True,
        "carbon_price": {"CHA": 0.0, "EUR": 100.0},
        "carbon_tax_enabled": True,
        "cbam_enabled": True,
        "export_subsidy_enabled": False,
    }
    base.update(overrides)
    return base


@needs_data
def test_driver_emission_factors_take_precedence_over_a7():
    # year+scenario given, so A_7 *would* be read -- the driver values must still win.
    _, cbam, ef, _, scrap = compute_carbon_policy(_drivers(), ["CHA", "EUR"], {}, 2035, "PkBudg1000")
    assert ef == {"CHA": 2.7, "EUR": 1.75}
    assert scrap["emission_factors"] == {"CHA": 0.4, "EUR": 0.3}
    assert cbam[("CHA", "EUR")] == pytest.approx(2.7 * 100.0)


@pytest.mark.parametrize("trade_tech, cha_eur_cbam, eur_price", [
    ("fossil", 2.7 * 100.0, 1.75 * 100.0),
    (None, 2.7 * 100.0, 1.75 * 100.0),
    ("scrap", 0.4 * 100.0, 0.3 * 100.0),
    ("RES", 0.0, 0.0),
])
def test_single_tech_carbon_policy_by_trade_tech(trade_tech, cha_eur_cbam, eur_price):
    drivers = _drivers()
    if trade_tech is not None:
        drivers["trade_tech"] = trade_tech
    carbon_price, cbam, subsidy = _single_tech_carbon_policy(drivers, ["CHA", "EUR"], {}, None, None)
    assert cbam[("CHA", "EUR")] == pytest.approx(cha_eur_cbam)
    assert carbon_price["EUR"] == pytest.approx(eur_price)
    assert all(v == 0.0 for v in subsidy.values())
