"""Tests for src/policy.py's compute_carbon_policy scrap-EAF extension
(scrap_carbon_policy return value). Fossil's own computation is intentionally left
untouched by this feature (see the function's scrap_carbon_policy docstring entry) --
these tests focus on the new scrap-specific dicts and their relationship to the
unchanged fossil-basis carbon_price_dict. Uses driver overrides throughout (no
year/scenario passed) to avoid any real parquet file I/O.
"""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

from policy import compute_carbon_policy


def _drivers(**overrides):
    base = {
        "emission_factor": {"CHA": 2.0, "EUR": 1.0},
        "emission_factor_scrap": {"CHA": 0.5, "EUR": 0.3},
        "carbon_price": {"CHA": 0.0, "EUR": 50.0},
        "carbon_tax_enabled": True,
        "cbam_enabled": True,
        "export_subsidy_enabled": False,
    }
    base.update(overrides)
    return base


def test_scrap_carbon_price_uses_its_own_emission_factor():
    regions = ["CHA", "EUR"]
    carbon_price_dict, _, _, _, scrap_policy = compute_carbon_policy(_drivers(), regions, {})

    # Fossil basis, unchanged: ef(EUR)=1.0 * cp(EUR)=50.0
    assert carbon_price_dict["EUR"] == pytest.approx(50.0)
    # Scrap basis: ef_scrap(EUR)=0.3 * cp(EUR)=50.0 -- same ambient carbon price, own emission factor
    assert scrap_policy["carbon_price"]["EUR"] == pytest.approx(15.0)
    assert scrap_policy["carbon_price"]["CHA"] == pytest.approx(0.0)  # cp(CHA)=0.0


def test_scrap_cbam_uses_its_own_emission_factor_but_shared_price_gap():
    """CBAM's gap term (p_j - p_i) is the same per-CO2 price gap for both techs --
    only the multiplying emission factor differs -- per the scrap_carbon_policy
    docstring's reasoning."""
    regions = ["CHA", "EUR"]
    carbon_price_dict, cbam_dict, _, _, scrap_policy = compute_carbon_policy(_drivers(), regions, {})

    # Importer EUR (cp=50) from exporter CHA (cp=0): gap = 50.0
    assert cbam_dict[("CHA", "EUR")] == pytest.approx(2.0 * 50.0)  # fossil ef(CHA)=2.0
    assert scrap_policy["cbam_matrix"][("CHA", "EUR")] == pytest.approx(0.5 * 50.0)  # scrap ef(CHA)=0.5
    # No CBAM the other direction (EUR is more, not less, carbon-priced than CHA)
    assert cbam_dict[("EUR", "CHA")] == pytest.approx(0.0)
    assert scrap_policy["cbam_matrix"][("EUR", "CHA")] == pytest.approx(0.0)


def test_cbam_gap_uses_co2_price_not_importer_emission_factor():
    """The gap is in EUR/tCO2: the importer's own emission factor must not scale CBAM.
    (Regression: the gap used to be taken from carbon_price_dict = ef * price.)"""
    regions = ["CHA", "EUR"]
    drivers = _drivers(emission_factor={"CHA": 2.0, "EUR": 1.5})
    _, cbam_dict, _, _, scrap_policy = compute_carbon_policy(drivers, regions, {})

    assert cbam_dict[("CHA", "EUR")] == pytest.approx(2.0 * 50.0)
    assert scrap_policy["cbam_matrix"][("CHA", "EUR")] == pytest.approx(0.5 * 50.0)


def test_equal_co2_prices_give_no_cbam_or_subsidy_despite_different_emission_factors():
    """Regions sharing a CO2 price (e.g. climate-club members) have no CBAM or rebate
    between them, even with different emission factors -- for fossil and scrap alike."""
    regions = ["CHA", "EUR"]
    drivers = _drivers(
        carbon_price={"CHA": 100.0, "EUR": 100.0},
        export_subsidy_enabled=True,
        export_subsidy_pct=1.0,
    )
    _, cbam_dict, _, export_subsidy_dict, scrap_policy = compute_carbon_policy(drivers, regions, {})

    for d in (cbam_dict, export_subsidy_dict, scrap_policy["cbam_matrix"], scrap_policy["export_subsidy"]):
        assert all(v == pytest.approx(0.0) for v in d.values())


def test_export_subsidy_gap_uses_co2_price():
    regions = ["CHA", "EUR"]
    drivers = _drivers(
        emission_factor={"CHA": 2.0, "EUR": 1.5},
        export_subsidy_enabled=True,
        export_subsidy_pct=0.5,
    )
    _, _, _, export_subsidy_dict, scrap_policy = compute_carbon_policy(drivers, regions, {})

    # Exporter EUR (p=50) to CHA (p=0): ef(EUR) * 50 * 0.5
    assert export_subsidy_dict[("EUR", "CHA")] == pytest.approx(1.5 * 50.0 * 0.5)
    assert scrap_policy["export_subsidy"][("EUR", "CHA")] == pytest.approx(0.3 * 50.0 * 0.5)
    assert export_subsidy_dict[("CHA", "EUR")] == pytest.approx(0.0)


def test_scrap_defaults_to_carbon_exempt_when_no_emission_factor_given():
    """A region missing from emission_factor_scrap (and no driver override at all)
    defaults to 0.0 -- carbon-exempt -- unlike fossil, which has a real
    default_emission_factors fallback."""
    regions = ["CHA"]
    drivers = _drivers(emission_factor_scrap={})  # no scrap data at all
    _, _, _, _, scrap_policy = compute_carbon_policy(drivers, regions, {})

    assert scrap_policy["carbon_price"]["CHA"] == pytest.approx(0.0)
    assert scrap_policy["emission_factors"] == {}


def test_carbon_tax_disabled_zeroes_scrap_too():
    regions = ["CHA", "EUR"]
    drivers = _drivers(carbon_tax_enabled=False)
    _, _, _, _, scrap_policy = compute_carbon_policy(drivers, regions, {})

    assert scrap_policy["carbon_price"] == {"CHA": 0.0, "EUR": 0.0}
    assert all(v == 0.0 for v in scrap_policy["cbam_matrix"].values())
