"""Tests for --coalition (drivers["coalition"]): member regions adopt EUR's CO2 price in
src/policy.py's _resolve_carbon_prices, and with it EUR's full regime -- domestic carbon
cost, CBAM, export rebate, averaged-basis gaps -- with no CBAM/rebate among members.
Uses driver overrides throughout (no year passed) to avoid parquet I/O.
"""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
from policy import compute_carbon_policy, compute_cbam_gaps

REGIONS = ["CHA", "EUR", "NEU"]


def _drivers(**overrides):
    base = {
        "emission_factor": {"CHA": 2.0, "EUR": 1.0, "NEU": 1.5},
        "emission_factor_scrap": {"CHA": 0.5, "EUR": 0.3, "NEU": 0.4},
        "carbon_price": {"CHA": 0.0, "EUR": 50.0, "NEU": 0.0},
        "carbon_tax_enabled": True,
        "cbam_enabled": True,
        "export_subsidy_enabled": True,
        "export_subsidy_pct": 1.0,
    }
    base.update(overrides)
    return base


def test_member_pays_domestic_carbon_cost_at_eur_price():
    cp, _, _, _, scrap = compute_carbon_policy(_drivers(coalition=["NEU"]), REGIONS, {})
    assert cp["NEU"] == pytest.approx(1.5 * 50.0)  # own EF, EUR's price
    assert scrap["carbon_price"]["NEU"] == pytest.approx(0.4 * 50.0)
    assert cp["CHA"] == pytest.approx(0.0)


def test_no_cbam_or_rebate_between_members():
    _, cbam, _, rebate, scrap = compute_carbon_policy(_drivers(coalition=["NEU"]), REGIONS, {})
    for pair in (("NEU", "EUR"), ("EUR", "NEU")):
        assert cbam[pair] == pytest.approx(0.0)
        assert rebate[pair] == pytest.approx(0.0)
        assert scrap["cbam_matrix"][pair] == pytest.approx(0.0)
        assert scrap["export_subsidy"][pair] == pytest.approx(0.0)


def test_member_charges_cbam_and_rebates_like_eur():
    _, cbam, _, rebate, scrap = compute_carbon_policy(_drivers(coalition=["NEU"]), REGIONS, {})
    assert cbam[("CHA", "NEU")] == pytest.approx(cbam[("CHA", "EUR")]) == pytest.approx(2.0 * 50.0)
    assert scrap["cbam_matrix"][("CHA", "NEU")] == pytest.approx(0.5 * 50.0)
    assert rebate[("NEU", "CHA")] == pytest.approx(1.5 * 50.0)
    assert cbam[("NEU", "CHA")] == pytest.approx(0.0)


def test_averaged_basis_gaps_follow_coalition():
    cbam_gap, rebate_gap = compute_cbam_gaps(_drivers(coalition=["NEU"]), REGIONS)
    assert cbam_gap[("CHA", "NEU")] == pytest.approx(50.0)
    assert rebate_gap[("NEU", "CHA")] == pytest.approx(50.0)
    assert cbam_gap[("NEU", "EUR")] == pytest.approx(0.0)
    assert rebate_gap[("EUR", "NEU")] == pytest.approx(0.0)


def test_empty_coalition_matches_baseline():
    assert compute_carbon_policy(_drivers(coalition=[]), REGIONS, {}) == compute_carbon_policy(_drivers(), REGIONS, {})


def test_co2price_gates_still_apply():
    cp, cbam, _, rebate, _ = compute_carbon_policy(
        _drivers(coalition=["NEU"], carbon_tax_enabled=False), REGIONS, {})
    assert all(v == 0.0 for v in cp.values())
    assert all(v == 0.0 for v in cbam.values()) and all(v == 0.0 for v in rebate.values())
    _, cbam, _, _, _ = compute_carbon_policy(_drivers(coalition=["NEU"], cbam_enabled=False), REGIONS, {})
    assert all(v == 0.0 for v in cbam.values())


def test_coalition_key_tag():
    remind = ["CAZ", "CHA", "EUR", "JPN", "NEU", "USA"]
    assert ms.coalition_key_tag([], remind) == ""
    assert ms.coalition_key_tag(["NEU", "CAZ"], remind) == "_coal-CA-NE"
    # ATLAS: CAM/CAN share "CA" -> full code keeps the tag unambiguous
    atlas = ["CAM", "CAN", "EUR", "TUR"]
    assert ms.coalition_key_tag(["CAN", "TUR"], atlas) == "_coal-CAN-TU"
    many = [f"R{i:02d}" for i in range(ms.COALITION_KEY_MAX_LISTED + 1)]
    assert ms.coalition_key_tag(many, many).startswith(f"_coal{len(many)}-")
