"""Tests for src/club/club_payoff.py's compute_regional_payoffs -- specifically its
generalization from a hardcoded fossil-only carbon-revenue/CBAM/subsidy calculation to
a loop over the carbon-priced technologies (fossil, and scrap when active). RES is
exempt in both cases (fixed 0 carbon price in the solver) and is never looked up here.
Pure pandas, no GAMSPy/solver dependency -- solve_result is built directly as plain
DataFrames/dicts matching solve_trade_model()'s documented return shapes.
"""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

from club.club_payoff import compute_regional_payoffs


def _solve_result(carbon_policy):
    qsc_e = pd.DataFrame([
        {"e": "fossil", "region": "CHA", "production_e": 100.0},
        {"e": "scrap", "region": "CHA", "production_e": 40.0},
        {"e": "RES", "region": "CHA", "production_e": 10.0},
    ])
    psc_e = pd.DataFrame([
        {"e": "fossil", "region": "CHA", "price_supply_e": 500.0},
        {"e": "scrap", "region": "CHA", "price_supply_e": 400.0},
        {"e": "RES", "region": "CHA", "price_supply_e": 600.0},
    ])
    q_ij_e = pd.DataFrame([
        {"e": "fossil", "i": "CHA", "j": "EUR", "quantity_e": 20.0},
        {"e": "scrap", "i": "CHA", "j": "EUR", "quantity_e": 15.0},
    ])
    return {"qsc_e": qsc_e, "psc_e": psc_e, "q_ij_e": q_ij_e, "carbon_policy": carbon_policy}


def test_gross_revenue_sums_across_all_technologies_including_scrap():
    solve_result = _solve_result({"carbon_price": {}, "cbam_matrix": {}, "export_subsidy": {}})
    payoffs = compute_regional_payoffs(solve_result, ["CHA"])

    expected = 100.0 * 500.0 + 40.0 * 400.0 + 10.0 * 600.0
    assert payoffs["CHA"]["gross_revenue"] == pytest.approx(expected)


def test_domestic_tax_component_includes_scrap_when_present():
    carbon_policy = {
        "carbon_price": {"CHA": 2.0},
        "cbam_matrix": {},
        "export_subsidy": {},
        "carbon_price_scrap": {"CHA": 0.5},
        "cbam_matrix_scrap": {},
        "export_subsidy_scrap": {},
    }
    solve_result = _solve_result(carbon_policy)
    payoffs = compute_regional_payoffs(solve_result, ["CHA"])

    # fossil: 2.0 * 100.0 = 200.0; scrap: 0.5 * 40.0 = 20.0; RES excluded (exempt)
    assert payoffs["CHA"]["domestic_tax_component"] == pytest.approx(220.0)


def test_cbam_revenue_includes_scrap_flows_with_its_own_matrix():
    carbon_policy = {
        "carbon_price": {},
        "cbam_matrix": {("CHA", "EUR"): 3.0},
        "export_subsidy": {},
        "carbon_price_scrap": {},
        "cbam_matrix_scrap": {("CHA", "EUR"): 1.0},
        "export_subsidy_scrap": {},
    }
    solve_result = _solve_result(carbon_policy)
    payoffs = compute_regional_payoffs(solve_result, ["EUR"])

    # EUR imports 20.0 fossil (cbam=3.0/t) and 15.0 scrap (cbam=1.0/t) from CHA
    assert payoffs["EUR"]["cbam_revenue"] == pytest.approx(20.0 * 3.0 + 15.0 * 1.0)


def test_backward_compatible_with_2tech_carbon_policy_missing_scrap_keys():
    """A carbon_policy dict from before this change (no carbon_price_scrap/
    cbam_matrix_scrap/export_subsidy_scrap keys at all) must not crash -- the .get(...,
    {}) fallbacks mean scrap simply contributes nothing, same as if it were absent."""
    carbon_policy = {"carbon_price": {"CHA": 2.0}, "cbam_matrix": {("CHA", "EUR"): 3.0}, "export_subsidy": {}}
    solve_result = _solve_result(carbon_policy)

    payoffs = compute_regional_payoffs(solve_result, ["CHA", "EUR"])

    # fossil only: 2.0 * 100.0 = 200.0 (scrap's 40.0 production contributes 0 tax,
    # since scrap-specific dicts are absent, not because scrap isn't in qsc_e)
    assert payoffs["CHA"]["domestic_tax_component"] == pytest.approx(200.0)
    assert payoffs["EUR"]["cbam_revenue"] == pytest.approx(20.0 * 3.0)


def test_charged_cbam_tech_counts_every_traded_tech_including_res():
    """Averaged CBAM basis: carbon_policy["cbam_tech"]/["export_subsidy_tech"] hold what
    was actually charged per (tech, i, j); RES pays it too, and these take precedence over
    the per-tech reference matrices."""
    solve_result = _solve_result({
        "carbon_price": {}, "cbam_matrix": {("CHA", "EUR"): 99.0}, "export_subsidy": {},
        "cbam_tech": {(t, "CHA", "EUR"): 2.5 for t in ("fossil", "scrap", "RES")},
        "export_subsidy_tech": {(t, "CHA", "EUR"): 0.5 for t in ("fossil", "scrap", "RES")},
    })
    solve_result["q_ij_e"] = pd.concat([
        solve_result["q_ij_e"],
        pd.DataFrame([{"e": "RES", "i": "CHA", "j": "EUR", "quantity_e": 5.0}]),
    ], ignore_index=True)
    payoffs = compute_regional_payoffs(solve_result, ["CHA", "EUR"])

    assert payoffs["EUR"]["cbam_revenue"] == pytest.approx((20.0 + 15.0 + 5.0) * 2.5)
    assert payoffs["CHA"]["subsidy_outlay"] == pytest.approx((20.0 + 15.0 + 5.0) * 0.5)


# --- decision indicators: total / sales_revenue / producer_surplus ---

_CP_FOSSIL_ONLY = {"carbon_price": {"CHA": 2.0}, "cbam_matrix": {("CHA", "EUR"): 3.0}, "export_subsidy": {}}


def test_total_indicator_equals_v1_payoff_and_splits_into_sales_plus_policy_revenue():
    payoffs = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA", "EUR"])
    for r in ("CHA", "EUR"):
        p = payoffs[r]
        assert p["total"] == pytest.approx(p["gross_revenue"] + p["cbam_revenue"] - p["subsidy_outlay"])
        assert p["payoff"] == p["total"]
        assert p["sales_revenue"] == pytest.approx(p["gross_revenue"] - p["domestic_tax_component"])
        assert p["total"] == pytest.approx(p["sales_revenue"] + p["policy_revenue"])


def test_producer_surplus_is_nan_without_supply_curves():
    payoffs = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA"])
    assert math.isnan(payoffs["CHA"]["producer_surplus"])


def test_producer_surplus_subtracts_area_under_each_tech_curve():
    # Flat (slope 0) curves: cost per tonne == intercept, so the cost integral is
    # intercept * production. Production is in tonnes; curves are in EUR/t vs Mt.
    curves = {
        tech: {"CHA": {"type": "linear", "params": {"intercept": mc, "slope": 0.0}}}
        for tech, mc in (("fossil", 450.0), ("scrap", 380.0), ("RES", 590.0))
    }
    payoffs = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA"], supply_curves_by_tech=curves)

    sales = 100.0 * (500.0 - 2.0) + 40.0 * 400.0 + 10.0 * 600.0
    cost = 100.0 * 450.0 + 40.0 * 380.0 + 10.0 * 590.0
    assert payoffs["CHA"]["sales_revenue"] == pytest.approx(sales)
    assert payoffs["CHA"]["production_cost"] == pytest.approx(cost)
    assert payoffs["CHA"]["producer_surplus"] == pytest.approx(sales - cost)


def test_producer_surplus_is_nan_when_a_tech_curve_is_missing_for_the_region():
    curves = {"fossil": {"CHA": {"type": "linear", "params": {"intercept": 450.0, "slope": 0.0}}}}
    payoffs = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA"], supply_curves_by_tech=curves)
    assert math.isnan(payoffs["CHA"]["producer_surplus"])


def test_production_indicator_sums_output_over_all_technologies():
    payoffs = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA", "EUR"])
    assert payoffs["CHA"]["production"] == pytest.approx(100.0 + 40.0 + 10.0)
    assert payoffs["EUR"]["production"] == 0.0


# --- consumer_surplus / welfare (from the solver's money_flows) ---

def test_consumer_surplus_is_minus_spending_and_welfare_adds_ps_and_policy_revenue():
    result = _solve_result(_CP_FOSSIL_ONLY)
    result["money_flows"] = pd.DataFrame([
        {"region": "CHA", "spending": 70000.0},
        {"region": "EUR", "spending": 12000.0},
    ])
    curves = {
        tech: {"CHA": {"type": "linear", "params": {"intercept": mc, "slope": 0.0}},
               "EUR": {"type": "linear", "params": {"intercept": mc, "slope": 0.0}}}
        for tech, mc in (("fossil", 450.0), ("scrap", 380.0), ("RES", 590.0))
    }
    payoffs = compute_regional_payoffs(result, ["CHA", "EUR"], supply_curves_by_tech=curves)
    for r, spending in (("CHA", 70000.0), ("EUR", 12000.0)):
        p = payoffs[r]
        assert p["consumer_spending"] == pytest.approx(spending)
        assert p["consumer_surplus"] == pytest.approx(-spending)
        assert p["welfare"] == pytest.approx(-spending + p["producer_surplus"] + p["policy_revenue"])


def test_consumer_surplus_and_welfare_are_nan_without_money_flows():
    payoffs = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA"])
    assert math.isnan(payoffs["CHA"]["consumer_surplus"])
    assert math.isnan(payoffs["CHA"]["welfare"])
    assert not math.isnan(payoffs["CHA"]["total"])  # other indicators unaffected


def test_co2_emissions_use_tech_emission_factors_and_exempt_res():
    payoffs = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA"],
                                       emission_factor={"CHA": 2.0}, emission_factor_scrap={"CHA": 0.5})
    # fossil 100 t * 2.0 + scrap 40 t * 0.5 + RES 10 t * 0 = 220 tCO2 = 220e-6 MtCO2
    assert payoffs["CHA"]["co2_emissions"] == pytest.approx(220e-6)


def test_co2_emissions_fall_back_like_the_solver_and_nan_without_factors():
    with_fallback = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA"], emission_factor={"XXX": 9.0})
    assert with_fallback["CHA"]["co2_emissions"] == pytest.approx(100.0 * 1.5 / 1e6)  # fossil 1.5, scrap 0
    assert math.isnan(compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA"])["CHA"]["co2_emissions"])


def test_ps_plus_carbon_revenue_is_producer_surplus_plus_policy_revenue():
    curves = {
        tech: {"CHA": {"type": "linear", "params": {"intercept": mc, "slope": 0.0}}}
        for tech, mc in (("fossil", 450.0), ("scrap", 380.0), ("RES", 590.0))
    }
    p = compute_regional_payoffs(_solve_result(_CP_FOSSIL_ONLY), ["CHA"], supply_curves_by_tech=curves)["CHA"]
    assert p["ps_plus_carbon_revenue"] == pytest.approx(p["producer_surplus"] + p["policy_revenue"])
    assert p["policy_revenue"] > 0  # the carbon tax genuinely adds to it here


# --- HBI market (hbi_market driver + solve_result["hbi"]) ---------------------------------
# Linear curves in EUR/t vs Mt; quantities in tonnes. TRACE relation: green = HBI + c_EAF.
_C_EAF = 160.0
_HBI_CURVE = {"type": "linear", "params": {"intercept": 400.0, "slope": 5.0}}
_GREEN_CURVE = {"type": "linear", "params": {"intercept": 560.0, "slope": 5.0}}


def _hbi_solve(q_res_t, own_t, imp_t, exp_t, imp_price):
    """CHA makes q_res_t of green steel from own_t own HBI + imp_t imported HBI and exports exp_t."""
    prod_t = own_t + exp_t
    ph = 400.0 + 5.0 * prod_t / 1e6                         # HBI price on CHA's curve
    phb = (ph * own_t + imp_price * imp_t) / (own_t + imp_t)  # average paid per t HBI
    solve = {
        "qsc_e": pd.DataFrame([{"e": "RES", "region": "CHA", "production_e": q_res_t}]),
        "psc_e": pd.DataFrame([{"e": "RES", "region": "CHA", "price_supply_e": _C_EAF + phb}]),
        "q_ij_e": pd.DataFrame(columns=["e", "i", "j", "quantity_e"]),
        "carbon_policy": {"carbon_price": {}, "cbam_matrix": {}, "export_subsidy": {}},
        "hbi": pd.DataFrame([{"region": "CHA", "green_steel": q_res_t, "hbi_used": own_t + imp_t,
                              "hbi_own": own_t, "hbi_imports": imp_t, "hbi_exports": exp_t,
                              "hbi_production": prod_t, "hbi_price": ph, "hbi_cost": phb,
                              "hbi_import_price": imp_price if imp_t > 0 else float("nan")}]),
    }
    hbi_market = {"supply_curves": {"CHA": _HBI_CURVE}, "conversion_cost": {"CHA": _C_EAF}}
    return solve, hbi_market, ph


def test_hbi_market_without_trade_matches_the_green_curve():
    """No HBI trade: producer surplus on the HBI curve + c_EAF equals the RES-curve result."""
    solve, hbi_market, _ = _hbi_solve(20e6, 20e6, 0.0, 0.0, 0.0)
    with_hbi = compute_regional_payoffs(solve, ["CHA"], supply_curves_by_tech={"RES": {"CHA": _GREEN_CURVE}},
                                        hbi_market=hbi_market)["CHA"]
    without = compute_regional_payoffs({k: v for k, v in solve.items() if k != "hbi"}, ["CHA"],
                                       supply_curves_by_tech={"RES": {"CHA": _GREEN_CURVE}})["CHA"]
    assert with_hbi["producer_surplus"] == pytest.approx(without["producer_surplus"], rel=1e-9)
    assert with_hbi["hbi_export_revenue"] == 0.0 and with_hbi["hbi_import_spending"] == 0.0


def test_hbi_market_surplus_sits_on_the_hbi_curve():
    """With HBI trade, green steel surplus = HBI price * HBI produced - area under the HBI curve
    (the EAF stage earns nothing); export sales count as revenue, imports as cost."""
    solve, hbi_market, ph = _hbi_solve(q_res_t=15e6, own_t=10e6, imp_t=5e6, exp_t=8e6, imp_price=470.0)
    p = compute_regional_payoffs(solve, ["CHA"], supply_curves_by_tech={"RES": {"CHA": _GREEN_CURVE}},
                                 hbi_market=hbi_market)["CHA"]
    q_mt = 18.0  # HBI produced: 10 own + 8 exported
    area = (400.0 * q_mt + 0.5 * 5.0 * q_mt ** 2) * 1e6
    assert p["producer_surplus"] == pytest.approx(ph * 18e6 - area, rel=1e-9)
    assert p["hbi_export_revenue"] == pytest.approx(ph * 8e6)
    assert p["hbi_import_spending"] == pytest.approx(470.0 * 5e6)
    assert p["hbi_production"] == pytest.approx(18e6)
    assert p["production"] == pytest.approx(15e6)  # steel tonnes only
    assert p["hbi_exports"] == pytest.approx(8e6)
    assert p["production_incl_hbi"] == pytest.approx(15e6 + 8e6)  # + HBI exported only (own use is in the steel)
    # Value added: green steel sales + HBI exports - imported HBI (no carbon price here).
    green_sales = float(solve["psc_e"]["price_supply_e"].iloc[0]) * 15e6
    expected_sales = green_sales + ph * 8e6 - 470.0 * 5e6
    assert p["sales_revenue"] == pytest.approx(expected_sales, rel=1e-9)
    assert p["total"] == pytest.approx(expected_sales, rel=1e-9)
    # = own HBI (10 Mt) at the HBI price + exports + c_EAF on the green steel made
    assert p["sales_revenue"] == pytest.approx((ph * 18e6) + _C_EAF * 15e6, rel=1e-9)


def test_hbi_market_needs_the_hbi_table():
    solve, hbi_market, _ = _hbi_solve(20e6, 20e6, 0.0, 0.0, 0.0)
    del solve["hbi"]
    with pytest.raises(ValueError, match="no 'hbi' table"):
        compute_regional_payoffs(solve, ["CHA"], hbi_market=hbi_market)
