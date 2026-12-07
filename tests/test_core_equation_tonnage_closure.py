"""Mass-balance tests for the tonnage closure (eq_tonnes, matched to the CES composite qdc).

With exogenous demand, every CES level is unnormalised, so composites (qdc, qd, qm, qm_e)
don't add up in tonnes. eq_tonnes imposes demand on the physical leaves (domestic tech-e
steel + imported tonnes) instead; together with per-tech market clearing this must give
production == demand in tonnes, per region and globally. Uses a small synthetic 3-region
model with deliberately dispersed prices (green much dearer than grey), which is exactly
the case that produced the ~150-220 Mt phantom tonnes before the closure. Requires a GAMS
license (solves with PATH).
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from core_equation import solve_trade_model

REGIONS = ["AAA", "BBB", "CCC"]
DEMAND_T = {"AAA": 100e6, "BBB": 80e6, "CCC": 120e6}
ELAS = {"sigma_dom": 4.0, "sigma_imp": 6.0, "sigma_tech": 8.0, "eps_d": 0.1, "eta_s": 1.2}
OK_STATUS = {"OptimalGlobal", "OptimalLocal", "Solved", "SolvedUnique"}


def _params():
    df_alpha = pd.DataFrame(
        [[o, d, 0.5] for d in REGIONS for o in REGIONS if o != d], columns=["i", "j", "alpha"]
    )
    df_theta = pd.DataFrame([[r, 0.7] for r in REGIONS], columns=["j", "delta_dom"])
    base_levels = {
        "tc0": {(o, d): (0.0 if o == d else 0.05) for o in REGIONS for d in REGIONS},
        "QDC0": dict(DEMAND_T),
        "QSC0": dict(DEMAND_T),
        "PD0": {"AAA": 450.0, "BBB": 520.0, "CCC": 600.0},
        "PM0": {"AAA": 560.0, "BBB": 540.0, "CCC": 500.0},
        "PDC0": {"AAA": 480.0, "BBB": 525.0, "CCC": 570.0},
    }
    return df_alpha, df_theta, base_levels


def _elasticity_curve(price, qty_mt, eta=1.5):
    return {"type": "elasticity", "params": {"base_price": price, "base_qty_mt": qty_mt, "eta": eta}}


def _drivers(nest):
    drivers = {
        "green_grey_nest": nest,
        "exog_qdc": dict(DEMAND_T),
        "carbon_tax_enabled": False,
        "green_grey_share_mode": "equal",
    }
    if nest == "ces":
        drivers["supply_curves_by_tech"] = {
            "fossil": {"AAA": _elasticity_curve(420, 90), "BBB": _elasticity_curve(480, 70), "CCC": _elasticity_curve(560, 100)},
            "RES": {"AAA": _elasticity_curve(800, 5), "BBB": _elasticity_curve(700, 8), "CCC": _elasticity_curve(900, 4)},
        }
    return drivers


def _status_ok(status):
    return getattr(status, "name", str(status)) in OK_STATUS


@pytest.mark.parametrize("nest", ["ces", "none"])
def test_production_equals_demand_in_tonnes(nest):
    res = solve_trade_model(2035, REGIONS, _params(), _drivers(nest), dict(ELAS), variant="no_cet", verbose=False)
    assert _status_ok(res["status"]), res["status"]

    demand_total = sum(DEMAND_T.values())
    production_total = float(res["qsc"]["production"].sum())
    assert production_total == pytest.approx(demand_total, rel=1e-6)

    received = res["qdc"].set_index("i")["q_tot"]
    for reg, dem in DEMAND_T.items():
        assert float(received[reg]) == pytest.approx(dem, rel=1e-6)


def test_reported_psc_is_tonnage_weighted_producer_price():
    """psc (CES model) is the tonnage-weighted average of psc_e, so psc * qsc equals the
    per-tech production value; with no carbon price the net average equals the gross one."""
    res = solve_trade_model(2035, REGIONS, _params(), _drivers("ces"), dict(ELAS), variant="no_cet", verbose=False)
    psc = res["psc"].set_index("i")
    qsc = res["qsc"].set_index("i")["production"]
    tech = res["qsc_e"].merge(res["psc_e"], on=["e", "region"])
    value_by_reg = (tech["production_e"] * tech["price_supply_e"]).groupby(tech["region"]).sum()
    for reg in REGIONS:
        assert float(psc.at[reg, "price_agg"]) * float(qsc[reg]) == pytest.approx(float(value_by_reg[reg]), rel=1e-6)
        assert float(psc.at[reg, "price_agg_net"]) == pytest.approx(float(psc.at[reg, "price_agg"]), rel=1e-9)
    # No longer the base-year starting value (PD0).
    assert any(abs(float(psc.at[reg, "price_agg"]) - _params()[2]["PD0"][reg]) > 1.0 for reg in REGIONS)


def _carbon_drivers(nest):
    """Drivers with a carbon price in AAA only, CBAM on and export rebates on, so every
    delivered-price component (trade, CBAM, rebate) is non-zero somewhere."""
    drivers = _drivers(nest)
    drivers.update({
        "carbon_tax_enabled": True, "cbam_enabled": True, "export_subsidy_enabled": True,
        "carbon_price_override": True, "carbon_price": {"AAA": 100.0, "BBB": 0.0, "CCC": 0.0},
        "emission_factor": {"AAA": 1.8, "BBB": 2.0, "CCC": 1.5},
    })
    return drivers


def test_price_reporting_matches_ces_spending_identities():
    """Average EUR/t prices must reproduce CES spending exactly: per tech and importer,
    sum_i q_ij * p_ij = pm_e * qm_e; per region, pc_avg * tonnes = pdc * qdc_composite."""
    res = solve_trade_model(2035, REGIONS, _params(), _carbon_drivers("ces"), dict(ELAS), variant="no_cet", verbose=False)
    assert _status_ok(res["status"]), res["status"]

    pij = res["p_ij_e"]
    assert (pij["p_cbam"] > 0).any() and (pij["p_rebate"] > 0).any()
    assert ((pij["p_prod"] + pij["p_trade"] + pij["p_cbam"] - pij["p_rebate"]) - pij["p_deliv"]).abs().max() < 1e-9

    imp = res["pm_avg_e"].merge(res["qm_e"], on=["e", "region"]).merge(res["pm_e"], on=["e", "region"])
    lhs = imp["pm_avg"] * imp["imports_t"]
    rhs = imp["price_imp_e"] * imp["q_imp_e"]
    assert ((lhs / rhs) - 1.0).abs().max() < 1e-6

    ppt = res["price_per_tonne"].set_index("region")
    pdc = res["pdc"].set_index("i")["price_comp"]
    comp = res["qdc_composite"].set_index("i")["q_comp"]
    for reg, dem in DEMAND_T.items():
        assert ppt.at[reg, "pc_avg"] * dem == pytest.approx(pdc[reg] * comp[reg], rel=1e-6)

    mf = res["money_flows"].set_index("region")
    parts = mf["spending_prod"] + mf["spending_trade"] + mf["spending_cbam"] - mf["spending_rebate"]
    assert ((parts / mf["spending"]) - 1.0).abs().max() < 1e-9
    # Domestic carbon revenue only where the carbon price is (AAA), CBAM revenue only in AAA
    # (the only region whose carbon price exceeds an exporter's), rebates only paid by AAA.
    assert mf.at["AAA", "carbon_revenue_dom"] > 0 and mf.at["BBB", "carbon_revenue_dom"] == 0
    assert mf.at["AAA", "cbam_revenue"] > 0 and mf.at["BBB", "cbam_revenue"] == 0
    assert mf.at["AAA", "rebate_cost"] > 0 and mf.at["CCC", "rebate_cost"] == 0


def test_price_reporting_single_tech_model():
    res = solve_trade_model(2035, REGIONS, _params(), _carbon_drivers("none"), dict(ELAS), variant="no_cet", verbose=False)
    assert _status_ok(res["status"]), res["status"]
    ppt = res["price_per_tonne"].set_index("region")
    pdc = res["pdc"].set_index("i")["price_comp"]
    comp = res["qdc_composite"].set_index("i")["q_comp"]
    for reg, dem in DEMAND_T.items():
        assert ppt.at[reg, "pc_avg"] * dem == pytest.approx(pdc[reg] * comp[reg], rel=1e-6)


def _scaled_inputs(k):
    """Synthetic CES inputs with every price-like quantity multiplied by k: supply-curve
    price parameters, the CO2 price (so carbon costs, CBAM and rebates) and the base price
    levels. Trade costs are ad valorem and quantities are in tonnes, so they stay as is."""
    df_alpha, df_theta, base_levels = _params()
    base_levels = dict(base_levels)
    for key in ("PD0", "PM0", "PDC0"):
        base_levels[key] = {r: v * k for r, v in base_levels[key].items()}
    drivers = _carbon_drivers("ces")
    drivers["carbon_price"] = {r: v * k for r, v in drivers["carbon_price"].items()}
    drivers["supply_curves_by_tech"] = {
        tech: {reg: {"type": c["type"], "params": {**c["params"], "base_price": c["params"]["base_price"] * k}}
               for reg, c in curves.items()}
        for tech, curves in drivers["supply_curves_by_tech"].items()
    }
    return (df_alpha, df_theta, base_levels), drivers


def _values(res, table, keys, col):
    return res[table].set_index(keys)[col].sort_index()


def test_homogeneity_prices_scale_quantities_unchanged():
    """The model is homogeneous of degree 1 in prices: multiplying every price-like input
    by k multiplies every price by k and leaves every quantity unchanged (with carbon
    price, CBAM and export rebates active)."""
    k = 2.5
    base = solve_trade_model(2035, REGIONS, *_scaled_inputs(1.0), dict(ELAS), variant="no_cet", verbose=False)
    scaled = solve_trade_model(2035, REGIONS, *_scaled_inputs(k), dict(ELAS), variant="no_cet", verbose=False)
    assert _status_ok(base["status"]) and _status_ok(scaled["status"])

    quantities = [("qsc_e", ["e", "region"], "production_e"), ("qd_e", ["e", "region"], "q_dom_e"),
                  ("q_ij_e", ["e", "i", "j"], "quantity_e"), ("qdc_composite", ["i"], "q_comp")]
    for table, keys, col in quantities:
        a, b = _values(base, table, keys, col), _values(scaled, table, keys, col)
        assert ((b - a).abs() / (a.abs() + 1.0)).max() < 1e-6, table

    prices = [("psc_e", ["e", "region"], "price_supply_e"), ("pm_e", ["e", "region"], "price_imp_e"),
              ("pd", ["i"], "price_dom"), ("pm", ["i"], "price_imp"), ("pdc", ["i"], "price_comp")]
    for table, keys, col in prices:
        a, b = _values(base, table, keys, col), _values(scaled, table, keys, col)
        assert ((b / (k * a)) - 1.0).abs().max() < 1e-6, table


def test_zero_carbon_price_equals_no_policy():
    """Carbon tax, CBAM and export rebates switched on with a zero CO2 price must give
    exactly the no-policy solution."""
    no_policy = solve_trade_model(2035, REGIONS, _params(), _drivers("ces"), dict(ELAS), variant="no_cet", verbose=False)
    zero = _carbon_drivers("ces")
    zero["carbon_price"] = {r: 0.0 for r in REGIONS}
    zero_policy = solve_trade_model(2035, REGIONS, _params(), zero, dict(ELAS), variant="no_cet", verbose=False)
    assert _status_ok(no_policy["status"]) and _status_ok(zero_policy["status"])

    for table, keys, col in [("qsc_e", ["e", "region"], "production_e"), ("q_ij_e", ["e", "i", "j"], "quantity_e"),
                             ("psc_e", ["e", "region"], "price_supply_e"), ("pdc", ["i"], "price_comp")]:
        a, b = _values(no_policy, table, keys, col), _values(zero_policy, table, keys, col)
        assert ((b - a).abs() / (a.abs() + 1.0)).max() < 1e-9, table
    mf = zero_policy["money_flows"]
    assert mf[["cbam_revenue", "rebate_cost", "carbon_revenue_dom"]].abs().to_numpy().max() == 0.0


def test_ces_diagnostics_report_closed_balance():
    res = solve_trade_model(2035, REGIONS, _params(), _drivers("ces"), dict(ELAS), variant="no_cet", verbose=False)
    assert res["_tech_demand_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert res["tonnage_residual"]["residual"].abs().max() < 1e-6 * max(DEMAND_T.values())
    # The CES composite is reported separately and is not forced to equal tonnes.
    assert "q_comp" in res["qdc_composite"].columns
