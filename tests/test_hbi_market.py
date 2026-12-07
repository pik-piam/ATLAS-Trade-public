"""HBI market (drivers["hbi_market"]): green steel = EAF conversion cost + HBI bought on an
Armington market (domestic vs imported HBI), with the HBI curve as the one resource shared
by a region's own green steel and its HBI exports.

Uses the synthetic 3-region setup of test_core_equation_tonnage_closure.py, with linear RES
("combined") curves and HBI curves equal to them minus the conversion cost -- the TRACE
relation combined(q) = hbi(q) + c_eaf. Requires a GAMS license (solves with PATH).
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root / "tests"))

from core_equation import solve_trade_model
from hbi_market import dri_trade_costs, trade_cost_years
from test_core_equation_tonnage_closure import (
    ELAS,
    REGIONS,
    _carbon_drivers,
    _drivers,
    _elasticity_curve,
    _params,
    _status_ok,
)

COMBINED = {
    "AAA": (700.0, 6.0),
    "BBB": (640.0, 9.0),
    "CCC": (820.0, 5.0),
}  # intercept, slope (EUR/t, EUR/t/Mt)
C_EAF = {"AAA": 160.0, "BBB": 155.0, "CCC": 170.0}
SURCHARGE = 11.0  # EUR per t of imported HBI


def _linear(intercept, slope):
    return {"type": "linear", "params": {"intercept": intercept, "slope": slope}}


def _hbi_drivers(hbi=True, tc=0.05, scrap=False, tech_share_override=None, surcharge=SURCHARGE):
    drivers = _drivers("ces")
    drivers["supply_curves_by_tech"]["RES"] = {r: _linear(*COMBINED[r]) for r in REGIONS}
    if scrap:
        drivers["supply_curves_by_tech"]["scrap"] = {
            "AAA": _elasticity_curve(430, 30),
            "BBB": _elasticity_curve(470, 25),
            "CCC": _elasticity_curve(520, 35),
        }
    if tech_share_override is not None:
        drivers["tech_share_override"] = tech_share_override
    if hbi:
        drivers["hbi_market"] = {
            "supply_curves": {
                r: _linear(COMBINED[r][0] - C_EAF[r], COMBINED[r][1]) for r in REGIONS
            },
            "conversion_cost": dict(C_EAF),
            "trade_cost": {(o, d): tc for o in REGIONS for d in REGIONS if o != d},
            "hbi_per_t_steel": 1.0,
            "import_surcharge": surcharge,
        }
    return drivers


def _solve(drivers):
    res = solve_trade_model(
        2035, REGIONS, _params(), drivers, dict(ELAS), variant="no_cet", verbose=False
    )
    assert _status_ok(res["status"]), res["status"]
    return res


def _tech(res, table, col):
    return res[table].pivot(index="region", columns="e", values=col)


@pytest.fixture(scope="module")
def no_hbi():
    return _solve(_hbi_drivers(hbi=False))


@pytest.fixture(scope="module")
def traded():
    return _solve(_hbi_drivers(tc=0.05))


def test_off_reports_nothing(no_hbi):
    assert no_hbi["hbi"] is None and no_hbi["qh_ij"] is None


def test_prohibitive_trade_cost_reproduces_integrated_curve(no_hbi):
    """No HBI trade: RES = c_eaf + hbi(q) = combined(q), so the solution is the old one."""
    res = _solve(_hbi_drivers(tc=50.0))
    assert res["hbi"]["hbi_imports"].sum() < 1.0  # tonnes
    for table, col in [("qsc_e", "production_e"), ("psc_e", "price_supply_e")]:
        a, b = _tech(no_hbi, table, col), _tech(res, table, col)
        assert ((b - a).abs() / a.abs()).max().max() < 1e-4, table


def test_hbi_balances_and_cost_identity(traded):
    h = traded["hbi"].set_index("region")
    assert h["hbi_imports"].sum() > 1e5  # HBI is actually traded at 5%
    green = _tech(traded, "qsc_e", "production_e")["RES"]
    for reg in REGIONS:
        assert h.at[reg, "hbi_used"] == pytest.approx(green[reg], rel=1e-6)
        assert h.at[reg, "hbi_used"] == pytest.approx(
            h.at[reg, "hbi_own"] + h.at[reg, "hbi_imports"], rel=1e-9
        )
        assert h.at[reg, "hbi_production"] == pytest.approx(
            h.at[reg, "hbi_own"] + h.at[reg, "hbi_exports"], rel=1e-6
        )
        # Average price paid per tonne = own HBI at the producer price + imports at their
        # delivered price (freight, tariff and import surcharge included).
        spent = (
            h.at[reg, "hbi_own"] * h.at[reg, "hbi_price"]
            + h.at[reg, "hbi_imports"] * h.at[reg, "hbi_import_price"]
        )
        assert h.at[reg, "hbi_cost"] == pytest.approx(spent / h.at[reg, "hbi_used"], rel=1e-6)
    assert h["hbi_exports"].sum() == pytest.approx(h["hbi_imports"].sum(), rel=1e-9)

    flows = traded["qh_ij"]
    assert (flows["p_deliv"] - (flows["p_prod"] * 1.05 + SURCHARGE)).abs().max() < 1e-9
    psc_res = _tech(traded, "psc_e", "price_supply_e")["RES"]
    for reg in REGIONS:
        assert psc_res[reg] == pytest.approx(C_EAF[reg] + h.at[reg, "hbi_cost"], rel=1e-8)


def test_hbi_price_is_on_the_shared_curve(traded):
    """The HBI price sits on the region's HBI curve at total HBI output (own use + exports)."""
    h = traded["hbi"].set_index("region")
    for reg in REGIONS:
        intercept, slope = COMBINED[reg]
        expected = intercept - C_EAF[reg] + slope * h.at[reg, "hbi_production"] / 1e6
        assert h.at[reg, "hbi_price"] == pytest.approx(expected, rel=1e-6)


def test_net_hbi_exporter_pays_more_for_its_own_green_steel(no_hbi, traded):
    """Exporting HBI moves a region up the curve its own green steel uses."""
    h = traded["hbi"].set_index("region")
    net_exp = h["hbi_exports"] - h["hbi_imports"]
    exporter, importer = net_exp.idxmax(), net_exp.idxmin()
    assert net_exp[exporter] > 0 > net_exp[importer]
    before = no_hbi["psc_e"].query("e == 'RES'").set_index("region")["price_supply_e"]
    after = traded["psc_e"].query("e == 'RES'").set_index("region")["price_supply_e"]
    assert after[exporter] > before[exporter]
    assert after[importer] < before[importer]


def test_import_surcharge_shifts_use_towards_own_hbi(traded):
    """Without the surcharge more HBI is imported; with it, every region's own-HBI share is
    higher and imported HBI costs exactly the surcharge more than freight + tariff."""
    free = _solve(_hbi_drivers(surcharge=0.0))["hbi"].set_index("region")
    h = traded["hbi"].set_index("region")
    assert h["hbi_imports"].sum() < free["hbi_imports"].sum()
    assert (h["own_hbi_share"] > free["own_hbi_share"]).all()


def test_with_carbon_price_cbam_and_averaged_basis():
    """Carbon price, CBAM and rebates on, import-mix CBAM basis (RES then draws the averaged
    rebate): solves, and HBI stays carbon-free (green steel = c_eaf + HBI cost)."""
    drivers = _hbi_drivers()
    carbon = _carbon_drivers("ces")
    drivers.update({k: v for k, v in carbon.items() if k != "supply_curves_by_tech"})
    drivers["cbam_basis"] = "import_mix"
    res = _solve(drivers)
    h = res["hbi"].set_index("region")
    psc_res = _tech(res, "psc_e", "price_supply_e")["RES"]
    for reg in REGIONS:
        assert psc_res[reg] == pytest.approx(C_EAF[reg] + h.at[reg, "hbi_cost"], rel=1e-8)


def test_three_tech_with_scrap():
    res = _solve(_hbi_drivers(scrap=True))
    h = res["hbi"].set_index("region")
    green = _tech(res, "qsc_e", "production_e")["RES"]
    assert ((h["hbi_used"] - green).abs() / green).max() < 1e-6
    assert float(res["qsc"]["production"].sum()) == pytest.approx(300e6, rel=1e-6)


def test_res_share_forced_to_zero_switches_hbi_off():
    res = _solve(_hbi_drivers(tech_share_override={"fossil": 1.0, "RES": 0.0}))
    assert res["hbi"]["hbi_used"].max() < 1.0  # tonnes


def test_trade_cost_years_mirror_calibration():
    assert trade_cost_years("2022") == [2022]
    assert trade_cost_years("average-2022") == [2021, 2022, 2023]
    assert trade_cost_years("average-2024") == [2023, 2024]
    assert trade_cost_years("average") == [2023, 2024]


def test_dri_trade_costs_median_fill():
    raw = pd.DataFrame(
        {
            "year": [2022, 2022, 2022, 2022, 2021],
            "exp_region": ["AAA", "AAA", "BBB", "CCC", "CCC"],
            "imp_region": ["BBB", "BBB", "AAA", "AAA", "BBB"],
            "category": ["driron", "driron", "driron", "driron", "driron"],
            "OECD_transport_ad-valorem": [0.04, 0.06, None, 0.10, 0.5],
            "Ad-valorem freight rate": [None, None, 0.08, None, None],
            "tariff_ad-valorem": [0.0, 0.0, 0.02, None, 0.0],
        }
    )
    tc, table = dri_trade_costs(raw, REGIONS, [2022])
    t = table.set_index(["i", "j"])
    assert t.at[("AAA", "BBB"), "freight"] == pytest.approx(0.05)  # mean over HS lines
    assert t.at[("BBB", "AAA"), "freight"] == pytest.approx(0.08)  # UNCTAD backfill
    # Median over observed pairs: freight {0.05, 0.08, 0.10} -> 0.08, tariff {0, 0.02} -> 0.01.
    assert t.at[("CCC", "AAA"), "tariff_filled"] and t.at[
        ("CCC", "AAA"), "tariff"
    ] == pytest.approx(0.01)
    assert t.at[("CCC", "BBB"), "freight_filled"]  # 2021 row is outside the year
    assert tc[("CCC", "BBB")] == pytest.approx(0.08 + 0.01)
    assert len(tc) == 6


def test_steel_alpha_mode_follows_the_steel_import_shares():
    """--hbi-alpha steel: HBI imports by origin use the calibrated steel alpha. With CCC's
    steel imports almost all from AAA, its HBI imports shift to AAA versus equal shares."""
    df_alpha, df_theta, base_levels = _params()
    df_alpha = df_alpha.copy()
    skew = {("AAA", "CCC"): 0.95, ("BBB", "CCC"): 0.05}
    df_alpha["alpha"] = [
        skew.get((o, d), a) for o, d, a in df_alpha[["i", "j", "alpha"]].itertuples(index=False)
    ]

    def solve(mode):
        d = _hbi_drivers()
        d["hbi_market"]["alpha_mode"] = mode
        res = solve_trade_model(
            2035,
            REGIONS,
            (df_alpha, df_theta, base_levels),
            d,
            dict(ELAS),
            variant="no_cet",
            verbose=False,
        )
        assert _status_ok(res["status"]), res["status"]
        return res["qh_ij"].query("j == 'CCC'").set_index("i")["quantity"]

    equal, steel = solve("equal"), solve("steel")
    assert steel["AAA"] / steel.sum() > equal["AAA"] / equal.sum() + 0.2
    assert steel["AAA"] / steel["BBB"] > 5 * equal["AAA"] / equal["BBB"]


@pytest.mark.parametrize("sigma_imp", [20.0, 40.0])
def test_high_hbi_sigma_imp_solves(sigma_imp):
    """The HBI price indices are written relative to a reference price, so (price)^(1-sigma)
    does not underflow to 0 at high elasticities (it did at sigma_imp >= 20: GAMS 'x**y, x=0')."""
    d = _hbi_drivers()
    d["hbi_market"]["sigma_imp"] = sigma_imp
    res = _solve(d)
    h = res["hbi"].set_index("region")
    assert ((h["hbi_used"] - h["green_steel"]).abs() / h["green_steel"]).max() < 1e-6
