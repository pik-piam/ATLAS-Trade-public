"""Global scrap availability cap (drivers["scrap_cap_Mt"], eq_scrap_cap matched to mu_scrap).

A cap above the uncapped scrap-EAF output must leave the solution unchanged (rent 0); a
cap below it must bind exactly, with one world rent added to every region's scrap price,
and mass balance must still hold. Uses the synthetic 3-region setup of
test_core_equation_tonnage_closure.py with scrap as a third technology. Requires a GAMS
license (solves with PATH).
"""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root / "tests"))

from core_equation import solve_trade_model
from test_core_equation_tonnage_closure import DEMAND_T, ELAS, REGIONS, _drivers, _elasticity_curve, _params, _status_ok


def _scrap_drivers(cap_mt=None):
    drivers = _drivers("ces")
    drivers["supply_curves_by_tech"]["scrap"] = {
        "AAA": _elasticity_curve(430, 30), "BBB": _elasticity_curve(470, 25), "CCC": _elasticity_curve(520, 35),
    }
    if cap_mt is not None:
        drivers["scrap_cap_Mt"] = cap_mt
    return drivers


def _solve(cap_mt=None, nest_drivers=None):
    drivers = nest_drivers if nest_drivers is not None else _scrap_drivers(cap_mt)
    res = solve_trade_model(2035, REGIONS, _params(), drivers, dict(ELAS), variant="no_cet", verbose=False)
    assert _status_ok(res["status"]), res["status"]
    return res


def _scrap_mt(res):
    q = res["qsc_e"]
    return float(q.loc[q["e"] == "scrap", "production_e"].sum()) / 1e6


def _values(res, table, keys, col):
    return res[table].set_index(keys)[col].sort_index()


@pytest.fixture(scope="module")
def uncapped():
    res = _solve()
    assert res["mu_scrap"] is None and res["scrap_cap_Mt"] is None
    assert _scrap_mt(res) > 1.0
    return res


def test_slack_cap_leaves_solution_unchanged(uncapped):
    capped = _solve(cap_mt=2.0 * _scrap_mt(uncapped))
    assert capped["mu_scrap"] == pytest.approx(0.0, abs=1e-6)
    for table, keys, col in [("qsc_e", ["e", "region"], "production_e"), ("q_ij_e", ["e", "i", "j"], "quantity_e"),
                             ("psc_e", ["e", "region"], "price_supply_e"), ("pdc", ["i"], "price_comp")]:
        a, b = _values(uncapped, table, keys, col), _values(capped, table, keys, col)
        assert ((b - a).abs() / (a.abs() + 1.0)).max() < 1e-8, table


def test_binding_cap_holds_exactly_with_one_world_rent(uncapped):
    cap = 0.5 * _scrap_mt(uncapped)
    res = _solve(cap_mt=cap)
    assert _scrap_mt(res) == pytest.approx(cap, rel=1e-6)
    mu = res["mu_scrap"]
    assert mu > 0.0

    # Scrap price = curve cost at the solved output + rent (no carbon price here), in every
    # region: invert the elasticity curve q = q0 * (p_net / p0)^eta at the solved q.
    curves = _scrap_drivers()["supply_curves_by_tech"]["scrap"]
    q = res["qsc_e"].query("e == 'scrap'").set_index("region")["production_e"] / 1e6
    p = res["psc_e"].query("e == 'scrap'").set_index("region")["price_supply_e"]
    for reg, c in curves.items():
        par = c["params"]
        p_net = par["base_price"] * (q[reg] / par["base_qty_mt"]) ** (1.0 / par["eta"])
        assert p[reg] - p_net == pytest.approx(mu, rel=1e-5)

    # Mass balance still holds: production = demand in tonnes, globally.
    assert float(res["qsc"]["production"].sum()) == pytest.approx(sum(DEMAND_T.values()), rel=1e-6)


def test_cap_without_scrap_tech_raises():
    drivers = _drivers("ces")
    drivers["scrap_cap_Mt"] = 10.0
    with pytest.raises(ValueError):
        solve_trade_model(2035, REGIONS, _params(), drivers, dict(ELAS), variant="no_cet", verbose=False)


def test_cap_on_legacy_path_raises():
    drivers = _drivers("none")
    drivers["scrap_cap_Mt"] = 10.0
    with pytest.raises(ValueError):
        solve_trade_model(2035, REGIONS, _params(), drivers, dict(ELAS), variant="no_cet", verbose=False)
