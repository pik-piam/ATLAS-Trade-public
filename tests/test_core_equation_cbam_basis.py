"""Tests for the averaged CBAM bases (drivers["cbam_basis"] = "import_mix" / "production_mix").

Under an averaged basis every tonne shipped i -> j pays gap[i,j] * ef_avg, the same for every
technology, with ef_avg solved inside the MCP:
    import_mix     ef_imp[i,j] = sum_e ef[e,i] q_ij_e / sum_e q_ij_e   (i's shipments to j)
    production_mix ef_prod[i]  = sum_e ef[e,i] qsc_e / qsc            (i's production)
The export rebate follows the same basis. Same synthetic 3-region model as
test_core_equation_tonnage_closure.py; requires a GAMS license (solves with PATH).
"""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from core_equation import solve_trade_model
from policy import cbam_basis_from_drivers, compute_cbam_gaps
from test_core_equation_tonnage_closure import ELAS, REGIONS, _carbon_drivers, _drivers, _params, _status_ok, _values

EF_FOSSIL = {"AAA": 1.8, "BBB": 2.0, "CCC": 1.5}  # as in _carbon_drivers
CO2_PRICE = {"AAA": 100.0, "BBB": 0.0, "CCC": 0.0}


def _solve(basis, **overrides):
    drivers = _carbon_drivers("ces")
    if basis is not None:
        drivers["cbam_basis"] = basis
    drivers.update(overrides)
    res = solve_trade_model(2035, REGIONS, _params(), drivers, dict(ELAS), variant="no_cet", verbose=False)
    assert _status_ok(res["status"]), res["status"]
    return res


def _ef(tech, reg):
    return EF_FOSSIL[reg] if tech == "fossil" else 0.0


def test_policy_gaps_and_basis_validation():
    drivers = _carbon_drivers("ces")
    cbam_gap, rebate_gap = compute_cbam_gaps(drivers, REGIONS, 2035)
    assert cbam_gap[("BBB", "AAA")] == 100.0 and cbam_gap[("AAA", "BBB")] == 0.0
    assert rebate_gap[("AAA", "BBB")] == 100.0 and rebate_gap[("BBB", "AAA")] == 0.0
    assert all(v == 0.0 for (o, d), v in cbam_gap.items() if o == d or d != "AAA")

    drivers["export_subsidy_pct"] = 0.5
    drivers["cbam_enabled"] = False
    cbam_gap, rebate_gap = compute_cbam_gaps(drivers, REGIONS, 2035)
    assert max(cbam_gap.values()) == 0.0 and rebate_gap[("AAA", "CCC")] == 50.0

    assert cbam_basis_from_drivers({}) == "tech"
    with pytest.raises(ValueError):
        cbam_basis_from_drivers({"cbam_basis": "average"})


def test_tech_basis_is_the_default():
    default, tech = _solve(None), _solve("tech")
    for table, keys, col in [("q_ij_e", ["e", "i", "j"], "quantity_e"), ("psc_e", ["e", "region"], "price_supply_e")]:
        assert (_values(default, table, keys, col) - _values(tech, table, keys, col)).abs().max() == 0.0, table
    assert tech["carbon_policy"]["cbam_ef_avg"] is None
    # Per-tech basis: RES pays no CBAM.
    pij = tech["p_ij_e"]
    assert (pij.loc[(pij["e"] == "RES") & (pij["j"] == "AAA"), "p_cbam"] == 0.0).all()


@pytest.mark.parametrize("basis", ["import_mix", "production_mix"])
def test_all_fossil_reproduces_tech_basis(basis):
    """With no green steel at all, every average is the fossil emission factor."""
    override = {"tech_share_override": {"fossil": 1.0, "RES": 0.0}}
    tech, avg = _solve("tech", **override), _solve(basis, **override)
    for table, keys, col in [("q_ij_e", ["e", "i", "j"], "quantity_e"), ("qsc_e", ["e", "region"], "production_e"),
                             ("psc_e", ["e", "region"], "price_supply_e"), ("pdc", ["i"], "price_comp")]:
        a, b = _values(tech, table, keys, col), _values(avg, table, keys, col)
        if table == "psc_e":
            # RES produces nothing here, so its price is not pinned down -- compare fossil only.
            a, b = a.loc["fossil"], b.loc["fossil"]
        assert ((b - a).abs() / (a.abs() + 1.0)).max() < 1e-6, table


def test_import_mix_matches_realised_shipments():
    res = _solve("import_mix")
    ef_imp = res["carbon_policy"]["cbam_ef_avg"]
    flows = res["q_ij_e"]
    flows = flows[flows["i"] != flows["j"]]
    for (o, d), ef in ef_imp.items():
        if o == d or (d != "AAA" and o != "AAA"):
            assert ef == 0.0  # no gap, fixed at 0
            continue
        pair = flows[(flows["i"] == o) & (flows["j"] == d)]
        realised = sum(_ef(t, o) * q for t, q in zip(pair["e"], pair["quantity_e"])) / pair["quantity_e"].sum()
        assert ef == pytest.approx(realised, rel=1e-6), (o, d)
        assert 0.0 < ef < EF_FOSSIL[o]  # a genuine mix of grey and green

    # One charge per tonne for every tech, RES included: CBAM on imports into AAA, rebate on
    # AAA's exports.
    pij = res["p_ij_e"].set_index(["e", "i", "j"])
    for o in ("BBB", "CCC"):
        expected = ef_imp[(o, "AAA")] * CO2_PRICE["AAA"]
        assert pij.at[("RES", o, "AAA"), "p_cbam"] == pytest.approx(expected, rel=1e-9)
        assert pij.at[("fossil", o, "AAA"), "p_cbam"] == pytest.approx(expected, rel=1e-9)
    for d in ("BBB", "CCC"):
        expected = ef_imp[("AAA", d)] * CO2_PRICE["AAA"]
        assert pij.at[("RES", "AAA", d), "p_rebate"] == pytest.approx(expected, rel=1e-9)
    assert res["money_flows"].set_index("region").at["AAA", "cbam_revenue"] > 0


@pytest.mark.parametrize("basis", ["import_mix", "production_mix"])
def test_rebate_only_solves_to_a_real_equilibrium(basis):
    """Rebate without CBAM: import_mix used to fall into a spurious corner (all prices at
    their floor) before the two-stage solve -- prices must stay at a real level."""
    res = _solve(basis, cbam_enabled=False)
    ef = res["carbon_policy"]["cbam_ef_avg"]
    ef_aaa = [ef[("AAA", d)] for d in ("BBB", "CCC")] if basis == "import_mix" else [ef["AAA"]]
    assert all(0.0 < v < EF_FOSSIL["AAA"] for v in ef_aaa)
    assert (res["psc_e"]["price_supply_e"] > 100.0).all()
    assert res["money_flows"].set_index("region").at["AAA", "rebate_cost"] > 0


def test_production_mix_matches_realised_production():
    res = _solve("production_mix")
    ef_prod = res["carbon_policy"]["cbam_ef_avg"]
    prod = res["qsc_e"]
    for reg in REGIONS:
        rows = prod[prod["region"] == reg]
        realised = sum(_ef(t, reg) * q for t, q in zip(rows["e"], rows["production_e"])) / rows["production_e"].sum()
        assert ef_prod[reg] == pytest.approx(realised, rel=1e-6), reg

    # The charge depends only on the exporter's production mix, not on what it ships.
    pij = res["p_ij_e"].set_index(["e", "i", "j"])
    for o in ("BBB", "CCC"):
        for t in ("fossil", "RES"):
            assert pij.at[(t, o, "AAA"), "p_cbam"] == pytest.approx(ef_prod[o] * CO2_PRICE["AAA"], rel=1e-9)


@pytest.mark.parametrize("basis", ["import_mix", "production_mix"])
def test_zero_gap_charges_nothing(basis):
    no_policy = solve_trade_model(2035, REGIONS, _params(), _drivers("ces"), dict(ELAS), variant="no_cet", verbose=False)
    zero = _solve(basis, carbon_price={r: 0.0 for r in REGIONS})
    for table, keys, col in [("q_ij_e", ["e", "i", "j"], "quantity_e"), ("psc_e", ["e", "region"], "price_supply_e")]:
        a, b = _values(no_policy, table, keys, col), _values(zero, table, keys, col)
        assert ((b - a).abs() / (a.abs() + 1.0)).max() < 1e-9, table
    assert zero["money_flows"][["cbam_revenue", "rebate_cost"]].abs().to_numpy().max() == 0.0


# --- tech / import-average blend (drivers["cbam_import_weight"]) ---------------------------

def test_import_weight_validation():
    from policy import cbam_import_weight_from_drivers
    assert cbam_import_weight_from_drivers({}) == 0.0
    assert cbam_import_weight_from_drivers({"cbam_import_weight": 0.3}) == 0.3
    with pytest.raises(ValueError):
        cbam_import_weight_from_drivers({"cbam_import_weight": 1.5})
    with pytest.raises(ValueError):
        cbam_import_weight_from_drivers({"cbam_import_weight": 0.3, "cbam_basis": "production_mix"})


@pytest.mark.parametrize("weight,reference", [(0.0, "tech"), (1.0, "import_mix")])
def test_import_weight_endpoints_reproduce_the_pure_bases(weight, reference):
    """w = 0 is the per-tech CBAM, w = 1 the import-average one."""
    blend, ref = _solve("tech", cbam_import_weight=weight), _solve(reference)
    for table, keys, col in [("q_ij_e", ["e", "i", "j"], "quantity_e"), ("psc_e", ["e", "region"], "price_supply_e"),
                             ("pdc", ["i"], "price_comp")]:
        a, b = _values(ref, table, keys, col), _values(blend, table, keys, col)
        assert ((b - a).abs() / (a.abs() + 1.0)).max() < 1e-6, table


def test_import_weight_blends_the_charge_per_tonne():
    """Every tonne of tech e from i to j pays gap * [(1 - w) * ef_e,i + w * ef_imp,ij], the
    rebate blended alike, with ef_imp the realised mix of i's shipments to j."""
    w = 0.3
    res = _solve("tech", cbam_import_weight=w)
    assert res["carbon_policy"]["cbam_import_weight"] == w
    ef_imp = res["carbon_policy"]["cbam_ef_avg"]
    flows = res["q_ij_e"]
    pij = res["p_ij_e"].set_index(["e", "i", "j"])
    for o in ("BBB", "CCC"):
        pair = flows[(flows["i"] == o) & (flows["j"] == "AAA")]
        realised = sum(_ef(t, o) * q for t, q in zip(pair["e"], pair["quantity_e"])) / pair["quantity_e"].sum()
        assert ef_imp[(o, "AAA")] == pytest.approx(realised, rel=1e-6)
        for t in ("fossil", "RES"):
            expected = CO2_PRICE["AAA"] * ((1 - w) * _ef(t, o) + w * ef_imp[(o, "AAA")])
            assert pij.at[(t, o, "AAA"), "p_cbam"] == pytest.approx(expected, rel=1e-9)
    for d in ("BBB", "CCC"):
        for t in ("fossil", "RES"):
            expected = CO2_PRICE["AAA"] * ((1 - w) * _ef(t, "AAA") + w * ef_imp[("AAA", d)])
            assert pij.at[(t, "AAA", d), "p_rebate"] == pytest.approx(expected, rel=1e-9)


def test_rebate_weight_defaults_to_the_cbam_weight():
    from policy import cbam_rebate_import_weight_from_drivers
    assert cbam_rebate_import_weight_from_drivers({"cbam_import_weight": 0.4}) == 0.4
    assert cbam_rebate_import_weight_from_drivers({"cbam_import_weight": 0.4, "cbam_rebate_import_weight": None}) == 0.4
    assert cbam_rebate_import_weight_from_drivers({"cbam_import_weight": 0.4, "cbam_rebate_import_weight": 0.0}) == 0.0
    with pytest.raises(ValueError):
        cbam_rebate_import_weight_from_drivers({"cbam_rebate_import_weight": 0.5, "cbam_basis": "import_mix"})


def test_independent_cbam_and_rebate_weights():
    """CBAM per tech (w = 0) but rebate on the import average (w_r = 1): imports into AAA pay
    the per-tech CBAM (RES exempt), AAA's exports draw the averaged rebate for every tech."""
    res = _solve("tech", cbam_import_weight=0.0, cbam_rebate_import_weight=1.0)
    ef_imp = res["carbon_policy"]["cbam_ef_avg"]
    pij = res["p_ij_e"].set_index(["e", "i", "j"])
    for o in ("BBB", "CCC"):
        assert pij.at[("RES", o, "AAA"), "p_cbam"] == 0.0
        assert pij.at[("fossil", o, "AAA"), "p_cbam"] == pytest.approx(CO2_PRICE["AAA"] * EF_FOSSIL[o], rel=1e-9)
    flows = res["q_ij_e"]
    for d in ("BBB", "CCC"):
        pair = flows[(flows["i"] == "AAA") & (flows["j"] == d)]
        realised = sum(_ef(t, "AAA") * q for t, q in zip(pair["e"], pair["quantity_e"])) / pair["quantity_e"].sum()
        assert ef_imp[("AAA", d)] == pytest.approx(realised, rel=1e-6)
        for t in ("fossil", "RES"):
            assert pij.at[(t, "AAA", d), "p_rebate"] == pytest.approx(CO2_PRICE["AAA"] * ef_imp[("AAA", d)], rel=1e-9)


# --- blend with the production average (drivers["cbam_blend_basis"] = "production_mix") ----

def test_blend_basis_validation():
    from policy import cbam_blend_basis_from_drivers
    assert cbam_blend_basis_from_drivers({}) == "import_mix"
    assert cbam_blend_basis_from_drivers({"cbam_blend_basis": "production_mix"}) == "production_mix"
    with pytest.raises(ValueError):
        cbam_blend_basis_from_drivers({"cbam_blend_basis": "tech"})


def test_production_blend_weight_one_reproduces_production_mix():
    blend = _solve("tech", cbam_import_weight=1.0, cbam_blend_basis="production_mix")
    ref = _solve("production_mix")
    for table, keys, col in [("q_ij_e", ["e", "i", "j"], "quantity_e"), ("psc_e", ["e", "region"], "price_supply_e")]:
        a, b = _values(ref, table, keys, col), _values(blend, table, keys, col)
        assert ((b - a).abs() / (a.abs() + 1.0)).max() < 1e-6, table


def test_production_blend_charge_per_tonne():
    w, w_r = 0.3, 0.6
    res = _solve("tech", cbam_import_weight=w, cbam_rebate_import_weight=w_r, cbam_blend_basis="production_mix")
    ef_prod = res["carbon_policy"]["cbam_ef_avg"]
    prod = res["qsc_e"]
    for reg in REGIONS:
        rows = prod[prod["region"] == reg]
        realised = sum(_ef(t, reg) * q for t, q in zip(rows["e"], rows["production_e"])) / rows["production_e"].sum()
        assert ef_prod[reg] == pytest.approx(realised, rel=1e-6), reg
    pij = res["p_ij_e"].set_index(["e", "i", "j"])
    for o in ("BBB", "CCC"):
        for t in ("fossil", "RES"):
            expected = CO2_PRICE["AAA"] * ((1 - w) * _ef(t, o) + w * ef_prod[o])
            assert pij.at[(t, o, "AAA"), "p_cbam"] == pytest.approx(expected, rel=1e-9)
    for d in ("BBB", "CCC"):
        for t in ("fossil", "RES"):
            expected = CO2_PRICE["AAA"] * ((1 - w_r) * _ef(t, "AAA") + w_r * ef_prod["AAA"])
            assert pij.at[(t, "AAA", d), "p_rebate"] == pytest.approx(expected, rel=1e-9)
