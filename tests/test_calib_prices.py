"""Tests for src/calib_prices.py: the calibration price bases of the R3 experiment."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

import calib_prices as cp
from config import model_settings as ms
from supply_curves import curve_class_for

OK_STATUS = {"OptimalGlobal", "OptimalLocal", "Solved", "SolvedUnique"}

CURVES = {
    "exp": {"scale": 400.0, "rate": 0.002},
    "power": {"anchor": 350.0, "a": 2.0, "exponent": 0.8, "q_min": 1.0},
    "linear": {"intercept": 300.0, "slope": 0.5},
    "log_linear": {"anchor": 380.0, "a": 30.0, "b": 0.2, "q_min": 1.0},
    "sigma": {"lower": 300.0, "delta": 200.0, "midpoint": 50.0, "steepness": 0.1},
    "sigma_anchored": {"anchor": 320.0, "delta": 150.0, "midpoint": 40.0, "steepness": 0.05, "q_min": 1.0},
}


@pytest.mark.parametrize("ctype", sorted(CURVES))
def test_scale_curve_price_multiplies_cost_not_carbon(ctype):
    spec = {"type": ctype, "params": dict(CURVES[ctype])}
    scaled = cp.scale_curve_price(spec, 1.3)
    base = curve_class_for(ctype)(**spec["params"])
    new = curve_class_for(ctype)(**scaled["params"])
    for q in (5.0, 60.0):
        assert new.evaluate(qty_mt=q) == pytest.approx(1.3 * base.evaluate(qty_mt=q))
        assert new.evaluate(qty_mt=q, carbon_price=80.0) == pytest.approx(1.3 * base.evaluate(qty_mt=q) + 80.0)
    assert spec["params"] == CURVES[ctype]  # input not mutated


def test_scale_curve_price_elasticity_curve():
    spec = {"type": "elasticity", "params": {"base_price": 500.0, "base_qty_mt": 40.0, "eta": 1.2}}
    new = curve_class_for("elasticity")(**cp.scale_curve_price(spec, 1.3)["params"])
    base = curve_class_for("elasticity")(**spec["params"])
    # price = 1.3 * cost + carbon: the scaled curve supplies at (1.3 p + cp) what the base does at p
    assert new.evaluate(price=1.3 * 600.0 + 50.0, carbon_price=50.0) == pytest.approx(base.evaluate(price=600.0))


def test_wedge_paths():
    assert cp.wedge_factor("constant", 2050, 2022) == 1.0
    assert cp.wedge_factor("linear_to_2050", 2022, 2022) == pytest.approx(1.0)
    assert cp.wedge_factor("linear_to_2050", 2036, 2022) == pytest.approx(0.5)
    assert cp.wedge_factor("linear_to_2050", 2060, 2022) == 0.0
    w = cp.wedge_for_year({"A": 1.2, "B": 0.9}, 2036, 2022, path="linear_to_2050")
    assert w == pytest.approx({"A": 1.1, "B": 0.95})
    with pytest.raises(ValueError):
        cp.wedge_factor("fade", 2030, 2022)


def _mix(rows):
    return pd.DataFrame(rows, columns=["year", "region", "price_idx_hs6", "v_keur", "exports_t"])


def test_relative_price_and_world_unit_value():
    mix = _mix([
        (2021, "A", 1.2, 600.0, 500.0), (2022, "A", 1.5, 900.0, 600.0),
        (2022, "B", 0.8, 300.0, 400.0),
    ])
    r = cp.relative_mix_adjusted_price(mix, ["A", "B", "C"], [2021, 2022])
    assert r["A"] == pytest.approx(np.sqrt(1.2 * 1.5))
    assert r["B"] == pytest.approx(0.8)
    assert "C" not in r
    assert cp.world_unit_value(mix, 2022) == pytest.approx(1200.0 * 1000 / 1000.0)


def _grey_fits(cap_a=1e9):
    # Linear curves, price = 400 + q (A) and 300 + 2q (B), q in Mt
    return pd.DataFrame([
        {"region": "A", "fit_model": "linear", "_intercept": 400.0, "_slope": 1.0, "max_supply_Mt": cap_a},
        {"region": "B", "fit_model": "linear", "_intercept": 300.0, "_slope": 2.0, "max_supply_Mt": 1e9},
    ])


def test_cost_prices_with_capacity_cap():
    cost = cp.grey_cost_prices(_grey_fits(cap_a=50.0), ["A", "B"], 2022, {"A": 80e6, "B": 100e6})
    assert cost.loc["A", "cost"] == pytest.approx(450.0)   # capped at 50 Mt
    assert bool(cost.loc["A", "capped"])
    assert cost.loc["B", "cost"] == pytest.approx(500.0)


def test_reference_prices_per_basis():
    kw = dict(regions=["A", "B"], unit_value={"A": 1200.0, "B": 700.0}, production_t={"A": 100e6, "B": 100e6},
              calib_year=2022, grey_fits=_grey_fits(),
              mix=_mix([(2022, "A", 1.25, 1000.0, 1000.0), (2022, "B", 0.75, 1000.0, 1000.0)]), ref_years=[2022])
    uv, w_uv, _ = cp.reference_prices("unit_value", **kw)
    assert uv == {"A": 1200.0, "B": 700.0} and set(w_uv.values()) == {1.0}

    cost, _, _ = cp.reference_prices("cost", **kw)
    assert cost == pytest.approx({"A": 500.0, "B": 500.0})

    muv, _, _ = cp.reference_prices("mix_adjusted_uv", **kw)
    assert muv == pytest.approx({"A": 1250.0, "B": 750.0})  # world uv 1000 x r

    mix, wedge, diag = cp.reference_prices("mix_adjusted", **kw)
    # equal production and costs: Gamma = r / mean(r) = 1.25, 0.75; P0 = Gamma * cost
    assert wedge == pytest.approx({"A": 1.25, "B": 0.75})
    assert mix == pytest.approx({"A": 625.0, "B": 375.0})
    assert np.average(list(wedge.values()), weights=[100, 100]) == pytest.approx(1.0)


def test_mix_adjusted_wedge_is_one_when_relative_prices_follow_cost():
    kw = dict(regions=["A", "B"], unit_value={"A": 1.0, "B": 1.0}, production_t={"A": 100e6, "B": 50e6},
              calib_year=2022, grey_fits=_grey_fits(),
              mix=_mix([(2022, "A", 1.0, 1.0, 1.0), (2022, "B", 0.8, 1.0, 1.0)]), ref_years=[2022])
    # cost A = 500, B = 400 -> r proportional to cost
    _, wedge, _ = cp.reference_prices("mix_adjusted", **kw)
    assert wedge == pytest.approx({"A": 1.0, "B": 1.0})


# ---------------------------------------------------------
# Benchmark replication at each price basis (real inputs, GAMS)
# ---------------------------------------------------------

@pytest.mark.parametrize("basis", ms.CALIB_PRICE_BASES)
def test_calibration_year_reproduced_at_each_price_basis(basis):
    """Calibrating at a basis's reference prices and solving the calibration year (legacy
    single-good model, observed tonnes as demand, no policy) reproduces observed flows,
    domestic sales and production, with domestic prices equal to the new reference prices."""
    from core_equation import solve_trade_model
    from processing import load_and_process_data
    from projection import load_raw_future_inputs

    year, region_set = ms.FUTURE_BASE_CALIB_YEAR, "REMIND"
    needed = [ms.model_input_path(ms.region_set_file(k, region_set)) for k in ("A4", "A3F", "A3H")]
    if not all(p.exists() for p in needed):
        pytest.skip("model inputs not available")
    raw = load_raw_future_inputs(grey_supply_source="steel_iq", region_set=region_set)
    data = load_and_process_data(
        pd.read_parquet(needed[0]), pd.read_parquet(needed[1]), year_min=year, year_max=year,
        trade_category=ms.TRADE_CATEGORY, prod_category=ms.PROD_CATEGORY,
        include_tariffs_in_tc=ms.INCLUDE_TARIFFS_IN_TC,
    )
    regions = data["regions"]
    elas = ms.ELAS_VALIDATION.copy()
    recal = cp.recalibrate(basis, calib_year=year, region_set=region_set, regions=regions,
                           elasticities=elas, grey_fits=raw.grey_exp_curve_fits)
    prod = data["production"][data["production"]["t"] == year].set_index("i")
    received_t = (prod["domestic_qty"] + prod["total_import_qty"]).to_dict()
    drivers = {"green_grey_nest": "none", "exog_qdc": received_t, "carbon_tax_enabled": False}
    res = solve_trade_model(year, regions, recal.params, drivers, elas, verbose=False)
    assert getattr(res["status"], "name", str(res["status"])) in OK_STATUS, res["status"]

    obs = data["trade"][data["trade"]["t"] == year].groupby(["i", "j"])["weight"].sum()
    sim = res["q_ij"].set_index(["i", "j"])["quantity"]
    flows = pd.concat([obs.rename("obs"), sim.rename("sim")], axis=1).fillna(0.0)
    flows = flows[(flows.index.get_level_values(0) != flows.index.get_level_values(1)) & (flows["obs"] > 1e5)]
    assert (flows["sim"] / flows["obs"] - 1.0).abs().max() < 1e-6

    rel = lambda s, o: float((s.reindex(regions) / o.reindex(regions) - 1.0).abs().max())
    assert rel(res["qd"].set_index("i")["q_dom"], prod["domestic_qty"]) < 1e-6
    assert rel(res["qsc"].set_index("i")["production"], prod["prod"]) < 1e-6
    assert rel(res["pd"].set_index("i")["price_dom"], recal.diagnostics["ref_price"]) < 1e-6


# ---------------------------------------------------------
# Wedge options: median benchmark (--wedge-benchmark) and additive form (--wedge-form)
# ---------------------------------------------------------

@pytest.mark.parametrize("ctype", sorted(CURVES))
def test_shift_curve_price_adds_constant_not_carbon(ctype):
    spec = {"type": ctype, "params": dict(CURVES[ctype])}
    shifted = cp.shift_curve_price(spec, 75.0)
    assert shifted["type"] == ("exp_off" if ctype == "exp" else ctype)
    base = curve_class_for(ctype)(**spec["params"])
    new = curve_class_for(shifted["type"])(**shifted["params"])
    for q in (5.0, 60.0):
        assert new.evaluate(qty_mt=q) == pytest.approx(base.evaluate(qty_mt=q) + 75.0)
        assert new.evaluate(qty_mt=q, carbon_price=80.0) == pytest.approx(base.evaluate(qty_mt=q) + 155.0)
    assert spec["params"] == CURVES[ctype]  # input not mutated
    # Shifting twice accumulates; scaling an exp_off curve scales the offset too.
    again = cp.shift_curve_price(shifted, -75.0)
    assert curve_class_for(again["type"])(**again["params"]).evaluate(qty_mt=20.0) == pytest.approx(
        base.evaluate(qty_mt=20.0))
    scaled = cp.scale_curve_price(shifted, 1.3)
    assert curve_class_for(scaled["type"])(**scaled["params"]).evaluate(qty_mt=20.0) == pytest.approx(
        1.3 * new.evaluate(qty_mt=20.0))


def test_shift_curve_price_rejects_elasticity_curve():
    spec = {"type": "elasticity", "params": {"base_price": 500.0, "base_qty_mt": 40.0, "eta": 1.2}}
    with pytest.raises(ValueError, match="No additive price field"):
        cp.shift_curve_price(spec, 10.0)


def test_exp_off_is_not_an_upstream_fit_model():
    from supply_curves import registered_fit_models
    assert "exp_off" not in registered_fit_models()
    assert "exp" in registered_fit_models()


def test_additive_and_multiplicative_wedge_agree_at_calibration_output():
    """At the calibration output (curve price = c_i) both forms give Gamma_i * c_i; away
    from it the additive form keeps the curve's EUR/t slope, the multiplicative one scales it."""
    q0 = 30.0
    specs = {r: {"type": "exp", "params": {"scale": s, "rate": 0.01}} for r, s in (("A", 400.0), ("B", 500.0))}
    cost = {r: curve_class_for("exp")(**sp["params"]).evaluate(qty_mt=q0) for r, sp in specs.items()}
    wedge = {"A": 1.25, "B": 0.9}
    mult = cp.apply_price_wedge({"grey": specs}, wedge, form="mult")["grey"]
    add = cp.apply_price_wedge({"grey": specs}, wedge, cost=cost, form="add")["grey"]
    ev = lambda sp, q: curve_class_for(sp["type"])(**sp["params"]).evaluate(qty_mt=q)
    for r in specs:
        assert ev(mult[r], q0) == pytest.approx(wedge[r] * cost[r])
        assert ev(add[r], q0) == pytest.approx(wedge[r] * cost[r])
        assert ev(add[r], 60.0) - ev(add[r], q0) == pytest.approx(ev(specs[r], 60.0) - ev(specs[r], q0))
    with pytest.raises(ValueError, match="needs the calibration costs"):
        cp.apply_price_wedge({"grey": specs}, wedge, form="add")


def test_weighted_median():
    x = pd.Series({"A": 0.8, "B": 1.0, "C": 1.5})
    assert cp.weighted_median(x, pd.Series({"A": 1.0, "B": 1.0, "C": 1.0})) == 1.0
    assert cp.weighted_median(x, pd.Series({"A": 0.1, "B": 0.2, "C": 0.7})) == 1.5
    assert cp.weighted_median(x, pd.Series({"A": 0.6, "B": 0.2, "C": 0.2})) == 0.8


def test_wedge_option_key_tags():
    tag = lambda **k: ms.calib_price_key_tag("mix_adjusted", "constant", wedge_avg=True, wedge_lambda=1.0, **k)
    assert tag() == "_pb-mixw-gavg"
    assert tag(wedge_benchmark="median") == "_pb-mixw-gavg-gmed"
    assert tag(wedge_benchmark="median", wedge_form="add") == "_pb-mixw-gavg-gmed-add"
    assert ms.calib_price_key_tag("cost", "constant", wedge_benchmark="median", wedge_form="add") == "_pb-cost"


@pytest.mark.parametrize("wedge_avg", [False, True])
def test_median_benchmark_rescales_gamma_only(monkeypatch, wedge_avg):
    """--wedge-benchmark median: Gamma divided by one constant, its production-weighted median
    is 1, and P0 = Gamma * c_i still (so relative base-year prices are unchanged)."""
    from projection import load_raw_future_inputs

    year, region_set = ms.FUTURE_BASE_CALIB_YEAR, "REMIND"
    needed = [ms.model_input_path(ms.region_set_file(k, region_set)) for k in ("A4", "A3F", "A3H")]
    if not all(p.exists() for p in needed):
        pytest.skip("model inputs not available")
    raw = load_raw_future_inputs(grey_supply_source="steel_iq", region_set=region_set)
    _, prod = cp._year_data(region_set, year)
    regions = sorted(prod.index)
    monkeypatch.setattr(ms, "CALIB_WEDGE_AVG", wedge_avg)
    run = {}
    for bench in ("mean", "median"):
        monkeypatch.setattr(ms, "CALIB_WEDGE_BENCHMARK", bench)
        run[bench] = cp.recalibrate("mix_adjusted", calib_year=year, region_set=region_set, regions=regions,
                                    elasticities=ms.ELAS_VALIDATION.copy(),
                                    grey_fits=raw.grey_exp_curve_fits)
    g_mean, g_med = pd.Series(run["mean"].wedge), pd.Series(run["median"].wedge)
    ratio = g_mean / g_med
    assert ratio.max() / ratio.min() - 1.0 < 1e-12
    d = run["median"].diagnostics
    w = d[[f"prod_mt_{y}" for y in ms.PRICE_REF_YEARS]].mean(axis=1) if wedge_avg else d["production_mt"]
    assert cp.weighted_median(g_med, w) == pytest.approx(1.0)
    assert (d["ref_price"] - g_med * d["cost"]).abs().max() < 1e-9
