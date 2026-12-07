"""Benchmark replication: solving the calibration year at its own calibrated parameters,
with observed tonnes received as demand and no carbon policy, must reproduce the observed
equilibrium -- bilateral flows, domestic sales, production and prices.

This is the standard consistency check of a calibrated CES trade model: if it fails, the
calibration and the model equations disagree (e.g. theta calibrated on import tonnes
instead of the CES import composite). Runs the single-tech (legacy) model used by
run_history_validation.py on the real model inputs; skipped when they're not available.
Requires a GAMS license.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
from core_equation import solve_trade_model
from parameters import calibrate_model_params
from processing import load_and_process_data

OK_STATUS = {"OptimalGlobal", "OptimalLocal", "Solved", "SolvedUnique"}
MIN_FLOW_T = 1e5  # compare bilateral flows above 0.1 Mt (zero flows carry an alpha floor)


def _inputs(region_set):
    paths = [ms.model_input_path(ms.region_set_file(k, region_set)) for k in ("A4", "A3F")]
    if not all(p.exists() for p in paths):
        pytest.skip(f"model inputs for {region_set} not available")
    return [pd.read_parquet(p) for p in paths]


@pytest.mark.parametrize("region_set,year", [
    ("REMIND", ms.FUTURE_BASE_CALIB_YEAR),
    ("REMIND", ms.VALID_BASE_YEAR),
    # ATLAS 2022: CAM exports 0.96 Mt but produces 0.56 Mt (UKR: +0.04 Mt) -- re-exports /
    # transit trade that the model cannot represent (exports <= production), so CAM's flows
    # come out ~38% low and its partners' by up to ~2.5%. A data-treatment decision
    # (e.g. scale re-exporters' bilateral flows to production), not a model error.
    pytest.param("ATLAS", ms.FUTURE_BASE_CALIB_YEAR, marks=pytest.mark.xfail(
        reason="re-exports in ATLAS 2022 (CAM, UKR) exceed production", strict=False)),
])
def test_calibration_year_is_reproduced(region_set, year):
    prod_raw, trade_raw = _inputs(region_set)
    data = load_and_process_data(
        prod_raw, trade_raw, year_min=year, year_max=year,
        trade_category=ms.TRADE_CATEGORY, prod_category=ms.PROD_CATEGORY,
        include_tariffs_in_tc=ms.INCLUDE_TARIFFS_IN_TC,
    )
    elas = ms.ELAS_VALIDATION.copy()
    params = calibrate_model_params(year, data, elas, variant="no_cet")
    regions = data["regions"]
    prod = data["production"][data["production"]["t"] == year].set_index("i")
    received_t = (prod["domestic_qty"] + prod["total_import_qty"]).to_dict()

    drivers = {"green_grey_nest": "none", "exog_qdc": received_t, "carbon_tax_enabled": False}
    res = solve_trade_model(year, regions, params, drivers, elas, variant="no_cet", verbose=False)
    assert getattr(res["status"], "name", str(res["status"])) in OK_STATUS, res["status"]

    obs = data["trade"][data["trade"]["t"] == year].groupby(["i", "j"])["weight"].sum()
    sim = res["q_ij"].set_index(["i", "j"])["quantity"]
    flows = pd.concat([obs.rename("obs"), sim.rename("sim")], axis=1).fillna(0.0)
    flows = flows[(flows.index.get_level_values(0) != flows.index.get_level_values(1)) & (flows["obs"] > MIN_FLOW_T)]
    assert (flows["sim"] / flows["obs"] - 1.0).abs().max() < 1e-6

    rel = lambda sim_s, obs_s: float((sim_s.reindex(regions) / obs_s.reindex(regions) - 1.0).abs().max())
    assert rel(res["qd"].set_index("i")["q_dom"], prod["domestic_qty"]) < 1e-6
    assert rel(res["qsc"].set_index("i")["production"], prod["prod"]) < 1e-6
    assert rel(res["pd"].set_index("i")["price_dom"], prod["ref_price"]) < 1e-6


def _single_tech_case(tech, zero_share_curve_type):
    year, region_set = ms.FUTURE_BASE_CALIB_YEAR, "REMIND"
    prod_raw, trade_raw = _inputs(region_set)
    data = load_and_process_data(
        prod_raw, trade_raw, year_min=year, year_max=year,
        trade_category=ms.TRADE_CATEGORY, prod_category=ms.PROD_CATEGORY,
        include_tariffs_in_tc=ms.INCLUDE_TARIFFS_IN_TC,
    )
    elas = ms.ELAS_VALIDATION.copy()
    params = calibrate_model_params(year, data, elas, variant="no_cet")
    base_levels = params[2]
    regions = data["regions"]
    prod = data["production"][data["production"]["t"] == year].set_index("i")
    received_t = (prod["domestic_qty"] + prod["total_import_qty"]).to_dict()

    # Active tech: elasticity curve through each region's observed (output, price) point.
    active_curve = {reg: {"type": "elasticity", "params": {
        "base_price": float(base_levels["PD0"][reg]),
        "base_qty_mt": float(base_levels["QSC0"][reg]) / ms.Q_SCALE,
        "eta": float(elas["eta_s"])}} for reg in regions}
    # Zero-share tech: a price-of-quantity curve (finite price at zero output), like the
    # fitted curves of real runs -- or the elasticity fallback form, see the xfail test.
    zero_curve = active_curve if zero_share_curve_type == "elasticity" else {
        reg: {"type": "linear", "params": {"intercept": float(base_levels["PD0"][reg]), "slope": 1.0}}
        for reg in regions}
    other = "RES" if tech == "fossil" else "fossil"
    drivers = {
        "green_grey_nest": "ces",
        "supply_curves_by_tech": {tech: active_curve, other: zero_curve},
        "tech_share_override": {tech: 1.0, other: 0.0},
        "exog_qdc": received_t,
        "carbon_tax_enabled": False,
    }
    res = solve_trade_model(year, regions, params, drivers, elas, variant="no_cet", verbose=False)
    return res, data, prod, regions, year


@pytest.mark.parametrize("tech", ["fossil", "RES"])
def test_ces_single_tech_reproduces_calibration_year(tech):
    """The CES model (the primary model, also for single-tech runs) with one technology's
    share pinned to 1 must reproduce the calibration year exactly, like the legacy model.
    The active technology's supply curve passes through each region's observed point; the
    zero-share technology has a price-of-quantity curve, as with fitted curves in real runs."""
    res, data, prod, regions, year = _single_tech_case(tech, "linear")
    assert getattr(res["status"], "name", str(res["status"])) in OK_STATUS, res["status"]

    obs = data["trade"][data["trade"]["t"] == year].groupby(["i", "j"])["weight"].sum()
    sim = res["q_ij"].set_index(["i", "j"])["quantity"]
    flows = pd.concat([obs.rename("obs"), sim.rename("sim")], axis=1).fillna(0.0)
    flows = flows[(flows.index.get_level_values(0) != flows.index.get_level_values(1)) & (flows["obs"] > MIN_FLOW_T)]
    assert (flows["sim"] / flows["obs"] - 1.0).abs().max() < 1e-6

    rel = lambda sim_s, obs_s: float((sim_s.reindex(regions) / obs_s.reindex(regions) - 1.0).abs().max())
    active = lambda table, col: res[table][res[table]["e"] == tech].set_index("region")[col]
    assert rel(active("qd_e", "q_dom_e"), prod["domestic_qty"]) < 1e-6
    assert rel(active("qsc_e", "production_e"), prod["prod"]) < 1e-6
    assert rel(active("psc_e", "price_supply_e"), prod["ref_price"]) < 1e-6
    # The zero-share technology carries no production.
    other = res["qsc_e"][res["qsc_e"]["e"] != tech]["production_e"]
    assert float(other.abs().max()) < 1e-6 * float(prod["prod"].sum())


@pytest.mark.xfail(strict=True, reason=(
    "Known edge case: a zero-share technology with an elasticity (quantity-of-price) supply "
    "curve needs a price of 0 at zero output, below the 1e-4 price floor, so PATH reports "
    "InfeasibleLocal although the result is within ~5e-7 of the solution. The elasticity "
    "form is also the automatic fallback for regions without a fitted curve (or with a fit "
    "excluded via ATLAS_HBI_EXCLUDE), so single-tech runs switching such a tech off "
    "would be flagged infeasible."))
def test_ces_single_tech_with_elasticity_curve_on_zero_share_tech():
    res, *_ = _single_tech_case("fossil", "elasticity")
    assert getattr(res["status"], "name", str(res["status"])) in OK_STATUS, res["status"]
