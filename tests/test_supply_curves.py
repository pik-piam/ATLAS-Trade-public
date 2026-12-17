"""Tests for src/supply_curves.py -- the SupplyCurve strategy/registry abstraction.
Exercises only evaluate()/from_fit_row()/from_base_year()/registry dispatch (pure
Python, no GAMSPy Container/solve involved), mirroring the existing
test_core_equation_zero_beta_flags.py test's scope.
"""

import math
import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

from supply_curves import (
    ElasticitySupplyCurve,
    ExponentialSupplyCurve,
    LinearSupplyCurve,
    LogLinearSupplyCurve,
    PowerSupplyCurve,
    SigmaAnchoredSupplyCurve,
    SigmaSupplyCurve,
    build_curve_from_fit_row,
    curve_class_for,
    group_curves_by_type,
    registered_fit_models,
)


def test_exponential_evaluate_matches_hand_computed_value():
    curve = ExponentialSupplyCurve(scale=800.0, rate=0.001)
    assert curve.evaluate(qty_mt=100.0) == pytest.approx(800.0 * math.exp(0.1))


def test_exponential_evaluate_clamps_at_max_exp_arg():
    curve = ExponentialSupplyCurve(scale=800.0, rate=1.0)
    # rate*qty = 1000 >> MAX_EXP_ARG=10 -- must clamp, not overflow.
    clamped = curve.evaluate(qty_mt=1000.0)
    assert clamped == pytest.approx(800.0 * math.exp(10.0))


def test_exponential_evaluate_adds_carbon_price():
    curve = ExponentialSupplyCurve(scale=800.0, rate=0.001)
    assert curve.evaluate(qty_mt=0.0, carbon_price=50.0) == pytest.approx(800.0 + 50.0)


def test_power_evaluate_matches_hand_computed_value():
    # Real confirmed row: region CAZ, A_10a_trace_supply_curves_fit_summary_REMIND.parquet,
    # fit_model="power", year=2030.
    curve = PowerSupplyCurve(anchor=844.4115203260046, a=9.498440565035843,
                              exponent=0.360828296851791, q_min=0.1)
    # At qty_mt == q_min, the (qty**exp - q_min**exp) term vanishes -> price == anchor.
    assert curve.evaluate(qty_mt=0.1) == pytest.approx(844.4115203260046)


def test_linear_evaluate_matches_hand_computed_value():
    curve = LinearSupplyCurve(intercept=867.023071, slope=0.103934)
    assert curve.evaluate(qty_mt=1000.0) == pytest.approx(867.023071 + 0.103934 * 1000.0)


def test_log_linear_evaluate_at_q_min_equals_anchor():
    # Real confirmed row: region EUR, A_10a, 2030 (see plan doc "Third finding").
    curve = LogLinearSupplyCurve(anchor=891.6985, a=15.362949, b=0.300090, q_min=0.1)
    assert curve.evaluate(qty_mt=0.1) == pytest.approx(891.6985)


def test_log_linear_evaluate_matches_hand_computed_value():
    curve = LogLinearSupplyCurve(anchor=891.6985, a=15.362949, b=0.300090, q_min=0.1)
    qty = 700.0
    expected = 891.6985 + 15.362949 * math.log(qty / 0.1) + 0.300090 * (qty - 0.1)
    assert curve.evaluate(qty_mt=qty) == pytest.approx(expected)


def test_sigma_evaluate_matches_hand_computed_value():
    # Real confirmed row: region CHA, A_10a_trace_supply_curves_selected_fit_REMIND.parquet,
    # fit_model="sigma", year=2030. fit_equation = "LCOX(supply) = 771.9395 +
    # 198.874384 / (1 + exp(-0.003074 * (supply - 403.608749)))".
    lower, delta, midpoint, steepness = 771.939503, 198.874384, 403.608749, 0.003074
    curve = SigmaSupplyCurve(lower=lower, delta=delta, midpoint=midpoint, steepness=steepness)
    qty = 1000.0
    expected = lower + delta / (1 + math.exp(-steepness * (qty - midpoint)))
    assert curve.evaluate(qty_mt=qty) == pytest.approx(expected)


def test_sigma_evaluate_clamps_at_max_exp_arg():
    # midpoint far above qty -> steepness*(midpoint-qty) >> MAX_EXP_ARG=10; must clamp,
    # not overflow, and saturate toward the lower asymptote.
    curve = SigmaSupplyCurve(lower=800.0, delta=200.0, midpoint=1_000_000.0, steepness=1.0)
    clamped = curve.evaluate(qty_mt=1.0)
    assert clamped == pytest.approx(800.0 + 200.0 / (1 + math.exp(10.0)))


def test_sigma_evaluate_adds_carbon_price():
    curve = SigmaSupplyCurve(lower=800.0, delta=200.0, midpoint=400.0, steepness=0.003)
    base = curve.evaluate(qty_mt=100.0)
    assert curve.evaluate(qty_mt=100.0, carbon_price=30.0) == pytest.approx(base + 30.0)


def test_sigma_from_fit_row_scales_lower_and_delta_but_not_midpoint_or_steepness():
    row = {
        "fit_model": "sigma",
        "sigma_lower": 100.0,
        "sigma_delta": 50.0,
        "sigma_midpoint_Mt": 400.0,
        "sigma_steepness": 0.003,
    }
    curve = build_curve_from_fit_row(row, price_scale=2.0)
    assert curve.lower == pytest.approx(200.0)
    assert curve.delta == pytest.approx(100.0)
    assert curve.midpoint == pytest.approx(400.0)
    assert curve.steepness == pytest.approx(0.003)


def test_sigma_anchored_evaluate_at_q_min_equals_anchor():
    # Real confirmed row: region CAZ, A_10a_trace_supply_curves_selected_fit_REMIND.parquet,
    # fit_model="sigma_anchored", year=2030.
    curve = SigmaAnchoredSupplyCurve(
        anchor=844.411520, delta=918766.251670, midpoint=-1493.180276,
        steepness=0.006130, q_min=0.1,
    )
    assert curve.evaluate(qty_mt=0.1) == pytest.approx(844.411520)


def test_sigma_anchored_evaluate_matches_hand_computed_value():
    # Same CAZ 2030 row; fit_equation = "LCOX(supply) = 844.4115 + 918766.251670 *
    # (1 / (1 + exp(-0.006130 * (supply - -1493.180276))) - 1 / (1 + exp(-0.006130 *
    # (0.1000 - -1493.180276))))".
    anchor, delta, midpoint, steepness, q_min = 844.411520, 918766.251670, -1493.180276, 0.006130, 0.1
    curve = SigmaAnchoredSupplyCurve(anchor=anchor, delta=delta, midpoint=midpoint,
                                      steepness=steepness, q_min=q_min)
    qty = 500.0
    expected = anchor + delta * (
        1 / (1 + math.exp(-steepness * (qty - midpoint)))
        - 1 / (1 + math.exp(-steepness * (q_min - midpoint)))
    )
    assert curve.evaluate(qty_mt=qty) == pytest.approx(expected)


def test_sigma_anchored_from_fit_row_scales_anchor_and_delta_but_not_midpoint_steepness_or_qmin():
    row = {
        "fit_model": "sigma_anchored",
        "anchor_cost_EUR_p_t": 800.0,
        "sigma_anchored_delta_EUR_p_t": 900000.0,
        "sigma_anchored_midpoint_Mt": -1500.0,
        "sigma_anchored_steepness": 0.006,
        "min_supply_Mt": 0.1,
    }
    curve = build_curve_from_fit_row(row, price_scale=2.0)
    assert curve.anchor == pytest.approx(1600.0)
    assert curve.delta == pytest.approx(1_800_000.0)
    assert curve.midpoint == pytest.approx(-1500.0)
    assert curve.steepness == pytest.approx(0.006)
    assert curve.q_min == pytest.approx(0.1)


def test_elasticity_from_base_year_reproduces_base_point_at_base_price():
    curve = ElasticitySupplyCurve.from_base_year(base_price=800.0, base_qty_mt=50.0, eta=1.2)
    assert curve.evaluate(price=800.0, carbon_price=0.0) == pytest.approx(50.0)


def test_elasticity_evaluate_responds_to_carbon_price_like_legacy_A_sup():
    # Mirrors core_equation.py's legacy A_sup formula:
    # qsc == (QSC0/Q_SCALE) / PD0**eta * (pd - carbon_price)**eta
    base_price, base_qty, eta = 800.0, 50.0, 1.2
    curve = ElasticitySupplyCurve.from_base_year(base_price, base_qty, eta)
    price, carbon_price = 900.0, 30.0
    expected = base_qty * ((price - carbon_price) / base_price) ** eta
    assert curve.evaluate(price=price, carbon_price=carbon_price) == pytest.approx(expected)


def test_registry_dispatches_ols_and_linear_to_same_class():
    assert curve_class_for("ols") is LinearSupplyCurve
    assert curve_class_for("linear") is LinearSupplyCurve


def test_registry_is_case_insensitive():
    assert curve_class_for("EXP") is ExponentialSupplyCurve


def test_registry_raises_clear_error_for_unsupported_fit_model():
    with pytest.raises(ValueError, match="quadratic"):
        curve_class_for("quadratic")


def test_registry_dispatches_sigma_variants_to_distinct_classes():
    assert curve_class_for("sigma") is SigmaSupplyCurve
    assert curve_class_for("sigma_anchored") is SigmaAnchoredSupplyCurve


def test_registered_fit_models_excludes_internal_elasticity_type():
    models = registered_fit_models()
    assert "elasticity" not in models
    assert {"exp", "power", "linear", "ols", "log_linear", "sigma", "sigma_anchored"} <= models


def test_group_curves_by_type_partitions_correctly():
    curves = {
        "A": ExponentialSupplyCurve(scale=1.0, rate=0.1),
        "B": PowerSupplyCurve(anchor=1.0, a=1.0, exponent=0.5, q_min=0.1),
        "C": ExponentialSupplyCurve(scale=2.0, rate=0.2),
    }
    groups = group_curves_by_type(curves)
    assert set(groups[ExponentialSupplyCurve].keys()) == {"A", "C"}
    assert set(groups[PowerSupplyCurve].keys()) == {"B"}


def test_from_fit_row_applies_price_scale_to_price_fields_only():
    row = {"fit_model": "exp", "exp_scale": 100.0, "exp_rate": 0.001}
    curve = build_curve_from_fit_row(row, price_scale=2.0)
    assert curve.scale == pytest.approx(200.0)
    assert curve.rate == pytest.approx(0.001)  # rate is dimensionless, not price-scaled


def test_power_from_fit_row_scales_anchor_and_a_but_not_exponent_or_qmin():
    row = {
        "fit_model": "power",
        "anchor_cost_EUR_p_t": 100.0,
        "power_a": 10.0,
        "power_exponent_p": 0.5,
        "min_supply_Mt": 0.1,
    }
    curve = build_curve_from_fit_row(row, price_scale=2.0)
    assert curve.anchor == pytest.approx(200.0)
    assert curve.a == pytest.approx(20.0)
    assert curve.exponent == pytest.approx(0.5)
    assert curve.q_min == pytest.approx(0.1)


def test_linear_from_fit_row_expects_canonical_column_names():
    row = {"fit_model": "linear", "_intercept": 800.0, "_slope": 0.1}
    curve = build_curve_from_fit_row(row, price_scale=1.0)
    assert curve.intercept == pytest.approx(800.0)
    assert curve.slope == pytest.approx(0.1)


def test_elasticity_curve_has_no_from_fit_row_support():
    with pytest.raises(NotImplementedError):
        ElasticitySupplyCurve.from_fit_row({"fit_model": "elasticity"})


# --- integral(): area under the marginal-cost curve, used for producer surplus ---

def test_linear_integral_matches_closed_form():
    curve = LinearSupplyCurve(intercept=400.0, slope=2.0)
    # integral_0^50 (400 + 2 s) ds = 400*50 + 50**2
    assert curve.integral(50.0) == pytest.approx(400.0 * 50.0 + 50.0 ** 2)


def test_exponential_integral_matches_closed_form():
    curve = ExponentialSupplyCurve(scale=500.0, rate=0.01)
    expected = 500.0 / 0.01 * (math.exp(0.01 * 120.0) - 1.0)
    assert curve.integral(120.0) == pytest.approx(expected, rel=1e-8)


def test_integral_excludes_carbon_price_and_is_zero_at_zero():
    curve = LinearSupplyCurve(intercept=400.0, slope=2.0)
    assert curve.integral(0.0) == 0.0
    assert curve.integral(-5.0) == 0.0


def test_log_linear_integral_holds_cost_flat_below_q_min():
    curve = LogLinearSupplyCurve(anchor=600.0, a=10.0, b=0.0, q_min=5.0)
    # Below q_min the cost is the anchor; the integral up to q_min is a rectangle.
    assert curve.integral(5.0) == pytest.approx(600.0 * 5.0)


def test_integral_floors_negative_marginal_cost_at_zero():
    curve = LinearSupplyCurve(intercept=-100.0, slope=10.0)
    # MC < 0 on [0, 10) is floored to 0; remaining area: integral_10^20 (10 s - 100) ds = 500
    assert curve.integral(20.0) == pytest.approx(500.0, rel=1e-4)


def test_elasticity_integral_matches_inverse_curve_closed_form():
    curve = ElasticitySupplyCurve.from_base_year(base_price=500.0, base_qty_mt=100.0, eta=1.0)
    # eta = 1 -> inverse price(q) = 5 q -> integral_0^100 = 5 * 100**2 / 2
    assert curve.integral(100.0) == pytest.approx(25000.0)
