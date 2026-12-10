"""Supply-curve functional forms: the extension point for adding a new supply-curve
type without touching core_equation.py's equation-building loop or projection.py's
loader dispatch. Mirrors src/club/club_decision.py's DecisionRule(ABC) pattern.

Each SupplyCurve subclass owns:
    - its own parameter schema (dataclass fields)
    - evaluate(): plain-Python math mirroring the GAMSPy equation, for unit tests and
      for sanity-plotting a curve outside the solver
    - build_group_equation(): a classmethod that builds one vectorized GAMSPy Equation
      (+ backing Parameters) for a whole same-type group of regions at once
    - its own numerical domain guard, where the functional form needs one (e.g. the
      exponential's MAX_EXP_ARG clamp)

Registry keys match the `fit_model`/`selected_fit_model` strings already used by the
upstream data-pipeline repo's curve-fit parquet files (A_9b/A_10a/A_11d), except
"elasticity", which is this repo's own stylised fallback type (not an upstream tag).

Driver-dict schema contract (see core_equation.py / projection.py): a curve is passed
around as a plain tagged dict, {"type": <fit_model>, "params": {...}}, where `params`
keys must match the dataclass field names below exactly:
    exp             -> scale, rate
    power           -> anchor, a, exponent, q_min
    linear/ols      -> intercept, slope
    log_linear      -> anchor, a, b, q_min
    sigma           -> lower, delta, midpoint, steepness
    sigma_anchored  -> anchor, delta, midpoint, steepness, q_min
    elasticity      -> base_price, base_qty_mt, eta
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

Orientation = Literal["price_of_qty", "qty_of_price"]


def _qty_mt(qty_var, q_scale: float):
    """Convert the solver's internal (Q_SCALE-divided) quantity variable to Mt.

    Identity when q_scale == 1e6 (tonnes / 1e6 == Mt already), but kept explicit --
    see config/model_settings.py's Q_SCALE docstring for why this isn't a no-op to
    remove: upstream fit parameters implicitly assume this exact unit convention.
    """
    return qty_var * q_scale / 1e6


class SupplyCurve(ABC):
    """Base class for a per-region supply-curve functional form."""

    fit_model: str
    orientation: Orientation

    @abstractmethod
    def evaluate(self, qty_mt: float | None = None, price: float | None = None,
                 carbon_price: float = 0.0) -> float:
        """Pure-Python evaluation mirroring the GAMSPy equation's math.

        For orientation=="price_of_qty": returns price given qty_mt (price arg unused).
        For orientation=="qty_of_price": returns qty given price (qty_mt arg unused).
        Signature kept uniform across both orientations so callers (tests, plotting)
        don't need to branch on type.
        """

    # Composite-Simpson interval count for integral()'s numerical default (must be even).
    INTEGRAL_STEPS = 400

    def integral(self, qty_mt: float) -> float:
        """Area under the marginal-cost curve (carbon price excluded) from 0 to qty_mt,
        in price units x Mt -- i.e. total variable production cost. Used for producer
        surplus in src/club/club_payoff.py.

        Numerical default for price_of_qty curves: composite Simpson over
        max(0, evaluate(max(s, q_min))). Below a curve's q_min (power/log_linear/
        sigma_anchored), cost is held flat at its value at q_min -- the same floor
        LogLinearSupplyCurve.evaluate() already applies -- rather than extrapolating the
        fit below the smallest quantity it was anchored to; negative marginal costs are
        floored at 0. Both choices only shift the cost of the first q_min Mt, so they
        cancel in any in-vs-out surplus *difference* where production stays above q_min
        in both states.
        """
        if qty_mt <= 0:
            return 0.0
        q_floor = float(getattr(self, "q_min", 0.0) or 0.0)

        def mc(s: float) -> float:
            return max(0.0, self.evaluate(qty_mt=max(s, q_floor)))

        n = self.INTEGRAL_STEPS
        h = qty_mt / n
        total = mc(0.0) + mc(qty_mt)
        for k in range(1, n):
            total += (4.0 if k % 2 else 2.0) * mc(k * h)
        return total * h / 3.0

    @classmethod
    def from_fit_row(cls, row, price_scale: float = 1.0) -> "SupplyCurve":
        raise NotImplementedError(
            f"{cls.__name__} is not constructed from an upstream fit row; "
            f"see its own alternate constructor (e.g. from_base_year)."
        )

    @classmethod
    @abstractmethod
    def build_group_equation(cls, m, name: str, curves: dict, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale: float,
                              description: str = "", price_shift=None):
        """Build and return one populated gamspy.Equation for a whole same-type group.

        curves: {region: SupplyCurve instance}, all of this class, keys == region_set records.
        region_set: gamspy.Set (domain=r), the regions in this group.
        price_var, qty_var: the model's price/quantity gamspy.Variable objects (full domain).
        tech_set: a length-1 gamspy.Set subset of the tech dimension (e.g. {"fossil"}), or
            None if price_var/qty_var have no tech dimension (single-tech/legacy path).
            A length-1 *Set* is required here, not a literal string -- GAMS/PATH's MCP
            matching requires the equation's declared domain to have the same number of
            dimensions as the matched variable, so a 1-D equation cannot be matched
            against a 2-D [e,i] variable even if a literal tech string was used to slice
            it inside the equation body.
        carbon_price_param: the model's carbon-price gamspy.Parameter (matching domain
            shape), or None if no carbon price should be added.
        q_scale: config.model_settings.Q_SCALE, passed explicitly (this module stays
            GAMSPy/config-decoupled so evaluate() has no import-time dependencies).
        price_shift: an optional additive EUR/t term (e.g. a scalar scarcity-rent
            gamspy.Variable), added to the carbon-price term exactly like the carbon cost
            -- on top of the price for price_of_qty curves, subtracted from it for
            qty_of_price ones. None adds nothing.
        """


@dataclass
class ExponentialSupplyCurve(SupplyCurve):
    scale: float
    rate: float

    fit_model = "exp"
    orientation = "price_of_qty"
    MAX_EXP_ARG = 10.0  # Prevents exp(>10) which would be >22,000; exp(20) ~ 485M.

    def evaluate(self, qty_mt=None, price=None, carbon_price=0.0):
        arg = min(self.rate * qty_mt, self.MAX_EXP_ARG)
        return self.scale * math.exp(arg) + carbon_price

    @classmethod
    def from_fit_row(cls, row, price_scale: float = 1.0) -> "ExponentialSupplyCurve":
        return cls(scale=float(row["exp_scale"]) * price_scale, rate=float(row["exp_rate"]))

    @classmethod
    def build_group_equation(cls, m, name, curves, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale, description="",
                              price_shift=None):
        from gamspy import Parameter, Equation
        from gamspy.math import exp as gexp, Min

        scale_p = Parameter(m, f"{name}_scale", domain=[region_set],
                             records=[[reg, c.scale] for reg, c in curves.items()])
        rate_p = Parameter(m, f"{name}_rate", domain=[region_set],
                            records=[[reg, c.rate] for reg, c in curves.items()])
        domain = [tech_set, region_set] if tech_set is not None else [region_set]
        eq = Equation(m, name, domain=domain, description=description)
        pv = price_var[tech_set, region_set] if tech_set is not None else price_var[region_set]
        qv = qty_var[tech_set, region_set] if tech_set is not None else qty_var[region_set]
        cp = _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift)
        rhs = scale_p[region_set] * gexp(Min(rate_p[region_set] * _qty_mt(qv, q_scale), cls.MAX_EXP_ARG)) + cp
        _assign_equation(eq, tech_set, region_set, pv, rhs)
        return eq


@dataclass
class ExpOffsetSupplyCurve(ExponentialSupplyCurve):
    """Exponential curve shifted by a constant: price = scale * exp(rate * q) + offset.

    Internal type, never an upstream fit tag: made from an "exp" curve by the additive
    calibration wedge (calib_prices.shift_curve_price, --wedge-form add)."""
    offset: float = 0.0

    fit_model = "exp_off"

    def evaluate(self, qty_mt=None, price=None, carbon_price=0.0):
        return super().evaluate(qty_mt=qty_mt, carbon_price=carbon_price) + self.offset

    @classmethod
    def from_fit_row(cls, row, price_scale: float = 1.0):
        raise NotImplementedError("'exp_off' curves are derived from 'exp' curves, not read from fit files")

    @classmethod
    def build_group_equation(cls, m, name, curves, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale, description="",
                              price_shift=None):
        from gamspy import Parameter, Equation
        from gamspy.math import exp as gexp, Min

        scale_p = Parameter(m, f"{name}_scale", domain=[region_set],
                             records=[[reg, c.scale] for reg, c in curves.items()])
        rate_p = Parameter(m, f"{name}_rate", domain=[region_set],
                            records=[[reg, c.rate] for reg, c in curves.items()])
        off_p = Parameter(m, f"{name}_offset", domain=[region_set],
                           records=[[reg, c.offset] for reg, c in curves.items()])
        domain = [tech_set, region_set] if tech_set is not None else [region_set]
        eq = Equation(m, name, domain=domain, description=description)
        pv = price_var[tech_set, region_set] if tech_set is not None else price_var[region_set]
        qv = qty_var[tech_set, region_set] if tech_set is not None else qty_var[region_set]
        cp = _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift)
        rhs = (scale_p[region_set] * gexp(Min(rate_p[region_set] * _qty_mt(qv, q_scale), cls.MAX_EXP_ARG))
               + off_p[region_set] + cp)
        _assign_equation(eq, tech_set, region_set, pv, rhs)
        return eq


@dataclass
class PowerSupplyCurve(SupplyCurve):
    anchor: float
    a: float
    exponent: float
    q_min: float

    fit_model = "power"
    orientation = "price_of_qty"

    def evaluate(self, qty_mt=None, price=None, carbon_price=0.0):
        return (self.anchor + self.a * (qty_mt ** self.exponent - self.q_min ** self.exponent)
                + carbon_price)

    @classmethod
    def from_fit_row(cls, row, price_scale: float = 1.0) -> "PowerSupplyCurve":
        return cls(
            anchor=float(row["anchor_cost_EUR_p_t"]) * price_scale,
            a=float(row["power_a"]) * price_scale,
            exponent=float(row["power_exponent_p"]),
            q_min=float(row["min_supply_Mt"]),
        )

    @classmethod
    def build_group_equation(cls, m, name, curves, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale, description="",
                              price_shift=None):
        from gamspy import Parameter, Equation

        anchor_p = Parameter(m, f"{name}_anchor", domain=[region_set],
                              records=[[reg, c.anchor] for reg, c in curves.items()])
        a_p = Parameter(m, f"{name}_a", domain=[region_set],
                         records=[[reg, c.a] for reg, c in curves.items()])
        exponent_p = Parameter(m, f"{name}_exponent", domain=[region_set],
                                records=[[reg, c.exponent] for reg, c in curves.items()])
        qmin_p = Parameter(m, f"{name}_qmin", domain=[region_set],
                            records=[[reg, c.q_min] for reg, c in curves.items()])
        domain = [tech_set, region_set] if tech_set is not None else [region_set]
        eq = Equation(m, name, domain=domain, description=description)
        pv = price_var[tech_set, region_set] if tech_set is not None else price_var[region_set]
        qv = qty_var[tech_set, region_set] if tech_set is not None else qty_var[region_set]
        cp = _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift)
        qty_mt = _qty_mt(qv, q_scale)
        rhs = (anchor_p[region_set]
               + a_p[region_set] * (qty_mt ** exponent_p[region_set] - qmin_p[region_set] ** exponent_p[region_set])
               + cp)
        _assign_equation(eq, tech_set, region_set, pv, rhs)
        return eq


@dataclass
class LinearSupplyCurve(SupplyCurve):
    intercept: float
    slope: float

    fit_model = "linear"
    orientation = "price_of_qty"

    def evaluate(self, qty_mt=None, price=None, carbon_price=0.0):
        return self.intercept + self.slope * qty_mt + carbon_price

    @classmethod
    def from_fit_row(cls, row, price_scale: float = 1.0) -> "LinearSupplyCurve":
        # Caller (projection.py) normalizes each source's actual column spelling to the
        # canonical "_intercept"/"_slope" names before rows reach here -- see
        # projection.py's _normalize_linear_columns().
        return cls(
            intercept=float(row["_intercept"]) * price_scale,
            slope=float(row["_slope"]) * price_scale,
        )

    @classmethod
    def build_group_equation(cls, m, name, curves, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale, description="",
                              price_shift=None):
        from gamspy import Parameter, Equation

        intercept_p = Parameter(m, f"{name}_intercept", domain=[region_set],
                                 records=[[reg, c.intercept] for reg, c in curves.items()])
        slope_p = Parameter(m, f"{name}_slope", domain=[region_set],
                             records=[[reg, c.slope] for reg, c in curves.items()])
        domain = [tech_set, region_set] if tech_set is not None else [region_set]
        eq = Equation(m, name, domain=domain, description=description)
        pv = price_var[tech_set, region_set] if tech_set is not None else price_var[region_set]
        qv = qty_var[tech_set, region_set] if tech_set is not None else qty_var[region_set]
        cp = _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift)
        rhs = intercept_p[region_set] + slope_p[region_set] * _qty_mt(qv, q_scale) + cp
        _assign_equation(eq, tech_set, region_set, pv, rhs)
        return eq


@dataclass
class LogLinearSupplyCurve(SupplyCurve):
    anchor: float
    a: float
    b: float
    q_min: float

    fit_model = "log_linear"
    orientation = "price_of_qty"

    def evaluate(self, qty_mt=None, price=None, carbon_price=0.0):
        # log(qty/q_min) is undefined at qty=0 (and the one-sided limit is price -> -inf,
        # not a usable value for a positive price variable either) -- floor qty at q_min
        # so price holds flat at `anchor` for any qty <= q_min rather than extrapolating
        # the fitted curve below the smallest quantity it was actually anchored to.
        qty_mt = max(qty_mt, self.q_min)
        return (self.anchor + self.a * math.log(qty_mt / self.q_min) + self.b * (qty_mt - self.q_min)
                + carbon_price)

    @classmethod
    def from_fit_row(cls, row, price_scale: float = 1.0) -> "LogLinearSupplyCurve":
        return cls(
            anchor=float(row["anchor_cost_EUR_p_t"]) * price_scale,
            a=float(row["loglin_a_EUR_p_t"]) * price_scale,
            b=float(row["loglin_b_EUR_p_t_per_Mt"]) * price_scale,
            q_min=float(row["min_supply_Mt"]),
        )

    @classmethod
    def build_group_equation(cls, m, name, curves, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale, description="",
                              price_shift=None):
        from gamspy import Parameter, Equation
        from gamspy.math import log as glog, Max

        anchor_p = Parameter(m, f"{name}_anchor", domain=[region_set],
                              records=[[reg, c.anchor] for reg, c in curves.items()])
        a_p = Parameter(m, f"{name}_a", domain=[region_set],
                         records=[[reg, c.a] for reg, c in curves.items()])
        b_p = Parameter(m, f"{name}_b", domain=[region_set],
                         records=[[reg, c.b] for reg, c in curves.items()])
        qmin_p = Parameter(m, f"{name}_qmin", domain=[region_set],
                            records=[[reg, c.q_min] for reg, c in curves.items()])
        domain = [tech_set, region_set] if tech_set is not None else [region_set]
        eq = Equation(m, name, domain=domain, description=description)
        pv = price_var[tech_set, region_set] if tech_set is not None else price_var[region_set]
        qv = qty_var[tech_set, region_set] if tech_set is not None else qty_var[region_set]
        cp = _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift)
        # Floor qty at q_min (see evaluate()'s docstring comment): log(qty/q_min) is
        # undefined at qty=0, and price would otherwise have to extrapolate to -inf as
        # qty -> 0, which no positive price variable can represent. Below q_min, this
        # holds price flat at `anchor` instead of extrapolating the fitted curve.
        qty_mt = Max(_qty_mt(qv, q_scale), qmin_p[region_set])
        rhs = (anchor_p[region_set]
               + a_p[region_set] * glog(qty_mt / qmin_p[region_set])
               + b_p[region_set] * (qty_mt - qmin_p[region_set])
               + cp)
        _assign_equation(eq, tech_set, region_set, pv, rhs)
        return eq


@dataclass
class SigmaSupplyCurve(SupplyCurve):
    """Plain logistic (S-curve) fit: A_10a's "sigma" fit_model.

    price(qty) = lower + delta / (1 + exp(-steepness * (qty - midpoint)))

    `lower` is the curve's lower asymptote and `lower + delta` its upper asymptote --
    unlike SigmaAnchoredSupplyCurve, this form is not pinned to pass through any
    particular (qty, price) point.
    """

    lower: float
    delta: float
    midpoint: float
    steepness: float

    fit_model = "sigma"
    orientation = "price_of_qty"
    MAX_EXP_ARG = 10.0  # Caps the sigmoid's exponent; mirrors ExponentialSupplyCurve's guard.

    def evaluate(self, qty_mt=None, price=None, carbon_price=0.0):
        arg = min(self.steepness * (self.midpoint - qty_mt), self.MAX_EXP_ARG)
        return self.lower + self.delta / (1 + math.exp(arg)) + carbon_price

    @classmethod
    def from_fit_row(cls, row, price_scale: float = 1.0) -> "SigmaSupplyCurve":
        return cls(
            lower=float(row["sigma_lower"]) * price_scale,
            delta=float(row["sigma_delta"]) * price_scale,
            midpoint=float(row["sigma_midpoint_Mt"]),
            steepness=float(row["sigma_steepness"]),
        )

    @classmethod
    def build_group_equation(cls, m, name, curves, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale, description="",
                              price_shift=None):
        from gamspy import Parameter, Equation
        from gamspy.math import exp as gexp, Min

        lower_p = Parameter(m, f"{name}_lower", domain=[region_set],
                             records=[[reg, c.lower] for reg, c in curves.items()])
        delta_p = Parameter(m, f"{name}_delta", domain=[region_set],
                             records=[[reg, c.delta] for reg, c in curves.items()])
        midpoint_p = Parameter(m, f"{name}_midpoint", domain=[region_set],
                                records=[[reg, c.midpoint] for reg, c in curves.items()])
        steepness_p = Parameter(m, f"{name}_steepness", domain=[region_set],
                                 records=[[reg, c.steepness] for reg, c in curves.items()])
        domain = [tech_set, region_set] if tech_set is not None else [region_set]
        eq = Equation(m, name, domain=domain, description=description)
        pv = price_var[tech_set, region_set] if tech_set is not None else price_var[region_set]
        qv = qty_var[tech_set, region_set] if tech_set is not None else qty_var[region_set]
        cp = _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift)
        qty_mt = _qty_mt(qv, q_scale)
        arg = Min(steepness_p[region_set] * (midpoint_p[region_set] - qty_mt), cls.MAX_EXP_ARG)
        rhs = lower_p[region_set] + delta_p[region_set] / (1 + gexp(arg)) + cp
        _assign_equation(eq, tech_set, region_set, pv, rhs)
        return eq


@dataclass
class SigmaAnchoredSupplyCurve(SupplyCurve):
    """Logistic fit pinned through the base observation: A_10a's "sigma_anchored"
    fit_model.

    price(qty) = anchor + delta * (
        1 / (1 + exp(-steepness * (qty - midpoint)))
        - 1 / (1 + exp(-steepness * (q_min - midpoint)))
    )

    The subtracted term is the raw sigmoid evaluated at q_min -- a constant given the
    fitted parameters -- so price(q_min) == anchor exactly, unlike the unanchored
    SigmaSupplyCurve.
    """

    anchor: float
    delta: float
    midpoint: float
    steepness: float
    q_min: float

    fit_model = "sigma_anchored"
    orientation = "price_of_qty"
    MAX_EXP_ARG = 10.0

    def _offset_at_qmin(self) -> float:
        arg = min(self.steepness * (self.midpoint - self.q_min), self.MAX_EXP_ARG)
        return 1.0 / (1.0 + math.exp(arg))

    def evaluate(self, qty_mt=None, price=None, carbon_price=0.0):
        arg = min(self.steepness * (self.midpoint - qty_mt), self.MAX_EXP_ARG)
        return (self.anchor + self.delta * (1.0 / (1.0 + math.exp(arg)) - self._offset_at_qmin())
                + carbon_price)

    @classmethod
    def from_fit_row(cls, row, price_scale: float = 1.0) -> "SigmaAnchoredSupplyCurve":
        return cls(
            anchor=float(row["anchor_cost_EUR_p_t"]) * price_scale,
            delta=float(row["sigma_anchored_delta_EUR_p_t"]) * price_scale,
            midpoint=float(row["sigma_anchored_midpoint_Mt"]),
            steepness=float(row["sigma_anchored_steepness"]),
            q_min=float(row["min_supply_Mt"]),
        )

    @classmethod
    def build_group_equation(cls, m, name, curves, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale, description="",
                              price_shift=None):
        from gamspy import Parameter, Equation
        from gamspy.math import exp as gexp, Min

        anchor_p = Parameter(m, f"{name}_anchor", domain=[region_set],
                              records=[[reg, c.anchor] for reg, c in curves.items()])
        delta_p = Parameter(m, f"{name}_delta", domain=[region_set],
                             records=[[reg, c.delta] for reg, c in curves.items()])
        midpoint_p = Parameter(m, f"{name}_midpoint", domain=[region_set],
                                records=[[reg, c.midpoint] for reg, c in curves.items()])
        steepness_p = Parameter(m, f"{name}_steepness", domain=[region_set],
                                 records=[[reg, c.steepness] for reg, c in curves.items()])
        # The raw sigmoid's value at q_min depends only on fitted parameters, not on the
        # solver's qty variable -- precomputed once per region in Python and passed in as
        # a plain offset parameter, rather than re-evaluated inside the GAMSPy equation.
        offset_p = Parameter(m, f"{name}_offset", domain=[region_set],
                              records=[[reg, c._offset_at_qmin()] for reg, c in curves.items()])
        domain = [tech_set, region_set] if tech_set is not None else [region_set]
        eq = Equation(m, name, domain=domain, description=description)
        pv = price_var[tech_set, region_set] if tech_set is not None else price_var[region_set]
        qv = qty_var[tech_set, region_set] if tech_set is not None else qty_var[region_set]
        cp = _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift)
        qty_mt = _qty_mt(qv, q_scale)
        arg = Min(steepness_p[region_set] * (midpoint_p[region_set] - qty_mt), cls.MAX_EXP_ARG)
        rhs = (anchor_p[region_set]
               + delta_p[region_set] * (1 / (1 + gexp(arg)) - offset_p[region_set])
               + cp)
        _assign_equation(eq, tech_set, region_set, pv, rhs)
        return eq


@dataclass
class ElasticitySupplyCurve(SupplyCurve):
    """Stylised fallback: a single elasticity plus one base-year (price, qty) point, no
    fitted data required. Generalizes the existing A_sup calibration idiom
    (core_equation.py's legacy eq_supply) and the theta_cet/theta_ces idiom
    (src/parameters.py) into a reusable class. Not an upstream fit_model tag.
    """

    base_price: float
    base_qty_mt: float
    eta: float

    fit_model = "elasticity"
    orientation = "qty_of_price"

    def evaluate(self, qty_mt=None, price=None, carbon_price=0.0):
        return self.base_qty_mt * ((price - carbon_price) / self.base_price) ** self.eta

    def integral(self, qty_mt: float) -> float:
        """Closed form: the inverse curve is price(q) = base_price * (q / base_qty)^(1/eta),
        so its integral from 0 to q is base_price * base_qty / (1 + 1/eta) * (q / base_qty)^(1 + 1/eta)."""
        if qty_mt <= 0:
            return 0.0
        if self.eta <= 0:
            raise ValueError(f"ElasticitySupplyCurve.integral needs eta > 0, got {self.eta}")
        inv = 1.0 / self.eta
        return self.base_price * self.base_qty_mt / (1.0 + inv) * (qty_mt / self.base_qty_mt) ** (1.0 + inv)

    @classmethod
    def from_base_year(cls, base_price: float, base_qty_mt: float, eta: float) -> "ElasticitySupplyCurve":
        return cls(base_price=base_price, base_qty_mt=base_qty_mt, eta=eta)

    @classmethod
    def build_group_equation(cls, m, name, curves, region_set, price_var, qty_var, *,
                              tech_set=None, carbon_price_param=None, q_scale, description="",
                              price_shift=None):
        from gamspy import Parameter, Equation

        base_price_p = Parameter(m, f"{name}_base_price", domain=[region_set],
                                  records=[[reg, c.base_price] for reg, c in curves.items()])
        base_qty_p = Parameter(m, f"{name}_base_qty", domain=[region_set],
                                records=[[reg, c.base_qty_mt] for reg, c in curves.items()])
        eta_p = Parameter(m, f"{name}_eta", domain=[region_set],
                           records=[[reg, c.eta] for reg, c in curves.items()])
        domain = [tech_set, region_set] if tech_set is not None else [region_set]
        eq = Equation(m, name, domain=domain, description=description)
        pv = price_var[tech_set, region_set] if tech_set is not None else price_var[region_set]
        qv = qty_var[tech_set, region_set] if tech_set is not None else qty_var[region_set]
        cp = _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift)
        # Matches the legacy eq_supply/A_sup formula exactly, including its lack of an
        # eps guard on (price - carbon_price) -- a pre-existing numerical edge case, not
        # fixed here (out of refactor scope).
        rhs = base_qty_p[region_set] * ((pv - cp) / base_price_p[region_set]) ** eta_p[region_set]
        _assign_equation(eq, tech_set, region_set, qv, rhs)
        return eq


def _slice_carbon_price(carbon_price_param, tech_set, region_set, price_shift=None):
    if carbon_price_param is None:
        cp = 0.0
    elif tech_set is not None:
        cp = carbon_price_param[tech_set, region_set]
    else:
        cp = carbon_price_param[region_set]
    if price_shift is None:
        return cp
    return cp + price_shift


def _assign_equation(eq, tech_set, region_set, lhs, rhs):
    if tech_set is not None:
        eq[tech_set, region_set] = lhs == rhs
    else:
        eq[region_set] = lhs == rhs


_REGISTRY: dict[str, type[SupplyCurve]] = {
    "exp": ExponentialSupplyCurve,
    "exp_off": ExpOffsetSupplyCurve,
    "power": PowerSupplyCurve,
    "linear": LinearSupplyCurve,
    "ols": LinearSupplyCurve,  # A_10a's spelling for the same functional form as "linear"
    "log_linear": LogLinearSupplyCurve,
    "sigma": SigmaSupplyCurve,
    "sigma_anchored": SigmaAnchoredSupplyCurve,
    "elasticity": ElasticitySupplyCurve,
}


def curve_class_for(fit_model: str) -> type[SupplyCurve]:
    key = str(fit_model).strip().lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"No SupplyCurve class registered for fit_model={fit_model!r}. "
            f"Registered: {sorted(_REGISTRY)}. Functional forms outside this registry "
            f"are out of scope today."
        )
    return _REGISTRY[key]


def registered_fit_models() -> set[str]:
    """fit_model strings this registry can dispatch on, excluding the internal
    'elasticity' fallback and 'exp_off' (additive-wedge) types (never upstream tags)."""
    return {key for key, cls in _REGISTRY.items() if cls not in (ElasticitySupplyCurve, ExpOffsetSupplyCurve)}


def build_curve_from_fit_row(row, price_scale: float = 1.0) -> SupplyCurve:
    return curve_class_for(row["fit_model"]).from_fit_row(row, price_scale=price_scale)


def group_curves_by_type(curves: dict) -> dict:
    """{region: SupplyCurve} -> {SupplyCurveClass: {region: SupplyCurve}}, grouping
    same-type regions together so callers can build one Equation per group instead of
    one per region."""
    groups: dict[type[SupplyCurve], dict] = {}
    for reg, curve in curves.items():
        groups.setdefault(type(curve), {})[reg] = curve
    return groups
