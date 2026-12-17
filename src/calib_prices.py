"""Calibration price basis for future runs (see docs/calibration_price_basis.md).

Demand-side parameters calibrated at observed export unit values carry base-year price gaps
(raised to sigma) that a projection priced off cost curves no longer has. This module provides
the alternative base-year prices (config.model_settings.CALIB_PRICE_BASES):

    unit_value       P0_i = observed export unit value (unchanged; validation-cache params)
    mix_adjusted_uv  P0_i = W * r_i
    mix_adjusted     P0_i = Gamma_i * c_i,  Gamma_i = (r_i / c_i) / G, curves x Gamma_i in projection
    cost             P0_i = c_i

with
    r_i  geometric mean over PRICE_REF_YEARS of A_3h's price_idx_hs6 -- the region's export
         unit value with only the HS6 product-mix effect removed, relative to the world
    W    world average export unit value (EUR/t) of the calibration year, from A_3h
    c_i  grey Steel-IQ "combined" curve evaluated at observed calibration-year production
         (capped at the curve's max_supply_Mt); the calibration is grey-only, alpha/theta
         are copied to every technology as before
    G    production-weighted mean of r_i / c_i, so that Gamma averages 1 ("relative" wedge);
         with --wedge-benchmark median, Gamma is instead normalised so its production-weighted
         median is 1 (the median region is priced at its own cost)

With --wedge-form add, the projection shifts every curve of region i by m_i = (Gamma_i - 1) * c_i
EUR/t instead of multiplying it by Gamma_i (same base-year prices and alpha/theta).

Every basis except unit_value recalibrates alpha/theta/PM0 from the calibration year's data
and rescales the ad-valorem trade costs so their base-year EUR/t is unchanged.
"""

from __future__ import annotations

import copy
import dataclasses
import re

import numpy as np
import pandas as pd

from config import model_settings as ms
from parameters import calibrate_model_params
from processing import load_and_process_data
from projection import build_grey_exp_supply_curve_driver, nearest_fit_year
from supply_curves import curve_class_for

# Price-unit parameters of each supply-curve type (the ones from_fit_row scales by price_scale).
# Multiplying them by k turns price(q) into k * price(q); the carbon price is added on top
# unscaled. For the qty_of_price elasticity curve, scaling base_price gives the same thing.
CURVE_PRICE_FIELDS = {
    "exp": ("scale",),
    "exp_off": ("scale", "offset"),
    "power": ("anchor", "a"),
    "linear": ("intercept", "slope"),
    "ols": ("intercept", "slope"),
    "log_linear": ("anchor", "a", "b"),
    "sigma": ("lower", "delta"),
    "sigma_anchored": ("anchor", "delta"),
    "elasticity": ("base_price",),
}


# ---------------------------------------------------------
# Inputs
# ---------------------------------------------------------

def load_mix_index(region_set: str | None = None) -> pd.DataFrame:
    """A_3h export product-mix index (one row per year x exporter region)."""
    return pd.read_parquet(ms.model_input_path(ms.region_set_file("A3H", region_set)))


def relative_mix_adjusted_price(mix: pd.DataFrame, regions, years) -> pd.Series:
    """r_i: geometric mean of price_idx_hs6 over `years` (years a region exported in).

    Regions without any A_3h row in `years` are left out (callers decide the fallback).
    """
    sub = mix[mix["year"].isin(list(years)) & mix["region"].isin(list(regions))]
    sub = sub[sub["price_idx_hs6"] > 0]
    return np.exp(np.log(sub["price_idx_hs6"]).groupby(sub["region"]).mean())


def world_unit_value(mix: pd.DataFrame, year: int) -> float:
    """World average inter-region export unit value (EUR/t) of `year`, from A_3h."""
    sub = mix[mix["year"] == year]
    if sub.empty:
        raise ValueError(f"A_3h has no rows for year {year}")
    return float(sub["v_keur"].sum() * 1000.0 / sub["exports_t"].sum())


def grey_cost_prices(grey_fits: pd.DataFrame, regions, year: int, production_t: dict) -> pd.DataFrame:
    """c_i: grey supply curve of the fit year nearest `year`, at observed production.

    Production above the curve's max_supply_Mt (where the fit file has it) is capped at it
    -- the curve is not meant to be extrapolated there. Regions without a fit get NaN.
    """
    curves = build_grey_exp_supply_curve_driver(grey_fits, list(regions), year=year)
    max_supply = {}
    if "max_supply_Mt" in grey_fits.columns:
        fits = grey_fits
        if "year" in fits.columns and not fits.empty:
            fits = fits[fits["year"] == nearest_fit_year(fits["year"].unique().tolist(), year)]
        max_supply = fits.groupby("region")["max_supply_Mt"].max().to_dict()

    rows = []
    for reg in regions:
        q_obs = float(production_t.get(reg, 0.0)) / 1e6
        cap = max_supply.get(reg, np.nan)
        q_eval = min(q_obs, cap) if np.isfinite(cap) else q_obs
        if reg in curves:
            spec = curves[reg]
            cost = curve_class_for(spec["type"])(**spec["params"]).evaluate(qty_mt=q_eval)
            fit = spec["type"]
        else:
            cost, fit = np.nan, None
        rows.append({"region": reg, "fit_model": fit, "q_obs_mt": q_obs, "max_supply_mt": cap,
                     "q_eval_mt": q_eval, "capped": bool(np.isfinite(cap) and q_obs > cap), "cost": cost})
    return pd.DataFrame(rows).set_index("region")


# ---------------------------------------------------------
# Reference prices and wedge
# ---------------------------------------------------------

def reference_prices(basis: str, *, regions, unit_value: dict, production_t: dict,
                     calib_year: int, grey_fits: pd.DataFrame | None = None,
                     mix: pd.DataFrame | None = None, ref_years=None):
    """Base-year reference price per region for `basis`, plus the projection wedge.

    Returns (ref_price, wedge, diagnostics): {region: EUR/t}, {region: Gamma_i} (all 1 except
    under "mix_adjusted") and a per-region DataFrame of every ingredient.
    """
    if basis not in ms.CALIB_PRICE_BASES:
        raise ValueError(f"Unknown calibration price basis '{basis}'; choose from {ms.CALIB_PRICE_BASES}")
    regions = list(regions)
    ref_years = tuple(ref_years or ms.PRICE_REF_YEARS)
    diag = pd.DataFrame(index=pd.Index(regions, name="region"))
    diag["unit_value"] = pd.Series(unit_value)
    diag["production_mt"] = pd.Series(production_t) / 1e6
    wedge = pd.Series(1.0, index=diag.index)

    if basis == "unit_value":
        ref = diag["unit_value"]
    else:
        needs_cost = basis in ("cost", "mix_adjusted")
        needs_mix = basis in ("mix_adjusted_uv", "mix_adjusted")
        if needs_cost:
            if grey_fits is None:
                raise ValueError(f"basis '{basis}' needs the grey supply-curve fits")
            cost = grey_cost_prices(grey_fits, regions, calib_year, production_t)
            diag = diag.join(cost[["fit_model", "q_eval_mt", "max_supply_mt", "capped", "cost"]])
            missing = diag.index[diag["cost"].isna()].tolist()
            if missing:
                print(f"  [WARN] No grey supply curve for {missing}; their cost price falls back to the unit value.")
                diag.loc[missing, "cost"] = diag.loc[missing, "unit_value"]
        if needs_mix:
            if mix is None:
                raise ValueError(f"basis '{basis}' needs the A_3h mix index")
            r = relative_mix_adjusted_price(mix, regions, ref_years)
            diag["r_mix_adj"] = r
            no_r = diag.index[diag["r_mix_adj"].isna()].tolist()
            if no_r:
                print(f"  [WARN] No A_3h exports in {ref_years} for {no_r}; their relative price is set to 1.")
            diag["r_mix_adj"] = diag["r_mix_adj"].fillna(1.0)

        if basis == "cost":
            ref = diag["cost"]
        elif basis == "mix_adjusted_uv":
            diag["world_uv"] = world_unit_value(mix, calib_year)
            ref = diag["world_uv"] * diag["r_mix_adj"]
        else:  # mix_adjusted
            ratio = diag["r_mix_adj"] / diag["cost"]
            w = diag["production_mt"].fillna(0.0)
            G = float(np.average(ratio, weights=w)) if w.sum() > 0 else float(ratio.mean())
            wedge = ratio / G
            ref = wedge * diag["cost"]

    diag["wedge"] = wedge
    diag["ref_price"] = ref
    return ref.to_dict(), wedge.to_dict(), diag


def wedge_factor(path: str, year: int, calib_year: int) -> float:
    """Share of (Gamma_i - 1) still applied in `year` under a wedge path (1 = full wedge)."""
    if path == "constant":
        return 1.0
    m = re.fullmatch(r"linear_to_(\d{4})", path)
    if not m:
        raise ValueError(f"Unknown price wedge path '{path}' (use 'constant' or 'linear_to_<YYYY>')")
    end = int(m.group(1))
    if end <= calib_year:
        return 0.0
    return float(min(1.0, max(0.0, (end - year) / (end - calib_year))))


def wedge_for_year(wedge: dict, year: int, calib_year: int, path: str | None = None) -> dict:
    """Gamma_i(t) = 1 + (Gamma_i - 1) * f(t) for one projection year."""
    f = wedge_factor(path or ms.PRICE_WEDGE_PATH, year, calib_year)
    return {r: 1.0 + (g - 1.0) * f for r, g in wedge.items()}


def scale_curve_price(spec: dict, factor: float) -> dict:
    """Return a copy of a {"type", "params"} curve dict with its price scaled by `factor`."""
    fields = CURVE_PRICE_FIELDS.get(str(spec["type"]).strip().lower())
    if fields is None:
        raise ValueError(f"No price fields registered for supply-curve type '{spec['type']}'")
    out = copy.deepcopy(spec)
    for f in fields:
        out["params"][f] = float(out["params"][f]) * factor
    return out


# Additive level parameter of each supply-curve type: adding m to it turns price(q) into
# price(q) + m. "exp" has none and becomes "exp_off" (scale * exp(rate * q) + offset).
CURVE_SHIFT_FIELD = {
    "exp_off": "offset",
    "power": "anchor",
    "linear": "intercept",
    "ols": "intercept",
    "log_linear": "anchor",
    "sigma": "lower",
    "sigma_anchored": "anchor",
}


def shift_curve_price(spec: dict, shift: float) -> dict:
    """Return a copy of a {"type", "params"} curve dict with `shift` EUR/t added to its price."""
    out = copy.deepcopy(spec)
    ctype = str(spec["type"]).strip().lower()
    if ctype == "exp":
        out["type"], ctype = "exp_off", "exp_off"
        out["params"]["offset"] = 0.0
    field = CURVE_SHIFT_FIELD.get(ctype)
    if field is None:
        raise ValueError(f"No additive price field for supply-curve type '{spec['type']}' (--wedge-form add)")
    out["params"][field] = float(out["params"][field]) + shift
    return out


def wedge_shift(wedge: dict, cost: dict) -> dict:
    """Additive wedge m_i = (Gamma_i - 1) * c_i (EUR/t) from Gamma_i and the calibration costs c_i."""
    missing = [r for r in wedge if r not in cost or not np.isfinite(cost[r])]
    if missing:
        raise ValueError(f"Additive wedge: no calibration cost c_i for regions {missing}")
    return {r: (g - 1.0) * float(cost[r]) for r, g in wedge.items()}


def apply_price_wedge(curves_by_tech: dict, wedge: dict, cost: dict | None = None,
                      form: str | None = None) -> dict:
    """Apply the calibration wedge to every technology's supply curve of region i.

    form "mult" (ms.CALIB_WEDGE_FORM default): price x wedge[i]. form "add": price +
    (wedge[i] - 1) * cost[i], with cost = the calibration costs c_i (needed then).
    Regions not in `wedge` are left as they are.
    """
    form = form or ms.CALIB_WEDGE_FORM
    if not wedge or all(abs(g - 1.0) < 1e-15 for g in wedge.values()):
        return curves_by_tech
    if form == "add":
        if cost is None:
            raise ValueError("apply_price_wedge(form='add') needs the calibration costs c_i")
        m = wedge_shift(wedge, cost)
        return {
            tech: {reg: shift_curve_price(spec, m[reg]) if reg in m else spec for reg, spec in by_region.items()}
            for tech, by_region in curves_by_tech.items()
        }
    if form != "mult":
        raise ValueError(f"Unknown wedge form '{form}' (choose from {ms.CALIB_WEDGE_FORMS})")
    return {
        tech: {reg: scale_curve_price(spec, wedge.get(reg, 1.0)) for reg, spec in by_region.items()}
        for tech, by_region in curves_by_tech.items()
    }


# ---------------------------------------------------------
# Recalibration
# ---------------------------------------------------------

@dataclasses.dataclass
class PriceBasisCalibration:
    params: tuple                 # same layout as the validation-cache params tuple
    wedge: dict                   # {region: Gamma_i} at the calibration year
    diagnostics: pd.DataFrame     # per-region ingredients (see reference_prices)
    cost: dict = dataclasses.field(default_factory=dict)  # {region: c_i}, EUR/t (additive wedge)


def weighted_median(x: pd.Series, w: pd.Series) -> float:
    """Weighted median: the smallest x whose cumulative weight reaches half the total."""
    x = x.dropna().sort_values()
    cw = w.reindex(x.index).fillna(0.0).cumsum()
    return float(x[cw >= 0.5 * cw.iloc[-1]].iloc[0])


def _year_data(region_set: str, year: int):
    """(processed data, production frame indexed by region) of one year, as run_history_validation.py loads it."""
    f_prod = pd.read_parquet(ms.model_input_path(ms.region_set_file("A4", region_set)))
    f_trade = pd.read_parquet(ms.model_input_path(ms.region_set_file("A3F", region_set)))
    data = load_and_process_data(
        f_prod, f_trade, year_min=year, year_max=year,
        trade_category=ms.TRADE_CATEGORY, prod_category=ms.PROD_CATEGORY,
        include_tariffs_in_tc=getattr(ms, "INCLUDE_TARIFFS_IN_TC", False),
    )
    return data, data["production"][data["production"]["t"] == year].set_index("i")


def averaged_wedge(region_set: str, regions, grey_fits: pd.DataFrame, mix: pd.DataFrame,
                   years=None) -> tuple[pd.Series, pd.DataFrame]:
    """Gamma_i as the geometric mean over `years` (default PRICE_REF_YEARS) of each year's wedge.

    Each year uses its own production (c_i at q_y, G_y weighted by q_y) and the same r_i, so
    Gamma_i = geomean_y(r_i / c_i,y) / geomean_y(G_y). Returns (Gamma, per-year wedges and G_y).
    """
    years = tuple(years or ms.PRICE_REF_YEARS)
    rows = {}
    for y in years:
        _, prod = _year_data(region_set, y)
        _, w, d = reference_prices("mix_adjusted", regions=regions, unit_value=prod["ref_price"].to_dict(),
                                   production_t=prod["prod"].to_dict(), calib_year=y, grey_fits=grey_fits, mix=mix)
        rows[y] = pd.Series(w)
        rows[f"G_{y}"] = pd.Series(float(np.average(d["r_mix_adj"] / d["cost"],  # G_y, ~1/550
                                                     weights=d["production_mt"].fillna(0.0))), index=d.index)
        rows[f"price_level_{y}"] = 1.0 / rows[f"G_{y}"]                           # 1/G_y, EUR/t
        rows[f"prod_mt_{y}"] = d["production_mt"]                                 # weights (median benchmark)
    per_year = pd.DataFrame(rows)
    gamma = np.exp(np.log(per_year[list(years)]).mean(axis=1))
    return gamma, per_year


def recalibrate(basis: str, *, calib_year: int, region_set: str, regions, elasticities: dict,
                grey_fits: pd.DataFrame) -> PriceBasisCalibration:
    """Calibrate the calibration year at `basis`'s reference prices.

    Loads the calibration year's production and trade exactly as run_history_validation.py
    does, replaces each region's reference price and rescales the ad-valorem trade costs
    (freight + tariff) to keep their base-year EUR/t.

    "mix_adjusted" with ms.CALIB_WEDGE_AVG: Gamma_i from averaged_wedge (PRICE_REF_YEARS), and
    P0_i = Gamma_i * c_i at the calibration year's output, so the projection still starts at P0.
    "mix_adjusted" with ms.CALIB_WEDGE_BENCHMARK "median": Gamma_i divided by its production-weighted
    median (applied before lambda).
    "mix_adjusted" with ms.CALIB_WEDGE_LAMBDA = lambda != 1: Gamma_i is replaced by Gamma_i**lambda.
    ms.CALIB_WEDGE_FORM only changes how the projection applies Gamma (apply_price_wedge); the
    calibration itself is the same for "mult" and "add".
    """
    data, prod = _year_data(region_set, calib_year)
    if sorted(data["regions"]) != sorted(regions):
        raise ValueError(f"Region mismatch between calibration data {data['regions']} and model regions {regions}")
    unit_value = prod["ref_price"].to_dict()
    production_t = prod["prod"].to_dict()
    # Exporters only: a region without exports has no observed unit value (the loader's
    # fillna(1.0) placeholder), so its trade-cost rates are left as they are.
    exporters = prod.index[prod["total_export_qty"].fillna(0.0) > 0]

    mix = load_mix_index(region_set) if basis in ("mix_adjusted_uv", "mix_adjusted") else None
    ref, wedge, diag = reference_prices(
        basis, regions=regions, unit_value=unit_value, production_t=production_t,
        calib_year=calib_year, grey_fits=grey_fits, mix=mix,
    )
    if basis == "mix_adjusted" and ms.CALIB_WEDGE_AVG:
        gamma, per_year = averaged_wedge(region_set, regions, grey_fits, mix)
        diag["wedge_calib_year"] = diag["wedge"]
        diag = diag.join(per_year.rename(columns=lambda c: c if isinstance(c, str) else f"wedge_{c}"))
        diag["wedge"] = gamma
        diag["ref_price"] = gamma * diag["cost"]
        wedge = gamma.to_dict()
        ref = diag["ref_price"].to_dict()
    if basis == "mix_adjusted" and ms.CALIB_WEDGE_BENCHMARK == "median":
        # Median benchmark: divide Gamma by its production-weighted median M (weights: mean
        # production over PRICE_REF_YEARS with --wedge-avg, else the calibration year's), so the
        # median region gets Gamma = 1. The per-year wedge_<y> columns stay mean-benchmarked.
        if ms.CALIB_WEDGE_AVG:
            weights = diag[[f"prod_mt_{y}" for y in ms.PRICE_REF_YEARS]].mean(axis=1)
        else:
            weights = diag["production_mt"]
        bench = weighted_median(diag["wedge"], weights)
        median_region = (diag["wedge"] - bench).abs().idxmin()
        print(f"[calib] wedge benchmark: production-weighted median Gamma = {bench:.4f} ({median_region}); "
              "all Gamma divided by it")
        diag["wedge_mean_benchmark"] = diag["wedge"]
        diag["wedge_benchmark_M"] = bench
        diag["wedge"] = diag["wedge"] / bench
        diag["ref_price"] = diag["wedge"] * diag["cost"]
        wedge = diag["wedge"].to_dict()
        ref = diag["ref_price"].to_dict()
    lam = float(getattr(ms, "CALIB_WEDGE_LAMBDA", 1.0))
    if basis == "mix_adjusted" and abs(lam - 1.0) > 1e-12:
        # lambda dial: keep Gamma**lambda in prices/curves, the rest goes into alpha/theta.
        diag["wedge_full"] = diag["wedge"]
        diag["wedge"] = diag["wedge_full"] ** lam
        diag["ref_price"] = diag["wedge"] * diag["cost"]
        wedge = diag["wedge"].to_dict()
        ref = diag["ref_price"].to_dict()
    params = calibrate_model_params(
        calib_year, data, elasticities,
        ref_price_override=ref,
        trade_cost_ref_price={r: unit_value[r] for r in exporters},
    )
    # Grey costs c_i exist only for the cost-based bases (unit_value / mix_adjusted_uv have no
    # "cost" column); they are only read by the additive wedge form.
    cost = diag["cost"].astype(float).to_dict() if "cost" in diag.columns else {}
    if basis == "mix_adjusted" and ms.CALIB_WEDGE_FORM == "add":
        diag["wedge_shift_eur_t"] = pd.Series(wedge_shift(wedge, cost))
    return PriceBasisCalibration(params=params, wedge=wedge, diagnostics=diag, cost=cost)
