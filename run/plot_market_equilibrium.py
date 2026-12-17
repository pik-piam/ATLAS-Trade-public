"""
plot_market_equilibrium.py — Textbook supply/demand diagrams for one region's steel markets
=============================================================================

What this script does:
  For one region (e.g. EUR, CHA) of a solved future cache, draws partial-equilibrium (PE)
  slices through the model's general equilibrium, per technology (green/grey[/scrap]):

    Market overview  (one column per technology)
      top row     Domestic market: the region's supply curve, with and without its carbon
                  cost, against demand for its output -- domestic buyers (dotted) plus
                  export demand from every other region (solid, total).
      bottom row  Import market, rest of the world (ROW) aggregated: the region's import
                  demand against the summed residual export supply of all exporters, on
                  the region's import price index.

    Imports by exporter  (one figure per technology, top-N exporters into the region)
                  Exporter i's residual export supply to the region against the region's
                  demand for i's steel, on the delivered price (incl. transport, CBAM,
                  export rebate).

  Every curve holds all other prices at their solved values and moves one price only, with
  each affected region's CES nests recomputed as in the model: unnormalised CES at every
  level (Armington domestic/import, tech nest, bilateral import nest), with the CES
  composite scaled so that the region's physical tonnes received (domestic + imported)
  stay at its fixed demand -- the model's tonnage closure (eq_tonnes). Solid curves
  therefore cross exactly at the model's equilibrium (filled dot). Requires a cache from
  the tonnage-closure model (it carries "qdc_composite"); older caches were solved with a
  normalised top nest and their curves would not cross at the solved point.

  Carbon price impact (dashed curves, open dot): the variety shown in a panel loses its
  carbon cost (supply curve shifts down by ef * p_CO2) and the CBAM/export-rebate wedges on
  its exports; all other prices stay at their with-carbon values and only that market
  re-clears -- a pure PE shift, not the GE counterfactual. --ge-counterfactual additionally
  marks the cache's NO_CO2PRICE GE solution (cross).

  Policy comparison (--compare <scenario>): instead of the PE shift, the dashed curves are
  the same slices through a second scenario of the cache (e.g. DOMESTIC_CO2PRICE), each
  crossing at that scenario's own solved equilibrium (open dot). Both sets are exact.
  Every carbon-priced scenario includes the domestic carbon price; CBAM and the export
  rebate come on top.

  Aggregated ROW panel: exporters' delivered prices move proportionally along a ray through
  the solved prices, so its dashed intersection approximates the per-exporter panels, which
  are exact.

How the inputs are recovered:
  Supply curves are rebuilt with the same loaders as run_future_scenarios.py, from the
  cache meta (grey-supply source, region set, CO2-intensity source;
  A_11d "combined" for green-grey, "fossil_unabated" + "scrap_eaf" for green-grey-scrap).
  CES share parameters, transport costs and carbon wedges are backed out from the solved
  equilibrium identities (RES carries no carbon wedge, which pins transport costs). The
  script prints the residuals of these identities; they should be ~0.

How to run:
  python run/plot_market_equilibrium.py --region EUR
  python run/plot_market_equilibrium.py --region CHA --run-model green-grey-scrap
  python run/plot_market_equilibrium.py --region EUR --cache <path.pkl> --scenario CBAM_EXPORTSUBSIDY100
  python run/plot_market_equilibrium.py --region EUR CHA --scenario CBAM --compare DOMESTIC_CO2PRICE

Outputs:
  <bundle folder>/market_equilibrium/
    <region>_<run-model>_market_overview_<scenario>_<year>.pdf/.png
    <region>_<run-model>_imports_by_exporter_<tech>_<scenario>_<year>.pdf/.png
    <region>_<run-model>_market_points_<scenario>_<year>.csv   equilibrium / PE points
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.optimize import brentq

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

import calib_prices  # noqa: E402
from config import model_settings as ms  # noqa: E402
from plot_production_share_mekko import RUN_MODELS, _long_path, resolve_scenario  # noqa: E402
from projection import build_tech_supply_curve_drivers, load_raw_future_inputs  # noqa: E402
from supply_curves import curve_class_for  # noqa: E402

TECH_ORDER = ["RES", "fossil", "scrap"]
TECH_NAMES = {
    "green-grey": {"RES": "Green steel (H$_2$-DRI)", "fossil": "Grey steel"},
    "green-grey-scrap": {"RES": "Green steel (H$_2$-DRI)", "fossil": "Grey steel (BF-BOF)",
                         "scrap": "Scrap-EAF steel"},
}
# Flows below this (Mt) are treated as inactive when backing out delivered prices.
MIN_FLOW_MT = 1e-4
PRICE_LABEL = "Price (EUR/t)"
QTY_LABEL = "Quantity (Mt)"

INK = "black"
GUIDE = "0.6"
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "savefig.bbox": "tight",
}
LW = 1.1


# ---------------------------------------------------------------------------
# Equilibrium state and PE demand/supply functions
# ---------------------------------------------------------------------------

class SupplyTable:
    """One (tech, region) supply curve, invertible: price(q) and q(price), carbon cost explicit."""

    def __init__(self, curve, q_star: float):
        self.curve = curve
        if curve.orientation == "price_of_qty":
            # Fine near the solved point, sparse far out: logistic (sigma) fits flatten
            # towards an upper price asymptote, so a few percent of price can mean many
            # times q*; prices above the table return its largest quantity.
            q_top = max(50.0 * q_star, 50.0)
            self.q_grid = np.union1d(np.linspace(0.0, 4.0 * q_star, 6000), np.geomspace(max(q_star, 1e-3), q_top, 2000))
            f = np.array([curve.evaluate(qty_mt=q) for q in self.q_grid])
            self.f_grid = np.maximum.accumulate(f)

    def price(self, q, cp: float = 0.0):
        q = np.asarray(q, dtype=float)
        if self.curve.orientation == "price_of_qty":
            return np.interp(q, self.q_grid, self.f_grid) + cp
        return np.array([brentq(lambda p: self.curve.evaluate(price=p, carbon_price=cp) - qq, cp + 1e-6, 1e5)
                         for qq in np.atleast_1d(q)])

    def qty(self, p, cp: float = 0.0):
        p = np.asarray(p, dtype=float)
        if self.curve.orientation == "price_of_qty":
            return np.interp(p - cp, self.f_grid, self.q_grid, left=0.0, right=self.q_grid[-1])
        return self.curve.evaluate(price=np.maximum(p, cp), carbon_price=cp)


class MarketState:
    """Solved equilibrium of one scenario/year plus the parameters backed out from it.

    Quantities in Mt, prices in EUR/t. Variety (t, i) = tech t produced in region i.
    """

    def __init__(self, sdfs: dict, meta: dict, year: int, supply_drivers: dict):
        def tbl(name, keys, val):
            df = sdfs[name]
            df = df[df["year"] == year]
            return df.set_index(keys)[val].to_dict()

        self.regions = sorted(sdfs["qsc"].loc[sdfs["qsc"]["year"] == year, "i"].unique())
        present = set(sdfs["qsc_e"]["e"].unique())
        self.techs = [t for t in TECH_ORDER if t in present]
        el = meta["elasticities"]
        self.sig_d = float(el["sigma_dom"])
        self.sig_t = float(el["sigma_tech"])
        sig_m_keys = {"fossil": "sigma_imp_fossil", "RES": "sigma_imp_green", "scrap": "sigma_imp_scrap"}
        self.sig_m = {t: float(el.get(sig_m_keys[t], el["sigma_imp"])) for t in self.techs}

        self.ps = tbl("psc_e", ["e", "region"], "price_supply_e")
        self.qs = tbl("qsc_e", ["e", "region"], "production_e_Mt")
        self.qd_e = tbl("qd_e", ["e", "region"], "q_dom_e_Mt")
        self.qm_e = tbl("qm_e", ["e", "region"], "q_imp_e_Mt")
        self.pm_e = tbl("pm_e", ["e", "region"], "price_imp_e")
        self.qdc = tbl("qdc", ["i"], "q_tot_Mt")
        qd, qm = tbl("qd", ["i"], "q_dom_Mt"), tbl("qm", ["i"], "q_imp_Mt")
        pd_agg, pm_agg = tbl("pd", ["i"], "price_dom"), tbl("pm", ["i"], "price_imp")
        self.q = tbl("q_ij_e", ["e", "i", "j"], "quantity_e_Mt")
        self.alpha = tbl("alpha_imp_tech", ["e", "i", "j"], "alpha")

        # Supply curves and the carbon cost each one carries (cp = p* - f(q*)).
        self.supply, self.cp = {}, {}
        for t in self.techs:
            for r in self.regions:
                c = supply_drivers[t][r]
                curve = curve_class_for(c["type"])(**c["params"])
                tab = SupplyTable(curve, self.qs[(t, r)])
                self.supply[(t, r)] = tab
                if curve.orientation == "price_of_qty":
                    self.cp[(t, r)] = self.ps[(t, r)] - float(curve.evaluate(qty_mt=self.qs[(t, r)]))
                else:  # solve q(p, cp) = q* for cp
                    self.cp[(t, r)] = brentq(
                        lambda cp: curve.evaluate(price=self.ps[(t, r)], carbon_price=cp) - self.qs[(t, r)],
                        -1e4, self.ps[(t, r)] - 1e-6)

        # Armington and tech-nest shares (qdc fixed, so only shares matter).
        self.theta, self.beta_d, self.beta_m = {}, {}, {}
        for r in self.regions:
            ratio = qd[r] / qm[r] * (pd_agg[r] / pm_agg[r]) ** self.sig_d
            self.theta[r] = ratio / (1.0 + ratio)
            for t in self.techs:
                self.beta_d[(t, r)] = self.qd_e[(t, r)] / qd[r] * (self.ps[(t, r)] / pd_agg[r]) ** self.sig_t
                self.beta_m[(t, r)] = self.qm_e[(t, r)] / qm[r] * (self.pm_e[(t, r)] / pm_agg[r]) ** self.sig_t

        # Delivered prices c = pm_e * (alpha * qm_e / q)^(1/sigma); RES has no carbon wedge,
        # so c_RES = p_RES * (1 + tc) pins the transport cost, and every other tech's
        # wedge (CBAM - export rebate) is the remainder.
        def delivered(t, i, j):
            return self.pm_e[(t, j)] * (self.alpha[(t, i, j)] * self.qm_e[(t, j)] / self.q[(t, i, j)]) ** (1.0 / self.sig_m[t])

        self.tc, self.wedge, inactive = {}, {}, []
        for i in self.regions:
            for j in self.regions:
                if i == j:
                    continue
                if self.q.get(("RES", i, j), 0.0) > MIN_FLOW_MT:
                    self.tc[(i, j)] = delivered("RES", i, j) / self.ps[("RES", i)] - 1.0
                else:
                    inactive.append((i, j))
        tc_fallback = float(np.median(list(self.tc.values())))
        for ij in inactive:
            self.tc[ij] = tc_fallback
        for t in self.techs:
            for (i, j), tc in self.tc.items():
                if t == "RES" or self.q.get((t, i, j), 0.0) <= MIN_FLOW_MT:
                    self.wedge[(t, i, j)] = 0.0
                else:
                    self.wedge[(t, i, j)] = delivered(t, i, j) - self.ps[(t, i)] * (1.0 + tc)
        if inactive:
            print(f"  [INFO] {len(inactive)} region pairs without RES flow; transport cost set to median {tc_fallback:.3f}")

        # CES sums over exporters into j, used to swap one exporter's term in and out:
        # ces_sum = sum alpha*c^(1-s) (price index), ces_sum_neg = sum alpha*c^(-s) (tonnes).
        self.ces_sum, self.ces_sum_neg, self.kappa = {}, {}, {}
        for t in self.techs:
            s = self.sig_m[t]
            for j in self.regions:
                self.ces_sum[(t, j)] = sum(self.alpha[(t, i, j)] * self.c(t, i, j) ** (1 - s)
                                          for i in self.regions if i != j)
                self.ces_sum_neg[(t, j)] = sum(self.alpha[(t, i, j)] * self.c(t, i, j) ** (-s)
                                              for i in self.regions if i != j)
                # Imported tonnes per unit of the CES import composite qm_e at the solved prices.
                self.kappa[(t, j)] = sum(self.q[(t, i, j)] for i in self.regions if i != j) / self.qm_e[(t, j)]

    # -- prices -------------------------------------------------------------
    def c(self, t, i, j, p=None, carbon_free=False):
        """Delivered price of variety (t, i) in j at producer price p (default: solved)."""
        p = self.ps[(t, i)] if p is None else p
        return p * (1.0 + self.tc[(i, j)]) + (0.0 if carbon_free else self.wedge[(t, i, j)])

    # -- demand -------------------------------------------------------------
    def nest(self, r, pd_e: dict, pm_e: dict, kappa: dict | None = None):
        """Region r's per-tech domestic demand (tonnes) and import composites qm_e at the
        given tech prices, as in the model: unnormalised CES at every level, with the CES
        composite qdc scaled so that tonnes received (domestic tonnes + imported tonnes)
        equal r's fixed demand (the tonnage closure eq_tonnes).

        kappa: imported tonnes per unit of qm_e, per tech (default: the solved values;
        callers that change one exporter's delivered price pass the updated factor).
        """
        st, sd = self.sig_t, self.sig_d
        kappa = {t: self.kappa[(t, r)] for t in self.techs} if kappa is None else kappa
        pd = sum(self.beta_d[(t, r)] * pd_e[t] ** (1 - st) for t in self.techs) ** (1 / (1 - st))
        pm = sum(self.beta_m[(t, r)] * pm_e[t] ** (1 - st) for t in self.techs) ** (1 / (1 - st))
        pdc = (self.theta[r] * pd ** (1 - sd) + (1 - self.theta[r]) * pm ** (1 - sd)) ** (1 / (1 - sd))
        # Per unit of the composite qdc:
        qd_u = self.theta[r] * (pdc / pd) ** sd
        qm_u = (1 - self.theta[r]) * (pdc / pm) ** sd
        qd_e_u = {t: qd_u * self.beta_d[(t, r)] * (pd / pd_e[t]) ** st for t in self.techs}
        qm_e_u = {t: qm_u * self.beta_m[(t, r)] * (pm / pm_e[t]) ** st for t in self.techs}
        tonnes_u = sum(qd_e_u.values()) + sum(qm_e_u[t] * kappa[t] for t in self.techs)
        qdc = self.qdc[r] / tonnes_u  # composite that delivers exactly the demanded tonnes
        return ({t: qdc * v for t, v in qd_e_u.items()}, {t: qdc * v for t, v in qm_e_u.items()})

    def _dom_prices(self, r):
        return {t: self.ps[(t, r)] for t in self.techs}

    def _imp_prices(self, r):
        return {t: self.pm_e[(t, r)] for t in self.techs}

    def domestic_demand(self, t, r, p):
        """Region r's own buyers' demand for variety (t, r) at its price p."""
        pd_e = self._dom_prices(r)
        pd_e[t] = p
        return self.nest(r, pd_e, self._imp_prices(r))[0][t]

    def bilateral_demand(self, t, i, j, c):
        """Region j's demand for variety (t, i) at delivered price c (other exporters fixed)."""
        s, a = self.sig_m[t], self.alpha[(t, i, j)]
        c_star = self.c(t, i, j)
        rest = max(self.ces_sum[(t, j)] - a * c_star ** (1 - s), 0.0)
        pm_t = (rest + a * c ** (1 - s)) ** (1 / (1 - s))
        pm_e = self._imp_prices(j)
        pm_e[t] = pm_t
        # Imported tonnes per unit of qm_e also move with i's price (tonnage closure).
        rest_neg = max(self.ces_sum_neg[(t, j)] - a * c_star ** (-s), 0.0)
        kappa = {k: self.kappa[(k, j)] for k in self.techs}
        kappa[t] = pm_t ** s * (rest_neg + a * c ** (-s))
        qm_t = self.nest(j, self._dom_prices(j), pm_e, kappa)[1][t]
        return qm_t * a * (pm_t / c) ** s

    def producer_demand(self, t, i, p, carbon_free=False, exclude=()):
        """Total demand for variety (t, i) at producer price p: domestic + exports."""
        total = self.domestic_demand(t, i, p)
        for k in self.regions:
            if k != i and k not in exclude:
                total = total + self.bilateral_demand(t, i, k, self.c(t, i, k, p, carbon_free))
        return total

    # -- supply -------------------------------------------------------------
    def supply_qty(self, t, i, p, carbon_free=False):
        return self.supply[(t, i)].qty(p, 0.0 if carbon_free else self.cp[(t, i)])

    def export_supply(self, t, i, j, c, carbon_free=False):
        """Exporter i's residual supply of tech t to j at delivered price c into j."""
        p = (c - (0.0 if carbon_free else self.wedge[(t, i, j)])) / (1.0 + self.tc[(i, j)])
        return self.supply_qty(t, i, p, carbon_free) - self.producer_demand(t, i, p, carbon_free, exclude=(j,))

    # -- diagnostics --------------------------------------------------------
    def residuals(self, r):
        """Relative errors of the reconstructed equilibrium for region r (should be ~0)."""
        out = {}
        # Tonnage closure: domestic tonnes + imported tonnes at the solved prices == demand.
        qd_e, qm_e = self.nest(r, self._dom_prices(r), self._imp_prices(r))
        recv = sum(qd_e.values()) + sum(qm_e[t] * self.kappa[(t, r)] for t in self.techs)
        out["tonnes"] = recv / self.qdc[r] - 1.0
        for t in self.techs:
            q_dem = float(self.producer_demand(t, r, self.ps[(t, r)]))
            out[f"clear_{t}"] = q_dem / self.qs[(t, r)] - 1.0
            s = self.sig_m[t]
            pm_t = self.ces_sum[(t, r)] ** (1 / (1 - s))
            out[f"pm_{t}"] = pm_t / self.pm_e[(t, r)] - 1.0
        return out


# ---------------------------------------------------------------------------
# Curve construction per panel
# ---------------------------------------------------------------------------

def _crossing(f, lo, hi, n=400):
    """Root of f on [lo, hi] (first sign change on a grid), or None."""
    x = np.linspace(lo, hi, n)
    y = np.array([float(f(v)) for v in x])
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    idx = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]
    if len(idx) == 0:
        return None
    return brentq(f, x[idx[0]], x[idx[0] + 1])


def _panel(funcs: dict, eq, lo, hi, supply0=None, demand0=None):
    """Evaluate price -> quantity curves on a grid refined where each one is on screen.

    Residual export supplies are nearly flat (a few EUR span tens of Mt), so a uniform
    price grid would skip straight past them; each curve also gets a dense grid between
    the prices where it enters and leaves the visible quantity range.
    """
    pe0 = None
    if supply0 is not None:
        p0 = _crossing(lambda p: float(supply0(p) - demand0(p)), lo, hi, n=800)
        if p0 is not None:
            pe0 = (float(demand0(p0)), p0)
    x_max = 1.7 * max([eq[0]] + ([pe0[0]] if pe0 else []))
    base = np.linspace(lo, hi, 600)
    curves = {}
    for key, f in funcs.items():
        if key in ("S0", "D0") and np.allclose(np.asarray(f(base), dtype=float),
                                               np.asarray(funcs[key[0]](base), dtype=float),
                                               rtol=5e-3, equal_nan=True):
            continue  # curve unaffected by the carbon price -> one line only
        edges = [r for target in (0.0, x_max)
                 if (r := _crossing(lambda p: float(f(p)) - target, lo, hi, n=800)) is not None]
        grid = base
        if len(edges) == 2:
            grid = np.union1d(base, np.linspace(min(edges), max(edges), 600))
        curves[key] = (np.asarray(f(grid), dtype=float), grid)
    return {"curves": curves, "eq": eq, "pe0": pe0, "x_max": x_max}


def _has_carbon(ms_: MarketState, t, producers) -> bool:
    return any(abs(ms_.cp[(t, i)]) > 1e-6 for i in producers) or any(
        abs(ms_.wedge.get((t, i, k), 0.0)) > 1e-6 for i in producers for k in ms_.regions if k != i)


def domestic_panel(ms_: MarketState, t, r, pe=True):
    p_star, q_star = ms_.ps[(t, r)], ms_.qs[(t, r)]
    funcs = {
        "S": lambda p: ms_.supply_qty(t, r, p),
        "D": lambda p: ms_.producer_demand(t, r, p),
        "Ddom": lambda p: ms_.domestic_demand(t, r, p),
    }
    s0 = d0 = None
    if pe and _has_carbon(ms_, t, [r]):
        s0 = funcs["S0"] = lambda p: ms_.supply_qty(t, r, p, carbon_free=True)
        d0 = funcs["D0"] = lambda p: ms_.producer_demand(t, r, p, carbon_free=True)
    return _panel(funcs, (q_star, p_star), 0.3 * p_star, 2.5 * p_star, s0, d0)


def exporter_panel(ms_: MarketState, t, i, j, pe=True):
    c_star, q_star = ms_.c(t, i, j), ms_.q[(t, i, j)]
    funcs = {
        "S": lambda c: ms_.export_supply(t, i, j, c),
        "D": lambda c: ms_.bilateral_demand(t, i, j, c),
    }
    s0 = None
    if pe and _has_carbon(ms_, t, [i]):
        s0 = funcs["S0"] = lambda c: ms_.export_supply(t, i, j, c, carbon_free=True)
    return _panel(funcs, (q_star, c_star), 0.3 * c_star, 1.8 * c_star, s0, funcs["D"])


def row_panel(ms_: MarketState, t, j, pe=True):
    """Aggregated ROW import market of j: all delivered prices move with the index pm."""
    exporters = [i for i in ms_.regions if i != j]
    pm_star = ms_.pm_e[(t, j)]
    q_star = sum(ms_.q[(t, i, j)] for i in exporters)
    kappa = q_star / ms_.qm_e[(t, j)]  # physical tonnes per unit of CES import composite

    def demand(pm):
        pm_e = ms_._imp_prices(j)
        pm_e[t] = pm
        return ms_.nest(j, ms_._dom_prices(j), pm_e)[1][t] * kappa

    def supply(pm, carbon_free=False):
        lam = np.asarray(pm, dtype=float) / pm_star
        return sum(ms_.export_supply(t, i, j, lam * ms_.c(t, i, j), carbon_free) for i in exporters)

    funcs = {"S": supply, "D": demand}
    s0 = None
    if pe and _has_carbon(ms_, t, exporters):
        s0 = funcs["S0"] = lambda pm: supply(pm, carbon_free=True)
    return _panel(funcs, (q_star, pm_star), 0.3 * pm_star, 1.6 * pm_star, s0, demand)


def _same_curve(a, b, x_max) -> bool:
    """True if curve b lies on curve a over a's visible part, in quantity at equal price
    or in price at equal quantity (the latter catches near-flat supply curves, where a
    negligible price difference is a large quantity difference)."""
    (xa, ya), (xb, yb) = a, b
    ok_b = np.isfinite(xb)
    if ok_b.sum() < 2:
        return False
    xb_on_a = np.interp(ya, yb[ok_b], xb[ok_b], left=np.nan, right=np.nan)
    m = np.isfinite(xa) & np.isfinite(xb_on_a) & (xa >= 0) & (xa <= x_max)
    if m.sum() > 10 and np.allclose(xa[m], xb_on_a[m], rtol=5e-3, atol=1e-3 * x_max):
        return True
    order = np.argsort(xb[ok_b])
    yb_on_a = np.interp(xa, xb[ok_b][order], yb[ok_b][order], left=np.nan, right=np.nan)
    m = np.isfinite(xa) & np.isfinite(yb_on_a) & (xa >= 0) & (xa <= x_max)
    return bool(m.sum() > 10 and np.allclose(ya[m], yb_on_a[m], rtol=2e-3))


def merge_comparison(main: dict, alt: dict) -> dict:
    """Overlay the comparison scenario's S/D (dashed) and equilibrium (open dot) on main."""
    x_max = max(main["x_max"], alt["x_max"])
    curves = dict(main["curves"])
    for key in ("S", "D"):
        if not _same_curve(main["curves"][key], alt["curves"][key], x_max):
            curves[key + "0"] = alt["curves"][key]
    return {"curves": curves, "eq": main["eq"], "pe0": alt["eq"], "x_max": x_max}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

CURVE_STYLE = {
    "S": dict(ls="-"), "D": dict(ls="-"),
    "S0": dict(ls="--"), "D0": dict(ls="--"),
    "Ddom": dict(ls=":"),
}
CURVE_TEXT = {"S": "$S$", "D": "$D$", "S0": "$S_0$", "D0": "$D_0$", "Ddom": "$D^{dom}$"}


def _limits(panel):
    q_eq, p_eq = panel["eq"]
    pts = [panel["eq"]] + ([panel["pe0"]] if panel["pe0"] else [])
    x_max = panel["x_max"]
    # Price window: where the curves are on screen, clamped around the equilibrium.
    on = []
    for x, y in panel["curves"].values():
        x = np.asarray(x, dtype=float)
        m = np.isfinite(x) & (x >= 0) & (x <= x_max)
        on.extend(np.asarray(y)[m])
    p_vals = [p for _, p in pts]
    lo = max(min(on) if on else 0.8 * p_eq, 0.7 * min(p_vals))
    hi = min(max(on) if on else 1.2 * p_eq, 1.35 * max(p_vals))
    pad = 0.05 * (hi - lo)
    return (0.0, x_max), (lo - pad, hi + pad)


LABEL_GAP_PT = 9.0  # minimum vertical spacing between direct curve labels


def _place_labels(ax, labels):
    """Direct labels at curve ends, nudged apart vertically where they would collide."""
    if not labels:
        return
    to_pt = 72.0 / ax.figure.dpi
    pos = [(ax.transData.transform((x, y))[1] * to_pt, x, y, text) for x, y, text in labels]
    pos.sort(key=lambda r: r[0])
    placed = []
    for y_pt, x, y, text in pos:
        target = y_pt
        if placed and target - placed[-1] < LABEL_GAP_PT:
            target = placed[-1] + LABEL_GAP_PT
        placed.append(target)
        ax.annotate(text, (x, y), xytext=(3, target - y_pt), textcoords="offset points",
                    fontsize=8, va="center", ha="left")


def draw_panel(ax, panel, title, ge_point=None):
    (x0, x1), (y0, y1) = _limits(panel)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    labels = []
    for key, (x, y) in panel["curves"].items():
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        m = np.isfinite(x) & (x >= 0)
        ax.plot(x[m], y[m], color=INK, lw=LW if key != "Ddom" else 0.9, **CURVE_STYLE[key])
        # Direct label at the curve's visible upper end.
        vis = m & (x <= x1) & (y >= y0) & (y <= y1)
        if vis.any():
            k = np.where(vis)[0][-1] if key in ("S", "S0") else np.where(vis)[0][0]
            labels.append((x[k], y[k], CURVE_TEXT[key]))
    _place_labels(ax, labels)
    q_eq, p_eq = panel["eq"]
    ax.plot([q_eq, q_eq], [y0, p_eq], color=GUIDE, lw=0.5, ls=":", zorder=1)
    ax.plot([x0, q_eq], [p_eq, p_eq], color=GUIDE, lw=0.5, ls=":", zorder=1)
    ax.plot(q_eq, p_eq, "o", ms=4.5, color=INK, zorder=5)
    if panel["pe0"]:
        ax.plot(*panel["pe0"], "o", ms=4.5, mfc="white", mec=INK, mew=0.9, zorder=5)
    if ge_point is not None:
        ax.plot(*ge_point, "x", ms=5, color=INK, mew=0.9, zorder=5)
    ax.set_title(title, loc="left")


PE_LABELS = {
    "main": "With carbon price (model equilibrium)",
    "alt": "Without carbon price (partial equilibrium)",
    "main_point": "Equilibrium",
    "alt_point": "PE equilibrium without carbon price",
    "tag": "pe_noco2",
}

# Scenario-key suffix -> legend name. Every carbon-priced scenario includes the
# domestic (EU ETS path) carbon price; CBAM and the export rebate come on top.
SCENARIO_NAMES = {
    "NO_CO2PRICE": "No CO$_2$ price",
    "DOMESTIC_CO2PRICE": "Domestic CO$_2$ price only",
    "DOMESTIC_CO2PRICE_EXPORTSUBSIDY": "Domestic CO$_2$ price + export rebate",
    "CBAM": "Domestic CO$_2$ price + CBAM",
    "CBAM_EXPORTSUBSIDY": "Domestic CO$_2$ price + CBAM + export rebate",
}


def scenario_name(key: str) -> str:
    tag = key.split("_", 1)[1] if "_" in key else key
    base = tag.rstrip("0123456789")
    return SCENARIO_NAMES.get(base, tag)


def comparison_labels(main_key: str, alt_key: str) -> dict:
    return {
        "main": scenario_name(main_key),
        "alt": scenario_name(alt_key),
        "main_point": f"Equilibrium: {scenario_name(main_key)}",
        "alt_point": f"Equilibrium: {scenario_name(alt_key)}",
        "tag": "alt",
    }


def legend_handles(labels: dict, ge: bool, dom: bool = True):
    h = [
        Line2D([], [], color=INK, lw=LW, label=labels["main"]),
        Line2D([], [], color=INK, lw=LW, ls="--", label=labels["alt"]),
    ]
    if dom:
        h.append(Line2D([], [], color=INK, lw=0.9, ls=":", label="Domestic buyers only"))
    h += [
        Line2D([], [], color=INK, marker="o", ls="", ms=4.5, label=labels["main_point"]),
        Line2D([], [], color=INK, marker="o", ls="", ms=4.5, mfc="white", label=labels["alt_point"]),
    ]
    if ge:
        h.append(Line2D([], [], color=INK, marker="x", ls="", ms=5, label="GE equilibrium without carbon price"))
    return h


def _build(builder, state, alt_state, *key):
    """Panel for state: PE no-carbon shift, or the comparison scenario overlaid if given."""
    if alt_state is None:
        return builder(state, *key)
    return merge_comparison(builder(state, *key, pe=False), builder(alt_state, *key, pe=False))


def plot_overview(ms_, region, names, labels, ge_state=None, alt_state=None):
    techs = ms_.techs
    fig, axes = plt.subplots(2, len(techs), figsize=(2.6 * len(techs) + 0.6, 5.4), squeeze=False)
    rows, letters = [], iter("abcdefghij")
    for col, t in enumerate(techs):
        dom = _build(domestic_panel, ms_, alt_state, t, region)
        ge = (ge_state.qs[(t, region)], ge_state.ps[(t, region)]) if ge_state else None
        draw_panel(axes[0, col], dom, f"({next(letters)}) {names[t]}: domestic market", ge)
        rows.append(_points_row(region, t, "domestic", dom, ge, labels["tag"]))
    for col, t in enumerate(techs):
        imp = _build(row_panel, ms_, alt_state, t, region)
        ge = None
        if ge_state:
            ge = (sum(ge_state.q[(t, i, region)] for i in ge_state.regions if i != region), ge_state.pm_e[(t, region)])
        draw_panel(axes[1, col], imp, f"({next(letters)}) {names[t]}: imports from ROW", ge)
        rows.append(_points_row(region, t, "imports_ROW", imp, ge, labels["tag"]))
    for ax in axes[:, 0]:
        ax.set_ylabel(PRICE_LABEL)
    for ax in axes[-1, :]:
        ax.set_xlabel(QTY_LABEL)
    for ax in axes[0, :]:
        ax.set_xlabel(QTY_LABEL)
    fig.legend(handles=legend_handles(labels, ge_state is not None), loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(h_pad=1.6)
    return fig, rows


def plot_exporters(ms_, region, t, names, labels, top_n, ge_state=None, alt_state=None):
    exporters = sorted((i for i in ms_.regions if i != region), key=lambda i: -ms_.q[(t, i, region)])[:top_n]
    ncol = min(3, len(exporters))
    nrow = int(np.ceil(len(exporters) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol + 0.6, 2.5 * nrow + 0.5), squeeze=False)
    rows = []
    for ax, i, letter in zip(axes.flat, exporters, "abcdefghijkl"):
        panel = _build(exporter_panel, ms_, alt_state, t, i, region)
        ge = (ge_state.q[(t, i, region)], ge_state.c(t, i, region)) if ge_state else None
        draw_panel(ax, panel, f"({letter}) {i} $\\rightarrow$ {region}", ge)
        rows.append(_points_row(region, t, f"exporter_{i}", panel, ge, labels["tag"]))
    for ax in axes.flat[len(exporters):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Delivered price (EUR/t)")
    for ax in axes[-1, :]:
        ax.set_xlabel(QTY_LABEL)
    fig.suptitle(f"{names[t]}: imports into {region} by exporter", x=0.02, ha="left", fontsize=9)
    fig.legend(handles=legend_handles(labels, ge_state is not None, dom=False),
               loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.08 if nrow == 1 else -0.04))
    fig.tight_layout()
    return fig, rows


def _points_row(region, t, market, panel, ge, alt_tag="pe_noco2"):
    q_eq, p_eq = panel["eq"]
    q0, p0 = panel["pe0"] if panel["pe0"] else (np.nan, np.nan)
    row = {"region": region, "tech": t, "market": market, "q_eq_Mt": q_eq, "p_eq": p_eq,
           f"q_{alt_tag}_Mt": q0, f"p_{alt_tag}": p0}
    if ge is not None:
        row.update({"q_ge_noco2_Mt": ge[0], "p_ge_noco2": ge[1]})
    return row


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def find_cache(run_model: str, year: int) -> Path | None:
    """Most recent default-configuration cache (CO2-MID, default elasticities) for the run."""
    bundle, prefix = RUN_MODELS[run_model]
    cache_dir = ms.model_output_root() / "future" / bundle / "cache"
    elas = ms.DEFAULT_ELAS
    # Default calibration price basis (and wedge settings) and, for the 3-tech model, the
    # default scrap cap -- the tags run_future_scenarios.py appends for its own defaults.
    tags = ms.calib_price_key_tag(ms.CALIB_PRICE_BASIS_DEFAULT, ms.PRICE_WEDGE_PATH_DEFAULT,
                                  False, 1.0, "mean", "mult")
    if run_model == "green-grey-scrap" and ms.SCRAP_CAP:
        tags += ms.SCRAP_CAP_KEY_TAG
    pattern = (
        f"{prefix}_all_hist_equal_*_{year}_cal-{str(ms.FUTURE_BASE_CALIB_YEAR)[-2:]}"
        f"_sdom{elas['sigma_dom']:.1f}_simp{elas['sigma_imp']:.1f}_stech{elas['sigma_tech']:.1f}"
        f"_CO2-MID_steel-iq_{ms.REGION_SET}{tags}.pkl"
    )
    candidates = sorted(cache_dir.glob(pattern), key=lambda p: os.stat(_long_path(p)).st_mtime, reverse=True)
    return candidates[0] if candidates else None


def _calibration_base_levels(meta: dict, regions: list[str], raw) -> dict:
    """Base-year levels (PD0, QSC0, ...) of the calibration the cached run started from."""
    from run_future_scenarios import LEVELS_IDX, _load_calibration

    region_set = meta.get("region_set", ms.REGION_SET)
    _, _, params = _load_calibration(meta.get("elasticity_profile", "default"), str(meta["calib_year"]), region_set)
    basis = meta.get("calib_price_basis", "unit_value")
    if basis != "unit_value":
        params = calib_prices.recalibrate(
            basis, calib_year=int(meta["calib_year"]), region_set=region_set, regions=regions,
            elasticities=meta["elasticities"], grey_fits=raw.grey_exp_curve_fits,
        ).params
    return params[LEVELS_IDX]


def rebuild_supply_drivers(meta: dict, regions: list[str], year: int) -> dict:
    """Per-tech supply curves exactly as the cached run built them."""
    scrap = meta["run_model"] == "green-grey-scrap"
    if meta.get("hbi_supply_variant"):
        # Cache from the retired --hbi-supply-variant switch (e.g. dri_fix, a 2035-only file):
        # the default A_10a file has the same 2035 curves, but other years differ -- check the
        # reconstruction residuals.
        print(f"  [WARN] cache was run with the retired HBI supply variant "
              f"'{meta['hbi_supply_variant']}'; rebuilding curves from the default A_10a file.")
    raw = load_raw_future_inputs(grey_supply_source=meta["grey_supply_source"],
                                 region_set=meta.get("region_set", ms.REGION_SET),
                                 include_scrap=scrap, co2_int_source=meta.get("co2_int_source"),
                                 grey_total_curve=bool(meta.get("grey_total_curve", False)))
    def build(base_levels=None, eta_fallback=None):
        return build_tech_supply_curve_drivers(
            raw.hbi_exp_curve_fits,
            raw.grey_exp_curve_fits_3tech if scrap else raw.grey_exp_curve_fits,
            regions, year=year,
            base_levels=base_levels, eta_fallback=eta_fallback,
            scrap_curves=raw.scrap_exp_curve_fits if scrap else None,
        )

    drivers = build()
    if any(r not in d for d in drivers.values() for r in regions):
        # A region with no fitted curve (e.g. CAM in ATLAS scrap): the run used a stylised
        # elasticity curve through that region's base-year (price, qty) point, so rebuild the
        # base levels the run calibrated to and pass them the same way run_future_scenarios.py does.
        drivers = build(base_levels=_calibration_base_levels(meta, regions, raw),
                        eta_fallback=meta["elasticities"].get("eta_s"))
    if meta.get("price_wedge"):
        # "mix_adjusted" calibration price basis: the run scaled every technology's curve of
        # region i by Gamma_i(year) -- or shifted it by (Gamma_i(year) - 1) * c_i with
        # --wedge-form add (see run_future_scenarios.py), so do the same here.
        wedge = calib_prices.wedge_for_year(meta["price_wedge"], year, int(meta["calib_year"]),
                                            meta.get("price_wedge_path", "constant"))
        drivers = calib_prices.apply_price_wedge(drivers, wedge, cost=meta.get("price_wedge_cost"),
                                                 form=meta.get("price_wedge_form") or "mult")
    return drivers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", nargs="+", default=["EUR"], help="Region(s) to plot, e.g. EUR CHA.")
    parser.add_argument("--run-model", choices=sorted(RUN_MODELS), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache", default=None, help="Path to a future cache .pkl (overrides the default selection).")
    parser.add_argument("--scenario", default="CBAM_EXPORTSUBSIDY100",
                        help="Scenario key or unique suffix (default: full policy, CBAM + export rebate).")
    parser.add_argument("--top-exporters", type=int, default=6)
    parser.add_argument("--ge-counterfactual", action="store_true",
                        help="Also mark the cache's NO_CO2PRICE general-equilibrium solution (cross).")
    parser.add_argument("--compare", default=None,
                        help="Second scenario of the same cache (key or unique suffix, e.g. DOMESTIC_CO2PRICE): "
                             "its own solved curves are drawn dashed instead of the PE no-carbon shift.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--format", nargs="+", default=["pdf", "png"])
    args = parser.parse_args()

    cache_path = Path(args.cache) if args.cache else find_cache(args.run_model, args.year)
    if cache_path is None:
        raise SystemExit(f"No default {args.run_model} cache for {args.year} found; pass --cache.")
    with open(_long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    meta = fut.get("meta") or {}
    run_model = meta.get("run_model", args.run_model)
    sdfs_all = fut["scenarios_dfs"]
    scen = resolve_scenario(sdfs_all.keys(), args.scenario)
    print(f"Cache:    {cache_path.name}\nScenario: {scen}")
    if "qdc_composite" not in sdfs_all[scen] or sdfs_all[scen]["qdc_composite"].empty:
        print("  [WARN] cache predates the tonnage closure (no qdc_composite): it was solved with a "
              "normalised top nest, so the curves below will not cross exactly at the solved point. "
              "Re-run run_future_scenarios.py for this configuration.")

    regions = sorted(sdfs_all[scen]["qsc"]["i"].unique())
    drivers = rebuild_supply_drivers(meta, regions, args.year)
    state = MarketState(sdfs_all[scen], meta, args.year, drivers)
    alt_state, labels, alt_tag = None, PE_LABELS, ""
    if args.compare:
        alt = resolve_scenario(sdfs_all.keys(), args.compare)
        if alt == scen:
            raise SystemExit("--compare must name a different scenario than --scenario.")
        print(f"Compare:  {alt}")
        alt_state = MarketState(sdfs_all[alt], meta, args.year, drivers)
        labels = comparison_labels(scen, alt)
        alt_tag = "_vs_" + (alt.split("_", 1)[1] if "_" in alt else alt)
    ge_state = None
    if args.ge_counterfactual:
        ge_state = MarketState(sdfs_all[resolve_scenario(sdfs_all.keys(), "NO_CO2PRICE")], meta, args.year, drivers)

    names = TECH_NAMES[run_model]
    out_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent / "market_equilibrium"
    os.makedirs(_long_path(out_dir), exist_ok=True)
    scen_tag = (scen.split("_", 1)[1] if "_" in scen else scen) + alt_tag

    plt.rcParams.update(STYLE)
    for region in args.region:
        res = state.residuals(region)
        print(f"\n{region}: carbon cost (EUR/t) " + ", ".join(f"{t}={state.cp[(t, region)]:.1f}" for t in state.techs)
              + "\n  reconstruction residuals (rel.): " + ", ".join(f"{k}={v:.1e}" for k, v in res.items()))
        if max(abs(v) for v in res.values()) > 1e-4:
            print("  [WARN] equilibrium not reproduced -- curves may not cross at the solved point.")

        stem = f"{region}_{run_model}"
        fig, rows = plot_overview(state, region, names, labels, ge_state, alt_state)
        figs = [(f"{stem}_market_overview_{scen_tag}_{args.year}", fig)]
        for t in state.techs:
            fig_t, rows_t = plot_exporters(state, region, t, names, labels, args.top_exporters, ge_state, alt_state)
            figs.append((f"{stem}_imports_by_exporter_{t}_{scen_tag}_{args.year}", fig_t))
            rows += rows_t
        for name, f in figs:
            for ext in args.format:
                f.savefig(_long_path(out_dir / f"{name}.{ext}"), dpi=300)
            plt.close(f)
            print(f"  saved {name}")
        points = pd.DataFrame(rows)
        points.to_csv(_long_path(out_dir / f"{stem}_market_points_{scen_tag}_{args.year}.csv"), index=False)
        print(points.round(2).to_string(index=False))
    print(f"\nOutput folder: {out_dir}")


if __name__ == "__main__":
    main()
