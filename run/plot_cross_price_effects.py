"""
plot_cross_price_effects.py — Why does a region's production of one steel type change between two policies?
=============================================================================

What this script does:
  Compares two solved scenarios of one future cache -- A (--base, e.g. DOMESTIC_CO2PRICE)
  and B (--scenario, e.g. CBAM) -- for one variety, e.g. CHA green steel, and splits its
  production change into channels. Every demand for the variety (its own region's buyers
  and every importing region's) is recomputed from the model's CES nests at a mix of
  prices taken from A or from B, factor by factor:

    own_cost      the variety's own carbon cost (shifts its supply curve)
    border        border adjustments on all flows (CBAM, export rebates)
    home          the region's other-tech prices (e.g. its grey price) seen by its own buyers
    abroad        the same prices seen by buyers abroad (its grey exports' competitiveness)
    rivals_other  other regions' other-tech prices (e.g. diverted grey elsewhere)
    rivals_same   other regions' prices of the same tech (competing green exporters)

  The variety's own price is solved from its market clearing in every mix, so each channel
  is an equilibrium quantity effect. Preference parameters, transport costs and exogenous
  total demand are identical across scenarios of one cache (checked), so with no factor
  switched the result is exactly A's equilibrium and with all switched exactly B's.

  Figures (journal style, black lines):
    1 transmission   (a) the region's other-tech market (e.g. grey): demand in A vs B.
                     (b) the variety's market: supply and demand in A (dashed) and B
                     (solid), with D_A shifted by one channel at a time, each on its
                     own (border, home, abroad, other regions' prices). Zoomed.
    2 decomposition  (a) production change by channel, each channel's average marginal
                     effect over all orderings (Shapley values; they sum to the total).
                     (b) the same change by buyer (accounting from the solved flows).
    3 relative demand  CES tech nest: ln(q_own/q_other) - ln(beta_own/beta_other) =
                     sigma_tech * ln(p_other/p_own), one line for every market. Arrows
                     move each market from A (open) to B (filled): the variety's home
                     buyers, the import nest of its export market with the largest
                     change (or --focus-market), and all other import nests as one
                     ROW point (import-volume-weighted average position, on the line).
                     (a) all shown markets, (b) zoom on the home buyers.

How to run:
  python run/plot_cross_price_effects.py --region CHA --tech RES --scenario CBAM --base DOMESTIC_CO2PRICE
  python run/plot_cross_price_effects.py --region CHA EUR --tech fossil

Outputs:
  <bundle folder>/market_equilibrium/
    <region>_<run-model>_cross_<tech>_<B>_vs_<A>_<year>_{transmission,decomposition,relative_demand}.pdf/.png
    <region>_<run-model>_cross_<tech>_<B>_vs_<A>_<year>_decomposition.csv
"""

import argparse
import math
import os
import pickle
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.optimize import brentq

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

import plot_market_equilibrium as pme  # noqa: E402  (sibling script in run/)
from plot_market_equilibrium import GUIDE, INK, LW, STYLE, MarketState, scenario_name  # noqa: E402

FACTORS = ["own_cost", "border", "home", "abroad", "rivals_other", "rivals_same"]
SHORT = {"RES": "green", "fossil": "grey", "scrap": "scrap"}
STEP_GREY = "0.55"
BAR_FILL = "0.65"


class CrossPrice:
    """Market clearing of variety (t, r) at prices mixed from scenario A and scenario B."""

    def __init__(self, A: MarketState, B: MarketState, t: str, r: str):
        self.A, self.B, self.t, self.r = A, B, t, r
        self._check_common_parameters()
        self._cache = {}

    def _check_common_parameters(self):
        A, B = self.A, self.B
        pairs = [("tc", A.tc, B.tc), ("alpha", A.alpha, B.alpha), ("qdc", A.qdc, B.qdc),
                 ("theta", A.theta, B.theta), ("beta_d", A.beta_d, B.beta_d), ("beta_m", A.beta_m, B.beta_m)]
        for name, a, b in pairs:
            dev = max(abs(a[k] / b[k] - 1.0) for k in a if b.get(k))
            if dev > 1e-3:
                print(f"  [WARN] {name} differs between scenarios (max rel. {dev:.1e}); using scenario A's")

    def _src(self, factor, mask) -> MarketState:
        return self.B if factor in mask else self.A

    def price(self, u, i, viewer, mask):
        """Producer price of variety (u, i) as seen by buyers in `viewer` (not the own variety)."""
        if i == self.r:
            factor = "home" if viewer == self.r else "abroad"
        else:
            factor = "rivals_same" if u == self.t else "rivals_other"
        return self._src(factor, mask).ps[(u, i)]

    def delivered(self, u, i, k, mask, p_own=None):
        p = p_own if (i == self.r and u == self.t) else self.price(u, i, k, mask)
        w = self._src("border", mask).wedge.get((u, i, k), 0.0)
        return p * (1.0 + self.A.tc[(i, k)]) + w

    def import_index(self, u, k, mask, p_own=None):
        A, s = self.A, self.A.sig_m[u]
        tot = sum(A.alpha[(u, i, k)] * self.delivered(u, i, k, mask, p_own) ** (1 - s)
                  for i in A.regions if i != k)
        return tot ** (1 / (1 - s))

    def demand(self, p, mask, by_buyer=False):
        """Demand for (t, r) at its producer price p, by buying region if by_buyer."""
        A, t, r = self.A, self.t, self.r
        p = np.asarray(p, dtype=float)
        pd_r = {u: (p if u == t else self.price(u, r, r, mask)) for u in A.techs}
        pm_r = {u: self.import_index(u, r, mask) for u in A.techs}
        out = {r: A.nest(r, pd_r, pm_r)[0][t]}
        for k in A.regions:
            if k == r:
                continue
            pd_k = {u: self.price(u, k, k, mask) for u in A.techs}
            pm_k = {u: self.import_index(u, k, mask, p) for u in A.techs}
            qm = A.nest(k, pd_k, pm_k)[1][t]
            out[k] = qm * A.alpha[(t, r, k)] * (pm_k[t] / self.delivered(t, r, k, mask, p)) ** A.sig_m[t]
        return out if by_buyer else sum(out.values())

    def supply(self, p, mask):
        cp = self._src("own_cost", mask).cp[(self.t, self.r)]
        return self.A.supply[(self.t, self.r)].qty(p, cp)

    def equilibrium(self, mask) -> tuple[float, float]:
        """(quantity, price) clearing the variety's market for this factor mix."""
        key = frozenset(mask)
        if key not in self._cache:
            p_a = self.A.ps[(self.t, self.r)]
            grid = np.linspace(0.6 * p_a, 1.6 * p_a, 800)
            excess = self.supply(grid, mask) - self.demand(grid, mask)
            idx = np.where(np.sign(excess[:-1]) != np.sign(excess[1:]))[0]
            if len(idx) == 0:
                raise RuntimeError(f"No market-clearing price for mix {sorted(mask)}")
            f = lambda p: float(self.supply(p, mask) - self.demand(p, mask))  # noqa: E731
            p0 = brentq(f, grid[idx[0]], grid[idx[0] + 1], xtol=1e-10)
            self._cache[key] = (float(self.demand(p0, mask)), p0)
        return self._cache[key]

    def shapley(self) -> dict:
        """Each factor's average marginal effect on production over all orderings."""
        n = len(FACTORS)
        phi = {}
        for f in FACTORS:
            rest = [g for g in FACTORS if g != f]
            total = 0.0
            for size in range(n):
                w = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
                for subset in combinations(rest, size):
                    s = set(subset)
                    total += w * (self.equilibrium(s | {f})[0] - self.equilibrium(s)[0])
            phi[f] = total
        return phi


def factor_labels(t, r, others) -> dict:
    own, oth = SHORT.get(t, t), "/".join(SHORT.get(u, u) for u in others)
    return {
        "own_cost": f"Own carbon cost ({r} {own})",
        "border": "Border adjustments (CBAM, export rebates)",
        "home": f"{r} {oth} price, {r} buyers",
        "abroad": f"{r} {oth} price, buyers abroad",
        "rivals_other": f"Other regions' {oth} prices",
        "rivals_same": f"Other regions' {own} prices",
    }


# ---------------------------------------------------------------------------
# Figure 1: transmission
# ---------------------------------------------------------------------------

def _window(points, curves, x_rel=0.03, pad=0.6):
    """Zoomed limits: x frames the equilibrium points, y the curves inside that x-range."""
    qs = [q for q, _ in points]
    span = max(max(qs) - min(qs), x_rel * float(np.mean(qs)))
    x0, x1 = min(qs) - pad * span, max(qs) + pad * span
    ys = [p for _, p in points]
    for x, y in curves:
        m = np.isfinite(x) & (x >= x0) & (x <= x1)
        ys.extend(y[m])
    lo, hi = min(ys), max(ys)
    return (x0, x1), (lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))


def _draw(ax, curves, points, lims):
    """curves: [(x, y, style dict, label or None)], points: [(q, p, filled)]."""
    (x0, x1), (y0, y1) = lims
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    labels = []
    for x, y, style, text in curves:
        m = np.isfinite(x)
        ax.plot(x[m], y[m], **style)
        vis = m & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if text and vis.any():
            k = np.where(vis)[0][0] if text.startswith("$D") else np.where(vis)[0][-1]
            labels.append((x[k], y[k], text))
    pme._place_labels(ax, labels)
    for q, p, filled in points:
        ax.plot(q, p, "o", ms=4.5, mfc=INK if filled else "white", mec=INK, mew=0.9, zorder=5)


def plot_transmission(cp: CrossPrice, names, labels_ab):
    A, B, t, r = cp.A, cp.B, cp.t, cp.r
    u = [x for x in A.techs if x != t][0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3))

    # (a) other tech's market in r: each scenario's own solved slice.
    pts = [(A.qs[(u, r)], A.ps[(u, r)], False), (B.qs[(u, r)], B.ps[(u, r)], True)]
    P = np.linspace(0.9, 1.1, 2500) * A.ps[(u, r)]
    curves = [
        (A.producer_demand(u, r, P), P, dict(color=INK, lw=LW, ls="--"), "$D_A$"),
        (B.producer_demand(u, r, P), P, dict(color=INK, lw=LW), "$D_B$"),
        (B.supply_qty(u, r, P), P, dict(color=INK, lw=LW), "$S$"),
    ]
    if abs(A.cp[(u, r)] - B.cp[(u, r)]) > 1e-6:
        curves.append((A.supply_qty(u, r, P), P, dict(color=INK, lw=LW, ls="--"), "$S_A$"))
    _draw(ax1, curves, [(q, p, f) for q, p, f in pts], _window([(q, p) for q, p, _ in pts], [c[:2] for c in curves]))
    ax1.set_title(f"(a) {names[u]}, {r}", loc="left")

    # (b) the variety's market: D_A shifted by one channel at a time (each on its own).
    steps = [("$D_A$", set()), ("$D_1$", {"border"}), ("$D_2$", {"home"}),
             ("$D_3$", {"abroad"}), ("$D_4$", {"rivals_other", "rivals_same"}),
             ("$D_B$", set(FACTORS) - {"own_cost"})]
    P = np.linspace(0.97, 1.03, 4000) * A.ps[(t, r)]
    curves = []
    for k, (text, mask) in enumerate(steps):
        style = dict(color=INK, lw=LW, ls="--") if k == 0 else (
            dict(color=INK, lw=LW) if k == len(steps) - 1 else dict(color=STEP_GREY, lw=0.8))
        curves.append((cp.demand(P, mask), P, style, text))
    curves.append((cp.supply(P, set(FACTORS)), P, dict(color=INK, lw=LW), "$S$"))
    if abs(A.cp[(t, r)] - B.cp[(t, r)]) > 1e-6:
        curves.append((cp.supply(P, set()), P, dict(color=INK, lw=LW, ls="--"), "$S_A$"))
    eq_pts = [(*cp.equilibrium(set()), False), (*cp.equilibrium(set(FACTORS)), True)]
    step_eqs = [cp.equilibrium(m) for _, m in steps]
    _draw(ax2, curves, eq_pts, _window([e[:2] for e in eq_pts] + step_eqs, [c[:2] for c in curves]))
    ax2.set_title(f"(b) {names[t]}, {r}", loc="left")

    for ax in (ax1, ax2):
        ax.set_xlabel(pme.QTY_LABEL)
    ax1.set_ylabel(pme.PRICE_LABEL)
    lab = factor_labels(t, r, [u])
    handles = [
        Line2D([], [], color=INK, lw=LW, ls="--", label=f"$D_A$: {labels_ab['A']}"),
        Line2D([], [], color=STEP_GREY, lw=0.8, label=f"$D_1$: $D_A$ + {lab['border'][0].lower() + lab['border'][1:]}"),
        Line2D([], [], color=STEP_GREY, lw=0.8, label=f"$D_2$: $D_A$ + {lab['home']}"),
        Line2D([], [], color=STEP_GREY, lw=0.8, label=f"$D_3$: $D_A$ + {lab['abroad']}"),
        Line2D([], [], color=STEP_GREY, lw=0.8, label="$D_4$: $D_A$ + other regions' prices (all techs)"),
        Line2D([], [], color=INK, lw=LW, label=f"$D_B$: {labels_ab['B']} (all prices)"),
        Line2D([], [], color=INK, marker="o", ls="", ms=4.5, mfc="white", label="Equilibrium A"),
        Line2D([], [], color=INK, marker="o", ls="", ms=4.5, label="Equilibrium B"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: decomposition bars
# ---------------------------------------------------------------------------

def destination_changes(A, B, t, r, top=2) -> dict:
    """Production change by buyer: home buyers, the largest export changes, the rest."""
    dom = B.qd_e[(t, r)] - A.qd_e[(t, r)]
    exp = {k: B.q[(t, r, k)] - A.q[(t, r, k)] for k in A.regions if k != r}
    named = sorted(exp, key=lambda k: -abs(exp[k]))[:top]
    out = {f"{r} buyers": dom}
    out.update({f"Exports to {k}": exp[k] for k in named})
    out["Exports to other regions"] = sum(v for k, v in exp.items() if k not in named)
    return out


def _bars(ax, items: dict, total: float, title):
    names = list(items) + ["Total change"]
    vals = list(items.values()) + [total]
    y = np.arange(len(names))[::-1]
    colors = [BAR_FILL] * len(items) + [INK]
    ax.barh(y, vals, height=0.6, color=colors)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    lim = max(abs(v) for v in vals) * 1.45
    ax.set_xlim(-lim, lim)
    for yy, v in zip(y, vals):
        ax.annotate(f"{v:+.2f}", (v, yy), xytext=(3 if v >= 0 else -3, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", fontsize=7.5)
    ax.set_xlabel("Change in production (Mt)")
    ax.set_title(title, loc="left")


def plot_decomposition(cp: CrossPrice, phi: dict, names):
    A, B, t, r = cp.A, cp.B, cp.t, cp.r
    others = [u for u in A.techs if u != t]
    lab = factor_labels(t, r, others)
    total = cp.equilibrium(set(FACTORS))[0] - cp.equilibrium(set())[0]
    by_channel = {lab[f]: phi[f] for f in FACTORS if abs(phi[f]) > 1e-6}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.8))
    _bars(ax1, by_channel, total, "(a) By channel")
    _bars(ax2, destination_changes(A, B, t, r), total, "(b) By buyer")
    fig.suptitle(f"{names[t]} production in {r}", x=0.02, ha="left", fontsize=9)
    fig.tight_layout()
    return fig, total


# ---------------------------------------------------------------------------
# Figure 3: relative demand
# ---------------------------------------------------------------------------

def nest_point(S: MarketState, kind, k, t, u):
    """(x, y) of a CES tech nest: x = ln(p_u/p_t), y = ln(q_t/q_u) - ln(beta_t/beta_u)."""
    if kind == "dom":
        p, q, b = S.ps, S.qd_e, S.beta_d
    else:
        p, q, b = S.pm_e, S.qm_e, S.beta_m
    return (math.log(p[(u, k)] / p[(t, k)]),
            math.log(q[(t, k)] / q[(u, k)]) - math.log(b[(t, k)] / b[(u, k)]))


def _row_point(S: MarketState, regions, t, u, weights):
    """Import-volume-weighted average nest position over `regions` (stays on the CES line)."""
    pts = [nest_point(S, "imp", k, t, u) for k in regions]
    w = np.array([weights[k] for k in regions])
    return tuple(np.average(np.array(pts), axis=0, weights=w))


MARKERS = {"home": "o", "focus": "s", "row": "^"}
ARROW_OFFSET_PT = 7.0  # arrows run parallel to the CES line, this far below it


def _arrow_beside_line(ax, a, b, slope):
    """Arrow from a to b drawn parallel to the line, shifted to its lower-right side."""
    from matplotlib.transforms import offset_copy
    d0 = ax.transData.transform((0.0, 0.0))
    d1 = ax.transData.transform((1.0, slope))
    dx, dy = d1 - d0
    nx, ny = dy, -dx
    norm = math.hypot(nx, ny)
    trans = offset_copy(ax.transData, fig=ax.figure, x=ARROW_OFFSET_PT * nx / norm,
                        y=ARROW_OFFSET_PT * ny / norm, units="points")
    ax.annotate("", b, a, xycoords=trans, textcoords=trans,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=2, shrinkB=2, mutation_scale=8))


def plot_relative_demand(cp: CrossPrice, names, focus: str | None, u: str):
    A, B, t, r = cp.A, cp.B, cp.t, cp.r
    if focus is None:
        focus = max((k for k in A.regions if k != r), key=lambda k: abs(B.q[(t, r, k)] - A.q[(t, r, k)]))
    row = [k for k in A.regions if k not in (r, focus)]
    weights = {k: A.qm_e[(t, k)] + A.qm_e[(u, k)] for k in row}
    pts = {
        ("home", f"{r} buyers"): (nest_point(A, "dom", r, t, u), nest_point(B, "dom", r, t, u)),
        ("focus", f"{focus} imports"): (nest_point(A, "imp", focus, t, u), nest_point(B, "imp", focus, t, u)),
        ("row", "ROW imports"): (_row_point(A, row, t, u, weights), _row_point(B, row, t, u, weights)),
    }
    sig = A.sig_t
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2))

    def panel(ax, keys, title):
        xs = [c[0] for k in keys for c in pts[k]]
        span = max(max(xs) - min(xs), 1e-3)
        x0, x1 = min(xs) - 0.25 * span, max(xs) + 0.25 * span
        xl = np.array([x0, x1])
        ax.plot(xl, sig * xl, color=INK, lw=LW)
        ax.set_xlim(x0, x1)
        ax.set_ylim(sig * x0, sig * x1)
        texts = []
        for key in keys:
            kind, label = key
            (xa, ya), (xb, yb) = pts[key]
            _arrow_beside_line(ax, (xa, ya), (xb, yb), sig)
            mk = MARKERS[kind]
            ax.plot(xa, ya, mk, ms=5, mfc="white", mec=INK, mew=0.9, zorder=5)
            ax.plot(xb, yb, mk, ms=5, color=INK, zorder=5)
            texts.append((xb, yb, label))
        # Labels at each scenario-B point, left of and above the line.
        to_pt = 72.0 / ax.figure.dpi
        placed = []
        for x, y, label in sorted(texts, key=lambda r: ax.transData.transform((r[0], r[1]))[1]):
            y_pt = ax.transData.transform((x, y))[1] * to_pt
            target = max(y_pt, placed[-1] + pme.LABEL_GAP_PT) if placed else y_pt
            placed.append(target)
            ax.annotate(label, (x, y), xytext=(-6, target - y_pt + 4), textcoords="offset points",
                        fontsize=7.5, ha="right", va="bottom")
        ax.set_xlabel(rf"$\ln(p_{{{SHORT.get(u, u)}}}\,/\,p_{{{SHORT.get(t, t)}}})$")
        ax.set_title(title, loc="left")

    panel(ax1, list(pts), "(a) Home buyers and export markets")
    home = ("home", f"{r} buyers")
    panel(ax2, [home], f"(b) {home[1]} (zoom)")
    ax1.set_ylabel(rf"$\ln(q_{{{SHORT.get(t, t)}}}\,/\,q_{{{SHORT.get(u, u)}}})$ (share-adjusted)")
    ax2.annotate(rf"slope $\sigma_{{tech}} = {sig:g}$", (0.04, 0.92), xycoords="axes fraction", fontsize=8)
    handles = [Line2D([], [], color=INK, lw=LW, label="CES relative demand (all markets)")]
    handles += [Line2D([], [], color=INK, marker=MARKERS[k], ls="", ms=5, mfc="white", label=lbl)
                for (k, lbl) in pts]
    handles += [
        Line2D([], [], color=INK, marker="o", ls="", ms=5, mfc="white", label="Open: scenario A"),
        Line2D([], [], color=INK, marker="o", ls="", ms=5, label="Filled: scenario B"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", nargs="+", default=["CHA"])
    parser.add_argument("--tech", default="RES", help="Variety whose production is explained (RES, fossil, scrap).")
    parser.add_argument("--vs-tech", default=None, help="Other tech for figures 1 and 3 (default: first other active tech).")
    parser.add_argument("--scenario", default="CBAM", help="Scenario B (key or unique suffix).")
    parser.add_argument("--base", default="DOMESTIC_CO2PRICE", help="Scenario A (key or unique suffix).")
    parser.add_argument("--run-model", choices=sorted(pme.RUN_MODELS), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--focus-market", default=None,
                        help="Export market shown separately in figure 3 (default: largest export change).")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--format", nargs="+", default=["pdf", "png"])
    args = parser.parse_args()

    cache_path = Path(args.cache) if args.cache else pme.find_cache(args.run_model, args.year)
    if cache_path is None:
        raise SystemExit(f"No default {args.run_model} cache for {args.year} found; pass --cache.")
    with open(pme._long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    meta = fut.get("meta") or {}
    run_model = meta.get("run_model", args.run_model)
    sdfs = fut["scenarios_dfs"]
    key_b = pme.resolve_scenario(sdfs.keys(), args.scenario)
    key_a = pme.resolve_scenario(sdfs.keys(), args.base)
    print(f"Cache: {cache_path.name}\nA: {key_a}\nB: {key_b}")

    regions = sorted(sdfs[key_b]["qsc"]["i"].unique())
    drivers = pme.rebuild_supply_drivers(meta, regions, args.year)
    A = MarketState(sdfs[key_a], meta, args.year, drivers)
    B = MarketState(sdfs[key_b], meta, args.year, drivers)
    if args.tech not in A.techs:
        raise SystemExit(f"--tech {args.tech} not active in this run ({A.techs})")
    names = pme.TECH_NAMES[run_model]
    labels_ab = {"A": scenario_name(key_a), "B": scenario_name(key_b)}
    out_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent / "market_equilibrium"
    os.makedirs(pme._long_path(out_dir), exist_ok=True)
    tag_a, tag_b = key_a.split("_", 1)[1], key_b.split("_", 1)[1]

    plt.rcParams.update(STYLE)
    for r in args.region:
        t = args.tech
        u = args.vs_tech or [x for x in A.techs if x != t][0]
        cp = CrossPrice(A, B, t, r)
        qa, pa = cp.equilibrium(set())
        qb, pb = cp.equilibrium(set(FACTORS))
        print(f"\n{r} {t}: A q={qa:.3f} (solved {A.qs[(t, r)]:.3f}), B q={qb:.3f} (solved {B.qs[(t, r)]:.3f})")
        if abs(qa / A.qs[(t, r)] - 1) > 1e-4 or abs(qb / B.qs[(t, r)] - 1) > 1e-4:
            print("  [WARN] mixed-price model does not reproduce the solved equilibria")
        phi = cp.shapley()
        lab = factor_labels(t, r, [x for x in A.techs if x != t])
        for f in FACTORS:
            print(f"  {lab[f]:45s} {phi[f]:+8.3f} Mt")
        print(f"  {'sum':45s} {sum(phi.values()):+8.3f} Mt  (total {qb - qa:+.3f})")

        stem = f"{r}_{run_model}_cross_{t}_{tag_b}_vs_{tag_a}_{args.year}"
        figs = {
            "transmission": plot_transmission(cp, names, labels_ab),
            "decomposition": plot_decomposition(cp, phi, names)[0],
            "relative_demand": plot_relative_demand(cp, names, args.focus_market, u),
        }
        for name, fig in figs.items():
            for ext in args.format:
                fig.savefig(pme._long_path(out_dir / f"{stem}_{name}.{ext}"), dpi=300)
            plt.close(fig)
            print(f"  saved {stem}_{name}")
        rows = [{"kind": "channel", "item": lab[f], "factor": f, "delta_Mt": phi[f]} for f in FACTORS]
        rows += [{"kind": "buyer", "item": k, "factor": "", "delta_Mt": v}
                 for k, v in destination_changes(A, B, t, r).items()]
        rows.append({"kind": "total", "item": "Total change", "factor": "", "delta_Mt": qb - qa})
        pd.DataFrame(rows).to_csv(pme._long_path(out_dir / f"{stem}_decomposition.csv"), index=False)
    print(f"\nOutput folder: {out_dir}")


if __name__ == "__main__":
    main()
