"""
plot_cbam_mix_sweep.py — Diagnostics of the per-tech / import-average CBAM blend
=============================================================================

What this script does:
  Reads the caches written by run/run_cbam_mix_sweep.py (one per import-average CBAM weight
  w, see run_future_scenarios.py --cbam-import-weight) and plots, against w (0-100%):

    1. cbam_mix_co2_<year>.png             global CO2 emissions (MtCO2)
    2. cbam_mix_green_imports_eur_<year>.png  green (RES) imports to EUR (Mt)
    3. cbam_mix_green_production_<year>.png   green production: global, EUR, non-EUR (Mt)
       cbam_mix_total_production_<year>.png   total production (all goods): global, EUR, non-EUR (Mt)
       -- levels of the CBAM and the CBAM + export-rebate scenario at each w.
    4-a. Resource shuffling, change vs DOMESTIC_CO2PRICE (Mt; import share in percentage points)
         per good (green, grey, scrap if present), for EUR (production, imports from non-EUR,
         exports to non-EUR, domestic consumption of domestic production, import share of
         consumption = imports / (domestic consumption of domestic production + imports))
         and non-EUR as a whole (production, exports to EUR, domestic consumption of domestic
         production, exports to non-EUR):
         cbam_mix_shuffling_bars_w0_<year>.png    bars for the per-tech CBAM (w = 0)
         cbam_mix_shuffling_lines_<year>.png      one panel per metric, change vs w
    4-b. cbam_mix_shuffling_factor_<year>.png  aggregate (green/grey) shuffling factor,
         DOMESTIC -> CBAM(w), as in src/viz_resource_shuffling.py.
  Each CBAM(w) and CBAM+rebate(w) is compared with the same cache's DOMESTIC_CO2PRICE
  scenario (the rebate scenario against DOMESTIC too, as in viz_resource_shuffling.py).
  Also writes cbam_mix_metrics_<year>.csv with every value plotted.

  Grid mode (--rebate-weights, the export rebate's own weight w_r, see run_cbam_mix_sweep.py):
  line families for the CBAM + export rebate scenario -- x = CBAM weight w, one line per w_r --
  of global CO2, green imports to EUR, green production (global/EUR/non-EUR) and the
  shuffling factor: cbam_mix_grid_*_<year>.png, cbam_mix_grid_metrics_<year>.csv. Also the
  transpose (x = w_r, a line per w: cbam_mix_grid_byrebate_*) and both families overlaid in
  one panel (solid x = w, dashed x = w_r: cbam_mix_grid_overlay_*). Heatmaps (x = w, y = w_r,
  annotated cells, contours; level and change vs the per-tech corner w = w_r = 0):
  cbam_mix_heatmap_<metric>_*, and all change panels on one page: cbam_mix_heatmap_overview_change_*.

How to run:
  python run/plot_cbam_mix_sweep.py                     # same defaults as run_cbam_mix_sweep.py
  python run/plot_cbam_mix_sweep.py --weights 0,0.5,1 --year 2050
  python run/plot_cbam_mix_sweep.py --weights 0,0.2,0.4,0.6,0.8,1 --rebate-weights 0,0.2,0.4,0.6,0.8,1
  python run/plot_cbam_mix_sweep.py --blend-basis production_mix   # blend with the production
      # average; every output filename then carries "_prodavg" after the year
  python run/plot_cbam_mix_sweep.py --weights 0,0.2,0.4,0.6,0.8,1 --rebate-weights 0,0.2,0.4,0.6,0.8,1 \
      --compare-blend-bases   # per metric one PNG: import- vs production-average heatmaps and
      # their difference (cbam_mix_heatmap_blendcmp_<metric>_*)

Outputs:
  outputs/<variant>/future/<bundle>/cbam_mix_sweep/ (or --output-dir); filenames carry the
  calibration price-basis tag when it is not unit_value (e.g. "_pb-mixw").
"""

import argparse
import pickle
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root / "run"))

from config import model_settings as ms  # noqa: E402
from plot_production_share_mekko import TECH_ORDER, _long_path, resolve_scenario  # noqa: E402
from run_cbam_mix_sweep import BUNDLES, add_config_args, sweep_cache_path, sweep_points  # noqa: E402
from viz_resource_shuffling import TECH_LABELS as SHUFFLING_LABELS, compute_shuffling_factors  # noqa: E402

FOCUS = "EUR"
SCENARIOS = {"DOMESTIC": "DOMESTIC_CO2PRICE", "CBAM": "CBAM", "CBAM + export rebate": "CBAM_EXPORTSUBSIDY100"}
POLICIES = ["CBAM", "CBAM + export rebate"]
POLICY_STYLE = {"CBAM": dict(linestyle="-", marker="o"), "CBAM + export rebate": dict(linestyle="--", marker="s")}
POLICY_HATCH = {"CBAM": None, "CBAM + export rebate": "//"}
# Darker than the mekko fills so lines stay visible on white.
GOOD_COLORS = {"RES": "#2E8B8B", "fossil": "#4A4D4A", "scrap": "#9A9D9A"}
GOOD_NAMES = {"RES": "green", "fossil": "grey", "scrap": "scrap"}
POLICY_COLORS = {"CBAM": "#1f4e79", "CBAM + export rebate": "#c0504d"}

EUR_METRICS = [
    ("eur_prod", "EUR production"),
    ("eur_imp", "EUR imports from non-EUR"),
    ("eur_exp", "EUR exports to non-EUR"),
    ("eur_dom", "EUR domestic consumption\nof domestic production"),
    ("eur_imp_share", "EUR import share of\nconsumption (pp)"),
]
NONEUR_METRICS = [
    ("non_prod", "non-EUR production"),
    ("non_exp_eur", "non-EUR exports to EUR"),
    ("non_dom", "non-EUR domestic consumption\nof domestic production"),
    ("non_exp_non", "non-EUR exports to non-EUR"),
]
SHARE_METRICS = {"eur_imp_share"}


def _year(df: pd.DataFrame, year: int) -> pd.DataFrame:
    return df[df["year"] == year] if "year" in df.columns else df


def scenario_metrics(dfs: dict, year: int) -> dict:
    """Levels of every plotted quantity for one scenario: {"co2": MtCO2, "green_imp_eur": Mt,
    "green_prod_*": Mt, (metric, tech): Mt or %}."""
    qsc = _year(dfs["qsc_e"], year)
    qd = _year(dfs["qd_e"], year)
    q = _year(dfs["q_ij_e"], year)
    q = q[q["i"] != q["j"]]
    techs = [t for t in TECH_ORDER if t in set(qsc["e"])]
    out = {"co2": float(_year(dfs["co2_emissions"], year)["co2_emissions"].sum()), "techs": techs}

    for t in techs:
        p = qsc[qsc["e"] == t]
        d = qd[qd["e"] == t]
        f = q[q["e"] == t]
        eur_imp = float(f.loc[(f["j"] == FOCUS), "quantity_e_Mt"].sum())
        eur_dom = float(d.loc[d["region"] == FOCUS, "q_dom_e_Mt"].sum())
        values = {
            "eur_prod": float(p.loc[p["region"] == FOCUS, "production_e_Mt"].sum()),
            "eur_imp": eur_imp,
            "eur_exp": float(f.loc[(f["i"] == FOCUS), "quantity_e_Mt"].sum()),
            "eur_dom": eur_dom,
            "eur_imp_share": 100.0 * eur_imp / (eur_dom + eur_imp) if eur_dom + eur_imp > 0 else np.nan,
            "non_prod": float(p.loc[p["region"] != FOCUS, "production_e_Mt"].sum()),
            "non_exp_eur": eur_imp,
            "non_dom": float(d.loc[d["region"] != FOCUS, "q_dom_e_Mt"].sum()),
            "non_exp_non": float(f.loc[(f["i"] != FOCUS) & (f["j"] != FOCUS), "quantity_e_Mt"].sum()),
        }
        for metric, value in values.items():
            out[(metric, t)] = value
    out["green_imp_eur"] = out.get(("eur_imp", "RES"), 0.0)
    out["green_prod_global"] = out.get(("eur_prod", "RES"), 0.0) + out.get(("non_prod", "RES"), 0.0)
    out["green_prod_eur"] = out.get(("eur_prod", "RES"), 0.0)
    out["green_prod_noneur"] = out.get(("non_prod", "RES"), 0.0)
    out["total_prod_eur"] = sum(out.get(("eur_prod", t), 0.0) for t in techs)
    out["total_prod_noneur"] = sum(out.get(("non_prod", t), 0.0) for t in techs)
    out["total_prod_global"] = out["total_prod_eur"] + out["total_prod_noneur"]
    return out


def load_sweep(args) -> tuple[pd.DataFrame, list[str], dict]:
    """Long table [w, w_r, scenario, metric, tech, value, change] (w = CBAM weight, w_r = rebate
    weight; change = vs DOMESTIC of the same cache), the techs present, and the meta of the
    first cache found."""
    import run_future_scenarios as rfs

    rows, techs, meta0 = [], None, None
    for w, w_r in sweep_points(args):
        path = sweep_cache_path(w, args, w_r)
        if not rfs._cache_exists(path):
            print(f"[WARN] w={w:g} w_r={w_r:g}: no cache {path.name} -- run run/run_cbam_mix_sweep.py first; skipped.")
            continue
        with open(_long_path(path), "rb") as fh:
            cache = pickle.load(fh)
        meta0 = meta0 or cache.get("meta") or {}
        sdfs = cache["scenarios_dfs"]
        runs = {label: sdfs[resolve_scenario(sdfs, key)] for label, key in SCENARIOS.items()}
        metrics = {label: scenario_metrics(dfs, args.year) for label, dfs in runs.items()}
        techs = techs or metrics["DOMESTIC"]["techs"]
        for label in POLICIES:
            m, ref = metrics[label], metrics["DOMESTIC"]
            for key, value in m.items():
                if key == "techs":
                    continue
                metric, tech = key if isinstance(key, tuple) else (key, "")
                rows.append({"w": w, "w_r": w_r, "scenario": label, "metric": metric, "tech": tech,
                             "value": value, "change": value - ref[key]})
            factors = compute_shuffling_factors(runs["DOMESTIC"], runs[label], years=[args.year])["aggregate"]
            for tech, name in SHUFFLING_LABELS.items():
                rows.append({"w": w, "w_r": w_r, "scenario": label, "metric": "shuffling_factor", "tech": tech,
                             "value": factors.get(name, np.nan), "change": np.nan})
    if not rows:
        raise SystemExit("No sweep cache found; run run/run_cbam_mix_sweep.py first.")
    return pd.DataFrame(rows), techs, meta0


def _series(df, metric, scenario, tech="", col="value") -> pd.Series:
    sel = df[(df["metric"] == metric) & (df["scenario"] == scenario) & (df["tech"] == tech)]
    return sel.set_index("w")[col].sort_index()


def _is_constant(values) -> bool:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return v.size > 0 and np.ptp(v) <= 1e-6 * max(np.abs(v).max(), 1.0)


def _mark_constant(ax) -> None:
    """A panel whose lines are all constant (e.g. global total production, which equals the
    exogenous global demand) gets a +-1% y-range and a note instead of an axis of solver noise."""
    lines = [ln.get_ydata() for ln in ax.get_lines() if len(ln.get_ydata())]
    if not lines or not _is_constant(np.concatenate(lines)):
        return
    v = float(np.nanmean(np.concatenate(lines)))
    ax.set_ylim(v * 0.99, v * 1.01)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.text(0.5, 0.08, f"constant ({v:,.1f}): equals exogenous global demand", transform=ax.transAxes,
            ha="center", fontsize=8, color="#444444")


def _w_axis(ax) -> None:
    ax.set_xlim(-0.03, 1.03)
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


# Wording of the average the weights blend with (set from --blend-basis by _set_blend).
BLEND_WORDS = {
    "import_mix": {"adj": "import-average", "Adj": "Import-average", "noun": "import average",
                   "desc": "average of imports (per exporter)", "tag": ""},
    "production_mix": {"adj": "production-average", "Adj": "Production-average", "noun": "production average",
                       "desc": "average of the exporter's production", "tag": "_prodavg"},
}
AVG = BLEND_WORDS["import_mix"]
W_LABEL = "Share of import-average CBAM w (0% = per technology, 100% = import average)"  # see _set_blend


def _title(fig, text: str, subtitle: str) -> None:
    # Wrap the subtitle to the figure width (~16 characters per inch at this size), so long
    # policy descriptions don't stretch narrow single-panel figures.
    width = max(60, int(fig.get_figwidth() * 16))
    fig.suptitle(f"{text}\n" + textwrap.fill(subtitle, width), fontsize=11, weight="bold")


def plot_levels(df, metric_specs, title, ylabel, subtitle) -> plt.Figure:
    """One panel per (metric, panel title); a line per policy scenario against w."""
    fig, axes = plt.subplots(1, len(metric_specs), figsize=(5.2 * len(metric_specs), 4.6), squeeze=False)
    for ax, (metric, panel_title) in zip(axes[0], metric_specs):
        for label in POLICIES:
            s = _series(df, metric, label)
            ax.plot(s.index, s.values, color=POLICY_COLORS[label], label=label, linewidth=2, **POLICY_STYLE[label])
        ax.set_title(panel_title, fontsize=10)
        _mark_constant(ax)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(W_LABEL if len(metric_specs) == 1 else f"{AVG['Adj']} CBAM share w")
        _w_axis(ax)
    axes[0][0].legend(frameon=False, fontsize=9)
    _title(fig, title, subtitle)
    fig.tight_layout()
    return fig


def plot_shuffling_bars(df, techs, subtitle) -> plt.Figure:
    """Change vs DOMESTIC at w = 0 (per-tech CBAM): EUR Mt metrics, EUR import share (pp),
    non-EUR Mt metrics; a bar per good, solid = CBAM, hatched = CBAM + export rebate."""
    w0 = df["w"].min()
    d0 = df[df["w"] == w0]
    groups = [
        ("EUR (Mt)", [m for m in EUR_METRICS if m[0] not in SHARE_METRICS]),
        ("EUR import share (pp)", [m for m in EUR_METRICS if m[0] in SHARE_METRICS]),
        ("non-EUR (Mt)", NONEUR_METRICS),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw={"width_ratios": [4, 1.3, 4]})
    n_bars = len(techs) * len(POLICIES)
    width = 0.8 / n_bars
    for ax, (group_title, metrics) in zip(axes, groups):
        x = np.arange(len(metrics))
        k = 0
        for tech in techs:
            for label in POLICIES:
                vals = [float(_series(d0, m, label, tech, "change").iloc[0]) for m, _ in metrics]
                pos = x - 0.4 + width * (k + 0.5)
                bars = ax.bar(pos, vals, width=width * 0.95, color=GOOD_COLORS[tech], hatch=POLICY_HATCH[label],
                              edgecolor="white", linewidth=0.5)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.1f}", ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=6.5)
                k += 1
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x, [textwrap.fill(name.replace("\n", " "), 16) for _, name in metrics], fontsize=8.5)
        ax.set_title(group_title, fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Change vs DOMESTIC_CO2PRICE")
    handles = [Patch(color=GOOD_COLORS[t], label=GOOD_NAMES[t]) for t in techs]
    handles += [Patch(facecolor="white", edgecolor="#444444", hatch=POLICY_HATCH[label], label=label) for label in POLICIES]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02))
    _title(fig, f"Resource shuffling, per-tech CBAM (w = {w0:.0%}): change vs DOMESTIC_CO2PRICE", subtitle)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return fig


def plot_shuffling_lines(df, techs, subtitle) -> plt.Figure:
    """One panel per metric (EUR row, non-EUR row): change vs DOMESTIC against w, a colour
    per good, solid = CBAM, dashed = CBAM + export rebate."""
    rows = [("EUR", EUR_METRICS), ("non-EUR", NONEUR_METRICS)]
    ncols = max(len(m) for _, m in rows)
    fig, axes = plt.subplots(2, ncols, figsize=(4.1 * ncols, 8.2), squeeze=False)
    for r, (_, metrics) in enumerate(rows):
        for c in range(ncols):
            ax = axes[r][c]
            if c >= len(metrics):
                ax.axis("off")
                continue
            metric, name = metrics[c]
            for tech in techs:
                for label in POLICIES:
                    s = _series(df, metric, label, tech, "change")
                    ax.plot(s.index, s.values, color=GOOD_COLORS[tech], linewidth=1.8, markersize=3.5, **POLICY_STYLE[label])
            ax.axhline(0, color="black", linewidth=0.7)
            ax.set_title(name, fontsize=9.5)
            ax.set_ylabel("pp vs DOMESTIC" if metric in SHARE_METRICS else "Mt vs DOMESTIC", fontsize=8.5)
            _w_axis(ax)
            if r == 1 or c >= len(rows[1][1]):
                ax.set_xlabel(f"{AVG['Adj']} CBAM share w", fontsize=8.5)
    handles = [plt.Line2D([], [], color=GOOD_COLORS[t], linewidth=2, label=GOOD_NAMES[t]) for t in techs]
    handles += [plt.Line2D([], [], color="#444444", label=label, **POLICY_STYLE[label]) for label in POLICIES]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.01))
    _title(fig, "Resource shuffling: change vs DOMESTIC_CO2PRICE across CBAM blends (EUR top, non-EUR bottom)", subtitle)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def plot_shuffling_factor(df, subtitle) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    for tech, name in SHUFFLING_LABELS.items():
        for label in POLICIES:
            s = _series(df, "shuffling_factor", label, tech)
            ax.plot(s.index, s.values, color=GOOD_COLORS[tech], linewidth=2, label=f"{name}, {label}", **POLICY_STYLE[label])
    ax.set_ylabel("Shuffling factor  Σ|Δ domestic side| / Σ|Δ exports to EUR|")
    ax.set_xlabel(W_LABEL)
    _w_axis(ax)
    ax.legend(frameon=False, fontsize=9)
    _title(fig, "(Grey/green) shuffling factor, DOMESTIC_CO2PRICE -> CBAM(w)", subtitle)
    fig.tight_layout()
    return fig


GRID_SCENARIO = "CBAM + export rebate"   # the only scenario the rebate weight acts on


GRID_AXES = {
    # x column -> (x-axis label, line column, legend label, legend title)
    "w": ("CBAM import-average share w", "w_r", "rebate w_r = {:.0%}", "Export rebate"),
    "w_r": ("Export-rebate import-average share w_r", "w", "CBAM w = {:.0%}", "CBAM"),
}


def plot_grid_family(df, metric_specs, title, ylabel, subtitle, x="w") -> plt.Figure:
    """Grid mode: one panel per (metric, tech, panel title), for the CBAM + export rebate
    scenario. x="w": x = CBAM weight, one line per rebate weight; x="w_r": the transpose."""
    xlabel, line_col, line_label, legend_title = GRID_AXES[x]
    d = df[df["scenario"] == GRID_SCENARIO]
    line_values = sorted(d[line_col].unique())
    cmap = plt.get_cmap("viridis")
    colors = {v: cmap(k / max(len(line_values) - 1, 1)) for k, v in enumerate(line_values)}
    fig, axes = plt.subplots(1, len(metric_specs), figsize=(5.4 * len(metric_specs), 4.8), squeeze=False)
    for ax, (metric, tech, panel_title) in zip(axes[0], metric_specs):
        for v in line_values:
            s = d[(d["metric"] == metric) & (d["tech"] == tech) & (d[line_col] == v)].set_index(x)["value"].sort_index()
            ax.plot(s.index, s.values, color=colors[v], marker="o", markersize=4, linewidth=1.8,
                    label=line_label.format(v))
        ax.set_title(panel_title, fontsize=10)
        _mark_constant(ax)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        _w_axis(ax)
    axes[0][-1].legend(frameon=False, fontsize=8, title=legend_title, title_fontsize=8,
                       loc="center left", bbox_to_anchor=(1.02, 0.5))
    _title(fig, title, subtitle)
    fig.tight_layout()
    return fig


def plot_grid_overlay(df, metric_specs, title, ylabel, subtitle) -> plt.Figure:
    """Both grid orientations in one panel per metric, x = weight 0-100%: solid lines x = CBAM
    weight w (one per rebate weight w_r), dashed lines x = rebate weight w_r (one per CBAM
    weight w). Colour = the weight held fixed along the line (same colour scale for both)."""
    d = df[df["scenario"] == GRID_SCENARIO]
    fixed_values = sorted(set(d["w"]) | set(d["w_r"]))
    cmap = plt.get_cmap("viridis")
    colors = {v: cmap(k / max(len(fixed_values) - 1, 1)) for k, v in enumerate(fixed_values)}
    styles = {"w": dict(linestyle="-", marker="o"), "w_r": dict(linestyle="--", marker="s")}
    n = len(metric_specs)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n + (2.5 if n == 1 else 0), 5.0), squeeze=False)
    for ax, (metric, tech, panel_title) in zip(axes[0], metric_specs):
        sel = d[(d["metric"] == metric) & (d["tech"] == tech)]
        for x, fixed in (("w", "w_r"), ("w_r", "w")):
            for v in sorted(sel[fixed].unique()):
                s = sel[sel[fixed] == v].set_index(x)["value"].sort_index()
                ax.plot(s.index, s.values, color=colors[v], linewidth=1.6, markersize=3.5, alpha=0.9, **styles[x])
        ax.set_title(panel_title, fontsize=10)
        _mark_constant(ax)
        ax.set_ylabel(ylabel)
        _w_axis(ax)
    fig.supxlabel(f"{AVG['Adj']} share of the varied weight (0% = per technology, 100% = {AVG['noun']})", fontsize=10)
    handles = [plt.Line2D([], [], color="#444444", label="x = CBAM weight w (line per rebate w_r)", **styles["w"]),
               plt.Line2D([], [], color="#444444", label="x = rebate weight w_r (line per CBAM w)", **styles["w_r"])]
    handles += [Patch(color=colors[v], label=f"fixed weight = {v:.0%}") for v in fixed_values]
    axes[0][-1].legend(handles=handles, frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5),
                       title="Colour = weight held fixed", title_fontsize=8)
    _title(fig, title, subtitle)
    fig.tight_layout()
    return fig


# Heatmap metrics: (file name, metric, tech, title, unit, higher_is_better). "Better" only
# orients the diverging colour scale of the change panel (blue = better, red = worse).
HEATMAP_SPECS = [
    ("co2", "co2", "", "Global CO2 emissions", "MtCO2", False),
    ("green_imports_eur", "green_imp_eur", "", "Green steel imports to EUR", "Mt", True),
    ("green_prod_global", "green_prod_global", "", "Green steel production, global", "Mt", True),
    ("green_prod_eur", "green_prod_eur", "", "Green steel production, EUR", "Mt", True),
    ("green_prod_noneur", "green_prod_noneur", "", "Green steel production, non-EUR", "Mt", True),
    ("total_prod_global", "total_prod_global", "", "Total steel production, global", "Mt", None),
    ("total_prod_eur", "total_prod_eur", "", "Total steel production, EUR", "Mt", None),
    ("total_prod_noneur", "total_prod_noneur", "", "Total steel production, non-EUR", "Mt", None),
    ("shuffling_green", "shuffling_factor", "RES", "Green shuffling factor", "-", False),
    ("shuffling_grey", "shuffling_factor", "fossil", "Grey shuffling factor", "-", False),
]


def _grid_matrix(df, metric, tech) -> pd.DataFrame:
    """CBAM + rebate values as a matrix: rows = rebate weight w_r, columns = CBAM weight w."""
    d = df[(df["scenario"] == GRID_SCENARIO) & (df["metric"] == metric) & (df["tech"] == tech)]
    return d.pivot_table(index="w_r", columns="w", values="value").sort_index().sort_index(axis=1)


def _fmt(v: float, signed: bool = False) -> str:
    if not np.isfinite(v):
        return "n/a"
    a = abs(v)
    spec = ".0f" if a >= 1000 else ".1f" if a >= 10 else ".2f"
    return format(v, ("+" if signed else "") + spec)


def _draw_heatmap(fig, ax, M: pd.DataFrame, title: str, cbar_label: str, cmap, norm, signed: bool,
                  adj: str | None = None) -> None:
    """One annotated heatmap of M (rows w_r, columns w) with contours and reference marks;
    adj names the average on the axis labels (default: the current --blend-basis)."""
    adj = adj or AVG["adj"]
    import matplotlib.colors as mcolors

    xs, ys, Z = M.columns.to_numpy(float), M.index.to_numpy(float), M.to_numpy(float)
    dx = (xs[1] - xs[0]) if len(xs) > 1 else 0.2
    dy = (ys[1] - ys[0]) if len(ys) > 1 else 0.2
    im = ax.imshow(Z, origin="lower", cmap=cmap, norm=norm, aspect="auto",
                   extent=[xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2])
    finite = Z[np.isfinite(Z)]
    if finite.size and np.ptp(finite) > 0 and len(xs) > 2 and len(ys) > 2:
        ax.contour(xs, ys, Z, levels=6, colors="black", linewidths=0.6, alpha=0.5,
                   norm=norm if isinstance(norm, mcolors.LogNorm) else None)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            v = Z[r, c]
            rgba = im.cmap(im.norm(v)) if np.isfinite(v) else (1, 1, 1, 1)
            light = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] > 0.55
            ax.text(x, y, _fmt(v, signed), ha="center", va="center", fontsize=7,
                    color="#111111" if light else "white")
    lo, hi = min(xs[0], ys[0]), max(xs[-1], ys[-1])
    ax.plot([lo, hi], [lo, hi], color="white", linestyle=":", linewidth=1.2)
    from matplotlib.patches import Rectangle

    for (x, y), style in (((xs[0], ys[0]), "-"), ((xs[-1], ys[-1]), "--")):
        ax.add_patch(Rectangle((x - dx / 2, y - dy / 2), dx, dy, fill=False, edgecolor="black",
                               linewidth=2.2, linestyle=style))
    ax.set_xticks(xs, [f"{v:.0%}" for v in xs])
    ax.set_yticks(ys, [f"{v:.0%}" for v in ys])
    ax.set_xlabel(f"CBAM {adj} share w")
    ax.set_ylabel(f"Export-rebate {adj} share w_r")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.9)


def _heatmap_norms(Z: np.ndarray, D: np.ndarray, higher_is_better: bool):
    """(level cmap, level norm, change cmap, change norm): log scales for heavy-tailed metrics
    (max/median > 20, e.g. the green shuffling factor near w = 1), linear otherwise."""
    import matplotlib.colors as mcolors

    z = Z[np.isfinite(Z)]
    heavy = z.size and np.nanmin(z) > 0 and np.nanmax(z) / max(np.nanmedian(z), 1e-12) > 20
    level_norm = mcolors.LogNorm(vmin=z.min(), vmax=z.max()) if heavy else mcolors.Normalize(vmin=z.min(), vmax=z.max())
    lim = float(np.nanmax(np.abs(D))) or 1.0
    change_norm = (mcolors.SymLogNorm(linthresh=max(lim / 100, 1e-3), vmin=-lim, vmax=lim) if heavy
                   else mcolors.TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim))
    # higher_is_better None: no better/worse reading (e.g. total production) -> neutral BrBG.
    change_cmap = "BrBG" if higher_is_better is None else ("RdBu" if higher_is_better else "RdBu_r")
    return "viridis", level_norm, change_cmap, change_norm


HEATMAP_NOTE = ("Solid frame = per-tech CBAM and rebate (w = w_r = 0), dashed frame = pure import average "
                "(w = w_r = 100%), dotted line = equal weights (the 1-D sweep). Change panels: vs the per-tech "
                "corner; blue = better, red = worse (total production: teal = more, brown = less).")


def heatmap_figures(df, tag, subtitle) -> dict:
    """Per metric: levels and change vs the per-tech corner (0, 0) side by side; plus an
    overview page with every metric's change panel."""
    sub = f"{GRID_SCENARIO} scenario; {subtitle}"
    figures = {}
    overview = []
    for name, metric, tech, title, unit, better in HEATMAP_SPECS:
        M = _grid_matrix(df, metric, tech)
        if M.empty:
            continue
        if _is_constant(M.to_numpy()):
            print(f"  {title}: constant over the grid ({np.nanmean(M.to_numpy()):,.1f}) -- no heatmap.")
            continue
        D = M - M.iloc[0, 0]
        cmap_l, norm_l, cmap_d, norm_d = _heatmap_norms(M.to_numpy(float), D.to_numpy(float), better)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
        _draw_heatmap(fig, axes[0], M, f"{title} (level)", unit, cmap_l, norm_l, signed=False)
        _draw_heatmap(fig, axes[1], D, f"{title}: change vs per-tech CBAM and rebate", f"Δ {unit}",
                      cmap_d, norm_d, signed=True)
        _title(fig, f"{title}: CBAM weight x export-rebate weight", sub)
        fig.text(0.5, 0.005, HEATMAP_NOTE, ha="center", fontsize=8)
        fig.tight_layout(rect=[0, 0.03, 1, 1])
        figures[f"cbam_mix_heatmap_{name}_{tag}.png"] = fig
        overview.append((D, title, unit, cmap_d, norm_d))

    if overview:
        ncols = 4
        nrows = int(np.ceil(len(overview) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows), squeeze=False)
        for ax, (D, title, unit, cmap_d, norm_d) in zip(axes.flat, overview):
            _draw_heatmap(fig, ax, D, title, f"Δ {unit}", cmap_d, norm_d, signed=True)
        for ax in list(axes.flat)[len(overview):]:
            ax.axis("off")
        _title(fig, "Change vs per-tech CBAM and rebate: CBAM weight x export-rebate weight", sub)
        fig.text(0.5, 0.005, HEATMAP_NOTE, ha="center", fontsize=9)
        fig.tight_layout(rect=[0, 0.02, 1, 1])
        figures[f"cbam_mix_heatmap_overview_change_{tag}.png"] = fig
    return figures


BLEND_COMPARE_NOTE = ("Left/middle: CBAM + rebate levels with the import average and the production average "
                      "(shared colour scale). Right: production average - import average; blue = production "
                      "average better, red = worse (total production: teal = more, brown = less). Solid frame "
                      "(w = w_r = 0) is the same per-tech run in both, so its difference is 0.")


def blend_compare_figures(df_imp, df_prod, tag, subtitle) -> dict:
    """Per heatmap metric: import-average levels, production-average levels (one colour scale)
    and their difference (production - import), side by side in one figure."""
    sub = f"{GRID_SCENARIO} scenario; {subtitle}"
    imp, prod = BLEND_WORDS["import_mix"], BLEND_WORDS["production_mix"]
    figures = {}
    for name, metric, tech, title, unit, better in HEATMAP_SPECS:
        M_i, M_p = _grid_matrix(df_imp, metric, tech), _grid_matrix(df_prod, metric, tech)
        if M_i.empty or M_p.empty:
            print(f"  {title}: missing in one blend basis -- no comparison.")
            continue
        M_p = M_p.reindex(index=M_i.index, columns=M_i.columns)
        D = M_p - M_i
        both = np.concatenate([M_i.to_numpy(float).ravel(), M_p.to_numpy(float).ravel()])
        if _is_constant(both):
            print(f"  {title}: constant over both grids ({np.nanmean(both):,.1f}) -- no comparison.")
            continue
        cmap_l, norm_l, cmap_d, norm_d = _heatmap_norms(both, D.to_numpy(float), better)
        fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))
        _draw_heatmap(fig, axes[0], M_i, f"{imp['Adj']} (level)", unit, cmap_l, norm_l, signed=False,
                      adj=imp["adj"])
        _draw_heatmap(fig, axes[1], M_p, f"{prod['Adj']} (level)", unit, cmap_l, norm_l, signed=False,
                      adj=prod["adj"])
        _draw_heatmap(fig, axes[2], D, "Production average - import average", f"Δ {unit}", cmap_d, norm_d,
                      signed=True, adj="average")
        _title(fig, f"{title}: import vs production average, CBAM weight x export-rebate weight", sub)
        fig.text(0.5, 0.005, BLEND_COMPARE_NOTE, ha="center", fontsize=8)
        fig.tight_layout(rect=[0, 0.03, 1, 1])
        figures[f"cbam_mix_heatmap_blendcmp_{name}_{tag}.png"] = fig
    return figures


def grid_figures(df, tag, subtitle) -> dict:
    """Both orientations: x = CBAM weight (cbam_mix_grid_*) and x = rebate weight
    (cbam_mix_grid_byrebate_*)."""
    sub = f"{GRID_SCENARIO} scenario; {subtitle}"
    specs = [
        ("co2", [("co2", "", "Global CO2 emissions")], "Global CO2 emissions", "MtCO2"),
        ("green_imports_eur", [("green_imp_eur", "", "Green steel imports to EUR")], "Green steel imports to EUR", "Mt"),
        ("green_production", [("green_prod_global", "", "Global"), ("green_prod_eur", "", "EUR"),
                              ("green_prod_noneur", "", "non-EUR")], "Green steel production", "Mt"),
        ("total_production", [("total_prod_global", "", "Global"), ("total_prod_eur", "", "EUR"),
                              ("total_prod_noneur", "", "non-EUR")], "Total steel production", "Mt"),
        ("shuffling_factor", [("shuffling_factor", "RES", "green"), ("shuffling_factor", "fossil", "grey")],
         "(Grey/green) shuffling factor, DOMESTIC -> CBAM + rebate", "Σ|Δ domestic side| / Σ|Δ exports to EUR|"),
    ]
    figures = {}
    for x, prefix, suffix in (("w", "cbam_mix_grid", "CBAM weight x rebate weight"),
                              ("w_r", "cbam_mix_grid_byrebate", "rebate weight x CBAM weight")):
        for name, metric_specs, title, ylabel in specs:
            figures[f"{prefix}_{name}_{tag}.png"] = plot_grid_family(
                df, metric_specs, f"{title}: {suffix}", ylabel, sub, x=x)
    for name, metric_specs, title, ylabel in specs:
        figures[f"cbam_mix_grid_overlay_{name}_{tag}.png"] = plot_grid_overlay(
            df, metric_specs, f"{title}: CBAM weight and rebate weight", ylabel, sub)
    figures.update(heatmap_figures(df, tag, subtitle))
    return figures


def _save(fig, path: Path) -> None:
    """Save and close; a file locked by a viewer (Windows) is skipped with a warning."""
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved {path}")
    except OSError as exc:
        print(f"[WARN] could not write {path.name} ({exc.strerror}) -- is it open in a viewer? skipped.")
    plt.close(fig)


def _set_blend(basis: str) -> None:
    """Point every label at the average the weights blend with (import or production)."""
    global AVG, W_LABEL, HEATMAP_NOTE
    AVG = BLEND_WORDS[basis]
    W_LABEL = f"Share of {AVG['adj']} CBAM w (0% = per technology, 100% = {AVG['noun']})"
    GRID_AXES["w"] = (f"CBAM {AVG['adj']} share w",) + GRID_AXES["w"][1:]
    GRID_AXES["w_r"] = (f"Export-rebate {AVG['adj']} share w_r",) + GRID_AXES["w_r"][1:]
    HEATMAP_NOTE = HEATMAP_NOTE.replace("pure import average", f"pure {AVG['noun']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--output-dir", default=None,
                        help="Output folder (default: <bundle>/cbam_mix_sweep/ next to the cache/ folder).")
    parser.add_argument("--compare-blend-bases", action="store_true",
                        help="Grid mode only: load the import_mix and the production_mix sweep and write one "
                             "heatmap PNG per metric with both levels and their difference "
                             "(cbam_mix_heatmap_blendcmp_*); --blend-basis is ignored.")
    args = parser.parse_args()

    if args.compare_blend_bases:
        if args.rebate_weights is None:
            raise SystemExit("--compare-blend-bases needs the grid (--rebate-weights).")
        dfs, meta = {}, {}
        for basis in ("import_mix", "production_mix"):
            dfs[basis], _, meta = load_sweep(argparse.Namespace(**{**vars(args), "blend_basis": basis}))
        tag = f"{args.year}{ms.calib_price_key_tag(args.calib_price_basis, args.price_wedge_path)}"
        out_dir = Path(args.output_dir) if args.output_dir else (
            ms.model_output_root(ms.MODEL_VARIANT_DEFAULT) / "future" / BUNDLES[args.run_model] / "cbam_mix_sweep")
        out_dir.mkdir(parents=True, exist_ok=True)
        subtitle = (f"CBAM and export rebate: (1 - w) / (1 - w_r) by technology + w / w_r average; "
                    f"{args.year}, {meta.get('run_model', args.run_model)}, calib {args.calib_year}, "
                    f"price basis {args.calib_price_basis}, CO2 {args.co2price_bound}")
        for name, fig in blend_compare_figures(dfs["import_mix"], dfs["production_mix"], tag, subtitle).items():
            _save(fig, out_dir / name)
        return

    _set_blend(args.blend_basis)
    df, techs, meta = load_sweep(args)
    tag = f"{args.year}{AVG['tag']}{ms.calib_price_key_tag(args.calib_price_basis, args.price_wedge_path)}"
    out_dir = Path(args.output_dir) if args.output_dir else (
        ms.model_output_root(ms.MODEL_VARIANT_DEFAULT) / "future" / BUNDLES[args.run_model] / "cbam_mix_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_info = (f"{args.year}, {meta.get('run_model', args.run_model)}, calib {args.calib_year}, "
                f"price basis {args.calib_price_basis}, CO2 {args.co2price_bound}")

    if args.rebate_weights is not None:
        subtitle = (f"CBAM: (1 - w) by technology + w {AVG['desc']}; export rebate "
                    f"likewise with its own weight w_r; {run_info}")
        figures = grid_figures(df, tag, subtitle)
        for name, fig in figures.items():
            _save(fig, out_dir / name)
        csv = out_dir / f"cbam_mix_grid_metrics_{tag}.csv"
        df.to_csv(csv, index=False)
        print(f"Saved {csv}")
        return

    subtitle = f"CBAM on CO2 intensity: (1 - w) by technology + w {AVG['desc']}; {run_info}"
    figures = {
        f"cbam_mix_co2_{tag}.png": plot_levels(df, [("co2", "Global CO2 emissions")], "Global CO2 emissions", "MtCO2", subtitle),
        f"cbam_mix_green_imports_eur_{tag}.png": plot_levels(
            df, [("green_imp_eur", "Green steel imports to EUR")], "Green steel imports to EUR", "Mt", subtitle),
        f"cbam_mix_green_production_{tag}.png": plot_levels(
            df, [("green_prod_global", "Global"), ("green_prod_eur", "EUR"), ("green_prod_noneur", "non-EUR")],
            "Green steel production", "Mt", subtitle),
        f"cbam_mix_total_production_{tag}.png": plot_levels(
            df, [("total_prod_global", "Global"), ("total_prod_eur", "EUR"), ("total_prod_noneur", "non-EUR")],
            "Total steel production", "Mt", subtitle),
        f"cbam_mix_shuffling_bars_w0_{tag}.png": plot_shuffling_bars(df, techs, subtitle),
        f"cbam_mix_shuffling_lines_{tag}.png": plot_shuffling_lines(df, techs, subtitle),
        f"cbam_mix_shuffling_factor_{tag}.png": plot_shuffling_factor(df, subtitle),
    }
    for name, fig in figures.items():
        _save(fig, out_dir / name)
    csv = out_dir / f"cbam_mix_metrics_{tag}.csv"
    df.to_csv(csv, index=False)
    print(f"Saved {csv}")


if __name__ == "__main__":
    main()
