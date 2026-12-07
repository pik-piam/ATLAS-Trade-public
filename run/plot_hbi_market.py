"""Regional HBI vs integrated green steel split from an --hbi-market future-run cache.

Per region and year: green steel made from the region's own HBI, green steel made from
imported HBI (right of zero), and HBI exported (left of zero). Writes a PNG and the
underlying table as CSV.

With --base (the same run without --hbi-market) it also draws the comparison: world trade
by good, the change in green steel production by region next to net HBI exports, and how the
largest green steel consumers source it (own HBI / imported HBI / imported green steel).

Usage:
    python run/plot_hbi_market.py --cache <path to a *_hbi.pkl cache> [--scenario PkBudg1000]
        [--years 2035,2050] [--out <dir>] [--base <same run without HBI>.pkl] [--top-n 6]
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

# Reference categorical slots 1-3 (validated all-pairs, light surface).
C_OWN, C_IMP, C_EXP = "#2a78d6", "#eb6834", "#1baf7a"
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _open(path: Path):
    # \\?\ prefix: cache paths can exceed Windows' 260-character MAX_PATH.
    p = str(path.resolve())
    return open("\\\\?\\" + p if sys.platform == "win32" and not p.startswith("\\\\?\\") else p, "rb")


def hbi_split_table(scenario_dfs: dict) -> pd.DataFrame:
    """[year, region, green_own_Mt, green_imp_Mt, hbi_exports_Mt, own_hbi_share] from a
    scenario's result tables (needs the "hbi" table of an --hbi-market run)."""
    hbi = scenario_dfs.get("hbi")
    if hbi is None or len(hbi) == 0:
        raise ValueError("No 'hbi' table in this cache -- was it run with --hbi-market?")
    out = pd.DataFrame({
        "year": hbi["year"],
        "region": hbi["region"],
        # kappa = HBI per t green steel; own/imported HBI shares carry over to steel tonnes.
        "green_own_Mt": hbi["green_steel"] * hbi["own_hbi_share"].fillna(0.0) / 1e6,
        "green_imp_Mt": hbi["green_steel"] * (1 - hbi["own_hbi_share"].fillna(0.0)) / 1e6,
        "hbi_exports_Mt": hbi["hbi_exports"] / 1e6,
        "own_hbi_share": hbi["own_hbi_share"],
        "hbi_price": hbi["hbi_price"],
        "hbi_cost": hbi["hbi_cost"],
    })
    return out.reset_index(drop=True)


def plot_hbi_split(table: pd.DataFrame, title: str, path: Path) -> None:
    years = sorted(table["year"].unique())
    last = table[table["year"] == years[-1]].set_index("region")
    order = (last["green_own_Mt"] + last["green_imp_Mt"]).sort_values().index.tolist()
    n = len(order)

    fig, axes = plt.subplots(1, len(years), figsize=(4.6 * len(years) + 1.2, 0.32 * n + 1.8),
                             sharey=True, sharex=True, squeeze=False)
    for ax, yr in zip(axes[0], years):
        t = table[table["year"] == yr].set_index("region").reindex(order)
        y = range(n)
        kw = dict(height=0.62, edgecolor="white", linewidth=1.0)
        ax.barh(y, t["green_own_Mt"], color=C_OWN, label="Green steel from own HBI", **kw)
        ax.barh(y, t["green_imp_Mt"], left=t["green_own_Mt"], color=C_IMP, label="Green steel from imported HBI", **kw)
        ax.barh(y, -t["hbi_exports_Mt"], color=C_EXP, label="HBI exported", **kw)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.set_yticks(list(y), order, fontsize=8, color=TEXT)
        ax.set_title(str(yr), fontsize=10, color=TEXT, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="x", labelsize=8, colors=TEXT_2)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Mt  (HBI exports left of 0)", fontsize=8, color=TEXT_2)
        # Totals, labelled once per panel rather than per bar.
        g = t["green_own_Mt"].sum() + t["green_imp_Mt"].sum()
        traded = t["green_imp_Mt"].sum()
        ax.text(0.99, 0.02, f"green steel {g:,.0f} Mt\nfrom imported HBI {traded / g:.0%}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT_2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.005))
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left", y=1.03)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


C_BASE, C_HBI = "#b9b8b1", "#52514e"  # without / with HBI trade (lightness only, no hue)
TECH_LABEL = {"fossil": "Grey steel", "scrap": "Scrap-EAF steel", "RES": "Green steel"}


def comparison_tables(base: dict, hbi: dict, years) -> dict:
    """Tables behind the comparison figure (Mt), for every year:
    trade      [year, good, base_gross, hbi_gross, base_net, hbi_net]  world trade by good
    regions    [year, region, d_green, net_hbi_exports, green_base, green_hbi]
    sourcing   [year, region, case, own_hbi, imported_hbi, imported_green]  green steel used
    "Net" trade is the sum of positive net exports (two-way trade removed)."""
    trade, regions, sourcing = [], [], []
    for yr in years:
        def flows(F, e):
            q = F["q_ij_e"]
            return q[(q["year"] == yr) & (q["e"] == e) & (q["i"] != q["j"])]

        def net(q, col="quantity_e"):
            n = q.groupby("i")[col].sum().sub(q.groupby("j")[col].sum(), fill_value=0.0)
            return float(n.clip(lower=0).sum()) / 1e6

        techs = [t for t in ("fossil", "scrap", "RES") if t in set(hbi["qsc_e"]["e"])]
        for t in techs:
            qb, qh = flows(base, t), flows(hbi, t)
            trade.append([yr, TECH_LABEL[t], qb["quantity_e"].sum() / 1e6, qh["quantity_e"].sum() / 1e6,
                          net(qb), net(qh)])
        hq = hbi["qh_ij"][hbi["qh_ij"]["year"] == yr]
        trade.append([yr, "HBI", 0.0, hq["quantity"].sum() / 1e6, 0.0, net(hq, "quantity")])

        def green(F):
            q = F["qsc_e"]
            return q[(q["year"] == yr) & (q["e"] == "RES")].set_index("region")["production_e"] / 1e6

        h = hbi["hbi"][hbi["hbi"]["year"] == yr].set_index("region")
        gb, gh = green(base), green(hbi)
        for reg in gh.index:
            regions.append([yr, reg, gh[reg] - gb.get(reg, 0.0),
                            (h.at[reg, "hbi_exports"] - h.at[reg, "hbi_imports"]) / 1e6, gb.get(reg, 0.0), gh[reg]])

        def green_use(F):
            q = F["qd_e"]
            dom = q[(q["year"] == yr) & (q["e"] == "RES")].set_index("region")["q_dom_e"] / 1e6
            imp = flows(F, "RES").groupby("j")["quantity_e"].sum() / 1e6
            return dom, imp

        db, ib = green_use(base)
        dh, ih = green_use(hbi)
        own = h["own_hbi_share"].fillna(1.0)
        for reg in gh.index:
            sourcing.append([yr, reg, "without", db.get(reg, 0.0), 0.0, ib.get(reg, 0.0)])
            sourcing.append([yr, reg, "with", dh.get(reg, 0.0) * own[reg], dh.get(reg, 0.0) * (1 - own[reg]),
                             ih.get(reg, 0.0)])
    return {
        "trade": pd.DataFrame(trade, columns=["year", "good", "base_gross", "hbi_gross", "base_net", "hbi_net"]),
        "regions": pd.DataFrame(regions, columns=["year", "region", "d_green", "net_hbi_exports", "green_base", "green_hbi"]),
        "sourcing": pd.DataFrame(sourcing, columns=["year", "region", "case", "own_hbi", "imported_hbi", "imported_green"]),
    }


def _style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(labelsize=8, colors=TEXT_2, length=0)


def plot_comparison(tables: dict, years, title: str, path: Path, top_n: int = 6) -> None:
    """One row per year: (A) world trade by good, (B) change in green steel production by
    region with net HBI exports, (C) green steel used by the largest consumers, by source."""
    trade, regions, sourcing = tables["trade"], tables["regions"], tables["sourcing"]
    n_reg = regions["region"].nunique()
    row_h = max(3.6, 0.2 * n_reg + 1.2)
    fig, axes = plt.subplots(len(years), 3, figsize=(17, row_h * len(years)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.0, 1.1, 1.3]})
    for row, yr in zip(axes, years):
        ax_a, ax_b, ax_c = row

        # (A) World trade by good, without vs with HBI trade; net trade as a tick.
        t_all = trade[trade["year"] == yr]
        other = t_all[~t_all["good"].isin(["Green steel", "HBI"])]
        t = t_all[t_all["good"].isin(["Green steel", "HBI"])].reset_index(drop=True)
        x = range(len(t))
        w = 0.38
        ax_a.bar([i - w / 2 for i in x], t["base_gross"], w, color=C_BASE, edgecolor="white", label="Without HBI trade")
        ax_a.bar([i + w / 2 for i in x], t["hbi_gross"], w, color=C_HBI, edgecolor="white", label="With HBI trade")
        for i, r in t.iterrows():
            for dx, v in ((-w / 2, r["base_net"]), (w / 2, r["hbi_net"])):
                if v > 0:
                    ax_a.plot([i + dx - w * 0.42, i + dx + w * 0.42], [v, v], color=TEXT, linewidth=1.6)
            ax_a.text(i + w / 2, r["hbi_gross"], f"{r['hbi_gross']:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT_2)
            ax_a.text(i - w / 2, r["base_gross"], f"{r['base_gross']:.0f}" if r["base_gross"] > 0 else "",
                      ha="center", va="bottom", fontsize=7, color=TEXT_2)
        ax_a.plot([], [], color=TEXT, linewidth=1.6, label="Net trade (two-way trade removed)")
        ax_a.set_xticks(list(x), t["good"], fontsize=8)
        ax_a.set_ylabel("Mt traded", fontsize=8, color=TEXT_2)
        grey_note = ", ".join(f"{g} {r.hbi_gross - r.base_gross:+.1f} Mt" for g, r in
                              zip(other["good"], other.itertuples()))
        ax_a.set_title(f"{yr}   (A) World trade, green steel and HBI\n(not shown: {grey_note})",
                       fontsize=10, color=TEXT, loc="left", pad=30)
        _style(ax_a, "y")
        ax_a.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)

        # (B) Change in green steel production by region; net HBI exports as a marker.
        rg = regions[regions["year"] == yr].sort_values("d_green").reset_index(drop=True)
        y = range(len(rg))
        ax_b.barh(list(y), rg["d_green"], height=0.62, color=C_HBI, edgecolor="white",
                  label="Change in green steel production")
        ax_b.scatter(rg["net_hbi_exports"], list(y), s=22, facecolor="white", edgecolor=TEXT, linewidth=1.2,
                     zorder=3, label="Net HBI exports")
        ax_b.axvline(0, color=TEXT_2, linewidth=0.8)
        ax_b.set_yticks(list(y), rg["region"], fontsize=8)
        ax_b.set_xlabel("Mt", fontsize=8, color=TEXT_2)
        d = rg["d_green"].sum()
        ax_b.set_title(f"(B) Where green steel is made: change with HBI trade\n(world {d:+.1f} Mt)",
                       fontsize=10, color=TEXT, loc="left", pad=30)
        _style(ax_b, "x")
        ax_b.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)

        # (C) Green steel used by the largest consumers, by source.
        s = sourcing[sourcing["year"] == yr]
        tot = s[s["case"] == "with"].set_index("region")[["own_hbi", "imported_hbi", "imported_green"]].sum(axis=1)
        top = tot.sort_values(ascending=False).index[:top_n].tolist()
        labels, pos = [], []
        for k, reg in enumerate(top):
            for m, case in enumerate(("without", "with")):
                r = s[(s["region"] == reg) & (s["case"] == case)].iloc[0]
                p = k * 2.6 + m
                left = 0.0
                for col, c in (("own_hbi", C_OWN), ("imported_hbi", C_IMP), ("imported_green", C_EXP)):
                    ax_c.barh(p, r[col], left=left, height=0.8, color=c, edgecolor="white", linewidth=1.0)
                    left += r[col]
                pos.append(p)
                labels.append(f"{reg}  {'with' if case == 'with' else 'without'}")
        ax_c.set_yticks(pos, labels, fontsize=8)
        ax_c.invert_yaxis()
        handles = [Patch(color=c, label=lab) for lab, c in (
            ("Made at home from own HBI", C_OWN), ("Made at home from imported HBI", C_IMP),
            ("Imported green steel", C_EXP))]
        ax_c.set_xlabel("Mt green steel used", fontsize=8, color=TEXT_2)
        ax_c.set_title(f"(C) Green steel used by the {len(top)} largest consumers,\nwithout / with HBI trade",
                       fontsize=10, color=TEXT, loc="left", pad=30)
        _style(ax_c, "x")
        ax_c.legend(handles=handles, frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3)

    fig.tight_layout(h_pad=3.0)
    fig.suptitle(title, fontsize=12, color=TEXT, x=0.01, ha="left", y=1.02)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", required=True, help="Path to an --hbi-market future-run cache (.pkl)")
    ap.add_argument("--scenario", default=None, help="Scenario key (default: the first in the cache)")
    ap.add_argument("--years", default=None, help="Comma-separated years (default: all in the cache)")
    ap.add_argument("--out", default=None, help="Output directory (default: <cache dir>/../hbi_market)")
    ap.add_argument("--base", default=None,
                    help="The same run without --hbi-market (.pkl): also plot the comparison "
                         "(world trade by good, change in green steel production by region, "
                         "green steel sourcing of the largest consumers)")
    ap.add_argument("--top-n", type=int, default=6, help="Regions in the sourcing panel (default 6)")
    args = ap.parse_args()

    cache_path = Path(args.cache)
    with _open(cache_path) as fh:
        cache = pickle.load(fh)
    scenarios = cache["scenarios_dfs"]
    scen = args.scenario or next(iter(scenarios))
    table = hbi_split_table(scenarios[scen])
    if args.years:
        keep = [int(y) for y in args.years.split(",") if y.strip()]
        table = table[table["year"].isin(keep)]

    meta = cache.get("meta", {})
    region_set = meta.get("region_set", "")
    run_model = meta.get("run_model", "")
    out_dir = Path(args.out) if args.out else cache_path.resolve().parent.parent / "hbi_market"
    # Short names (MAX_PATH); a hash of the cache key keeps configurations apart.
    cache_key = meta.get("cache_key") or cache_path.stem
    tag = hashlib.md5(cache_key.encode()).hexdigest()[:6]
    stem = f"hbi_split_{run_model}_{region_set}_{scen}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.assign(cache_key=cache_key).to_csv(out_dir / f"{stem}.csv", index=False)
    plot_hbi_split(table, f"Green steel by HBI origin and HBI exports -- {run_model}, {region_set}, {scen}",
                   out_dir / f"{stem}.png")
    print(f"Wrote {out_dir / (stem + '.png')} and .csv (cache: {cache_key})")

    if args.base:
        with _open(Path(args.base)) as fh:
            base_scen = pickle.load(fh)["scenarios_dfs"][scen]
        years = sorted(table["year"].unique())
        cmp_tables = comparison_tables(base_scen, scenarios[scen], years)
        cstem = f"hbi_vs_base_{run_model}_{region_set}_{scen}_{tag}"
        for name, df in cmp_tables.items():
            df.to_csv(out_dir / f"{cstem}_{name}.csv", index=False)
        plot_comparison(cmp_tables, years,
                        f"Without vs with HBI trade -- {run_model}, {region_set}, {scen}",
                        out_dir / f"{cstem}.png", top_n=args.top_n)
        print(f"Wrote {out_dir / (cstem + '.png')} and its CSVs (base: {Path(args.base).name})")


if __name__ == "__main__":
    main()
