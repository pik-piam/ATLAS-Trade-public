"""
plot_production_destinations.py — Where does a region's steel production go?
=============================================================================

What this script does:
  For one region and scenario of a future cache, one horizontal 100% bar per row --
  total production, then each technology (green, grey[, scrap]) -- split into the
  share sold to the region's own buyers, exported to non-EUR regions, and exported to
  EUR (right end of the bar). Production in Mt is printed right of each bar.

  Diagnostic for the CBAM cross-price results (run/plot_cross_price_effects.py): a
  variety's exposure to EUR (right segment) against its home market (left segment)
  decides whether CBAM's pull into EUR or the cheaper own grey steel at home dominates.

  Flows: domestic = qd_e[tech, region]; exports = q_ij_e[tech, region, j], j != region.
  Production = domestic + exports (per-tech market clearing).

How to run:
  python run/plot_production_destinations.py --region CHA OAS
  python run/plot_production_destinations.py --region CHA --run-model green-grey-scrap --scenario CBAM

Outputs:
  <bundle folder>/market_equilibrium/
    <region>_<run-model>_production_destinations_<scenario>_<year>.pdf/.png/.csv
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

import plot_market_equilibrium as pme  # noqa: E402  (sibling script in run/)
from plot_market_equilibrium import INK, STYLE, scenario_name  # noqa: E402

FOCUS = "EUR"
TECH_ROWS = ["RES", "fossil", "scrap"]
SEGMENTS = ["domestic", "exports_other", "exports_eur"]
SEGMENT_FILL = {"domestic": "0.85", "exports_other": "0.6", "exports_eur": "0.15"}
SEGMENT_TEXT = {"domestic": INK, "exports_other": INK, "exports_eur": "white"}
MIN_INSIDE_PCT = 7.0  # narrower segments get their percentage above the bar
GAP = 0.4             # percentage points of white gap between segments
BAR_HEIGHT = 0.55


def destinations(sdfs: dict, region: str, year: int) -> pd.DataFrame:
    """Rows: Total + each tech; columns: Mt to each segment and production."""
    qd = sdfs["qd_e"]
    qd = qd[(qd["year"] == year) & (qd["region"] == region)].set_index("e")["q_dom_e_Mt"]
    q = sdfs["q_ij_e"]
    q = q[(q["year"] == year) & (q["i"] == region) & (q["j"] != region)]
    eur = q[q["j"] == FOCUS].groupby("e")["quantity_e_Mt"].sum()
    other = q[q["j"] != FOCUS].groupby("e")["quantity_e_Mt"].sum()
    techs = [t for t in TECH_ROWS if t in qd.index]
    rows = {t: {"domestic": qd[t], "exports_other": other.get(t, 0.0), "exports_eur": eur.get(t, 0.0)}
            for t in techs}
    out = pd.DataFrame.from_dict(rows, orient="index")[SEGMENTS]
    out.loc["Total"] = out.sum()
    out = out.loc[["Total"] + techs]
    out["production_Mt"] = out[SEGMENTS].sum(axis=1)
    return out


def plot_destinations(table: pd.DataFrame, region: str, names: dict, title: str):
    labels = {"Total": "Total", **{t: names[t] for t in table.index if t != "Total"}}
    fig, ax = plt.subplots(figsize=(6.6, 0.55 * len(table) + 1.3))
    y = np.arange(len(table))[::-1]
    for yy, (row, vals) in zip(y, table.iterrows()):
        left = 0.0
        prod = vals["production_Mt"]
        for seg in SEGMENTS:
            pct = 100.0 * vals[seg] / prod
            width = max(pct - GAP, 0.0) if seg != SEGMENTS[-1] else pct
            ax.barh(yy, width, left=left, height=BAR_HEIGHT, color=SEGMENT_FILL[seg], lw=0)
            if pct >= MIN_INSIDE_PCT:
                ax.text(left + width / 2, yy, f"{pct:.0f}%", ha="center", va="center", fontsize=7.5,
                        color=SEGMENT_TEXT[seg])
            elif pct > 0.05:
                ax.annotate(f"{pct:.1f}%", (left + width / 2, yy + BAR_HEIGHT / 2), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7)
            left += pct
        ax.annotate(f"{prod:,.1f} Mt", (100.0, yy), xytext=(5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8)
    ax.set_yticks(y, [labels[r] for r in table.index])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.75)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"Share of {region} production (%)")
    ax.set_title(title, loc="left")
    handles = [
        Patch(color=SEGMENT_FILL["domestic"], label=f"{region} buyers"),
        Patch(color=SEGMENT_FILL["exports_other"], label="Exports to non-EUR regions"),
        Patch(color=SEGMENT_FILL["exports_eur"], label="Exports to EUR"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", nargs="+", default=["CHA", "OAS"])
    parser.add_argument("--scenario", nargs="+", default=["DOMESTIC_CO2PRICE", "CBAM"],
                        help="Scenario key(s) or unique suffix(es); one figure each.")
    parser.add_argument("--run-model", choices=sorted(pme.RUN_MODELS), default="green-grey")
    parser.add_argument("--year", type=int, default=2035)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--format", nargs="+", default=["pdf", "png"])
    args = parser.parse_args()

    cache_path = Path(args.cache) if args.cache else pme.find_cache(args.run_model, args.year)
    if cache_path is None:
        raise SystemExit(f"No default {args.run_model} cache for {args.year} found; pass --cache.")
    with open(pme._long_path(cache_path), "rb") as fh:
        fut = pickle.load(fh)
    run_model = (fut.get("meta") or {}).get("run_model", args.run_model)
    sdfs_all = fut["scenarios_dfs"]
    names = pme.TECH_NAMES[run_model]
    out_dir = Path(args.output_dir) if args.output_dir else cache_path.parent.parent / "market_equilibrium"
    os.makedirs(pme._long_path(out_dir), exist_ok=True)
    print(f"Cache: {cache_path.name}")

    plt.rcParams.update(STYLE)
    for scen_arg in args.scenario:
        key = pme.resolve_scenario(sdfs_all.keys(), scen_arg)
        tag = key.split("_", 1)[1] if "_" in key else key
        for region in args.region:
            table = destinations(sdfs_all[key], region, args.year)
            print(f"\n{region}, {key} (Mt)\n" + table.round(2).to_string())
            fig = plot_destinations(table, region, names, f"{region}: production by buyer, {scenario_name(key)}")
            stem = f"{region}_{run_model}_production_destinations_{tag}_{args.year}"
            for ext in args.format:
                fig.savefig(pme._long_path(out_dir / f"{stem}.{ext}"), dpi=300)
            plt.close(fig)
            table.to_csv(pme._long_path(out_dir / f"{stem}.csv"))
            print(f"  saved {stem}")
    print(f"\nOutput folder: {out_dir}")


if __name__ == "__main__":
    main()
