"""
plot_climate_club_co2_saved.py -- world steel CO2 saved against EUR's CO2 price, per policy
==========================================================================================

One line chart for the CO2-price club games of plot_climate_club_membership_grid.py
--compare co2price (REMIND, 2035, GG + HBI market sigma_imp = 10, quantity-incl.-HBI game):

    x   EUR's CO2 price in 2035 (EUR/tCO2): fixed prices 10-80 and the EU ETS bounds
    y   world steel CO2 saved against the run without any carbon price (the baseline):
        in MtCO2/yr, and in % of the baseline's emissions (the *_pct figure)
    solid line    the club the game ends with (EUR + members pay the price)
    dashed line   EUR pricing alone, with the same policy levers (the game's starting state)

One color per policy setup. Emissions are the solver's own co2_emissions (fossil and scrap
steel x emission factor; green steel and HBI count 0), summed over all regions. The
reference is the EUR-only state of the bound-P0 co2_only run: no carbon price anywhere, so
CBAM and the export rebate are zero too.

Outputs (in climate_club/comparison_figures/):
    co2_saved_by_price.png, co2_saved_by_price.pdf           MtCO2/yr
    co2_saved_by_price_pct.png, co2_saved_by_price_pct.pdf   % of the baseline
    co2_saved_by_price.csv   one row per policy and price

--model ggs: the same for green-grey-scrap (global scrap cap) + HBI, sigma_imp = 10
(co2_saved_by_price_ggs.*; reference = that model's own bound-P0 run).

How to run
    python run/plot_climate_club_co2_saved.py
    python run/plot_climate_club_co2_saved.py --model ggs
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "run"))

from config import model_settings as ms
import plot_climate_club_membership_grid as grid

# Categorical slots 1-4 of the dataviz reference palette (light mode), in policy order.
POLICY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT, MUTED, GRID = "#222222", "#666666", "#e6e6e6"


def collect(club_dir: Path, region_set: str = "REMIND", model: str = "gg") -> pd.DataFrame:
    """One row per (policy, price point) with the CO2 saved by the final club and by EUR alone,
    in MtCO2/yr and in % of the no-carbon-price baseline."""
    tag, indicator, _ = grid.CO2PRICE_PAYOFFS[0]
    setups = grid.co2price_setups(region_set, model)
    games = {(pol[0], tag, s.label): grid.load_game(club_dir, s, pol, tag, indicator, region_set)
             for pol in grid.POLICIES for s in setups}
    table = grid.load_emissions_table(club_dir)
    baseline = grid.reference_emissions(club_dir, games, table)
    saved = grid.co2_saved(club_dir, games, region_set, table)
    if not saved:
        raise SystemExit("No finished no-carbon-price reference run (bound-P0, co2_only) yet.")
    rows = []
    for pol, _, _ in grid.POLICIES:
        for s in setups:
            game = games[(pol, tag, s.label)]
            club, alone = saved.get((pol, tag, s.label), (float("nan"), float("nan")))
            rows.append({
                "policy": pol, "point": s.bound, "price_eur_t": grid.co2price_value(s.bound),
                "co2_saved_club_Mt": club, "co2_saved_eur_alone_Mt": alone,
                "baseline_co2_Mt": baseline,
                "co2_saved_club_pct": 100 * club / baseline, "co2_saved_eur_alone_pct": 100 * alone / baseline,
                "final_members": "" if game is None else ",".join(sorted(game["final"] - {grid.ANCHOR})),
                "game_end": None if game is None else game["end"],
                "run_file": None if game is None else game["file"],
            })
    return pd.DataFrame(rows)


# Units of the y axis: (column suffix, axis label).
UNITS = {
    "Mt": ("Mt", "World steel CO$_2$ saved (Mt/yr)\nvs. no carbon price"),
    "pct": ("pct", "World steel CO$_2$ saved\n(% of emissions without a carbon price)"),
}


def draw(df: pd.DataFrame, model: str = "gg", unit: str = "Mt"):
    suffix, ylabel = UNITS[unit]
    club_col, alone_col = f"co2_saved_club_{suffix}", f"co2_saved_eur_alone_{suffix}"
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    fig.subplots_adjust(left=0.1, right=0.72, top=0.86, bottom=0.13)
    ends = []  # (x, y, label) of each club line's last point, for the direct labels
    for (pol, label, _), color in zip(grid.POLICIES, POLICY_COLORS):
        d = df[df["policy"] == pol].sort_values("price_eur_t")
        # Price 0 is the reference itself: nothing saved.
        x = [0.0] + d["price_eur_t"].tolist()
        for col, style in ((alone_col, "--"), (club_col, "-")):
            y = [0.0] + d[col].tolist()
            ax.plot(x, y, style, color=color, lw=2, marker="o" if style == "-" else None, ms=4.5,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3 if style == "-" else 2)
        last = d.dropna(subset=[club_col]).tail(1)
        if not last.empty:
            ends.append((last["price_eur_t"].iloc[0], last[club_col].iloc[0], label))
    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    # Direct labels at the line ends, pushed apart where lines end close together.
    if ends:
        lo, hi = ax.get_ylim()
        gap, dx = 0.05 * (hi - lo), 0.03 * ax.get_xlim()[1]
        y_prev = None
        for x, y, label in sorted(ends, key=lambda e: e[1], reverse=True):
            y_text = y if y_prev is None else min(y, y_prev - gap)
            ax.text(x + dx, y_text, label, va="center", fontsize=8, color=TEXT, clip_on=False)
            y_prev = y_text
    # Mark the EU ETS bounds on the price axis.
    bounds = df.drop_duplicates("point")
    bounds = bounds[~bounds["point"].str.startswith("P")]
    for _, r in bounds.iterrows():
        ax.axvline(r["price_eur_t"], color=GRID, lw=0.8, zorder=0)
        ax.text(r["price_eur_t"], 1.01, r["point"], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7, color=MUTED)
    ax.set_xlim(left=0)
    ax.set_xlabel("EUR's CO$_2$ price in 2035 (EUR/tCO$_2$)", fontsize=9, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
    if unit == "pct":
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=8)
    fig.text(0.1, 0.955, "CO$_2$ saved with final climate club at given carbon price, per policy", fontsize=12,
             fontweight="bold", color=TEXT)
    subtitle = (f"REMIND regions, 2035, PkBudg1000. {grid.CO2PRICE_MODELS[model][1]}, "
                "$\\sigma_{imp}$ = 10; club game on quantity incl. HBI.")
    fig.text(0.1, 0.915, subtitle, fontsize=8.5, color=MUTED)
    if unit == "pct":
        fig.text(0.1, 0.02, f"Baseline = world steel CO$_2$ without any carbon price: "
                 f"{df['baseline_co2_Mt'].iloc[0]:,.0f} MtCO$_2$/yr.", fontsize=7.5, color=MUTED)
    handles = [Line2D([], [], color=c, lw=2, label=lab) for (_, lab, _), c in zip(grid.POLICIES, POLICY_COLORS)]
    handles += [Line2D([], [], color=MUTED, lw=2, marker="o", ms=4.5, label="Climate club curves"),
                Line2D([], [], color=MUTED, lw=2, ls="--", label="EUR only carbon policy")]
    ax.legend(handles=handles, loc="upper left", fontsize=7.5, frameon=False)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300).")
    parser.add_argument("--model", choices=list(grid.CO2PRICE_MODELS), default="gg",
                        help="GG + HBI (gg, default) or green-grey-scrap with the global scrap cap + HBI (ggs).")
    args = parser.parse_args(argv)
    club_dir = ms.model_output_root(grid.MODEL_VARIANT) / "future" / "climate_club"
    out_dir = club_dir / "comparison_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "co2_saved_by_price" + ("_ggs" if args.model == "ggs" else "")
    df = collect(club_dir, model=args.model)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    for unit, unit_stem in (("Mt", stem), ("pct", f"{stem}_pct")):
        fig = draw(df, args.model, unit)
        fig.savefig(out_dir / f"{unit_stem}.png", dpi=args.dpi)
        fig.savefig(out_dir / f"{unit_stem}.pdf")
        plt.close(fig)
    print(f"{df['run_file'].notna().sum()} of {len(df)} games finished.")
    print(f"Wrote {out_dir / stem}.png/.pdf/.csv and {stem}_pct.png/.pdf")


if __name__ == "__main__":
    main()
