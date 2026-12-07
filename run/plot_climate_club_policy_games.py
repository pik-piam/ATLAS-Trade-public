"""
plot_climate_club_policy_games.py -- final carbon prices of the per-region policy games (prodh)
==============================================================================================

One figure, a panel per region set (REMIND, ATLAS), for the --game price and price_levers
runs with the quantity-incl.-HBI payoff (prodh), 2035, GG + HBI market (sigma 10, mix-weighted
price basis), EUR fixed at CBAM + export rebate:

    columns   one game each: the price game with EUR at MID, then the price_levers
              game with EUR at each starting price that was run (40, 80, HIGH 120, MID, MAX)
    rows      EUR (fixed) and all candidate regions, including those that never joined
    cells     the CO2 price of the region in the game's final state (color, ordinal
              blue ramp); every member ended on CBAM + rebate (other lever sets would be
              marked C or R); blank = never joined,
              "left" = joined and left again
    top bar   world steel CO2 saved in that final state against EUR pricing alone at MID with
              CBAM + rebate (the MID games' starting state), MtCO2/yr; the same reference for
              every column of a panel
    ↻         the game ended in a loop; shown is the loop state with the lowest world CO2

Outputs (in climate_club/comparison_figures/):
    policy_games_prodh.png, policy_games_prodh.pdf, policy_games_prodh.csv

How to run
    python run/plot_climate_club_policy_games.py
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from config import model_settings as ms  # noqa: E402

ANCHOR = "EUR"
SETUP = "hbi-sd10-si10_pb-mixw"
# (column label, folder, subfolder, game tag)
GAMES = {
    "REMIND": [
        ("Price game\nEUR MID", f"price_game_{SETUP}_bound-MID", "co2_cbam_rebate", "price"),
        ("Price+levers\nEUR 40", f"price_lever_game_{SETUP}_bound-P40", "eur_cbam_rebate", "price_levers"),
        ("Price+levers\nEUR 80", f"price_lever_game_{SETUP}_bound-P80", "eur_cbam_rebate", "price_levers"),
        ("Price+levers\nEUR HIGH 120", f"price_lever_game_{SETUP}_bound-HIGH", "eur_cbam_rebate", "price_levers"),
        ("Price+levers\nEUR MID 161", f"price_lever_game_{SETUP}_bound-MID", "eur_cbam_rebate", "price_levers"),
        ("Price+levers\nEUR MAX 220", f"price_lever_game_{SETUP}_bound-MAX", "eur_cbam_rebate", "price_levers"),
    ],
    "ATLAS": [
        ("Price game\nEUR MID", f"price_game_ATLAS_{SETUP}_bound-MID", "co2_cbam_rebate", "price"),
        ("Price+levers\nEUR MID 161", f"price_lever_game_ATLAS_{SETUP}_bound-MID", "eur_cbam_rebate", "price_levers"),
    ],
}

# Ordinal blue ramp of the dataviz reference palette (steps 100 -> 650), one step per price.
PRICE_STEPS = [20, 40, 60, 80, 100, 120, 161.379, 220]
PRICE_FILLS = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#5598e7", "#3987e5", "#256abf", "#104281"]
TEXT, MUTED, LINE, LEFT_FILL = "#222222", "#666666", "#d6d6d6", "#f2f2f2"
BAR = "#1baf7a"


def fill_for(price: float) -> tuple[str, str]:
    i = min(range(len(PRICE_STEPS)), key=lambda j: abs(PRICE_STEPS[j] - price))
    return PRICE_FILLS[i], ("#ffffff" if i >= 4 else TEXT)


def latest_summary(folder: Path, tag: str) -> Path | None:
    files = sorted(folder.glob(f"trajectory_*_{tag}_ind-prodh_summary.json"))
    return files[-1] if files else None


def world_co2(table: pd.DataFrame, key: str) -> float:
    rows = table[table["cache_key"] == key]
    return float(rows["co2_emissions"].sum()) if len(rows) and rows["co2_emissions"].notna().all() else float("nan")


def load(club_dir: Path, table: pd.DataFrame, folder: str, sub: str, tag: str) -> dict | None:
    path = latest_summary(club_dir / folder / sub, tag)
    if path is None:
        return None
    s = json.loads(path.read_text(encoding="utf-8"))
    traj = pd.read_parquet(path.with_name(path.name.replace("_summary.json", ".parquet")))
    keys = [s["initial_state_key"]] + list(traj.groupby("round", sort=True)["resulting_state_key"].first())
    desc_by_key = dict(zip(keys, s["states_by_round"]))
    final_desc = " ".join(f"{r}:p{p['price']:g}" + ("c" if p["cbam"] else "") + ("r" if p["rebate"] else "")
                          for r, p in sorted(s["final_policies"].items()))
    # The final state: the last state for a settled game, the chosen loop state for a loop.
    final_key = keys[-1]
    if s.get("end") == "cycle":
        snap = lambda d: re.sub(r"p(\d+\.\d+)", lambda m: f"p{float(m.group(1)):.0f}", d)  # noqa: E731
        match = [k for k, d in desc_by_key.items() if snap(d) == snap(final_desc)]
        final_key = match[0] if match else None
    joined = {x.split(":")[0] for d in s["states_by_round"] for x in d.split() if x != "(none)"}
    # Common reference for all columns of a region set: EUR alone at MID with CBAM + rebate (the
    # starting state of the MID games; there is no no-carbon-price run for ATLAS).
    ref_key = re.sub(r"_bound-[^_]+_lvl-[^_]+_", "_bound-MID_lvl-cbam-subsidy_", s["initial_state_key"], count=1)
    ref_key = re.sub(r"_(IN|members)-[^_]*$", "_IN-none", ref_key)
    co2 = world_co2(table, final_key) if final_key else float("nan")
    if s.get("end") == "cycle" and co2 != co2:
        co2 = min(c["world_co2_mt"] for c in s["cycle_states"])
    return {"summary": s, "file": path.name, "joined": joined, "candidates": set(traj["region"]),
            "co2": co2, "ref": world_co2(table, ref_key),
            "loop": s.get("end") == "cycle"}


def lever_code(p: dict) -> str:
    return ("C" if p["cbam"] else "") + ("R" if p["rebate"] else "")


def draw_panel(ax, bar_ax, region_set: str, games: list, regions: list):
    n = len(games)
    rows = [ANCHOR] + regions
    for j, (label, g) in enumerate(games):
        for i, r in enumerate(rows):
            y = i
            if g is None:
                continue
            s = g["summary"]
            pol = s["anchor_policy"] if r == ANCHOR else s["final_policies"].get(r)
            if pol is not None:
                face, ink = fill_for(pol["price"])
                txt = f"{pol['price']:.0f}" + ("" if lever_code(pol) == "CR" else f" {lever_code(pol)}")
            elif r in g["joined"]:
                face, ink, txt = LEFT_FILL, MUTED, "left"
            else:
                face, ink, txt = "#ffffff", MUTED, ""
            ax.add_patch(plt.Rectangle((j + 0.04, y + 0.06), 0.92, 0.88, facecolor=face, edgecolor=LINE if face == "#ffffff" else face,
                                       linewidth=0.6))
            ax.text(j + 0.5, y + 0.5, txt, ha="center", va="center", fontsize=7.5, color=ink,
                    fontweight="bold" if r == ANCHOR else "normal")
    ax.set_xlim(0, n)
    ax.set_ylim(len(rows), 0)
    ax.set_yticks([i + 0.5 for i in range(len(rows))])
    ax.set_yticklabels([f"{r} (fixed)" if r == ANCHOR else r for r in rows], fontsize=8, color=TEXT)
    ax.set_xticks([j + 0.5 for j in range(n)])
    ax.set_xticklabels([lab + ("  ↻" if g is not None and g["loop"] else "") for lab, g in games],
                       fontsize=7.5, color=TEXT)
    ax.xaxis.tick_bottom()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(1, color=MUTED, linewidth=0.8)

    saved = [(g["ref"] - g["co2"]) if g is not None else float("nan") for _, g in games]
    bar_ax.bar([j + 0.5 for j in range(n)], saved, width=0.6, color=BAR)
    for j, v in enumerate(saved):
        if v == v:
            bar_ax.text(j + 0.5, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    bar_ax.set_xlim(0, n)
    bar_ax.set_xticks([])
    bar_ax.tick_params(axis="y", labelsize=7, colors=MUTED, length=0)
    bar_ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    bar_ax.set_axisbelow(True)
    for sp in ("top", "right", "bottom"):
        bar_ax.spines[sp].set_visible(False)
    bar_ax.spines["left"].set_color(LINE)
    bar_ax.set_title(f"{region_set}", fontsize=11, color=TEXT, loc="left", fontweight="bold")
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    club_dir = Path(ms.OUTPUT_DIR) / "future" / "climate_club" if hasattr(ms, "OUTPUT_DIR") else None
    if club_dir is None or not club_dir.exists():
        club_dir = _root / "outputs" / "output_no_cet" / "future" / "climate_club"
    table = pd.read_parquet(club_dir / "cache" / "payoff_components.parquet",
                            columns=["cache_key", "region", "co2_emissions"]).drop_duplicates(["cache_key", "region"], keep="last")

    loaded = {rs: [(lab, load(club_dir, table, f, sub, tag)) for lab, f, sub, tag in cols] for rs, cols in GAMES.items()}
    regions = {}
    for rs, games in loaded.items():
        seen = set()
        for _, g in games:
            if g is not None:
                seen |= g["candidates"] | g["joined"] | set(g["summary"]["final_policies"])
        regions[rs] = sorted(seen - {ANCHOR})

    heights = [len(regions[rs]) + 1 for rs in GAMES]
    widths = [len(GAMES[rs]) for rs in GAMES]
    fig = plt.figure(figsize=(1.05 * sum(widths) + 2.6, 0.27 * max(heights) + 3.2))
    gs = fig.add_gridspec(2, 2, width_ratios=widths, height_ratios=[1.0, 0.27 * max(heights) + 0.6],
                          wspace=0.28, hspace=0.06)
    out_rows = []
    for c, rs in enumerate(GAMES):
        bar_ax = fig.add_subplot(gs[0, c])
        ax = fig.add_subplot(gs[1, c])
        ax.set_ylim(heights[c], 0)
        saved = draw_panel(ax, bar_ax, rs, loaded[rs], regions[rs])
        # Same row height in both panels: shrink the shorter panel, anchored at the top.
        pos = ax.get_position()
        h = pos.height * heights[c] / max(heights)
        ax.set_position([pos.x0, pos.y1 - h, pos.width, h])
        if c == 0:
            bar_ax.set_ylabel("World steel CO$_2$ saved vs\nEUR alone at MID (Mt/yr)", fontsize=8, color=MUTED)
        for (lab, g), v in zip(loaded[rs], saved):
            if g is None:
                continue
            row = {"region_set": rs, "game": lab.replace("\n", " "), "end": g["summary"].get("end"),
                   "co2_saved_Mt": v, "world_co2_Mt": g["co2"], "reference_co2_Mt": g["ref"], "run_file": g["file"]}
            for r in [ANCHOR] + regions[rs]:
                pol = g["summary"]["anchor_policy"] if r == ANCHOR else g["summary"]["final_policies"].get(r)
                row[r] = f"{pol['price']:.0f}{lever_code(pol)}" if pol else ("left" if r in g["joined"] else "")
            out_rows.append(row)
    ymax = max(fig.axes[0].get_ylim()[1], fig.axes[2].get_ylim()[1])
    fig.axes[0].set_ylim(0, ymax * 1.15)
    fig.axes[2].set_ylim(0, ymax * 1.15)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=f) for f in PRICE_FILLS]
    labels = [f"{p:.0f}" for p in PRICE_STEPS]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor=LEFT_FILL), plt.Rectangle((0, 0), 1, 1, facecolor="#ffffff", edgecolor=LINE)]
    labels += ["joined, then left", "never joined"]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7.5, frameon=False,
               title="Final CO$_2$ price (EUR/tCO$_2$, 2035); every member uses CBAM + export rebate; "
                     "↻ loop, lowest-CO$_2$ loop state shown", title_fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Climate-club policy games, production incl. HBI payoff (prodh), GG + HBI market, 2035; "
                 "EUR and all members on CBAM + export rebate", fontsize=10, color=TEXT, y=0.995)

    out = club_dir / "comparison_figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"policy_games_prodh.{ext}", dpi=args.dpi, bbox_inches="tight")
    pd.DataFrame(out_rows).to_csv(out / "policy_games_prodh.csv", index=False)
    print(pd.DataFrame(out_rows)[["region_set", "game", "end", "co2_saved_Mt", "run_file"]].to_string())
    print(f"Wrote {out / 'policy_games_prodh.png'}")


if __name__ == "__main__":
    main()
