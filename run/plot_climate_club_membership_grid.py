"""
plot_climate_club_membership_grid.py -- final club membership across model setups
=================================================================================

One table-like figure comparing how the climate-club games end. Regions are rows; columns
nest carbon policy > payoff game > model setup. Each cell is one game:

    tick            member at the end of the game (EUR: anchor, always in)
    cross           outside the club in every round, including the final one
    cross in ( )    outside at the end, but joined in an earlier round
    grey            no finished run yet (a run writes its summary last, so this figure can
                    be re-drawn while a batch is running)

A row below the table marks games that ended in a cycle: the club still changed in the last
round, so the game stopped because a state recurred, not because it settled. Since 2026-11-15
such a game ends in the loop state with the lowest world steel CO2 emissions (src/club/
club_cycle.py; earlier runs were brought in line by run/resolve_club_cycles.py), and that
state is what the cells show. A region of the loop that is out in that state shows as
"out after having joined".

Only games starting from an empty club count; --initial-members runs are skipped.

Inputs (written by run/run_climate_club.py, latest finished run per setup / policy / payoff):
    climate_club/<folder>/<policy>/trajectory_<run_id>_ind-<tag>.parquet + _summary.json
    Each run's state key and decision criteria are checked against the column it fills.

Outputs (in climate_club/comparison_figures/):
    membership_grid.png, membership_grid.pdf
    membership_grid.csv   one row per cell, with the run file it came from

--compare co2price swaps the model setups for EUR's CO2 price at 2035 -- the EU ETS bounds
(LOW/MID/HIGH/MAX) and fixed prices (10-80, 180 and 200 EUR/t, run_climate_club.py --co2price-value) -- of one
model setup, GG+HBI sigma_imp = 10, and one payoff game, quantity incl. HBI (prodh). Its runs live
in policy_setups_hbi-sd10-si10_pb-mixw_bound-<BOUND or P<value>>/<policy>/. Columns are ordered by
the price itself, not by the bound's name (HIGH is below MID at 2035). Two rows below the table
give the world steel CO2 saved (Mt/yr) against the no-carbon-price run (bound-P0, co2_only, its
EUR-only state): by the final club, and by EUR pricing alone (the game's starting state).
--co2price-model ggs does the same for green-grey-scrap (global scrap cap) + HBI, sigma_imp = 10:
policy_setups_scrap_scap_hbi-sd10-si10_pb-mixw_bound-<...>/, outputs membership_grid_co2price_ggs.*.

How to run
    python run/plot_climate_club_membership_grid.py
    python run/plot_climate_club_membership_grid.py --hbi-prod-tag prodh  # quantity incl. HBI
    python run/plot_climate_club_membership_grid.py --region-set ATLAS    # membership_grid_ATLAS.*
    python run/plot_climate_club_membership_grid.py --compare co2price    # membership_grid_co2price.*
    python run/plot_climate_club_membership_grid.py --compare co2price --co2price-model ggs
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from config import model_settings as ms

MODEL_VARIANT = "no_cet"
ANCHOR = "EUR"

# (subfolder, column label, cache-key lever tag). Same order and labels as
# plot_climate_club_coalition_grid.py.
POLICIES = [
    ("co2_only", "Domestic CO$_2$ price", "none"),
    ("co2_rebate", "CO$_2$ price + export rebate", "subsidy"),
    ("co2_cbam", "CO$_2$ price + CBAM", "cbam"),
    ("co2_cbam_rebate", "CO$_2$ price + CBAM + export rebate", "cbam-subsidy"),
]
# (trajectory tag, decision indicator, label).
PAYOFFS = [
    ("tot", "total", "Total revenue"),
    ("prod", "production", "Quantity"),
    ("pscr", "ps_plus_carbon_revenue", "Prod. surplus + carbon revenue"),
]
# Same game with the HBI tonnes counted, selectable with --hbi-prod-tag for the HBI setups.
PROD_INCL_HBI = ("prodh", "production_incl_hbi")


@dataclass(frozen=True)
class Setup:
    label: str
    description: str
    folder: str
    key_tag: str  # the state key's part between the region set and the "_IN-..." suffix
    group: int  # setups of one group sit closer together
    hbi: bool = False
    bound: str | None = None  # CO2-price bound in the state key; None = not checked


def _hbi_setup(scrap: bool, sigma: int, folder_prefix: str = "") -> Setup:
    base, supply = ("GGS", "steel-iq-scrap_scap") if scrap else ("GG", "steel-iq")
    folder_scrap = "scrap_scap_" if scrap else ""
    return Setup(f"{base}+HBI $\\sigma${sigma}", f"{base} with HBI market, $\\sigma_{{imp}}$ = {sigma}",
                 f"policy_setups_{folder_prefix}{folder_scrap}hbi-sd10-si{sigma}_pb-mixw",
                 f"{supply}_hbi-sd10-si{sigma}_pb-mixw", group=1 if scrap else 0, hbi=True)


# Model setups per region set. ATLAS GGS+HBI sigma_imp = 40 is left out: its scrap-capped
# solves fail (PATH InfeasibleLocal) early in the game.
SETUPS_BY_REGION_SET = {
    "REMIND": [
        # The baseline study folder: policy_setups_pb-mixw is the same model but has no pscr games.
        Setup("GG", "Green-grey", "policy_setups_mixcal/baseline", "steel-iq_pb-mixw", group=0),
        *[_hbi_setup(False, s) for s in (10, 20, 40)],
        Setup("GGS", "Green-grey-scrap (global scrap cap)", "policy_setups_scrap_scap_pb-mixw",
              "steel-iq-scrap_scap_pb-mixw", group=1),
        *[_hbi_setup(True, s) for s in (10, 20, 40)],
    ],
    "ATLAS": [
        Setup("GG", "Green-grey", "policy_setups_ATLAS_pb-mixw", "steel-iq_pb-mixw", group=0),
        *[_hbi_setup(False, s, "ATLAS_") for s in (10, 20, 40)],
        Setup("GGS", "Green-grey-scrap (global scrap cap)", "policy_setups_ATLAS_scrap_scap_pb-mixw",
              "steel-iq-scrap_scap_pb-mixw", group=1),
        *[_hbi_setup(True, s, "ATLAS_") for s in (10, 20)],
    ],
}
SETUPS = SETUPS_BY_REGION_SET["REMIND"]  # rebound by main() for --region-set / --compare

# --compare co2price: one model setup and one payoff game, the CO2 price varies. Points are EU
# ETS bounds (price read from the input file) or fixed prices "P<value>" (run_climate_club.py
# --co2price-value). P0 is the no-carbon-price reference for the CO2 rows, not a column.
CO2PRICE_YEAR = 2035
CO2PRICE_POINTS = ["P10", "P20", "P40", "P60", "P80", "LOW", "MID", "HIGH", "P180", "P200", "MAX"]
CO2PRICE_REFERENCE = "P0"
CO2PRICE_PAYOFFS = [("prodh", "production_incl_hbi", "Quantity\nincl. HBI")]
CO2PRICE_HBI_SIGMA = 10
# --co2price-model: GG + HBI (gg) or green-grey-scrap with the global scrap cap + HBI (ggs).
CO2PRICE_MODELS = {"gg": (False, "GG + HBI market"), "ggs": (True, "GGS (global scrap cap) + HBI market")}


def co2price_value(point: str) -> float:
    """EUR's CO2 price (EUR/tCO2) at CO2PRICE_YEAR for an EU ETS bound or a "P<value>" point."""
    if point.startswith("P"):
        return float(point[1:])
    sys.path.insert(0, str(_root / "src"))
    from policy import load_carbon_price_series

    price = load_carbon_price_series([ANCHOR], CO2PRICE_YEAR, point).get(ANCHOR)
    if not price:
        raise ValueError(f"No {ANCHOR} CO2 price for bound {point} at {CO2PRICE_YEAR}.")
    return float(price)


def co2price_setup(point: str, region_set: str = "REMIND", model: str = "gg") -> Setup:
    base = _hbi_setup(CO2PRICE_MODELS[model][0], CO2PRICE_HBI_SIGMA, "ATLAS_" if region_set == "ATLAS" else "")
    price = co2price_value(point)
    label = f"{price:g}" if point.startswith("P") else f"{price:.0f} ({point})"
    source = "fixed price" if point.startswith("P") else f"EU ETS {point} bound"
    return Setup(label, f"{source}, {price:.0f} EUR/tCO$_2$", f"{base.folder}_bound-{point}", base.key_tag,
                 group=0, hbi=True, bound=point)


def co2price_setups(region_set: str = "REMIND", model: str = "gg") -> list:
    """One column per CO2-price point, ordered by EUR's 2035 price (EUR/tCO2)."""
    return sorted((co2price_setup(p, region_set, model) for p in CO2PRICE_POINTS),
                  key=lambda s: co2price_value(s.bound))


# --- Global CO2 emissions of a club state, from the payoff components table ---------------
# Every evaluated state has a row per region there, with the solver's own co2_emissions
# (MtCO2/yr: fossil and scrap steel x emission factor; green steel and HBI count 0).

def load_emissions_table(club_dir: Path) -> pd.DataFrame:
    table = pd.read_parquet(club_dir / "cache" / "payoff_components.parquet",
                            columns=["cache_key", "club_members", "region", "co2_emissions"])
    return table.drop_duplicates(["cache_key", "region"], keep="last")


# A state key ends in "_IN-<members>" for small clubs and "_members-<hash>" for large ones
# (club_cache.build_cache_key); everything before that is the same for all states of a game.
_MEMBER_SUFFIX = re.compile(r"_(IN|members)-[^_]*$")


def state_prefix(game: dict) -> str:
    """The game's state key without its member suffix (same for all its states)."""
    return _MEMBER_SUFFIX.sub("", game["traj"]["resulting_state_key"].iloc[0])


def global_emissions(table: pd.DataFrame, prefix: str, members: set) -> float:
    """World CO2 emissions (Mt/yr) of the state EUR + `members`; NaN if it was never solved."""
    rows = table[table["cache_key"].str.startswith(prefix + "_IN-")
                 | table["cache_key"].str.startswith(prefix + "_members-")]
    wanted = frozenset(members)
    rows = rows[[frozenset(filter(None, s.split(","))) == wanted for s in rows["club_members"].fillna("")]]
    if rows.empty or rows["co2_emissions"].isna().any():
        return float("nan")
    if rows["cache_key"].nunique() > 1:
        raise ValueError(f"Several states for {prefix} + {sorted(members)}: {rows['cache_key'].unique()}")
    return float(rows["co2_emissions"].sum())


def reference_emissions(club_dir: Path, games: dict, table: pd.DataFrame | None = None) -> float:
    """World steel CO2 (MtCO2/yr) of the no-carbon-price reference (CO2PRICE_REFERENCE, EUR-only
    state) of the games' model setup; NaN while it is not solved or no game has finished."""
    table = load_emissions_table(club_dir) if table is None else table
    finished = [g for g in games.values() if g is not None]
    if not finished:
        return float("nan")
    # The reference is one state (EUR alone, no levers, price 0) -- the first state any
    # bound-P0 co2_only game solves; the rest of that game is not needed.
    ref_prefix = re.sub(r"_bound-[^_]+_lvl-[^_]+_", f"_bound-{CO2PRICE_REFERENCE}_lvl-none_",
                        state_prefix(finished[0]), count=1)
    reference = global_emissions(table, ref_prefix, set())
    if reference != reference:
        print(f"No solved no-carbon-price reference state {ref_prefix} (EUR alone) yet: no CO2 rows.")
    return reference


def co2_saved(club_dir: Path, games: dict, region_set: str = "REMIND", table: pd.DataFrame | None = None) -> dict:
    """{(policy, tag, setup label): (saved by the final club, saved by EUR alone)} in MtCO2/yr,
    against the no-carbon-price reference (CO2PRICE_REFERENCE, its EUR-only state)."""
    table = load_emissions_table(club_dir) if table is None else table
    reference = reference_emissions(club_dir, games, table)
    if reference != reference:
        return {}
    out = {}
    for key, game in games.items():
        if game is not None:
            prefix = state_prefix(game)
            out[key] = (reference - global_emissions(table, prefix, game["final"] - {ANCHOR}),
                        reference - global_emissions(table, prefix, set()))
    return out

IN, OUT_NEVER, OUT_LEFT, PENDING = "in", "out_never", "out_left", "pending"
GLYPHS = {IN: "✓", OUT_NEVER: "✗", OUT_LEFT: "(✗)", PENDING: ""}
FILLS = {IN: "#a9dcc9", OUT_NEVER: "#ffffff", OUT_LEFT: "#f2f2f2", PENDING: "#e3e3e3"}
INK = {IN: "#0d3b2e", OUT_NEVER: "#8a8a8a", OUT_LEFT: "#6b2f00", PENDING: "#000000"}
CYCLE_MARK = "↻"
LINE = "#c9c9c9"
TEXT = "#222222"
MUTED = "#666666"


def latest_finished_run(setup_dir: Path, tag: str) -> Path | None:
    """Latest game of a payoff tag that finished and started from an empty club (run ids start
    with a timestamp). Runs with --initial-members share these folders but are not compared."""
    pattern = re.compile(rf"^trajectory_.+_ind-{re.escape(tag)}(_[a-z0-9]+)*\.parquet$")
    files = sorted(f for f in setup_dir.glob("trajectory_*.parquet") if pattern.match(f.name))
    for path in reversed(files):
        summary_path = path.with_name(path.stem + "_summary.json")
        # Summaries from before --initial-members lack the field: those runs all started empty.
        if summary_path.exists() and not json.loads(summary_path.read_text(encoding="utf-8")).get("initial_members"):
            return path
    return None


def game_end(traj: pd.DataFrame) -> str:
    """How a game from an empty club ended: "settled" or "cycle" (see the module docstring).

    Replays the game and asks whether its final club is stable: settled if, at that exact
    club, nobody joined and nobody left. A phase with nobody to ask (no non-members, or no
    members) counts as no change. Anything else stopped on a recurring state.
    """
    club: frozenset = frozenset()
    moved_at = {"join_eval": {}, "leave_eval": {}}
    for (_, phase), rows in traj.groupby(["round", "decision_type"], sort=False):
        is_join = phase == "join_eval"
        movers = set(rows.loc[rows["decision"] == is_join, "region"])
        moved_at[phase][club] = movers
        club = club | movers if is_join else club - movers
    nobody_joins = club >= set(traj["region"]) or moved_at["join_eval"].get(club) == set()
    nobody_leaves = not club or moved_at["leave_eval"].get(club) == set()
    return "settled" if nobody_joins and nobody_leaves else "cycle"


def membership_status(traj: pd.DataFrame, final_members: set, region: str) -> str:
    """The cell of one region: in at the end, out throughout, or out after having joined."""
    if region == ANCHOR or region in final_members:
        return IN
    joins = traj[(traj["region"] == region) & (traj["decision_type"] == "join_eval") & traj["decision"]]
    return OUT_LEFT if not joins.empty else OUT_NEVER


def load_game(club_dir: Path, setup: Setup, policy: tuple, tag: str, indicator: str,
              region_set: str = "REMIND") -> dict | None:
    """One finished game, or None while its run is not there yet."""
    subfolder, _, lever_tag = policy
    path = latest_finished_run(club_dir / setup.folder / subfolder, tag)
    if path is None:
        return None
    traj = pd.read_parquet(path)
    summary = json.loads(path.with_name(path.stem + "_summary.json").read_text(encoding="utf-8"))
    # A run of another model setup or policy landing in this folder would silently fill the
    # wrong column; the state key names both.
    expected = f"_lvl-{lever_tag}_{region_set}_{setup.key_tag}_"
    if setup.bound is not None:
        expected = f"_bound-{setup.bound}{expected}"
    if expected not in traj["resulting_state_key"].iloc[0]:
        raise ValueError(f"{path} is not a '{expected}' run: {traj['resulting_state_key'].iloc[0]}")
    criteria = summary["decision_criteria"]
    if criteria["indicators"] != [indicator] or float(criteria.get("in_tolerance") or 0.0) != 0.0:
        raise ValueError(f"{path} was not decided on {indicator} alone at zero tolerance: {criteria}")
    return {
        "traj": traj,
        "final": set(summary["final_members"]),
        # Summaries since 2026-11-15 (and those resolved by run/resolve_club_cycles.py) say how the
        # game ended; older ones are judged by replaying the trajectory.
        "end": ("settled" if summary["end"] == "settled" else "cycle") if "end" in summary else game_end(traj),
        "file": path.name,
        "date": datetime.strptime(path.name.split("_")[1], "%Y%m%d-%H%M%S"),
    }


def load_all(club_dir: Path, hbi_prod_tag: str, region_set: str = "REMIND") -> dict:
    games = {}
    for setup in SETUPS:
        for policy in POLICIES:
            for tag, indicator, _ in PAYOFFS:
                run_tag, run_indicator = (PROD_INCL_HBI if tag == "prod" and setup.hbi
                                          and hbi_prod_tag == "prodh" else (tag, indicator))
                games[(policy[0], tag, setup.label)] = load_game(club_dir, setup, policy, run_tag, run_indicator,
                                                                 region_set)
    return games


def regions_of(games: dict) -> list:
    regions = set()
    for game in games.values():
        if game is not None:
            regions |= set(game["traj"]["region"])
    return [ANCHOR] + sorted(regions - {ANCHOR})


def cells_table(games: dict, regions: list) -> pd.DataFrame:
    rows = []
    for (policy, payoff, setup), game in games.items():
        for region in regions:
            rows.append({
                "region": region, "policy": policy, "payoff": payoff, "setup": setup,
                "status": PENDING if game is None else membership_status(game["traj"], game["final"], region),
                "game_end": None if game is None else game["end"],
                "run_file": None if game is None else game["file"],
            })
    return pd.DataFrame(rows)


# Layout, in inches.
CELL_W, CELL_H = 0.195, 0.235
GAP_GROUP, GAP_PAYOFF, GAP_POLICY = 0.05, 0.14, 0.38
LEFT, RIGHT, TITLE_H = 0.62, 0.2, 0.62
POLICY_H, PAYOFF_H, SETUP_H = 0.28, 0.25, 0.86
FOOT_GAP, LEGEND_H = 0.07, 1.42
LEGEND_SETUP_W = 9.2  # the model-setup legend block, two columns


def _narrow() -> bool:
    """Too few setups per payoff for one-line payoff labels (REMIND has 8)."""
    return COMPACT or len(SETUPS) < 8


def _payoff_h() -> float:
    return 0.4 if _narrow() else PAYOFF_H


def column_positions() -> tuple[dict, float]:
    """x of every (policy, payoff, setup) column; returns also the table's right edge."""
    xs, x = {}, LEFT
    for i_pol, policy in enumerate(POLICIES):
        for i_pay, (tag, _, _) in enumerate(PAYOFFS):
            for i_set, setup in enumerate(SETUPS):
                if i_set and setup.group != SETUPS[i_set - 1].group:
                    x += GAP_GROUP
                xs[(policy[0], tag, setup.label)] = x
                x += CELL_W
            if i_pay < len(PAYOFFS) - 1:
                x += GAP_PAYOFF
        if i_pol < len(POLICIES) - 1:
            x += GAP_POLICY
    return xs, x


def draw_header(ax, xs: dict, top: float):
    y_policy, y_payoff = top + POLICY_H, top + POLICY_H + _payoff_h()
    y_setup = y_payoff + SETUP_H
    for policy, policy_label, _ in POLICIES:
        px = [x for (pol, _, _), x in xs.items() if pol == policy]
        label = policy_label.replace(" + ", " +\n", 1) if COMPACT else policy_label
        ax.text((min(px) + max(px) + CELL_W) / 2, y_policy - 0.07, label, ha="center", va="bottom",
                fontsize=8.5 if COMPACT else 9.5, fontweight="bold", color=TEXT, linespacing=1.1)
        ax.plot([min(px), max(px) + CELL_W], [y_policy, y_policy], color=TEXT, lw=1.0, solid_capstyle="butt")
        for tag, _, payoff_label in PAYOFFS:
            gx = [x for (pol, t, _), x in xs.items() if pol == policy and t == tag]
            label = payoff_label.replace(" + ", " +\n", 1) if _narrow() else payoff_label
            ax.text((min(gx) + max(gx) + CELL_W) / 2, y_payoff - 0.05, label, ha="center", va="bottom",
                    fontsize=7.2, color=TEXT, linespacing=1.05)
            ax.plot([min(gx), max(gx) + CELL_W], [y_payoff, y_payoff], color=MUTED, lw=0.6, solid_capstyle="butt")
            for setup in SETUPS:
                ax.text(xs[(policy, tag, setup.label)] + CELL_W / 2, y_setup - 0.05, setup.label, rotation=90,
                        ha="center", va="bottom", fontsize=6.3, color=TEXT)
    return y_setup


def draw_cells(ax, games: dict, xs: dict, regions: list, y0: float) -> float:
    for r_i, region in enumerate(regions):
        y = y0 + r_i * CELL_H
        ax.text(LEFT - 0.08, y + CELL_H / 2, region, ha="right", va="center", fontsize=8, color=TEXT,
                fontweight="bold" if region == ANCHOR else "normal")
        for key, x in xs.items():
            game = games[key]
            status = PENDING if game is None else membership_status(game["traj"], game["final"], region)
            ax.add_patch(Rectangle((x, y), CELL_W, CELL_H, facecolor=FILLS[status], edgecolor=LINE, linewidth=0.35))
            if status != PENDING:
                ax.text(x + CELL_W / 2, y + CELL_H / 2, GLYPHS[status], ha="center", va="center_baseline",
                        fontsize=6.2 if status == OUT_LEFT else 8, color=INK[status])
    y_foot = y0 + len(regions) * CELL_H + FOOT_GAP
    ax.text(LEFT - 0.08, y_foot + CELL_H / 2, "End", ha="right", va="center", fontsize=6.8, color=MUTED)
    for key, x in xs.items():
        game = games[key]
        if game and game["end"] == "cycle":
            ax.text(x + CELL_W / 2, y_foot + CELL_H / 2, CYCLE_MARK, ha="center", va="center_baseline", fontsize=8, color=TEXT)
    y = y_foot + CELL_H
    if CO2_SAVED is not None:
        # CO2 saved (MtCO2/yr vs no carbon price): by the final club, and by EUR pricing alone.
        for i, label in enumerate(["CO$_2$ saved, club", "CO$_2$ saved, EUR alone"]):
            yy = y + FOOT_GAP + i * CELL_H
            ax.text(LEFT - 0.08, yy + CELL_H / 2, label, ha="right", va="center", fontsize=6.8, color=MUTED)
            for key, x in xs.items():
                saved = CO2_SAVED.get(key)
                if saved is not None and saved[i] == saved[i]:
                    ax.text(x + CELL_W / 2, yy + CELL_H / 2, f"{saved[i]:.0f}", ha="center", va="center",
                            fontsize=5.6, color=TEXT if i == 0 else MUTED)
        y += FOOT_GAP + 2 * CELL_H
    return y


def _date_range(games: dict, setup: Setup) -> str:
    dates = [g["date"] for (_, _, label), g in games.items() if label == setup.label and g is not None]
    if not dates:
        return "no runs yet"
    first, last = (f"{d.day} {d:%b}" for d in (min(dates), max(dates)))
    return f"runs {first}" if first == last else f"runs {first} – {last}"


SETUP_LEGEND_BELOW_DY = 1.25 # the model-setup legend moves below the others in a narrow figure
END_LEGEND_X = 4.35  # the end-of-game block, right of the cell block
END_LEGEND_W = 5.4
END_LEGEND_BELOW_DY = 1.2  # ... or below it, in a figure too narrow for both side by side
MIN_WIDTH = 8.6  # a figure with few columns still has to fit the subtitle and legend text
SETUP_LEGEND_TITLE = "Model setup"  # rebound by main() for --compare co2price
COMPACT = False  # --compare co2price: few columns, so wider cells, wrapped policy labels, one legend column
CO2_SAVED = None  # --compare co2price: {(policy, tag, setup label): (club, EUR alone)} MtCO2/yr; rows below the table


def _compact_layout():
    """Wider cells and gaps, taller policy header (two-line labels) for the few-column figure."""
    global COMPACT, CELL_W, GAP_POLICY, POLICY_H, LEFT
    COMPACT, CELL_W, GAP_POLICY, POLICY_H = True, 0.27, 0.55, 0.5
    LEFT = 1.35  # room for the "CO2 saved, ..." row labels


def _end_legend_below(width: float) -> bool:
    return width < LEFT + END_LEGEND_X + END_LEGEND_W


def _setup_legend_below(width: float) -> bool:
    return width < LEFT + 10.6 + LEGEND_SETUP_W


def _legend_extra_h(width: float) -> float:
    """Height added below the default legend rows when blocks have to stack."""
    end_below = _end_legend_below(width)
    setup_dy = (0.75 if end_below else SETUP_LEGEND_BELOW_DY) if _setup_legend_below(width) else 0.0
    return (END_LEGEND_BELOW_DY if end_below else 0.0) + setup_dy


def draw_legend(ax, games: dict, y: float, width: float):
    y += 0.2
    y_top = y
    x = LEFT
    ax.text(x, y, "Cell", fontsize=8, fontweight="bold", color=TEXT, va="center")
    entries = [(IN, f"Member at the end of the game ({ANCHOR}: anchor, always in)"),
               (OUT_NEVER, "Out in all rounds, including the final one"),
               (OUT_LEFT, "Out in the final round, but joined in an earlier round")]
    if any(g is None for g in games.values()):
        entries.append((PENDING, "No finished run yet"))
    for i, (status, label) in enumerate(entries, start=1):
        yy = y + i * 0.235 - 0.09
        ax.add_patch(Rectangle((x, yy), CELL_W, CELL_H * 0.86, facecolor=FILLS[status], edgecolor=LINE, linewidth=0.35))
        if status != PENDING:
            ax.text(x + CELL_W / 2, yy + CELL_H * 0.43, GLYPHS[status], ha="center", va="center_baseline",
                    fontsize=6.2 if status == OUT_LEFT else 8, color=INK[status])
        ax.text(x + CELL_W + 0.08, yy + CELL_H * 0.43, label, fontsize=7.5, color=TEXT, va="center")

    x = LEFT + END_LEGEND_X
    if _end_legend_below(width):
        x, y = LEFT, y + END_LEGEND_BELOW_DY
    ax.text(x, y, "End of the game (row below the table)", fontsize=8, fontweight="bold", color=TEXT, va="center")
    entries = [(CYCLE_MARK, "Cycle: the club returned to an earlier state; shown is the loop state with the lowest world CO$_2$"),
               ("", "(no mark) Settled: no further joining or leaving")]
    for i, (mark, label) in enumerate(entries, start=1):
        yy = y + i * 0.235 + 0.02
        ax.text(x + 0.08, yy, mark, fontsize=8, color=TEXT, ha="center", va="center_baseline")
        ax.text(x + CELL_W + 0.08, yy, label, fontsize=7.5, color=TEXT, va="center")

    x, y = LEFT + 10.6, y_top
    if _setup_legend_below(width):
        x, y = LEFT, y_top + _legend_extra_h(width)
    ax.text(x, y, SETUP_LEGEND_TITLE, fontsize=8, fontweight="bold", color=TEXT, va="center")
    if COMPACT:
        # The column labels name the prices; one line says where they come from.
        dates = sorted(g["date"] for g in games.values() if g is not None)
        runs = f"; runs {dates[0].day} {dates[0]:%b} – {dates[-1].day} {dates[-1]:%b}" if dates else ""
        ax.text(x, y + 0.26, "EUR's CO$_2$ price in 2035. Labels with a bound name are EU ETS projections "
                f"(A_8); the others are fixed prices{runs}.", fontsize=7.2, color=MUTED, va="center")
        if CO2_SAVED is not None:
            ax.text(x, y + 0.5, "CO$_2$ saved rows: world steel CO$_2$ (Mt/yr) below the run without any carbon "
                    "price, for the final club and for EUR pricing alone (the game's starting state).",
                    fontsize=7.2, color=MUTED, va="center")
        return
    for i, setup in enumerate(SETUPS):
        half = len(SETUPS) if COMPACT else len(SETUPS) // 2 + len(SETUPS) % 2
        col = x + (0 if i < half else 4.4)
        yy = y + ((i if i < half else i - half) + 1) * 0.235 + 0.02
        ax.text(col, yy, f"{setup.label}", fontsize=7.5, color=TEXT, va="center", fontweight="bold")
        ax.text(col + (1.0 if setup.bound else 0.9), yy, f"{setup.description}; {_date_range(games, setup)}", fontsize=7.2,
                color=MUTED, va="center")


def draw_figure(games: dict, regions: list, title: str, region_set: str = "REMIND", subtitle_extra: str = ""):
    xs, table_right = column_positions()
    width = max(table_right + RIGHT, MIN_WIDTH)
    height = (TITLE_H + POLICY_H + _payoff_h() + SETUP_H + len(regions) * CELL_H + FOOT_GAP + CELL_H
              + LEGEND_H + _legend_extra_h(width) + (FOOT_GAP + 2 * CELL_H if CO2_SAVED is not None else 0.0))
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    ax.text(LEFT, 0.2, title, fontsize=12, fontweight="bold", color=TEXT, va="center")
    available = sum(g is not None for g in games.values())
    progress = "" if available == len(games) else f" {available} of {len(games)} games finished; grey cells have no run yet."
    ax.text(LEFT, 0.42, f"{region_set} regions, 2035, PkBudg1000.{subtitle_extra}{progress}", fontsize=8.5,
            color=MUTED, va="center")
    y0 = draw_header(ax, xs, TITLE_H)
    y_end = draw_cells(ax, games, xs, regions, y0)
    draw_legend(ax, games, y_end, width)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300).")
    parser.add_argument("--hbi-prod-tag", choices=["prod", "prodh"], default="prod",
                        help="Quantity game of the HBI setups: steel tonnes only (prod, the same indicator "
                             "as the setups without HBI) or steel + HBI tonnes (prodh; default: prod).")
    parser.add_argument("--region-set", choices=list(SETUPS_BY_REGION_SET), default="REMIND",
                        help="Region set of the runs (default: REMIND). ATLAS has no GGS+HBI sigma_imp = 40 column.")
    parser.add_argument("--compare", choices=["setups", "co2price"], default="setups",
                        help="Columns within a payoff game: model setups (default), or the CO2-price bounds "
                             f"of GG+HBI sigma_imp = {CO2PRICE_HBI_SIGMA}, quantity-incl.-HBI game only (co2price).")
    parser.add_argument("--co2price-model", choices=list(CO2PRICE_MODELS), default="gg",
                        help="With --compare co2price: GG + HBI (gg, default) or green-grey-scrap with the "
                             "global scrap cap + HBI (ggs).")
    args = parser.parse_args(argv)

    global SETUPS, PAYOFFS, SETUP_LEGEND_TITLE, CO2_SAVED
    club_dir = ms.model_output_root(MODEL_VARIANT) / "future" / "climate_club"
    out_dir = club_dir / "comparison_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    subtitle_extra = ""
    if args.compare == "co2price":
        SETUPS, PAYOFFS = co2price_setups(args.region_set, args.co2price_model), CO2PRICE_PAYOFFS
        _compact_layout()
        SETUP_LEGEND_TITLE = f"CO$_2$ price (EUR/tCO$_2$, {CO2PRICE_YEAR}), column label = price (bound)"
        subtitle_extra = f" {CO2PRICE_MODELS[args.co2price_model][1]}, $\\sigma_{{imp}}$ = {CO2PRICE_HBI_SIGMA}."
        stem = ("membership_grid_co2price" + ("_ggs" if args.co2price_model == "ggs" else "")
                + ("_ATLAS" if args.region_set == "ATLAS" else ""))
    else:
        SETUPS = SETUPS_BY_REGION_SET[args.region_set]
        stem = ("membership_grid" + ("_ATLAS" if args.region_set == "ATLAS" else "")
                + ("_prodh" if args.hbi_prod_tag == "prodh" else ""))

    games = load_all(club_dir, args.hbi_prod_tag, args.region_set)
    if args.compare == "co2price":
        CO2_SAVED = co2_saved(club_dir, games, args.region_set) or None
    regions = regions_of(games)
    cells_table(games, regions).to_csv(out_dir / f"{stem}.csv", index=False)
    title = ("Climate-club membership by CO$_2$ price" if args.compare == "co2price"
             else "Climate-club membership at the end of each game")
    fig = draw_figure(games, regions, title, args.region_set, subtitle_extra)
    fig.savefig(out_dir / f"{stem}.png", dpi=args.dpi)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)
    print(f"{sum(g is not None for g in games.values())} of {len(games)} games finished.")
    print(f"Wrote {out_dir / stem}.png/.pdf/.csv")


if __name__ == "__main__":
    main()
