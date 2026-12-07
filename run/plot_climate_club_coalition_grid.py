"""
plot_climate_club_coalition_grid.py -- coalition-building small multiples
=========================================================================

One panel per (region, payoff game, carbon-policy setup) for the climate-club runs in
outputs/output_no_cet/future/climate_club/<policy_setups folder>/<setup>/, in the style of a
coalition-building figure: per decision step, the region's payoff change relative to
the game's starting state (empty club, EUR only, unless the runs used
run_climate_club.py --initial-members; then that club, marked at step 0) --

    black solid line   actual outcome, given every region's decisions
                       (marker: x = outside the club, filled dot = member)
    orange x / green o expected outcome of staying out / being in, evaluated at that step
                       (dashed = the option taken, dotted = the option not taken)
    bold frame         region is a member at the end of the game (EUR: anchor)

A last row ("World CO2") shows the change in global steel CO2 emissions per step, relative
to the starting state, with the final change printed in Mt. Emissions are computed from
each cached solve's production by technology times the run's emission factors (fossil and
scrap; RES zero) -- the solver's own co2_emissions formula.

Regions are rows; carbon-policy setups are column groups, each with one sub-column per
payoff game. Each panel has its own y-scale (no y ticks): the figure compares the shape
of each region's trajectory, not magnitudes across panels.

The step axis counts decision phases (join phase, leave phase, next join phase, ...).
A phase in which nobody was eligible to decide is not shown.

One figure set per CBAM basis (--cbam-basis), each read from its own folder:
    tech            policy_setups/             (CBAM/rebate on each technology's CO2 intensity)
    import_mix      policy_setups_cbam-imp/    (average intensity of the exporter's shipments)
    production_mix  policy_setups_cbam-prod/   (average intensity of the exporter's production)

Inputs (written by run/run_climate_club.py --cbam-basis <basis> --output-subdir <folder>/<setup>):
    <folder>/<setup>/trajectory_<run_id>_ind-<tag>.parquet  (latest per setup/tag)
    cache/payoff_components.parquet                        (payoffs per state)

Outputs (in <folder>/figures/):
    coalition_grid_<c>x<n>.png         one high-resolution PNG, 4 setups x games columns x n region rows
    coalition_grid_A4_landscape.pdf    the same grid on one landscape A4 page
    coalition_grid_A4_portrait.pdf     two portrait A4 pages, two setups per page

How to run
    python run/plot_climate_club_coalition_grid.py                       # per-tech CBAM
    python run/plot_climate_club_coalition_grid.py --cbam-basis import_mix
    python run/plot_climate_club_coalition_grid.py --region-set ATLAS     # policy_setups_ATLAS_pb-mixw/
    # a study folder, a payoff subset, and blended CBAM / rebate weights:
    python run/plot_climate_club_coalition_grid.py --setups-folder policy_setups_mixcal/tolerance5 \
        --games prod,sr,ps,pscr,tot
    python run/plot_climate_club_coalition_grid.py --setups-folder policy_setups_mixcal/rebate_w80 \
        --cbam-import-weight 0 --cbam-rebate-import-weight 0.8
    # green-grey-scrap runs (run_climate_club.py --include-scrap):
    python run/plot_climate_club_coalition_grid.py --include-scrap --setups-folder policy_setups_scrap \
        --games prod,sr,ps,pscr,tot
"""

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
from club import club_cache
from club.club_payoff import compute_regional_payoffs
from projection import load_raw_future_inputs

MODEL_VARIANT = "no_cet"

SETUPS = [
    ("co2_only", "Domestic CO$_2$ price"),
    ("co2_rebate", "CO$_2$ price + export rebate"),
    ("co2_cbam", "CO$_2$ price + CBAM"),
    ("co2_cbam_rebate", "CO$_2$ price + CBAM + export rebate"),
]
# (trajectory tag, indicator column, sub-column label); letters a), b), ... are assigned in
# this order to whichever games a figure shows (--games).
ALL_GAMES = [
    ("prod", "production", "Quantity"),
    ("prodh", "production_incl_hbi", "Quantity\nincl. HBI"),
    ("sr", "sales_revenue", "Production\nrevenue"),
    ("ps", "producer_surplus", "Producer\nsurplus"),
    ("pscr", "ps_plus_carbon_revenue", "Prod. surplus +\ncarbon revenue"),
    ("tot", "total", "Total\nrevenue"),
    ("cs", "consumer_surplus", "Consumer\nsurplus"),
    ("w", "welfare", "Welfare"),
]
GAMES = ALL_GAMES  # the active subset, set in main() from --games


def select_games(tags: list[str] | None) -> list:
    """The ALL_GAMES entries for `tags` (all when None), lettered a), b), ... in order."""
    chosen = [g for g in ALL_GAMES if tags is None or g[0] in tags]
    unknown = sorted(set(tags or []) - {g[0] for g in ALL_GAMES})
    if unknown:
        raise ValueError(f"Unknown --games tag(s) {unknown}; use any of {[g[0] for g in ALL_GAMES]}.")
    return [(tag, ind, f"{chr(ord('a') + i)}) {label}") for i, (tag, ind, label) in enumerate(chosen)]
ANCHOR = "EUR"
# Folder (under climate_club/) holding each CBAM basis's policy-setup runs.
SETUPS_FOLDER = {
    "tech": "policy_setups",
    "import_mix": "policy_setups_cbam-imp",
    "production_mix": "policy_setups_cbam-prod",
}

# Option colours as in the reference figure (ColorBrewer Dark2 orange/green). Identity is
# also carried by marker shape (x / o) and line style, never by colour alone.
C_OUT = "#d95f02"
C_IN = "#1b9e77"
C_ACTUAL = "#000000"
C_GRID = "#b0b0b0"
CO2_ROW_LABEL = "World\nCO$_2$"


def _initial_key(key: str) -> str:
    """Cache key of the empty-club state in the same game context."""
    return re.sub(r"_(IN-[A-Za-z-]+|members-[0-9a-f]{8})$", "_IN-none", key)


def load_game(setup_dir: Path, tag: str, indicator: str, components: pd.DataFrame, basis: str,
              price_tag: str = "", cbam_tag: str | None = None) -> dict:
    """Per-region actual path and per-step expected options for one game."""
    # Run ids end in the criteria tag: "_ind-<tag>" plus optional "_<suffix>" parts such as
    # "_tol5" (a decision tolerance) -- but "ind-tot" must not match "ind-totx".
    pattern = re.compile(rf"^trajectory_.+_ind-{re.escape(tag)}(_[a-z0-9]+)*\.parquet$")
    files = sorted(f for f in setup_dir.glob("trajectory_*.parquet") if pattern.match(f.name))
    if not files:
        raise FileNotFoundError(f"No trajectory_*_ind-{tag}[_<suffix>].parquet in {setup_dir}")
    traj = pd.read_parquet(files[-1])
    # Guard against a run of another CBAM basis or calibration price basis landing in this
    # folder: both are part of every state's cache key (ms.CBAM_BASIS_KEY_TAG, none for
    # "tech"; ms.calib_price_key_tag, none for "unit_value").
    key0 = traj["resulting_state_key"].iloc[0]
    # cbam_tag: ms.cbam_key_tag of the basis and blend weights ("" = plain per-tech CBAM).
    expected_tag = ms.CBAM_BASIS_KEY_TAG.get(basis, "") if cbam_tag is None else cbam_tag
    if (expected_tag and f"{expected_tag}_" not in key0) or (not expected_tag and "_cbam-" in key0):
        raise ValueError(f"{setup_dir / files[-1].name} is not a run with CBAM setting '{expected_tag or 'tech'}' "
                         f"(state key {key0}).")
    if (price_tag and f"{price_tag}_IN" not in key0 and f"{price_tag}_members" not in key0) or \
            (not price_tag and "_pb-" in key0):
        raise ValueError(f"{setup_dir / files[-1].name} is not a run at price basis tag '{price_tag}' "
                         f"(state key {key0}).")
    # Global scrap cap (run_climate_club.py --scrap-cap): "-scrap_scap_" in capped scrap keys.
    if SCRAP_CAP is not None and ("-scrap_scap_" in key0) != SCRAP_CAP:
        raise ValueError(
            f"{setup_dir / files[-1].name} is not a run with scrap cap "
            f"{'on' if SCRAP_CAP else 'off'} (state key {key0})."
        )
    # HBI market (--hbi-market): its tag sits right before the price-basis tag.
    has_hbi = re.search(r"_hbi(-[a-z0-9.]+)*(_pb-|_IN-|_members-)", key0)
    if (HBI_TAG and f"{HBI_TAG}{price_tag}_" not in key0) or (not HBI_TAG and has_hbi):
        raise ValueError(f"{setup_dir / files[-1].name} is not a run with HBI setting '{HBI_TAG or 'off'}' "
                         f"(state key {key0}).")

    # Decision steps in run order: one per (round, phase) with at least one evaluation.
    traj["phase"] = list(zip(traj["round"], traj["decision_type"]))
    steps = list(dict.fromkeys(traj["phase"]))
    summary_path = files[-1].with_name(files[-1].stem + "_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    # The starting state: recorded since --initial-members; older runs all started empty.
    keys = [summary.get("initial_state_key") or _initial_key(traj["resulting_state_key"].iloc[0])]
    keys += [traj.loc[traj["phase"] == s, "resulting_state_key"].iloc[0] for s in steps]

    comp = components.set_index(["cache_key", "region"])
    members = components.drop_duplicates("cache_key").set_index("cache_key")["club_members"]
    missing = [k for k in keys if k not in members.index]
    if missing:
        raise KeyError(f"{files[-1].name}: states missing from payoff_components.parquet: {missing}")

    regions = sorted(components.loc[components["cache_key"] == keys[0], "region"].unique())
    criteria = summary.get("decision_criteria", {})
    game = {"file": files[-1].name, "n_steps": len(steps), "keys": keys, "regions": {},
            "in_tolerance": float(criteria.get("in_tolerance") or 0.0),
            "started_with_members": bool(summary.get("initial_members"))}
    for r in regions:
        base = float(comp.loc[(keys[0], r), indicator])
        actual = [float(comp.loc[(k, r), indicator]) - base for k in keys]
        member = [r == ANCHOR or r in str(members[k]).split(",") for k in keys]
        options = []
        for t, s in enumerate(steps, start=1):
            row = traj[(traj["phase"] == s) & (traj["region"] == r)]
            if row.empty:
                continue
            row = row.iloc[0]
            options.append({
                "step": t,
                "in": float(row[f"{indicator}_in"]) - base,
                "out": float(row[f"{indicator}_out"]) - base,
                "chose_in": bool(row["decision"]),
            })
        game["regions"][r] = {"actual": actual, "member": member, "options": options,
                              "mark_start": game["started_with_members"]}
    return game


def setups_folder(basis: str, price_tag: str = "", region_set: str = "REMIND") -> str:
    """Folder (under climate_club/) of one CBAM basis' policy-setup runs; a non-REMIND region
    set and a non-default calibration price basis add their tags, e.g.
    policy_setups_cbam-imp_pb-cost or policy_setups_ATLAS_pb-mixw."""
    rs_tag = "" if region_set == "REMIND" else f"_{region_set}"
    return SETUPS_FOLDER[basis] + rs_tag + price_tag


def load_all(club_dir: Path, basis: str, price_tag: str = "", region_set: str = "REMIND",
             folder: str | None = None, cbam_tag: str | None = None) -> dict:
    components = pd.read_parquet(club_dir / "cache" / "payoff_components.parquet")
    folder = folder or setups_folder(basis, price_tag, region_set)
    data = {}
    for setup, _ in SETUPS:
        for tag, indicator, _ in GAMES:
            data[(setup, tag)] = load_game(club_dir / folder / setup, tag, indicator,
                                           components, basis, price_tag, cbam_tag)
    return data


def attach_world_co2(data: dict, include_scrap: bool = False) -> None:
    """Add game["co2"]: global CO2 (MtCO2) change per step vs. the starting state.

    Computed from the cached solve of every state on the actual path, with the emission
    factors the club runs use by default (Steel-IQ intensities of the default grey supply
    source; with include_scrap, the 3-tech run_climate_club.py --include-scrap setup:
    fossil_unabated grey plus scrap-EAF) -- so it covers runs made before co2_emissions was
    recorded in payoff_components.parquet. Refuses runs on another supply/scrap/CO2-intensity
    setup.
    """
    default_supply = (f"_{ms.REGION_SET}_{ms.GREY_SUPPLY_SOURCE_DEFAULT.replace('_', '-')}"
                      f"{'-scrap' if include_scrap else ''}")
    raw = load_raw_future_inputs(grey_supply_source=ms.GREY_SUPPLY_SOURCE_DEFAULT, region_set=ms.REGION_SET,
                                 include_scrap=include_scrap)
    # Same selection as run_climate_club.py's build_base_drivers call.
    grey_ef = raw.grey_ef_3tech if include_scrap else raw.grey_ef
    scrap_ef = raw.scrap_ef if include_scrap else None
    if not grey_ef:
        raise RuntimeError("No Steel-IQ emission factors loaded for the default grey supply source.")
    c_dir = club_cache.cache_dir(MODEL_VARIANT)
    world: dict[str, float] = {}

    def world_co2(key: str) -> float:
        if key not in world:
            if f"{default_supply}_" not in key and f"{default_supply}_cbam-" not in key:
                raise ValueError(f"State {key} is not on the default supply setup ({default_supply}).")
            with open(club_cache._fs_path(c_dir / f"climate_club_cache_{key}.pkl"), "rb") as fh:
                result = pickle.load(fh)["result"]
            regions = sorted(result["qsc_e"]["region"].unique())
            payoffs = compute_regional_payoffs(result, regions, emission_factor=grey_ef,
                                               emission_factor_scrap=scrap_ef)
            world[key] = sum(p["co2_emissions"] for p in payoffs.values())
        return world[key]

    for game in data.values():
        base = world_co2(game["keys"][0])
        game["co2"] = [world_co2(k) - base for k in game["keys"]]


TITLE = ""  # set in main(): CBAM setting (+ decision tolerance) of the runs shown
HBI_TAG = ""  # set in main(): ms.hbi_market_key_tag of the runs (--hbi-market), "" without
SCRAP_CAP = None  # set in main(): True/False for --include-scrap runs (--scrap-cap), None otherwise


def basis_title(fig, basis: str, fontsize: float):
    """Top-left figure title naming the CBAM setting (and any decision tolerance) of the runs."""
    fig.text(0.01, 0.99, (TITLE or ms.cbam_basis_title(basis)).replace("CO2", "CO$_2$"), ha="left", va="top",
             fontsize=fontsize, fontweight="bold")


def draw_panel(ax, reg: dict, x_max: int, s: dict, is_anchor: bool):
    for x in range(0, x_max + 1):
        ax.axvline(x, color=C_GRID, lw=s["grid_lw"], zorder=0)
    ax.axhline(0.0, color=C_GRID, lw=s["grid_lw"], zorder=0)

    actual = reg["actual"]
    for o in reg["options"]:
        t = o["step"]
        y0 = actual[t - 1]
        for val, is_in in ((o["out"], False), (o["in"], True)):
            taken = is_in == o["chose_in"]
            ax.plot([t - 1, t], [y0, val], color=C_IN if is_in else C_OUT,
                    ls="--" if taken else ":", lw=s["opt_lw"], zorder=2)
            ax.plot(t, val, ls="none", marker="o" if is_in else "x", color=C_IN if is_in else C_OUT,
                    ms=s["ms"], mew=s["mew"], zorder=3)

    xs = list(range(len(actual)))
    ax.plot(xs, actual, color=C_ACTUAL, lw=s["act_lw"], zorder=4)
    for x, (y, m) in enumerate(zip(actual, reg["member"])):
        if x == 0 and not reg.get("mark_start"):  # empty start: nothing to mark at step 0
            continue
        ax.plot(x, y, ls="none", marker="o" if m else "x", color=C_ACTUAL,
                ms=s["ms"], mew=s["mew"], zorder=5)

    # A little headroom so markers on the edge aren't clipped; flat panels get a band.
    ys = actual + [v for o in reg["options"] for v in (o["in"], o["out"])]
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.12 if hi > lo else (abs(hi) * 0.1 or 1.0)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-0.3, x_max + 0.3)
    ax.set_yticks([])

    final_member = reg["member"][-1] or is_anchor
    for sp in ax.spines.values():
        sp.set_linewidth(s["frame_bold"] if final_member else s["frame"])


def draw_co2_panel(ax, co2: list, x_max: int, s: dict):
    for x in range(0, x_max + 1):
        ax.axvline(x, color=C_GRID, lw=s["grid_lw"], zorder=0)
    ax.axhline(0.0, color=C_GRID, lw=s["grid_lw"], zorder=0)
    xs = list(range(len(co2)))
    ax.plot(xs, co2, color=C_ACTUAL, lw=s["act_lw"], marker="D", ms=s["ms"] * 0.8, zorder=4)
    lo, hi = min(co2 + [0.0]), max(co2 + [0.0])
    pad = (hi - lo) * 0.15 if hi > lo else 1.0
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-0.3, x_max + 0.3)
    ax.set_yticks([])
    final = co2[-1]
    ax.text(0.96, 0.92 if final <= 0 else 0.08, f"{final:+.0f} Mt", transform=ax.transAxes,
            ha="right", va="top" if final <= 0 else "bottom", fontsize=s["region_fs"], zorder=6)
    for sp in ax.spines.values():
        sp.set_linewidth(s["frame"])


def draw_grid(fig, data: dict, setups: list, regions: list, x_max: int, s: dict, rect: tuple):
    """Draw the region x (setup, game) grid into `rect` = (left, bottom, right, top)."""
    left, bottom, right, top = rect
    outer = GridSpec(1, len(setups), figure=fig, left=left, right=right, bottom=bottom, top=top,
                     wspace=s["group_gap"])
    for g, (setup, setup_label) in enumerate(setups):
        # Region rows, a thin spacer, then the world-CO2 row.
        n = len(regions)
        inner = GridSpecFromSubplotSpec(n + 2, len(GAMES), subplot_spec=outer[0, g],
                                        wspace=s["wspace"], hspace=s["hspace"],
                                        height_ratios=[1.0] * n + [0.25, 1.0])
        for c, (tag, _, game_label) in enumerate(GAMES):
            game = data[(setup, tag)]
            for r_i, region in enumerate(regions):
                ax = fig.add_subplot(inner[r_i, c])
                draw_panel(ax, game["regions"][region], x_max, s, region == ANCHOR)
                ax.tick_params(axis="x", labelsize=s["tick_fs"], length=s["tick_len"], pad=1,
                               width=s["frame"])
                ax.set_xticks(range(0, x_max + 1))
                ax.set_xticklabels([])
                if c == 0:  # region names left of each setup group, clear of the data
                    ax.set_ylabel(region, rotation=0, ha="right", va="center",
                                  fontsize=s["region_fs"], labelpad=s["region_pad"])
                if r_i == 0:
                    ax.set_title(game_label, fontsize=s["game_fs"], pad=s["title_pad"])
            ax = fig.add_subplot(inner[n + 1, c])
            draw_co2_panel(ax, game["co2"], x_max, s)
            ax.set_xticks(range(0, x_max + 1))
            ax.tick_params(axis="x", labelsize=s["tick_fs"], length=s["tick_len"], pad=1, width=s["frame"])
            if c == 0:
                ax.set_ylabel(CO2_ROW_LABEL, rotation=0, ha="right", va="center",
                              fontsize=s["region_fs"], labelpad=s["region_pad"])
        # Setup header spanning its sub-columns.
        pos = outer[0, g].get_position(fig)
        fig.text((pos.x0 + pos.x1) / 2, top + s["setup_dy"], setup_label, ha="center", va="bottom",
                 fontsize=s["setup_fs"], fontweight="bold")
    fig.text((left + right) / 2, bottom - s["xlabel_dy"], "Decision step in the coalition-building process "
             "(join phase, leave phase, ...)", ha="center", va="top", fontsize=s["label_fs"])
    fig.text(left - s["ylabel_dx"], (bottom + top) / 2, "Payoff change (regions) and world CO$_2$ change "
             "(last row), relative to each game's starting state", ha="right", va="center",
             rotation=90, fontsize=s["label_fs"])


def legend_handles(s: dict):
    return [
        Line2D([], [], ls="none", marker="x", color=C_OUT, ms=s["leg_ms"], label="Stay out / leave (expected)"),
        Line2D([], [], ls="none", marker="o", color=C_IN, ms=s["leg_ms"], label="Join / stay in (expected)"),
        Line2D([], [], ls="none", marker="x", color=C_ACTUAL, ms=s["leg_ms"], label="Outside the club (actual)"),
        Line2D([], [], ls="none", marker="o", color=C_ACTUAL, ms=s["leg_ms"], label="Club member (actual)"),
        Line2D([], [], ls=":", color="#555555", lw=1.2, label="Expected outcome, option not taken"),
        Line2D([], [], ls="--", color="#555555", lw=1.2, label="Expected outcome, option taken"),
        Line2D([], [], ls="-", color=C_ACTUAL, lw=1.4, label="Actual outcome (given all decisions)"),
        Line2D([], [], ls="-", color=C_ACTUAL, lw=1.4, marker="D", ms=s["leg_ms"] * 0.8,
               label="World CO$_2$ change (last row; final change in Mt)"),
        Line2D([], [], ls="-", color="#ffffff", lw=0, label="Bold frame: member at the end\n(EUR = anchor, always in)"),
    ]


STYLE_BASE = dict(grid_lw=0.4, opt_lw=0.9, act_lw=1.2, ms=4.0, mew=1.0, frame=0.5, frame_bold=1.8,
                  wspace=0.12, hspace=0.12, group_gap=0.09, tick_fs=6, tick_len=2, region_fs=6,
                  game_fs=7, setup_fs=10, label_fs=9, title_pad=3, setup_dy=0.045, xlabel_dy=0.03,
                  ylabel_dx=0.022, leg_ms=6, leg_fs=8, region_pad=3)


def style(**over):
    return {**STYLE_BASE, **over}


def png_figure(data, regions, x_max, basis):
    """1) One high-resolution figure, all setup x game columns, one row per region (+ world CO2)."""
    s = style(group_gap=0.10)
    n_cols = len(SETUPS) * len(GAMES)
    height = 15 * max(1.0, (len(regions) + 2) / 14)
    if n_cols >= 12:
        fig = plt.figure(figsize=(30 * max(1.0, n_cols / 24), height))
        basis_title(fig, basis, s["setup_fs"] + 2)
        draw_grid(fig, data, SETUPS, regions, x_max, s, rect=(0.045, 0.07, 0.855, 0.90))
        fig.legend(handles=legend_handles(s), loc="center left", bbox_to_anchor=(0.865, 0.5),
                   fontsize=s["leg_fs"] + 2, frameon=False, title="Policy option / outcome",
                   title_fontsize=s["leg_fs"] + 3, alignment="left")
        return fig
    # Few columns (e.g. one payoff, several starting clubs): narrow figure, legend below.
    s = style(group_gap=0.25)
    fig = plt.figure(figsize=(4 + 2.2 * n_cols, height))
    basis_title(fig, basis, s["setup_fs"] + 1)
    draw_grid(fig, data, SETUPS, regions, x_max, s, rect=(0.12, 0.13, 0.98, 0.90))
    fig.legend(handles=legend_handles(s), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
               fontsize=s["leg_fs"] + 1, frameon=False)
    return fig


def a4_landscape_figure(data, regions, x_max, basis):
    """2) The full grid on one landscape A4 page (297 x 210 mm)."""
    s = style(grid_lw=0.2, opt_lw=0.35, act_lw=0.5, ms=1.2, mew=0.35, frame=0.25, frame_bold=0.8,
              wspace=0.10, hspace=0.10, group_gap=0.10, tick_fs=2.8, tick_len=0.8, region_fs=2.8,
              game_fs=3.0, setup_fs=5.5, label_fs=5, title_pad=1, setup_dy=0.035, xlabel_dy=0.022,
              ylabel_dx=0.02, leg_ms=3, leg_fs=4.5, region_pad=1.5)
    fig = plt.figure(figsize=(297 / 25.4, 210 / 25.4))
    basis_title(fig, basis, s["setup_fs"] + 1)
    draw_grid(fig, data, SETUPS, regions, x_max, s, rect=(0.05, 0.10, 0.99, 0.915))
    fig.legend(handles=legend_handles(s), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4,
               fontsize=s["leg_fs"], frameon=False)
    return fig


def a4_portrait_figures(data, regions, x_max, basis):
    """3) Portrait A4 pages (210 x 297 mm), as many setups per page as fit 12 columns."""
    s = style(grid_lw=0.25, opt_lw=0.5, act_lw=0.7, ms=1.8, mew=0.5, frame=0.3, frame_bold=1.0,
              wspace=0.12, hspace=0.12, group_gap=0.12, tick_fs=3.8, tick_len=1, region_fs=3.8,
              game_fs=4.2, setup_fs=7, label_fs=6, title_pad=1.5, setup_dy=0.025, xlabel_dy=0.015,
              ylabel_dx=0.035, leg_ms=4, leg_fs=5.5, region_pad=2)
    figs = []
    per_page = max(1, 12 // len(GAMES))
    pages = [SETUPS[i:i + per_page] for i in range(0, len(SETUPS), per_page)]
    for page, setups in enumerate(pages, start=1):
        fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
        basis_title(fig, basis, s["setup_fs"])
        draw_grid(fig, data, setups, regions, x_max, s, rect=(0.09, 0.08, 0.98, 0.93))
        fig.legend(handles=legend_handles(s), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                   fontsize=s["leg_fs"], frameon=False)
        if len(pages) > 1:
            fig.text(0.98, 0.985, f"Page {page}/{len(pages)}", ha="right", va="top", fontsize=s["leg_fs"])
        figs.append(fig)
    return figs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300).")
    parser.add_argument("--cbam-basis", dest="cbam_basis", choices=ms.CBAM_BASES, default=ms.CBAM_BASIS_DEFAULT,
                        help="CBAM basis of the runs to plot; selects the input/output folder "
                             f"(default: {ms.CBAM_BASIS_DEFAULT}).")
    parser.add_argument("--calib-price-basis", dest="calib_price_basis", choices=ms.CALIB_PRICE_BASES,
                        default=ms.CALIB_PRICE_BASIS_DEFAULT,
                        help="Calibration price basis of the runs to plot (run_climate_club.py "
                             "--calib-price-basis); every basis but unit_value reads/writes "
                             f"policy_setups<cbam tag>_pb-<basis>/ (default: {ms.CALIB_PRICE_BASIS_DEFAULT}).")
    parser.add_argument("--price-wedge-path", dest="price_wedge_path", default=ms.PRICE_WEDGE_PATH_DEFAULT,
                        help="Wedge path of 'mix_adjusted' runs (default: constant).")
    parser.add_argument("--region-set", dest="region_set", choices=ms.REGION_SETS, default=ms.REGION_SET,
                        help="Region set of the runs to plot (run_climate_club.py --region-set); a "
                             "non-REMIND set reads/writes policy_setups<cbam tag>_<set><price tag>/ "
                             f"(default: {ms.REGION_SET}).")
    parser.add_argument("--setups-folder", default=None, metavar="FOLDER",
                        help="Read/write this folder (under climate_club/) instead of the one derived "
                             "from --cbam-basis/--calib-price-basis/--region-set, e.g. "
                             "policy_setups_mixcal/baseline. The calibration price basis still guards the "
                             "runs' cache keys.")
    parser.add_argument("--setups", default=None,
                        help="Column groups to show instead of the four policy setups: comma-separated "
                             "SUBFOLDER=Label pairs under --setups-folder, e.g. "
                             "'eur_only=EUR only,all_in=All in' (default: the four policy setups).")
    parser.add_argument("--games", default=None,
                        help="Comma-separated payoff games to show, in the fixed order "
                             f"{','.join(g[0] for g in ALL_GAMES)} (default: all).")
    parser.add_argument("--cbam-import-weight", dest="cbam_import_weight", type=float, default=0.0,
                        help="CBAM blend weight of the runs (run_climate_club.py --cbam-import-weight).")
    parser.add_argument("--cbam-rebate-import-weight", dest="cbam_rebate_import_weight", type=float,
                        default=None, help="Export-rebate blend weight of the runs (default: = CBAM weight).")
    parser.add_argument("--cbam-blend-basis", dest="cbam_blend_basis", choices=ms.CBAM_BLEND_BASES,
                        default=ms.CBAM_BLEND_BASIS_DEFAULT, help="Blend basis of the runs.")
    parser.add_argument("--include-scrap", action="store_true",
                        help="Plot runs made with run_climate_club.py --include-scrap (scrap-EAF as a third "
                             "technology): World CO2 uses their emission factors and only their states. "
                             "Pass their folder with --setups-folder.")
    parser.add_argument(
        "--hbi-market",
        action="store_true",
        help="Plot runs made with run_climate_club.py --hbi-market (with the same "
        "--hbi-import-surcharge / --hbi-sigma-dom / --hbi-sigma-imp / --hbi-alpha "
        "as the runs).",
    )
    parser.add_argument("--hbi-import-surcharge", type=float, default=ms.HBI_IMPORT_SURCHARGE_DEFAULT)
    parser.add_argument("--hbi-sigma-dom", type=float, default=None)
    parser.add_argument("--hbi-sigma-imp", type=float, default=None)
    parser.add_argument("--hbi-alpha", choices=ms.HBI_ALPHA_MODES, default="equal")
    parser.add_argument(
        "--scrap-cap",
        action=argparse.BooleanOptionalAction,
        default=ms.SCRAP_CAP,
        help="With --include-scrap: plot runs with (default) or without "
        "(--no-scrap-cap) the global scrap cap (run_climate_club.py --scrap-cap).",
    )
    parser.add_argument("--preview-dir", default=None,
                        help="Also save PNG previews of the A4 pages here (for checking the layout).")
    args = parser.parse_args(argv)
    price_tag = ms.calib_price_key_tag(args.calib_price_basis, args.price_wedge_path)
    ms.REGION_SET = args.region_set   # attach_world_co2 reads the emission factors of this set
    global GAMES, TITLE, HBI_TAG, SETUPS, SCRAP_CAP
    SCRAP_CAP = args.scrap_cap if args.include_scrap else None
    if args.setups:
        SETUPS = [tuple(part.split("=", 1)) if "=" in part else (part, part)
                  for part in args.setups.split(",")]
    HBI_TAG = ms.hbi_market_key_tag(
        args.hbi_market,
        args.hbi_import_surcharge,
        args.hbi_sigma_dom,
        args.hbi_sigma_imp,
        args.hbi_alpha,
    )
    GAMES = select_games(args.games.split(",") if args.games else None)
    w = args.cbam_import_weight
    w_r = w if args.cbam_rebate_import_weight is None else args.cbam_rebate_import_weight
    cbam_tag = ms.cbam_key_tag(args.cbam_basis, w, w_r, args.cbam_blend_basis)

    club_dir = ms.model_output_root(MODEL_VARIANT) / "future" / "climate_club"
    folder = args.setups_folder or setups_folder(args.cbam_basis, price_tag, args.region_set)
    out_dir = club_dir / folder / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_all(club_dir, args.cbam_basis, price_tag, args.region_set, folder, cbam_tag)
    TITLE = ms.cbam_basis_title(args.cbam_basis, w, w_r, args.cbam_blend_basis)
    tolerances = {g["in_tolerance"] for g in data.values()}
    if len(tolerances) > 1:
        raise ValueError(f"Runs in {folder} mix decision tolerances {sorted(tolerances)}.")
    if tolerances != {0.0}:
        TITLE += f" -- joining / staying in accepted up to {next(iter(tolerances)):.0%} worse"
    if args.include_scrap:
        TITLE += " -- green-grey-scrap (fossil, scrap-EAF, RES)"
        TITLE += ", global scrap cap" if args.scrap_cap else ", no scrap cap"
    if args.hbi_market:
        TITLE += " -- HBI market"
    if len(GAMES) == 1:
        TITLE += f" -- payoff: {GAMES[0][2].split(') ', 1)[1].replace(chr(10), ' ').lower()}"
    attach_world_co2(data, include_scrap=args.include_scrap)
    regions = sorted(next(iter(data.values()))["regions"])
    regions = [ANCHOR] + [r for r in regions if r != ANCHOR]
    x_max = max(g["n_steps"] for g in data.values())
    for (setup, tag), g in data.items():
        print(f"  {setup:16s} {tag:5s} {g['n_steps']} step(s)  <- {g['file']}")
    preview = Path(args.preview_dir) if args.preview_dir else None
    if preview:
        preview.mkdir(parents=True, exist_ok=True)

    fig = png_figure(data, regions, x_max, args.cbam_basis)
    png = out_dir / f"coalition_grid_{len(SETUPS) * len(GAMES)}x{len(regions)}.png"
    fig.savefig(png, dpi=args.dpi)
    plt.close(fig)
    print(f"Wrote {png}")

    fig = a4_landscape_figure(data, regions, x_max, args.cbam_basis)
    pdf_land = out_dir / "coalition_grid_A4_landscape.pdf"
    fig.savefig(pdf_land)
    if preview:
        fig.savefig(preview / "A4_landscape.png", dpi=250)
    plt.close(fig)
    print(f"Wrote {pdf_land}")

    pdf_port = out_dir / "coalition_grid_A4_portrait.pdf"
    with PdfPages(pdf_port) as pdf:
        for page, fig in enumerate(a4_portrait_figures(data, regions, x_max, args.cbam_basis), start=1):
            pdf.savefig(fig)
            if preview:
                fig.savefig(preview / f"A4_portrait_p{page}.png", dpi=250)
            plt.close(fig)
    print(f"Wrote {pdf_port}")


if __name__ == "__main__":
    main()
