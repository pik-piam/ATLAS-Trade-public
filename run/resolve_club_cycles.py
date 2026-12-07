"""
resolve_club_cycles.py -- apply the loop rule to climate-club games that already ran
====================================================================================

Since 2026-11-15 a climate-club game that stops in a loop of several states ends in the
loop's state with the lowest world steel CO2 emissions (src/club/club_cycle.py); before,
it ended wherever the loop was cut. This script brings the summaries of earlier runs in
line, without re-running anything: it replays each game's state sequence from its
trajectory (the resulting_state_key of every phase), looks up each loop state's world CO2
in cache/payoff_components.parquet (solver co2_emissions summed over all regions), and
rewrites the summary JSON:

    final_members (+ final_policies)   the loop's lowest-CO2 state
    loop_cut_members (+ _policies)     where the game stopped (the old final state)
    end                                "cycle"
    cycle_resolution                   "lowest_co2", or "loop_cut_no_co2" if a loop state
                                       has no emissions (final state then unchanged)
    cycle_states                       every loop state with its world CO2 (Mt/yr)
    cycle_resolved_by                  this script and the date

Trajectories are not touched (they record the game as played). Summaries that already
have an "end" field (written by the games themselves since 2026-11-15, or by an earlier
run of this script) are skipped, as are settled games and games that hit --rounds.
Run run/rebuild_payoff_components.py first if the payoff table may be missing states.

How to run
    python run/resolve_club_cycles.py --membership-grids --dry-run   # only the grid figures' games
    python run/resolve_club_cycles.py --dry-run     # list what would change
    python run/resolve_club_cycles.py               # rewrite the summaries
    python run/resolve_club_cycles.py --folder policy_setups_hbi-sd10-si10_pb-mixw
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from club import club_cycle  # noqa: E402

CLUB_DIR = ROOT / "outputs" / "output_no_cet" / "future" / "climate_club"


def _empty_club_key(key: str) -> str:
    """Cache key of the empty-club state in the same game context (as the coalition grid)."""
    return re.sub(r"_(IN-[A-Za-z-]+|members-[0-9a-f]{8})$", "_IN-none", key)


def membership_history(traj: pd.DataFrame, summary: dict) -> list[tuple[str, str]]:
    """(phase, state key) after every phase, as run_climate_club_game tracked it. A phase
    without rows (nobody to ask) leaves the state unchanged."""
    initial = summary.get("initial_state_key") or _empty_club_key(traj["resulting_state_key"].iloc[0])
    keys = {(r, d): k for (r, d), k in
            traj.groupby(["round", "decision_type"], sort=False)["resulting_state_key"].first().items()}
    history = [("leave", initial)]
    seen = set(history)
    for rnd in range(int(summary.get("rounds_run") or traj["round"].max() + 1)):
        for phase, dtype in (("join", "join_eval"), ("leave", "leave_eval")):
            entry = (phase, keys.get((rnd, dtype), history[-1][1]))
            history.append(entry)
            if entry in seen:
                return history
            seen.add(entry)
    return history


def policy_history(traj: pd.DataFrame, summary: dict) -> list[tuple[str, str]]:
    keys = traj.groupby("round", sort=True)["resulting_state_key"].first()
    return [("round", summary["initial_state_key"])] + [("round", k) for k in keys]


def _policies_dict(describe: str, prices: list[float]) -> dict:
    """'BRA:p120cr USA:p161.379cr' -> final_policies dict, prices snapped to the ladder."""
    out = {}
    for item in (describe or "").split():
        if item == "(none)":
            continue
        region, tag = item.split(":")
        m = re.fullmatch(r"p([0-9.e+-]+)(c?)(r?)", tag)
        price = float(m.group(1))
        if prices:
            near = min(prices, key=lambda q: abs(q - price))
            price = near if abs(near - price) < 0.01 else price
        out[region] = {"price": price, "cbam": bool(m.group(2)), "rebate": bool(m.group(3))}
    return out


def membership_grid_summaries() -> list[Path]:
    """The summaries behind the membership-grid figures: for REMIND and ATLAS, the setups grid
    (quantity game as prod and as prodh) and the CO2-price grids (gg, ggs) -- the run that
    plot_climate_club_membership_grid.py picks for each cell (latest finished, empty start)."""
    sys.path.insert(0, str(ROOT / "run"))
    import plot_climate_club_membership_grid as grid

    paths: set[Path] = set()
    for region_set, setups in grid.SETUPS_BY_REGION_SET.items():
        configs = [(setups, grid.PAYOFFS, "prod"), (setups, grid.PAYOFFS, "prodh")]
        configs += [(grid.co2price_setups(region_set, m), grid.CO2PRICE_PAYOFFS, "prodh") for m in grid.CO2PRICE_MODELS]
        for setup_list, payoffs, hbi_prod_tag in configs:
            for setup in setup_list:
                for policy in grid.POLICIES:
                    for tag, _, _ in payoffs:
                        run_tag = (grid.PROD_INCL_HBI[0] if tag == "prod" and setup.hbi and hbi_prod_tag == "prodh"
                                   else tag)
                        path = grid.latest_finished_run(CLUB_DIR / setup.folder / policy[0], run_tag)
                        if path is not None:
                            paths.add(path.with_name(path.stem + "_summary.json"))
    return sorted(paths)


def _restore_loop_cut(summary: dict) -> None:
    """Undo an earlier run of this script on one summary (for --redo)."""
    summary["final_members"] = summary.pop("loop_cut_members")
    if summary.get("game", "membership") != "membership":
        prices = list(summary.get("price_ladder") or []) + [summary["anchor_policy"]["price"]]
        summary["final_policies"] = _policies_dict(summary["states_by_round"][-1], prices)
        summary.pop("loop_cut_policies", None)
    for field in ("end", "cycle_resolution", "cycle_states", "cycle_resolved_by"):
        summary.pop(field, None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default=None, help="Only games under this climate_club subfolder.")
    parser.add_argument("--membership-grids", action="store_true",
                        help="Only the games shown in the membership-grid figures (REMIND and ATLAS; setups "
                             "and CO2-price grids; the run each cell uses).")
    parser.add_argument("--redo", action="store_true",
                        help="Resolve again summaries this script already rewrote (restores the loop-cut "
                             "state first); games that wrote their own 'end' field are never touched.")
    parser.add_argument("--dry-run", action="store_true", help="Report, do not write.")
    args = parser.parse_args(argv)

    table = pd.read_parquet(CLUB_DIR / "cache" / "payoff_components.parquet",
                            columns=["cache_key", "club_members", "club_policies", "region", "co2_emissions"])
    table = table.drop_duplicates(["cache_key", "region"], keep="last")
    co2_by_key = table.groupby("cache_key")["co2_emissions"].apply(
        lambda s: float(s.sum()) if s.notna().all() else float("nan")).to_dict()
    first = table.groupby("cache_key").first()
    members_by_key = first["club_members"].fillna("").to_dict()

    base = CLUB_DIR / args.folder if args.folder else CLUB_DIR
    summaries = membership_grid_summaries() if args.membership_grids else sorted(base.rglob("trajectory_*_summary.json"))
    if args.membership_grids and args.folder:
        summaries = [p for p in summaries if base in p.parents]
    counts = {"cycle": 0, "settled": 0, "round_limit": 0, "skipped": 0, "unresolved": 0}
    for summary_path in summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        traj_path = summary_path.with_name(summary_path.name.replace("_summary.json", ".parquet"))
        if args.redo and "cycle_resolved_by" in summary:
            _restore_loop_cut(summary)
        if "end" in summary or not traj_path.exists():
            counts["skipped"] += 1
            continue
        traj = pd.read_parquet(traj_path)
        if traj.empty:
            counts["skipped"] += 1
            continue
        policy_game = summary.get("game", "membership") != "membership"
        history = (policy_history if policy_game else membership_history)(traj, summary)
        ending = club_cycle.resolve(history, co2_by_key)
        counts[ending["end"]] += 1
        if ending["end"] != "cycle":
            continue
        if ending["resolution"] != "lowest_co2":
            counts["unresolved"] += 1
        if policy_game:
            # The policy games record every state they passed through (states_by_round[i] is
            # the state after history[i]); that is exact, unlike the payoff table, which has no
            # policy string for some states.
            desc_by_key = dict(zip((k for _, k in history), summary["states_by_round"]))
            policies = desc_by_key.__getitem__
            members = lambda k: sorted(x.split(":")[0] for x in policies(k).split() if x != "(none)")  # noqa: E731
        else:
            members = lambda k: sorted(filter(None, members_by_key.get(k, "").split(",")))  # noqa: E731
        final, cut = ending["final_key"], ending["cut_key"]
        rel = summary_path.relative_to(CLUB_DIR)
        print(f"{rel}\n    {len(ending['cycle_states'])}-state loop; cut at {members(cut)}"
              f"\n    -> {members(final)}" + ("" if ending["resolution"] == "lowest_co2" else "  (no CO2: unchanged)"))
        summary["loop_cut_members"] = summary.get("final_members")
        summary["final_members"] = members(final)
        summary["end"] = "cycle"
        summary["cycle_resolution"] = ending["resolution"]
        states = []
        for key, co2 in ending["cycle_states"]:
            st = {"members": members(key), "world_co2_mt": co2}
            if policy_game:
                st["policies"] = policies(key)
            states.append(st)
        summary["cycle_states"] = states
        if policy_game:
            prices = list(summary.get("price_ladder") or []) + [summary["anchor_policy"]["price"]]
            summary["loop_cut_policies"] = policies(cut)
            summary["final_policies"] = _policies_dict(policies(final), prices)
        summary["cycle_resolved_by"] = f"run/resolve_club_cycles.py {date.today().isoformat()}"
        if not args.dry_run:
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nLoops: {counts['cycle']} ({counts['unresolved']} without CO2, left as cut); "
          f"settled: {counts['settled']}; round limit: {counts['round_limit']}; "
          f"skipped (already resolved / no trajectory): {counts['skipped']}"
          + ("  [dry run: nothing written]" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
