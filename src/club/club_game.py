"""The climate-club ABM round loop.

Ties together club_state (state representation), club_policy (state -> drivers),
club_cache (cached solves), club_payoff (solve -> payoff indicators), and
club_decision (indicators + DecisionCriteria -> join/leave choice) into the myopic
round loop described in docs/climate_club_guide.md.

Each round has two phases, both evaluated against a single status-quo snapshot
(the point of "myopic": regions don't try to anticipate each other's simultaneous
moves within a round):
    1. Join phase: every non-member candidate region compares its payoff if it
       joined vs. the current status quo.
    2. Leave phase: every current member compares staying in vs. leaving, against
       the status quo *after* this round's joins are committed.

A game that stops in a loop of several states ends in the loop's state with the lowest
world steel CO2 emissions (club_cycle.resolve); the state where the loop was cut is kept
in the result and summary as loop_cut_members.

`decision == True` always means "the region chooses the IN state" for both phases
(join, or stay in) -- a deliberately symmetric convention so trajectory rows read
the same way regardless of phase.
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

import pandas as pd

from club import club_cycle
from club.club_cache import (
    build_cache_key, get_git_commit_hash, run_or_load_solve, supply_tag, upsert_payoff_components,
)
from club.club_decision import DecisionCriteria, DecisionRule, evaluate_decision
from club.club_payoff import compute_regional_payoffs
from club.club_policy import build_club_drivers
from club.club_state import ClubState


def _default_run_id(criteria: DecisionCriteria) -> str:
    from config import model_settings as ms
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    commit = get_git_commit_hash(ms.BASE_DIR) or "nogit"
    return f"{ts}_{commit}_{criteria.tag()}"


def run_climate_club_game(
    *, year: int, regions: list[str], candidate_regions: list[str], params, base_drivers: dict,
    eur_carbon_price: float, carbon_price_bound: str, variant: str, scenario: str,
    calib_year: str, elasticities: dict, initial_state: ClubState, decision_rule: DecisionRule,
    rounds: int, seed: int | None = None, full_cache: bool = False,
    run_id: str | None = None, trajectory_dir: str | Path | None = None,
    criteria: DecisionCriteria | None = None,
) -> dict:
    """Run the myopic climate-club ABM for up to `rounds` join/leave rounds.

    Stops early if a club-membership state recurs at the same point of a round (after a
    join phase, or after a leave phase) -- a fixed point or a cycle -- tracked purely by
    the sorted member set, since the lever bundle is fixed for the whole game. If the
    recurrence closes a loop of several states, the game ends in the loop state with the
    lowest world steel CO2 emissions (club_cycle).
    `initial_state` may already have members (the status quo): they are asked in every
    leave phase like any other member. EUR is the fixed anchor and never decides.

    `criteria` selects which payoff indicators drive each decision and how they
    combine (default: DecisionCriteria(), i.e. the v1 single "total" payoff). It
    never enters a cache key: the solve cache (and payoff_components.parquet) is
    shared across every criteria choice.

    Returns
        dict with:
            "trajectory": list[dict] -- one row per (round, region, decision-type)
            "final_state": ClubState (a loop's lowest-CO2 state; see club_cycle)
            "end": "settled" | "cycle" | "round_limit"
            "loop_cut_state": ClubState -- where play stopped (= final_state unless a loop)
            "cycle_states": [(ClubState, world CO2 Mt/yr), ...] -- loop states (cycle only)
            "cycle_resolution": "lowest_co2" | "loop_cut_no_co2" | None
            "stopped_early": bool
            "cycle_at_round": int | None
            "rounds_run": int
            "run_id": str
            "trajectory_path" / "summary_path": Path (only if trajectory_dir given)
    """
    rng = random.Random(seed)
    criteria = criteria or DecisionCriteria()
    run_id = run_id or _default_run_id(criteria)
    # Curves are fixed for the whole game (club state only changes carbon prices/levers),
    # so the in-memory base_drivers curves are the ones every cached solve used -- this
    # is what makes producer_surplus computable from schema-1 cache files too.
    supply_curves_by_tech = base_drivers.get("supply_curves_by_tech") or None
    needs_curves = [i for i in ("producer_surplus", "welfare", "ps_plus_carbon_revenue") if i in criteria.indicators]
    if needs_curves and not supply_curves_by_tech:
        raise ValueError(f"The {needs_curves} indicator(s) need base_drivers['supply_curves_by_tech'].")

    def _solve(club_state: ClubState) -> dict:
        drivers = build_club_drivers(
            club_state, base_drivers=base_drivers, eur_carbon_price=eur_carbon_price,
            carbon_price_bound=carbon_price_bound, regions=regions,
        )
        return run_or_load_solve(
            year=year, regions=regions, params=params, drivers=drivers, elasticities=elasticities,
            variant=variant, club_state=club_state, scenario=scenario, calib_year=calib_year,
            carbon_price_bound=carbon_price_bound, full_cache=full_cache,
        )

    def _state_key(club_state: ClubState) -> str:
        return build_cache_key(
            variant=variant, year=year, scenario=scenario, calib_year=calib_year,
            elasticities=elasticities, carbon_price_bound=carbon_price_bound, club_state=club_state,
            supply=supply_tag(base_drivers),
        )

    # Payoffs per evaluated state, memoized by cache key: a state recurs often (the
    # status quo of one phase is a counterfactual of another), and every entry also
    # feeds payoff_components.parquet at the end of the run.
    payoffs_by_key: dict[str, dict] = {}
    members_by_key: dict[str, tuple[str, ...]] = {}

    def _payoffs(club_state: ClubState) -> dict:
        key = _state_key(club_state)
        if key not in payoffs_by_key:
            payoffs_by_key[key] = compute_regional_payoffs(
                _solve(club_state), regions, supply_curves_by_tech=supply_curves_by_tech,
                emission_factor=base_drivers.get("emission_factor"),
                emission_factor_scrap=base_drivers.get("emission_factor_scrap"),
                hbi_market=base_drivers.get("hbi_market"),
            )
            members_by_key[key] = club_state.sorted_members()
        return payoffs_by_key[key]

    def _decision_row(round_idx, region, decision_type, payoffs_in, payoffs_out) -> dict:
        evaluated = evaluate_decision(
            decision_rule, criteria, region, payoffs_in[region], payoffs_out[region], rng,
        )
        # payoff_in/out/diff: the first listed indicator, keeping v1's column meaning.
        first = criteria.indicators[0]
        return {
            "round": round_idx, "region": region, "decision_type": decision_type,
            "payoff_in": evaluated[f"{first}_in"], "payoff_out": evaluated[f"{first}_out"],
            "payoff_diff": evaluated[f"{first}_diff"],
            **evaluated,
        }

    state = initial_state
    initial_key = _state_key(initial_state)
    trajectory: list[dict] = []
    # Cycle / fixed-point detection per phase: a state only counts as recurring when it
    # comes back at the same point of the round (after a join phase, or after a leave
    # phase). A single shared set would stop a game that starts with members as soon as
    # its first join phase changes nothing -- before any member was asked to leave (e.g. a
    # start with every region in, where nobody is left to join).
    seen_after_join: set[tuple[str, ...]] = set()
    seen_after_leave = {state.sorted_members()}
    # The state after every phase, for the loop resolution (club_cycle).
    history: list[tuple[str, str]] = [("leave", initial_key)]
    state_by_key: dict[str, ClubState] = {initial_key: initial_state}
    stopped_early = False
    cycle_at_round = None
    rounds_run = 0

    for round_idx in range(rounds):
        rounds_run = round_idx + 1

        # --- Join phase: every non-member vs. the current status quo ---
        status_quo_payoffs = _payoffs(state)

        join_rows = []
        joiners = []
        for region in candidate_regions:
            if region in state.members:
                continue
            cf_payoffs = _payoffs(state.with_joined(region))
            row = _decision_row(round_idx, region, "join_eval", cf_payoffs, status_quo_payoffs)
            if row["decision"]:
                joiners.append(region)
            join_rows.append(row)

        for region in joiners:
            state = state.with_joined(region)
        joined_state_key = _state_key(state)
        history.append(("join", joined_state_key))
        state_by_key[joined_state_key] = state
        for row in join_rows:
            row["resulting_state_key"] = joined_state_key
        trajectory.extend(join_rows)

        state_tuple = state.sorted_members()
        if state_tuple in seen_after_join:
            stopped_early = True
            cycle_at_round = round_idx
            break
        seen_after_join.add(state_tuple)

        # --- Leave phase: every current member vs. the post-join status quo ---
        post_join_payoffs = _payoffs(state)

        leave_rows = []
        leavers = []
        for region in state.sorted_members():
            cf_payoffs = _payoffs(state.with_left(region))
            row = _decision_row(round_idx, region, "leave_eval", post_join_payoffs, cf_payoffs)
            if not row["decision"]:
                leavers.append(region)
            leave_rows.append(row)

        for region in leavers:
            state = state.with_left(region)
        left_state_key = _state_key(state)
        history.append(("leave", left_state_key))
        state_by_key[left_state_key] = state
        for row in leave_rows:
            row["resulting_state_key"] = left_state_key
        trajectory.extend(leave_rows)

        state_tuple = state.sorted_members()
        if state_tuple in seen_after_leave:
            stopped_early = True
            cycle_at_round = round_idx
            break
        seen_after_leave.add(state_tuple)

    ending = club_cycle.resolve(history, {k: club_cycle.world_co2(v) for k, v in payoffs_by_key.items()})
    if ending["end"] == "cycle" and ending["resolution"] == "loop_cut_no_co2":
        print("WARNING: the game ended in a loop, but not every loop state has CO2 emissions; "
              "keeping the state where the loop was cut.")
    result = {
        "trajectory": trajectory,
        "final_state": state_by_key[ending["final_key"]],
        "loop_cut_state": state,
        "end": ending["end"],
        "cycle_states": [(state_by_key[k], co2) for k, co2 in ending.get("cycle_states", [])],
        "cycle_resolution": ending.get("resolution"),
        "stopped_early": stopped_early,
        "cycle_at_round": cycle_at_round,
        "rounds_run": rounds_run,
        "run_id": run_id,
        "criteria": criteria,
        "decision_rule": decision_rule,
        "initial_state": initial_state,
        "initial_state_key": initial_key,
    }

    component_rows = [
        {"cache_key": key, "club_members": ",".join(members_by_key[key]), "region": region, **values}
        for key, by_region in payoffs_by_key.items()
        for region, values in by_region.items()
    ]
    result["payoff_components_path"] = upsert_payoff_components(variant, component_rows)

    if trajectory_dir is not None:
        result.update(_write_trajectory_outputs(result, Path(trajectory_dir), run_id))

    return result


def _write_trajectory_outputs(result: dict, trajectory_dir: Path, run_id: str) -> dict:
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    trajectory_path = trajectory_dir / f"trajectory_{run_id}.parquet"
    df = pd.DataFrame(result["trajectory"])
    df.to_parquet(trajectory_path, index=False)

    summary_path = trajectory_dir / f"trajectory_{run_id}_summary.json"
    summary = {
        "run_id": run_id,
        "final_members": list(result["final_state"].sorted_members()),
        "lever_flags": {
            "cbam_enabled": result["final_state"].cbam_enabled,
            "export_subsidy_enabled": result["final_state"].export_subsidy_enabled,
        },
        "rounds_run": result["rounds_run"],
        "stopped_early": result["stopped_early"],
        "cycle_at_round": result["cycle_at_round"],
        # How the game ended; for a loop, final_members is the loop's lowest-CO2 state and
        # loop_cut_members the state where play stopped (fields added 2026-11-15).
        **cycle_summary(result, lambda st: {"members": list(st.sorted_members())}),
        "decision_criteria": result["criteria"].as_dict(),
        # decision_rule (+ temperature for logit); absent in summaries written before 2026-11-12.
        **result["decision_rule"].describe(),
        "initial_members": list(result["initial_state"].sorted_members()),
        "initial_state_key": result["initial_state_key"],
    }
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return {"trajectory_path": trajectory_path, "summary_path": summary_path}


def cycle_summary(result: dict, describe) -> dict:
    """Summary fields on how a game ended; `describe(state)` -> dict for one state."""
    out = {"end": result["end"], "loop_cut_members": list(result["loop_cut_state"].sorted_members())}
    if result["end"] == "cycle":
        out["cycle_resolution"] = result["cycle_resolution"]
        out["cycle_states"] = [{**describe(st), "world_co2_mt": co2} for st, co2 in result["cycle_states"]]
    return out
