"""Per-region policy games: --game price, --game levers and --game price_levers.

Unlike the membership game (club_game.py: members adopt EUR's whole bundle, with a join
phase and then a leave phase), every member here has its own policy (club_state.PolicyState),
and each round is ONE simultaneous phase: every candidate region picks one option from a
short menu, all against the same status-quo snapshot, and all choices apply together.

    price game  (prices on a ladder, e.g. 20 < 60 < LOW < HIGH < MID < MAX at 2035)
        out:        stay out | join at EUR's price | join one step lower | one step higher
        in at p:    stay at p | one step lower | one step higher | leave
    levers game (price fixed at EUR's)
        out:        stay out | join with CBAM | with rebate only | with CBAM + rebate
        in:         stay | switch to either other lever set | leave
    price_levers game (both at once; prices on the ladder as in the price game)
        out:        stay out | join with any lever set at EUR's price or one step lower/higher
        in at p, L: stay | any lever set at p, one step lower or one step higher (price and
                    lever set may change in the same move) | leave

A member's price sets the CBAM it charges on imports (gap to the exporter's price) and the
rebate it pays on exports (gap to the destination's price); its levers are its own. Leaving
means no carbon policy at all (price 0, no CBAM, no rebate). EUR is the fixed anchor and
never decides.

A game that stops in a loop of several states ends in the loop's state with the lowest
world steel CO2 emissions (club_cycle.resolve, as in the membership game); the state where
the loop was cut is kept as loop_cut_members / loop_cut_policies.

Choosing among the options (DecisionCriteria as in the membership game):
    1. Every option is compared with staying put via club_decision.evaluate_decision. An
       option counts ("accepted") if the criteria favor it over staying -- joining vs.
       staying out and staying in vs. leaving exactly as in the membership game (so
       --in-tolerance still favors being in); a change of price or levers within the club
       without a tolerance.
    2. Among the accepted options the region takes the best on the first indicator
       (rule.choose: deterministic = highest; logit = softmax at --temperature). If none
       is accepted it stays put.
"""

from __future__ import annotations

import dataclasses
import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from club import club_cycle
from club.club_cache import (
    build_cache_key, get_git_commit_hash, run_or_load_solve, supply_tag, upsert_payoff_components,
)
from club.club_decision import DecisionCriteria, DecisionRule, evaluate_decision
from club.club_game import cycle_summary
from club.club_payoff import compute_regional_payoffs
from club.club_policy import build_policy_drivers
from club.club_state import PolicyState, RegionPolicy

GAMES = ("price", "levers", "price_levers")

# The lever sets a member can choose in the levers game. Price only (neither lever) is
# deliberately not an option.
LEVER_SETS = ((True, False), (False, True), (True, True))


def lever_label(cbam: bool, rebate: bool) -> str:
    return {(True, False): "cbam", (False, True): "rebate", (True, True): "cbam_rebate"}.get(
        (cbam, rebate), "none")


@dataclass(frozen=True)
class Option:
    """One choice on a region's menu: an action name and the policy it leads to (None = out)."""

    action: str
    policy: RegionPolicy | None


def _ladder_index(ladder: list[float], price: float) -> int:
    for k, p in enumerate(ladder):
        if abs(p - price) < 1e-9:
            return k
    raise ValueError(f"Price {price:g} is not on the price ladder {[f'{p:g}' for p in ladder]}.")


def options_for(game: str, region: str, state: PolicyState, ladder: list[float]) -> list[Option]:
    """The alternatives to staying put for `region` in `state` (staying put is implicit)."""
    anchor = state.anchor
    current = state.policy_of(region)
    if game == "price":
        if current is None:
            k0 = _ladder_index(ladder, anchor.price)
            opts = [Option("join", anchor)]
            if k0 > 0:
                opts.append(Option("join_lower", dataclasses.replace(anchor, price=ladder[k0 - 1])))
            if k0 + 1 < len(ladder):
                opts.append(Option("join_higher", dataclasses.replace(anchor, price=ladder[k0 + 1])))
            return opts
        k = _ladder_index(ladder, current.price)
        opts = []
        if k > 0:
            opts.append(Option("price_down", dataclasses.replace(current, price=ladder[k - 1])))
        if k + 1 < len(ladder):
            opts.append(Option("price_up", dataclasses.replace(current, price=ladder[k + 1])))
        return opts + [Option("leave", None)]
    if game == "levers":
        if current is None:
            return [Option(f"join_{lever_label(c, r)}", RegionPolicy(price=anchor.price, cbam=c, rebate=r))
                    for c, r in LEVER_SETS]
        opts = [Option(f"switch_{lever_label(c, r)}", RegionPolicy(price=current.price, cbam=c, rebate=r))
                for c, r in LEVER_SETS if (c, r) != (current.cbam, current.rebate)]
        return opts + [Option("leave", None)]
    if game == "price_levers":
        if current is None:
            k0 = _ladder_index(ladder, anchor.price)
            steps = [(k0, "")] + ([(k0 - 1, "_lower")] if k0 > 0 else []) +                     ([(k0 + 1, "_higher")] if k0 + 1 < len(ladder) else [])
            return [Option(f"join{suffix}_{lever_label(c, r)}", RegionPolicy(price=ladder[k], cbam=c, rebate=r))
                    for k, suffix in steps for c, r in LEVER_SETS]
        k = _ladder_index(ladder, current.price)
        steps = [(k, "")] + ([(k - 1, "price_down_")] if k > 0 else []) +                 ([(k + 1, "price_up_")] if k + 1 < len(ladder) else [])
        opts = [Option(f"{prefix or 'switch_'}{lever_label(c, r)}", RegionPolicy(price=ladder[j], cbam=c, rebate=r))
                for j, prefix in steps for c, r in LEVER_SETS
                if not (j == k and (c, r) == (current.cbam, current.rebate))]
        return opts + [Option("leave", None)]
    raise ValueError(f"Unknown game '{game}'. Use one of {GAMES}.")


def _policy_label(policy: RegionPolicy | None) -> str:
    return "out" if policy is None else policy.tag()


def run_policy_game(
    *, game: str, year: int, regions: list[str], candidate_regions: list[str], params, base_drivers: dict,
    anchor: RegionPolicy, carbon_price_bound: str, variant: str, scenario: str, calib_year: str,
    elasticities: dict, initial_state: PolicyState, decision_rule: DecisionRule, rounds: int,
    price_ladder: list[float] | None = None, seed: int | None = None, full_cache: bool = False,
    run_id: str | None = None, trajectory_dir: str | Path | None = None,
    criteria: DecisionCriteria | None = None,
) -> dict:
    """Run the price, levers or price_levers game for up to `rounds` simultaneous rounds.

    Stops early when a state recurs (a fixed point -- nobody moved -- or a cycle); a cycle
    of several states ends in its lowest-CO2 state (club_cycle).
    `price_ladder`: the sorted price levels (EUR/tCO2) of the price / price_levers game; it must contain
    the anchor's price. Returns the same keys as run_climate_club_game(), plus "game" and
    "states_by_round".
    """
    if game not in GAMES:
        raise ValueError(f"Unknown game '{game}'. Use one of {GAMES}.")
    ladder = sorted(price_ladder or [])
    if game in ("price", "price_levers"):
        if not ladder:
            raise ValueError(f"The {game} game needs a price_ladder.")
        _ladder_index(ladder, anchor.price)
    if initial_state.anchor != anchor:
        raise ValueError("initial_state.anchor must be the game's anchor policy.")
    rng = random.Random(seed)
    criteria = criteria or DecisionCriteria()
    # A change within the club (price or levers) is compared without the IN tolerance.
    criteria_within = dataclasses.replace(criteria, in_tolerance=0.0)
    first = criteria.indicators[0]
    if run_id is None:
        from config import model_settings as ms
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_id = f"{ts}_{get_git_commit_hash(ms.BASE_DIR) or 'nogit'}_{game}_{criteria.tag()}"
    supply_curves_by_tech = base_drivers.get("supply_curves_by_tech") or None
    needs_curves = [i for i in ("producer_surplus", "welfare", "ps_plus_carbon_revenue") if i in criteria.indicators]
    if needs_curves and not supply_curves_by_tech:
        raise ValueError(f"The {needs_curves} indicator(s) need base_drivers['supply_curves_by_tech'].")

    def _state_key(state: PolicyState) -> str:
        return build_cache_key(
            variant=variant, year=year, scenario=scenario, calib_year=calib_year,
            elasticities=elasticities, carbon_price_bound=carbon_price_bound, club_state=state,
            supply=supply_tag(base_drivers),
        )

    payoffs_by_key: dict[str, dict] = {}
    state_by_key: dict[str, PolicyState] = {}

    def _payoffs(state: PolicyState) -> dict:
        key = _state_key(state)
        if key not in payoffs_by_key:
            drivers = build_policy_drivers(state, base_drivers=base_drivers,
                                           carbon_price_bound=carbon_price_bound, regions=regions)
            solve = run_or_load_solve(
                year=year, regions=regions, params=params, drivers=drivers, elasticities=elasticities,
                variant=variant, club_state=state, scenario=scenario, calib_year=calib_year,
                carbon_price_bound=carbon_price_bound, full_cache=full_cache,
            )
            payoffs_by_key[key] = compute_regional_payoffs(
                solve, regions, supply_curves_by_tech=supply_curves_by_tech,
                emission_factor=base_drivers.get("emission_factor"),
                emission_factor_scrap=base_drivers.get("emission_factor_scrap"),
                hbi_market=base_drivers.get("hbi_market"),
            )
            state_by_key[key] = state
        return payoffs_by_key[key]

    def _evaluate(region, current, option, cur_payoffs, alt_payoffs) -> dict:
        cur, alt = cur_payoffs[region], alt_payoffs[region]
        if current is not None and option.policy is None:      # leave: staying in vs. leaving
            ev = evaluate_decision(decision_rule, criteria, region, cur, alt, rng)
            accepted = not ev["decision"]
        elif current is None:                                   # join vs. staying out
            ev = evaluate_decision(decision_rule, criteria, region, alt, cur, rng)
            accepted = ev["decision"]
        else:                                                   # change within the club
            ev = evaluate_decision(decision_rule, criteria_within, region, alt, cur, rng)
            accepted = ev["decision"]
        v_alt, v_cur = float(alt[first]), float(cur[first])
        diff = v_alt - v_cur
        score = diff / abs(v_cur) if (criteria.normalization == "relative" and v_cur != 0) else diff
        # {k}_in / {k}_out / probability / n_favoring_in follow evaluate_decision's IN-side
        # convention (for "leave": in = staying); payoff_alt/cur/diff are option vs. staying.
        ev = {k: v for k, v in ev.items() if k != "decision"}
        return {"accepted": bool(accepted), "score": score, "payoff_alt": v_alt, "payoff_cur": v_cur,
                "payoff_diff": diff, **ev}

    state = initial_state
    initial_key = _state_key(initial_state)
    trajectory: list[dict] = []
    states_by_round = [state.describe()]
    seen = {state}
    history: list[tuple[str, str]] = [("round", initial_key)]
    states_seen: dict[str, PolicyState] = {initial_key: initial_state}
    stopped_early = False
    cycle_at_round = None
    rounds_run = 0

    for round_idx in range(rounds):
        rounds_run = round_idx + 1
        status_quo = _payoffs(state)
        round_rows = []
        moves: dict[str, RegionPolicy | None] = {}
        for region in candidate_regions:
            current = state.policy_of(region)
            rows = []
            menu = options_for(game, region, state, ladder)
            for option in menu:
                alt_payoffs = _payoffs(state.with_policy(region, option.policy))
                rows.append({
                    "round": round_idx, "region": region, "decision_type": "option_eval",
                    "action": option.action, "policy_from": _policy_label(current),
                    "policy_to": _policy_label(option.policy),
                    **_evaluate(region, current, option, status_quo, alt_payoffs),
                    "chosen": False,
                })
            accepted = [r for r in rows if r["accepted"]]
            if accepted:
                pick = accepted[decision_rule.choose([r["score"] for r in accepted], rng)]
                pick["chosen"] = True
                moves[region] = next(o.policy for o in menu if o.action == pick["action"])
            round_rows.extend(rows)

        for region, policy in moves.items():
            state = state.with_policy(region, policy)
        resulting_key = _state_key(state)
        history.append(("round", resulting_key))
        states_seen.setdefault(resulting_key, state)
        for row in round_rows:
            row["resulting_state_key"] = resulting_key
        trajectory.extend(round_rows)
        states_by_round.append(state.describe())

        if state in seen:
            stopped_early = True
            cycle_at_round = round_idx
            break
        seen.add(state)

    ending = club_cycle.resolve(history, {k: club_cycle.world_co2(v) for k, v in payoffs_by_key.items()})
    if ending["end"] == "cycle" and ending["resolution"] == "loop_cut_no_co2":
        print("WARNING: the game ended in a loop, but not every loop state has CO2 emissions; "
              "keeping the state where the loop was cut.")
    result = {
        "game": game,
        "trajectory": trajectory,
        "final_state": states_seen[ending["final_key"]],
        "loop_cut_state": state,
        "end": ending["end"],
        "cycle_states": [(states_seen[k], co2) for k, co2 in ending.get("cycle_states", [])],
        "cycle_resolution": ending.get("resolution"),
        "stopped_early": stopped_early,
        "cycle_at_round": cycle_at_round,
        "rounds_run": rounds_run,
        "run_id": run_id,
        "criteria": criteria,
        "decision_rule": decision_rule,
        "initial_state": initial_state,
        "initial_state_key": initial_key,
        "states_by_round": states_by_round,
        "price_ladder": ladder,
    }

    component_rows = [
        {"cache_key": key, "club_members": ",".join(state_by_key[key].sorted_members()),
         "club_policies": state_by_key[key].describe(), "region": region, **values}
        for key, by_region in payoffs_by_key.items()
        for region, values in by_region.items()
    ]
    result["payoff_components_path"] = upsert_payoff_components(variant, component_rows)

    if trajectory_dir is not None:
        result.update(_write_outputs(result, Path(trajectory_dir), run_id))
    return result


def _write_outputs(result: dict, trajectory_dir: Path, run_id: str) -> dict:
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = trajectory_dir / f"trajectory_{run_id}.parquet"
    pd.DataFrame(result["trajectory"]).to_parquet(trajectory_path, index=False)

    final = result["final_state"]
    summary_path = trajectory_dir / f"trajectory_{run_id}_summary.json"
    summary = {
        "run_id": run_id,
        "game": result["game"],
        "final_members": list(final.sorted_members()),
        "final_policies": {r: p.as_dict() for r, p in final.policies},
        "anchor_policy": final.anchor.as_dict(),
        "lever_flags": {"cbam_enabled": final.anchor.cbam, "export_subsidy_enabled": final.anchor.rebate},
        "price_ladder": result["price_ladder"],
        "states_by_round": result["states_by_round"],
        "rounds_run": result["rounds_run"],
        "stopped_early": result["stopped_early"],
        "cycle_at_round": result["cycle_at_round"],
        **cycle_summary(result, lambda st: {"members": list(st.sorted_members()), "policies": st.describe()}),
        "loop_cut_policies": result["loop_cut_state"].describe(),
        "decision_criteria": result["criteria"].as_dict(),
        **result["decision_rule"].describe(),
        "initial_members": list(result["initial_state"].sorted_members()),
        "initial_state_key": result["initial_state_key"],
    }
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return {"trajectory_path": trajectory_path, "summary_path": summary_path}
