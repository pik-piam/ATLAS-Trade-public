"""Loop resolution for the climate-club games: a game that ends in a cycle ends in the
cycle's state with the lowest world steel CO2 emissions.

Every game (membership, price, levers, price_levers) stops when a state recurs at the same
point of a round. If the recurring state is the only state since its first occurrence, the
game settled (a fixed point) and nothing changes. Otherwise the game is caught in a loop of
several states, and which of them it stopped on is an accident of where the loop was cut.
The rule (user decision, 2026-11-15): the game ends in the loop state that is best for the
climate -- the one with the lowest world steel CO2 emissions (solver co2_emissions summed
over all regions, EUR included). Ties go to the state reached first in the loop. If any loop
state lacks emissions (e.g. --co2-int-src remind runs), the loop is kept as cut.

`history` below is the game's state after every phase, in play order, as (phase, state_key)
pairs; the membership game has two phases per round (join, leave), the policy games one.
"""

from __future__ import annotations

import math


def first_recurrence(history: list[tuple[str, str]]) -> int | None:
    """Index of the first entry whose (phase, key) already occurred, i.e. where the game
    stops; None if no entry recurs (the game hit its round limit)."""
    seen: set[tuple[str, str]] = set()
    for i, entry in enumerate(history):
        if entry in seen:
            return i
        seen.add(entry)
    return None


def loop_keys(history: list[tuple[str, str]], stop: int) -> list[str]:
    """Distinct state keys of the loop closed at history[stop], in play order (starting
    with the recurring state)."""
    start = max(i for i in range(stop) if history[i] == history[stop])
    keys: list[str] = []
    for _, key in history[start:stop]:
        if key not in keys:
            keys.append(key)
    return keys


def world_co2(payoffs_by_region: dict) -> float:
    """World steel CO2 (MtCO2/yr) of one state's payoffs; NaN if a region lacks it."""
    total = 0.0
    for values in payoffs_by_region.values():
        v = values.get("co2_emissions")
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return float("nan")
        total += float(v)
    return total


def resolve(history: list[tuple[str, str]], co2_by_key: dict[str, float]) -> dict:
    """How a game with this history ended, and in which state.

    Returns {"end": "settled" | "cycle" | "round_limit", "final_key": the state the game ends
    in, "cut_key": the state where play stopped, "cycle_states": [(key, co2), ...] (cycle
    only), "resolution": "lowest_co2" | "loop_cut_no_co2" (cycle only)}.
    """
    stop = first_recurrence(history)
    if stop is None:
        return {"end": "round_limit", "final_key": history[-1][1], "cut_key": history[-1][1]}
    cut = history[stop][1]
    keys = loop_keys(history, stop)
    if len(keys) == 1:
        return {"end": "settled", "final_key": cut, "cut_key": cut}
    co2 = [(k, co2_by_key.get(k, float("nan"))) for k in keys]
    if any(v != v for _, v in co2):
        return {"end": "cycle", "final_key": cut, "cut_key": cut, "cycle_states": co2,
                "resolution": "loop_cut_no_co2"}
    best = min(co2, key=lambda kv: kv[1])[0]   # min() keeps the first of equal values
    return {"end": "cycle", "final_key": best, "cut_key": cut, "cycle_states": co2,
            "resolution": "lowest_co2"}
