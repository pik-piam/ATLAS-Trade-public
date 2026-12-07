"""Tests for the loop resolution (src/club/club_cycle.py): a game that ends in a loop of
several states ends in the loop's lowest-CO2 state, in both the membership game and the
per-region policy games."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from club import club_cycle, club_game, club_policy_game  # noqa: E402
from club.club_decision import DecisionCriteria, DeterministicDecisionRule  # noqa: E402
from club.club_state import ClubState, PolicyState, RegionPolicy  # noqa: E402

ELAST = {"sigma_dom": 1, "sigma_imp": 1, "sigma_tech": 1}


# --- club_cycle.resolve on hand-made histories ---

def test_settled_game_keeps_its_state():
    h = [("leave", "s0"), ("join", "s1"), ("leave", "s1"), ("join", "s1")]
    res = club_cycle.resolve(h, {})
    assert res == {"end": "settled", "final_key": "s1", "cut_key": "s1"}


def test_loop_ends_in_lowest_co2_state_ties_to_first():
    h = [("round", "a"), ("round", "b"), ("round", "c"), ("round", "d"), ("round", "b")]
    res = club_cycle.resolve(h, {"a": 1.0, "b": 9.0, "c": 5.0, "d": 5.0})
    assert res["end"] == "cycle" and res["resolution"] == "lowest_co2"
    assert res["final_key"] == "c" and res["cut_key"] == "b"      # c before d on the tie
    assert [k for k, _ in res["cycle_states"]] == ["b", "c", "d"]   # a is not in the loop


def test_loop_without_emissions_keeps_the_cut_state():
    h = [("round", "a"), ("round", "b"), ("round", "a")]
    res = club_cycle.resolve(h, {"a": 1.0, "b": float("nan")})
    assert res["final_key"] == "a" and res["resolution"] == "loop_cut_no_co2"


def test_same_state_in_another_phase_is_no_recurrence():
    h = [("leave", "x"), ("join", "x")]
    assert club_cycle.resolve(h, {})["end"] == "round_limit"


def test_world_co2_sums_regions_and_flags_missing():
    assert club_cycle.world_co2({"A": {"co2_emissions": 2.0}, "B": {"co2_emissions": 3.0}}) == 5.0
    assert club_cycle.world_co2({"A": {"co2_emissions": 2.0}, "B": {}}) != club_cycle.world_co2({})  # NaN


# --- matching pennies: A wants in iff B is out, B wants in iff A is in -> 4-state loop ---
# States: {} -> {A} -> {A,B} -> {B} -> {}. World CO2 is lowest with both in.

CO2 = {frozenset(): 40.0, frozenset({"A"}): 30.0, frozenset({"A", "B"}): 10.0, frozenset({"B"}): 20.0}


def _pennies(members: frozenset) -> dict:
    a = 0.0 if "A" not in members else (1.0 if "B" not in members else -1.0)
    b = 0.0 if "B" not in members else (1.0 if "A" in members else -1.0)
    return {"A": {"total": a, "co2_emissions": 0.0}, "B": {"total": b, "co2_emissions": 0.0},
            "EUR": {"total": 0.0, "co2_emissions": CO2[members]}}


def test_membership_game_loop_ends_in_lowest_co2_club(monkeypatch):
    monkeypatch.setattr(club_game, "run_or_load_solve", lambda *, club_state, **_: {"m": club_state.members})
    monkeypatch.setattr(club_game, "compute_regional_payoffs", lambda solve, regions, **_: _pennies(solve["m"]))
    monkeypatch.setattr(club_game, "upsert_payoff_components", lambda variant, rows: None)
    res = club_game.run_climate_club_game(
        year=2035, regions=["A", "B", "EUR"], candidate_regions=["A", "B"], params=None, base_drivers={},
        eur_carbon_price=100.0, carbon_price_bound="MID", variant="no_cet", scenario="SSP2",
        calib_year="2019", elasticities=ELAST, initial_state=ClubState(), decision_rule=DeterministicDecisionRule(),
        rounds=10, seed=0, run_id="test", criteria=DecisionCriteria(indicators=("total",)),
    )
    assert res["end"] == "cycle" and res["cycle_resolution"] == "lowest_co2"
    assert res["loop_cut_state"].members == frozenset()
    assert res["final_state"].members == frozenset({"A", "B"})
    assert sorted(co2 for _, co2 in res["cycle_states"]) == [10.0, 20.0, 30.0, 40.0]


def test_policy_game_loop_ends_in_lowest_co2_state(monkeypatch):
    anchor = RegionPolicy(price=100.0, cbam=True, rebate=False)
    monkeypatch.setattr(club_policy_game, "run_or_load_solve", lambda *, club_state, **_: {"m": club_state.members})
    monkeypatch.setattr(club_policy_game, "compute_regional_payoffs",
                        lambda solve, regions, **_: _pennies(solve["m"]))
    monkeypatch.setattr(club_policy_game, "upsert_payoff_components", lambda variant, rows: None)
    res = club_policy_game.run_policy_game(
        game="levers", year=2035, regions=["A", "B", "EUR"], candidate_regions=["A", "B"], params=None,
        base_drivers={}, anchor=anchor, carbon_price_bound="MID", variant="no_cet", scenario="SSP2",
        calib_year="2019", elasticities=ELAST, initial_state=PolicyState(anchor=anchor),
        decision_rule=DeterministicDecisionRule(), rounds=10, seed=0, run_id="test",
        criteria=DecisionCriteria(indicators=("total",)),
    )
    assert res["end"] == "cycle" and res["loop_cut_state"].members == frozenset()
    assert res["final_state"].members == frozenset({"A", "B"})


def test_settled_policy_game_is_untouched(monkeypatch):
    anchor = RegionPolicy(price=100.0)
    monkeypatch.setattr(club_policy_game, "run_or_load_solve", lambda *, club_state, **_: {"m": club_state.members})
    monkeypatch.setattr(club_policy_game, "compute_regional_payoffs", lambda solve, regions, **_: {
        r: {"total": 1.0 if r in solve["m"] else 0.0, "co2_emissions": 1.0} for r in regions})
    monkeypatch.setattr(club_policy_game, "upsert_payoff_components", lambda variant, rows: None)
    res = club_policy_game.run_policy_game(
        game="levers", year=2035, regions=["A", "EUR"], candidate_regions=["A"], params=None,
        base_drivers={}, anchor=anchor, carbon_price_bound="MID", variant="no_cet", scenario="SSP2",
        calib_year="2019", elasticities=ELAST, initial_state=PolicyState(anchor=anchor),
        decision_rule=DeterministicDecisionRule(), rounds=10, seed=0, run_id="test",
        criteria=DecisionCriteria(indicators=("total",)),
    )
    assert res["end"] == "settled" and res["final_state"] == res["loop_cut_state"]
    assert res["final_state"].members == frozenset({"A"})


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
