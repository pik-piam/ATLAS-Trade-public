"""Tests for the per-region policy games (--game price / --game levers): per-region CBAM /
rebate scope in src/policy.py, PolicyState keys and drivers, the option menus, the
multi-option choice, and the simultaneous round loop (with stubbed solves)."""

import random
import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from club import club_policy_game
from club.club_cache import build_cache_key
from club.club_decision import DecisionCriteria, DeterministicDecisionRule, LogitDecisionRule
from club.club_policy import build_club_drivers, build_policy_drivers
from club.club_policy_game import options_for, run_policy_game
from club.club_state import ClubState, PolicyState, RegionPolicy
from policy import compute_carbon_policy, compute_cbam_gaps

REGIONS = ["CHA", "EUR", "IND"]
ANCHOR = RegionPolicy(price=100.0, cbam=True, rebate=False)
KEY_ARGS = dict(variant="no_cet", year=2035, scenario="SSP2", calib_year="2022",
                elasticities={"sigma_dom": 2, "sigma_imp": 4, "sigma_tech": 3}, carbon_price_bound="MID")


def _policy_drivers(**overrides):
    base = {
        "emission_factor": {"CHA": 2.0, "EUR": 1.0, "IND": 1.5},
        "carbon_price": {"CHA": 60.0, "EUR": 100.0, "IND": 0.0},
        "carbon_price_override": True, "carbon_tax_enabled": True,
        "cbam_enabled": True, "export_subsidy_enabled": True, "export_subsidy_pct": 1.0,
    }
    base.update(overrides)
    return base


# --- src/policy.py: per-region lever scope ---

def test_lever_scope_absent_keeps_global_behaviour():
    _, cbam, _, rebate, _ = compute_carbon_policy(_policy_drivers(), REGIONS, {})
    assert cbam[("IND", "CHA")] == pytest.approx(1.5 * 60.0)   # CHA charges, 60 above IND
    assert rebate[("CHA", "IND")] == pytest.approx(2.0 * 60.0)


def test_cbam_charged_only_by_importers_in_scope_rebate_paid_only_by_exporters_in_scope():
    d = _policy_drivers(cbam_regions=["EUR"], rebate_regions=["CHA"])
    _, cbam, _, rebate, _ = compute_carbon_policy(d, REGIONS, {})
    assert cbam[("CHA", "EUR")] == pytest.approx(2.0 * 40.0)   # gap to EUR's own price
    assert cbam[("IND", "CHA")] == 0.0                          # CHA has no CBAM
    assert rebate[("CHA", "IND")] == pytest.approx(2.0 * 60.0)  # CHA rebates on its own gap
    assert rebate[("EUR", "IND")] == 0.0                        # EUR has no rebate
    cbam_gap, rebate_gap = compute_cbam_gaps(d, REGIONS)
    assert cbam_gap[("CHA", "EUR")] == pytest.approx(40.0) and cbam_gap[("IND", "CHA")] == 0.0
    assert rebate_gap[("CHA", "IND")] == pytest.approx(60.0) and rebate_gap[("EUR", "IND")] == 0.0


# --- PolicyState: keys and drivers ---

def test_uniform_policy_state_shares_the_membership_games_key_and_drivers():
    ps = PolicyState(anchor=ANCHOR, policies=(("IND", ANCHOR), ("CHA", ANCHOR)))
    cs = ClubState(members=frozenset({"CHA", "IND"}), cbam_enabled=True, export_subsidy_enabled=False)
    assert build_cache_key(club_state=ps, **KEY_ARGS) == build_cache_key(club_state=cs, **KEY_ARGS)
    assert build_policy_drivers(ps, base_drivers={}, carbon_price_bound="MID", regions=REGIONS) == \
        build_club_drivers(cs, base_drivers={}, eur_carbon_price=100.0, carbon_price_bound="MID", regions=REGIONS)


def test_deviating_member_gets_policy_segment_and_own_price_and_levers():
    ps = PolicyState(anchor=ANCHOR, policies=(("CHA", RegionPolicy(60.0, cbam=False, rebate=True)), ("IND", ANCHOR)))
    key = build_cache_key(club_state=ps, **KEY_ARGS)
    assert key.endswith("_pol-CHAp60r_IN-CHA-IND") or "_state-" in key
    d = build_policy_drivers(ps, base_drivers={}, carbon_price_bound="MID", regions=REGIONS)
    assert d["carbon_price"] == {"CHA": 60.0, "EUR": 100.0, "IND": 100.0}
    assert d["cbam_regions"] == ["EUR", "IND"] and d["rebate_regions"] == ["CHA"]


def test_long_policy_keys_hash_state_not_only_members():
    regions = [f"R{k:02d}" for k in range(20)]
    a = PolicyState(anchor=ANCHOR, policies=tuple((r, RegionPolicy(60.0)) for r in regions))
    b = PolicyState(anchor=ANCHOR, policies=tuple((r, RegionPolicy(120.0)) for r in regions))
    ka, kb = build_cache_key(club_state=a, **KEY_ARGS), build_cache_key(club_state=b, **KEY_ARGS)
    assert "_state-" in ka and ka != kb


# --- option menus ---

LADDER = [20.0, 60.0, 100.0, 120.0]


def test_price_menu_steps_one_level_and_respects_ladder_ends():
    out = PolicyState(anchor=ANCHOR)
    assert [(o.action, o.policy.price) for o in options_for("price", "CHA", out, LADDER)] == \
        [("join", 100.0), ("join_lower", 60.0), ("join_higher", 120.0)]
    at_top = out.with_policy("CHA", RegionPolicy(120.0))
    assert [o.action for o in options_for("price", "CHA", at_top, LADDER)] == ["price_down", "leave"]
    at_bottom = out.with_policy("CHA", RegionPolicy(20.0))
    assert [o.action for o in options_for("price", "CHA", at_bottom, LADDER)] == ["price_up", "leave"]


def test_levers_menu_has_no_price_only_option():
    out = PolicyState(anchor=ANCHOR)
    assert [o.action for o in options_for("levers", "CHA", out, [])] == \
        ["join_cbam", "join_rebate", "join_cbam_rebate"]
    inside = out.with_policy("CHA", RegionPolicy(100.0, cbam=True, rebate=False))
    menu = options_for("levers", "CHA", inside, [])
    assert [o.action for o in menu] == ["switch_rebate", "switch_cbam_rebate", "leave"]
    assert all(o.policy is None or o.policy.price == 100.0 for o in menu)


def test_price_levers_menu_combines_price_steps_and_lever_sets():
    out = PolicyState(anchor=ANCHOR)
    menu = options_for("price_levers", "CHA", out, LADDER)
    assert len(menu) == 9   # 3 prices x 3 lever sets
    assert {(o.policy.price, o.policy.cbam, o.policy.rebate) for o in menu} ==         {(p, c, r) for p in (60.0, 100.0, 120.0) for c, r in [(True, False), (False, True), (True, True)]}
    assert menu[0].action == "join_cbam" and "join_lower_rebate" in [o.action for o in menu]
    inside = out.with_policy("CHA", RegionPolicy(100.0, cbam=True, rebate=False))
    menu = options_for("price_levers", "CHA", inside, LADDER)
    assert len(menu) == 9   # 8 other (price, levers) combinations + leave
    assert menu[-1].action == "leave"
    assert RegionPolicy(100.0, cbam=True, rebate=False) not in [o.policy for o in menu]
    assert "price_up_cbam_rebate" in [o.action for o in menu]
    at_top = out.with_policy("CHA", RegionPolicy(120.0, cbam=True, rebate=True))
    assert len(options_for("price_levers", "CHA", at_top, LADDER)) == 6   # 2 prices x 3 - 1 + leave


# --- choose ---

def test_deterministic_choose_takes_best_and_first_on_ties():
    rule = DeterministicDecisionRule()
    assert rule.choose([1.0, 3.0, 2.0], random.Random(0)) == 1
    assert rule.choose([2.0, 2.0], random.Random(0)) == 0


def test_logit_choose_is_softmax():
    rule = LogitDecisionRule(temperature=1.0)
    rng = random.Random(1)
    draws = [rule.choose([0.0, 1.0, 2.0], rng) for _ in range(20000)]
    share_best = draws.count(2) / len(draws)
    assert share_best == pytest.approx(0.665, abs=0.02)   # e^2 / (1 + e + e^2)


# --- round loop (stubbed solves) ---

def _run(monkeypatch, payoff_fn, game="price", initial=None, rounds=5, criteria=None):
    monkeypatch.setattr(club_policy_game, "run_or_load_solve", lambda *, club_state, **_: {"state": club_state})
    monkeypatch.setattr(club_policy_game, "compute_regional_payoffs",
                        lambda solve, regions, **_: {r: {"total": payoff_fn(solve["state"], r)} for r in regions})
    monkeypatch.setattr(club_policy_game, "upsert_payoff_components", lambda variant, rows: None)
    return run_policy_game(
        game=game, year=2035, regions=REGIONS, candidate_regions=["CHA", "IND"], params=None,
        base_drivers={}, anchor=ANCHOR, carbon_price_bound="MID", variant="no_cet", scenario="SSP2",
        calib_year="2022", elasticities=KEY_ARGS["elasticities"], initial_state=initial or PolicyState(anchor=ANCHOR),
        decision_rule=DeterministicDecisionRule(), rounds=rounds, price_ladder=LADDER, seed=0, run_id="test",
        criteria=criteria or DecisionCriteria(indicators=("total",)),
    )


def test_price_game_regions_move_to_their_preferred_level_and_stop(monkeypatch):
    # CHA is best off at 60, IND at 120; being out is worst for both.
    best = {"CHA": 60.0, "IND": 120.0, "EUR": 100.0}

    def payoff(state, r):
        pol = state.policy_of(r) if r != "EUR" else ANCHOR
        return -1e4 if pol is None else -(pol.price - best[r]) ** 2

    res = _run(monkeypatch, payoff)
    final = res["final_state"]
    assert final.policy_of("CHA").price == 60.0 and final.policy_of("IND").price == 120.0
    assert res["stopped_early"] and res["rounds_run"] == 2   # round 2 changes nothing
    chosen = [(r["round"], r["region"], r["action"]) for r in res["trajectory"] if r["chosen"]]
    assert chosen == [(0, "CHA", "join_lower"), (0, "IND", "join_higher")]


def test_price_game_member_leaves_when_out_beats_every_level(monkeypatch):
    def payoff(state, r):
        return 0.0 if state.policy_of(r) is None else -1.0

    res = _run(monkeypatch, payoff, initial=PolicyState(anchor=ANCHOR, policies=(("CHA", ANCHOR),)))
    assert res["final_state"].members == frozenset()
    leave = [r for r in res["trajectory"] if r["chosen"]]
    assert [(r["region"], r["action"]) for r in leave] == [("CHA", "leave")]


def test_levers_game_switches_to_best_lever_set(monkeypatch):
    value = {(True, False): 1.0, (False, True): 3.0, (True, True): 2.0}

    def payoff(state, r):
        pol = state.policy_of(r)
        return 0.0 if pol is None else value[(pol.cbam, pol.rebate)]

    res = _run(monkeypatch, payoff, game="levers")
    assert {r: (p.cbam, p.rebate) for r, p in res["final_state"].policies} == \
        {"CHA": (False, True), "IND": (False, True)}


def test_price_levers_game_moves_price_and_levers_together(monkeypatch):
    # CHA is best off at 60 with rebate only; IND at 120 with CBAM + rebate.
    best = {"CHA": (60.0, (False, True)), "IND": (120.0, (True, True))}

    def payoff(state, r):
        pol = state.policy_of(r) if r != "EUR" else ANCHOR
        if r == "EUR":
            return 0.0
        if pol is None:
            return -1e4
        p, lev = best[r]
        return -(pol.price - p) ** 2 - (0.0 if (pol.cbam, pol.rebate) == lev else 10.0)

    res = _run(monkeypatch, payoff, game="price_levers")
    final = res["final_state"]
    assert final.policy_of("CHA") == RegionPolicy(60.0, cbam=False, rebate=True)
    assert final.policy_of("IND") == RegionPolicy(120.0, cbam=True, rebate=True)
    chosen = [(r["region"], r["action"]) for r in res["trajectory"] if r["chosen"]]
    assert chosen == [("CHA", "join_lower_rebate"), ("IND", "join_higher_cbam_rebate")]
