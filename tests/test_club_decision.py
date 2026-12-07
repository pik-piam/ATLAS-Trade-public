"""Tests for src/club/club_decision.py's multi-indicator DecisionCriteria /
evaluate_decision, plus a stubbed-solver smoke test of club_game's wiring. No GAMSPy
solve is involved: club_game.run_or_load_solve is replaced with a fake that returns
hand-built solve results.
"""

import random
import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from club import club_game
from club.club_decision import (
    DecisionCriteria,
    DeterministicDecisionRule,
    LogitDecisionRule,
    at_least_k_probability,
    evaluate_decision,
)
from club.club_state import ClubState


def _payoffs(total, sales, ps):
    return {"total": total, "sales_revenue": sales, "producer_surplus": ps}


# --- DecisionCriteria validation / tags ---

def test_default_criteria_is_v1_single_total_indicator():
    c = DecisionCriteria()
    assert c.indicators == ("total",)
    assert c.required() == 1
    assert c.tag() == "ind-tot"


def test_majority_requires_strict_majority():
    assert DecisionCriteria(indicators=("total", "sales_revenue", "producer_surplus"), aggregation="majority").required() == 2
    assert DecisionCriteria(indicators=("total", "sales_revenue"), aggregation="majority").required() == 2


def test_tag_encodes_indicators_aggregation_and_normalization():
    c = DecisionCriteria(indicators=("producer_surplus", "sales_revenue"), aggregation="at_least",
                         min_k=1, normalization="relative")
    assert c.tag() == "ind-ps-sr_atl1_rel"


@pytest.mark.parametrize("kwargs", [
    {"indicators": ()},
    {"indicators": ("profit",)},
    {"indicators": ("total", "total")},
    {"aggregation": "any"},
    {"normalization": "log"},
    {"indicators": ("total", "sales_revenue"), "aggregation": "at_least"},
    {"indicators": ("total", "sales_revenue"), "aggregation": "at_least", "min_k": 3},
    {"aggregation": "all", "min_k": 1},
])
def test_invalid_criteria_raise(kwargs):
    with pytest.raises(ValueError):
        DecisionCriteria(**kwargs)


# --- probability aggregation ---

def test_at_least_k_probability_matches_hand_computation():
    p = [0.9, 0.5, 0.2]
    assert at_least_k_probability(p, 3) == pytest.approx(0.9 * 0.5 * 0.2)
    exactly_two = 0.9 * 0.5 * 0.8 + 0.9 * 0.5 * 0.2 + 0.1 * 0.5 * 0.2
    assert at_least_k_probability(p, 2) == pytest.approx(exactly_two + 0.9 * 0.5 * 0.2)
    assert at_least_k_probability(p, 0) == pytest.approx(1.0)


def test_deterministic_all_vs_majority_counts_positive_differences():
    rule = DeterministicDecisionRule()
    p_in, p_out = _payoffs(10, 5, 1), _payoffs(9, 6, 0)  # total +, sales -, ps +
    three = ("total", "sales_revenue", "producer_surplus")

    all_ = evaluate_decision(rule, DecisionCriteria(indicators=three), "CHA", p_in, p_out, random.Random(0))
    maj = evaluate_decision(rule, DecisionCriteria(indicators=three, aggregation="majority"),
                            "CHA", p_in, p_out, random.Random(0))

    assert all_["n_favoring_in"] == maj["n_favoring_in"] == 2
    assert all_["probability"] == 0.0 and all_["decision"] is False
    assert maj["probability"] == 1.0 and maj["decision"] is True


def test_single_indicator_reproduces_v1_rule_and_rng_stream():
    rule = LogitDecisionRule(temperature=2.0)
    rng_v1, rng_new = random.Random(42), random.Random(42)
    for total_in, total_out in [(10.0, 9.0), (3.0, 4.0), (5.0, 5.0), (1.0, 2.5)]:
        v1 = rule.decide("CHA", total_in, total_out, rng_v1)
        new = evaluate_decision(rule, DecisionCriteria(), "CHA",
                                _payoffs(total_in, 0, 0), _payoffs(total_out, 0, 0), rng_new)
        assert new["decision"] == v1
        assert new["probability"] == pytest.approx(rule.probability(total_in, total_out))


def test_relative_normalization_feeds_relative_difference_to_rule():
    rule = LogitDecisionRule(temperature=0.1)
    c = DecisionCriteria(indicators=("sales_revenue",), normalization="relative")
    out = evaluate_decision(rule, c, "CHA", _payoffs(0, 1.05e10, 0), _payoffs(0, 1.0e10, 0), random.Random(0))
    assert out["sales_revenue_rel_diff"] == pytest.approx(0.05)
    assert out["probability"] == pytest.approx(rule.probability(0.05, 0.0))


def test_nan_indicator_raises():
    with pytest.raises(ValueError, match="producer_surplus"):
        evaluate_decision(DeterministicDecisionRule(), DecisionCriteria(indicators=("producer_surplus",)),
                          "CHA", _payoffs(1, 1, float("nan")), _payoffs(0, 0, 0), random.Random(0))


# --- club_game wiring (stubbed solver) ---

def _fake_solve_result(members):
    """In the club, CHA's supply price rises 500 -> 550 (incl. a 30/t carbon tax) and its
    output falls 101 -> 100 Mt."""
    in_club = "CHA" in members
    price = 550.0 if in_club else 500.0
    tax = 30.0 if in_club else 0.0
    qty = 100e6 if in_club else 101e6
    return {
        "status": 1,
        "qsc_e": pd.DataFrame([{"e": "fossil", "region": "CHA", "production_e": qty},
                               {"e": "fossil", "region": "EUR", "production_e": 150e6}]),
        "psc_e": pd.DataFrame([{"e": "fossil", "region": "CHA", "price_supply_e": price},
                               {"e": "fossil", "region": "EUR", "price_supply_e": 600.0}]),
        "q_ij_e": pd.DataFrame([{"e": "fossil", "i": "CHA", "j": "EUR", "quantity_e": 1e6}]),
        "carbon_policy": {"carbon_price": {"CHA": tax, "EUR": 60.0}, "cbam_matrix": {}, "export_subsidy": {}},
    }


@pytest.fixture
def stubbed_game(monkeypatch):
    upserts = []
    monkeypatch.setattr(club_game, "run_or_load_solve",
                        lambda *, club_state, **_: _fake_solve_result(club_state.members))
    monkeypatch.setattr(club_game, "upsert_payoff_components",
                        lambda variant, rows: upserts.append(rows) or None)
    curves = {"fossil": {r: {"type": "linear", "params": {"intercept": 400.0, "slope": 0.0}}
                         for r in ("CHA", "EUR")}}

    def run(criteria):
        return club_game.run_climate_club_game(
            year=2035, regions=["CHA", "EUR"], candidate_regions=["CHA"], params=None,
            base_drivers={"supply_curves_by_tech": curves}, eur_carbon_price=100.0,
            carbon_price_bound="MID", variant="no_cet", scenario="SSP2", calib_year="2019",
            elasticities={"sigma_dom": 1, "sigma_imp": 1, "sigma_tech": 1},
            initial_state=ClubState(), decision_rule=DeterministicDecisionRule(), rounds=1,
            seed=0, run_id="test", criteria=criteria,
        )
    return run, upserts


def test_game_decision_follows_chosen_indicator(stubbed_game):
    run, upserts = stubbed_game
    # IN:  gross 550*100e6 = 55.0e9, tax 3.0e9 -> sales 52.0e9, cost 40.0e9 -> ps 12.0e9
    # OUT: gross 500*101e6 = 50.5e9, tax 0     -> sales 50.5e9, cost 40.4e9 -> ps 10.1e9
    # -> every indicator favors joining, CHA joins under any aggregation.
    res = run(DecisionCriteria(indicators=("total", "sales_revenue", "producer_surplus")))
    row = res["trajectory"][0]
    assert row["decision"] is True and row["n_favoring_in"] == 3
    assert row["producer_surplus_in"] == pytest.approx(12.0e9)
    assert row["producer_surplus_out"] == pytest.approx(10.1e9)
    assert row["payoff_in"] == row["total_in"]
    # Components were collected for both evaluated states x both regions.
    assert len(upserts[0]) == 4 and {r["region"] for r in upserts[0]} == {"CHA", "EUR"}


def test_game_requires_curves_for_producer_surplus(stubbed_game, monkeypatch):
    with pytest.raises(ValueError, match="supply_curves_by_tech"):
        club_game.run_climate_club_game(
            year=2035, regions=["CHA"], candidate_regions=["CHA"], params=None, base_drivers={},
            eur_carbon_price=100.0, carbon_price_bound="MID", variant="no_cet", scenario="SSP2",
            calib_year="2019", elasticities={}, initial_state=ClubState(),
            decision_rule=DeterministicDecisionRule(), rounds=1,
            criteria=DecisionCriteria(indicators=("producer_surplus",)),
        )


def test_production_indicator_can_outvote_value_indicators():
    """A region that values output: production up, revenues down -> joins only when
    production alone (or an at-least-1 rule) decides."""
    rule = DeterministicDecisionRule()
    p_in = {"total": 9.0, "sales_revenue": 4.0, "producer_surplus": 1.0, "production": 110.0}
    p_out = {"total": 10.0, "sales_revenue": 5.0, "producer_surplus": 2.0, "production": 100.0}

    prod_only = evaluate_decision(rule, DecisionCriteria(indicators=("production",)), "CHA", p_in, p_out, random.Random(0))
    maj = evaluate_decision(rule, DecisionCriteria(indicators=("sales_revenue", "production"), aggregation="majority"),
                            "CHA", p_in, p_out, random.Random(0))
    atl1 = evaluate_decision(rule, DecisionCriteria(indicators=("sales_revenue", "production"), aggregation="at_least", min_k=1),
                             "CHA", p_in, p_out, random.Random(0))

    assert prod_only["decision"] is True
    assert maj["decision"] is False
    assert atl1["decision"] is True
    assert DecisionCriteria(indicators=("production", "producer_surplus")).tag() == "ind-prod-ps_all"


# --- in_tolerance: IN may be up to a share of |OUT| worse ---

def test_tolerance_accepts_in_within_band_in_both_phases():
    rule = DeterministicDecisionRule()
    tol = DecisionCriteria(indicators=("total",), in_tolerance=0.05)
    within = evaluate_decision(rule, tol, "CHA", {"total": 96.0}, {"total": 100.0}, random.Random(0))
    beyond = evaluate_decision(rule, tol, "CHA", {"total": 94.0}, {"total": 100.0}, random.Random(0))
    strict = evaluate_decision(rule, DecisionCriteria(indicators=("total",)), "CHA",
                               {"total": 96.0}, {"total": 100.0}, random.Random(0))
    assert within["decision"] is True and within["n_favoring_in"] == 1
    assert beyond["decision"] is False
    assert strict["decision"] is False
    assert tol.tag() == "ind-tot_tol5"


def test_tolerance_uses_abs_out_and_relative_normalization():
    rule = DeterministicDecisionRule()
    # negative OUT: band is 5% of |OUT| below it
    tol = DecisionCriteria(indicators=("total",), in_tolerance=0.05)
    assert evaluate_decision(rule, tol, "R", {"total": -104.0}, {"total": -100.0}, random.Random(0))["decision"] is True
    rel = DecisionCriteria(indicators=("total",), in_tolerance=0.05, normalization="relative")
    assert evaluate_decision(rule, rel, "R", {"total": 96.0}, {"total": 100.0}, random.Random(0))["decision"] is True


@pytest.mark.parametrize("ind", ["consumer_surplus", "welfare"])
def test_tolerance_refused_for_arbitrary_level_indicators(ind):
    with pytest.raises(ValueError, match="arbitrary"):
        DecisionCriteria(indicators=(ind,), in_tolerance=0.05)


def test_game_starting_with_all_members_still_runs_the_leave_phase(monkeypatch):
    """With every candidate already in, the first join phase has nobody to ask and changes
    nothing -- the game must not stop there but ask the members whether to leave."""
    monkeypatch.setattr(club_game, "run_or_load_solve",
                        lambda *, club_state, **_: _fake_solve_result(club_state.members))
    monkeypatch.setattr(club_game, "upsert_payoff_components", lambda variant, rows: None)
    res = club_game.run_climate_club_game(
        year=2035, regions=["CHA", "EUR"], candidate_regions=["CHA"], params=None, base_drivers={},
        eur_carbon_price=100.0, carbon_price_bound="MID", variant="no_cet", scenario="SSP2",
        calib_year="2019", elasticities={"sigma_dom": 1, "sigma_imp": 1, "sigma_tech": 1},
        initial_state=ClubState(members=frozenset({"CHA"})), decision_rule=DeterministicDecisionRule(),
        rounds=3, seed=0, run_id="test", criteria=DecisionCriteria(indicators=("total",)),
    )
    phases = [row["decision_type"] for row in res["trajectory"]]
    assert phases and phases[0] == "leave_eval"   # CHA was asked
    assert res["initial_state_key"].endswith("_IN-CHA")
