"""Cell status and end-of-game classification of run/plot_climate_club_membership_grid.py."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))

from plot_climate_club_membership_grid import IN, OUT_LEFT, OUT_NEVER, game_end, membership_status


def _traj(*rows):
    return pd.DataFrame(rows, columns=["round", "region", "decision_type", "decision"])


def _join(region, decision, round_=0):
    return (round_, region, "join_eval", decision)


def _stay(region, decision, round_=0):
    return (round_, region, "leave_eval", decision)


def test_status_distinguishes_never_joined_from_joined_and_left():
    traj = _traj(_join("A", True), _join("B", True), _join("C", False), _stay("A", True), _stay("B", False))
    assert membership_status(traj, {"A"}, "A") == IN
    assert membership_status(traj, {"A"}, "B") == OUT_LEFT
    assert membership_status(traj, {"A"}, "C") == OUT_NEVER
    assert membership_status(traj, {"A"}, "EUR") == IN  # the anchor is always in


@pytest.mark.parametrize(
    "rows, expected",
    [
        # Nobody joined an empty club: no leave phase, nothing changed.
        ([_join("A", False), _join("B", False)], "settled"),
        # A later round in which nobody joined or left.
        ([_join("A", True), _join("B", False), _stay("A", True),
          _join("B", False, 1), _stay("A", True, 1)], "settled"),
        # Everyone joined and stayed: nobody is left to ask.
        ([_join("A", True), _join("B", True), _stay("A", True), _stay("B", True)], "settled"),
        # The usual stop: a join phase with no joiners at a club that stayed the round before.
        ([_join("A", True), _join("B", False), _stay("A", True), _join("B", False, 1)], "settled"),
        # A joiner closes a loop and nobody leaves, with X still outside: {A, O} recurs, and M
        # joined that club in round 1, so it is not stable.
        ([_join("A", True), _join("O", True), _join("M", False), _join("X", False),
          _stay("A", True), _stay("O", True),
          _join("M", True, 1), _join("X", False, 1), _stay("A", True, 1), _stay("O", False, 1), _stay("M", True, 1),
          _join("O", False, 2), _join("X", False, 2), _stay("A", True, 2), _stay("M", False, 2),
          _join("O", True, 3), _join("M", False, 3), _join("X", False, 3),
          _stay("A", True, 3), _stay("O", True, 3)], "cycle"),
        # The last phase changed the club, in a leave phase and in a join phase.
        ([_join("A", True), _join("B", False), _stay("A", False)], "cycle"),
        ([_join("A", True), _join("B", True), _stay("A", True), _stay("B", False),
          _join("B", True, 1)], "cycle"),
    ],
)
def test_game_end(rows, expected):
    assert game_end(_traj(*rows)) == expected
