"""Tests for src/report_tables.py's trade_to_region_by_tech -- specifically its
generalization from a single RES-only "res_share" column to one {tech}_share column
per technology in TECH_ORDER (fossil/RES/scrap), since with 3 technologies "not RES"
no longer means "fossil". Pure pandas, no solver dependency.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

import report_tables as rt


def test_share_columns_present_for_all_three_technologies():
    q_ij_e = pd.DataFrame([
        {"i": "CHA", "e": "fossil", "j": "EUR", "quantity_e": 60_000_000.0},
        {"i": "CHA", "e": "RES", "j": "EUR", "quantity_e": 20_000_000.0},
        {"i": "CHA", "e": "scrap", "j": "EUR", "quantity_e": 20_000_000.0},
    ])
    out = rt.trade_to_region_by_tech({"q_ij_e": q_ij_e}, "EUR").set_index("region")

    assert out.loc["CHA", "total_Mt"] == pytest.approx(100.0)
    assert out.loc["CHA", "fossil_share"] == pytest.approx(0.6)
    assert out.loc["CHA", "RES_share"] == pytest.approx(0.2)
    assert out.loc["CHA", "scrap_share"] == pytest.approx(0.2)


def test_scrap_absent_from_data_fills_zero_not_missing():
    """A 2-tech (fossil/RES-only) cache must still produce a scrap column, filled with
    0 -- TECH_ORDER always includes scrap, so 2-tech callers get a harmless zero
    column rather than a KeyError or a different schema."""
    q_ij_e = pd.DataFrame([
        {"i": "CHA", "e": "fossil", "j": "EUR", "quantity_e": 80_000_000.0},
        {"i": "CHA", "e": "RES", "j": "EUR", "quantity_e": 20_000_000.0},
    ])
    out = rt.trade_to_region_by_tech({"q_ij_e": q_ij_e}, "EUR").set_index("region")

    assert out.loc["CHA", "scrap"] == pytest.approx(0.0)
    assert out.loc["CHA", "scrap_share"] == pytest.approx(0.0)
    assert out.loc["CHA", "fossil_share"] == pytest.approx(0.8)


def test_empty_input_returns_expected_share_columns():
    out = rt.trade_to_region_by_tech({}, "EUR")
    for tech in rt.TECH_ORDER:
        assert f"{tech}_share" in out.columns
    assert "res_share" not in out.columns
