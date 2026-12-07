"""Tests for core_equation._get_tech_shares -- the A_5b-driven per-technology demand
share lookup used by "shares" mode (config.model_settings.GREEN_GREY_SHARE_MODE). Pure
pandas/Python, no GAMSPy model involved: exercises only the share-selection logic,
including the 2-tech "fossil absorbs scrap's share" rule and the 3-tech direct-read
case (see config/model_settings.py's GREEN_GREY_SHARE_MODE docstring for the reasoning).
"""

import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

from core_equation import _get_tech_shares


def _shares_df(rows):
    return pd.DataFrame(
        rows, columns=["scenario", "Year", "remind_region", "DRI_Share", "BF_BOF_Share", "SCRAP_Share"]
    )


def test_two_tech_fossil_absorbs_scrap_share():
    """With only fossil+RES active, fossil's share must be 1 - DRI_Share (i.e.
    BF_BOF_Share + SCRAP_Share combined), not BF_BOF_Share alone -- scrap's demand
    stays folded into fossil's, matching the "combined" grey supply curve used in
    this configuration."""
    df = _shares_df([["PkBudg1000", 2050, "CHA", 0.10, 0.15, 0.75]])

    shares = _get_tech_shares(df, "PkBudg1000", 2050, "CHA", ["fossil", "RES"], region_col="remind_region")

    assert shares == {"RES": 0.10, "fossil": 0.90}
    assert "scrap" not in shares


def test_three_tech_reads_all_columns_directly():
    """With scrap active, all three A_5b columns are used directly -- they already
    sum to 1.0, so no renormalization is needed."""
    df = _shares_df([["PkBudg1000", 2050, "CHA", 0.10, 0.15, 0.75]])

    shares = _get_tech_shares(df, "PkBudg1000", 2050, "CHA", ["fossil", "RES", "scrap"], region_col="remind_region")

    assert shares == {"RES": 0.10, "fossil": 0.15, "scrap": 0.75}
    assert abs(sum(shares.values()) - 1.0) < 1e-12


def test_falls_back_to_world_average():
    df = _shares_df([["PkBudg1000", 2050, "World", 0.20, 0.30, 0.50]])

    shares = _get_tech_shares(df, "PkBudg1000", 2050, "SSA", ["fossil", "RES", "scrap"], region_col="remind_region")

    assert shares == {"RES": 0.20, "fossil": 0.30, "scrap": 0.50}


def test_falls_back_to_equal_split_when_nothing_matches():
    df = _shares_df([["PkBudg1000", 2050, "CHA", 0.10, 0.15, 0.75]])

    shares = _get_tech_shares(df, "PkBudg650", 2035, "SSA", ["fossil", "RES", "scrap"], region_col="remind_region")

    third = 1.0 / 3.0
    assert shares == {"fossil": third, "RES": third, "scrap": third}
