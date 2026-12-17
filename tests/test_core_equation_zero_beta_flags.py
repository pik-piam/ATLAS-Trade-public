"""Tests for core_equation._zero_beta_flags -- the degenerate (0/1) technology-share
classifier used to relax variable bounds when drivers["tech_share_override"] forces
beta_dom/beta_imp to exactly 0 for a technology. Solver-free: exercises only the pure
pandas/Python classification logic, not the GAMSPy model.
"""

import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

from core_equation import _zero_beta_flags


def _beta_df(rows, value_col):
    return pd.DataFrame(rows, columns=["e", "j", value_col])


def test_fractional_shares_are_never_flagged():
    """The default 0.5/0.5 split and a fractional DRI-style split must never trigger
    any degenerate flag -- this is the no-op guarantee for the default/DRI paths."""
    regions = ["EUR", "CHA"]
    df_beta_dom = _beta_df(
        [
            ["fossil", "EUR", 0.5], ["RES", "EUR", 0.5],
            ["fossil", "CHA", 0.4], ["RES", "CHA", 0.6],
        ],
        "beta_dom",
    )
    df_beta_imp = _beta_df(
        [
            ["fossil", "EUR", 0.5], ["RES", "EUR", 0.5],
            ["fossil", "CHA", 0.4], ["RES", "CHA", 0.6],
        ],
        "beta_imp",
    )

    zero_beta_dom, zero_beta_imp, imp_zero_everywhere, zero_qsc_e = _zero_beta_flags(
        df_beta_dom, df_beta_imp, regions
    )

    assert not any(zero_beta_dom.values())
    assert not any(zero_beta_imp.values())
    assert not any(imp_zero_everywhere.values())
    assert not any(zero_qsc_e.values())


def test_globally_degenerate_region_flags_qsc_e():
    """A region with beta==0 for a tech everywhere (both domestic and import demand,
    and every other region also has zero import demand for that tech) is the case
    where production itself (qsc_e) is forced to exactly 0 -- zero_qsc_e must fire."""
    regions = ["CHA", "EUR"]
    df_beta_dom = _beta_df(
        [
            ["fossil", "CHA", 1.0], ["RES", "CHA", 0.0],
            ["fossil", "EUR", 1.0], ["RES", "EUR", 0.0],
        ],
        "beta_dom",
    )
    df_beta_imp = _beta_df(
        [
            ["fossil", "CHA", 1.0], ["RES", "CHA", 0.0],
            ["fossil", "EUR", 1.0], ["RES", "EUR", 0.0],
        ],
        "beta_imp",
    )

    zero_beta_dom, zero_beta_imp, imp_zero_everywhere, zero_qsc_e = _zero_beta_flags(
        df_beta_dom, df_beta_imp, regions
    )

    assert zero_beta_dom[("RES", "CHA")] is True
    assert zero_beta_imp[("RES", "CHA")] is True
    assert imp_zero_everywhere["RES"] is True
    assert zero_qsc_e[("RES", "CHA")] is True
    assert zero_qsc_e[("RES", "EUR")] is True

    # fossil is the active tech everywhere -- never flagged
    assert zero_beta_dom[("fossil", "CHA")] is False
    assert zero_qsc_e[("fossil", "CHA")] is False


def test_locally_degenerate_region_does_not_flag_qsc_e():
    """China alone having zero *domestic* RES demand must NOT force qsc_e['RES','CHA']
    to 0 if some other region (EUR here) still has nonzero RES import demand -- China
    could still be exporting RES steel it doesn't consume itself."""
    regions = ["CHA", "EUR"]
    df_beta_dom = _beta_df(
        [
            ["fossil", "CHA", 1.0], ["RES", "CHA", 0.0],   # CHA: no domestic RES demand
            ["fossil", "EUR", 0.5], ["RES", "EUR", 0.5],
        ],
        "beta_dom",
    )
    df_beta_imp = _beta_df(
        [
            ["fossil", "CHA", 1.0], ["RES", "CHA", 0.0],
            ["fossil", "EUR", 0.5], ["RES", "EUR", 0.5],   # EUR: still imports RES
        ],
        "beta_imp",
    )

    zero_beta_dom, zero_beta_imp, imp_zero_everywhere, zero_qsc_e = _zero_beta_flags(
        df_beta_dom, df_beta_imp, regions
    )

    assert zero_beta_dom[("RES", "CHA")] is True
    assert imp_zero_everywhere["RES"] is False
    assert zero_qsc_e[("RES", "CHA")] is False


def test_three_tech_single_scrap_override():
    """A 3-tech techs= tuple (single-scrap: fossil/RES pinned to 0, scrap pinned to 1)
    must flag fossil and RES as globally degenerate everywhere, and never flag scrap --
    confirms _zero_beta_flags generalizes beyond its 2-tech default without any code
    change (it already accepted an arbitrary techs= tuple; this exercises 3)."""
    regions = ["CHA", "EUR"]
    rows = [
        ["fossil", "CHA", 0.0], ["RES", "CHA", 0.0], ["scrap", "CHA", 1.0],
        ["fossil", "EUR", 0.0], ["RES", "EUR", 0.0], ["scrap", "EUR", 1.0],
    ]
    df_beta_dom = _beta_df(rows, "beta_dom")
    df_beta_imp = _beta_df(rows, "beta_imp")

    zero_beta_dom, zero_beta_imp, imp_zero_everywhere, zero_qsc_e = _zero_beta_flags(
        df_beta_dom, df_beta_imp, regions, techs=("fossil", "RES", "scrap")
    )

    for tech in ("fossil", "RES"):
        assert imp_zero_everywhere[tech] is True
        for reg in regions:
            assert zero_beta_dom[(tech, reg)] is True
            assert zero_qsc_e[(tech, reg)] is True

    assert imp_zero_everywhere["scrap"] is False
    for reg in regions:
        assert zero_beta_dom[("scrap", reg)] is False
        assert zero_qsc_e[("scrap", reg)] is False
