"""Tests for src/club/club_cache.py's long-path handling: a large club's cache filename
(~150-char key) under the ~100-char cache dir overflows Windows' 260-char MAX_PATH."""

import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from club.club_cache import _fs_path


def test_fs_path_reads_and_writes_beyond_max_path(tmp_path):
    deep = tmp_path / ("d" * 120)
    os.makedirs(_fs_path(deep), exist_ok=True)
    target = deep / ("climate_club_cache_" + "x" * 150 + ".pkl")
    assert len(str(target)) > 260

    with open(_fs_path(target), "wb") as fh:
        fh.write(b"ok")

    assert os.path.exists(_fs_path(target))
    with open(_fs_path(target), "rb") as fh:
        assert fh.read() == b"ok"
    os.remove(_fs_path(target))


def test_fs_path_is_idempotent_and_absolute(tmp_path):
    once = _fs_path(tmp_path / "a.pkl")
    assert _fs_path(Path(once)) == once or os.name != "nt"
    assert Path(once.removeprefix("\\\\?\\")).is_absolute()


def test_missing_fields_flags_pre_schema3_results_for_resolve():
    from club.club_cache import SLIM_RESULT_FIELDS, _missing_fields

    complete = {k: object() for k in SLIM_RESULT_FIELDS}
    assert _missing_fields(complete) == []
    old = {k: v for k, v in complete.items() if k != "money_flows"}
    assert _missing_fields(old) == ["money_flows"]


def test_supply_tag_cbam_weights_keep_default_keys_and_tag_blends():
    from club.club_cache import supply_tag

    base = {"region_set": "REMIND", "grey_supply_source": "steel_iq", "supply_curves_by_tech": {"fossil": {}}}
    plain = supply_tag(base)
    assert supply_tag({**base, "cbam_basis": "tech", "cbam_import_weight": 0.0,
                       "cbam_rebate_import_weight": None}) == plain  # w = 0 unchanged
    assert supply_tag({**base, "cbam_import_weight": 0.0, "cbam_rebate_import_weight": 0.8}) == plain + "_cbam-impw0-rbw80"
    assert supply_tag({**base, "cbam_basis": "import_mix"}) == plain + "_cbam-imp"  # earlier keys unchanged


def test_supply_tag_hbi_market_keeps_default_keys_and_tags_settings():
    from club.club_cache import supply_tag

    base = {"region_set": "REMIND", "grey_supply_source": "steel_iq", "supply_curves_by_tech": {"fossil": {}},
            "calib_price_tag": "_pb-mixw"}
    plain = supply_tag(base)
    assert "_hbi" not in plain  # keys without --hbi-market unchanged
    hbi = {"import_surcharge": 11.0, "sigma_dom": None, "sigma_imp": None}
    assert supply_tag({**base, "hbi_market": hbi}) == plain.replace("_pb-mixw", "_hbi_pb-mixw")
    assert supply_tag({**base, "hbi_market": {**hbi, "sigma_dom": 10.0, "sigma_imp": 10.0}}).endswith(
        "_hbi-sd10-si10_pb-mixw")
    assert supply_tag({**base, "hbi_market": {**hbi, "import_surcharge": 20.0}}).endswith("_hbi-s20_pb-mixw")


def test_missing_fields_requires_hbi_tables_only_for_hbi_solves():
    from club.club_cache import HBI_RESULT_FIELDS, SLIM_RESULT_FIELDS, _missing_fields, _slim_result

    complete = {k: object() for k in SLIM_RESULT_FIELDS}
    assert _missing_fields(complete, hbi_market=False) == []
    assert _missing_fields(complete, hbi_market=True) == list(HBI_RESULT_FIELDS)
    slim = _slim_result({**complete, "hbi": object(), "qh_ij": object(), "alpha_imp": object()})
    assert _missing_fields(slim, hbi_market=True) == [] and "alpha_imp" not in slim
    assert "hbi" not in _slim_result({**complete, "hbi": None})  # non-HBI solves: None not stored


def test_supply_tag_scrap_cap_tags_only_capped_scrap_states():
    from club.club_cache import supply_tag

    base = {"region_set": "REMIND", "grey_supply_source": "steel_iq", "calib_price_tag": "_pb-mixw"}
    scrap = {**base, "supply_curves_by_tech": {"fossil": {}, "RES": {}, "scrap": {}}}
    assert supply_tag(scrap) == "REMIND_steel-iq-scrap_pb-mixw"  # uncapped: earlier keys unchanged
    assert supply_tag({**scrap, "scrap_cap_Mt": 900.0}) == "REMIND_steel-iq-scrap_scap_pb-mixw"
    no_scrap = {**base, "supply_curves_by_tech": {"fossil": {}, "RES": {}}, "scrap_cap_Mt": 900.0}
    assert "_scap" not in supply_tag(no_scrap)  # a cap without scrap tags nothing


def _upsert_worker(args):
    """One parallel run: several table updates in a row (module level, for multiprocessing)."""
    path, worker = args
    from pathlib import Path as _Path

    import club.club_cache as cc

    cc.payoff_components_path = lambda variant: _Path(path)
    for k in range(5):
        rows = [
            {
                "cache_key": f"w{worker}-{k}",
                "region": r,
                "club_members": "CHA,IND",
                "value": 1.0 * k,
            }
            for r in ("AAA", "BBB", "CCC")
        ]
        assert cc.upsert_payoff_components("no_cet", rows) is not None


def test_parallel_payoff_table_updates_stay_readable_and_complete(tmp_path):
    """Separate processes updating the table at once (parallel batches) must neither corrupt it
    nor lose rows; this interleaving made the real table unreadable."""
    import multiprocessing as mp

    import pandas as pd

    path = tmp_path / "payoff_components.parquet"
    with mp.get_context("spawn").Pool(4) as pool:
        pool.map(_upsert_worker, [(str(path), w) for w in range(4)])

    table = pd.read_parquet(path)
    assert len(table) == 4 * 5 * 3
    assert table["cache_key"].nunique() == 4 * 5
    assert not list(tmp_path.glob("*.lock")) and not list(tmp_path.glob("*.tmp"))


def test_payoff_table_update_leaves_a_corrupt_table_untouched(tmp_path, monkeypatch, capsys):
    """An unreadable table is reported and left as it is, not overwritten by a partial one."""
    import club.club_cache as cc

    path = tmp_path / "payoff_components.parquet"
    path.write_bytes(b"not a parquet file")
    monkeypatch.setattr(cc, "payoff_components_path", lambda variant: path)
    assert cc.upsert_payoff_components("no_cet", [{"cache_key": "k", "region": "AAA"}]) is None
    assert path.read_bytes() == b"not a parquet file"
    assert "Could not update" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.lock"))
