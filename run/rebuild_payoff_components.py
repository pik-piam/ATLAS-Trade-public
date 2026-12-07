"""
rebuild_payoff_components.py -- rebuild the climate-club payoff table from the cached solves
============================================================================================

outputs/.../climate_club/cache/payoff_components.parquet only holds values derived from the
cached solves, so it can always be regenerated: each climate_club_cache_*.pkl stores its solve
result, supply curves and HBI inputs. Use this if the table is lost or damaged, or to bring
every state up to the current payoff definitions (src/club/club_payoff.py).

Emission factors (co2_emissions only) are not in the pickles: they are loaded per setup from the
state's cache key, as run_climate_club.py does. Without them co2_emissions is NaN (e.g.
--co2-int-src remind runs), as it is for the runs themselves. Solves too old to store their
curves get NaN production_cost / producer_surplus / welfare.

How to run
    python run/rebuild_payoff_components.py --out <file>     # write to another file, table untouched
    python run/rebuild_payoff_components.py --replace        # replace the table
"""

import argparse
import os
import pickle
import re
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

import pandas as pd

from club import club_cache
from club.club_payoff import compute_regional_payoffs
from config import model_settings as ms
from projection import load_steel_iq_emission_factors

MODEL_VARIANT = "no_cet"
# "..._lvl-<levers>_<region set>_<source>[-scrap][_scap][_co2int-...]..." (see club_cache.supply_tag)
_SUPPLY = re.compile(r"_lvl-[a-z-]+_(REMIND|ATLAS)_([^_]+)")


def _emission_factors(key: str, cache: dict) -> tuple[dict | None, dict | None]:
    """(emission_factor, emission_factor_scrap) of the setup a state's cache key names."""
    m = _SUPPLY.search(key)
    if m is None or "_co2int-" in key:
        return None, None
    region_set, token = m.groups()
    scrap = token.endswith("-scrap")
    token = token[: -len("-scrap")] if scrap else token
    setup = (region_set, token, scrap)
    if setup not in cache:
        sources = {s.replace("_", "-"): s for s in ms.GREY_SUPPLY_SOURCES}
        try:
            scenario = ms.resolve_grey_supply_scenario(sources[token])
            grey = load_steel_iq_emission_factors(
                ms.resolve_grey_route_group(scrap), region_set, scenario
            )
            scrap_ef = (
                load_steel_iq_emission_factors("scrap_eaf", region_set, scenario) if scrap else None
            )
            cache[setup] = (grey, scrap_ef)
        except Exception as exc:
            print(f"  [WARN] No emission factors for {setup}: {exc}")
            cache[setup] = (None, None)
    return cache[setup]


def build_table(cache_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """One row per (state, region) for every cached solve; also the files that could not be used."""
    rows, failed, ef_cache = [], [], {}
    files = [
        e
        for e in os.scandir(club_cache._fs_path(cache_dir))
        if e.name.startswith("climate_club_cache_") and e.name.endswith(".pkl")
    ]
    for n, entry in enumerate(files, start=1):
        try:
            with open(entry.path, "rb") as fh:
                payload = pickle.load(fh)
            result = payload["result"]
            meta = payload.get("meta") or {}
            key = meta.get("cache_key") or entry.name[len("climate_club_cache_") : -len(".pkl")]
            regions = sorted(result["qsc_e"]["region"].unique())
            grey_ef, scrap_ef = _emission_factors(key, ef_cache)
            payoffs = compute_regional_payoffs(
                result,
                regions,
                supply_curves_by_tech=payload.get("supply_curves_by_tech") or None,
                emission_factor=grey_ef,
                emission_factor_scrap=scrap_ef,
                hbi_market=payload.get("hbi_market"),
            )
            members = ",".join(meta.get("club_members") or [])
            rows.extend(
                {"cache_key": key, "club_members": members, "region": r, **v}
                for r, v in payoffs.items()
            )
        except Exception as exc:
            failed.append(f"{entry.name}: {type(exc).__name__}: {exc}")
        if n % 500 == 0:
            print(f"  {n} / {len(files)} states")
    return pd.DataFrame(rows), failed


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="Write the rebuilt table to this file.")
    target.add_argument(
        "--replace", action="store_true", help="Replace the live payoff_components.parquet."
    )
    args = parser.parse_args(argv)

    cache_dir = club_cache.cache_dir(MODEL_VARIANT)
    print(f"Rebuilding the payoff table from {cache_dir} ...")
    table, failed = build_table(cache_dir)
    print(
        f"{table['cache_key'].nunique()} states, {len(table)} rows; {len(failed)} file(s) not usable."
    )
    for line in failed[:20]:
        print("  [WARN]", line[:200])

    if args.out:
        club_cache.write_parquet_atomic(table, args.out.resolve())
        print(f"Wrote {args.out}")
    else:
        live = club_cache.payoff_components_path(MODEL_VARIANT)
        with club_cache._table_lock(live):
            club_cache.write_parquet_atomic(table, live)
        print(f"Replaced {live}")


if __name__ == "__main__":
    main()
