"""Solve cache for the climate-club ABM.

Caches individual (variant, year, scenario, calib_year, elasticities,
carbon_price_bound, lever-flags, club-membership) solves -- not rounds, and not
runs -- so identical club-state configurations are reused across separate ABM runs
(different seeds, different decision rules, even different --rounds values), not
just within one. See docs/climate_club_guide.md for the full rationale.

Mirrors run/run_future_scenarios.py's caching conventions (_get_human_cache_key,
_save_bundle_outputs/_load_bundle_outputs, _append_run_manifest) rather than
introducing a new caching pattern: a deterministic, human-readable filename,
checked with a plain existence test, no TTL/auto-invalidation.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import pickle
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from gamspy import ModelStatus

from club.club_state import ClubState, PolicyState
from variants import resolve_variant

# Fields club_payoff.py actually needs -- the slim (default) cache payload, as opposed
# to the full solve_trade_model() return dict (which also carries alpha_imp/
# alpha_imp_tech, imp_clearing_residual, and other diagnostics the ABM never reads).
SLIM_RESULT_FIELDS = ("status", "qsc_e", "psc_e", "q_ij_e", "carbon_policy", "money_flows")
# Kept too for --hbi-market solves (club_payoff's HBI accounting; HBI trade diagnostics).
HBI_RESULT_FIELDS = ("hbi", "qh_ij")

# Pickle payload layout version. 1: {"result", "meta"}. 2: adds "supply_curves_by_tech"
# (the drivers' curves the solve used -- needed for the producer-surplus indicator and
# checked against the current run's curves on load; see run_or_load_solve). 3: the slim
# result also carries "money_flows" (consumer spending, for consumer_surplus/welfare).
# The cache key is unchanged across schemas; a file missing a SLIM_RESULT_FIELDS entry is
# re-solved in place on first use (see _missing_fields), so older files upgrade lazily.
CACHE_SCHEMA = 3

# Per-(cache_key, region) payoff-indicator table maintained next to the solve pickles
# (see upsert_payoff_components); criteria-independent, like the solves themselves.
PAYOFF_COMPONENTS_FILENAME = "payoff_components.parquet"

# Above this filename length, the (potentially long) club-membership segment
# collapses to a short hash so the full cache key doesn't risk Windows' MAX_PATH --
# the same problem run_future_scenarios.py's _figures_subdir_name() solves for.
MAX_KEY_LEN = 150

# solve_trade_model()'s "status" field is a gamspy ModelStatus enum in practice (e.g.
# ModelStatus.OptimalGlobal for a converged MCP solve here) -- NOT the "Solved"/
# "Normal Completion"/1 strings/int that run_history_validation.py's status check
# compares against (that check appears to predate gamspy returning a real enum, and
# is out of scope to fix here). Both forms are accepted defensively.
_STATUS_OK = (
    ModelStatus.OptimalGlobal, ModelStatus.OptimalLocal,
    ModelStatus.Solved, ModelStatus.SolvedUnique,
    "Solved", "Normal Completion", 1,
)


def _fs_path(path: Path) -> str:
    """Path string safe past Windows' 260-char MAX_PATH: absolute, with the \\\\?\\ prefix
    on Windows (a no-op elsewhere). Cache filenames reach ~150 chars and the cache dir
    is ~100, so a large club's file overflows MAX_PATH -- without this, exists() quietly
    returns False and the pickle write then fails with FileNotFoundError."""
    full = str(Path(path).resolve())
    prefix = "\\\\?\\"
    if os.name == "nt" and not full.startswith(prefix):
        return prefix + full
    return full


def _sanitize(s) -> str:
    return str(s).replace(" ", "_").replace("/", "_").replace(":", "_")


def supply_tag(drivers: dict) -> str:
    """Cache-key segment for the supply/CO2-intensity inputs of a solve: region set,
    grey supply source, "-scrap" when scrap is an active technology, and the CO2-intensity
    source when it isn't the default, the CBAM basis when it isn't the default, and the
    calibration price basis when it isn't unit_value (drivers["calib_price_tag"]) -- e.g.
    "REMIND_steel-iq-scrap" or "ATLAS_steel-iq_co2int-remind_cbam-prod_pb-cost". Read from the
    drivers dict (see club_policy.build_base_drivers), so two games on different
    curves/intensities/CBAM bases never share a cached solve."""
    from config import model_settings as ms
    source = drivers.get("grey_supply_source") or ms.GREY_SUPPLY_SOURCE_DEFAULT
    scrap = "-scrap" if "scrap" in (drivers.get("supply_curves_by_tech") or {}) else ""
    # Global scrap cap (--scrap-cap): "_scap" as its own segment right after "-scrap" (so
    # "<region set>_<source>-scrap_" still prefixes the key); "" uncapped, keeping earlier keys.
    if scrap and drivers.get("scrap_cap_Mt") is not None:
        scrap += ms.SCRAP_CAP_KEY_TAG
    co2_int = drivers.get("co2_int_source") or ms.CO2_INT_SOURCE
    co2_int_tag = "" if co2_int == ms.CO2_INT_SOURCE_DEFAULT else f"_co2int-{_sanitize(co2_int)}"
    # CBAM basis and blend weights: "" for the plain per-tech CBAM (w = w_r = 0), so keys of
    # earlier runs are unchanged; passed explicitly so the process-wide ms.CBAM_* globals
    # (set by other CLIs) never leak into a club key.
    w = float(drivers.get("cbam_import_weight") or 0.0)
    w_r = drivers.get("cbam_rebate_import_weight")
    cbam_basis_tag = ms.cbam_key_tag(drivers.get("cbam_basis") or ms.CBAM_BASIS_DEFAULT, w,
                                     w if w_r is None else float(w_r),
                                     drivers.get("cbam_blend_basis") or ms.CBAM_BLEND_BASIS_DEFAULT)
    # Calibration price basis (--calib-price-basis): different alpha/theta and, under
    # "mix_adjusted", scaled supply curves -- "" for unit_value.
    price_basis_tag = drivers.get("calib_price_tag") or ""
    # HBI market (--hbi-market): "_hbi" plus non-default surcharge / HBI elasticities; ""
    # without it, so keys of earlier runs are unchanged. Before the price-basis tag, which
    # the coalition-grid plot expects right before the membership segment.
    hbi = drivers.get("hbi_market")
    hbi_tag = (
        ""
        if hbi is None
        else ms.hbi_market_key_tag(
            True,
            hbi.get("import_surcharge", ms.HBI_IMPORT_SURCHARGE_DEFAULT),
            hbi.get("sigma_dom"),
            hbi.get("sigma_imp"),
            hbi.get("alpha_mode") or "equal",
        )
        # Club HBI tariff (--hbi-club-tariff): "-ct<percent>"; the members are in the key already.
        + (f"-ct{100 * float(hbi['club_tariff']):g}" if hbi.get("club_tariff") else "")
    )
    region_set = drivers.get("region_set") or ms.REGION_SET
    return (f"{_sanitize(region_set)}_{_sanitize(source).replace('_', '-')}{scrap}{co2_int_tag}"
            f"{cbam_basis_tag}{hbi_tag}{price_basis_tag}")


def build_cache_key(*, variant: str, year: int, scenario: str, calib_year: str,
                     elasticities: dict, carbon_price_bound: str, club_state: ClubState | PolicyState,
                     supply: str = "") -> str:
    """Deterministic, human-readable cache key -- matches _get_human_cache_key()'s
    style (actual elasticity values, not a profile name; explicit calib/bound
    segments) extended with a club-membership segment. `supply` is supply_tag(drivers).
    """
    elas_tag = (
        f"sdom{float(elasticities.get('sigma_dom', 0.0)):.1f}_"
        f"simp{float(elasticities.get('sigma_imp', 0.0)):.1f}_"
        f"stech{float(elasticities.get('sigma_tech', 0.0)):.1f}"
    )
    context = (
        f"{_sanitize(variant)}_{year}_{_sanitize(scenario)}_calib-{_sanitize(calib_year)}_"
        f"{elas_tag}_bound-{_sanitize(carbon_price_bound)}_lvl-{club_state.lever_tag()}"
    )
    if supply:
        context = f"{context}_{supply}"
    members = club_state.sorted_members()
    members_tag = "IN-" + "-".join(members) if members else "IN-none"
    # PolicyState (--game price / levers): members whose own policy differs from the
    # anchor's. '' for a ClubState and for a uniform PolicyState, so those keep their key.
    policy_tag = getattr(club_state, "policy_tag", lambda: "")()

    if not policy_tag:
        full_key = f"{context}_{members_tag}"
        if len(full_key) <= MAX_KEY_LEN:
            return full_key
        members_hash = hashlib.sha1("-".join(members).encode()).hexdigest()[:8]
        return f"{context}_members-{members_hash}"

    full_key = f"{context}_{policy_tag}_{members_tag}"
    if len(full_key) <= MAX_KEY_LEN:
        return full_key
    state_hash = hashlib.sha1(f"{'-'.join(members)}|{policy_tag}".encode()).hexdigest()[:8]
    return f"{context}_state-{state_hash}"


def cache_dir(variant: str) -> Path:
    from config import model_settings as ms
    return ms.model_output_root(variant) / "future" / "climate_club" / "cache"


_warned_curve_mismatch: set[str] = set()


def _same_curves(a, b) -> bool:
    """Structural equality of two supply_curves_by_tech dicts, treating NaN == NaN
    (plain == would flag any NaN fit parameter as a mismatch)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_curves(a[k], b[k]) for k in a)
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    return fa == fb or (math.isnan(fa) and math.isnan(fb))


def _check_cached_curves(payload: dict, drivers: dict, key: str) -> None:
    """Warn (once per key) when a schema-2 cache file was solved on different supply
    curves than this run's -- the cache key can't see a curve-data update (e.g. a
    refreshed A_11d parquet), so this is the only stale-cache signal. Schema-1 files
    carry no curves and are accepted silently."""
    cached = payload.get("supply_curves_by_tech")
    if cached is None or key in _warned_curve_mismatch:
        return
    # HBI market: its curves, conversion costs and trade costs are inputs of the same kind.
    hbi_now, hbi_cached = drivers.get("hbi_market"), payload.get("hbi_market")
    hbi_differs = hbi_now is not None and hbi_cached is not None and not _same_curves(
        {k: hbi_cached.get(k) for k in ("supply_curves", "conversion_cost")},
        {k: hbi_now.get(k) for k in ("supply_curves", "conversion_cost")})
    if hbi_differs or not _same_curves(cached, drivers.get("supply_curves_by_tech") or {}):
        _warned_curve_mismatch.add(key)
        print(
            f"  [WARN] climate-club cache {key} was solved on different supply curves than this "
            "run's (curve data changed since?). Its quantities/prices are stale; delete it or use "
            "--clear-club-cache to re-solve."
        )


def _missing_fields(cached_result: dict, hbi_market: bool = False) -> list[str]:
    """SLIM_RESULT_FIELDS a cached result lacks -- e.g. "money_flows" (consumer spending,
    schema 3) in files solved before it joined the slim payload. run_or_load_solve
    re-solves such a file rather than serving an incomplete result, so a payload
    extension upgrades the cache lazily, state by state, without a key change.
    HBI-market solves also need HBI_RESULT_FIELDS."""
    missing = [k for k in SLIM_RESULT_FIELDS if k not in cached_result]
    if hbi_market:
        missing += [k for k in HBI_RESULT_FIELDS if cached_result.get(k) is None]
    return missing


def _slim_result(result: dict) -> dict:
    out = {k: result[k] for k in SLIM_RESULT_FIELDS if k in result}
    # HBI market (--hbi-market): per-region HBI table and bilateral HBI flows; None otherwise.
    out.update({k: result[k] for k in HBI_RESULT_FIELDS if result.get(k) is not None})
    return out


def get_git_commit_hash(repo_root: Path) -> str | None:
    """Best-effort short git commit hash for run provenance; never raises."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _append_manifest(meta: dict, cache_path: Path) -> None:
    """Append one row per *new* solve to outputs/climate_club_run_manifest.csv.

    Separate from the main outputs/run_manifest.csv (run_future_scenarios.py) to
    keep that file uncluttered. Best-effort: a locked/open manifest must never
    fail the run itself.
    """
    from config import model_settings as ms
    try:
        manifest_path = ms.OUTPUTS_DIR / "climate_club_run_manifest.csv"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp": meta.get("timestamp"),
            "cache_key": meta.get("cache_key"),
            "variant": meta.get("variant"),
            "year": meta.get("year"),
            "scenario": meta.get("scenario"),
            "calib_year": meta.get("calib_year"),
            "carbon_price_bound": meta.get("carbon_price_bound"),
            "club_members": ",".join(meta.get("club_members", [])),
            "lever_flags": meta.get("lever_flags"),
            "full_cache": meta.get("full_cache"),
            "git_commit": meta.get("git_commit") or "",
            "cache_path": str(cache_path),
        }
        file_exists = manifest_path.exists()
        with open(manifest_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception as exc:
        print(f"  [WARN] Could not write climate-club run manifest: {exc}")


def run_or_load_solve(*, year: int, regions: list[str], params, drivers: dict, elasticities: dict,
                       variant: str, club_state: ClubState | PolicyState, scenario: str, calib_year: str,
                       carbon_price_bound: str, full_cache: bool = False,
                       force_recompute: bool = False, export_diagnostics: bool = False,
                       log_dir=None, verbose: bool = False) -> dict:
    """Return a solve_trade_model() result for this club state, from cache if available.

    Cache misses call solve_trade_model() with export_diagnostics/log_dir/verbose
    defaulting to off -- the ABM never triggers the LaTeX/PDF export or a solver log
    file on its own; see docs/climate_club_guide.md for why that's safe to skip
    entirely rather than special-casing a "reference run". run_climate_club.py's
    --export-diagnostics flag is the one caller that overrides these, for a single
    forced solve, and passes force_recompute=True alongside it since a cache hit
    would otherwise skip the solve (and its side effects) entirely.
    """
    key = build_cache_key(
        variant=variant, year=year, scenario=scenario, calib_year=calib_year,
        elasticities=elasticities, carbon_price_bound=carbon_price_bound, club_state=club_state,
        supply=supply_tag(drivers),
    )
    c_dir = cache_dir(variant)
    c_dir.mkdir(parents=True, exist_ok=True)
    cache_path = c_dir / f"climate_club_cache_{key}.pkl"

    if os.path.exists(_fs_path(cache_path)) and not force_recompute:
        with open(_fs_path(cache_path), "rb") as fh:
            payload = pickle.load(fh)
        missing = _missing_fields(payload["result"], hbi_market=drivers.get("hbi_market") is not None)
        if not missing:
            _check_cached_curves(payload, drivers, key)
            return payload["result"]
        print(f"  cached solve {key} lacks {missing} (older cache schema) -- re-solving.")

    variant_spec = resolve_variant(variant)
    result = variant_spec.solve_trade_model(
        year, regions, params, drivers, elasticities,
        export_diagnostics=export_diagnostics, log_dir=log_dir, verbose=verbose,
    )

    status = result.get("status")
    if status not in _STATUS_OK:
        print(f"  [WARN] climate-club solve abnormal status (key={key}): {status}")

    stored_result = result if full_cache else _slim_result(result)
    from config import model_settings as ms
    meta = {
        "cache_key": key,
        "variant": variant,
        "year": year,
        "scenario": scenario,
        "calib_year": calib_year,
        "elasticities": elasticities,
        "carbon_price_bound": carbon_price_bound,
        "supply": supply_tag(drivers),
        "co2_int_source": drivers.get("co2_int_source") or ms.CO2_INT_SOURCE,
        "cbam_basis": drivers.get("cbam_basis") or ms.CBAM_BASIS_DEFAULT,
        "cbam_import_weight": float(drivers.get("cbam_import_weight") or 0.0),
        "cbam_rebate_import_weight": drivers.get("cbam_rebate_import_weight"),
        "cbam_blend_basis": drivers.get("cbam_blend_basis") or ms.CBAM_BLEND_BASIS_DEFAULT,
        "scrap_cap_Mt": drivers.get("scrap_cap_Mt"),
        "hbi_market": drivers.get("hbi_market") is not None,
        "hbi_import_surcharge": (drivers.get("hbi_market") or {}).get("import_surcharge"),
        "hbi_sigma_dom": (drivers.get("hbi_market") or {}).get("sigma_dom"),
        "hbi_sigma_imp": (drivers.get("hbi_market") or {}).get("sigma_imp"),
        "club_members": list(club_state.sorted_members()),
        # PolicyState only: every member's own price/levers (None for the membership game).
        "club_policies": (club_state.as_dict()["policies"] if hasattr(club_state, "policy_tag") else None),
        "lever_flags": {
            "cbam_enabled": club_state.cbam_enabled,
            "export_subsidy_enabled": club_state.export_subsidy_enabled,
        },
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit_hash(ms.BASE_DIR),
        "full_cache": full_cache,
        "cache_schema": CACHE_SCHEMA,
    }
    # Written to a temporary file and moved into place, so a parallel run reading this key
    # never sees a half-written pickle.
    tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    with open(_fs_path(tmp_path), "wb") as fh:
        pickle.dump({
            "result": stored_result, "meta": meta, "cache_schema": CACHE_SCHEMA,
            "supply_curves_by_tech": drivers.get("supply_curves_by_tech") or {},
            "hbi_market": drivers.get("hbi_market"),
        }, fh)
    for attempt in range(20):
        try:
            os.replace(_fs_path(tmp_path), _fs_path(cache_path))
            break
        except PermissionError:  # Windows: a reader has the file open
            time.sleep(0.5 * (attempt + 1))
    else:
        os.remove(_fs_path(tmp_path))  # another run wrote the same solve; keep that one

    _append_manifest(meta, cache_path)
    return stored_result


def payoff_components_path(variant: str) -> Path:
    return cache_dir(variant) / PAYOFF_COMPONENTS_FILENAME


def upsert_payoff_components(variant: str, rows: list[dict]) -> Path | None:
    """Merge per-(cache_key, region) payoff-indicator rows into this variant's
    payoff_components.parquet (newer rows win on duplicate keys).

    The table holds every indicator and component compute_regional_payoffs() returns,
    for every club state any run has evaluated -- so a trajectory can be re-scored
    under a different DecisionCriteria offline, without loading pickles or solving.
    Best-effort: a locked/unreadable file never fails the run itself.

    Safe for parallel runs: the read-merge-write happens under a lock file, and the table
    is replaced atomically (written to a temporary file first). An in-place write without
    these corrupted the table when two batches finished a game at the same moment.
    """
    if not rows:
        return None
    import pandas as pd

    path = payoff_components_path(variant)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _table_lock(path):
            new = pd.DataFrame(rows)
            if path.exists():
                new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
            new = new.drop_duplicates(subset=["cache_key", "region"], keep="last")
            write_parquet_atomic(new, path)
        return path
    except Exception as exc:
        print(f"  [WARN] Could not update climate-club payoff components table: {exc}")
        return None


@contextmanager
def _table_lock(path: Path, timeout_s: float = 600.0, stale_s: float = 600.0):
    """Exclusive lock for `path`, held as a lock file next to it. A lock older than `stale_s`
    was left by a crashed run and is taken over (the table update itself takes seconds)."""
    lock = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale_s:
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"Could not lock {path} within {timeout_s:.0f} s.")
            time.sleep(0.2)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def write_parquet_atomic(df, path: Path, attempts: int = 20) -> None:
    """Write `df` to a temporary file and move it over `path`: a reader or a crash never sees
    a half-written table. Retries the move, which Windows refuses while a reader has it open."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    try:
        for attempt in range(attempts):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(0.5)
    finally:
        tmp.unlink(missing_ok=True)


def clear_cache(variant: str) -> int:
    """Delete every cached solve (and the derived payoff-components table) for this
    variant's climate-club cache dir.

    Safe to call any time -- the cache is fully regenerable and deterministic;
    nothing else depends on it persisting. Returns the number of solve files removed.
    """
    c_dir = cache_dir(variant)
    if not c_dir.exists():
        return 0
    removed = 0
    for f in c_dir.glob("climate_club_cache_*.pkl"):
        os.remove(_fs_path(f))
        removed += 1
    components = payoff_components_path(variant)
    if components.exists():
        components.unlink()
    return removed


def cache_summary(variant: str) -> dict:
    """File count and total size (bytes) of this variant's climate-club cache, for
    the one-line summary run_climate_club.py prints after each run."""
    c_dir = cache_dir(variant)
    if not c_dir.exists():
        return {"file_count": 0, "total_bytes": 0, "cache_dir": str(c_dir)}
    files = list(c_dir.glob("climate_club_cache_*.pkl"))
    return {
        "file_count": len(files),
        "total_bytes": sum(os.path.getsize(_fs_path(f)) for f in files),
        "cache_dir": str(c_dir),
    }
