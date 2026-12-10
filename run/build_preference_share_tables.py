"""Build preference-share PDF tables from a validation run's calibration cache.

Reads the `full_results_cache.pkl` produced by `run_history_validation.py` (no re-solve
needed) and renders, for every calibrated year in the requested range, the two Armington/CES
preference-share parameters computed in `src/parameters.py::calibrate_model_params`:

  * alpha (import-import share): bilateral origin-destination weight determining how a
    destination region splits its import demand across origin regions. Rendered as one
    region x region matrix per year (rows = destination/importer, columns = origin/exporter).
  * theta_ces (import-domestic share, `delta_dom`): per-region weight between domestic and
    imported goods in total consumption. Rendered as a single region x year table, since it
    has no bilateral dimension to spread across separate pages.

These two are unaffected by the green-grey (technology) nest -- calibrate_model_params has no
branching on it. The technology-level counterpart, alpha_imp_tech (bilateral share split by
fossil/RES), is a different parameter only produced inside individual `run_future_scenarios.py
--run-model green-grey` runs, not by run_history_validation.py. If `--green-grey-cache` is
given (or auto-discovered), a further section renders alpha_imp_tech as one region x region
matrix per technology, pulled from that cache's `scenarios_dfs`.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
import report_tables as rt

LANDSCAPE_FIGSIZE = rt.LANDSCAPE_FIGSIZE
GREEN_GREY_CACHE_DIR = ms.OUTPUTS_DIR / "output_no_cet" / "future" / "green_grey" / "cache"


def load_yearly_params(cache_path: Path) -> tuple[dict, list[str]]:
    with open(cache_path, "rb") as fh:
        cache = pickle.load(fh)
    yearly_params = cache[ms.CACHE_KEY_YEARLY_PARAMS]
    regions = cache[ms.CACHE_KEY_REGIONS]
    return yearly_params, regions


def alpha_matrix(df_alpha: pd.DataFrame, regions: list[str]) -> pd.DataFrame:
    """Square matrix[row=destination j, col=origin i] = alpha_ij (import-import share).

    alpha_ij = (q_i/QM_j) * (p_i/PM0_j)^sigma_imp (src/parameters.py) is a CES calibration
    parameter, not a value share -- it has no reason to sum to 1 across origins for a given
    destination, since it also absorbs each origin's relative price at the calibration point.
    """
    pivot = df_alpha.pivot(index="j", columns="i", values="alpha")
    pivot = pivot.reindex(index=regions, columns=regions).fillna(0.0)
    pivot.index.name = "destination_region"
    pivot.columns.name = "origin_region"
    return pivot


def theta_table(yearly_params: dict, regions: list[str], years: list[int]) -> pd.DataFrame:
    """region x year matrix of theta_ces (delta_dom, import-domestic share)."""
    columns = {}
    for yr in years:
        df_theta_ces = yearly_params[yr][1]
        columns[yr] = df_theta_ces.set_index("j")["delta_dom"]
    table = pd.DataFrame(columns).reindex(index=regions)
    table.index.name = "region"
    return table


def _long_path(path: Path) -> str:
    """Windows long-path-safe string for `path` (cache filenames can exceed MAX_PATH)."""
    resolved = str(Path(path).resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def find_default_green_grey_cache(calib_year: str) -> Path | None:
    """Most recently modified green-grey cache for `calib_year` at the default elasticities
    (cache-key segment `cal-<yy>_sdom.._simp.._stech..`), if any -- the un-swept baseline
    profile for that calibration year, as opposed to the elasticity-sensitivity variants."""
    if not GREEN_GREY_CACHE_DIR.exists():
        return None
    elas = ms.DEFAULT_ELAS
    cal = str(calib_year)[-2:] if str(calib_year).isdigit() else str(calib_year)
    pattern = (f"green-grey_*_cal-{cal}_sdom{elas['sigma_dom']:.1f}_simp{elas['sigma_imp']:.1f}"
               f"_stech{elas['sigma_tech']:.1f}_*.pkl")
    candidates = sorted(
        GREEN_GREY_CACHE_DIR.glob(pattern),
        key=lambda p: os.stat(_long_path(p)).st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_green_grey_alpha_tech(cache_path: Path, scenario: str | None = None) -> tuple[pd.DataFrame, str, dict]:
    """alpha_imp_tech (columns e, i, j, alpha, year) for one scenario in a green-grey future
    cache. This is a calibration parameter, not a policy outcome, so it is identical across
    the CO2-price policy scenarios within a given cache -- any one scenario is representative."""
    with open(_long_path(cache_path), "rb") as fh:
        cache = pickle.load(fh)
    scenarios_dfs = cache.get("scenarios_dfs", {})
    if not scenarios_dfs:
        raise ValueError(f"No scenarios found in {cache_path}")

    if scenario is not None:
        matches = [key for key in scenarios_dfs if scenario in key]
        if not matches:
            raise ValueError(f"--green-grey-scenario {scenario!r} matched none of {sorted(scenarios_dfs)} in {cache_path}")
        scenario_key = matches[0]
    else:
        scenario_key = next(iter(scenarios_dfs))

    df = scenarios_dfs[scenario_key].get("alpha_imp_tech", pd.DataFrame())
    if df.empty:
        raise ValueError(f"Scenario {scenario_key!r} in {cache_path} has no alpha_imp_tech data")
    return df, scenario_key, cache.get("meta", {}) or {}


def alpha_tech_matrix(df_alpha_tech: pd.DataFrame, tech: str, regions: list[str]) -> pd.DataFrame:
    """Square matrix[row=destination j, col=origin i] = alpha_imp_tech for one technology."""
    data = df_alpha_tech[df_alpha_tech["e"] == tech]
    pivot = data.pivot(index="j", columns="i", values="alpha")
    pivot = pivot.reindex(index=regions, columns=regions).fillna(0.0)
    pivot.index.name = "destination_region"
    pivot.columns.name = "origin_region"
    return pivot


def render_green_grey_title_page(
    pdf: PdfPages,
    cache_path: Path,
    scenario_key: str,
    meta: dict,
    regions: list[str],
):
    fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
    fig.text(0.5, 0.85, "Technology-Level (Green-Grey) Preference Shares", ha="center", fontsize=20, weight="bold")
    lines = [
        f"Source cache: {cache_path}",
        f"Scenario shown: {scenario_key} (alpha_imp_tech is identical across the CO2-price policy",
        "  scenarios within this cache -- it's a calibration parameter, not a policy outcome).",
        f"calib_year={meta.get('calib_year')}, elasticity_profile={meta.get('elasticity_profile')}, "
        f"projection_years={meta.get('projection_years')}, green_grey_share_mode={meta.get('green_grey_share_mode')}",
        f"Regions ({len(regions)}): {', '.join(regions)}",
        "",
        "One region x region matrix per technology (fossil, RES): rows = destination region",
        "(importer), columns = origin region (exporter), cell = alpha_imp_tech[e,i,j] -- the same",
        "kind of price-adjusted CES calibration parameter as the aggregate alpha table above, but",
        "calibrated separately per technology. Only produced by green-grey `run_future_scenarios.py`",
        "runs (not by run_history_validation.py), so this reflects one calibration year (the run's",
        "base year), not a multi-year sweep.",
    ]
    fig.text(0.08, 0.72, "\n".join(lines), fontsize=11, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def render_title_page(
    pdf: PdfPages,
    cache_path: Path,
    years: list[int],
    regions: list[str],
    missing_years: list[int],
):
    fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
    fig.text(0.5, 0.85, "Preference Share Tables", ha="center", fontsize=20, weight="bold")
    lines = [
        f"Source cache: {cache_path}",
        f"Years: {years[0]}-{years[-1]}" + (f"  (missing from cache: {missing_years})" if missing_years else ""),
        f"Regions ({len(regions)}): {', '.join(regions)}",
        "",
        "Table 1 (import-domestic share, theta_ces): rows = region, columns = calibration year.",
        "  CES weight between domestically-produced and imported goods in that region's total",
        "  consumption -- closer to 1 means the region's calibrated base year favored domestic supply.",
        "",
        "Tables 2..N (import-import share, alpha): one region x region matrix per calibration year.",
        "  Rows = destination region (importer), columns = origin region (exporter), cell = alpha_ij,",
        "  the CES calibration parameter destination j places on origin i in its import demand",
        "  (q_i/QM_j)*(p_i/PM0_j)^sigma_imp -- a price-adjusted quantity share, not a plain value",
        "  share, so rows do not sum to 1.",
    ]
    fig.text(0.08, 0.72, "\n".join(lines), fontsize=11, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build PDF tables of calibrated preference shares (alpha, theta_ces) across calibration years."
    )
    parser.add_argument("--cache", default=None, help="Path to a full_results_cache.pkl from run_history_validation.py.")
    parser.add_argument("--year-start", type=int, default=ms.VALID_YEAR_MIN)
    parser.add_argument("--year-end", type=int, default=ms.VALID_YEAR_MAX)
    parser.add_argument("--output-pdf", default=None)
    parser.add_argument(
        "--green-grey-cache",
        default=None,
        help="Path to a future_results_cache_green-grey_*.pkl from `run_future_scenarios.py "
             "--run-model green-grey` to add a technology-level alpha_imp_tech section. If omitted, "
             f"the most recently modified *_calib-{{--green-grey-calib-year}}_elas-default.pkl under "
             f"{GREEN_GREY_CACHE_DIR} is used if one exists; pass --skip-green-grey to omit this section entirely.",
    )
    parser.add_argument("--green-grey-calib-year", default="2022", help="Calibration year to auto-discover a green-grey cache for (default: 2022).")
    parser.add_argument("--green-grey-scenario", default=None, help="Substring to pick a scenario if the cache has more than one (rarely matters, see above).")
    parser.add_argument("--skip-green-grey", action="store_true", help="Omit the technology-level (green-grey) section entirely.")
    args = parser.parse_args()

    cache_path = Path(args.cache) if args.cache else ms.model_output_root() / "validation" / "full_results_cache.pkl"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{cache_path} not found. Run `run_history_validation.py` first."
        )
    output_pdf = (
        Path(args.output_pdf)
        if args.output_pdf
        else ms.model_output_root() / "validation" / f"preference_share_tables_{args.year_start}-{args.year_end}.pdf"
    )
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    yearly_params, regions = load_yearly_params(cache_path)
    regions = sorted(regions)
    requested_years = list(range(args.year_start, args.year_end + 1))
    years = [y for y in requested_years if y in yearly_params]
    missing_years = [y for y in requested_years if y not in yearly_params]
    if missing_years:
        print(f"[WARN] years not present in {cache_path}, skipping: {missing_years}")
    if not years:
        raise ValueError(f"None of the requested years {requested_years} are present in {cache_path}")

    green_grey_cache_path = (
        Path(args.green_grey_cache) if args.green_grey_cache
        else (None if args.skip_green_grey else find_default_green_grey_cache(args.green_grey_calib_year))
    )
    if green_grey_cache_path is None and not args.skip_green_grey:
        print(
            f"[WARN] no green-grey cache found for calib_year={args.green_grey_calib_year} in {GREEN_GREY_CACHE_DIR}; "
            "skipping technology-level (alpha_imp_tech) section. Pass --green-grey-cache to point at one explicitly."
        )

    with PdfPages(output_pdf) as pdf:
        render_title_page(pdf, cache_path, years, regions, missing_years)

        theta = theta_table(yearly_params, regions, years)
        rt.render_table_page(
            pdf,
            theta.round(4),
            "Import-domestic preference shares (theta_ces)",
            subtitle="Rows = region, columns = calibration year. Value = CES weight on domestic supply (delta_dom).",
        )

        for yr in years:
            df_alpha = yearly_params[yr][0]
            table = alpha_matrix(df_alpha, regions)
            rt.render_table_page(
                pdf,
                table.round(4),
                f"Import-import preference shares (alpha), {yr}",
                subtitle="Rows = destination region (importer), columns = origin region (exporter). Price-adjusted quantity share, not a value share.",
            )

        if green_grey_cache_path is not None:
            df_alpha_tech, scenario_key, meta = load_green_grey_alpha_tech(green_grey_cache_path, args.green_grey_scenario)
            gg_regions = sorted(set(df_alpha_tech["i"]) | set(df_alpha_tech["j"]))
            render_green_grey_title_page(pdf, green_grey_cache_path, scenario_key, meta, gg_regions)
            for tech in sorted(df_alpha_tech["e"].unique()):
                table = alpha_tech_matrix(df_alpha_tech, tech, gg_regions)
                rt.render_table_page(
                    pdf,
                    table.round(4),
                    f"Technology-level import-import preference shares (alpha_imp_tech), {tech}",
                    subtitle=f"Rows = destination region (importer), columns = origin region (exporter). calib_year={meta.get('calib_year')}.",
                )

    print(f"Wrote {output_pdf}")


if __name__ == "__main__":
    main()
