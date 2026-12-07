"""Unified model solver for CET and no-CET variants.

This module implements the Mixed Complementarity Problem (MCP) formulation for the
steel trade model with support for both per-technology (green vs grey) and aggregate
trade flows.

Key Features
    - Multi-technology CES nesting: Separates green (RES/HBI) and grey (fossil)
      steel with independent supply and demand elasticities.
    - Bilateral trade flows: Disaggregated as q_ij_e[e,i,j] (technology, origin, destination).
    - Per-technology supply curves: pluggable functional forms (exponential, power,
      linear, log-linear, or a stylised elasticity fallback), dispatched per region via
      the SupplyCurve registry in src/supply_curves.py.
    - CES demand allocation: Technologies compete via a shared sigma_tech elasticity
      (used by both the domestic and import demand nests).
    - Diagnostic outputs: Includes per-tech prices, quantities, and tech_demand_ratio
      to detect allocation failures.

Key Parameter
    - sigma_tech: Substitution elasticity between technologies, shared by the
      domestic and import demand nests.

Usage Example
    from core_equation import solve_trade_model
    result = solve_trade_model(
        year=2030,
        regions=["CHA", "EUR", "USA"],
        params=(df_alpha, df_theta_ces, df_base_levels),
        drivers={"green_grey_nest": "ces", "supply_curves_by_tech": {...}},
        elasticities={"sigma_tech": 3.0, ...},
        variant="no_cet"
    )
    # Access per-tech flows:
    q_ij_tech = result["q_ij_e"]  # [e,i,j] matrix
    tech_ratio = result["_tech_demand_ratio"]  # Health diagnostic
"""

from __future__ import annotations

import math
import sys
from typing import Literal
import pandas

from config import model_settings as ms
from policy import (compute_carbon_policy, compute_cbam_gaps, cbam_basis_from_drivers, cbam_blend_basis_from_drivers,
                    cbam_import_weight_from_drivers, cbam_rebate_import_weight_from_drivers)
from gamspy import Container, Options, Set, Alias, Parameter, Variable, Equation, Model, Sum
from gamspy.math import exp as gexp
from utils.model_pdf import append_equations_to_tex, export_model_to_pdf
from supply_curves import curve_class_for, group_curves_by_type

ModelVariant = Literal["cet", "no_cet"]

# =============================================================
# DRI Share Data Loading (for data-driven green/grey split)
# =============================================================
# Module-level cache for DRI_Share data from A_7_CBAM_merged{,_ATLAS}.parquet, keyed by
# region set so a REMIND call and an ATLAS call within the same process never share a
# stale cached frame.
_DRI_SHARE_DF_BY_REGION_SET: dict[str, pandas.DataFrame] = {}


def _load_dri_share_df(region_set: str | None = None):
    """Load and cache the DRI_Share data from parquet file.

    Returns:
        pandas.DataFrame: DataFrame with columns [Scenario, Year, <region col>, DRI_Share, ...]
        -- the region column is "REGION" for REMIND, "ATLAS_REGION" for ATLAS (see
        config.model_settings.region_set_column("CBAM", ...)).

    Raises:
        FileNotFoundError: If the parquet file does not exist.
    """
    rs = region_set or ms.REGION_SET
    if rs in _DRI_SHARE_DF_BY_REGION_SET:
        return _DRI_SHARE_DF_BY_REGION_SET[rs]

    path = ms.model_input_path(ms.region_set_file("CBAM", rs))
    if not path.exists():
        raise FileNotFoundError(
            f"DRI share data not found at {path}. "
            f"Check REGION_SET_FILES['{rs}']['CBAM'] in model_settings.py or ensure the file exists."
        )
    df = pandas.read_parquet(path)
    _DRI_SHARE_DF_BY_REGION_SET[rs] = df
    return df


def _get_dri_share(df_dri, scenario, year, region, fallback=None, region_col="REGION"):
    """Lookup DRI_Share for a specific scenario/year/region combination.

    Falls back to World average if region-specific data is missing, then to fallback value.

    Args:
        df_dri: DataFrame with DRI_Share data (from _load_dri_share_df())
        scenario: Scenario name (e.g., "PkBudg1000")
        year: Year (e.g., 2030)
        region: Region code (e.g., "CHA")
        fallback: Fallback value if no data found (default: ms.GREEN_GREY_RES_SHARE)
        region_col: Region-code column name in df_dri -- "REGION" for REMIND,
            "ATLAS_REGION" for ATLAS (see config.model_settings.region_set_column).

    Returns:
        float: DRI_Share value between 0 and 1
    """
    if fallback is None:
        fallback = ms.GREEN_GREY_RES_SHARE

    # Try exact match: scenario + year + region
    mask = (
        (df_dri["Scenario"] == scenario) &
        (df_dri["Year"] == year) &
        (df_dri[region_col] == region)
    )
    result = df_dri.loc[mask, "DRI_Share"]
    if len(result) > 0:
        return float(result.iloc[0])

    # Fallback to World average for same scenario/year -- only REMIND's file carries a
    # "World" aggregate row; the ATLAS mirror file has none, so this never matches there.
    mask_world = (
        (df_dri["Scenario"] == scenario) &
        (df_dri["Year"] == year) &
        (df_dri[region_col] == "World")
    )
    result_world = df_dri.loc[mask_world, "DRI_Share"]
    if len(result_world) > 0:
        print(f"[WARN] DRI_Share not found for {scenario}/{year}/{region}, using World average")
        return float(result_world.iloc[0])

    # Final fallback
    print(f"[ERROR] No DRI_Share found for {scenario}/{year}/{region} or World")
    return float(fallback)


# =============================================================
# A_5b Technology-Share Data Loading (for data-driven per-technology demand split)
# =============================================================
# Distinct from _load_dri_share_df/_get_dri_share above, which load
# A_7_CBAM_merged{,_ATLAS}.parquet (carbon/emissions data). This loads A_5b
# (demand/technology-share data) instead -- kept as separate sources so each file
# stays scoped to its own role in the pipeline (see config/model_settings.py's
# GREEN_GREY_SHARE_MODE docstring for the full reasoning).
_TECH_SHARE_DF_BY_REGION_SET: dict[str, pandas.DataFrame] = {}


def _load_tech_share_df(region_set: str | None = None):
    """Load and cache A_5b's per-technology demand-share data.

    Returns:
        pandas.DataFrame: columns [scenario, Year, <region col>, DRI_Share,
        BF_BOF_Share, SCRAP_Share, ...] -- the region column is "remind_region" for
        REMIND, "atlas_region" for ATLAS (see
        config.model_settings.region_set_column("HBI_SHARE", ...)).

    Raises:
        FileNotFoundError: If the parquet file does not exist.
    """
    rs = region_set or ms.REGION_SET
    if rs in _TECH_SHARE_DF_BY_REGION_SET:
        return _TECH_SHARE_DF_BY_REGION_SET[rs]

    path = ms.model_input_path(ms.region_set_file("HBI_SHARE", rs))
    if not path.exists():
        raise FileNotFoundError(
            f"A_5b technology-share data not found at {path}. "
            f"Check REGION_SET_FILES['{rs}']['HBI_SHARE'] in model_settings.py or ensure the file exists."
        )
    df = pandas.read_parquet(path)
    _TECH_SHARE_DF_BY_REGION_SET[rs] = df
    return df


def _get_tech_shares(df_shares, scenario, year, region, active_techs, region_col="remind_region"):
    """Look up each active technology's A_5b-driven demand share for one
    scenario/year/region.

    2-tech (fossil+RES active, "scrap" not in active_techs): RES = DRI_Share,
    fossil = 1 - DRI_Share (i.e. BF_BOF_Share + SCRAP_Share combined) -- scrap's
    share stays folded into fossil's, matching the "combined" grey supply curve used
    in this configuration (see config.model_settings.GREY_SUPPLY_SOURCES).
    3-tech ("scrap" in active_techs): RES = DRI_Share, fossil = BF_BOF_Share,
    scrap = SCRAP_Share -- read directly, since the three already sum to 1.0.

    Falls back to a World average, then to an equal split across active_techs, if
    region-specific data is missing (mirroring _get_dri_share's fallback chain).
    """
    def _row_shares(mask):
        row = df_shares.loc[mask]
        if row.empty:
            return None
        dri_share = float(row["DRI_Share"].iloc[0])
        if "scrap" in active_techs:
            return {
                "RES": dri_share,
                "fossil": float(row["BF_BOF_Share"].iloc[0]),
                "scrap": float(row["SCRAP_Share"].iloc[0]),
            }
        return {"RES": dri_share, "fossil": 1.0 - dri_share}

    mask = (
        (df_shares["scenario"] == scenario) &
        (df_shares["Year"] == year) &
        (df_shares[region_col] == region)
    )
    shares = _row_shares(mask)
    if shares is not None:
        return shares

    mask_world = (
        (df_shares["scenario"] == scenario) &
        (df_shares["Year"] == year) &
        (df_shares[region_col] == "World")
    )
    shares = _row_shares(mask_world)
    if shares is not None:
        print(f"[WARN] A_5b share data not found for {scenario}/{year}/{region}, using World average")
        return shares

    print(f"[ERROR] No A_5b share data found for {scenario}/{year}/{region} or World; using an equal split.")
    equal_share = 1.0 / len(active_techs)
    return {tech: equal_share for tech in active_techs}


def _homogeneous_alpha(df_alpha, regions):
    """Return an off-diagonal alpha table with equal shares across origins."""

    if df_alpha is None or getattr(df_alpha, "empty", True):
        return pandas.DataFrame(columns=["i", "j", "alpha"])

    out = df_alpha[[c for c in ["i", "j", "alpha"] if c in df_alpha.columns]].copy()
    if not {"i", "j"}.issubset(out.columns):
        return out

    n_regions = len(list(regions))
    if n_regions <= 1:
        return out

    out["alpha"] = 0.0
    out.loc[out["i"] != out["j"], "alpha"] = 1.0 / float(n_regions - 1)
    return out


def _export_parameter_records(records, id_columns, value_name="alpha"):
    """Return a parameter record frame using the correct GAMSPy value column."""
    value_column = "value" if "value" in records.columns else "level" if "level" in records.columns else None
    if value_column is None:
        raise KeyError(f"Expected a GAMSPy value column in {list(records.columns)}")
    selected_columns = list(dict.fromkeys([*id_columns, value_column]))
    return records[selected_columns].rename(columns={value_column: value_name})


def _unscale_quantity_records(records, id_columns, value_name, scale):
    """Return quantity records in original units after internal normalization."""
    value_column = "value" if "value" in records.columns else "level" if "level" in records.columns else None
    if value_column is None:
        raise KeyError(f"Expected a GAMSPy value column in {list(records.columns)}")
    selected_columns = list(dict.fromkeys([*id_columns, value_column]))
    out = records[selected_columns].rename(columns={value_column: value_name}).copy()
    out[value_name] = out[value_name] * scale
    return out


def _price_reporting(regions, flows, prod_price, dom_sales, production, tc, cbam, rebate, carbon_cost):
    """Prices per tonne and money flows from a solved equilibrium (post-solve reporting only).

    The model's regional prices pd/pm/pm_e/pdc are CES price indices; this adds the
    EUR/t prices buyers actually pay and the money flows behind them. Pure pandas, no
    GAMSPy dependency. Quantities in tonnes, prices in EUR/t, values in EUR.

    Inputs (long format, tech column "e"; single-tech callers pass one tech label):
        flows        DataFrame [e, i, j, q]   bilateral shipments i -> j (i != j)
        prod_price   {(e, i): EUR/t}          producer price pd_e (incl. i's carbon cost)
        dom_sales    DataFrame [e, j, q]      domestic sales of own production
        production   DataFrame [e, i, q]      production
        tc           {(i, j): rate}           ad-valorem trade wedge (freight + tariff)
        cbam         {(e, i, j): EUR/t}       CBAM charged in j on (e, i)
        rebate       {(e, i, j): EUR/t}       export rebate paid by i on flows to j
        carbon_cost  {(e, i): EUR/t}          domestic carbon cost per tonne produced

    Returns dict:
        p_ij_e          [e, i, j, quantity, p_prod, p_trade, p_cbam, p_rebate, p_deliv]
                        p_deliv = p_prod*(1+tc) + cbam - rebate, as in eq_qij_dem/eq_pm_e_def
        pm_avg_e        [e, region, imports_t, pm_avg]   average import price per tonne by tech
        price_per_tonne [region, pd_avg, pm_avg, pc_avg]  average domestic-sales, import and
                        consumer (all tonnes received) prices per tonne
        money_flows     [region, spending, spending_prod, spending_trade, spending_cbam,
                        spending_rebate, cbam_revenue, rebate_cost, carbon_revenue_dom]
                        spending = spending_prod + spending_trade + spending_cbam - spending_rebate
                        (what the region's buyers pay); cbam_revenue = CBAM collected by the
                        region as importer; rebate_cost = rebates paid by the region as exporter;
                        carbon_revenue_dom = domestic carbon price on the region's production.
    Averages carry a composition effect (they move when buyers switch suppliers even if no
    price changes) -- read them next to the CES indices, which are the welfare-relevant prices.
    """
    f = flows[flows["i"] != flows["j"]].copy()
    f["p_prod"] = [prod_price.get((e, i), float("nan")) for e, i in zip(f["e"], f["i"])]
    f["p_trade"] = f["p_prod"] * [tc.get((i, j), 0.0) for i, j in zip(f["i"], f["j"])]
    f["p_cbam"] = [cbam.get((e, i, j), 0.0) for e, i, j in zip(f["e"], f["i"], f["j"])]
    f["p_rebate"] = [rebate.get((e, i, j), 0.0) for e, i, j in zip(f["e"], f["i"], f["j"])]
    f["p_deliv"] = f["p_prod"] + f["p_trade"] + f["p_cbam"] - f["p_rebate"]
    for part in ("p_prod", "p_trade", "p_cbam", "p_rebate", "p_deliv"):
        f["v_" + part] = f["q"] * f[part]

    d = dom_sales.copy()
    d["p"] = [prod_price.get((e, j), float("nan")) for e, j in zip(d["e"], d["j"])]
    d["v"] = d["q"] * d["p"]

    def _div(num, den):
        return num / den.where(den > 0)

    imp_e = f.groupby(["e", "j"], observed=False)[["q", "v_p_deliv"]].sum()
    pm_avg_e = pandas.DataFrame({
        "imports_t": imp_e["q"],
        "pm_avg": _div(imp_e["v_p_deliv"], imp_e["q"]),
    }).reset_index().rename(columns={"j": "region"})

    by_j = f.groupby("j", observed=False)[["q", "v_p_prod", "v_p_trade", "v_p_cbam", "v_p_rebate", "v_p_deliv"]].sum().reindex(regions).fillna(0.0)
    dom = d.groupby("j", observed=False)[["q", "v"]].sum().reindex(regions).fillna(0.0)
    tonnes = dom["q"] + by_j["q"]
    spending = dom["v"] + by_j["v_p_deliv"]
    price_per_tonne = pandas.DataFrame({
        "region": regions,
        "pd_avg": _div(dom["v"], dom["q"]).values,
        "pm_avg": _div(by_j["v_p_deliv"], by_j["q"]).values,
        "pc_avg": _div(spending, tonnes).values,
    })

    rebate_paid = f.groupby("i", observed=False)["v_p_rebate"].sum().reindex(regions).fillna(0.0)
    p = production.copy()
    p["cp"] = [carbon_cost.get((e, i), 0.0) for e, i in zip(p["e"], p["i"])]
    carbon_rev = (p["q"] * p["cp"]).groupby(p["i"]).sum().reindex(regions).fillna(0.0)
    money_flows = pandas.DataFrame({
        "region": regions,
        "spending": spending.values,
        "spending_prod": (dom["v"] + by_j["v_p_prod"]).values,
        "spending_trade": by_j["v_p_trade"].values,
        "spending_cbam": by_j["v_p_cbam"].values,
        "spending_rebate": by_j["v_p_rebate"].values,
        "cbam_revenue": by_j["v_p_cbam"].values,
        "rebate_cost": rebate_paid.values,
        "carbon_revenue_dom": carbon_rev.values,
    })

    p_ij_e = f[["e", "i", "j", "q", "p_prod", "p_trade", "p_cbam", "p_rebate", "p_deliv"]].rename(columns={"q": "quantity"})
    return {"p_ij_e": p_ij_e, "pm_avg_e": pm_avg_e, "price_per_tonne": price_per_tonne, "money_flows": money_flows}


def _zero_beta_flags(df_beta_dom, df_beta_imp, regions, techs=("fossil", "RES")):
    """Classify exactly-degenerate (tech, region) technology-share combinations.

    Only meaningful when a caller has forced a beta share to exactly 0/1 (e.g. via
    drivers["tech_share_override"]) -- the normal equal-split default and fractional
    A_5b-driven shares never trigger any of these flags. Pure pandas/Python, no
    GAMSPy dependency, so it's independently testable.

    Returns four dicts keyed by (tech, region) (imp_zero_everywhere is keyed by tech only):
      zero_beta_dom       -- beta_dom[tech,reg] == 0.0
      zero_beta_imp       -- beta_imp[tech,reg] == 0.0
      imp_zero_everywhere -- beta_imp[tech,reg] == 0.0 for every region in `regions`
      zero_qsc_e          -- zero_beta_dom[(tech,reg)] AND imp_zero_everywhere[tech]; the
                              condition under which eq_mkt_qsc_e forces qsc_e[tech,reg] to
                              exactly 0 (production only vanishes if there's neither
                              domestic demand in `reg` nor import demand anywhere else).
    """
    techs = list(techs)
    beta_dom_lookup = df_beta_dom.set_index(["e", "j"])["beta_dom"].to_dict()
    beta_imp_lookup = df_beta_imp.set_index(["e", "j"])["beta_imp"].to_dict()

    zero_beta_dom = {(t, reg): (beta_dom_lookup[(t, reg)] == 0.0) for t in techs for reg in regions}
    zero_beta_imp = {(t, reg): (beta_imp_lookup[(t, reg)] == 0.0) for t in techs for reg in regions}
    imp_zero_everywhere = {t: all(zero_beta_imp[(t, reg)] for reg in regions) for t in techs}
    zero_qsc_e = {(t, reg): (zero_beta_dom[(t, reg)] and imp_zero_everywhere[t]) for t in techs for reg in regions}

    return zero_beta_dom, zero_beta_imp, imp_zero_everywhere, zero_qsc_e


def _single_tech_carbon_policy(drivers, regions, base_levels, year, scenario):
    """(carbon_price_dict, cbam_dict, export_subsidy_dict) for the single-aggregate solvers,
    picked by drivers["trade_tech"]: scrap runs use scrap-EAF's own emission factor
    (compute_carbon_policy's scrap_carbon_policy), RES runs are carbon-exempt (as RES is
    in the multi-tech model), anything else (fossil, or no trade_tech) the fossil basis.
    drivers["cbam_basis"] is ignored here: with one good, the import-mix and production-mix
    averages are that good's own emission factor, i.e. the "tech" basis."""
    carbon_price_dict, cbam_dict, _, export_subsidy_dict, scrap_policy = compute_carbon_policy(
        drivers, regions, base_levels, year, scenario
    )
    trade_tech = str(drivers.get("trade_tech", "")).strip().lower()
    if trade_tech in ("scrap", "eaf", "scrap_eaf"):
        return scrap_policy["carbon_price"], scrap_policy["cbam_matrix"], scrap_policy["export_subsidy"]
    if trade_tech in ("res", "hbi"):
        return (
            {reg: 0.0 for reg in carbon_price_dict},
            {k: 0.0 for k in cbam_dict},
            {k: 0.0 for k in export_subsidy_dict},
        )
    return carbon_price_dict, cbam_dict, export_subsidy_dict


def solve_trade_model(year, regions, params, drivers, elasticities, variant: ModelVariant = "cet",
                       export_diagnostics: bool = False, log_dir=None, verbose: bool = True):
    """Route to the appropriate solver (CET or no-CET).

    Parameters
        year (int): Target year for the projection/calibration.
        regions (list[str]): List of region codes (e.g., ["CHA", "EUR", "USA"]).
        params (tuple): Model parameters; format varies by variant.
        drivers (dict): Scenario drivers (demand paths, supply curves, green/grey nest mode).
        elasticities (dict): Substitution and supply elasticities.please
        variant (ModelVariant, optional): "cet" or "no_cet". Default: "cet".
        export_diagnostics (bool, optional): If True, the no_cet/CES solve path exports the
            model's LaTeX/PDF equation documentation for this call. Default False: this is a
            pure I/O side-effect that depends only on the equation *structure* for the
            current variant/nest, not on the data (year, drivers) going into a particular
            solve, so regenerating it on every call (the historical default) is redundant --
            callers that want the documentation refreshed should pass True on one call (e.g.
            the first solve of a run), not every call. See run_future_scenarios.py /
            run_history_validation.py for the pattern.
        log_dir (str | Path | None, optional): If None (default), solve without a PATH
            solver log file (matching the cet/legacy no_cet paths, which have never written
            one). If provided, write a per-call log file under this directory instead of the
            single shared hardcoded path used historically by the no_cet/CES path.
        verbose (bool, optional): If True (default), pass the PATH solver's console
            transcript through to stdout, matching historical behavior. Set False to
            suppress it -- useful for batch/loop callers that don't want hundreds of solver
            transcripts printed.

    Returns
        dict: Solver output with:
            - "status": Solver exit status
            - "q_ij": Bilateral aggregate flows
            - "qsc", "qd", "qm", "qdc": Quantities by region
            - "pd", "pm", "psc", "pdc": Prices
            - "q_ij_e", "qsc_e", "qd_e", "qm_e", "pd_e", "pm_e", "psc_e": Per-technology variants
            - "_tech_demand_ratio": tonnes received / exogenous demand (must be 1)
            - Other diagnostic fields

    Raises
        ValueError: If variant not in {"cet", "no_cet"} or unsupported green_grey_nest.
    """
    if variant == "cet":
        return _solve_trade_model_cet(year, regions, params, drivers, elasticities,
                                       export_diagnostics=export_diagnostics, log_dir=log_dir, verbose=verbose)
    if variant == "no_cet":
        return _solve_trade_model_no_cet(year, regions, params, drivers, elasticities,
                                          export_diagnostics=export_diagnostics, log_dir=log_dir, verbose=verbose)
    raise ValueError(f"Unsupported variant '{variant}'. Use 'cet' or 'no_cet'.")


def _solve_trade_model_no_cet(year, regions, params, drivers, elasticities,
                               export_diagnostics: bool = False, log_dir=None, verbose: bool = True):
    """Solve the no-CET steel trade model with optional per-technology (green/grey) nesting.

    This is the main solver formulating the MCP problem using GAMSPy. It supports:
    - Aggregate-only trade flows (legacy "none" mode)
    - CES per-tech nesting (nonlinear with a shared sigma_tech elasticity)

    Per-Technology (green vs grey) Structure (when tech_nest="ces"):
        1. Supply: psc_e[e,i] = scale * cost * exp(rate * qsc_e[e,i] / 1e6)
           Uses aggregate fossil supply curves; equal 1x scaling (not 2x) maintains
           price consistency across technologies and avoids elasticity collapse.
        2. Demand: qd_e[e,j] = qd[j] * beta_dom[e,j] * ((pd[j] + eps) / (pd_e[e,j] + eps)) ^ sigma_tech
           Per-tech demand is a CES nest: technologies compete for share of total demand.
           The import demand nest uses the same sigma_tech value.
        3. Bilateral: q_ij_e[e,i,j] = qm_e[e,j] * alpha[e,i,j] * ((pm_e[e,j] + eps) / (pd_e[e,i] * (1 + tc[i,j]) + eps)) ^ sigma_imp_e[e]
           Bilateral flows explicitly disaggregated by technology (fossil, RES).
        4. Market clearing: qsc_e[e,i] == qd_e[e,i] + Sum(j!=i) q_ij_e[e,i,j] (equality, exact)
           Per-tech supply must exactly equal per-tech demand + per-tech exports.

    MCP Matching Strategy:
        - Equations paired with variables via complementarity:
          * Supply equations ⟷ per-tech producer prices (psc_e); the regional "psc" output is
            a post-solve tonnage-weighted average of psc_e, not a model variable
          * Market-clearing (qsc_e, qsc) ⟷ quantities (qsc_e, qsc)
          * Demand (qd_e, qm_e) ⟷ prices (pd_e, pm_e)
          * Bilateral demand (q_ij_e) ⟷ bilateral flows
        - Ensures both price and quantity feasibility at optimum.

    Diagnostics:
        - tech_demand_ratio: physical tonnes received (sum of qd_e + imported q_ij_e) / exogenous
          demand. Must be 1 up to solver tolerance (tonnage closure eq_tonnes); NaN when demand
          is endogenous.
        - Per-tech price/quantity tables: pd_e, qd_e, qm_e, q_ij_e for inspection.

    Parameters
        year (int): Target year (used for logging/identification).
        regions (list[str]): Region codes.
        params (tuple): (df_alpha, df_theta_ces, base_levels) or (df_alpha, df_theta_ces, ..., ..., base_levels).
        drivers (dict): Contains "green_grey_nest", "supply_curves_by_tech", "exp_supply_curves", etc.
        elasticities (dict): {"sigma_dom", "sigma_imp", "sigma_tech", "eta_s", "eps_d", ...}
        export_diagnostics (bool, optional): See solve_trade_model(). Default False -- this
            path is the only one that ever does this, and it used to run unconditionally on
            every call; now it's off by default and callers opt in per-call.
        log_dir (str | Path | None, optional): See solve_trade_model(). Default None (no log
            file, matching the cet/legacy no_cet paths).
        verbose (bool, optional): See solve_trade_model(). Default True (matches historical
            always-print-to-stdout behavior).

    Returns
        dict: Solver results including:
            - "status": Solver exit code
            - "q_ij", "qsc", "qd", "qm", "qdc": Aggregate flows and quantities
            - "pd", "pm", "psc", "pdc": Aggregate prices
            - "q_ij_e", "qsc_e", "qd_e", "qm_e", "pd_e", "pm_e", "psc_e": Per-tech variants (if tech_nest="ces")
            - "_tech_demand_ratio": Diagnostic metric
            - Other fields (pdc, pe, carbon_policy, etc.)

    Note: Called from solve_trade_model() after routing by variant.
    """
    from gamspy import Container, Set, Alias, Parameter, Variable, Equation, Model, Sum
    from gamspy.math import exp as gexp

    tech_nest = str(drivers.get("green_grey_nest", ms.VALIDATION_GREEN_GREY_NEST)).strip().lower()
    if tech_nest in {"none", "original", "legacy"}:
        return _solve_trade_model_no_cet_legacy(year, regions, params, drivers, elasticities,
                                                 export_diagnostics=export_diagnostics, log_dir=log_dir, verbose=verbose)
    if tech_nest != "ces":
        raise ValueError("Unsupported green_grey_nest. Use 'none' or 'ces'.")

    if len(params) == 3:
        df_alpha, df_theta_ces, base_levels = params
    elif len(params) == 5:
        df_alpha, df_theta_ces, _, _, base_levels = params
    else:
        raise ValueError("Unexpected no-CET parameter tuple length.")

    if "e" in df_alpha.columns:
        df_alpha = df_alpha[df_alpha["e"] == df_alpha["e"].iloc[0]].copy()

    alpha_green_mode = str(drivers.get("alpha_green_mode", "historic")).strip().lower()
    trade_tech = str(drivers.get("trade_tech", "")).strip().lower()
    if trade_tech == "res" and alpha_green_mode in {"homogeneous"}:
        df_alpha = _homogeneous_alpha(df_alpha, regions)

    # Technology dimension is built from whichever tech keys the caller populated in
    # drivers["supply_curves_by_tech"], in a fixed canonical order (fossil, RES, scrap
    # when present -- see config.model_settings.TECH_ORDER_DEFAULT), rather than a
    # hardcoded 2-element list. A caller that omits "scrap" reproduces the original
    # 2-tech (fossil/RES) model exactly. required_techs validation below still demands
    # fossil and RES specifically -- "scrap" is the only optional member.
    _supply_curves_by_tech_driver = drivers.get("supply_curves_by_tech", {}) or {}
    active_techs = list(_supply_curves_by_tech_driver.keys()) or ["fossil", "RES"]
    active_techs = (
        [t for t in ms.TECH_ORDER_DEFAULT if t in active_techs]
        + [t for t in active_techs if t not in ms.TECH_ORDER_DEFAULT]
    )

    # Global scrap availability cap (drivers["scrap_cap_Mt"], Mt of scrap-EAF steel; None
    # = no cap): hard upper bound on world scrap-EAF output, see eq_scrap_cap below.
    scrap_cap_mt = drivers.get("scrap_cap_Mt")
    if scrap_cap_mt is not None:
        if "scrap" not in active_techs:
            raise ValueError("drivers['scrap_cap_Mt'] is set but 'scrap' is not an active technology.")
        scrap_cap_mt = float(scrap_cap_mt)
        if not scrap_cap_mt > 0.0:
            raise ValueError(f"drivers['scrap_cap_Mt'] must be positive, got {scrap_cap_mt}.")

    # HBI market (drivers["hbi_market"], built by src/hbi_market.py; None = off): RES steel
    # is then made from HBI bought on its own Armington market plus a flat EAF conversion
    # cost, instead of following the RES supply curve -- see the HBI block below.
    hbi_market = drivers.get("hbi_market")
    if hbi_market is not None:
        if "RES" not in active_techs:
            raise ValueError("drivers['hbi_market'] is set but 'RES' is not an active technology.")
        _hbi_missing = {
            key: [reg for reg in regions if reg not in hbi_market[key]]
            for key in ("supply_curves", "conversion_cost")
        }
        _hbi_missing = {k: v for k, v in _hbi_missing.items() if v}
        if _hbi_missing:
            raise ValueError(f"drivers['hbi_market'] does not cover every region: {_hbi_missing}.")

    eps = 1e-8
    # Characteristic scales based on your data
    Q_SCALE = ms.Q_SCALE  # tonnes (production is 10e6 to 10e8); see config/model_settings.py

    m = Container()
    r = Set(m, "r", records=regions, description="Model regions")
    i = Alias(m, "i", r)
    j = Alias(m, "j", r)
    k = Alias(m, "k", r)  # For the summation index (denominator of bilateral demand)
    e = Set(m, "e", records=active_techs, description="Steel types by carbon intensity of production method")
    f = Alias(m, "f", e)

    sig_ces = Parameter(m, "sig_ces", records=elasticities["sigma_dom"], description="CES substitution elasticity between domestic and imported goods")
    sig_imp = Parameter(m, "sig_imp", records=elasticities["sigma_imp"], description="CES substitution elasticity between different origins of imports")
    eps_dem = Parameter(m, "eps_dem", records=elasticities["eps_d"], description="Demand elasticity")

    alpha_imp = Parameter(m, "alpha_imp", domain=[i, j], records=df_alpha[["i", "j", "alpha"]], description="Bilateral import preference share parameters (origin-destination pairs)")
    theta_ces = Parameter(m, "theta_ces", domain=[j], records=df_theta_ces[["j", "delta_dom"]], description="domestic-import preference share parameters for each region")
    tc = Parameter(m, "tc", domain=[i, j], records=[[k[0], k[1], v] for k, v in base_levels["tc0"].items()], description="Transport cost (ad-valorem rate)")

    qdc0 = Parameter(m, "qdc0", domain=[j], records=[[k, v / Q_SCALE] for k, v in base_levels["QDC0"].items()], description="Initial quantity of compound goods consumed in each region (scaled)")
    pdc0 = Parameter(m, "pdc0", domain=[j], records=[[k, v] for k, v in base_levels["PDC0"].items()], description="Initial price of compound goods in each region")

    scenario = drivers.get("scenario", None)
    carbon_price_dict, cbam_dict, emission_factors, export_subsidy_dict, scrap_carbon_policy = compute_carbon_policy(
        drivers, regions, base_levels, year, scenario
    )
    cbam_dict_scrap = scrap_carbon_policy["cbam_matrix"]

    # CBAM basis (drivers["cbam_basis"], see policy.cbam_basis_from_drivers). Under the
    # averaged bases ("import_mix"/"production_mix") the per-tech CBAM/rebate parameters
    # below are zeroed and replaced by one charge per tonne for all techs from i,
    # gap[i,j] * ef_avg, with ef_avg an endogenous variable (eq_ef_avg below). Only
    # switched on when some gap is nonzero -- otherwise every basis charges nothing.
    # drivers["cbam_import_weight"] w blends the "tech" basis with the import average:
    # per-tech charges are scaled by (1 - w) and w * gap * ef_imp is added (avg_share = w;
    # avg_share = 1 for the pure averaged bases). The export rebate has its own weight
    # (drivers["cbam_rebate_import_weight"], default = the CBAM's): rebate_share. Which
    # average the weights blend with is drivers["cbam_blend_basis"] (import_mix default, or
    # production_mix).
    cbam_basis = cbam_basis_from_drivers(drivers)
    cbam_import_weight = cbam_import_weight_from_drivers(drivers)
    rebate_import_weight = cbam_rebate_import_weight_from_drivers(drivers)
    cbam_blend_basis = cbam_blend_basis_from_drivers(drivers)
    if cbam_basis == "tech":
        avg_share, rebate_share = cbam_import_weight, rebate_import_weight
        avg_basis = cbam_blend_basis if max(avg_share, rebate_share) > 0 else None
    else:
        avg_basis, avg_share, rebate_share = cbam_basis, 1.0, 1.0
    cbam_gap_dict, rebate_gap_dict = compute_cbam_gaps(drivers, regions, year)
    cbam_avg = avg_basis is not None and any(
        v > 0 for v in (*(avg_share * g for g in cbam_gap_dict.values()),
                        *(rebate_share * g for g in rebate_gap_dict.values()))
    )

    # cbam_param = Parameter(m, "cbam", domain=[i, j], records=[[k[0], k[1], v] for k, v in cbam_dict.items()], description="Carbon border adjustment mechanism parameters")

    # Per-technology CBAM: fossil uses the full (Weighted_CO2_intensity-basis) CBAM
    # unchanged, RES stays exempt (0.0), scrap uses its own SCRAP-EAF-basis CBAM (see
    # compute_carbon_policy's scrap_carbon_policy docstring entry) -- only built for
    # "scrap" when it's actually an active technology.
    _cbam_tech_records = (
        [["fossil", k[0], k[1], v] for k, v in cbam_dict.items()] +
        [["RES", k[0], k[1], 0.0] for k, v in cbam_dict.items()]
    )
    if "scrap" in active_techs:
        _cbam_tech_records += [["scrap", k[0], k[1], v] for k, v in cbam_dict_scrap.items()]
    if cbam_avg:
        _cbam_tech_records = [[t, o, d, (1.0 - avg_share) * v] for t, o, d, v in _cbam_tech_records]
    cbam_param_tech = Parameter(
        m,
        "cbam_tech",
        domain=[e, i, j],
        records=_cbam_tech_records,
        description="Per-technology CBAM: fossil uses full CBAM, RES uses 0, scrap uses its own SCRAP-EAF-basis CBAM"
    )

    scale_dem = Parameter(
        m,
        "scale_dem",
        domain=[j],
        records=[[k, v] for k, v in drivers.get("demand_scale", {reg: 1.0 for reg in regions}).items()],
    )

    # No aggregate producer-price variable here: producer prices are per technology (psc_e);
    # the reported regional "psc" is their tonnage-weighted average, computed after the solve.
    pd = Variable(m, "pd", domain=[i], type="positive", description="Domestic price in each region")
    pm = Variable(m, "pm", domain=[j], type="positive", description="Import price in each region")
    pdc = Variable(m, "pdc", domain=[j], type="positive", description="Domestic price of the compound goods")

    qsc = Variable(m, "qsc", domain=[i], type="positive", description="Quantity of goods produced in each region")
    qd = Variable(m, "qd", domain=[j], type="positive", description="Quantity of domestic goods consumed in each region")
    qm = Variable(m, "qm", domain=[j], type="positive", description="Quantity of goods imported to each region")

    # introducing scaled quantities to improve numerical stability in the face of large production/consumption values and exponential supply curves. The scaling is consistent across supply and demand sides, so it should not affect the equilibrium outcomes, but it helps prevent numerical issues with very large or small numbers.
    # qsc = Variable(m, "qsc", domain=[i], type="positive", description="Quantity of goods produced (scaled)")
    # qd = Variable(m, "qd", domain=[j], type="positive", description="Quantity of domestic goods consumed (scaled)")
    # qm = Variable(m, "qm", domain=[j], type="positive", description="Quantity of goods imported (scaled)")

    # qdc is always the CES composite (index units, not tonnes). With exogenous demand,
    # the physical tonnes (drivers["exog_qdc"]) are imposed on the leaf quantities via
    # eq_tonnes (matched to qdc) below, so production equals demand in tonnes.
    exog_qdc_dict = drivers.get("exog_qdc", None)
    qdc_is_exog = exog_qdc_dict is not None
    qdc = Variable(m, "qdc", domain=[j], type="positive", description="CES composite demand in each region (scaled index units, not tonnes)")
    if qdc_is_exog:
        dem_t = Parameter(
            m,
            "dem_t",
            domain=[j],
            records=[[reg, float(exog_qdc_dict[reg]) / Q_SCALE] for reg in regions if reg in exog_qdc_dict],
            description="Exogenous physical steel demand (tonnes / Q_SCALE)",
        )

    for v in [pd, pm, pdc]:
        v.lo[r] = 1e-4
    for v in [qsc, qd, qm]:
        v.lo[r] = 1e-4 / Q_SCALE
    qdc.lo[r] = 1e-4 / Q_SCALE

    for reg in regions:
        pd_init = base_levels["PD0"][reg]
        pm_init = base_levels["PM0"][reg]
        pdc_init = base_levels["PDC0"][reg]
        q_prod_base = base_levels["QSC0"][reg]
        q_cons_base = base_levels["QDC0"][reg]

        sh_ces_vals = df_theta_ces[df_theta_ces["j"] == reg]["delta_dom"].values
        sh_dom_ces = sh_ces_vals[0] if len(sh_ces_vals) > 0 else 0.8

        pd.l[reg] = pd_init
        pdc.l[reg] = pdc_init
        pm.l[reg] = pm_init
        qsc.l[reg] = q_prod_base / Q_SCALE
        # Warm start: with exogenous demand, start the composite at the tonnes
        # (composite and tonnes differ only by the price-dispersion effect).
        if qdc_is_exog and reg in exog_qdc_dict:
            qdc.l[reg] = float(exog_qdc_dict[reg]) / Q_SCALE
        else:
            qdc.l[reg] = q_cons_base / Q_SCALE
        qd.l[reg] = (q_cons_base / Q_SCALE) * sh_dom_ces
        qm.l[reg] = (q_cons_base / Q_SCALE) * (1 - sh_dom_ces)

    def _build_green_grey_share_tables():
        # Determine share mode: use A_5b-driven shares or an equal split
        share_mode = str(drivers.get("green_grey_share_mode", ms.GREEN_GREY_SHARE_MODE)).strip().lower()
        region_set = drivers.get("region_set") or ms.REGION_SET
        tech_share_region_col = ms.region_set_column("HBI_SHARE", region_set)

        # Explicit override: forces the same per-tech share for every region, taking
        # precedence over both "equal" and "shares" mode. Lets a caller deliberately
        # pin every active technology's share (typically to 0/1, e.g. a single-tech
        # run within this CES nest) without touching the default equal/data-driven
        # behavior when left unset. Must cover every tech in active_techs when given.
        tech_share_override = drivers.get("tech_share_override")
        if tech_share_override is not None:
            missing_override_techs = [t for t in active_techs if t not in tech_share_override]
            if missing_override_techs:
                raise ValueError(
                    "drivers['tech_share_override'] must specify a share for every active "
                    f"technology {active_techs}; missing: {missing_override_techs}."
                )

        # Load A_5b data if using data-driven mode
        df_shares = None
        if share_mode == "shares":
            try:
                df_shares = _load_tech_share_df(region_set=region_set)
            except FileNotFoundError as e:
                print(f"[WARN] Could not load A_5b share data: {e}. Falling back to equal share.")
                share_mode = "equal"

        # Build beta rows with appropriate share values
        beta_dom_rows = []
        beta_imp_rows = []
        shares = None
        for reg in regions:
            if tech_share_override is not None:
                shares = {tech: float(tech_share_override[tech]) for tech in active_techs}
            elif share_mode == "shares" and df_shares is not None:
                shares = _get_tech_shares(
                    df_shares, scenario, year, reg, active_techs, region_col=tech_share_region_col
                )
            else:
                # Equal split among whichever technologies are active -- no favoritism.
                equal_share = 1.0 / len(active_techs)
                shares = {tech: equal_share for tech in active_techs}

            for tech in active_techs:
                beta_dom_rows.append([tech, reg, shares[tech]])
                beta_imp_rows.append([tech, reg, shares[tech]])

        df_beta_dom = pandas.DataFrame(beta_dom_rows, columns=["e", "j", "beta_dom"])
        df_beta_imp = pandas.DataFrame(beta_imp_rows, columns=["e", "j", "beta_imp"])

        # Build tech-specific alpha table only from explicit per-tech drivers.
        exp_by_tech = drivers.get("supply_curves_by_tech", {}) or {}
        required_techs = ["fossil", "RES"]
        missing_techs = [tech for tech in required_techs if tech not in exp_by_tech or not exp_by_tech[tech]]
        if missing_techs:
            raise ValueError(
                "green-grey CES nesting requires explicit supply_curves_by_tech entries for both "
                f"techs (RES and fossil). Missing or empty tech keys: {missing_techs}."
            )

        missing_regions = {
            tech: [reg for reg in regions if reg not in exp_by_tech[tech]]
            for tech in active_techs
        }
        missing_regions = {tech: regs for tech, regs in missing_regions.items() if regs}
        if missing_regions:
            raise ValueError(
                "green-grey CES nesting requires per-tech supply curves for every model region. "
                f"Missing regions by tech: {missing_regions}."
            )

        alpha_tech_frames = []
        for tech in active_techs:
            tech_regions = set(exp_by_tech[tech].keys())
            tech_rows = df_alpha[df_alpha["j"].isin(tech_regions)].copy()
            tech_rows["e"] = tech
            alpha_tech_frames.append(tech_rows)
        df_alpha_tech = pandas.concat(alpha_tech_frames, ignore_index=True)

        if alpha_green_mode in {"homogeneous"}:
            res_rows = df_alpha_tech[df_alpha_tech["e"] == "RES"].copy()
            res_rows = _homogeneous_alpha(res_rows, regions)
            res_rows["e"] = "RES"
            other_rows = df_alpha_tech[df_alpha_tech["e"] != "RES"].copy()
            df_alpha_tech = pandas.concat([other_rows, res_rows], ignore_index=True)

        # No renormalization here, matching tradeXiurong11's single-tech eq_pm_def:
        # alpha_imp_tech is used exactly as calibrated (duplicated per tech from the
        # single, aggregate df_alpha), preserving the scale that lets it reproduce the
        # observed base-year import price PM0[j] directly, with no separate correction
        # factor needed.
        return df_alpha_tech, df_beta_dom, df_beta_imp, shares

    df_alpha_tech, df_beta_dom, df_beta_imp, tech_shares = _build_green_grey_share_tables()

    # Only set when a caller has explicitly forced a fixed technology split via
    # drivers["tech_share_override"] -- everything gated on this below is a no-op for
    # the default equal-split and A_5b-driven ("shares" mode) paths.
    tech_share_override = drivers.get("tech_share_override")
    if tech_share_override is not None:
        zero_beta_dom, zero_beta_imp, imp_zero_everywhere, zero_qsc_e = _zero_beta_flags(
            df_beta_dom, df_beta_imp, regions, techs=tuple(active_techs)
        )

    _sig_imp_e_overrides = {
        "fossil": "sigma_imp_fossil",
        "RES": "sigma_imp_green",
        "scrap": "sigma_imp_scrap",
    }
    sig_imp_e = Parameter(
        m,
        "sig_imp_e",
        domain=[e],
        records=[
            [tech, float(elasticities.get(_sig_imp_e_overrides.get(tech), elasticities["sigma_imp"]))]
            for tech in active_techs
        ],
    )
    sig_tech = Parameter(m, "sig_tech", records=float(elasticities.get("sigma_tech", 2.0)), description="CES substitution elasticity between technologies, shared by the domestic and import demand nests")
    beta_dom = Parameter(m, "beta_dom", domain=[e, j], records=df_beta_dom[["e", "j", "beta_dom"]], description="Per-technology demand share parameters for each region")
    beta_imp = Parameter(m, "beta_imp", domain=[e, j], records=df_beta_imp[["e", "j", "beta_imp"]], description="Per-technology import share parameters for each region")
    alpha_imp_tech = Parameter(m, "alpha_imp_tech", domain=[e, i, j], records=df_alpha_tech[["e", "i", "j", "alpha"]], description="Per-technology bilateral import preference share parameters (origin-destination pairs)")

    # Per-tech supply curves: drivers['supply_curves_by_tech'][tech][region] is a plain
    # tagged dict {"type": <fit_model>, "params": {...}}, dispatched via the SupplyCurve
    # registry (src/supply_curves.py) rather than assuming a single functional form.
    supply_curves_by_tech = drivers.get("supply_curves_by_tech", {}) or {}
    if not supply_curves_by_tech:
        raise ValueError(
            "green-grey CES nesting requires drivers['supply_curves_by_tech'] to be wired for both "
            "RES and fossil techs."
        )
    curve_instances_by_tech: dict[str, dict] = {}
    for tech in active_techs:
        tech_curves = supply_curves_by_tech.get(tech, {})
        missing_regs = [reg for reg in regions if reg not in tech_curves]
        if missing_regs:
            raise ValueError(
                f"green-grey CES nesting requires drivers['supply_curves_by_tech']['{tech}'] to cover "
                f"every region. Missing regions: {missing_regs}."
            )
        curve_instances_by_tech[tech] = {
            reg: curve_class_for(tech_curves[reg]["type"])(**tech_curves[reg]["params"])
            for reg in regions
        }

    # Additive carbon price parameter (per-region)
    carbon_price = Parameter(m, "carbon_price", domain=[i], records=[[k, v] for k, v in carbon_price_dict.items()])

    # Per-technology carbon price: fossil uses carbon_price (unchanged), RES stays 0,
    # scrap uses its own SCRAP-EAF-basis carbon price (see compute_carbon_policy's
    # scrap_carbon_policy docstring entry) when it's an active technology.
    carbon_price_dict_scrap = scrap_carbon_policy["carbon_price"]
    _carbon_price_tech_records = (
        [["fossil", k, v] for k, v in carbon_price_dict.items()] +
        [["RES", k, 0.0] for k in regions]
    )
    if "scrap" in active_techs:
        _carbon_price_tech_records += [["scrap", k, v] for k, v in carbon_price_dict_scrap.items()]
    carbon_price_tech = Parameter(
        m,
        "carbon_price_tech",
        domain=[e, i],
        records=_carbon_price_tech_records,
        description="Per-technology carbon price: fossil uses carbon_price, RES uses 0, scrap uses its own SCRAP-EAF-basis carbon price"
    )

    # Export subsidy parameter (bilateral -- gap-based rebate on i's exports to j,
    # zero once j's own price catches up to or exceeds i's; see compute_carbon_policy())
    export_subsidy = Parameter(m, "export_subsidy", domain=[i, j], records=[[k[0], k[1], v] for k, v in export_subsidy_dict.items()])

    # Per-technology export subsidy: fossil uses export_subsidy (unchanged), RES stays
    # 0, scrap uses its own SCRAP-EAF-basis export subsidy (assumed symmetric with
    # fossil's treatment -- same gap-based formula, scrap's own emission factor).
    export_subsidy_dict_scrap = scrap_carbon_policy["export_subsidy"]
    _export_subsidy_tech_records = (
        [["fossil", k[0], k[1], v] for k, v in export_subsidy_dict.items()] +
        [["RES", k[0], k[1], 0.0] for k, v in export_subsidy_dict.items()]
    )
    if "scrap" in active_techs:
        _export_subsidy_tech_records += [["scrap", k[0], k[1], v] for k, v in export_subsidy_dict_scrap.items()]
    if cbam_avg:
        # The rebate follows the CBAM basis (gap * ef_avg below), blended like the CBAM.
        _export_subsidy_tech_records = [[t, o, d, (1.0 - rebate_share) * v] for t, o, d, v in _export_subsidy_tech_records]
    export_subsidy_tech = Parameter(
        m,
        "export_subsidy_tech",
        domain=[e, i, j],
        records=_export_subsidy_tech_records,
        description="Per-technology export subsidy: fossil uses export_subsidy, RES uses 0, scrap uses its own SCRAP-EAF-basis export subsidy"
    )

    psc_e = Variable(m, "psc_e", domain=[e, i], type="positive", description="Price of produced goods by technology and region")
    pm_e = Variable(m, "pm_e", domain=[e, j], type="positive", description="Price of imported goods by technology and region")
    pd_e = Variable(m, "pd_e", domain=[e, i], type="positive", description="Price of domestic goods by technology and region")
    qsc_e = Variable(m, "qsc_e", domain=[e, i], type="positive", description="Quantity of produced goods by technology and region")
    qd_e = Variable(m, "qd_e", domain=[e, j], type="positive", description="Quantity of domestic demand by technology and region")
    qm_e = Variable(m, "qm_e", domain=[e, j], type="positive", description="Quantity of imported demand by technology and region")
    q_ij_e = Variable(m, "q_ij_e", domain=[e, i, j], type="positive", description="Bilateral trade flows by technology, origin, and destination")

    # Global scrap cap: S - sum_i qsc_e[scrap,i] >= 0  _|_  mu_scrap >= 0. mu_scrap is one
    # world scarcity rent (EUR/t), added to every region's scrap supply price like the
    # carbon cost (unscaled by the price wedge); it is 0 whenever the cap does not bind.
    mu_scrap = None
    if scrap_cap_mt is not None:
        scrap_cap_p = Parameter(m, "scrap_cap", records=scrap_cap_mt * 1e6 / Q_SCALE,
                                description="Global scrap availability, max scrap-EAF output (model units)")
        mu_scrap = Variable(m, "mu_scrap", type="positive", description="Global scrap scarcity rent, EUR/t")
        mu_scrap.l[...] = 0.0
        eq_scrap_cap = Equation(m, "eq_scrap_cap", description="Global scrap availability cap on scrap-EAF output")
        eq_scrap_cap[...] = scrap_cap_p >= Sum(i, qsc_e["scrap", i])

    # Averaged CBAM bases: the charge (or rebate) per tonne shipped i -> j is the same for
    # every tech, gap[i,j] * ef_avg, where ef_avg is the average emission factor of
    #   import_mix     -- i's shipments to j:  ef_imp[i,j] = sum_e ef[e,i] q_ij_e / sum_e q_ij_e
    #   production_mix -- i's production:      ef_prod[i]  = sum_e ef[e,i] qsc_e / qsc
    # Both depend on solved quantities, so ef_avg is a model variable pinned by a
    # consistency equation (eq_ef_avg, matched to ef_avg) -- exporters take the charge as
    # given, and it equals the realised mix in equilibrium. One solve, no outer loop.
    if cbam_avg:
        # Gaps scaled by their import-average shares (1 for the averaged bases), so the
        # wedge ef_avg * (cbam_gap - rebate_gap) below carries the blend weights.
        cbam_gap = Parameter(m, "cbam_gap", domain=[i, j], records=[[o, d, avg_share * v] for (o, d), v in cbam_gap_dict.items()], description="CBAM CO2-price gap max(0, p_j - p_i) times the import-average share, EUR/tCO2")
        rebate_gap = Parameter(m, "rebate_gap", domain=[i, j], records=[[o, d, rebate_share * v] for (o, d), v in rebate_gap_dict.items()], description="Export-rebate CO2-price gap max(0, p_i - p_j) * export_subsidy_pct times the import-average share, EUR/tCO2")
        # Per-tech emission factors, same sources and defaults as compute_carbon_policy:
        # fossil its EF (1.5 fallback), scrap its SCRAP-EAF EF, RES (and any other tech) 0.
        _ef_tech = {}
        for reg in regions:
            _ef_tech[("fossil", reg)] = float(emission_factors.get(reg, 1.5))
            if "scrap" in active_techs:
                _ef_tech[("scrap", reg)] = float(scrap_carbon_policy["emission_factors"].get(reg, 0.0))
        ef_tech = Parameter(m, "ef_tech", domain=[e, i], records=[[t, reg, v] for (t, reg), v in _ef_tech.items() if t in active_techs], description="Emission factor by technology and region, tCO2/t")
        # Warm start / zero-flow fallback: the average under the initial tech split.
        _ef_start = {reg: sum(tech_shares[t] * _ef_tech.get((t, reg), 0.0) for t in active_techs) for reg in regions}
        ef_start = Parameter(m, "ef_start", domain=[i], records=[[reg, v] for reg, v in _ef_start.items()])
        # An average of emission factors lies between 0 and the region's highest per-tech
        # factor. These bounds never bind at a solution, but without them PATH can wander
        # to nonphysical (negative or huge) averages -- the rebate side has a positive
        # feedback (a larger rebate favours the cheaper grey tonnes, which raises the average).
        _ef_max = {reg: max([_ef_tech.get((t, reg), 0.0) for t in active_techs]) for reg in regions}

        if avg_basis == "import_mix":
            _pol_pairs = [(o, d) for (o, d) in cbam_gap_dict
                          if avg_share * cbam_gap_dict[(o, d)] > 0 or rebate_share * rebate_gap_dict[(o, d)] > 0]
            pol_pair = Set(m, "pol_pair", domain=[i, j], records=[[o, d] for o, d in _pol_pairs], description="Pairs with a nonzero CBAM or rebate gap")
            ef_avg = Variable(m, "ef_imp", domain=[i, j], type="free", description="Average emission factor of i's shipments to j, tCO2/t")
            # Every pair starts fixed: pairs without a gap stay at 0; pairs with a gap are
            # held at ef_start for a first warm-up solve and released (to [0, ef_max]) for
            # the real one -- see the two-stage solve below.
            _pol_set = set(_pol_pairs)
            for o in regions:
                for d in regions:
                    ef_avg.fx[o, d] = _ef_start[o] if (o, d) in _pol_set else 0.0
            cbam_wedge_avg = ef_avg[i, j] * (cbam_gap[i, j] - rebate_gap[i, j])
        else:
            ef_avg = Variable(m, "ef_prod", domain=[i], type="free", description="Average emission factor of i's production, tCO2/t")
            for reg in regions:
                ef_avg.lo[reg] = 0.0
                ef_avg.up[reg] = _ef_max[reg]
                ef_avg.l[reg] = _ef_start[reg]
            cbam_wedge_avg = ef_avg[i] * (cbam_gap[i, j] - rebate_gap[i, j])

    for v in [pd_e, pm_e, psc_e]:
        v.lo[e, r] = 1e-4
    for v in [qd_e, qm_e, qsc_e]:
        v.lo[e, r] = 1e-4 / Q_SCALE
    for v in [q_ij_e]:
        v.lo[e, r, r] = 1e-4 / Q_SCALE

    if tech_share_override is not None:
        # Relax the floor for exactly-degenerate technology shares only. Whenever
        # beta_dom[tech,reg]/beta_imp[tech,reg] is exactly 0 (only reachable via the
        # override above), the paired equation (eq_dom_tech_qty_ces / eq_imp_tech_qty_ces
        # / eq_qij_dem / eq_mkt_qsc_e) correctly forces the corresponding variable to
        # exactly 0 -- which is infeasible against the strictly positive floor just set.
        # Every non-degenerate (tech, region) combination keeps that floor untouched.
        for tech in active_techs:
            for reg in regions:
                if zero_beta_dom[(tech, reg)]:
                    qd_e.lo[tech, reg] = 0.0
                if zero_beta_imp[(tech, reg)]:
                    qm_e.lo[tech, reg] = 0.0
                    for orig in regions:
                        if orig != reg:
                            q_ij_e.lo[tech, orig, reg] = 0.0
                if zero_qsc_e[(tech, reg)]:
                    qsc_e.lo[tech, reg] = 0.0

    for reg in regions:
        # per-tech initial values (split by tech_shares fallback -- see
        # _build_green_grey_share_tables' docstring on why this uses whichever
        # region's shares were computed last, a harmless warm-start imprecision)
        for tech in active_techs:
            # Start each tech's producer price at PD0 plus its own carbon cost: the delivered
            # price pd_e*(1+tc) + cbam - rebate is then positive from the start (the rebate is
            # at most the exporter's carbon cost). Starting at PD0 alone failed with
            # "x**y, x < 0" in eq_pm_e_def when the rebate exceeded PD0 (e.g. green-grey-scrap
            # 2050, MAX carbon price, unabated fossil emission factor).
            # Under an averaged CBAM basis every tech (RES included) draws the averaged
            # rebate, up to ef_avg * p_reg <= the region's highest per-tech carbon cost, so
            # every tech starts from that highest cost instead of its own.
            _cp_start = {"fossil": carbon_price_dict, "scrap": carbon_price_dict_scrap}.get(tech, {})
            _cp_reg = float(_cp_start.get(reg, 0.0))
            if cbam_avg:
                _cp_reg = max(float(carbon_price_dict.get(reg, 0.0)), float(carbon_price_dict_scrap.get(reg, 0.0)))
            psc_e.l[tech, reg] = pd.l[reg] + _cp_reg
            pd_e.l[tech, reg] = psc_e.l[tech, reg]
            pm_e.l[tech, reg] = pm.l[reg]

            # split total production into tech buckets for initialization
            qsc_e.l[tech, reg] = qsc.l[reg] * tech_shares[tech]
            qd_e.l[tech, reg] = qd.l[reg] * tech_shares[tech]
            qm_e.l[tech, reg] = qm.l[reg] * tech_shares[tech]
            q_ij_e.l[tech, reg, reg] = 0.0

    qm_init = {}

    for _, row in df_alpha_tech.iterrows():
        tech, o, d, val = row["e"], row["i"], row["j"], row["alpha"]
        if o != d:
            share = tech_shares[tech]
            q_ij_e.l[tech, o, d] = max(qm_init.get(d, 1.0) * val * share, 1e-4 / Q_SCALE)

    # Per-tech supply (psc_e as function of qsc_e, or vice versa for qty_of_price
    # curves), one equation per (tech, curve-type) group -- replaces the single
    # hardcoded exponential equation this path used to have. Every region within a
    # given tech uses exactly one curve type (drivers['supply_curves_by_tech'][tech]
    # assigns one per region); grouping same-type regions keeps this to a handful of
    # vectorized equations rather than one per region.
    e_tech_set = {
        tech: Set(m, f"e_{tech}", domain=e, records=[tech])
        for tech in active_techs
    }
    supply_equations = []
    for tech in active_techs:
        if tech == "RES" and hbi_market is not None:
            continue  # RES is priced by eq_supply_res_hbi (HBI block below) instead
        curve_groups = group_curves_by_type(curve_instances_by_tech[tech])
        for curve_cls, group in curve_groups.items():
            region_names = sorted(group.keys())
            region_set = Set(m, f"r_{curve_cls.fit_model}_{tech}", domain=r, records=region_names)
            eq = curve_cls.build_group_equation(
                m, f"eq_supply_{curve_cls.fit_model}_{tech}", group, region_set,
                psc_e, qsc_e, tech_set=e_tech_set[tech], carbon_price_param=carbon_price_tech,
                q_scale=Q_SCALE, description=f"{curve_cls.fit_model} supply curve for {tech}",
                price_shift=mu_scrap if tech == "scrap" else None,
            )
            supply_equations.append(eq)

    # ---------------------------------------------------------------------------------
    # HBI market. TRACE's integrated green-steel curve is its HBI curve plus a flat EAF
    # conversion cost on the same quantity axis (1 t HBI per t steel), so the HBI curve is
    # the scarce resource shared by a region's own green steel and its HBI exports:
    #   supply          ph[i]  = HBI_curve_i(qh[i])                  (no carbon price)
    #   clearing        qh[i]  = qhd[i] + sum_j qh_ij[i,j]
    #   Armington       qhd/qhm split of the composite qhc with the steel theta_ces[j];
    #                   imports by origin with shares alpha_h (equal 1/(n-1), or the steel
    #                   ones with hbi_market["alpha_mode"] == "steel"), delivered
    #                   price ph[i] * (1 + tc_h[i,j]) + s_h (DRI freight + tariff, plus a
    #                   flat surcharge per t of imported HBI)
    #   tonnes          qhd[j] + sum_i qh_ij[i,j] = kappa * qsc_e[RES,j]  (pins qhc)
    #   cost per tonne  phb[j] = HBI spending / HBI tonnes (incl. freight and tariffs paid)
    #   green steel     psc_e[RES,i] = c_eaf[i] + kappa * phb[i]  (replaces the RES curve)
    # Unnormalised CES as for steel: the leaves (qhd, qh_ij) are tonnes, qhc/qhm are
    # composites. With no HBI trade, phb = ph and RES follows the old combined curve.
    # The bilateral flows are not model variables: qh_ij is the closed-form CES demand
    #   qh_ij[i,j] = qhm[j] * alpha_h[i,j] * (phm[j] / (ph[i] * (1 + tc_h[i,j]) + s_h))^sig_h_imp
    # substituted into the three equations that sum over it. Same equilibrium, n(n-1) fewer
    # rows -- what keeps ATLAS (27 regions) within the PATH license's 2500-row limit.
    hbi_supply_equations = []
    if hbi_market is not None:
        kappa = float(hbi_market.get("hbi_per_t_steel", 1.0))
        surcharge = float(hbi_market.get("import_surcharge", 0.0))
        # HBI elasticities: the driver's (--hbi-sigma-dom/-imp, tagged in the cache key), else
        # steel's sigma_dom/sigma_imp.
        sig_h_dom_val = hbi_market.get("sigma_dom")
        sig_h_imp_val = hbi_market.get("sigma_imp")
        sig_h_dom_val = float(
            sig_h_dom_val if sig_h_dom_val is not None else elasticities["sigma_dom"]
        )
        sig_h_imp_val = float(
            sig_h_imp_val if sig_h_imp_val is not None else elasticities["sigma_imp"]
        )
        hbi_curves = {
            reg: curve_class_for(hbi_market["supply_curves"][reg]["type"])(**hbi_market["supply_curves"][reg]["params"])
            for reg in regions
        }
        _c_eaf = {reg: float(hbi_market["conversion_cost"][reg]) for reg in regions}
        _tc_h = {(o, d): float(hbi_market["trade_cost"].get((o, d), 0.0)) for o in regions for d in regions if o != d}
        # Club HBI tariff (climate club --hbi-club-tariff): an extra ad-valorem tariff on HBI
        # that club members import from non-members; hbi_market["club_members"] is set per
        # state by club_policy (EUR included).
        _club_tariff = float(hbi_market.get("club_tariff") or 0.0)
        if _club_tariff:
            _club = set(hbi_market.get("club_members") or ())
            for (o, d) in _tc_h:
                if d in _club and o not in _club:
                    _tc_h[(o, d)] += _club_tariff
        _theta = df_theta_ces.set_index("j")["delta_dom"].to_dict()

        kappa_p = Parameter(m, "hbi_per_t", records=kappa, description="t HBI per t green steel")
        s_h = Parameter(m, "hbi_import_surcharge", records=surcharge, description="Surcharge per t of imported HBI, EUR/t")
        sig_h_dom = Parameter(m, "sig_hbi_dom", records=sig_h_dom_val, description="CES elasticity between domestic and imported HBI")
        sig_h_imp = Parameter(m, "sig_hbi_imp", records=sig_h_imp_val, description="CES elasticity between HBI import origins")
        c_eaf = Parameter(m, "c_eaf", domain=[i], records=[[reg, v] for reg, v in _c_eaf.items()], description="EAF conversion cost of HBI into green steel, EUR/t")
        tc_h = Parameter(m, "tc_hbi", domain=[i, j], records=[[o, d, v] for (o, d), v in _tc_h.items()], description="HBI trade cost (DRI freight + tariff, ad-valorem)")
        # HBI import shares by origin: equal (default) or the calibrated steel shares
        # (hbi_market["alpha_mode"] == "steel", --hbi-alpha steel), i.e. HBI trade then follows
        # the base-year steel trade relationships.
        alpha_mode = str(hbi_market.get("alpha_mode") or "equal")
        if alpha_mode == "steel":
            _a = {
                (str(o), str(d)): float(v)
                for o, d, v in df_alpha[["i", "j", "alpha"]].itertuples(index=False)
            }
            _alpha_h = {(o, d): _a.get((o, d), 0.0) for (o, d) in _tc_h}
        elif alpha_mode == "equal":
            _alpha_h = {(o, d): 1.0 / (len(regions) - 1) for (o, d) in _tc_h}
        else:
            raise ValueError(
                f"Unknown hbi_market['alpha_mode'] {alpha_mode!r}; use 'equal' or 'steel'."
            )
        alpha_h = Parameter(
            m,
            "alpha_hbi",
            domain=[i, j],
            records=[[o, d, v] for (o, d), v in _alpha_h.items()],
            description="HBI import preference shares by origin",
        )

        ph = Variable(m, "ph", domain=[i], type="positive", description="HBI producer price, EUR/t")
        qh = Variable(m, "qh", domain=[i], type="positive", description="HBI production")
        qhd = Variable(m, "qhd", domain=[j], type="positive", description="Domestic HBI used, tonnes")
        qhm = Variable(m, "qhm", domain=[j], type="positive", description="HBI import composite")
        qhc = Variable(m, "qhc", domain=[j], type="positive", description="HBI composite (domestic + imports)")
        phm = Variable(m, "phm", domain=[j], type="positive", description="HBI import price index")
        phc = Variable(m, "phc", domain=[j], type="positive", description="HBI composite price index")
        phb = Variable(m, "phb", domain=[j], type="positive", description="Average price paid per tonne of HBI used, EUR/t")

        for v in [ph, phm, phc, phb]:
            v.lo[r] = 1e-4
        for v in [qh, qhd, qhm, qhc]:
            v.lo[r] = 1e-4 / Q_SCALE
        if tech_share_override is not None and any(zero_qsc_e[("RES", reg)] for reg in regions):
            # A RES share forced to 0 lets RES output (and so HBI use) go to exactly 0.
            for v in [qh, qhd, qhm, qhc]:
                v.lo[r] = 0.0

        # Warm start from the initial RES split: HBI price on the curve at that output.
        _ph0 = {}
        for reg in regions:
            q_res0 = float(base_levels["QSC0"][reg]) / Q_SCALE * tech_shares["RES"]
            curve = hbi_curves[reg]
            if curve.orientation == "price_of_qty":
                p0 = curve.evaluate(qty_mt=max(q_res0 * Q_SCALE / 1e6, 1e-6))
            else:
                p0 = curve.base_price
            _ph0[reg] = max(float(p0), 1.0)
            th = float(_theta.get(reg, 0.8))
            ph.l[reg] = _ph0[reg]
            phb.l[reg] = _ph0[reg]
            phc.l[reg] = _ph0[reg]
            qh.l[reg] = kappa * q_res0
            qhc.l[reg] = kappa * q_res0
            qhd.l[reg] = kappa * q_res0 * th
            qhm.l[reg] = kappa * q_res0 * (1 - th)
            # Under an averaged CBAM basis RES draws the averaged rebate too: start it from the
            # region's highest carbon cost on top, as the per-tech warm start above does.
            _cp_res = (max(float(carbon_price_dict.get(reg, 0.0)), float(carbon_price_dict_scrap.get(reg, 0.0)))
                       if cbam_avg else 0.0)
            psc_e.l["RES", reg] = _c_eaf[reg] + kappa * _ph0[reg] + _cp_res
            pd_e.l["RES", reg] = psc_e.l["RES", reg]
        for d in regions:
            phm.l[d] = sum(
                _alpha_h[(o, d)] * (_ph0[o] * (1 + _tc_h[(o, d)]) + surcharge)
                for o in regions
                if o != d
            ) / max(sum(_alpha_h[(o, d)] for o in regions if o != d), 1e-12)

        p_ref_h = Parameter(
            m,
            "hbi_p_ref",
            records=sum(_ph0.values()) / len(_ph0),
            description="Reference HBI price for the CES price indices, EUR/t",
        )

        for curve_cls, group in group_curves_by_type(hbi_curves).items():
            region_set = Set(m, f"rh_{curve_cls.fit_model}", domain=r, records=sorted(group.keys()))
            hbi_supply_equations.append(curve_cls.build_group_equation(
                m, f"eq_hbi_supply_{curve_cls.fit_model}", group, region_set, ph, qh,
                q_scale=Q_SCALE, description=f"{curve_cls.fit_model} HBI supply curve",
            ))

        hbi_delivered = ph[i] * (1 + tc_h[i, j]) + s_h
        hbi_flow = qhm[j] * alpha_h[i, j] * ((phm[j] + eps) / (hbi_delivered + eps)) ** sig_h_imp

        eq_hbi_mkt = Equation(m, "eq_hbi_mkt", domain=[i], description="HBI market clearing: production = domestic use + exports")
        eq_hbi_mkt[i] = qh[i] == qhd[i] + Sum(j.where[j != i], hbi_flow)

        eq_hbi_ces_dom = Equation(m, "eq_hbi_ces_dom", domain=[j], description="Domestic HBI demand (CES)")
        eq_hbi_ces_dom[j] = qhd[j] == qhc[j] * theta_ces[j] * ((phc[j] + eps) / (ph[j] + eps)) ** sig_h_dom

        eq_hbi_ces_imp = Equation(m, "eq_hbi_ces_imp", domain=[j], description="HBI import demand (CES)")
        eq_hbi_ces_imp[j] = qhm[j] == qhc[j] * (1 - theta_ces[j]) * ((phc[j] + eps) / (phm[j] + eps)) ** sig_h_dom

        eq_hbi_pc_def = Equation(m, "eq_hbi_pc_def", domain=[j], description="HBI composite price index")
        # Both HBI price indices are written in prices relative to a fixed reference p_ref
        # (the mean starting HBI price) and scaled back: identical values, but the powers
        # (price)^(1-sigma) stay near 1. In absolute prices they underflow to 0 for high
        # elasticities (560^-39 ~ 1e-107 at sigma_imp = 40), and GAMS then fails on
        # 0^(1/(1-sigma)) ("x**y, x=0, y<0") before PATH starts.
        eq_hbi_pc_def[j] = phc[j] == p_ref_h * (
            theta_ces[j] * (ph[j] / p_ref_h) ** (1 - sig_h_dom)
            + (1 - theta_ces[j]) * (phm[j] / p_ref_h) ** (1 - sig_h_dom)
        ) ** (1 / (1 - sig_h_dom))

        eq_hbi_pm_def = Equation(m, "eq_hbi_pm_def", domain=[j], description="HBI import price index")
        eq_hbi_pm_def[j] = phm[j] == p_ref_h * (
            Sum(
                i.where[i != j],
                alpha_h[i, j] * ((hbi_delivered + eps) / p_ref_h) ** (1 - sig_h_imp),
            )
        ) ** (1 / (1 - sig_h_imp))

        eq_hbi_tonnes = Equation(m, "eq_hbi_tonnes", domain=[j], description="HBI tonnes used (domestic + imported) = kappa * green steel output")
        eq_hbi_tonnes[j] = qhd[j] + Sum(i.where[i != j], hbi_flow) == kappa_p * qsc_e["RES", j]

        # Ratio form with eps terms, as eq_ef_avg: defined (= ph) even if HBI use is ~0.
        eq_hbi_cost = Equation(m, "eq_hbi_cost", domain=[j], description="Average price paid per tonne of HBI, incl. freight, tariffs and import surcharge")
        eq_hbi_cost[j] = phb[j] == (
            (ph[j] * qhd[j] + Sum(i.where[i != j], hbi_delivered * hbi_flow) + eps * ph[j])
            / (qhd[j] + Sum(i.where[i != j], hbi_flow) + eps)
        )

        e_res = e_tech_set["RES"]
        eq_supply_res_hbi = Equation(m, "eq_supply_res_hbi", domain=[e_res, i], description="Green steel cost = EAF conversion + HBI bought")
        eq_supply_res_hbi[e_res, i] = psc_e[e_res, i] == c_eaf[i] + kappa_p * phb[i] + carbon_price_tech[e_res, i]
        supply_equations.append(eq_supply_res_hbi)

    # per-tech market clearing (EQUALITY to enforce exact clearing, no slack)
    eq_mkt_qsc_e = Equation(m, "eq_mkt_qsc_e", domain=[e, i], description="Per-technology market clearing equation for produced goods")
    eq_mkt_qsc_e[e, i] = qsc_e[e, i] == qd_e[e, i] + Sum(j.where[j != i], q_ij_e[e, i, j])

    eq_psc_pd_e = Equation(m, "eq_psc_pd_e", domain=[e, i], description="Equation linking tech-specific supply and domestic prices")
    # derive tech-specific domestic price from tech supply price
    eq_psc_pd_e[e, i] = pd_e[e, i] == psc_e[e, i]

    # aggregate total production from tech buckets (EQUALITY to force exact aggregation)
    eq_mkt_qsc = Equation(m, "eq_mkt_qsc", domain=[i], description="Aggregate market clearing equation for total production")
    eq_mkt_qsc[i] = qsc[i] == Sum(e, qsc_e[e, i])

    # Tonnage closure: qd/qm/qdc are CES composites (unnormalised CES at every nest), so
    # they don't add up in tonnes. Only the leaves are physical tonnes -- qd_e (domestic
    # tech-e steel) and q_ij_e (shipped tonnes) -- and exogenous demand is imposed on
    # them here, matched to the composite qdc. Together with eq_mkt_qsc_e this gives
    # sum(production) == sum(demand) in tonnes.
    if qdc_is_exog:
        eq_tonnes = Equation(m, "eq_tonnes", domain=[j], description="Physical tonnes received (domestic + imports, all techs) equal exogenous demand")
        eq_tonnes[j] = (
            Sum(e, qd_e[e, j]) + Sum(e, Sum(i.where[i != j], q_ij_e[e, i, j]))
        ) == dem_t[j]

    eq_ces_dom = Equation(m, "eq_ces_dom", domain=[j], description="Domestic demand equation for CES aggregator")
    eq_ces_dom[j] = qd[j] == qdc[j] * (
        theta_ces[j] * ((pdc[j] + eps) / (pd[j] + eps)) ** sig_ces
    ) #/ (
    #    theta_ces[j] * ((pdc[j] + eps) / (pd[j] + eps)) ** sig_ces +
    #    (1 - theta_ces[j]) * ((pdc[j] + eps) / (pm[j] + eps)) ** sig_ces
    # )

    eq_ces_imp = Equation(m, "eq_ces_imp", domain=[j], description="Import demand equation for CES aggregator")
    eq_ces_imp[j] = qm[j] == qdc[j] * (
        (1 - theta_ces[j]) * ((pdc[j] + eps) / (pm[j] + eps)) ** sig_ces
    ) #/ (
    #    theta_ces[j] * ((pdc[j] + eps) / (pd[j] + eps)) ** sig_ces +
    #    (1 - theta_ces[j]) * ((pdc[j] + eps) / (pm[j] + eps)) ** sig_ces
    # )

    eq_dom_tech_qty_ces = Equation(m, "eq_dom_tech_qty_ces", domain=[e, j], description="Per-technology domestic demand equation for CES aggregator")
    eq_dom_tech_qty_ces[e, j] = qd_e[e, j] == qd[j] * beta_dom[e, j] * (
        (pd[j] + eps) / (pd_e[e, j] + eps)
    ) ** sig_tech
    # normalize per-tech domestic demand by denominator to ensure consistency with pd_e definition and avoid scale issues.
    # eq_dom_tech_qty_ces[e, j] = qd_e[e, j] == qd[j] * (
    #    beta_dom[e, j] * ((pd[j] + eps) / (pd_e[e, j] + eps)) ** sig_tech
    # ) / (Sum(f, beta_dom[f, j] * ((pd[j] + eps) / (pd_e[f, j] + eps)) ** sig_tech) + eps)

    eq_imp_tech_qty_ces = Equation(m, "eq_imp_tech_qty_ces", domain=[e, j], description="Per-technology import demand equation for CES aggregator")
    eq_imp_tech_qty_ces[e, j] = qm_e[e, j] == qm[j] * beta_imp[e, j] * (
        (pm[j] + eps) / (pm_e[e, j] + eps)
    ) ** sig_tech
    # normalize per-tech import demand by denominator to ensure consistency with pm_e definition and avoid scale issues.
    # eq_imp_tech_qty_ces[e, j] = qm_e[e, j] == qm[j] * (
    #    beta_imp[e, j] * ((pm[j] + eps) / (pm_e[e, j] + eps)) ** sig_tech
    # ) / (Sum(f, beta_imp[f, j] * ((pm[j] + eps) / (pm_e[f, j] + eps)) ** sig_tech) + eps)

    # Per-region eps override for the two price aggregators below. When the override
    # makes one tech's beta exactly 1 (its counterpart exactly 0), the aggregator
    # algebraically collapses to price[j] = price_e[active_tech,j] + eps -- a fixed
    # 1e-8 bias against the true limit price[j] = price_e[active_tech,j]. Zeroing eps
    # for that region removes the bias; identical to the scalar eps everywhere else
    # (including whenever the override isn't used at all).
    eps_dom_price_zero_regions = set()
    eps_imp_price_zero_regions = set()
    if tech_share_override is not None:
        eps_dom_price_zero_regions = {reg for reg in regions if any(zero_beta_dom[(t, reg)] for t in active_techs)}
        eps_imp_price_zero_regions = {reg for reg in regions if any(zero_beta_imp[(t, reg)] for t in active_techs)}
    eps_dom_price = Parameter(
        m, "eps_dom_price", domain=[j],
        records=[[reg, 0.0 if reg in eps_dom_price_zero_regions else eps] for reg in regions],
        description="Per-region eps for eq_dom_price_ces; zeroed only where tech_share_override makes a tech's beta_dom exactly 0/1",
    )
    eps_imp_price = Parameter(
        m, "eps_imp_price", domain=[j],
        records=[[reg, 0.0 if reg in eps_imp_price_zero_regions else eps] for reg in regions],
        description="Per-region eps for eq_imp_price_ces; zeroed only where tech_share_override makes a tech's beta_imp exactly 0/1",
    )

    eq_dom_price_ces = Equation(m, "eq_dom_price_ces", domain=[j], description="Domestic price equation for CES aggregator")
    eq_dom_price_ces[j] = pd[j] == (
        Sum(e, beta_dom[e, j] * (pd_e[e, j] + eps_dom_price[j]) ** (1 - sig_tech))
    ) ** (1 / (1 - sig_tech))

    eq_imp_price_ces = Equation(m, "eq_imp_price_ces", domain=[j], description="Import price equation for CES aggregator")
    eq_imp_price_ces[j] = pm[j] == (
        Sum(e, beta_imp[e, j] * (pm_e[e, j] + eps_imp_price[j]) ** (1 - sig_tech))
    ) ** (1 / (1 - sig_tech))

    eq_pdc_def = Equation(m, "eq_pdc_def", domain=[j], description="Domestic price definition for CES aggregator")
    eq_pdc_def[j] = pdc[j] == (
        theta_ces[j] * pd[j] ** (1 - sig_ces) + (1 - theta_ces[j]) * pm[j] ** (1 - sig_ces)
    ) ** (1 / (1 - sig_ces))

    if not qdc_is_exog:
        eq_qdc_dem = Equation(m, "eq_qdc_dem", domain=[j], description="Domestic demand equation for CES aggregator (only if demand is not exogenous; the default model uses exogenous demand inputs)")
        eq_qdc_dem[j] = qdc[j] == qdc0[j] * scale_dem[j] * ((pdc[j] / (pdc0[j] + eps)) ** (-eps_dem))

    # Delivered price of tech-e steel from i in j: producer price plus trade wedge, plus
    # CBAM, minus rebate. Under an averaged CBAM basis the per-tech terms are zero and the
    # common charge gap[i,j] * ef_avg is added instead.
    delivered_price = pd_e[e, i] * (1 + tc[i, j]) + cbam_param_tech[e, i, j] - export_subsidy_tech[e, i, j]
    if cbam_avg:
        # A tech that tech_share_override keeps out of every import nest is never shipped:
        # it carries no border charge. Its price is then not pinned down (it can sit near
        # 0), and the averaged rebate would push its delivered price below 0 (x**y error).
        _traded = {t: not (tech_share_override is not None and imp_zero_everywhere[t]) for t in active_techs}
        tech_traded = Parameter(m, "tech_traded", domain=[e], records=[[t, 1.0 if v else 0.0] for t, v in _traded.items()])
        # Blend weights: the per-tech terms above carry (1 - w), the gaps in the wedge w.
        delivered_price = delivered_price + tech_traded[e] * cbam_wedge_avg

    eq_pm_e_def = Equation(m, "eq_pm_e_def", domain=[e, j])
    eq_pm_e_def[e, j] = pm_e[e, j] == (
        Sum(i.where[i != j], alpha_imp_tech[e, i, j] * (delivered_price + eps) ** (1 - sig_imp_e[e]))
    ) ** (1 / (1 - sig_imp_e[e]))

    # Bilateral flows
    eq_qij_dem = Equation(m, "eq_qij_dem", domain=[e, i, j], description="Bilateral trade flow equation")
    eq_qij_dem[e, i, j].where[i != j] = q_ij_e[e, i, j] == qm_e[e, j] * alpha_imp_tech[e, i, j] * (
        (pm_e[e, j] + eps) / (delivered_price + eps)
    ) ** sig_imp_e[e]

    # Consistency of the averaged CBAM basis. Ratio form (d eq / d ef_avg = 1): the
    # multiplied form ef_avg * sum q == sum ef q has a Jacobian of sum q, which let PATH
    # collapse the flows and stall on a degenerate point. The eps terms keep the ratio
    # defined (and equal to ef_start) if every flow of a pair is degenerate at 0.
    if cbam_avg:
        if avg_basis == "import_mix":
            eq_ef_avg = Equation(m, "eq_ef_imp", domain=[i, j], description="ef_imp equals the emission-factor mix of i's shipments to j")
            eq_ef_avg[i, j].where[pol_pair[i, j]] = ef_avg[i, j] == (
                (Sum(e, ef_tech[e, i] * q_ij_e[e, i, j]) + eps * ef_start[i]) / (Sum(e, q_ij_e[e, i, j]) + eps)
            )
        else:
            eq_ef_avg = Equation(m, "eq_ef_prod", domain=[i], description="ef_prod equals the emission-factor mix of i's production")
            eq_ef_avg[i] = ef_avg[i] == (
                (Sum(e, ef_tech[e, i] * qsc_e[e, i]) + eps * ef_start[i]) / (Sum(e, qsc_e[e, i]) + eps)
            )
    # Normalize bilateral flows by denominator to ensure consistency with pm_e definition and avoid scale issues.
    # eq_qij_dem[e, i, j].where[i != j] = q_ij_e[e, i, j] == qm_e[e, j] * (
    #    alpha_imp_tech[e, i, j] * (pd_e[e, i] * (1 + tc[i, j]) + cbam_param_tech[e, i, j] - export_subsidy_tech[e, i, j] + eps) ** (-sig_imp_e[e])
    # ) / (Sum(k.where[k != j], alpha_imp_tech[e, k, j] * (pd_e[e, k] * (1 + tc[k, j]) + cbam_param_tech[e, k, j] - export_subsidy_tech[e, k, j] + eps) ** (-sig_imp_e[e])))

    q_ij_e.fx[e, i, i] = 0.0

    mcp_matches = {
        eq_psc_pd_e: pd_e,
        eq_mkt_qsc: qsc,
        eq_pdc_def: pdc,
        eq_pm_e_def: pm_e,
        eq_qij_dem: q_ij_e,
    }
    # Match per-tech supply and per-tech market-clearing for MCP complementarity.
    # Every supply-curve group here is matched to price (psc_e), never quantity --
    # regardless of a curve's own orientation (price-of-qty or qty-of-price), because
    # eq_mkt_qsc_e (below) always separately and independently owns qsc_e via market
    # clearing. (This is not true of every solver variant in this file -- the
    # deprecated CET path's eq_qsc_sup_exp matches quantity instead, precisely because
    # it lacks an independent market-clearing equation; see SupplyCurve.orientation's
    # docstring in src/supply_curves.py.)
    for eq in supply_equations:
        mcp_matches[eq] = psc_e
    mcp_matches[eq_mkt_qsc_e] = qsc_e
    if qdc_is_exog:
        mcp_matches[eq_tonnes] = qdc                # tonnage closure pins the CES composite
    else:
        mcp_matches[eq_qdc_dem] = qdc
    mcp_matches[eq_ces_dom] = qd                    # PRIMARY: CES split eq_ces_dom
    mcp_matches[eq_ces_imp] = qm                    # PRIMARY: CES split eq_ces_imp
    mcp_matches[eq_dom_tech_qty_ces] = qd_e         # Per-tech allocation
    mcp_matches[eq_imp_tech_qty_ces] = qm_e         # Per-tech allocation
    mcp_matches[eq_dom_price_ces] = pd              # Aggregate price from per-tech
    mcp_matches[eq_imp_price_ces] = pm              # Aggregate price from per-tech
    if cbam_avg:
        mcp_matches[eq_ef_avg] = ef_avg             # Averaged CBAM basis (ef_imp / ef_prod)
    if mu_scrap is not None:
        mcp_matches[eq_scrap_cap] = mu_scrap        # Global scrap cap <-> scarcity rent
    if hbi_market is not None:
        for eq in hbi_supply_equations:
            mcp_matches[eq] = ph                    # HBI supply curve <-> HBI price
        mcp_matches[eq_hbi_mkt] = qh                # HBI clearing <-> HBI production
        mcp_matches[eq_hbi_ces_dom] = qhd
        mcp_matches[eq_hbi_ces_imp] = qhm
        mcp_matches[eq_hbi_pc_def] = phc
        mcp_matches[eq_hbi_pm_def] = phm
        mcp_matches[eq_hbi_tonnes] = qhc            # HBI tonnage closure pins the composite
        mcp_matches[eq_hbi_cost] = phb

    model = Model(m, "SteelTrade_NoCET", problem="MCP", matches=mcp_matches)

    # Export to PDF (before solving) -- structural documentation of the equation set, not
    # data-dependent, so callers doing many solves in a loop (e.g. the climate-club ABM) can
    # skip this entirely via export_diagnostics=False.
    if export_diagnostics:
        export_model_to_pdf(
            model=model,  # ✅ Pass the Model object (not Container m
            filename="trade_model_equations_RES-fossil_no_CET",
            output_dir="outputs/latex",
            compile_pdf=False,
        )

        try:
            equation_objects = [
                *supply_equations,
                eq_mkt_qsc_e,
                eq_psc_pd_e,
                eq_mkt_qsc,
                eq_ces_dom,
                eq_ces_imp,
                eq_dom_tech_qty_ces,
                eq_imp_tech_qty_ces,
                eq_dom_price_ces,
                eq_imp_price_ces,
                eq_pdc_def,
            ]
            equation_objects.append(eq_tonnes if qdc_is_exog else eq_qdc_dem)
            equation_objects.extend([eq_pm_e_def, eq_qij_dem])
            if cbam_avg:
                equation_objects.append(eq_ef_avg)
            if hbi_market is not None:
                equation_objects.extend([*hbi_supply_equations, eq_hbi_mkt, eq_hbi_ces_dom, eq_hbi_ces_imp,
                                         eq_hbi_pc_def, eq_hbi_pm_def, eq_hbi_tonnes, eq_hbi_cost])
            append_equations_to_tex(
                output_dir="outputs/latex",
                filename="trade_model_equations_RES-fossil_no_CET",
                equations=equation_objects,
            )
        except Exception as exc:
            print(f"⚠️ Equation appendix export failed, continuing with solve: {exc}")

    solve_kwargs = {"solver": "PATH"}
    if verbose:
        solve_kwargs["output"] = sys.stdout
    if log_dir is not None:
        from pathlib import Path as _Path
        _log_path = _Path(log_dir) / f"green-grey-log-file_{year}_{drivers.get('scenario', 'na')}.txt"
        _log_path.parent.mkdir(parents=True, exist_ok=True)
        solve_kwargs["options"] = Options(log_file=str(_log_path))

    if cbam_avg and avg_basis == "import_mix":
        # Two-stage solve. ef_imp[i,j] reacts to the tech mix of a single bilateral flow,
        # which swings hard while PATH searches; started cold, it can drag the solve into a
        # spurious corner (all prices at their floor). Stage 1 solves with ef_imp held at
        # ef_start -- an ordinary fixed-charge CBAM (a fixed MCP variable drops its matched
        # equation) -- and stage 2 releases it, warm-started from that equilibrium.
        model.solve(**solve_kwargs)
        for o, d in _pol_pairs:
            ef_avg.lo[o, d] = 0.0
            ef_avg.up[o, d] = _ef_max[o]
    model.solve(**solve_kwargs)

    # Strict scrap-cap guard: a capped solve is either optimal and within the cap, or an error
    # -- never a result that silently exceeds the scrap available.
    mu_scrap_level = None
    if mu_scrap is not None:
        _status_name = getattr(model.status, "name", str(model.status))
        if _status_name not in {"OptimalGlobal", "OptimalLocal", "Solved", "SolvedUnique"}:
            raise RuntimeError(f"Scrap-capped solve for {year} not optimal (status {_status_name}).")
        _scrap_mt = float(qsc_e.records.loc[qsc_e.records["e"] == "scrap", "level"].sum()) * Q_SCALE / 1e6
        if _scrap_mt > scrap_cap_mt * (1.0 + 1e-6):
            raise RuntimeError(
                f"Scrap cap violated in {year}: scrap-EAF output {_scrap_mt:.3f} Mt > cap {scrap_cap_mt:.3f} Mt."
            )
        mu_scrap_level = float(mu_scrap.records["level"].iloc[0])

    # HBI market reporting (tonnes, EUR/t): per region, and bilateral flows.
    hbi_table = qh_ij_table = None
    if hbi_market is not None:
        def _lvl(var, col):
            return var.records.set_index(col)["level"].reindex(regions).fillna(0.0)

        # Bilateral flows from the solved levels, by the same CES demand as hbi_flow above.
        _ph, _phm, _qhm = _lvl(ph, "i"), _lvl(phm, "j"), _lvl(qhm, "j")
        _f = pandas.DataFrame([(o, d) for o in regions for d in regions if o != d], columns=["i", "j"])
        _f["p_prod"] = [float(_ph[o]) for o in _f["i"]]
        _f["p_surcharge"] = surcharge
        _f["p_deliv"] = [p * (1 + _tc_h[(o, d)]) + surcharge for p, o, d in zip(_f["p_prod"], _f["i"], _f["j"])]
        _f["quantity"] = [
            float(_qhm[d])
            * _alpha_h[(o, d)]
            * ((float(_phm[d]) + eps) / (pdl + eps)) ** sig_h_imp_val
            * Q_SCALE
            for o, d, pdl in zip(_f["i"], _f["j"], _f["p_deliv"])
        ]
        qh_ij_table = _f[["i", "j", "quantity", "p_prod", "p_surcharge", "p_deliv"]].reset_index(drop=True)

        _imp_t = _f.groupby("j")["quantity"].sum().reindex(regions).fillna(0.0)
        _imp_v = (_f["quantity"] * _f["p_deliv"]).groupby(_f["j"]).sum().reindex(regions).fillna(0.0)
        _exp_t = _f.groupby("i")["quantity"].sum().reindex(regions).fillna(0.0)
        _dom_t = _lvl(qhd, "j") * Q_SCALE
        _res = qsc_e.records[qsc_e.records["e"] == "RES"].set_index("i")["level"].reindex(regions).fillna(0.0) * Q_SCALE
        _used = _dom_t + _imp_t
        hbi_table = pandas.DataFrame({
            "region": regions,
            "green_steel": _res.values,                      # t RES steel produced
            "hbi_used": _used.values,                        # = kappa * green_steel
            "hbi_own": _dom_t.values,                        # own HBI used at home
            "hbi_imports": _imp_t.values,
            "hbi_exports": _exp_t.values,
            "hbi_production": (_lvl(qh, "i") * Q_SCALE).values,
            "own_hbi_share": (_dom_t / _used.where(_used > 0)).values,
            "hbi_price": _lvl(ph, "i").values,               # producer price on the HBI curve
            "hbi_cost": _lvl(phb, "j").values,               # average paid per t, incl. freight/tariff
            "hbi_import_price": (_imp_v / _imp_t.where(_imp_t > 0)).values,
            "hbi_import_price_index": _lvl(phm, "j").values,
            "c_eaf": [_c_eaf[reg] for reg in regions],
        })
        _bal = (hbi_table["hbi_used"] - kappa * hbi_table["green_steel"]).abs().max()
        if _bal > 1e-3 * max(1.0, float(hbi_table["green_steel"].max())):
            import warnings
            warnings.warn(f"HBI tonnage closure violated by up to {_bal:.3g} t.", RuntimeWarning)

    # DIAGNOSTIC: Compute CO2 emissions by region from fossil (and, when active, scrap)
    # production and their respective emission factors. RES is excluded -- exempt (0)
    # by design, same as its carbon price.
    emission_factors_scrap = scrap_carbon_policy["emission_factors"]
    try:
        co2_by_region = {}
        # Only compute if emission_factors is a dict and qsc_e has records
        if isinstance(emission_factors, dict) and hasattr(qsc_e, 'records') and qsc_e.records is not None:
            if {"e", "i", "level"}.issubset(qsc_e.records.columns):
                for reg in regions:
                    co2_by_region[reg] = 0.0
                    for tech, ef_dict in (("fossil", emission_factors), ("scrap", emission_factors_scrap)):
                        if tech not in active_techs:
                            continue
                        tech_mask = (qsc_e.records["e"] == tech) & (qsc_e.records["i"] == reg)
                        tech_records = qsc_e.records[tech_mask]
                        tech_qty = float(tech_records["level"].sum() * Q_SCALE) if not tech_records.empty else 0.0
                        ef = ef_dict.get(reg, 1.5 if tech == "fossil" else 0.0)
                        co2_by_region[reg] += (tech_qty * ef) / 1e6  # Convert from tCO2 to MtCO2
            else:
                co2_by_region = {reg: 0.0 for reg in regions}
        else:
            co2_by_region = {reg: 0.0 for reg in regions}
    except Exception as e:
        print(f"  [WARN] CO2 calculation failed: {e}")
        co2_by_region = {reg: 0.0 for reg in regions}

    # Import wedge per (tech, importer): shipped tonnes (sum of q_ij_e) vs the CES import
    # composite qm_e. Under unnormalised CES these differ by design (tonnes per composite
    # unit > 1 when origin prices are dispersed), so this is a diagnostic of the CES
    # variety wedge, not a clearing residual -- mass balance is checked in tonnes via
    # tonnage_residual below.
    imp_clearing_residual = (
        q_ij_e.records[q_ij_e.records["i"] != q_ij_e.records["j"]]
        .groupby(["e", "j"], observed=False)["level"]
        .sum()
        .reset_index()
        .rename(columns={"level": "import_tonnes"})
    )
    imp_clearing_residual = imp_clearing_residual.merge(
        qm_e.records[["e", "j", "level"]].rename(columns={"level": "import_composite"}),
        on=["e", "j"],
        how="outer",
    ).fillna(0.0)
    imp_clearing_residual["tonnes_per_composite"] = (
        imp_clearing_residual["import_tonnes"]
        / imp_clearing_residual["import_composite"].where(imp_clearing_residual["import_composite"] > 0)
    )
    imp_clearing_residual[["import_tonnes", "import_composite"]] = (
        imp_clearing_residual[["import_tonnes", "import_composite"]] * Q_SCALE
    )

    qij_records = q_ij_e.records
    q_ij_total = _unscale_quantity_records(
        qij_records[qij_records["i"] != qij_records["j"]]
        .groupby(["i", "j"], observed=False)["level"]
        .sum()
        .reset_index(),
        ["i", "j"],
        "quantity",
        Q_SCALE,
    )
    qe_total = _unscale_quantity_records(
        qij_records[qij_records["i"] != qij_records["j"]]
        .groupby("i", observed=False)["level"]
        .sum()
        .reset_index(),
        ["i"],
        "export_vol",
        Q_SCALE,
    )

    # Physical tonnes received per region = the leaves (domestic tech-e steel + imported
    # tonnes, all techs). qd/qm/qdc are CES composites and don't add up in tonnes.
    qd_e_by_reg = qd_e.records.groupby("j", observed=False)["level"].sum()
    imp_t_by_reg = (
        qij_records[qij_records["i"] != qij_records["j"]]
        .groupby("j", observed=False)["level"]
        .sum()
    )
    tonnes_recv = (qd_e_by_reg.add(imp_t_by_reg, fill_value=0.0)).reindex(regions).fillna(0.0)
    tonnes_recv_df = pandas.DataFrame({"i": regions, "q_tot": tonnes_recv.values * Q_SCALE})

    # DIAGNOSTIC (tonnage closure): with exogenous demand, physical tonnes received must
    # equal demand in every region, i.e. tech_demand_ratio == 1 up to solver tolerance.
    if qdc_is_exog:
        dem_total = sum(float(exog_qdc_dict.get(reg, 0.0)) for reg in regions) / Q_SCALE
        tech_demand_ratio = float(tonnes_recv.sum()) / (dem_total + 1e-12)
        tonnage_residual = pandas.DataFrame({
            "region": regions,
            "demand": [float(exog_qdc_dict.get(reg, 0.0)) for reg in regions],
            "tonnes_received": tonnes_recv.values * Q_SCALE,
        })
        tonnage_residual["residual"] = tonnage_residual["tonnes_received"] - tonnage_residual["demand"]
        if abs(tech_demand_ratio - 1.0) > 1e-6:
            import warnings
            warnings.warn(
                f"Tonnage closure violated: tonnes received / demand = {tech_demand_ratio:.8f}.",
                RuntimeWarning,
            )
    else:
        tech_demand_ratio = float("nan")
        tonnage_residual = None

    # Regional producer price = tonnage-weighted average of the per-tech producer prices
    # (EUR/t, including the carbon cost), plus the same average net of carbon cost. Note the
    # composition effect: a shift towards the dearer technology raises it even when no
    # per-tech price changes -- read it next to psc_e.
    _cp_tech = {("fossil", reg): float(carbon_price_dict.get(reg, 0.0)) for reg in regions}
    if "scrap" in active_techs:
        _cp_tech.update({("scrap", reg): float(carbon_price_dict_scrap.get(reg, 0.0)) for reg in regions})
    _prod = qsc_e.records[["e", "i", "level"]].rename(columns={"level": "q"}).merge(
        psc_e.records[["e", "i", "level"]].rename(columns={"level": "p"}), on=["e", "i"]
    )
    _prod["cp"] = [_cp_tech.get((str(t), str(reg)), 0.0) for t, reg in zip(_prod["e"], _prod["i"])]
    _prod["pq"] = _prod["p"] * _prod["q"]
    _prod["pq_net"] = (_prod["p"] - _prod["cp"]) * _prod["q"]
    _agg = _prod.groupby("i", observed=False)[["q", "pq", "pq_net"]].sum().reindex(regions)
    _q = _agg["q"].where(_agg["q"] > 0)
    psc_df = pandas.DataFrame({
        "i": regions,
        "price_agg": (_agg["pq"] / _q).values,
        "price_agg_net": (_agg["pq_net"] / _q).values,
    })

    # Prices per tonne and money flows (post-solve reporting; see _price_reporting).
    def _long(records, cols):
        out = records[cols + ["level"]].copy()
        for c in cols:
            out[c] = out[c].astype(str)
        return out.rename(columns={"level": "q"}).assign(q=lambda x: x["q"] * Q_SCALE)

    # CBAM / rebate actually charged per tonne, {(e, i, j): EUR/t}: the per-tech dicts
    # (RES exempt) scaled by (1 - avg_share), plus avg_share * gap * solved ef_avg for every
    # traded tech (RES included). avg_share is 0 for "tech", 1 for the averaged bases and
    # cbam_import_weight for a blend.
    _cbam_e, _rebate_e = {}, {}
    cbam_ef_avg = None
    _tech_share = 1.0 - avg_share if cbam_avg else 1.0
    _tech_share_rb = 1.0 - rebate_share if cbam_avg else 1.0
    _wedge_by_tech = {"fossil": (cbam_dict, export_subsidy_dict)}
    if "scrap" in active_techs:
        _wedge_by_tech["scrap"] = (cbam_dict_scrap, export_subsidy_dict_scrap)
    for _t, (_cb, _rb) in _wedge_by_tech.items():
        _cbam_e.update({(_t, o, d): _tech_share * float(v) for (o, d), v in _cb.items()})
        _rebate_e.update({(_t, o, d): _tech_share_rb * float(v) for (o, d), v in _rb.items()})
    if cbam_avg:
        _ef_rec = ef_avg.records
        if avg_basis == "import_mix":
            cbam_ef_avg = {(str(o), str(d)): float(v) for o, d, v in _ef_rec[["i", "j", "level"]].itertuples(index=False)}
        else:
            cbam_ef_avg = {str(o): float(v) for o, v in _ef_rec[["i", "level"]].itertuples(index=False)}
        for (o, d), gap in cbam_gap_dict.items():
            _ef = cbam_ef_avg.get((o, d) if avg_basis == "import_mix" else o, 0.0)
            for _t in (t for t in active_techs if _traded[t]):
                _cbam_e[(_t, o, d)] = _cbam_e.get((_t, o, d), 0.0) + avg_share * _ef * gap
                _rebate_e[(_t, o, d)] = _rebate_e.get((_t, o, d), 0.0) + rebate_share * _ef * rebate_gap_dict[(o, d)]
    _pd_e = {(str(e_), str(i_)): float(v) for e_, i_, v in pd_e.records[["e", "i", "level"]].itertuples(index=False)}
    price_rep = _price_reporting(
        regions,
        flows=_long(q_ij_e.records, ["e", "i", "j"]),
        prod_price=_pd_e,
        dom_sales=_long(qd_e.records, ["e", "j"]),
        production=_long(qsc_e.records, ["e", "i"]),
        tc=base_levels["tc0"],
        cbam=_cbam_e,
        rebate=_rebate_e,
        carbon_cost=_cp_tech,
    )

    return {
        "status": model.status,
        "q_ij": q_ij_total,
        "qsc": _unscale_quantity_records(qsc.records, ["i"], "production", Q_SCALE),
        "qe": qe_total,
        # EUR/t prices buyers pay and the money flows behind them (the regional pd/pm/pdc
        # are CES price indices) -- see _price_reporting.
        **price_rep,
        "qd": _unscale_quantity_records(qd.records, ["j"], "q_dom", Q_SCALE).rename(columns={"j": "i"}),
        "qm": _unscale_quantity_records(qm.records, ["j"], "q_imp", Q_SCALE).rename(columns={"j": "i"}),
        # "qdc" stays in physical tonnes (domestic + imported, all techs) -- every
        # downstream consumer reads q_tot as consumption in tonnes. The CES composite
        # quantity (index units, pairs with pdc) is reported separately.
        "qdc": tonnes_recv_df,
        "qdc_composite": _unscale_quantity_records(qdc.records, ["j"], "q_comp", Q_SCALE).rename(columns={"j": "i"}),
        "tonnage_residual": tonnage_residual,
        "pd": pd.records[["i", "level"]].rename(columns={"level": "price_dom"}),
        # "pe": pd.records[["i", "level"]].rename(columns={"level": "price_exp"}),
        # Average producer price per tonne (EUR/t); price_agg_net excludes the carbon cost.
        "psc": psc_df,
        "pm": pm.records[["j", "level"]].rename(columns={"j": "i", "level": "price_imp"}),
        "pdc": pdc.records[["j", "level"]].rename(columns={"j": "i", "level": "price_comp"}),
        "green_grey_nest": tech_nest,
        
        # Per-tech diagnostic outputs to inspect price ratios and allocations
        "qsc_e": _unscale_quantity_records(qsc_e.records, ["e", "i"], "production_e", Q_SCALE).rename(columns={"i": "region"}),
        "qd_e": _unscale_quantity_records(qd_e.records, ["e", "j"], "q_dom_e", Q_SCALE).rename(columns={"j": "region"}),
        "qm_e": _unscale_quantity_records(qm_e.records, ["e", "j"], "q_imp_e", Q_SCALE).rename(columns={"j": "region"}),
        "pd_e": pd_e.records[["e", "i", "level"]].rename(columns={"i": "region", "level": "price_dom_e"}),
        "psc_e": psc_e.records[["e", "i", "level"]].rename(columns={"i": "region", "level": "price_supply_e"}),
        "alpha_imp": _export_parameter_records(alpha_imp.records, ["i", "j"]),
        "alpha_imp_tech": _export_parameter_records(alpha_imp_tech.records, ["e", "i", "j"]),
        "_tech_demand_ratio": tech_demand_ratio,
        "pm_e": pm_e.records[["e", "j", "level"]].rename(columns={"j": "region", "level": "price_imp_e"}),
        "q_ij_e": _unscale_quantity_records(q_ij_e.records, ["e", "i", "j"], "quantity_e", Q_SCALE),
        "imp_clearing_residual": imp_clearing_residual.rename(columns={"e": "tech", "j": "region"}),
        # Global scrap cap (Mt of scrap-EAF steel) and its scarcity rent (EUR/t, included in
        # psc_e for scrap); both None when no cap was given.
        "scrap_cap_Mt": scrap_cap_mt,
        "mu_scrap": mu_scrap_level,
        # HBI market (None when drivers["hbi_market"] is off): per-region HBI balance and
        # prices, and bilateral HBI flows -- see the HBI block above.
        "hbi": hbi_table,
        "qh_ij": qh_ij_table,
        "carbon_policy": {
            "carbon_price": carbon_price_dict,
            "cbam_matrix": cbam_dict,
            "export_subsidy": export_subsidy_dict,
            # Scrap-EAF's own carbon policy dicts (see compute_carbon_policy's
            # scrap_carbon_policy docstring entry). compute_carbon_policy() always
            # computes these from the CBAM file's SCRAP-EAF column, regardless of
            # whether "scrap" is an active technology this solve -- so they carry real
            # values even in a 2-tech (fossil/RES) solve, for downstream consumers
            # (e.g. club_payoff.py) to read unconditionally. They are NOT wired into
            # this solve's own equations unless "scrap" in active_techs, though (see
            # carbon_price_tech/cbam_param_tech/export_subsidy_tech above).
            "carbon_price_scrap": carbon_price_dict_scrap,
            "cbam_matrix_scrap": cbam_dict_scrap,
            "export_subsidy_scrap": export_subsidy_dict_scrap,
            # What was actually charged in this solve, whatever the basis: {(e, i, j): EUR/t}
            # for every active tech (missing key = 0). Under an averaged basis the
            # cbam_matrix*/export_subsidy* dicts above are the per-tech reference values,
            # NOT what was charged -- read these instead.
            "cbam_basis": cbam_basis,
            "cbam_import_weight": cbam_import_weight,  # import-average share of a "tech" blend
            "cbam_rebate_import_weight": rebate_import_weight,  # the export rebate's share
            "cbam_blend_basis": cbam_blend_basis,  # the average the weights blend with
            "cbam_tech": _cbam_e,
            "export_subsidy_tech": _rebate_e,
            # Solved average emission factor (tCO2/t): {(i, j): ef} for import_mix, {i: ef}
            # for production_mix, None for the "tech" basis (or when no gap is nonzero).
            "cbam_ef_avg": cbam_ef_avg,
        },
        "co2_emissions": pandas.DataFrame({
            "region": list(co2_by_region.keys()),
            "co2_emissions": list(co2_by_region.values())
        }),
    }


def _solve_trade_model_no_cet_legacy(year, regions, params, drivers, elasticities,
                                      export_diagnostics: bool = False, log_dir=None, verbose: bool = True):
    # export_diagnostics/log_dir/verbose accepted for signature uniformity with
    # solve_trade_model()'s other variants -- this legacy path has never done LaTeX/PDF
    # export or written a solver log file, so these are no-ops here (see core_equation.py's
    # module docstring / the no_cet CES path for where they actually take effect).

    if drivers.get("scrap_cap_Mt") is not None:
        raise ValueError("The global scrap cap (drivers['scrap_cap_Mt']) is only supported in the CES model.")

    if len(params) == 3:
        df_alpha, df_theta_ces, base_levels = params
    elif len(params) == 5:
        df_alpha, df_theta_ces, _, _, base_levels = params
    else:
        raise ValueError("Unexpected no-CET parameter tuple length.")

    if "e" in df_alpha.columns:
        df_alpha = df_alpha[df_alpha["e"] == df_alpha["e"].iloc[0]].copy()

    alpha_green_mode = str(drivers.get("alpha_green_mode", "historic")).strip().lower()
    trade_tech = str(drivers.get("trade_tech", "")).strip().lower()
    if trade_tech == "res" and alpha_green_mode in {"homogeneous"}:
        df_alpha = _homogeneous_alpha(df_alpha, regions)

    eps = 1e-8
    Q_SCALE = ms.Q_SCALE  # see config/model_settings.py

    m = Container()
    r = Set(m, "r", records=regions)
    i = Alias(m, "i", r)
    j = Alias(m, "j", r)

    sig_ces = Parameter(m, "sig_ces", records=elasticities["sigma_dom"])
    sig_imp = Parameter(m, "sig_imp", records=elasticities["sigma_imp"])
    eps_dem = Parameter(m, "eps_dem", records=elasticities["eps_d"])
    eps_s = Parameter(m, "eps_s", records=elasticities["eta_s"])

    alpha_imp = Parameter(m, "alpha_imp", domain=[i, j], records=df_alpha[["i", "j", "alpha"]])
    theta_ces = Parameter(m, "theta_ces", domain=[j], records=df_theta_ces[["j", "delta_dom"]])
    tc = Parameter(m, "tc", domain=[i, j], records=[[k[0], k[1], v] for k, v in base_levels["tc0"].items()], description="Transport cost (ad-valorem rate)")

    qdc0 = Parameter(m, "qdc0", domain=[j], records=[[k, v / Q_SCALE] for k, v in base_levels["QDC0"].items()])
    pdc0 = Parameter(m, "pdc0", domain=[j], records=[[k, v] for k, v in base_levels["PDC0"].items()])

    A_sup = Parameter(
        m,
        "A_sup",
        domain=[i],
        records=[[reg, (base_levels["QSC0"][reg] / Q_SCALE) / (base_levels["PD0"][reg] ** elasticities["eta_s"])] for reg in regions],
    )

    scenario = drivers.get("scenario", None)
    carbon_price_dict, cbam_dict, export_subsidy_dict = _single_tech_carbon_policy(
        drivers, regions, base_levels, year, scenario
    )

    # Additive carbon price parameter
    carbon_price = Parameter(m, "carbon_price", domain=[i], records=[[k, v] for k, v in carbon_price_dict.items()])

    cbam_param = Parameter(m, "cbam", domain=[i, j], records=[[k[0], k[1], v] for k, v in cbam_dict.items()])

    # Export subsidy parameter (bilateral -- gap-based rebate, see compute_carbon_policy())
    export_subsidy = Parameter(m, "export_subsidy", domain=[i, j], records=[[k[0], k[1], v] for k, v in export_subsidy_dict.items()])
    scale_dem = Parameter(
        m,
        "scale_dem",
        domain=[j],
        records=[[k, v] for k, v in drivers.get("demand_scale", {reg: 1.0 for reg in regions}).items()],
    )

    pd = Variable(m, "pd", domain=[i], type="positive")
    psc = Variable(m, "psc", domain=[i], type="positive")
    pm = Variable(m, "pm", domain=[j], type="positive")
    pdc = Variable(m, "pdc", domain=[j], type="positive")

    qsc = Variable(m, "qsc", domain=[i], type="positive")
    qd = Variable(m, "qd", domain=[j], type="positive")
    qm = Variable(m, "qm", domain=[j], type="positive")

    # qdc is always the CES composite; exogenous physical demand (drivers["exog_qdc"],
    # tonnes) is imposed on the leaves qd + sum_i q_ij via eq_tonnes, matched to qdc.
    exog_qdc_dict = drivers.get("exog_qdc", None)
    qdc_is_exog = exog_qdc_dict is not None
    qdc = Variable(m, "qdc", domain=[j], type="positive", description="CES composite demand (scaled index units, not tonnes)")
    if qdc_is_exog:
        dem_t = Parameter(
            m,
            "dem_t",
            domain=[j],
            records=[[reg, float(exog_qdc_dict[reg]) / Q_SCALE] for reg in regions if reg in exog_qdc_dict],
            description="Exogenous physical steel demand (tonnes / Q_SCALE)",
        )

    exog_psc_dict = drivers.get("exog_psc", None)
    psc_is_exog = exog_psc_dict is not None

    q_ij = Variable(m, "q_ij", domain=[i, j], type="positive")

    for v in [pd, psc, pm, pdc, qsc, qd, qm]:
        v.lo[r] = 1e-4
    qdc.lo[r] = 1e-4

    for reg in regions:
        pd_init = base_levels["PD0"][reg]
        psc_init = pd_init
        pm_init = base_levels["PM0"][reg]
        pdc_init = base_levels["PDC0"][reg]
        q_prod_base = base_levels["QSC0"][reg]
        q_cons_base = base_levels["QDC0"][reg]

        sh_ces_vals = df_theta_ces[df_theta_ces["j"] == reg]["delta_dom"].values
        sh_dom_ces = sh_ces_vals[0] if len(sh_ces_vals) > 0 else 0.8

        psc.l[reg] = psc_init
        if psc_is_exog:
            psc.fx[reg] = float(exog_psc_dict.get(reg, psc_init))
        pd.l[reg] = pd_init
        pdc.l[reg] = pdc_init
        pm.l[reg] = pm_init
        qsc.l[reg] = q_prod_base / Q_SCALE
        if qdc_is_exog and reg in exog_qdc_dict:
            qdc.l[reg] = float(exog_qdc_dict[reg]) / Q_SCALE
        else:
            qdc.l[reg] = q_cons_base / Q_SCALE
        qd.l[reg] = (q_cons_base / Q_SCALE) * sh_dom_ces
        qm.l[reg] = (q_cons_base / Q_SCALE) * (1 - sh_dom_ces)

    qm_init = {}
    for reg in regions:
        q_cons_base = base_levels["QDC0"][reg]
        sh_ces_vals = df_theta_ces[df_theta_ces["j"] == reg]["delta_dom"].values
        sh_dom_ces = sh_ces_vals[0] if len(sh_ces_vals) > 0 else 0.8
        qm_init[reg] = (q_cons_base / Q_SCALE) * (1 - sh_dom_ces)

    for _, row in df_alpha.iterrows():
        o, d, val = row["i"], row["j"], row["alpha"]
        if o != d:
            q_ij.l[o, d] = max(qm_init.get(d, 1.0) * val, 1e-4)

    if qdc_is_exog:
        # Tonnage closure (see the CES path): physical tonnes received == demand.
        eq_tonnes = Equation(m, "eq_tonnes", domain=[j])
        eq_tonnes[j] = qd[j] + Sum(i.where[i != j], q_ij[i, j]) == dem_t[j]

    eq_supply = Equation(m, "eq_supply", domain=[i])
    eq_supply[i] = qsc[i] == A_sup[i] * (pd[i] - carbon_price[i]) ** eps_s

    eq_psc_pd = Equation(m, "eq_psc_pd", domain=[i])
    eq_psc_pd[i] = psc[i] == pd[i]

    eq_mkt_qsc = Equation(m, "eq_mkt_qsc", domain=[i])
    eq_mkt_qsc[i] = qsc[i] >= qd[i] + Sum(j.where[j != i], q_ij[i, j])

    eq_pdc_def = Equation(m, "eq_pdc_def", domain=[j])
    eq_pdc_def[j] = pdc[j] == (
        theta_ces[j] * pd[j] ** (1 - sig_ces) + (1 - theta_ces[j]) * pm[j] ** (1 - sig_ces)
    ) ** (1 / (1 - sig_ces))

    if not qdc_is_exog:
        eq_qdc_dem = Equation(m, "eq_qdc_dem", domain=[j])
        eq_qdc_dem[j] = qdc[j] == qdc0[j] * scale_dem[j] * ((pdc[j] / (pdc0[j] + eps)) ** (-eps_dem))

    eq_ces_dom = Equation(m, "eq_ces_dom", domain=[j])
    eq_ces_dom[j] = qd[j] == qdc[j] * theta_ces[j] * ((pdc[j] + eps) / (pd[j] + eps)) ** sig_ces

    eq_ces_imp = Equation(m, "eq_ces_imp", domain=[j])
    eq_ces_imp[j] = qm[j] == qdc[j] * (1 - theta_ces[j]) * ((pdc[j] + eps) / (pm[j] + eps)) ** sig_ces

    eq_pm_def = Equation(m, "eq_pm_def", domain=[j])
    eq_pm_def[j] = pm[j] == (
        Sum(i.where[i != j], alpha_imp[i, j] * (pd[i] * (1 + tc[i, j]) + cbam_param[i, j] - export_subsidy[i, j] + eps) ** (1 - sig_imp))
    ) ** (1 / (1 - sig_imp))

    eq_qij_dem = Equation(m, "eq_qij_dem", domain=[i, j])
    eq_qij_dem[i, j].where[i != j] = q_ij[i, j] == qm[j] * alpha_imp[i, j] * (
        (pm[j] + eps) / (pd[i] * (1 + tc[i, j]) + cbam_param[i, j] - export_subsidy[i, j] + eps)
    ) ** sig_imp

    q_ij.fx[i, i] = 0.0

    mcp_matches = {
        # Supply curve should be paired with price, while qsc is reserved for market clearing.
        eq_supply: pd,
        eq_psc_pd: psc,
        eq_mkt_qsc: qsc,
        eq_pdc_def: pdc,
        eq_ces_dom: qd,
        eq_ces_imp: qm,
        eq_pm_def: pm,
        eq_qij_dem: q_ij,
    }
    if qdc_is_exog:
        mcp_matches[eq_tonnes] = qdc
    else:
        mcp_matches[eq_qdc_dem] = qdc

    model = Model(m, "SteelTrade_NoCET", problem="MCP", matches=mcp_matches)
    model.solve(solver="PATH")

    # Physical tonnes received per region (qd is domestic tonnes in the single-tech
    # model; imports are the bilateral leaves). qdc itself is the CES composite.
    qij_rec = q_ij.records[q_ij.records["i"] != q_ij.records["j"]]
    imp_t = qij_rec.groupby("j", observed=False)["level"].sum()
    dom_t = qd.records.set_index("j")["level"]
    tonnes_recv = dom_t.add(imp_t, fill_value=0.0).reindex(regions).fillna(0.0)
    tonnes_recv_df = pandas.DataFrame({"i": regions, "q_tot": tonnes_recv.values * Q_SCALE})

    # Prices per tonne and money flows (post-solve reporting), one tech label for the run.
    _tech = trade_tech or "agg"

    def _long(records, cols):
        out = records[cols + ["level"]].copy()
        for c in cols:
            out[c] = out[c].astype(str)
        return out.rename(columns={"level": "q"}).assign(q=lambda x: x["q"] * Q_SCALE, e=_tech)

    price_rep = _price_reporting(
        regions,
        flows=_long(q_ij.records, ["i", "j"]),
        prod_price={(_tech, str(i_)): float(v) for i_, v in pd.records[["i", "level"]].itertuples(index=False)},
        dom_sales=_long(qd.records, ["j"]),
        production=_long(qsc.records, ["i"]),
        tc=base_levels["tc0"],
        cbam={(_tech, o, d): float(v) for (o, d), v in cbam_dict.items()},
        rebate={(_tech, o, d): float(v) for (o, d), v in export_subsidy_dict.items()},
        carbon_cost={(_tech, reg): float(v) for reg, v in carbon_price_dict.items()},
    )

    return {
        **price_rep,
        "status": model.status,
        "q_ij": _unscale_quantity_records(q_ij.records, ["i", "j"], "quantity", Q_SCALE),
        "qsc": _unscale_quantity_records(qsc.records, ["i"], "production", Q_SCALE),
        "qe": (
            _unscale_quantity_records(
                q_ij.records[q_ij.records["i"] != q_ij.records["j"]]
                .groupby("i", observed=False)["level"]
                .sum()
                .reset_index(),
                ["i"],
                "export_vol",
                Q_SCALE,
            )
        ),
        "qd": _unscale_quantity_records(qd.records, ["j"], "q_dom", Q_SCALE).rename(columns={"j": "i"}),
        "qm": _unscale_quantity_records(qm.records, ["j"], "q_imp", Q_SCALE).rename(columns={"j": "i"}),
        "qdc": tonnes_recv_df,
        "qdc_composite": _unscale_quantity_records(qdc.records, ["j"], "q_comp", Q_SCALE).rename(columns={"j": "i"}),
        "pd": pd.records[["i", "level"]].rename(columns={"level": "price_dom"}),
        "pe": pd.records[["i", "level"]].rename(columns={"level": "price_exp"}),
        "psc": psc.records[["i", "level"]].rename(columns={"level": "price_agg"}),
        "pm": pm.records[["j", "level"]].rename(columns={"j": "i", "level": "price_imp"}),
        "pdc": pdc.records[["j", "level"]].rename(columns={"j": "i", "level": "price_comp"}),
        "alpha_imp": _export_parameter_records(alpha_imp.records, ["i", "j"]),
        "carbon_policy": {
            "carbon_price": carbon_price_dict,
            "cbam_matrix": cbam_dict,
            "export_subsidy": export_subsidy_dict,
        },
    }


def _solve_trade_model_cet(year, regions, params, drivers, elasticities,
                            export_diagnostics: bool = False, log_dir=None, verbose: bool = True):
    # export_diagnostics/log_dir/verbose accepted for signature uniformity with
    # solve_trade_model()'s other variants -- this path has never done LaTeX/PDF export or
    # written a solver log file, so these are no-ops here (see the no_cet CES path for
    # where they actually take effect).

    df_alpha, df_theta_ces, df_theta_cet, df_beta_dom, df_beta_imp, base_levels = params
    eps = 1e-8
    Q_SCALE = ms.Q_SCALE  # see config/model_settings.py

    m = Container()
    r = Set(m, "r", records=regions)
    i = Alias(m, "i", r)
    j = Alias(m, "j", r)

    sig_cet = Parameter(m, "sig_cet", records=elasticities.get("sigma_exp", 2.0))
    sig_ces = Parameter(m, "sig_ces", records=elasticities["sigma_dom"])
    sig_imp = Parameter(m, "sig_imp", records=elasticities["sigma_imp"])
    eps_dem = Parameter(m, "eps_dem", records=elasticities["eps_d"])
    eta_sup = Parameter(m, "eta_sup", records=elasticities["eta_s"])

    alpha_imp = Parameter(m, "alpha_imp", domain=[i, j], records=df_alpha[["i", "j", "alpha"]])
    theta_ces = Parameter(m, "theta_ces", domain=[j], records=df_theta_ces[["j", "delta_dom"]])
    theta_cet = Parameter(m, "theta_cet", domain=[i], records=df_theta_cet[["i", "delta_exp"]])

    tc = Parameter(m, "tc", domain=[i, j], records=[[k[0], k[1], v] for k, v in base_levels["tc0"].items()], description="Transport cost (ad-valorem rate)")
    qsc0 = Parameter(m, "qsc0", domain=[i], records=[[k, v / Q_SCALE] for k, v in base_levels["QSC0"].items()])
    qdc0 = Parameter(m, "qdc0", domain=[j], records=[[k, v / Q_SCALE] for k, v in base_levels["QDC0"].items()])
    pdc0 = Parameter(m, "pdc0", domain=[j], records=[[k, v] for k, v in base_levels["PDC0"].items()])
    psc0 = Parameter(m, "psc0", domain=[i], records=[[k, v] for k, v in base_levels["PSC0"].items()])
    exp_supply_curves = drivers.get("exp_supply_curves", {}) or {}
    exp_curve_regions = [reg for reg in regions if reg in exp_supply_curves]
    power_supply_regions = [reg for reg in regions if reg not in exp_supply_curves]
    r_exp_supply = Set(m, "r_exp_supply", domain=r, records=exp_curve_regions or None)
    r_pow_supply = Set(m, "r_pow_supply", domain=r, records=power_supply_regions or None)
    exp_scale = Parameter(
        m,
        "exp_scale",
        domain=[r],
        records=[[reg, float(exp_supply_curves[reg]["scale"])] for reg in exp_curve_regions] or None,
    )
    exp_rate = Parameter(
        m,
        "exp_rate",
        domain=[r],
        records=[[reg, float(exp_supply_curves[reg]["rate"])] for reg in exp_curve_regions] or None,
    )

    scenario = drivers.get("scenario", None)
    carbon_price_dict, cbam_dict, export_subsidy_dict = _single_tech_carbon_policy(
        drivers, regions, base_levels, year, scenario
    )

    cbam_param = Parameter(m, "cbam", domain=[i, j], records=[[k[0], k[1], v] for k, v in cbam_dict.items()])
    scale_dem = Parameter(
        m,
        "scale_dem",
        domain=[j],
        records=[[k, v] for k, v in drivers.get("demand_scale", {reg: 1.0 for reg in regions}).items()],
    )
    # Additive carbon price parameter
    carbon_price = Parameter(m, "carbon_price", domain=[i], records=[[k, v] for k, v in carbon_price_dict.items()])
    
    # Export subsidy parameter (bilateral -- gap-based rebate, see compute_carbon_policy())
    export_subsidy = Parameter(m, "export_subsidy", domain=[i, j], records=[[k[0], k[1], v] for k, v in export_subsidy_dict.items()])

    pd = Variable(m, "pd", domain=[i], type="positive")
    pe = Variable(m, "pe", domain=[i], type="positive")
    psc = Variable(m, "psc", domain=[i], type="positive")
    pm = Variable(m, "pm", domain=[j], type="positive")
    pdc = Variable(m, "pdc", domain=[j], type="positive")

    qsc = Variable(m, "qsc", domain=[i], type="positive")
    qd = Variable(m, "qd", domain=[j], type="positive")
    qe = Variable(m, "qe", domain=[i], type="positive")
    qm = Variable(m, "qm", domain=[j], type="positive")

    exog_qdc_dict = drivers.get("exog_qdc", None)
    if exog_qdc_dict is not None:
        qdc = Parameter(
            m,
            "qdc",
            domain=[j],
            records=[[reg, float(exog_qdc_dict[reg])] for reg in regions if reg in exog_qdc_dict],
        )
        qdc_is_exog = True
    else:
        qdc = Variable(m, "qdc", domain=[j], type="positive")
        qdc_is_exog = False

    exog_psc_dict = drivers.get("exog_psc", None)
    psc_is_exog = exog_psc_dict is not None
    exog_qsc_dict = drivers.get("exog_qsc", None)
    qsc_is_exog = exog_qsc_dict is not None

    q_ij = Variable(m, "q_ij", domain=[i, j], type="positive")

    price_vars = [pd, pe, psc, pm, pdc]
    qty_vars = [qsc, qe, qd, qm]
    if not qdc_is_exog:
        qty_vars.append(qdc)
    for v in price_vars:
        v.lo[r] = 1e-4
    for v in qty_vars:
        v.lo[r] = 1e-4

    for reg in regions:
        psc_init = base_levels["PSC0"][reg]
        pd_init = base_levels["PD0"][reg]
        pe_init = base_levels["PE0"][reg]
        if reg in exp_supply_curves:
            q_prod_base_mt = base_levels["QSC0"][reg] / 1e6
            psc_init = float(exp_supply_curves[reg]["scale"]) * float(effective_cost_scale.get(reg, 1.0)) * float(
                math.exp(float(exp_supply_curves[reg]["rate"]) * q_prod_base_mt)
            )
            pd_init = psc_init
            pe_init = psc_init
        pm_init = base_levels["PM0"][reg]
        pdc_init = base_levels["PDC0"][reg]
        q_prod_base = base_levels["QSC0"][reg]
        q_cons_base = base_levels["QDC0"][reg]

        sh_ces_vals = df_theta_ces[df_theta_ces["j"] == reg]["delta_dom"].values
        sh_dom_ces = sh_ces_vals[0] if len(sh_ces_vals) > 0 else 0.8
        sh_cet_vals = df_theta_cet[df_theta_cet["i"] == reg]["delta_exp"].values
        sh_dom_cet = sh_cet_vals[0] if len(sh_cet_vals) > 0 else 0.8

        psc.l[reg] = psc_init
        if psc_is_exog:
            psc.fx[reg] = float(exog_psc_dict.get(reg, psc_init))
        pd.l[reg] = pd_init
        pe.l[reg] = pe_init
        pdc.l[reg] = pdc_init
        pm.l[reg] = pm_init
        if qsc_is_exog:
            qsc.fx[reg] = float(exog_qsc_dict.get(reg, q_prod_base))
        else:
            qsc.l[reg] = q_prod_base
        if not qdc_is_exog:
            qdc.l[reg] = q_cons_base
        qd.l[reg] = q_cons_base * sh_dom_ces
        qm.l[reg] = q_cons_base * (1 - sh_dom_ces)
        qe.l[reg] = q_prod_base * (1 - sh_dom_cet)

    qm_init = {}
    for reg in regions:
        q_cons_base = base_levels["QDC0"][reg]
        sh_ces_vals = df_theta_ces[df_theta_ces["j"] == reg]["delta_dom"].values
        sh_dom_ces = sh_ces_vals[0] if len(sh_ces_vals) > 0 else 0.8
        qm_init[reg] = q_cons_base * (1 - sh_dom_ces)

    for _, row in df_alpha.iterrows():
        o, d, val = row["i"], row["j"], row["alpha"]
        if o != d:
            q_ij.l[o, d] = max(qm_init.get(d, 1.0) * val, 1e-4)

    if not qsc_is_exog:
        eq_qsc_sup_pow = Equation(m, "eq_qsc_sup_pow", domain=[r_pow_supply])
        eq_qsc_sup_pow[r_pow_supply] = qsc[r_pow_supply] == qsc0[r_pow_supply] * (
            (psc[r_pow_supply] / (psc0[r_pow_supply] + eps)) ** eta_sup
        ) + carbon_price[r_pow_supply]
        eq_qsc_sup_exp = Equation(m, "eq_qsc_sup_exp", domain=[r_exp_supply])
        eq_qsc_sup_exp[r_exp_supply] = psc[r_exp_supply] == (
            exp_scale[r_exp_supply]
            * gexp(exp_rate[r_exp_supply] * (qsc[r_exp_supply] / 1e6))
        ) + carbon_price[r_exp_supply]

    eq_psc_def = Equation(m, "eq_psc_def", domain=[i])
    eq_psc_def[i] = psc[i] == (
        theta_cet[i] * pd[i] ** (1 + sig_cet) + (1 - theta_cet[i]) * pe[i] ** (1 + sig_cet)
    ) ** (1 / (1 + sig_cet))

    eq_cet_qe = Equation(m, "eq_cet_qe", domain=[i])
    eq_cet_qe[i] = qe[i] == (1 - theta_cet[i]) * qsc[i] * ((pe[i] + eps) / (psc[i] + eps)) ** sig_cet

    eq_cet_qd = Equation(m, "eq_cet_qd", domain=[i])
    eq_cet_qd[i] = qd[i] == theta_cet[i] * qsc[i] * ((pd[i] + eps) / (psc[i] + eps)) ** sig_cet

    eq_qe_sum = Equation(m, "eq_qe_sum", domain=[i])
    eq_qe_sum[i] = qe[i] == Sum(j.where[j != i], q_ij[i, j])

    eq_pdc_def = Equation(m, "eq_pdc_def", domain=[j])
    eq_pdc_def[j] = pdc[j] == (
        theta_ces[j] * pd[j] ** (1 - sig_ces) + (1 - theta_ces[j]) * pm[j] ** (1 - sig_ces)
    ) ** (1 / (1 - sig_ces))

    if not qdc_is_exog:
        eq_qdc_dem = Equation(m, "eq_qdc_dem", domain=[j])
        eq_qdc_dem[j] = qdc[j] == qdc0[j] * scale_dem[j] * ((pdc[j] / (pdc0[j] + eps)) ** (-eps_dem))

    eq_ces_dom = Equation(m, "eq_ces_dom", domain=[j])
    eq_ces_dom[j] = qd[j] == qdc[j] * theta_ces[j] * ((pdc[j] + eps) / (pd[j] + eps)) ** sig_ces

    eq_ces_imp = Equation(m, "eq_ces_imp", domain=[j])
    eq_ces_imp[j] = qm[j] == qdc[j] * (1 - theta_ces[j]) * ((pdc[j] + eps) / (pm[j] + eps)) ** sig_ces

    eq_pm_def = Equation(m, "eq_pm_def", domain=[j])
    eq_pm_def[j] = pm[j] == (
        Sum(i.where[i != j], alpha_imp[i, j] * (pe[i] * (1 + tc[i, j]) + cbam_param[i, j] - export_subsidy[i, j] + eps) ** (1 - sig_imp))
    ) ** (1 / (1 - sig_imp))

    eq_qij_dem = Equation(m, "eq_qij_dem", domain=[i, j])
    eq_qij_dem[i, j].where[i != j] = q_ij[i, j] == qm[j] * alpha_imp[i, j] * (
        (pm[j] + eps) / (pe[i] * (1 + tc[i, j]) + cbam_param[i, j] - export_subsidy[i, j] + eps)
    ) ** sig_imp

    q_ij.fx[i, i] = 0.0

    mcp_matches = {
        eq_psc_def: psc,
        eq_cet_qe: pe,
        eq_cet_qd: pd,
        eq_qe_sum: qe,
        eq_pdc_def: pdc,
        eq_ces_dom: qd,
        eq_ces_imp: qm,
        eq_pm_def: pm,
        eq_qij_dem: q_ij,
    }
    if not qsc_is_exog and power_supply_regions:
        mcp_matches[eq_qsc_sup_pow] = qsc
    if not qsc_is_exog and exp_curve_regions:
        mcp_matches[eq_qsc_sup_exp] = qsc
    if not qdc_is_exog:
        mcp_matches[eq_qdc_dem] = qdc

    model = Model(m, "SteelTrade_CET", problem="MCP", matches=mcp_matches)
    model.solve(solver="PATH")

    return {
        "status": model.status,
        "q_ij": _unscale_quantity_records(q_ij.records, ["i", "j"], "quantity", Q_SCALE),
        "qsc": _unscale_quantity_records(qsc.records, ["i"], "production", Q_SCALE),
        "qe": _unscale_quantity_records(qe.records, ["i"], "export_vol", Q_SCALE),
        "qd": _unscale_quantity_records(qd.records, ["j"], "q_dom", Q_SCALE).rename(columns={"j": "i"}),
        "qm": _unscale_quantity_records(qm.records, ["j"], "q_imp", Q_SCALE).rename(columns={"j": "i"}),
        "qdc": (
            _unscale_quantity_records(qdc.records, ["j"], "q_tot", Q_SCALE).rename(columns={"j": "i"})
            if qdc_is_exog
            else _unscale_quantity_records(qdc.records, ["j"], "q_tot", Q_SCALE).rename(columns={"j": "i"})
        ),
        "pd": pd.records[["i", "level"]].rename(columns={"level": "price_dom"}),
        "pe": pe.records[["i", "level"]].rename(columns={"level": "price_exp"}),
        "psc": psc.records[["i", "level"]].rename(columns={"level": "price_agg"}),
        "pm": pm.records[["j", "level"]].rename(columns={"j": "i", "level": "price_imp"}),
        "pdc": pdc.records[["j", "level"]].rename(columns={"j": "i", "level": "price_comp"}),
        "alpha_imp": _export_parameter_records(alpha_imp.records, ["i", "j"]),
        "carbon_policy": {
            "carbon_price": carbon_price_dict,
            "cbam_matrix": cbam_dict,
            "export_subsidy": export_subsidy_dict,
        },
    }
