"""Inputs for the HBI market (drivers["hbi_market"] in src/core_equation.py).

With the HBI market on, green (RES) steel is no longer priced off TRACE's integrated
"combined" supply curve. Instead each region has
    - an HBI supply curve: TRACE's "hbi" product fit (same A_10a selected-fit file, same
      fit forms as the RES curve), the scarce resource (renewable sites / H2 load);
    - a flat EAF conversion cost c_eaf: TRACE's "steel" product, constant in quantity;
    - an Armington market for HBI (domestic vs imported HBI, then imports by origin),
      with freight and tariff rates from A_3f's "driron" category.
Green steel costs c_eaf + kappa * (average price paid per t of HBI). TRACE's combined
curve is exactly hbi(q) + c_eaf on the same quantity axis (1 t HBI per t steel), so with
no HBI trade this reproduces the old RES curve; exporting HBI moves a region up the same
curve its own green steel uses.

Imported HBI also carries a flat surcharge per tonne (ms.HBI_IMPORT_SURCHARGE, 11 EUR/t by
default) on top of freight and tariff.

Trade costs follow the steel side's choices (src/processing.py / src/parameters.py):
freight is the OECD ad-valorem rate, backfilled cell-wise from the UNCTAD rate, plus the
ad-valorem tariff, taken at the calibration year (--calib-year Y), or averaged over the
3-year window around it (--calib-year average[-Y]). Pairs or cells without DRI data get
the median rate over the pairs that have it (freight and tariff separately).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import model_settings as ms
from projection import (
    HBI_CURVE_REGION_MAP,
    _load_hbi_exp_supply_fits,
    build_hbi_exp_supply_curve_driver,
    nearest_fit_year,
)

_A3F_COLUMNS = {
    "t": ["year", "t"],
    "i": ["exp_region", "exp_region_atlas"],
    "j": ["imp_region", "imp_region_atlas"],
}
_FREIGHT_COL = "OECD_transport_ad-valorem"
_FREIGHT_BACKUP_COL = "Ad-valorem freight rate"
_TARIFF_COL = "tariff_ad-valorem"


@dataclass
class HbiMarketInputs:
    curve_fits: pd.DataFrame  # A_10a "hbi" fits, all fit years, column "region"
    conversion_cost: pd.DataFrame  # [region, year, c_eaf] EUR/t, TRACE "steel" product
    trade_cost: dict  # {(i, j): ad-valorem freight + tariff}, i != j
    trade_cost_table: pd.DataFrame  # per pair: freight, tariff, tc, and which were filled
    trade_cost_years: list[int]


def trade_cost_years(calib_year) -> list[int]:
    """Years whose DRI trade costs are averaged, mirroring the steel calibration:
    "base" -> VALID_BASE_YEAR; "Y" -> [Y]; "average-Y" -> the 3-year window around Y within
    VALID_BASE_YEAR..VALID_YEAR_MAX (clipped at the ends, as compute_yearly_params_and_avg
    does); "average" -> the window around VALID_YEAR_MAX."""
    s = str(calib_year).strip()
    if s == "base":
        return [ms.VALID_BASE_YEAR]
    if s == "average" or s.startswith("average-"):
        center = ms.VALID_YEAR_MAX if s == "average" else int(s.split("-", 1)[1])
        years = list(range(ms.VALID_BASE_YEAR, ms.VALID_YEAR_MAX + 1))
        if center not in years:
            raise ValueError(f"--calib-year {s}: {center} is outside {years[0]}-{years[-1]}.")
        half = ms.HBI_TRADE_COST_AVG_WINDOW // 2
        idx = years.index(center)
        return years[max(0, idx - half) : idx + half + 1]
    return [int(s)]


def _pick(df: pd.DataFrame, candidates: list[str]) -> str:
    col = next((c for c in candidates if c in df.columns), None)
    if col is None:
        raise KeyError(f"A_3f input has none of the columns {candidates}.")
    return col


def dri_trade_costs(raw: pd.DataFrame, regions: list[str], years: list[int]):
    """Ad-valorem HBI trade cost per ordered pair from A_3f rows of the DRI category.

    raw: A_3f rows (any categories; filtered to ms.HBI_TRADE_CATEGORY here).
    Returns ({(i, j): freight + tariff}, per-pair table).
    """
    df = raw[
        raw["category"].astype(str).str.strip().str.lower() == ms.HBI_TRADE_CATEGORY.lower()
    ].copy()
    df = df.rename(columns={_pick(df, c): k for k, c in _A3F_COLUMNS.items()})
    df["i"] = df["i"].astype(str).str.strip()
    df["j"] = df["j"].astype(str).str.strip()
    df = df[df["t"].isin(years) & (df["i"] != df["j"])]

    freight = df[_FREIGHT_COL] if _FREIGHT_COL in df.columns else pd.Series(np.nan, index=df.index)
    if _FREIGHT_BACKUP_COL in df.columns:
        freight = freight.fillna(df[_FREIGHT_BACKUP_COL])
    df["freight"] = freight
    df["tariff"] = df[_TARIFF_COL] if _TARIFF_COL in df.columns else np.nan

    # Mean over HS lines within a year, then over the window's years (as the steel side);
    # a missing cell stays missing here (the steel side treats it as 0) and is filled with
    # the median below.
    per_year = df.groupby(["t", "i", "j"])[["freight", "tariff"]].mean()
    per_pair = per_year.groupby(["i", "j"])[["freight", "tariff"]].mean()

    pairs = pd.MultiIndex.from_tuples(
        [(o, d) for o in regions for d in regions if o != d], names=["i", "j"]
    )
    table = per_pair.reindex(pairs)
    for col in ("freight", "tariff"):
        observed = table[col].dropna()
        if observed.empty:
            raise ValueError(f"No '{ms.HBI_TRADE_CATEGORY}' {col} rates in A_3f for years {years}.")
        table[f"{col}_filled"] = table[col].isna()
        table[col] = table[col].fillna(float(observed.median()))
    table["tc"] = table["freight"] + table["tariff"]
    table = table.reset_index()
    tc = {(o, d): float(v) for o, d, v in table[["i", "j", "tc"]].itertuples(index=False)}
    return tc, table


def load_eaf_conversion_costs(region_set: str | None = None) -> pd.DataFrame:
    """TRACE's EAF conversion cost per region and year (product "steel", EUR/t; constant in
    quantity), from the aggregated TRACE points file. Returns [region, year, c_eaf]."""
    rs = region_set or ms.REGION_SET
    path = ms.model_input_path(ms.region_set_file("HBI_SUPPLY_POINTS", rs))
    raw = pd.read_parquet(path)
    region_col = ms.region_set_column("HBI_SUPPLY_POINTS", rs)
    steel = raw[raw["product"] == "steel"].copy()
    steel["region"] = steel[region_col].replace(HBI_CURVE_REGION_MAP)
    spread = steel.groupby(["region", "year"])["LCOX_EUR_p_t"].agg(lambda s: s.max() - s.min())
    if (spread > 1e-6).any():
        raise ValueError(
            f"TRACE 'steel' cost varies with quantity in {path}: {spread[spread > 1e-6].to_dict()}"
        )
    out = steel.groupby(["region", "year"], as_index=False)["LCOX_EUR_p_t"].first()
    return out.rename(columns={"LCOX_EUR_p_t": "c_eaf"})


def load_hbi_market_inputs(
    region_set: str | None, regions: list[str], calib_year
) -> HbiMarketInputs:
    """Load everything the HBI market needs for one run (all projection years)."""
    rs = region_set or ms.REGION_SET
    # ATLAS_HBI_EXCLUDE (for the "combined" RES fits) is not applied here: the "hbi" fits
    # track the TRACE points in every region and year.
    curve_fits = _load_hbi_exp_supply_fits(
        ms.model_input_path(ms.region_set_file("HBI_EXP_SUPPLY", rs)),
        region_col=ms.region_set_column("HBI_EXP_SUPPLY", rs),
        product="hbi",
    )
    years = trade_cost_years(calib_year)
    a3f = pd.read_parquet(
        ms.model_input_path(ms.region_set_file("A3F", rs)),
        filters=[("category", "==", ms.HBI_TRADE_CATEGORY)],
    )
    tc, table = dri_trade_costs(a3f, regions, years)
    return HbiMarketInputs(
        curve_fits=curve_fits,
        conversion_cost=load_eaf_conversion_costs(rs),
        trade_cost=tc,
        trade_cost_table=table,
        trade_cost_years=years,
    )


def build_hbi_market_driver(
    inputs: HbiMarketInputs, regions: list[str], year: int, price_wedge: dict | None = None
) -> dict:
    """drivers["hbi_market"] for one projection year.

    HBI curve and conversion cost are matched to the nearest TRACE fit year (as the RES
    curve is). price_wedge {region: Gamma} (the "mix_adjusted" calibration price basis)
    scales both, exactly as it scales the combined RES curve they replace.
    """
    curves = build_hbi_exp_supply_curve_driver(inputs.curve_fits, regions, year=year)
    missing = [r for r in regions if r not in curves]
    if missing:
        raise ValueError(f"No TRACE 'hbi' supply-curve fit for regions {missing} (year {year}).")

    cc = inputs.conversion_cost
    use_year = nearest_fit_year(cc["year"].unique().tolist(), year)
    c_eaf = cc[cc["year"] == use_year].set_index("region")["c_eaf"].to_dict()
    missing = [r for r in regions if r not in c_eaf]
    if missing:
        raise ValueError(
            f"No TRACE 'steel' conversion cost for regions {missing} (year {use_year})."
        )
    c_eaf = {r: float(c_eaf[r]) for r in regions}

    if price_wedge:
        from calib_prices import scale_curve_price

        curves = {r: scale_curve_price(spec, price_wedge.get(r, 1.0)) for r, spec in curves.items()}
        c_eaf = {r: c * price_wedge.get(r, 1.0) for r, c in c_eaf.items()}

    return {
        "supply_curves": curves,
        "conversion_cost": c_eaf,
        "trade_cost": dict(inputs.trade_cost),
        "hbi_per_t_steel": ms.HBI_PER_T_STEEL,
        "import_surcharge": ms.HBI_IMPORT_SURCHARGE,
        # None = the steel elasticities (sigma_dom / sigma_imp) of the solve.
        "sigma_dom": ms.HBI_SIGMA_DOM,
        "sigma_imp": ms.HBI_SIGMA_IMP,
        "alpha_mode": ms.HBI_ALPHA_MODE,  # "equal" or "steel" (calibrated steel alpha)
    }
