"""
Data loading and preprocessing for the steel trade model.

Public API:
  load_and_process_data(df_prod, df_trade, ...) -> dict
    Normalises, filters, and balances production/trade/transport inputs
    into the data_dict format consumed by calibration and validation scripts.
"""

import pandas as pd
import numpy as np
from config import definitions as defs

# =============================================================
# Data settings
# =============================================================
# Main entry point used by calibration and validation workflows.

def load_and_process_data(
    df_prod,
    df_trade,
    year_min=defs.YEAR_MIN,
    year_max=defs.YEAR_MAX,
    trade_category=None,
    prod_category=None,
    include_tariffs_in_tc: bool = False,
):
    """
    Normalise and balance steel production, trade, and transport inputs.

    Args:
        df_prod: Production DataFrame. Accepted schemas:
                 - Legacy CSV:  Year, RegionCode, Production (kt)
                 - A4 parquet:  Year, RegionCode, quantity   (kt), category
        df_trade: Trade DataFrame. Accepted schemas:
                 - A3f parquet: combined trade + transport columns (recommended)
                 - Legacy CSV:  separate trade table (no longer supported)
        year_min, year_max: Year range to retain.
        trade_category: Product category to filter from A3f (required for A3f input).
            Accepts "+" to combine categories, e.g. "hs72_core+scrap".
        prod_category: If df_prod contains a 'category' column, filter to this
            category before processing. Also used as a fallback match in trade
            filtering when the aggregate HS72 label is absent.
        include_tariffs_in_tc: If True, add tariff_ad-valorem to freight in tc.

    Returns:
        dict with keys:
            regions              — sorted list of H12 region codes
            years                — sorted list of years present in production data
            production           — balanced production DataFrame (tonnes)
            trade                — bilateral trade flows DataFrame (tonnes / EUR)
            transport            — bilateral transport cost DataFrame (ad-valorem)
            transport_cost_label — human-readable label for the cost mode used
    """
    if _can_parse_a3f_schema(df_trade):
        if trade_category is None:
            raise ValueError("trade_category is required when loading trade/transport from A_3f parquet.")
        df_trade, df_trans, transport_cost_label = _prepare_trade_transport_from_a3f(
            df_trade.copy(),
            trade_category=trade_category,
            prod_category=prod_category,
            year_min=year_min,
            year_max=year_max,
            include_tariffs_in_tc=include_tariffs_in_tc,
        )
    else:
        raise ValueError("Legacy transport CSV input is no longer supported; please load trade/transport from A_3f.")

    df_prod_prepared = _prepare_production_table(df_prod, prod_category, year_min, year_max)
    df_bal = _balance_production_and_trade(df_prod_prepared, df_trade)

    return {
        "regions": sorted(df_bal["i"].unique()),
        "years": sorted(df_bal["t"].unique()),
        "production": df_bal,
        "trade": df_trade,
        "transport": df_trans,
        "transport_cost_label": transport_cost_label,
    }

# =============================================================
# BASIC STRING NORMALIZATION
# =============================================================
# Small utilities shared by the preprocessing pipeline.

def _normalize_string_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


# =============================================================
# TRADE AND TRANSPORT
# =============================================================
# Parse A_3f trade inputs and construct normalized bilateral trade/cost tables.

def _can_parse_a3f_schema(df_trade_raw: pd.DataFrame) -> bool:
    """Return True if df_trade_raw looks like an A_3f parquet (vs. a legacy CSV).

    The A_3f parquet bundles trade flows and transport costs in one table and
    carries a 'category' column for product filtering. Legacy CSVs lack these
    features. This check drives which parsing branch is taken in
    load_and_process_data.
    """
    required_any = {
        "t": ["t", "year"],
        "i": ["i", "exp_region", "exporter_Region", "exp_region_atlas"],
        "j": ["j", "imp_region", "importer_Region", "imp_region_atlas"],
        "q": ["q", "quantity", "weight"],
        "v": ["v_eur", "v", "trade_value", "FOB value (US$)"],
    }
    has_required_core = all(
        any(col in df_trade_raw.columns for col in candidates)
        for candidates in required_any.values()
    )
    has_transport = (
        "OECD_transport_ad-valorem" in df_trade_raw.columns
        or "Ad-valorem freight rate" in df_trade_raw.columns
    )
    return has_required_core and "category" in df_trade_raw.columns and has_transport


def _prepare_trade_transport_from_a3f(
    df_trade_raw: pd.DataFrame,
    trade_category: str,
    prod_category: str | None,
    year_min: int,
    year_max: int,
    include_tariffs_in_tc: bool = False,
):
    """Build normalised trade and transport tables from an A_3f parquet input.

    Returns (trade_df, transport_df, transport_cost_label).
    """
    # The A_3f schema has evolved; accept any of several column name variants
    # so older and newer parquet files both work without manual renaming.
    trade_col_candidates = {
        "t": ["t", "year"],
        "i": ["i", "exp_region", "exporter_Region", "exp_region_atlas"],
        "j": ["j", "imp_region", "importer_Region", "imp_region_atlas"],
        "q": ["q", "quantity", "weight"],
        # Prefer the EUR-denominated value; only fall back to a USD-only source
        # (legacy schema) when no v_eur column exists at all.
        "v": ["v_eur", "v", "trade_value", "FOB value (US$)"],
    }
    trade_rename = {}
    for std_col, candidates in trade_col_candidates.items():
        if std_col == "v":
            continue  # handled explicitly below -- "v" is both a std_col name and a
            # fallback candidate, so a plain rename would collide with a raw 'v'
            # column still present alongside the preferred 'v_eur' one.
        src_col = next((c for c in candidates if c in df_trade_raw.columns), None)
        if src_col is None:
            raise KeyError(
                f"A_3f input is missing required column for '{std_col}'. Tried: {candidates}"
            )
        trade_rename[src_col] = std_col

    v_src_col = next((c for c in trade_col_candidates["v"] if c in df_trade_raw.columns), None)
    if v_src_col is None:
        raise KeyError(
            f"A_3f input is missing required column for 'v'. Tried: {trade_col_candidates['v']}"
        )
    used_eur_value = v_src_col == "v_eur"

    df_trade_raw = df_trade_raw.rename(columns=trade_rename)
    df_trade_raw["v"] = df_trade_raw[v_src_col]
    df_trade_raw = _normalize_string_cols(df_trade_raw, ["i", "j"])

    # trade_category supports "+" to combine multiple categories (e.g. "hs72+scrap").
    trade_category_series = df_trade_raw["category"].astype(str).str.strip()
    trade_category_lc = trade_category_series.str.lower()
    target_trade_lc = str(trade_category).strip().lower()
    requested_trade_cats = [c.strip() for c in target_trade_lc.split("+") if c.strip()]
    if not requested_trade_cats:
        raise ValueError("trade_category must not be empty.")

    available_trade_cats = set(trade_category_lc.unique())
    missing_trade_cats = [c for c in requested_trade_cats if c not in available_trade_cats]
    target_prod_lc = str(prod_category).strip().lower() if prod_category is not None else None

    if not missing_trade_cats:
        trade_mask = trade_category_lc.isin(requested_trade_cats)
    elif target_trade_lc in {"hs72", "hs72_core"} and target_prod_lc in available_trade_cats:
        # "HS72" / "HS72_core" are aggregate labels that may be absent from the
        # category column; fall back to prod_category to keep product scope consistent.
        trade_mask = trade_category_lc == target_prod_lc
        print(
            f"  [Info] trade_category='{trade_category}' not found in A_3f; "
            f"falling back to prod_category='{prod_category}'."
        )
    else:
        raise ValueError(
            f"trade_category='{trade_category}' not found in A_3f categories. "
            f"Missing: {missing_trade_cats}. "
            f"Available examples: {sorted(trade_category_series.unique())[:10]}"
        )

    trade_mask = (
        trade_mask
        & (df_trade_raw["t"] >= year_min)
        & (df_trade_raw["t"] <= year_max)
    )
    df_trade_raw = df_trade_raw[trade_mask].copy()

    trade = df_trade_raw[df_trade_raw["i"] != df_trade_raw["j"]].copy()
    trade = trade[trade["q"] > 0].copy()
    if used_eur_value and trade["v"].isna().any():
        n_missing = int(trade["v"].isna().sum())
        raise ValueError(
            f"A_3f trade value ('v_eur') is missing for {n_missing} row(s) within "
            f"year range {year_min}-{year_max}. Refusing to silently substitute USD "
            "values for a EUR-calibrated run -- fix the upstream data or narrow "
            "year_min/year_max to exclude the gap."
        )
    trade["value"] = trade["v"] * 1000.0   # kEUR → EUR (kUSD → USD if v_eur unavailable)
    trade["weight"] = trade["q"]           # tonnes
    trade = trade[["t", "i", "j", "weight", "value"]]

    # Prefer the OECD bilateral ad-valorem rate; backfill individual missing
    # cells from the UNCTAD rate rather than falling back column-wide.
    transport_cost_source_col = "OECD_transport_ad-valorem"
    transport_cost_source_col_backup = "Ad-valorem freight rate"
    has_primary = transport_cost_source_col in df_trade_raw.columns
    has_backup = transport_cost_source_col_backup in df_trade_raw.columns
    if not has_primary and not has_backup:
        raise KeyError(
            "Transport cost column not found in A_3f input. "
            f"Tried '{transport_cost_source_col}' and '{transport_cost_source_col_backup}'."
        )

    selected_transport_cost_col = "transport_cost_ad_valorem"
    trans_cols = ["t", "i", "j"] + [
        c for c in (transport_cost_source_col, transport_cost_source_col_backup) if c in df_trade_raw.columns
    ]
    has_tariff_col = "tariff_ad-valorem" in df_trade_raw.columns
    if has_tariff_col:
        trans_cols.append("tariff_ad-valorem")

    transport = df_trade_raw[df_trade_raw["i"] != df_trade_raw["j"]][trans_cols].copy()
    transport = _normalize_string_cols(transport, ["i", "j"])

    if has_primary and has_backup:
        n_backfilled = int(
            (transport[transport_cost_source_col].isna() & transport[transport_cost_source_col_backup].notna()).sum()
        )
        transport[selected_transport_cost_col] = transport[transport_cost_source_col].fillna(
            transport[transport_cost_source_col_backup]
        )
        print(
            f"  [Info] Backfilled {n_backfilled} missing '{transport_cost_source_col}' "
            f"cells from '{transport_cost_source_col_backup}'."
        )
    elif has_primary:
        transport[selected_transport_cost_col] = transport[transport_cost_source_col]
    else:
        transport[selected_transport_cost_col] = transport[transport_cost_source_col_backup]
        print(
            "  [Info] "
            f"'{transport_cost_source_col}' not found in A_3f; "
            f"using '{transport_cost_source_col_backup}' as fallback."
        )

    transport[selected_transport_cost_col] = transport[selected_transport_cost_col].fillna(0.0)
    transport["tariff_ad-valorem"] = transport["tariff_ad-valorem"].fillna(0.0) if has_tariff_col else 0.0

    if include_tariffs_in_tc:
        transport["cost"] = transport[selected_transport_cost_col] + transport["tariff_ad-valorem"]
        transport_cost_label = "freight + tariff (ad-valorem)"
    else:
        transport["cost"] = transport[selected_transport_cost_col]
        transport_cost_label = "freight only (ad-valorem)"

    print(f"  Transport source column: {selected_transport_cost_col}")
    print(f"  Trade-cost mode: {transport_cost_label}")

    # Average across HS codes: multiple product lines share the same (i, j, t) corridor;
    # we collapse to one cost per bilateral pair per year.
    transport = transport.groupby(["t", "i", "j"], as_index=False)[["cost"]].mean()
    return trade, transport, transport_cost_label


# =============================================================
# PRODUCTION
# =============================================================
# Filter and normalize production inputs into the shared internal schema.

def _prepare_production_table(
    df_prod: pd.DataFrame,
    prod_category: str | None,
    year_min: int,
    year_max: int,
) -> pd.DataFrame:
    if prod_category is not None and "category" in df_prod.columns:
        cat_series = df_prod["category"].astype(str).str.strip()
        cat_lc = cat_series.str.lower()
        target_lc = str(prod_category).strip().lower()
        mask = (cat_lc == target_lc) | cat_lc.str.endswith("_" + target_lc)
        df_prod = df_prod[mask]
        if df_prod.empty:
            raise ValueError(
                f"No production rows found for prod_category='{prod_category}'. "
                f"Available examples: {sorted(cat_series.unique())[:10]}"
            )

    prod = df_prod.copy().rename(columns={"Year": "t"})
    region_src_col = next((c for c in ("RegionCode", "region") if c in prod.columns), None)
    if region_src_col is None:
        raise KeyError("Production input must contain one of: RegionCode, region.")
    prod = prod.rename(columns={region_src_col: "i"})
    if "prod" not in prod.columns:
        if "Production" in prod.columns:
            prod = prod.rename(columns={"Production": "prod"})
        elif "quantity" in prod.columns:
            prod = prod.rename(columns={"quantity": "prod"})
        else:
            raise KeyError("Production input must contain one of: prod, Production, quantity.")

    prod = prod[(prod["t"] >= year_min) & (prod["t"] <= year_max)].copy()
    prod["prod"] *= 1000.0
    return prod


# =============================================================
# BALANCING
# =============================================================
# Combine production and trade into model-facing balance and diagnostics tables.

def _build_export_reference_prices(df_trade: pd.DataFrame) -> pd.DataFrame:
    export_prices = df_trade.groupby(["i", "t"], as_index=False).agg({"value": "sum", "weight": "sum"})
    export_prices["ref_price"] = export_prices["value"] / export_prices["weight"]
    return export_prices[["i", "t", "ref_price"]]


def _balance_production_and_trade(df_prod: pd.DataFrame, df_trade: pd.DataFrame) -> pd.DataFrame:
    export_ref_prices = _build_export_reference_prices(df_trade)
    balanced = pd.merge(df_prod, export_ref_prices, on=["i", "t"], how="left")
    balanced["ref_price"] = balanced["ref_price"].fillna(1.0)

    total_exports = df_trade.groupby(["i", "t"])["weight"].sum().reset_index(name="total_export_qty")
    total_imports = (
        df_trade.groupby(["j", "t"])["weight"]
        .sum()
        .reset_index()
        .rename(columns={"j": "i", "weight": "total_import_qty"})
    )

    balanced = pd.merge(balanced, total_exports, on=["i", "t"], how="left")
    balanced = pd.merge(balanced, total_imports, on=["i", "t"], how="left").fillna(0)

    # Cap model exports at available production and keep excess as re-export diagnostics.
    balanced["total_export_qty_raw"] = balanced["total_export_qty"]
    balanced["export_from_production_qty"] = np.minimum(balanced["total_export_qty_raw"], balanced["prod"])
    balanced["reexport_qty"] = np.maximum(balanced["total_export_qty_raw"] - balanced["prod"], 0)
    balanced["total_export_qty"] = balanced["export_from_production_qty"]
    balanced["domestic_qty"] = np.maximum(balanced["prod"] - balanced["export_from_production_qty"], 0)

    # Negative apparent consumption is clipped to zero and preserved as a balance gap diagnostic.
    balanced["consumption_qty_raw"] = (
        balanced["prod"] + balanced["total_import_qty"] - balanced["total_export_qty_raw"]
    )
    balanced["consumption_qty"] = np.maximum(balanced["consumption_qty_raw"], 0)
    balanced["balance_gap_qty"] = balanced["consumption_qty"] - balanced["consumption_qty_raw"]
    return balanced

