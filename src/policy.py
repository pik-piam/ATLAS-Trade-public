# =================================================================
# Carbon Policy Module (Carbon Tax + CBAM)
#
# Processes carbon pricing and border adjustment mechanisms,
# converting them into cost shifters for the trade model.
# =================================================================

# Default carbon intensity by REMIND region (tCO2 / t crude steel)
# Sources: World Steel Association, IEA. Reflects BF-BOF vs EAF mix.
# Kept as fallback for missing data
default_emission_factors = {
    "CHA": 2.0,   # China: ~85% BF-BOF, coal-heavy grid
    "IND": 2.1,   # India: high coal dependence
    "REF": 1.8,   # Russia/CIS: gas-based but inefficient
    "MEA": 1.6,   # Middle East: DRI-EAF mix
    "SSA": 1.9,   # Sub-Saharan Africa: limited scrap, coal
    "OAS": 1.7,   # Other Asia (SE Asia)
    "LAM": 1.4,   # Latin America: charcoal BF, some EAF
    "NEU": 1.5,   # Non-EU Europe (Turkey): significant EAF
    "JPN": 1.4,   # Japan: efficient BF-BOF
    "CAZ": 1.2,   # Canada/Australia/NZ: cleaner grid, more EAF
    "EUR": 1.3,   # EU27: best available tech, growing EAF/H2
    "USA": 1.0,   # USA: ~70% EAF
}


def load_carbon_price_series(regions, year, bound=None):
    """
    Load carbon prices (EUR/tCO2) for the given regions/year/bound from the EU ETS
    price-trajectory parquet file.

    Factored out of compute_carbon_policy() so other callers (e.g. the climate-club
    ABM, which needs EUR's own price series independently of a full policy compute)
    can reuse the exact same lookup instead of duplicating it.

    Parameters
        regions : list[str]
        year : int
        bound : str, optional
            "LOW"/"MID"/"HIGH"/"MAX" EU ETS trajectory. Defaults to
            config.model_settings.CARBON_PRICE_BOUND ("MID") if not given.

    Returns
        dict {region: float}. Empty dict if the file/query yields nothing or on any load error.

    Raises
        ValueError if the matched rows carry a non-EUR 'currency' value -- this is a data
        integrity problem, not a "file missing" condition, so it is not swallowed like
        other load errors below.
    """
    from config import model_settings as ms_local
    import pandas as pd

    try:
        carbon_price_df = pd.read_parquet(ms_local.model_input_path(ms_local.FILE_CARBON_PRICES))
        resolved_bound = bound or getattr(ms_local, "CARBON_PRICE_BOUND", "MID")
        filtered = carbon_price_df[(carbon_price_df["Region"].isin(regions)) &
                                  (carbon_price_df["year"] == year) &
                                  (carbon_price_df["Bound"] == resolved_bound)]
    except Exception:
        return {}

    if "currency" in filtered.columns:
        # Only validate currency where a real price exists -- most regions have no
        # EU ETS price at all (CO2_price/currency both NaN), which is a normal
        # "no carbon price for this region" row, not a currency problem.
        priced = filtered[filtered["CO2_price"].notna()]
        bad_currency = priced.loc[priced["currency"] != "EUR", "currency"].unique()
        if len(bad_currency):
            raise ValueError(
                f"{ms_local.FILE_CARBON_PRICES} carbon prices are not EUR-denominated "
                f"for the requested rows (found: {list(bad_currency)}). The model assumes "
                "EUR throughout -- fix the upstream data or add an explicit conversion."
            )

    out = {}
    for _, row in filtered.iterrows():
        region = row["Region"]
        price = row["CO2_price"]
        out[region] = float(price) if pd.notna(price) else 0.0
    return out


def cbam_basis_from_drivers(drivers):
    """drivers["cbam_basis"] validated against config.model_settings.CBAM_BASES (default "tech").

    "tech"           -- each technology pays its own emission factor (the original CBAM:
                        fossil/scrap their own EF, RES exempt).
    "import_mix"     -- every tonne shipped i -> j pays the tonnage-weighted average EF of
                        i's shipments to j (all techs, RES included at 0).
    "production_mix" -- every tonne from i pays the average EF of i's production mix.

    Both averaged bases are endogenous (they depend on solved flows/production) and are
    solved inside the green/grey MCP; the export rebate follows the same basis. Only the
    multi-tech (green_grey_nest="ces") solver uses this -- a single-aggregate solve has
    one good, so every basis coincides with "tech" there.
    """
    from config import model_settings as ms

    basis = str(drivers.get("cbam_basis") or ms.CBAM_BASIS_DEFAULT).strip().lower()
    if basis not in ms.CBAM_BASES:
        raise ValueError(f"Unknown drivers['cbam_basis'] {basis!r}. Use one of {ms.CBAM_BASES}.")
    return basis


def cbam_import_weight_from_drivers(drivers):
    """drivers["cbam_import_weight"] w in [0, 1] (default 0): share of the import-average
    CBAM in a blend with the per-tech one, for the "tech" basis only. Every tonne of tech e
    shipped i -> j then pays gap * [(1 - w) * ef_e,i + w * ef_imp,ij] (the export rebate is
    blended the same way): w = 0 is the plain "tech" basis, w = 1 equals "import_mix"."""
    w = float(drivers.get("cbam_import_weight") or 0.0)
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"drivers['cbam_import_weight'] must be in [0, 1], got {w}.")
    if w > 0.0 and cbam_basis_from_drivers(drivers) != "tech":
        raise ValueError(
            "drivers['cbam_import_weight'] blends the per-tech and the import-average CBAM, so it "
            "needs cbam_basis 'tech' (cbam_basis 'import_mix' is the weight-1 case)."
        )
    return w


CBAM_BLEND_BASES = ("import_mix", "production_mix")


def cbam_blend_basis_from_drivers(drivers):
    """drivers["cbam_blend_basis"]: which average the "tech"-basis weights blend with --
    "import_mix" (default; the mix of i's shipments to j, per exporter) or "production_mix"
    (the mix of i's production): charge = gap * [(1 - w) * ef_e,i + w * ef_avg]."""
    basis = str(drivers.get("cbam_blend_basis") or "import_mix").strip().lower()
    if basis not in CBAM_BLEND_BASES:
        raise ValueError(f"Unknown drivers['cbam_blend_basis'] {basis!r}. Use one of {CBAM_BLEND_BASES}.")
    return basis


def cbam_rebate_import_weight_from_drivers(drivers):
    """drivers["cbam_rebate_import_weight"] w_r in [0, 1]: the export rebate's own
    import-average weight, rebate = rgap * [(1 - w_r) * ef_e,i + w_r * ef_imp,ij]. None or
    absent (default) = the same weight as the CBAM (cbam_import_weight_from_drivers)."""
    value = drivers.get("cbam_rebate_import_weight")
    if value is None:
        return cbam_import_weight_from_drivers(drivers)
    w = float(value)
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"drivers['cbam_rebate_import_weight'] must be in [0, 1], got {w}.")
    if w > 0.0 and cbam_basis_from_drivers(drivers) != "tech":
        raise ValueError("drivers['cbam_rebate_import_weight'] needs cbam_basis 'tech'.")
    return w


def _resolve_carbon_prices(drivers, regions, year):
    """Per-CO2 carbon price {region: EUR/tCO2}: the EU ETS parquet series for `year`
    (unless drivers["carbon_price_override"]), else drivers["carbon_price"], else 0.

    drivers["coalition"] (list of region codes, --coalition) then sets every member's price
    to the anchor's (config.model_settings.COALITION_ANCHOR, "EUR"). Every instrument below
    is built from these prices, so a member gets the anchor's full regime: domestic carbon
    cost, CBAM on imports from less-priced regions, export rebate on exports to them, and no
    CBAM/rebate on flows with the anchor or other members (zero price gap).
    """
    from config import model_settings as ms

    carbon_price_input = {}
    if not drivers.get("carbon_price_override", False) and year is not None:
        carbon_price_input = load_carbon_price_series(regions, year, drivers.get("carbon_price_bound"))

    # If we couldn't load from file or year not provided, use default or driver override
    if not carbon_price_input:
        carbon_price_input = drivers.get("carbon_price", {reg: 0.0 for reg in regions})
    prices = dict(carbon_price_input) if carbon_price_input else {reg: 0.0 for reg in regions}

    coalition = drivers.get("coalition") or ()
    if coalition:
        anchor_price = prices.get(ms.COALITION_ANCHOR, 0.0)
        prices.update({reg: anchor_price for reg in coalition if reg in regions})
    return prices


def _lever_scope(drivers):
    """Per-region lever sets (climate-club price/lever games): (cbam_regions, rebate_regions).

    drivers["cbam_regions"]: importers j that charge a CBAM; drivers["rebate_regions"]:
    exporters i that pay an export rebate. Each is None (absent) = every region, i.e. the
    global cbam_enabled / export_subsidy_enabled switches alone decide (original behaviour).
    Given, a CBAM on i -> j additionally needs j in cbam_regions, a rebate i in rebate_regions.
    """
    def _as_set(value):
        return None if value is None else frozenset(value)
    return _as_set(drivers.get("cbam_regions")), _as_set(drivers.get("rebate_regions"))


def _cbam_applies(cbam_regions, j_r):
    return cbam_regions is None or j_r in cbam_regions


def _rebate_applies(rebate_regions, i_r):
    return rebate_regions is None or i_r in rebate_regions


def compute_cbam_gaps(drivers, regions, year=None):
    """Bilateral CO2-price gaps (EUR/tCO2) for the averaged CBAM bases.

    Returns (cbam_gap, rebate_gap), both {(i, j): float}:
        cbam_gap[i,j]   = max(0, p_j - p_i)                       if cbam_enabled
        rebate_gap[i,j] = max(0, p_i - p_j) * export_subsidy_pct  if export_subsidy_enabled
    each also gated on carbon_tax_enabled, on the per-region lever sets (_lever_scope) and
    zero on the diagonal -- the same gates and prices compute_carbon_policy() uses. The
    charge per tonne is gap * (average emission factor), with the average solved inside the
    model (see cbam_basis_from_drivers).
    """
    prices = _resolve_carbon_prices(drivers, regions, year)
    carbon_tax_enabled = drivers.get("carbon_tax_enabled", True)
    cbam_on = drivers.get("cbam_enabled", True) and carbon_tax_enabled
    rebate_on = drivers.get("export_subsidy_enabled", False) and carbon_tax_enabled
    export_subsidy_pct = drivers.get("export_subsidy_pct", 1.0)
    cbam_regions, rebate_regions = _lever_scope(drivers)

    cbam_gap, rebate_gap = {}, {}
    for i_r in regions:
        for j_r in regions:
            p_i = prices.get(i_r, 0.0)
            p_j = prices.get(j_r, 0.0)
            off_diag = i_r != j_r
            cbam_gap[(i_r, j_r)] = (
                max(0.0, p_j - p_i) if (off_diag and cbam_on and _cbam_applies(cbam_regions, j_r)) else 0.0
            )
            rebate_gap[(i_r, j_r)] = (
                max(0.0, p_i - p_j) * export_subsidy_pct
                if (off_diag and rebate_on and _rebate_applies(rebate_regions, i_r)) else 0.0
            )
    return cbam_gap, rebate_gap


def compute_carbon_policy(drivers, regions, base_levels, year=None, scenario=None):
    """
    Process carbon tax, CBAM, and export subsidy settings from the drivers dict.

    Carbon tax is computed as a per-unit additive cost (EUR/t steel):
        carbon_price_dict[reg] = emission_factor[reg] * carbon_price[reg]

    CBAM is computed as a bilateral additive surcharge (EUR/t steel):
        cbam[i,j] = emission_factor[i] * max(0, carbon_price[j] - carbon_price[i])

    Export subsidy is computed as a bilateral, gap-based rebate on fossil steel exports (EUR/t steel):
        export_subsidy[i,j] = emission_factor[i] * max(0, carbon_price[i] - carbon_price[j]) * export_subsidy_pct

    In both gap terms carbon_price is the per-CO2 price (EUR/tCO2), not the per-tonne-steel
    carbon cost carbon_price_dict -- two regions with the same CO2 price therefore never
    see a CBAM or rebate between them, whatever their emission factors.

    Parameters
    ----------
    drivers : dict
        - "carbon_price"       : {region: EUR/tCO2}  (default 0)
        - "carbon_price_override" : bool  If True, skip the parquet-based carbon-price lookup
                                  entirely (even if year/scenario are given) and use
                                  drivers["carbon_price"] as-is. Default False preserves the
                                  original "parquet first, drivers as fallback" behavior; set
                                  True when the caller needs to control carbon_price per region
                                  for a year that also has real parquet data (e.g. a climate-club
                                  scenario where membership determines who gets a nonzero price).
        - "carbon_price_bound" : str  Which EU ETS price trajectory to load: "LOW"/"MID"/"HIGH"/"MAX"
                                  (default: config.model_settings.CARBON_PRICE_BOUND, i.e. "MID")
        - "coalition"          : list[str]  Regions that adopt EUR's CO2 price (--coalition) and
                                  so its full policy regime; see _resolve_carbon_prices().
        - "emission_factor"    : {region: tCO2/t}  fossil. Takes precedence over A_7; future
                                  runs pass the Steel-IQ intensity of the fossil curve's route
                                  group here (--co2-int-src steel-iq). Default: A_7
                                  Weighted_CO2_intensity for (year, scenario), else
                                  default_emission_factors.
        - "emission_factor_scrap" : {region: tCO2/t}  scrap-EAF, same precedence. Default:
                                  A_7 SCRAP-EAF column, else {} (carbon-exempt).
        - "cbam_enabled"       : bool                  (default True)
        - "cbam_regions" / "rebate_regions" : iterable of regions, optional. Importers that
                                  charge a CBAM / exporters that pay an export rebate (climate-club
                                  price and lever games). Absent = every region (the global
                                  switches alone decide); see _lever_scope().
        - "cbam_basis"         : str  "tech" (default) / "import_mix" / "production_mix".
                                  Not used here -- the returned dicts are always the per-tech
                                  ("tech") basis; the averaged bases are built by the solver
                                  from compute_cbam_gaps(). See cbam_basis_from_drivers().
        - "carbon_tax_enabled" : bool                (default True)
        - "export_subsidy_enabled" : bool         (default False)
        - "export_subsidy_pct" : float               (default 1.0 = 100%; scales the
                                  gap-based amount below, e.g. 0.5 = compensate half
                                  the competitiveness gap)
        - "scenario"          : str                   (scenario name for data filtering)
        - "region_set"        : str  "REMIND" or "ATLAS" (default: config.model_settings.REGION_SET).
                                  Selects which CBAM emission-intensity file/region-code
                                  column to read (see config.model_settings.REGION_SET_FILES/
                                  REGION_SET_COLUMNS) -- passed via the drivers dict rather
                                  than a dedicated parameter so callers don't need to thread
                                  it through the solver's own signature.
    regions : list[str]
    base_levels : dict
    year : int, optional
        Year for which to load emission factors and carbon prices
    scenario : str, optional
        Scenario name for which to load emission factors

    Returns
    -------
    carbon_price_dict : dict  {region: float}  EUR/t steel (additive)
    cbam_dict         : dict  {(i,j): float}   EUR/t steel
    emission_factors  : dict  {region: float}  tCO2/t steel
    export_subsidy_dict : dict  {(i,j): float}  EUR/t steel  bilateral, gap-based rebate
        on region i's exports to region j: ef_i * max(0, carbon_price[i] -
        carbon_price[j]) * export_subsidy_pct (carbon_price in EUR/tCO2). Mirrors cbam_dict with the gap
        reversed, so for any (i,j) at most one of cbam_dict[(i,j)]/export_subsidy_dict[(i,j)]
        is ever nonzero -- a region only draws a rebate on flows to a *less*
        carbon-priced destination (the case CBAM does not already tax), never on flows
        to an equally- or more-priced one (e.g. between two regions sharing the same
        carbon price).
    scrap_carbon_policy : dict  {"carbon_price", "cbam_matrix", "export_subsidy",
        "emission_factors"} -- scrap-EAF's own carbon policy dicts, same shapes as the
        four fossil-basis returns above, computed with the exact same formulas but
        using the region's scrap-EAF emission factor (drivers["emission_factor_scrap"],
        else the A_7 file's "SCRAP-EAF" column) in place of fossil's. The CBAM/
        export-subsidy gap itself (p_j - p_i / p_i - p_j) is the same per-CO2 price gap
        (EUR/tCO2) fossil uses -- "how carbon-priced is this region" is independent of
        which good is being traded; only the emission factor multiplying the gap changes
        per technology. Regions with no SCRAP-EAF data default to 0.0
        (carbon-exempt), not fossil's default_emission_factors -- there's no
        established default scrap-route emission factor to fall back on.
    """
    from config import model_settings as ms
    import pandas as pd

    region_set = drivers.get("region_set") or ms.REGION_SET
    cbam_region_col = ms.region_set_column("CBAM", region_set)

    # Emission factors: explicit drivers win (future runs pass the Steel-IQ intensities
    # matching their supply curves here -- see src/projection.py
    # load_steel_iq_emission_factors / --co2-int-src). Only what the drivers don't supply
    # is read from the REMIND-share-weighted A_7 file (--co2-int-src remind, older callers),
    # and only when year and scenario are given.
    emission_factors = dict(drivers.get("emission_factor") or {})
    emission_factors_scrap = dict(drivers.get("emission_factor_scrap") or {})
    need_a7 = not emission_factors or not emission_factors_scrap
    if need_a7 and year is not None and scenario is not None:
        a7_file = ms.region_set_file("CBAM", region_set)
        a7_fossil, a7_scrap = {}, {}
        try:
            cbam_df = pd.read_parquet(ms.model_input_path(a7_file))
            # Filter by region, Year, and Scenario
            filtered = cbam_df[(cbam_df[cbam_region_col].isin(regions)) &
                              (cbam_df["Year"] == year) &
                              (cbam_df["Scenario"] == scenario)]
            for _, row in filtered.iterrows():
                region = row[cbam_region_col]
                a7_fossil[region] = float(row["Weighted_CO2_intensity"])
                if "SCRAP-EAF" in filtered.columns:
                    a7_scrap[region] = float(row["SCRAP-EAF"])
        except Exception as e:
            print(f"  [WARN] Could not read emission factors from {a7_file} "
                  f"(year={year}, scenario={scenario}): {e} -- falling back to defaults.")
        if not emission_factors:
            emission_factors = a7_fossil
        if not emission_factors_scrap:
            emission_factors_scrap = a7_scrap

    # Nothing from drivers or A_7: fossil falls back to the hard-coded defaults. Scrap has
    # no established default emission factor -- it stays empty, i.e. carbon-exempt via
    # .get(reg, 0.0) below.
    if not emission_factors:
        emission_factors = default_emission_factors

    cbam_enabled = drivers.get("cbam_enabled", True)
    carbon_tax_enabled = drivers.get("carbon_tax_enabled", True)
    export_subsidy_enabled = drivers.get("export_subsidy_enabled", False)
    export_subsidy_pct = drivers.get("export_subsidy_pct", 1.0)
    cbam_regions, rebate_regions = _lever_scope(drivers)

    # Per-CO2 carbon price (EUR/tCO2) -- the basis for every CBAM/export-subsidy gap below.
    # The gaps must compare these prices, not the per-tonne-steel costs in
    # carbon_price_dict: comparing ef*price would scale CBAM by the importer's own emission
    # factor and create a CBAM/rebate between regions sharing the same CO2 price.
    effective_carbon_input = _resolve_carbon_prices(drivers, regions, year)

    # --- Carbon Tax: additive per-unit cost (EUR/t steel) ---
    # Carbon prices are applied when carbon_tax_enabled is True (regardless of CBAM)
    carbon_price_dict = {}
    if carbon_tax_enabled:
        for reg in regions:
            ef = emission_factors.get(reg, 1.5)
            cp = effective_carbon_input.get(reg, 0.0)
            carbon_price_dict[reg] = ef * cp  # EUR/t steel (direct additive cost)
    else:
        # Carbon tax disabled: no domestic carbon tax
        carbon_price_dict = {reg: 0.0 for reg in regions}

    # --- CBAM: bilateral border adjustment ---
    # CBAM is only applied when both cbam_enabled is True AND carbon_tax_enabled is True
    # (CBAM requires carbon pricing to be meaningful)
    cbam_dict = {}
    for i_r in regions:
        for j_r in regions:
            if i_r != j_r and cbam_enabled and carbon_tax_enabled and _cbam_applies(cbam_regions, j_r):
                ef_i = emission_factors.get(i_r, 1.5)
                p_j = effective_carbon_input.get(j_r, 0.0)  # EUR/tCO2
                p_i = effective_carbon_input.get(i_r, 0.0)
                cbam_dict[(i_r, j_r)] = ef_i * max(0.0, p_j - p_i)
            else:
                cbam_dict[(i_r, j_r)] = 0.0

    # --- Export Subsidy: bilateral, gap-based rebate for fossil steel exports ---
    # Mirrors the CBAM loop above with the gap reversed: a region only gets a rebate
    # on exports to a LESS carbon-priced destination -- the competitiveness gap CBAM
    # doesn't already neutralize on that flow. Only applied when export_subsidy_enabled
    # AND carbon_tax_enabled (a rebate is meaningless without a carbon price to begin
    # with, same gate CBAM uses). For any (i,j), at most one of cbam_dict[(i,j)] /
    # export_subsidy_dict[(i,j)] is nonzero: cbam needs cp_j > cp_i, this needs
    # cp_i > cp_j, so they never both fire on the same directional flow.
    export_subsidy_dict = {}
    for i_r in regions:
        for j_r in regions:
            if i_r != j_r and export_subsidy_enabled and carbon_tax_enabled and _rebate_applies(rebate_regions, i_r):
                ef_i = emission_factors.get(i_r, 1.5)
                p_i = effective_carbon_input.get(i_r, 0.0)  # EUR/tCO2
                p_j = effective_carbon_input.get(j_r, 0.0)
                export_subsidy_dict[(i_r, j_r)] = ef_i * max(0.0, p_i - p_j) * export_subsidy_pct
            else:
                export_subsidy_dict[(i_r, j_r)] = 0.0

    # --- Scrap-EAF's own carbon tax/CBAM/export-subsidy, same formulas as fossil's
    # above but using the region's SCRAP-EAF emission factor instead of
    # Weighted_CO2_intensity. The gap term (p_j - p_i / p_i - p_j) is the same per-CO2
    # price gap fossil uses -- see the scrap_carbon_policy docstring entry.
    carbon_price_dict_scrap = {}
    if carbon_tax_enabled:
        for reg in regions:
            ef_scrap = emission_factors_scrap.get(reg, 0.0)
            cp = effective_carbon_input.get(reg, 0.0)
            carbon_price_dict_scrap[reg] = ef_scrap * cp
    else:
        carbon_price_dict_scrap = {reg: 0.0 for reg in regions}

    cbam_dict_scrap = {}
    export_subsidy_dict_scrap = {}
    for i_r in regions:
        for j_r in regions:
            if i_r != j_r and cbam_enabled and carbon_tax_enabled and _cbam_applies(cbam_regions, j_r):
                ef_i_scrap = emission_factors_scrap.get(i_r, 0.0)
                p_j = effective_carbon_input.get(j_r, 0.0)  # EUR/tCO2
                p_i = effective_carbon_input.get(i_r, 0.0)
                cbam_dict_scrap[(i_r, j_r)] = ef_i_scrap * max(0.0, p_j - p_i)
            else:
                cbam_dict_scrap[(i_r, j_r)] = 0.0
            if i_r != j_r and export_subsidy_enabled and carbon_tax_enabled and _rebate_applies(rebate_regions, i_r):
                ef_i_scrap = emission_factors_scrap.get(i_r, 0.0)
                p_i = effective_carbon_input.get(i_r, 0.0)  # EUR/tCO2
                p_j = effective_carbon_input.get(j_r, 0.0)
                export_subsidy_dict_scrap[(i_r, j_r)] = ef_i_scrap * max(0.0, p_i - p_j) * export_subsidy_pct
            else:
                export_subsidy_dict_scrap[(i_r, j_r)] = 0.0

    scrap_carbon_policy = {
        "carbon_price": carbon_price_dict_scrap,
        "cbam_matrix": cbam_dict_scrap,
        "export_subsidy": export_subsidy_dict_scrap,
        "emission_factors": emission_factors_scrap,
    }

    return carbon_price_dict, cbam_dict, emission_factors, export_subsidy_dict, scrap_carbon_policy
