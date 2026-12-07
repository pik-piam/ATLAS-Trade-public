"""Regional payoff computation for climate-club decisions.

Turns a solve_trade_model() result into per-region payoff *indicators* -- the
quantities club_decision.evaluate_decision() compares when deciding whether to join
or leave the club. See docs/climate_club_guide.md for the terminology note (payoff,
not payout) and the modeling assumptions behind the formulas below.
"""

from __future__ import annotations

import math

import pandas as pd

from supply_curves import curve_class_for

# Decision-relevant indicators compute_regional_payoffs() returns per region, selectable
# via run_climate_club.py --payoff-indicators. "total" is the original (v1) payoff.
PAYOFF_INDICATORS = ("total", "sales_revenue", "producer_surplus", "production", "consumer_surplus", "welfare",
                     "ps_plus_carbon_revenue", "production_incl_hbi")


def _flow_charges(flows: pd.DataFrame, charge: dict) -> pd.Series:
    """Per-row charge[(i, j)] * quantity_e for a bilateral-flow frame."""
    if flows.empty or not charge:
        return pd.Series(0.0, index=flows.index)
    rates = [float(charge.get((i, j), 0.0)) for i, j in zip(flows["i"], flows["j"])]
    return flows["quantity_e"] * pd.Series(rates, index=flows.index)


def _total_cost(curve_spec: dict, production_t: float) -> float:
    """Area under one tech/region supply curve (excl. carbon price) up to production_t
    tonnes, in price units (e.g. EUR) -- curves are in price/t vs. Mt, hence the 1e6s."""
    curve = curve_class_for(curve_spec["type"])(**curve_spec["params"])
    return curve.integral(production_t / 1e6) * 1e6


# Fallback emission factors (tCO2/t) for a region missing from the given dict -- the same
# defaults core_equation.py's co2_emissions report uses. RES is always 0.
_EF_FALLBACK = {"fossil": 1.5, "scrap": 0.0}


def compute_regional_payoffs(solve_result: dict, regions: list[str],
                             supply_curves_by_tech: dict | None = None,
                             emission_factor: dict | None = None,
                             emission_factor_scrap: dict | None = None,
                             hbi_market: dict | None = None) -> dict[str, dict[str, float]]:
    """Compute each region's payoff indicators (and their components) from a
    solve_trade_model() result.

    Indicators (see PAYOFF_INDICATORS):

        total[r]            = gross_revenue[r] + cbam_revenue[r] - subsidy_outlay[r]
                            = sales_revenue[r] + policy_revenue[r]
        sales_revenue[r]    = gross_revenue[r] - domestic_tax_component[r]
                            = sum_e (psc_e[e,r] - cp_e[e,r]) * qsc_e[e,r]
        producer_surplus[r] = sales_revenue[r] - sum_e integral_0^qsc_e[e,r] MC_e,r(s) ds
        production[r]       = sum_e qsc_e[e,r]   (tonnes; all techs, domestic use + exports)
        production_incl_hbi[r] = production[r] + hbi_exports[r]   (tonnes of steel produced
                              plus tonnes of HBI exported to other regions; HBI used for the
                              region's own steel is already in its steel tonnes and is not
                              counted again; = production without --hbi-market)

        consumer_surplus[r] = -consumer_spending[r]
        welfare[r]          = consumer_surplus[r] + producer_surplus[r] + policy_revenue[r]
        ps_plus_carbon_revenue[r] = producer_surplus[r] + policy_revenue[r]
                                  (carbon tax + CBAM - rebates)

    "ps_plus_carbon_revenue" is welfare without the consumer side: a region joins if its
    producers' surplus plus the government's carbon revenue when IN beats the same when
    OUT -- where, outside the club, it has no own carbon policy (no tax, CBAM or rebate),
    so its OUT value is its producer surplus alone.

    "production" is a quantity rather than a value objective -- a region that wants to
    produce as much steel as possible (industrial-policy / employment motive), whatever
    the price. It is in tonnes, not EUR, so combine it with the value indicators under
    --payoff-normalization relative if a logit temperature should treat them alike.

    "consumer_surplus" and "welfare" are only meaningful as *differences*. Demand is fixed
    in tonnes (drivers["exog_qdc"]), so there is no demand curve and the consumer-surplus
    level is undefined -- but consumers buy the same tonnes in every state, so the change
    in their surplus is exactly minus the change in what they pay:
    dCS[r] = -d consumer_spending[r]. consumer_spending is the solver's
    money_flows["spending"]: domestic sales at the producer price pd_e plus every import
    at its delivered price p_prod*(1+tc) + CBAM - rebate (see core_equation's
    _price_reporting). welfare adds producer surplus and the government's policy revenue
    (carbon tax + CBAM - rebates); CBAM paid by consumers and collected by the government
    nets out. The trade wedge tc (freight + tariff) is treated as a cost -- tariff revenue
    is not counted as government income. Both levels are arbitrary-baseline numbers, so
    --payoff-normalization relative divides by a meaningless |out| for them; prefer
    absolute (or the deterministic rule) when deciding on these.

    with the components:

    gross_revenue[r] = sum over technology e of qsc_e[e,r] * psc_e[e,r]
        -- includes the domestic carbon tax as an add-on to price (the supply
        equation defines psc_e as marginal_cost + carbon_price_tech), i.e. "total"
        implicitly assumes the region's own government retains/recycles that tax
        revenue domestically -- the standard "revenue-neutral" assumption.
        With --hbi-market: + HBI exports x HBI price - imported HBI at its delivered price
        (see hbi_market below), so total and sales_revenue are the value the region adds.
    domestic_tax_component[r] = sum over carbon-priced techs of cp_e[r] * qsc_e[e,r],
        cp_e being the per-tonne-steel carbon cost (EUR/t steel, carbon_policy's
        carbon_price / carbon_price_scrap). sales_revenue strips it out: the net
        producer price times quantity -- revenue from steel sales alone.
    cbam_revenue[r] = sum over carbon-priced techs and origins i != r of that tech's
        cbam_matrix[(i,r)] * q_ij_e[tech,i,r] -- CBAM is a border charge collected by
        the importer, and only ever applies to techs with a nonzero per-tech CBAM:
        fossil (always) and scrap (when it's an active technology this solve, using
        its own SCRAP-EAF-basis cbam_matrix_scrap). RES's per-tech CBAM is fixed at 0
        in the solver (see core_equation.py's cbam_param_tech construction), so it's
        excluded from this loop rather than needlessly summing zeros.
    subsidy_outlay[r] = sum over the same carbon-priced techs and destinations j != r
        of that tech's export_subsidy[(r,j)] * q_ij_e[tech,r,j] -- a government outlay
        reducing r's net payoff, not a producer cost (same tech scope as cbam_revenue;
        see export_subsidy_tech). export_subsidy is bilateral and gap-based (mirrors
        cbam_matrix with the gap reversed): r only draws a rebate on exports to a
        *less* carbon-priced destination j, never to an equally- or more-priced one --
        so for any (r,j,tech), cbam_revenue and subsidy_outlay never both draw from
        the same flow.
        When carbon_policy carries "cbam_tech"/"export_subsidy_tech" (what the solve
        actually charged, {(e, i, j): EUR/t}), both are computed from those over every
        traded tech instead -- under an averaged CBAM basis (drivers["cbam_basis"]) RES
        pays CBAM and draws the rebate like the other techs.
    policy_revenue[r] = domestic_tax_component[r] + cbam_revenue[r] - subsidy_outlay[r]
        -- the government's net take from the policy bundle (diagnostic only).
    production_cost[r] = sum_e integral of the tech's supply (marginal-cost) curve from
        0 to qsc_e[e,r], excluding the carbon price (SupplyCurve.integral). The supply
        curves are not part of solve_result, so this (and producer_surplus, welfare) needs
        `supply_curves_by_tech`; without it they are NaN.
    consumer_spending[r] = money_flows["spending"] for r (EUR) -- NaN when the solve
        result has no money_flows (solves cached before it was part of the slim payload).
    co2_emissions[r] = sum over fossil/scrap of qsc_e[e,r] * EF_e[r] / 1e6 (MtCO2), RES 0 --
        the solver's own co2_emissions formula, from the drivers' emission factors
        (`emission_factor`, `emission_factor_scrap`). A diagnostic, not a decision
        indicator. NaN without `emission_factor` (e.g. --co2-int-src remind, where the
        solver falls back to A_7 intensities this function doesn't load).

    Parameters
        solve_result: return value of solve_trade_model() (or a slim cached subset
            containing at least "qsc_e", "psc_e", "q_ij_e", "carbon_policy", and
            "money_flows" for consumer_surplus/welfare).
        regions: region codes to compute indicators for (any subset of the model's
            regions works).
        supply_curves_by_tech: the solve's drivers["supply_curves_by_tech"], i.e.
            {tech: {region: {"type", "params"}}}. Only needed for producer_surplus.
        emission_factor / emission_factor_scrap: the solve's drivers["emission_factor"] /
            ["emission_factor_scrap"], {region: tCO2/t}. Only needed for co2_emissions.
        hbi_market: the solve's drivers["hbi_market"] (--hbi-market), with solve_result["hbi"].
            Green steel is then made from HBI, in two stages:
              EAF stage: price = c_EAF + kappa * average HBI price paid, so zero surplus;
              HBI stage: surplus = HBI price * HBI produced (own use + exports)
                                   - area under the region's HBI curve.
            Accounted as: gross_revenue (and so total/sales_revenue) gains HBI export sales at
            the HBI producer price (hbi_export_revenue) and loses imported HBI at its
            delivered price (freight, tariff, surcharge; hbi_import_spending). Green steel's
            sales include the value of the HBI in it, so without that deduction imported HBI
            would count twice across regions (exporter's HBI sales + importer's steel sales):
            total/sales_revenue are the value the region adds itself. RES's production cost
            is c_EAF * q_RES + the area under the own HBI curve up to HBI produced, instead of
            the area under the RES curve. producer_surplus is unchanged by where the imported
            HBI is deducted. With no HBI trade this equals the RES-curve result (TRACE: green
            curve = HBI curve + c_EAF). Freight, tariff and surcharge on imported HBI are
            costs, like the steel trade wedge.

    Returns
        dict {region: {"payoff" (== "total"), "total", "sales_revenue",
                        "producer_surplus", "production", "gross_revenue", "domestic_tax_component",
                        "cbam_revenue", "subsidy_outlay", "policy_revenue",
                        "production_cost", "consumer_surplus", "welfare", "consumer_spending",
                        "co2_emissions"}}
    """

    qsc_e = solve_result.get("qsc_e", pd.DataFrame())
    psc_e = solve_result.get("psc_e", pd.DataFrame())
    q_ij_e = solve_result.get("q_ij_e", pd.DataFrame())
    carbon_policy = solve_result.get("carbon_policy", {}) or {}
    carbon_price_dict = carbon_policy.get("carbon_price", {}) or {}
    # Carbon-priced techs and their (carbon_price, cbam_matrix, export_subsidy) dicts.
    # RES is excluded -- its per-tech carbon price/CBAM/export-subsidy are fixed at 0
    # in the solver, so it would only ever contribute zeros here. Scrap's dicts are
    # only present in solve_result["carbon_policy"] for solves using the extended
    # core_equation.py (harmless .get(..., {}) fallback otherwise).
    tech_carbon_policies = {
        "fossil": (
            carbon_price_dict,
            carbon_policy.get("cbam_matrix", {}) or {},
            carbon_policy.get("export_subsidy", {}) or {},
        ),
        "scrap": (
            carbon_policy.get("carbon_price_scrap", {}) or {},
            carbon_policy.get("cbam_matrix_scrap", {}) or {},
            carbon_policy.get("export_subsidy_scrap", {}) or {},
        ),
    }
    active_carbon_techs = [t for t in tech_carbon_policies if q_ij_e.empty or t in set(q_ij_e.get("e", []))]

    # gross_revenue: merge qsc_e and psc_e on (e, region), sum production * price over tech.
    gross_revenue = {r: 0.0 for r in regions}
    if not qsc_e.empty and not psc_e.empty:
        merged = qsc_e.merge(psc_e, on=["e", "region"], how="inner")
        merged["revenue"] = merged["production_e"] * merged["price_supply_e"]
        rev_by_region = merged.groupby("region")["revenue"].sum()
        for r in regions:
            gross_revenue[r] = float(rev_by_region.get(r, 0.0))

    # Per-tech production per region, for domestic_tax_component (carbon tax only
    # applies to carbon-priced techs -- RES's carbon_price_tech is fixed at 0).
    domestic_tax_component = {r: 0.0 for r in regions}
    if not qsc_e.empty:
        for tech in active_carbon_techs:
            tech_carbon_price, _, _ = tech_carbon_policies[tech]
            tech_rows = qsc_e[qsc_e["e"] == tech]
            tech_qsc_by_region = tech_rows.groupby("region")["production_e"].sum()
            for r in regions:
                domestic_tax_component[r] += float(tech_carbon_price.get(r, 0.0)) * float(tech_qsc_by_region.get(r, 0.0))

    # cbam_revenue / subsidy_outlay: carbon-priced-tech bilateral flows, weighted by
    # each tech's own region-pair CBAM charge (imports into r) or export subsidy
    # (exports from r).
    # Solves since the averaged CBAM bases also report what was actually charged per tech
    # (carbon_policy["cbam_tech"] / ["export_subsidy_tech"], {(e, i, j): EUR/t}); under an
    # averaged basis RES pays/draws too, so every traded tech counts. Older cached
    # results fall back to the per-tech dicts above.
    charged = None
    if "cbam_tech" in carbon_policy and not q_ij_e.empty:
        charged = {}
        for tech in sorted(set(q_ij_e["e"])):
            charged[tech] = (
                {(i, j): v for (e, i, j), v in (carbon_policy.get("cbam_tech") or {}).items() if e == tech},
                {(i, j): v for (e, i, j), v in (carbon_policy.get("export_subsidy_tech") or {}).items() if e == tech},
            )
    cbam_revenue = {r: 0.0 for r in regions}
    subsidy_outlay = {r: 0.0 for r in regions}
    if not q_ij_e.empty:
        for tech in (charged if charged is not None else active_carbon_techs):
            if charged is not None:
                tech_cbam_matrix, tech_export_subsidy = charged[tech]
            else:
                _, tech_cbam_matrix, tech_export_subsidy = tech_carbon_policies[tech]
            tech_flows = q_ij_e[(q_ij_e["e"] == tech) & (q_ij_e["i"] != q_ij_e["j"])]
            cbam_by_importer = _flow_charges(tech_flows, tech_cbam_matrix).groupby(tech_flows["j"]).sum()
            subsidy_by_exporter = _flow_charges(tech_flows, tech_export_subsidy).groupby(tech_flows["i"]).sum()
            for r in regions:
                cbam_revenue[r] += float(cbam_by_importer.get(r, 0.0))
                subsidy_outlay[r] += float(subsidy_by_exporter.get(r, 0.0))

    # HBI market: HBI export sales, imported-HBI spending and HBI output per region (see the
    # hbi_market parameter above).
    hbi_table = solve_result.get("hbi")
    hbi_on = hbi_market is not None
    if hbi_on and (hbi_table is None or len(hbi_table) == 0):
        raise ValueError("hbi_market is given but the solve result has no 'hbi' table (not an --hbi-market solve?).")
    hbi_export_revenue = {r: 0.0 for r in regions}
    hbi_import_spending = {r: 0.0 for r in regions}
    hbi_production = {r: 0.0 for r in regions}
    hbi_exports = {r: 0.0 for r in regions}
    if hbi_on:
        h = hbi_table.set_index("region")
        for r in regions:
            if r not in h.index:
                continue
            hbi_exports[r] = float(h.at[r, "hbi_exports"])
            hbi_export_revenue[r] = hbi_exports[r] * float(h.at[r, "hbi_price"])
            imports = float(h.at[r, "hbi_imports"])
            if imports > 0:
                hbi_import_spending[r] = imports * float(h.at[r, "hbi_import_price"])
            hbi_production[r] = float(h.at[r, "hbi_production"])
            # Value added: + HBI exports, - imported HBI embedded in the green steel sold.
            gross_revenue[r] += hbi_export_revenue[r] - hbi_import_spending[r]

    # production_cost: area under each tech's marginal-cost curve up to its output.
    production_cost = {r: (0.0 if supply_curves_by_tech else math.nan) for r in regions}
    if supply_curves_by_tech and not qsc_e.empty:
        region_set = set(regions)
        for _, row in qsc_e.iterrows():
            r, tech = row["region"], row["e"]
            if r not in region_set:
                continue
            if hbi_on and tech == "RES":
                hbi_curve = (hbi_market.get("supply_curves") or {}).get(r)
                c_eaf = (hbi_market.get("conversion_cost") or {}).get(r)
                if hbi_curve is None or c_eaf is None:
                    production_cost[r] = math.nan
                    continue
                # Imported HBI is deducted from gross_revenue above, not here.
                production_cost[r] += float(c_eaf) * float(row["production_e"]) + _total_cost(
                    hbi_curve, hbi_production[r]
                )
                continue
            curve_spec = (supply_curves_by_tech.get(tech) or {}).get(r)
            if curve_spec is None:
                production_cost[r] = math.nan
                continue
            production_cost[r] += _total_cost(curve_spec, float(row["production_e"]))

    production = {r: 0.0 for r in regions}
    if not qsc_e.empty:
        prod_by_region = qsc_e.groupby("region")["production_e"].sum()
        for r in regions:
            production[r] = float(prod_by_region.get(r, 0.0))

    consumer_spending = {r: math.nan for r in regions}
    money_flows = solve_result.get("money_flows")
    if money_flows is not None and not money_flows.empty:
        spending_by_region = money_flows.set_index("region")["spending"]
        for r in regions:
            if r in spending_by_region.index:
                consumer_spending[r] = float(spending_by_region[r])

    co2_emissions = {r: (0.0 if emission_factor else math.nan) for r in regions}
    if emission_factor and not qsc_e.empty:
        ef_by_tech = {"fossil": emission_factor, "scrap": emission_factor_scrap or {}}
        region_set = set(regions)
        for tech, ef_dict in ef_by_tech.items():
            rows = qsc_e[(qsc_e["e"] == tech) & qsc_e["region"].isin(region_set)]
            for r, q in rows.groupby("region")["production_e"].sum().items():
                co2_emissions[r] += float(q) * float(ef_dict.get(r, _EF_FALLBACK[tech])) / 1e6

    payoffs = {}
    for r in regions:
        total = gross_revenue[r] + cbam_revenue[r] - subsidy_outlay[r]
        sales_revenue = gross_revenue[r] - domestic_tax_component[r]
        producer_surplus = sales_revenue - production_cost[r]
        policy_revenue = domestic_tax_component[r] + cbam_revenue[r] - subsidy_outlay[r]
        consumer_surplus = -consumer_spending[r]
        payoffs[r] = {
            "payoff": total,
            "total": total,
            "sales_revenue": sales_revenue,
            "producer_surplus": producer_surplus,
            "production": production[r],
            # Steel + HBI sold abroad; own-use HBI is inside the steel tonnes (no double count).
            "production_incl_hbi": production[r] + hbi_exports[r],
            "consumer_surplus": consumer_surplus,
            "welfare": consumer_surplus + producer_surplus + policy_revenue,
            "ps_plus_carbon_revenue": producer_surplus + policy_revenue,
            "gross_revenue": gross_revenue[r],
            "domestic_tax_component": domestic_tax_component[r],
            "cbam_revenue": cbam_revenue[r],
            "subsidy_outlay": subsidy_outlay[r],
            "policy_revenue": policy_revenue,
            "production_cost": production_cost[r],
            "consumer_spending": consumer_spending[r],
            "co2_emissions": co2_emissions[r],
            # HBI market (0 without --hbi-market): HBI exports at the producer price (added to
            # gross_revenue), imported HBI at its delivered price (deducted from gross_revenue),
            # and HBI output and exports in tonnes (not in "production", which stays steel tonnes).
            "hbi_export_revenue": hbi_export_revenue[r],
            "hbi_import_spending": hbi_import_spending[r],
            "hbi_production": hbi_production[r],
            "hbi_exports": hbi_exports[r],
        }
    return payoffs
