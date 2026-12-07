"""Builds solve_trade_model() `drivers` dicts from a ClubState.

This is distinct from the existing src/policy.py (a different file at a different
path, despite the similar name -- see docs/climate_club_guide.md): src/policy.py
computes cost-shifter dicts (carbon_price/cbam/export_subsidy) *from* a drivers
dict inside the solver. This module runs the other direction, turning a
climate-club membership state *into* the drivers dict that feeds the solver.
"""

from __future__ import annotations

from club.club_state import ClubState, PolicyState
from policy import load_carbon_price_series


def build_base_drivers(*, scenario, exog_qdc, supply_curves_by_tech,
                        green_grey_nest: str = "ces", alpha_green_mode: str = "historic",
                        emission_factor: dict | None = None, emission_factor_scrap: dict | None = None,
                        grey_supply_source: str | None = None, co2_int_source: str | None = None,
                        region_set: str | None = None, cbam_basis: str | None = None,
                        cbam_import_weight: float = 0.0, cbam_rebate_import_weight: float | None = None,
                        cbam_blend_basis: str | None = None) -> dict:
    """Driver fields that stay constant across every club-state solve within one game.

    Built once per run (in run_climate_club.py's setup phase) and passed as
    `base_drivers` to build_club_drivers() for every solve in the game -- only the
    policy-relevant fields (carbon_price, lever flags) vary by club state.

    emission_factor / emission_factor_scrap: Steel-IQ CO2 intensities matching the fossil /
    scrap curves in supply_curves_by_tech (None under --co2-int-src remind -> A_7).
    grey_supply_source / co2_int_source / region_set: recorded for the solve cache key
    (club_cache.supply_tag); not read by the solver.
    cbam_basis: emission intensity the CBAM/rebate are charged on (--cbam-basis; default
    config.model_settings.CBAM_BASIS_DEFAULT). Read by the solver and part of the cache key.
    cbam_import_weight / cbam_rebate_import_weight / cbam_blend_basis: the "tech"-basis blend
    of per-tech and average CBAM (--cbam-import-weight etc., see run_future_scenarios.py);
    rebate weight None = the CBAM's. Read by the solver and part of the cache key.
    """
    from config import model_settings as ms

    drivers = {
        "cbam_basis": cbam_basis or ms.CBAM_BASIS_DEFAULT,
        "cbam_import_weight": float(cbam_import_weight or 0.0),
        "cbam_rebate_import_weight": cbam_rebate_import_weight,
        "cbam_blend_basis": cbam_blend_basis or ms.CBAM_BLEND_BASIS_DEFAULT,
        "scenario": scenario,
        "exog_qdc": exog_qdc,
        "supply_curves_by_tech": supply_curves_by_tech,
        "green_grey_nest": green_grey_nest,
        "alpha_green_mode": alpha_green_mode,
        "grey_supply_source": grey_supply_source,
        "co2_int_source": co2_int_source,
        "region_set": region_set,
    }
    if emission_factor:
        drivers["emission_factor"] = emission_factor
    if emission_factor_scrap:
        drivers["emission_factor_scrap"] = emission_factor_scrap
    return drivers


def fetch_eur_carbon_price(year: int, regions: list[str], bound: str | None = None) -> float:
    """EUR's own carbon price (EUR/tCO2) for the target year.

    This is the same series compute_carbon_policy() would use absent an override --
    i.e. it's what "joining the club" concretely means for a member region: adopting
    this price.
    """
    prices = load_carbon_price_series(regions, year, bound)
    return float(prices.get("EUR", 0.0))


def build_club_drivers(club_state: ClubState, *, base_drivers: dict, eur_carbon_price: float,
                        carbon_price_bound: str, regions: list[str]) -> dict:
    """Turn a ClubState into the full `drivers` dict solve_trade_model() needs.

    Parameters
        club_state: which candidate regions are in, and which optional levers apply.
        base_drivers: output of build_base_drivers() -- demand/supply-curve/nest
            fields that don't vary by club state.
        eur_carbon_price: EUR's own carbon price for the target year, from
            fetch_eur_carbon_price() -- the price member regions adopt.
        carbon_price_bound: EU ETS trajectory bound ("LOW"/"MID"/"HIGH"/"MAX"),
            threaded through explicitly since src/policy.py reads it straight from
            drivers (src/policy.py:98) rather than needing a code change there.
        regions: full model region list (including EUR).

    Returns
        dict: ready to pass as `drivers` to solve_trade_model().
    """
    drivers = dict(base_drivers)
    drivers["carbon_price_override"] = True
    drivers["carbon_price_bound"] = carbon_price_bound
    drivers["carbon_price"] = {
        reg: (eur_carbon_price if (reg == "EUR" or reg in club_state.members) else 0.0)
        for reg in regions
    }
    # Carbon pricing must be "on" for carbon_price to have any effect at all
    # (src/policy.py: carbon_tax_enabled gates the whole carbon_price_dict computation).
    # It is not itself a club "lever" -- it's the prerequisite that makes club
    # membership meaningful, so it's always True here rather than being part of
    # ClubState.
    drivers["carbon_tax_enabled"] = True
    drivers["cbam_enabled"] = club_state.cbam_enabled
    drivers["export_subsidy_enabled"] = club_state.export_subsidy_enabled
    # The club's export rebate, when that lever is on, always refunds the full (100%)
    # carbon-cost gap -- deliberately not configurable, so the lever tag in the cache
    # key ("subsidy") fully identifies the policy.
    drivers["export_subsidy_pct"] = 1.0
    return with_hbi_club_tariff(drivers, {"EUR", *club_state.members})


def with_hbi_club_tariff(drivers: dict, members) -> dict:
    """With a club HBI tariff (--hbi-club-tariff), give the HBI market this state's club
    (EUR included): members then pay the tariff on HBI from non-members (core_equation)."""
    hbi = drivers.get("hbi_market")
    if hbi is not None and hbi.get("club_tariff"):
        drivers["hbi_market"] = {**hbi, "club_members": sorted(members)}
    return drivers


def build_policy_drivers(state: PolicyState, *, base_drivers: dict, carbon_price_bound: str,
                         regions: list[str]) -> dict:
    """`drivers` for a PolicyState (--game price / levers): every member at its own price,
    charging a CBAM / paying a rebate only if its own policy has that lever.

    A uniform state (every member at the anchor's policy) gets exactly the membership
    game's drivers (build_club_drivers) -- the same scenario, so the same solve. Otherwise
    the lever switches are on globally and drivers["cbam_regions"] / ["rebate_regions"]
    (src/policy.py _lever_scope) restrict them to the regions that apply them. Regions
    out of the club have price 0 and neither lever, so they never charge or pay either.
    """
    if state.is_uniform():
        return build_club_drivers(
            state.to_club_state(), base_drivers=base_drivers, eur_carbon_price=state.anchor.price,
            carbon_price_bound=carbon_price_bound, regions=regions,
        )
    own = {"EUR": state.anchor, **dict(state.policies)}
    drivers = dict(base_drivers)
    drivers["carbon_price_override"] = True
    drivers["carbon_price_bound"] = carbon_price_bound
    drivers["carbon_price"] = {reg: (own[reg].price if reg in own else 0.0) for reg in regions}
    drivers["carbon_tax_enabled"] = True
    drivers["cbam_enabled"] = True
    drivers["export_subsidy_enabled"] = True
    drivers["export_subsidy_pct"] = 1.0
    drivers["cbam_regions"] = sorted(r for r, p in own.items() if p.cbam)
    drivers["rebate_regions"] = sorted(r for r, p in own.items() if p.rebate)
    return with_hbi_club_tariff(drivers, own)
