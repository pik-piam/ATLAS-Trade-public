"""Unified model solver for CET and no-CET variants."""

from __future__ import annotations

import math
from typing import Literal

from policy import compute_carbon_policy

ModelVariant = Literal["cet", "no_cet"]


def solve_trade_model(year, regions, params, drivers, elasticities, variant: ModelVariant = "cet"):
    """Solve the trade model for the selected variant."""
    if variant == "cet":
        return _solve_trade_model_cet(year, regions, params, drivers, elasticities)
    if variant == "no_cet":
        return _solve_trade_model_no_cet(year, regions, params, drivers, elasticities)
    raise ValueError(f"Unsupported variant '{variant}'. Use 'cet' or 'no_cet'.")


def _solve_trade_model_no_cet(year, regions, params, drivers, elasticities):
    from gamspy import Container, Set, Alias, Parameter, Variable, Equation, Model, Sum
    from gamspy.math import exp as gexp

    df_alpha, df_theta_ces, base_levels = params
    eps = 1e-8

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
    tc = Parameter(m, "tc", domain=[i, j], records=[[k[0], k[1], v] for k, v in base_levels["tc0"].items()])

    qdc0 = Parameter(m, "qdc0", domain=[j], records=[[k, v] for k, v in base_levels["QDC0"].items()])
    pdc0 = Parameter(m, "pdc0", domain=[j], records=[[k, v] for k, v in base_levels["PDC0"].items()])

    _eps_s_val = elasticities["eta_s"]
    A_sup = Parameter(
        m,
        "A_sup",
        domain=[i],
        records=[[reg, base_levels["QSC0"][reg] / (base_levels["PD0"][reg] ** _eps_s_val)] for reg in regions],
    )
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

    if "carbon_price" in drivers:
        effective_cost_scale, policy_details, cbam_dict = compute_carbon_policy(drivers, regions, base_levels)
    else:
        effective_cost_scale = drivers.get("cost_scale", {reg: 1.0 for reg in regions})
        policy_details = {
            reg: {
                "abatement_rate": 0.0,
                "effective_ef": 0.0,
                "abatement_cost": 0.0,
                "carbon_burden": 0.0,
                "total_burden": 0.0,
            }
            for reg in regions
        }
        cbam_dict = {(i_r, j_r): 0.0 for i_r in regions for j_r in regions}

    cbam_param = Parameter(m, "cbam", domain=[i, j], records=[[k[0], k[1], v] for k, v in cbam_dict.items()])
    scale_dem = Parameter(
        m,
        "scale_dem",
        domain=[j],
        records=[[k, v] for k, v in drivers.get("demand_scale", {reg: 1.0 for reg in regions}).items()],
    )
    scale_cost = Parameter(m, "scale_cost", domain=[i], records=[[k, v] for k, v in effective_cost_scale.items()])

    pd = Variable(m, "pd", domain=[i], type="positive")
    psc = Variable(m, "psc", domain=[i], type="positive")
    pm = Variable(m, "pm", domain=[j], type="positive")
    pdc = Variable(m, "pdc", domain=[j], type="positive")

    qsc = Variable(m, "qsc", domain=[i], type="positive")
    qd = Variable(m, "qd", domain=[j], type="positive")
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

    q_ij = Variable(m, "q_ij", domain=[i, j], type="positive")

    price_vars = [pd, psc, pm, pdc]
    qty_vars = [qsc, qd, qm]
    if not qdc_is_exog:
        qty_vars.append(qdc)
    for v in price_vars:
        v.lo[r] = 1e-4
    for v in qty_vars:
        v.lo[r] = 0.0

    for reg in regions:
        pd_init = base_levels["PD0"][reg]
        psc_init = pd_init
        if reg in exp_supply_curves:
            q_prod_base_mt = base_levels["QSC0"][reg] / 1e6
            psc_init = float(exp_supply_curves[reg]["scale"]) * float(effective_cost_scale.get(reg, 1.0)) * float(
                math.exp(float(exp_supply_curves[reg]["rate"]) * q_prod_base_mt)
            )
            pd_init = psc_init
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
        qsc.l[reg] = q_prod_base
        if not qdc_is_exog:
            qdc.l[reg] = q_cons_base
        qd.l[reg] = q_cons_base * sh_dom_ces
        qm.l[reg] = q_cons_base * (1 - sh_dom_ces)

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

    eq_supply_pow = Equation(m, "eq_supply_pow", domain=[r_pow_supply])
    eq_supply_pow[r_pow_supply] = qsc[r_pow_supply] == A_sup[r_pow_supply] * pd[r_pow_supply] ** eps_s

    eq_supply_exp = Equation(m, "eq_supply_exp", domain=[r_exp_supply])
    eq_supply_exp[r_exp_supply] = psc[r_exp_supply] == (
        exp_scale[r_exp_supply]
        * scale_cost[r_exp_supply]
        * gexp(exp_rate[r_exp_supply] * (qsc[r_exp_supply] / 1e6))
    )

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
        Sum(i.where[i != j], alpha_imp[i, j] * (pd[i] + tc[i, j] + cbam_param[i, j] + eps) ** (1 - sig_imp))
    ) ** (1 / (1 - sig_imp))

    eq_qij_dem = Equation(m, "eq_qij_dem", domain=[i, j])
    eq_qij_dem[i, j].where[i != j] = q_ij[i, j] == qm[j] * alpha_imp[i, j] * (
        (pm[j] + eps) / (pd[i] + tc[i, j] + cbam_param[i, j] + eps)
    ) ** sig_imp

    q_ij.fx[i, i] = 0.0

    mcp_matches = {
        eq_psc_pd: psc,
        eq_mkt_qsc: pd,
        eq_pdc_def: pdc,
        eq_ces_dom: qd,
        eq_ces_imp: qm,
        eq_pm_def: pm,
        eq_qij_dem: q_ij,
    }
    if power_supply_regions:
        mcp_matches[eq_supply_pow] = qsc
    if exp_curve_regions:
        mcp_matches[eq_supply_exp] = qsc
    if not qdc_is_exog:
        mcp_matches[eq_qdc_dem] = qdc

    model = Model(m, "SteelTrade_NoCET", problem="MCP", matches=mcp_matches)
    model.solve(solver="PATH")

    return {
        "status": model.status,
        "q_ij": q_ij.records[["i", "j", "level"]].rename(columns={"level": "quantity"}),
        "qsc": qsc.records[["i", "level"]].rename(columns={"level": "production"}),
        "qe": (
            q_ij.records[q_ij.records["i"] != q_ij.records["j"]]
            .groupby("i", observed=False)["level"]
            .sum()
            .reset_index()
            .rename(columns={"level": "export_vol"})
        ),
        "qd": qd.records[["j", "level"]].rename(columns={"j": "i", "level": "q_dom"}),
        "qm": qm.records[["j", "level"]].rename(columns={"j": "i", "level": "q_imp"}),
        "qdc": (
            qdc.records[["j", "value"]].rename(columns={"j": "i", "value": "q_tot"})
            if qdc_is_exog
            else qdc.records[["j", "level"]].rename(columns={"j": "i", "level": "q_tot"})
        ),
        "pd": pd.records[["i", "level"]].rename(columns={"level": "price_dom"}),
        "pe": pd.records[["i", "level"]].rename(columns={"level": "price_exp"}),
        "psc": psc.records[["i", "level"]].rename(columns={"level": "price_agg"}),
        "pm": pm.records[["j", "level"]].rename(columns={"j": "i", "level": "price_imp"}),
        "pdc": pdc.records[["j", "level"]].rename(columns={"j": "i", "level": "price_comp"}),
        "carbon_policy": {
            "policy_details": policy_details,
            "cbam_matrix": cbam_dict,
            "effective_cost_scale": effective_cost_scale,
        },
    }


def _solve_trade_model_cet(year, regions, params, drivers, elasticities):
    from gamspy import Container, Set, Alias, Parameter, Variable, Equation, Model, Sum
    from gamspy.math import exp as gexp

    df_alpha, df_theta_ces, df_theta_cet, base_levels = params
    eps = 1e-8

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

    tc = Parameter(m, "tc", domain=[i, j], records=[[k[0], k[1], v] for k, v in base_levels["tc0"].items()])
    qsc0 = Parameter(m, "qsc0", domain=[i], records=[[k, v] for k, v in base_levels["QSC0"].items()])
    qdc0 = Parameter(m, "qdc0", domain=[j], records=[[k, v] for k, v in base_levels["QDC0"].items()])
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

    if "carbon_price" in drivers:
        effective_cost_scale, policy_details, cbam_dict = compute_carbon_policy(drivers, regions, base_levels)
    else:
        effective_cost_scale = drivers.get("cost_scale", {reg: 1.0 for reg in regions})
        policy_details = {
            reg: {
                "abatement_rate": 0.0,
                "effective_ef": 0.0,
                "abatement_cost": 0.0,
                "carbon_burden": 0.0,
                "total_burden": 0.0,
            }
            for reg in regions
        }
        cbam_dict = {(i_r, j_r): 0.0 for i_r in regions for j_r in regions}

    cbam_param = Parameter(m, "cbam", domain=[i, j], records=[[k[0], k[1], v] for k, v in cbam_dict.items()])
    scale_dem = Parameter(
        m,
        "scale_dem",
        domain=[j],
        records=[[k, v] for k, v in drivers.get("demand_scale", {reg: 1.0 for reg in regions}).items()],
    )
    scale_cost = Parameter(m, "scale_cost", domain=[i], records=[[k, v] for k, v in effective_cost_scale.items()])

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
        v.lo[r] = 0.0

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
            (psc[r_pow_supply] / (psc0[r_pow_supply] * scale_cost[r_pow_supply] + eps)) ** eta_sup
        )
        eq_qsc_sup_exp = Equation(m, "eq_qsc_sup_exp", domain=[r_exp_supply])
        eq_qsc_sup_exp[r_exp_supply] = psc[r_exp_supply] == (
            exp_scale[r_exp_supply]
            * scale_cost[r_exp_supply]
            * gexp(exp_rate[r_exp_supply] * (qsc[r_exp_supply] / 1e6))
        )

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
        Sum(i.where[i != j], alpha_imp[i, j] * (pe[i] + tc[i, j] + cbam_param[i, j] + eps) ** (1 - sig_imp))
    ) ** (1 / (1 - sig_imp))

    eq_qij_dem = Equation(m, "eq_qij_dem", domain=[i, j])
    eq_qij_dem[i, j].where[i != j] = q_ij[i, j] == qm[j] * alpha_imp[i, j] * (
        (pm[j] + eps) / (pe[i] + tc[i, j] + cbam_param[i, j] + eps)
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
        "q_ij": q_ij.records[["i", "j", "level"]].rename(columns={"level": "quantity"}),
        "qsc": qsc.records[["i", "level"]].rename(columns={"level": "production"}),
        "qe": qe.records[["i", "level"]].rename(columns={"level": "export_vol"}),
        "qd": qd.records[["j", "level"]].rename(columns={"j": "i", "level": "q_dom"}),
        "qm": qm.records[["j", "level"]].rename(columns={"j": "i", "level": "q_imp"}),
        "qdc": (
            qdc.records[["j", "value"]].rename(columns={"j": "i", "value": "q_tot"})
            if qdc_is_exog
            else qdc.records[["j", "level"]].rename(columns={"j": "i", "level": "q_tot"})
        ),
        "pd": pd.records[["i", "level"]].rename(columns={"level": "price_dom"}),
        "pe": pe.records[["i", "level"]].rename(columns={"level": "price_exp"}),
        "psc": psc.records[["i", "level"]].rename(columns={"level": "price_agg"}),
        "pm": pm.records[["j", "level"]].rename(columns={"j": "i", "level": "price_imp"}),
        "pdc": pdc.records[["j", "level"]].rename(columns={"j": "i", "level": "price_comp"}),
        "carbon_policy": {
            "policy_details": policy_details,
            "cbam_matrix": cbam_dict,
            "effective_cost_scale": effective_cost_scale,
        },
    }
