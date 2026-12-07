"""Unified calibration and plotting for CET and no-CET variants."""

from __future__ import annotations

import os
from typing import Literal

import numpy as np
import pandas as pd

from config import model_settings as ms

Variant = Literal["cet", "no_cet"]


def calibrate_model_params(year, data_dict, elasticities, variant: Variant = "cet",
                           ref_price_override=None, trade_cost_ref_price=None):
    """Calibrate alpha/theta/base levels for `year` from base-year data.

    ref_price_override: optional {region: EUR/t} replacing the observed export unit value
        (`ref_price`) as each region's base-year price (see src/calib_prices.py).
    trade_cost_ref_price: optional {region: EUR/t} -- the price the ad-valorem freight and
        tariff rates were observed against (the export unit value). When given, each rate
        is rescaled by trade_cost_ref_price[i] / P0[i], so the base-year wedge in EUR/t
        stays the same when P0 is replaced. Regions missing from it keep their rate.
    """
    sigma_imp = elasticities.get("sigma_imp")
    sigma_ces = elasticities.get("sigma_dom")
    sigma_cet = elasticities.get("sigma_exp")

    trade_y_raw = data_dict["trade"][data_dict["trade"]["t"] == year].copy()
    trade_y = (
        trade_y_raw.groupby(["i", "j"], as_index=False)["weight"]
        .sum()
        .set_index(["i", "j"])
    )
    prod_y = data_dict["production"][data_dict["production"]["t"] == year].set_index("i")
    regions = data_dict["regions"]

    df_trans_raw = data_dict["transport"]
    if "t" in df_trans_raw.columns:
        trans_y = (
            df_trans_raw[df_trans_raw["t"] == year]
            .groupby(["i", "j"], as_index=False)["cost"]
            .mean()
            .set_index(["i", "j"])
        )
    else:
        trans_y = (
            df_trans_raw.groupby(["i", "j"], as_index=False)["cost"]
            .mean()
            .set_index(["i", "j"])
        )

    df_tariff_raw = data_dict.get("tariff")
    if isinstance(df_tariff_raw, pd.DataFrame) and not df_tariff_raw.empty:
        if "t" in df_tariff_raw.columns:
            tariff_y = (
                df_tariff_raw[df_tariff_raw["t"] == year]
                .groupby(["i", "j"], as_index=False)["tariff"]
                .mean()
                .set_index(["i", "j"])
            )
        else:
            tariff_y = (
                df_tariff_raw.groupby(["i", "j"], as_index=False)["tariff"]
                .mean()
                .set_index(["i", "j"])
            )
    else:
        tariff_y = pd.DataFrame(columns=["i", "j", "tariff"]).set_index(["i", "j"])

    P0_ref = prod_y["ref_price"].to_dict()
    if ref_price_override is not None:
        P0_ref.update({r: float(p) for r, p in ref_price_override.items() if r in P0_ref})
    QSC0 = prod_y["prod"].to_dict()
    QDC0 = prod_y["consumption_qty"].to_dict()

    # ad-valorem bilateral wedge (freight + tariff), dimensionless.
    # tc0 mirrors tau0 exactly; the solver applies it multiplicatively (pd*(1+tc)).
    tau0 = {}
    tc0 = {}
    for i in regions:
        for j in regions:
            ad_val_trans = float(trans_y.loc[(i, j), "cost"]) if (i, j) in trans_y.index else 0.0
            ad_val_tariff = float(tariff_y.loc[(i, j), "tariff"]) if (i, j) in tariff_y.index else 0.0
            if not np.isfinite(ad_val_trans):
                ad_val_trans = 0.0
            if not np.isfinite(ad_val_tariff):
                ad_val_tariff = 0.0

            ad_val = ad_val_trans + ad_val_tariff
            if trade_cost_ref_price is not None and i in trade_cost_ref_price:
                ad_val *= float(trade_cost_ref_price[i]) / P0_ref[i]
            tau0[(i, j)] = ad_val
            tc0[(i, j)] = ad_val

    alpha_list = []
    PM0 = {}
    # CES import composite per importer: QM = import value / PM0. In the (unnormalised) CES
    # model the top-level import quantity qm is this composite, not import tonnes, so theta
    # and QDC0 below must use it for the calibration to reproduce the base year exactly.
    QM0 = {}
    for j in regions:
        q_ij_obs = {}
        p_del_ij = {}
        for i in [r for r in regions if r != j]:
            weight = float(trade_y.loc[(i, j), "weight"]) if (i, j) in trade_y.index else 0.0
            # Explicitly use ad-valorem formulation:
            # delivered price = FOB price * (1 + freight + tariff)
            p_delivered = P0_ref[i] * (1.0 + tau0[(i, j)])
            q_ij_obs[i] = weight
            p_del_ij[i] = p_delivered

        total_import_qty = sum(q_ij_obs.values())
        total_import_val = sum(q * p_del_ij[i] for i, q in q_ij_obs.items())

        if total_import_val > 1e-9 and total_import_qty > 1e-9:
            inner_sum_pm = 0.0
            for i, q in q_ij_obs.items():
                s_i = np.maximum(q * p_del_ij[i] / total_import_val, 1e-6)
                inner_sum_pm += s_i * (p_del_ij[i] ** (sigma_imp - 1))

            PM0[j] = inner_sum_pm ** (1 / (sigma_imp - 1))
            QM_j = total_import_val / PM0[j]
            QM0[j] = QM_j
            for i in q_ij_obs:
                q_i = q_ij_obs[i]
                p_i = p_del_ij[i]
                alpha_val = (q_i / QM_j) * (p_i / PM0[j]) ** sigma_imp
                # Floor only routes with no observed trade, so they stay open in projections.
                # A small positive flow keeps its exact alpha: flooring it (e.g. 115 t REF->JPN
                # in 2022, alpha 4e-7) breaks base-year replication.
                if q_i <= 0:
                    alpha_val = max(alpha_val, 1e-6)
                alpha_list.append([i, j, alpha_val])
        else:
            PM0[j] = P0_ref[j]
            QM0[j] = 0.0
            for i in [r for r in regions if r != j]:
                alpha_list.append([i, j, 1.0 / (len(regions) - 1)])


    # Compute CES and CET share parameters based on observed domestic vs import and export shares in total use/supply, respectively.
    theta_ces = {}
    theta_cet = {}
    PDC0 = {}
    PSC0 = {}
    PD0 = {}
    PE0 = {}

    for r in regions:
        pe_0 = P0_ref[r]
        pd_0 = pe_0
        pm_0 = PM0.get(r, pd_0)
        PD0[r] = pd_0
        PE0[r] = pe_0

        q_dom = prod_y.loc[r, "domestic_qty"]
        q_imp = prod_y.loc[r, "total_import_qty"]
        if q_dom + q_imp < 1e-6:
            theta_c = 0.95
        elif q_imp < 1e-6 or QM0.get(r, 0.0) <= 0.0:
            theta_c = 0.9999
        else:
            # qd/qm with qm the import composite (see QM0 above), not import tonnes.
            ratio_qty = q_dom / QM0[r]
            ratio_price = (pd_0 / pm_0) ** sigma_ces
            X = ratio_qty * ratio_price
            theta_c = np.clip(X / (1 + X), 0.0001, 0.9999)
        theta_ces[r] = theta_c
        PDC0[r] = (theta_c * pd_0 ** (1 - sigma_ces) + (1 - theta_c) * pm_0 ** (1 - sigma_ces)) ** (
            1 / (1 - sigma_ces)
        )

        if variant == "cet":
            q_exp = prod_y.loc[r, "total_export_qty"]
            if q_dom + q_exp < 1e-6:
                theta_t = 0.95
            elif q_exp < 1e-6:
                theta_t = 0.9999
            else:
                ratio_qty_exp = q_exp / q_dom
                ratio_price_exp = (pd_0 / pe_0) ** sigma_cet
                Y = ratio_qty_exp * ratio_price_exp
                theta_t = np.clip(1.0 / (1.0 + Y), 0.0001, 0.9999)
            theta_cet[r] = theta_t
            PSC0[r] = (
                theta_t * pd_0 ** (1 + sigma_cet) + (1 - theta_t) * pe_0 ** (1 + sigma_cet)
            ) ** (1 / (1 + sigma_cet))

    for r in regions:
        q_dom = prod_y.loc[r, "domestic_qty"]
        pd_0 = PD0[r]
        pm_0 = PM0.get(r, pd_0)
        pc_0 = PDC0[r]
        if pc_0 > 1e-6:
            # CES composite demand = total spending / PDC0; import spending = pm_0 * QM0.
            QDC0[r] = (pd_0 * q_dom + pm_0 * QM0.get(r, 0.0)) / pc_0

    df_alpha = pd.DataFrame(alpha_list, columns=["i", "j", "alpha"])
    df_theta_ces = pd.DataFrame(list(theta_ces.items()), columns=["j", "delta_dom"])

    if variant == "cet":
        df_theta_cet = pd.DataFrame(list(theta_cet.items()), columns=["i", "delta_exp"])
        base_levels = {
            "QSC0": QSC0,
            "QDC0": QDC0,
            "PSC0": PSC0,
            "PD0": PD0,
            "PE0": PE0,
            "PDC0": PDC0,
            "PM0": PM0,
            "tc0": tc0,
        }
        return df_alpha, df_theta_ces, df_theta_cet, base_levels

    base_levels = {"QSC0": QSC0, "QDC0": QDC0, "PD0": PD0, "PDC0": PDC0, "PM0": PM0, "tc0": tc0}
    return df_alpha, df_theta_ces, base_levels


def compute_yearly_params_and_avg(data_dict, years, elasticities, avg_window=3, variant: Variant = "cet"):
    yearly_params = {}
    for yr in years:
        yearly_params[yr] = calibrate_model_params(yr, data_dict, elasticities, variant=variant)

    averaged_params = {}
    df_trade_all = data_dict["trade"]
    df_prod_all = data_dict["production"]
    df_trans_all = data_dict["transport"]
    df_tariff_all = data_dict.get("tariff")
    dfs_to_clean = [df_trade_all, df_prod_all, df_trans_all]
    if isinstance(df_tariff_all, pd.DataFrame):
        dfs_to_clean.append(df_tariff_all)

    for df_name in dfs_to_clean:
        if "i" in df_name.columns:
            df_name["i"] = df_name["i"].astype(str).str.strip()
        if "j" in df_name.columns:
            df_name["j"] = df_name["j"].astype(str).str.strip()
    half_win = avg_window // 2

    levels_idx = 3 if variant == "cet" else 2
    for i, yr in enumerate(years):
        start_idx = max(0, i - half_win)
        end_idx = min(len(years), i + half_win + 1)
        win_years = years[start_idx:end_idx]

        trade_win = df_trade_all[df_trade_all["t"].isin(win_years)]
        avg_trade = trade_win.groupby(["i", "j"]).agg({"weight": "mean", "value": "mean"}).reset_index()
        avg_trade["t"] = yr

        prod_win = df_prod_all[df_prod_all["t"].isin(win_years)]
        avg_prod = (
            prod_win.groupby("i")
            .agg(
                {
                    "prod": "mean",
                    "ref_price": "mean",
                    "domestic_qty": "mean",
                    "total_export_qty": "mean",
                    "total_import_qty": "mean",
                    "consumption_qty": "mean",
                }
            )
            .reset_index()
        )
        avg_prod["t"] = yr

        if "t" in df_trans_all.columns:
            trans_win = df_trans_all[df_trans_all["t"].isin(win_years)]
            avg_trans = trans_win.groupby(["i", "j"])["cost"].mean().reset_index()
            avg_trans["t"] = yr
        else:
            avg_trans = df_trans_all.copy()

        avg_tariff = None
        if isinstance(df_tariff_all, pd.DataFrame) and not df_tariff_all.empty:
            if "t" in df_tariff_all.columns:
                tariff_win = df_tariff_all[df_tariff_all["t"].isin(win_years)]
                avg_tariff = tariff_win.groupby(["i", "j"])["tariff"].mean().reset_index()
                avg_tariff["t"] = yr
            else:
                avg_tariff = df_tariff_all.copy()

        tmp_dict = {"regions": data_dict["regions"], "trade": avg_trade, "production": avg_prod, "transport": avg_trans}
        if avg_tariff is not None:
            tmp_dict["tariff"] = avg_tariff

        smooth_params = calibrate_model_params(yr, tmp_dict, elasticities, variant=variant)
        actual_base = yearly_params[yr][levels_idx]

        if variant == "cet":
            _, df_t_ces_avg, df_t_cet_avg, smoothed_levels = smooth_params
            base_levels_mixed = {
                "QSC0": actual_base["QSC0"],
                "QDC0": actual_base["QDC0"],
                "PSC0": actual_base["PSC0"],
                "PD0": actual_base["PD0"],
                "PE0": actual_base["PE0"],
                "PDC0": actual_base["PDC0"],
                "PM0": actual_base["PM0"],
                "tc0": smoothed_levels["tc0"],
            }
            averaged_params[yr] = (smooth_params[0], df_t_ces_avg, df_t_cet_avg, base_levels_mixed)
        else:
            _, df_t_ces_avg, smoothed_levels = smooth_params
            base_levels_mixed = {
                "QSC0": actual_base["QSC0"],
                "QDC0": actual_base["QDC0"],
                "PD0": actual_base["PD0"],
                "PDC0": actual_base["PDC0"],
                "PM0": actual_base["PM0"],
                "tc0": smoothed_levels["tc0"],
            }
            averaged_params[yr] = (smooth_params[0], df_t_ces_avg, base_levels_mixed)

    summary_data = []
    if variant == "cet":
        for yr, (df_a, df_t_ces, df_t_cet, _) in yearly_params.items():
            summary_data.append(
                {
                    "year": yr,
                    "alpha_mean": df_a["alpha"].mean(),
                    "theta_ces_mean": df_t_ces["delta_dom"].mean(),
                    "theta_cet_mean": df_t_cet["delta_exp"].mean(),
                }
            )
    else:
        for yr, (df_a, df_t_ces, _) in yearly_params.items():
            summary_data.append(
                {"year": yr, "alpha_mean": df_a["alpha"].mean(), "theta_ces_mean": df_t_ces["delta_dom"].mean()}
            )

    return yearly_params, averaged_params, pd.DataFrame(summary_data)


def plot_regional_parameters_comparison(yearly_params, averaged_params, years, data_dict, output_dir, variant: Variant = "cet"):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    regions = data_dict["regions"]
    colors = plt.cm.tab20(np.linspace(0, 1, len(regions)))

    def get_data_series(param_dict, param_type):
        data_out = {r: [] for r in regions}
        levels_idx = 3 if variant == "cet" else 2

        for yr in years:
            params = param_dict[yr]
            df_alpha = params[0]
            df_t_ces = params[1]

            if param_type == "theta_ces":
                mapping = df_t_ces.set_index("j")["delta_dom"].to_dict()
                for r in regions:
                    data_out[r].append(mapping.get(r, 0.0))
            elif param_type == "theta_cet" and variant == "cet":
                df_t_cet = params[2]
                mapping = df_t_cet.set_index("i")["delta_exp"].to_dict()
                for r in regions:
                    data_out[r].append(mapping.get(r, 0.0))
            elif param_type == "alpha":
                mapping = df_alpha.groupby("i")["alpha"].mean().to_dict()
                for r in regions:
                    data_out[r].append(mapping.get(r, 0.0))
            elif param_type == "tau":
                levels = params[levels_idx]
                tc0 = levels["tc0"]
                for i in regions:
                    vals = [tc0.get((i, j), 0.0) for j in regions if i != j]
                    data_out[i].append(np.mean(vals) if vals else 0.0)
            elif param_type == "tc":
                levels = params[levels_idx]
                tc0 = levels["tc0"]
                for i in regions:
                    vals = [tc0.get((i, j), 0.0) for j in regions if i != j]
                    data_out[i].append(np.mean(vals) if vals else 0.0)
        return data_out

    print("Extracting parameter trends for visualization...")
    raw_ces = get_data_series(yearly_params, "theta_ces")
    avg_ces = get_data_series(averaged_params, "theta_ces")
    raw_alpha = get_data_series(yearly_params, "alpha")
    avg_alpha = get_data_series(averaged_params, "alpha")
    raw_cet = get_data_series(yearly_params, "theta_cet") if variant == "cet" else None
    avg_cet = get_data_series(averaged_params, "theta_cet") if variant == "cet" else None

    os.makedirs(output_dir, exist_ok=True)
    plot_configs = [
        (
            "CES demand share parameter (delta_dom): domestic share within total "
            f"{ms.good_label()} use (domestic + imports)",
            "Share parameter delta_dom (0-1)",
            raw_ces,
            avg_ces,
            (0, 1.05),
            "Param_CES.png",
        ),
        (
            "Import source preference parameter (alpha): bilateral allocation weight by exporter for each importer",
            "Preference weight alpha",
            raw_alpha,
            avg_alpha,
            None,
            "Param_Alpha.png",
        ),
    ]
    if variant == "cet":
        plot_configs.insert(
            1,
            (
                "CET supply allocation parameter (delta_exp): domestic market share within total supply (domestic + exports)",
                "Share parameter delta_exp (0-1)",
                raw_cet,
                avg_cet,
                (0, 1.05),
                "Param_CET.png",
            ),
        )

    style_handles = [
        Line2D([0], [0], linestyle="-", color="gray", linewidth=1.25, marker="o", markersize=4, label="3-yr Smoothed"),
        Line2D([0], [0], linestyle="--", color="gray", linewidth=1.5, label="Raw Yearly"),
    ]

    for title, ylabel, raw_data, smooth_data, ylim, filename in plot_configs:
        fig, ax = plt.subplots(figsize=(10, 6))
        for idx, r in enumerate(regions):
            color = colors[idx]
            ax.plot(years, raw_data[r], linestyle="--", alpha=0.85, color=color, linewidth=1)
            ax.plot(years, smooth_data[r], linestyle="-", alpha=0.9, color=color, linewidth=2, marker="o", markersize=4, label=r)
        ax.set_title(title, fontweight="bold", fontsize=14)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xlabel("Year", fontsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle=":", alpha=0.6)
        if ylim:
            ax.set_ylim(ylim)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            style_handles + handles,
            [h.get_label() for h in style_handles] + labels,
            loc="lower center",
            ncol=6,
            fontsize=9,
            bbox_to_anchor=(0.5, -0.02),
        )
        plt.tight_layout(rect=[0, 0.08, 1.0, 1.0])
        plt.savefig(os.path.join(output_dir, filename), dpi=150, bbox_inches="tight")
        plt.close(fig)
