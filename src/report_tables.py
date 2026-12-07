"""
src/report_tables.py — Shared trade/metric table and PDF-page helpers
=============================================================

Small, dependency-light helpers reused by scripts that build PDF reports from
cached model runs: `run/compare_runs.py` and `run/visualize_calib_year_trade_sweep.py`.

Extracted from the former `run/analyze_sensitivity_results.py` when its
sensitivity-sweep-specific report generator was retired — these pieces were
generic (no dependency on that mechanism's dual-alpha bookkeeping) and still
needed by the two importers above.
"""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from config import model_settings as ms


TARGET_REGION = "SSA"
DEFAULT_YEAR = 2050
# Canonical technology ordering (fossil, RES, scrap) shared with core_equation.py --
# see config/model_settings.py. A 2-tech (fossil/RES) run simply has 0 in the scrap
# columns below; callers don't need separate schemas for the two cases.
TECH_ORDER = ms.TECH_ORDER_DEFAULT
LANDSCAPE_FIGSIZE = (16.0, 9.0)


def global_metrics(fdfs: dict, years: Iterable[int] | None = None) -> dict[str, float]:
    years_set = set(years) if years is not None else None

    def year_filter(frame: pd.DataFrame) -> pd.DataFrame:
        if years_set is None or frame.empty or "year" not in frame.columns:
            return frame
        return frame[frame["year"].isin(years_set)]

    qsc = year_filter(fdfs.get("qsc", pd.DataFrame()))
    qd = year_filter(fdfs.get("qd", pd.DataFrame()))
    qm = year_filter(fdfs.get("qm", pd.DataFrame()))

    supply = float(qsc["production"].sum()) if not qsc.empty else 0.0
    demand = float(qd["q_dom"].sum() + qm["q_imp"].sum()) if not qd.empty or not qm.empty else 0.0
    gap = supply - demand
    return {"supply": supply, "demand": demand, "gap": gap}


def pct_change(value: float, base: float) -> float:
    if base == 0:
        return np.nan
    return (value - base) / base * 100.0


def trade_to_region_by_tech(fdfs: dict, target_region: str, years: Iterable[int] | None = None) -> pd.DataFrame:
    share_cols = [f"{tech}_share" for tech in TECH_ORDER]
    empty_cols = ["i", "e", "quantity_e_Mt", "total_Mt", *share_cols]
    qij = fdfs.get("q_ij_e", pd.DataFrame())
    if qij.empty:
        return pd.DataFrame(columns=empty_cols)

    data = qij.copy()
    if years is not None and "year" in data.columns:
        data = data[data["year"].isin(set(years))]
    data = data[data["j"] == target_region]
    if data.empty:
        return pd.DataFrame(columns=empty_cols)

    if "quantity_e_Mt" not in data.columns:
        data["quantity_e_Mt"] = data["quantity_e"] / 1e6

    grouped = (
        data.groupby(["i", "e"], as_index=False)["quantity_e_Mt"]
        .sum()
        .rename(columns={"i": "region", "e": "tech"})
    )
    pivot = grouped.pivot(index="region", columns="tech", values="quantity_e_Mt").fillna(0.0)
    for tech in TECH_ORDER:
        if tech not in pivot.columns:
            pivot[tech] = 0.0
    pivot = pivot[TECH_ORDER]
    pivot["total_Mt"] = pivot.sum(axis=1)
    # One {tech}_share column per technology, rather than a single RES-only
    # "res_share" -- with 3 technologies active, "not RES" no longer means "fossil".
    for tech in TECH_ORDER:
        pivot[f"{tech}_share"] = pivot[tech] / (pivot["total_Mt"] + 1e-12)
    pivot = pivot.reset_index().sort_values("total_Mt", ascending=False)
    return pivot


def bilateral_trade_change_table(
    default_run: dict,
    sensitivity_run: dict,
    tech: str,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    default_qij = default_run.get("q_ij_e", pd.DataFrame())
    sens_qij = sensitivity_run.get("q_ij_e", pd.DataFrame())
    if default_qij.empty or sens_qij.empty:
        return pd.DataFrame()

    def prep(frame: pd.DataFrame) -> pd.DataFrame:
        data = frame.copy()
        if years is not None and "year" in data.columns:
            data = data[data["year"].isin(set(years))]
        if "e" in data.columns:
            data = data[data["e"] == tech]
        if data.empty:
            return pd.DataFrame()
        if "quantity_e_Mt" not in data.columns:
            data["quantity_e_Mt"] = data["quantity_e"] / 1e6
        grouped = data.groupby(["j", "i"], as_index=False)["quantity_e_Mt"].sum()
        return grouped.pivot(index="j", columns="i", values="quantity_e_Mt")

    default_mat = prep(default_qij)
    sens_mat = prep(sens_qij)
    if default_mat.empty or sens_mat.empty:
        return pd.DataFrame()

    regions = sorted(set(default_mat.index) | set(default_mat.columns) | set(sens_mat.index) | set(sens_mat.columns))
    default_mat = default_mat.reindex(index=regions, columns=regions)
    sens_mat = sens_mat.reindex(index=regions, columns=regions)
    pct = (sens_mat - default_mat) / default_mat.replace(0.0, np.nan) * 100.0
    pct.index.name = "import_region"
    pct.columns.name = "export_region"
    return pct


def render_table_page(
    pdf: PdfPages,
    df: pd.DataFrame,
    title: str,
    subtitle: str | None = None,
    fontsize: int = 7,
    table_scale: tuple[float, float] = (1.0, 1.2),
    title_y: float = 0.985,
    subtitle_y: float = 0.925,
    tight_top: float = 0.975,
    heatmap: bool = False,
):
    fig, ax = plt.subplots(figsize=LANDSCAPE_FIGSIZE)
    ax.axis("off")
    max_abs = 30.0
    if df.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=12)
    else:
        values = df.to_numpy()
        max_abs = None
        cmap = None
        table = ax.table(
            cellText=df.values,
            colLabels=df.columns,
            rowLabels=df.index,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(fontsize)
        table.scale(*table_scale)

        if heatmap:
            numeric_values = pd.to_numeric(pd.Series(values.ravel()), errors="coerce")
            numeric_values = numeric_values[np.isfinite(numeric_values)]
            if not numeric_values.empty:
                max_abs = 30.0
                cmap = mcolors.LinearSegmentedColormap.from_list(
                    "pct_change_legend",
                    ["#c61b1f", "#ffffff", "#2166ac"],
                    N=256,
                )

                def shade(value: float) -> str:
                    if pd.isna(value):
                        return "#ffffff"
                    normalized = float(np.clip(value / max_abs, -1.0, 1.0))
                    if normalized == 0:
                        return "#ffffff"

                    if normalized > 0:
                        base = np.array([33, 102, 172], dtype=float)
                        mix = normalized
                    else:
                        base = np.array([198, 27, 31], dtype=float)
                        mix = abs(normalized)

                    rgb = (255.0 * (1.0 - mix) + base * mix).astype(int)
                    rgb = np.clip(rgb, 255 * 0.55, 255).astype(int)
                    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"

                body_rows = list(df.index)
                body_cols = list(df.columns)
                for row_idx, row_label in enumerate(body_rows, start=1):
                    for col_idx, col_label in enumerate(body_cols):
                        try:
                            cell_value = float(df.iloc[row_idx - 1, col_idx])
                        except (TypeError, ValueError):
                            continue
                        cell = table[row_idx, col_idx]
                        cell.set_facecolor(shade(cell_value))
                        cell.set_edgecolor("#666666")
                        cell.get_text().set_color("#000000")
                        cell.get_text().set_weight("normal")
                for col_idx in range(len(body_cols)):
                    header_cell = table[0, col_idx]
                    header_cell.set_facecolor("#f0f0f0")
                    header_cell.set_edgecolor("#666666")
                    header_cell.get_text().set_color("#000000")

                # Add a shared legend underneath the table showing the percent-change color scale.
                # make the legend thinner and slightly lower so it fits under tighter tables
                cax = fig.add_axes([0.25, 0.048, 0.50, 0.018])
                norm = mcolors.Normalize(vmin=-max_abs, vmax=max_abs)
                sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
                cbar.set_label("Percentage change vs default (red = negative, blue = positive)", fontsize=8)
                cbar.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=14, weight="bold", y=title_y)
    if subtitle:
        fig.text(0.5, subtitle_y, subtitle, ha="center", fontsize=9)
    if heatmap:
        # leave a bit more room at the bottom for a thin legend; reduce bottom padding slightly
        fig.subplots_adjust(left=0.03, right=0.97, top=tight_top, bottom=0.12)
    else:
        fig.tight_layout(rect=[0, 0, 1, tight_top])
    pdf.savefig(fig)
    plt.close(fig)
