"""Build bilateral quantity and net-trade tables from the A_3f parquet (historical trade).

Reads A_3f_categorised_regional_bilateral_trade_and_transport_costs_<region set>.parquet,
filters to a single product category and year range, and renders one PDF with, per
year, an absolute-quantity matrix and a net-trade (export - import) matrix. Rows are
importing regions, columns are exporting regions, with a Total row/column appended.

How to run:
  python run/build_bilateral_trade_tables.py
  python run/build_bilateral_trade_tables.py --year-start 2015 --year-end 2024 --units tonnes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from config import model_settings as ms

LANDSCAPE_FIGSIZE = (16.0, 9.0)
DEFAULT_INPUT = "A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet"
UNIT_DIVISOR = {"Mt": 1e6, "tonnes": 1.0}
TOTAL_LABEL = "Total"


def load_trade_data(input_path: Path, category: str, year_start: int, year_end: int) -> pd.DataFrame:
    df = pd.read_parquet(input_path)
    df = df[(df["category"] == category) & (df["year"].between(year_start, year_end))]
    df = df[df["exp_region"] != df["imp_region"]]
    if df.empty:
        raise ValueError(
            f"No cross-border rows found for category={category!r}, years {year_start}-{year_end} in {input_path}"
        )
    return df


def region_universe(df: pd.DataFrame) -> list[str]:
    return sorted(set(df["exp_region"]) | set(df["imp_region"]))


def exports_matrix(df_year: pd.DataFrame, regions: list[str]) -> pd.DataFrame:
    """Square matrix[row=imp_region, col=exp_region] = quantity exported col -> row."""
    grouped = df_year.groupby(["imp_region", "exp_region"], as_index=False)["q"].sum()
    pivot = grouped.pivot(index="imp_region", columns="exp_region", values="q")
    pivot = pivot.reindex(index=regions, columns=regions).fillna(0.0)
    pivot.index.name = "import_region"
    pivot.columns.name = "export_region"
    return pivot


def with_totals(matrix: pd.DataFrame) -> pd.DataFrame:
    out = matrix.copy()
    out[TOTAL_LABEL] = out.sum(axis=1)
    out.loc[TOTAL_LABEL] = out.sum(axis=0)
    return out


def build_quantity_table(df_year: pd.DataFrame, regions: list[str], divisor: float) -> pd.DataFrame:
    matrix = exports_matrix(df_year, regions) / divisor
    return with_totals(matrix)


def build_net_trade_table(df_year: pd.DataFrame, regions: list[str], divisor: float) -> pd.DataFrame:
    """matrix[row, col] = net trade of col vs row = exports(col->row) - exports(row->col).

    Antisymmetric by construction (matrix[r, c] == -matrix[c, r]); the diagonal is 0.
    """
    exports = exports_matrix(df_year, regions).T  # exports[row=exp_region, col=imp_region]
    exports = exports.reindex(index=regions, columns=regions)
    net = (exports.T - exports) / divisor
    net.index.name = "region"
    net.columns.name = "partner_region"
    return with_totals(net)


def render_table_page(
    pdf: PdfPages,
    df: pd.DataFrame,
    title: str,
    subtitle: str | None = None,
    fontsize: int = 8,
    table_scale: tuple[float, float] = (1.0, 1.3),
):
    fig, ax = plt.subplots(figsize=LANDSCAPE_FIGSIZE)
    ax.axis("off")

    display_df = df.round(3)
    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        rowLabels=display_df.index,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(*table_scale)

    body_rows = list(display_df.index)
    body_cols = list(display_df.columns)
    for row_idx, row_label in enumerate(body_rows, start=1):
        for col_idx, col_label in enumerate(body_cols):
            cell = table[row_idx, col_idx]
            if row_label == TOTAL_LABEL or col_label == TOTAL_LABEL:
                cell.set_facecolor("#e8e8e8")
                cell.get_text().set_weight("bold")
    for col_idx in range(len(body_cols)):
        header_cell = table[0, col_idx]
        header_cell.set_facecolor("#f0f0f0")

    fig.suptitle(title, fontsize=14, weight="bold", y=0.98)
    if subtitle:
        fig.text(0.5, 0.90, subtitle, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def render_title_page(pdf: PdfPages, args: argparse.Namespace, regions: list[str]):
    fig = plt.figure(figsize=LANDSCAPE_FIGSIZE)
    fig.text(0.5, 0.85, "Bilateral Trade Tables", ha="center", fontsize=20, weight="bold")
    lines = [
        f"Source: {args.input}",
        f"Category: {args.category}",
        f"Years: {args.year_start}-{args.year_end}",
        f"Units: {args.units}",
        f"Regions ({len(regions)}): {', '.join(regions)}",
        "",
        "Domestic flows (exp_region == imp_region) are excluded from both tables and totals.",
        "Table 1 (quantities): rows = importing region, columns = exporting region, cell = quantity exported col -> row.",
        "Table 2 (net trade): rows = reference region, columns = partner region, cell = exports(col->row) - exports(row->col), i.e. net exports of the column region to the row region.",
        "Table 2 is antisymmetric (cell[r,c] == -cell[c,r]). Its Total column = each row region's overall net import balance"
        " (positive = net importer); its Total row is the mirror image (negated) of the Total column.",
    ]
    fig.text(0.08, 0.72, "\n".join(lines), fontsize=11, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bilateral quantity and net-trade PDF tables from an A_3f parquet.")
    parser.add_argument("--input", default=str(ms.model_input_path(DEFAULT_INPUT)))
    parser.add_argument("--category", default="HS72_core")
    parser.add_argument("--year-start", type=int, default=2018)
    parser.add_argument("--year-end", type=int, default=2024)
    parser.add_argument("--units", choices=["Mt", "tonnes"], default="Mt")
    parser.add_argument("--output-pdf", default=None)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_pdf = (
        Path(args.output_pdf)
        if args.output_pdf
        else ms.OUTPUTS_DIR / f"bilateral_trade_tables_{args.category}_{args.year_start}-{args.year_end}.pdf"
    )
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    df = load_trade_data(input_path, args.category, args.year_start, args.year_end)
    regions = region_universe(df)
    divisor = UNIT_DIVISOR[args.units]

    with PdfPages(output_pdf) as pdf:
        render_title_page(pdf, args, regions)
        for year in range(args.year_start, args.year_end + 1):
            df_year = df[df["year"] == year]
            if df_year.empty:
                continue

            qty_table = build_quantity_table(df_year, regions, divisor)
            render_table_page(
                pdf,
                qty_table,
                f"{args.category} bilateral trade quantities ({year})",
                subtitle=f"Rows = importing region, columns = exporting region. Values in {args.units}.",
            )

            net_table = build_net_trade_table(df_year, regions, divisor)
            render_table_page(
                pdf,
                net_table,
                f"{args.category} net trade ({year})",
                subtitle=f"Cell = net exports of column region to row region (export - import), in {args.units}. Negative values allowed.",
            )

    print(f"Wrote {output_pdf}")


if __name__ == "__main__":
    main()
