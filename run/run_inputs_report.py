import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

# Prefer repo definitions for paths
try:
    from config import model_settings as ms
    BASE_DIR = Path(ms.MODEL_INPUT_DIR)
except Exception:
    BASE_DIR = Path("data/model_inputs")

sns.set_style("whitegrid")
DEFAULT_REPORT_DIR = Path("outputs") / "input_report"

# ==========================================
# LABEL MAPPING FOR CLEANER PLOTS
# ==========================================
COLUMN_LABELS = {
    # Dimensions
    'category': 'Product Category',
    'RegionCode': 'Region',
    'year': 'Year',
    'Year': 'Year',
    
    # Transport
    'Weighted_Freight_Rate_eur': 'Freight Rate (EUR/kg)',
    'Weighted_Freight_Rate_CONST_2017': 'Freight Rate (USD/kg, 2017)',
    'Weighted_Freight_Rate': 'Freight Rate (Current USD/kg)',
    'Weighted_AdValorem': 'Ad Valorem Cost (%)',

    # Trade
    'trade_value_eur': 'Trade Value (EUR)',
    'trade_value_CONST_2017': 'Trade Value (Billion USD, 2017)',
    'quantity': 'Quantity (Million tons)',
    'ref_price_eur': 'Reference Price (EUR/kg)',
    'ref_price_CONST_2017': 'Reference Price (USD/kg)',

    # Production
    'Production': 'Production (Mt)',
    'quantity': 'Quantity (Mt)'
}

def get_label(col_name):
    """Returns a natural label for a column name, or the name itself if not found."""
    # Check exact match
    if col_name in COLUMN_LABELS:
        return COLUMN_LABELS[col_name]
    # Check partial matches for dynamic columns
    if 'Freight_Rate' in col_name: return 'Freight Rate (EUR/kg)' if 'eur' in col_name.lower() else 'Freight Rate (USD/kg)'
    if 'AdValorem' in col_name: return 'Ad Valorem Cost (%)'
    if 'trade_value' in col_name: return 'Trade Value (EUR)' if 'eur' in col_name.lower() else 'Trade Value (USD)'
    return col_name.replace('_', ' ').title()

# ==========================================
# LOADERS & PLOTTERS
# ==========================================

def load_model_input(filename: str) -> pd.DataFrame:
    p = BASE_DIR / filename
    if not p.exists():
        raise FileNotFoundError(f"Could not find file: {p}")
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)

    # Normalize newer parquet schema to plotting schema
    rename_map = {
        "t": "year",
        "q": "quantity",
        "v": "trade_value",
        "v_eur": "trade_value_eur",
        "v_CONST_2017": "trade_value_CONST_2017",
        "ref_price_const_2017": "ref_price_CONST_2017",
        "Ad-valorem freight rate": "Weighted_AdValorem",
        "Per-unit freight rate (US$/kg)": "Weighted_Freight_Rate",
        "Per-unit freight rate (EUR/kg)": "Weighted_Freight_Rate_eur",
        "Per-unit freight rate (US$/kg)_const_2017": "Weighted_Freight_Rate_CONST_2017",
        "i": "exporter_Region",
        "j": "importer_Region",
    }
    df = df.rename(columns=rename_map)
    # A_3f ships a raw 'ref_price' column (== trade_value / quantity) but no EUR
    # counterpart; derive one the same way so EUR-aware plots don't fall back to USD.
    if "trade_value_eur" in df.columns and "quantity" in df.columns and "ref_price_eur" not in df.columns:
        df["ref_price_eur"] = df["trade_value_eur"] / df["quantity"]
    return df

def _find_rate_column(df: pd.DataFrame):
    # Prefer EUR, then constant-2017, then whatever else is available
    if 'Weighted_Freight_Rate_eur' in df.columns:
        return 'Weighted_Freight_Rate_eur'

    candidates = [c for c in df.columns if 'Weighted_Freight_Rate_CONST' in c]
    if candidates: return candidates[0]

    candidates = [c for c in df.columns if 'Weighted_Freight_Rate' in c]
    return candidates[0] if candidates else None

def plot_production_by_region(file: str = 'A_4_steel_production_categorised_region.parquet', year: int = None, top_n: int = 20, save: Path = None):
    df = load_model_input(file)
    if 'Year' in df.columns and year is not None:
        df = df[df['Year'] == year]

    group_col = 'RegionCode' if 'RegionCode' in df.columns else df.columns[0]
    # Try 'quantity' first, fallback to 'Production' for backward compatibility
    val_col = 'quantity' if 'quantity' in df.columns else 'Production'
    
    # Aggregate
    agg = df.groupby(group_col, as_index=False)[val_col].sum().sort_values(val_col, ascending=False)
    
    if top_n:
        agg = agg.head(top_n)
        
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=agg, x=val_col, y=group_col, palette='viridis', ax=ax)
    
    ax.set_title(f'Steel Production by {get_label(group_col)}' + (f' ({year})' if year else ''))
    ax.set_xlabel(get_label(val_col))
    ax.set_ylabel(get_label(group_col))
    
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
        plt.close(fig)
    return fig


def plot_production_by_category_grid(file: str = 'A_4_steel_production_categorised_region.parquet', year: int = None, save: Path = None):
    """Plot production by region for each category, 8 categories per page in a grid."""
    df = load_model_input(file)
    if 'Year' in df.columns and year is not None:
        df = df[df['Year'] == year]
    
    # Get unique categories
    if 'category' not in df.columns:
        raise ValueError("Dataset must contain 'category' column")
    
    categories = sorted(df['category'].unique())
    region_col = 'RegionCode' if 'RegionCode' in df.columns else 'region'
    # Try 'quantity' first, fallback to 'Production' for backward compatibility
    val_col = 'quantity' if 'quantity' in df.columns else 'Production'
    
    # Create plots: 8 per page (4 rows x 2 columns)
    plots_per_page = 8
    n_pages = (len(categories) + plots_per_page - 1) // plots_per_page
    
    figs = []
    
    for page_idx in range(n_pages):
        start_idx = page_idx * plots_per_page
        end_idx = min(start_idx + plots_per_page, len(categories))
        page_categories = categories[start_idx:end_idx]
        
        # Create grid: 4 rows x 2 columns
        n_plots = len(page_categories)
        n_cols = 2
        n_rows = (n_plots + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4*n_rows))
        
        # Flatten axes if needed
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1 or n_cols == 1:
            axes = axes.reshape(n_rows, n_cols)
        
        for plot_idx, category in enumerate(page_categories):
            row = plot_idx // n_cols
            col = plot_idx % n_cols
            ax = axes[row, col]
            
            # Filter data for this category
            df_cat = df[df['category'] == category]
            
            # Aggregate by region
            agg = df_cat.groupby(region_col, as_index=False)[val_col].sum().sort_values(val_col, ascending=False)
            
            # Plot
            sns.barplot(data=agg, x=region_col, y=val_col, palette='mako', ax=ax)
            
            # Rotate x-axis labels vertically
            ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8)
            ax.set_title(f'{category}', fontsize=12, weight='bold')
            ax.set_xlabel('')
            ax.set_ylabel(get_label(val_col), fontsize=10)
            ax.grid(axis='y', alpha=0.3)
        
        # Hide unused subplots
        for plot_idx in range(n_plots, n_rows * n_cols):
            row = plot_idx // n_cols
            col = plot_idx % n_cols
            axes[row, col].set_visible(False)
        
        fig.suptitle(f'Steel Production by Region and Category (Page {page_idx+1}/{n_pages})' + (f' - {year}' if year else ''), fontsize=14, weight='bold')
        fig.tight_layout()
        figs.append(fig)
    
    # Write to PDF or return figs
    if save:
        from matplotlib.backends.backend_pdf import PdfPages
        with PdfPages(save) as pdf:
            for fig in figs:
                pdf.savefig(fig)
                plt.close(fig)
        print(f'✅ Category grid plots saved to: {save}')
        return None
    
    return figs


def plot_transport_costs_by_category(file: str = 'A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet', year: int = None, top_n: int = 20, save: Path = None):
    df = load_model_input(file)
    
    # 1. Identify Columns
    freight_col = _find_rate_column(df)
    adval_col = 'Weighted_AdValorem'
    grp_col = 'category' if 'category' in df.columns else 'Product'
    
    if freight_col is None:
        raise RuntimeError('No freight rate column found in dataframe')

    # 2. Filter Year
    # Handle casing (year vs Year)
    y_col = 'year' if 'year' in df.columns else 'Year'
    if y_col in df.columns and year is not None:
        df = df[df[y_col] == int(year)]

    # 3. Data Processing
    # Convert Ad Valorem to Percentage (0.05 -> 5.0)
    if adval_col in df.columns:
        df[adval_col] = df[adval_col] * 100
        
    # Aggregate (Mean of weighted averages across regions)
    cols_to_agg = {freight_col: 'mean'}
    if adval_col in df.columns:
        cols_to_agg[adval_col] = 'mean'
        
    agg = df.groupby(grp_col, as_index=False).agg(cols_to_agg)
    
    # Sort by Freight Rate
    agg = agg.sort_values(freight_col, ascending=False)
    if top_n:
        agg = agg.head(top_n)

    # 4. Plotting (Subplots, Vertical Bars)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    
    # Plot 1: Freight Rate
    sns.barplot(data=agg, x=grp_col, y=freight_col, palette='mako', ax=ax1)
    ax1.set_ylabel(get_label(freight_col))
    ax1.set_xlabel("") # Hide x label for top plot
    ax1.set_title(f"Average Freight Rates ({year if year else 'All Years'})")
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # Plot 2: Ad Valorem
    if adval_col in agg.columns:
        sns.barplot(data=agg, x=grp_col, y=adval_col, palette='rocket', ax=ax2)
        ax2.set_ylabel(get_label(adval_col))
        ax2.set_title(f"Average Ad Valorem Costs ({year if year else 'All Years'})")
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Formatting X Axis (Rotation for readability)
    ax2.set_xlabel(get_label(grp_col))
    plt.xticks(rotation=45, ha='right')
    
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
        plt.close(fig)
    return fig


def plot_trade_ref_price_violin(file: str = 'A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet', price_col: str = 'ref_price_eur', year_col: str = 'year', category_col: str = 'category', year: int = None, save: Path = None):
    df = load_model_input(file)

    # Fallback columns
    if price_col not in df.columns:
        price_col = 'ref_price_CONST_2017' if 'ref_price_CONST_2017' in df.columns else (
            'ref_price' if 'ref_price' in df.columns else df.columns[0]
        )
    
    if 'category' in df.columns:
        category_col = 'category'
    elif 'Product' in df.columns:
        category_col = 'Product'
    elif 'exporter_Region' in df.columns:
        category_col = 'exporter_Region'
    else:
        category_col = df.columns[0]

    # Filter valid data
    df = df.dropna(subset=[price_col, category_col])
    if year is not None and year_col in df.columns:
        df = df[df[year_col] == int(year)]

    # Remove outliers (Top 10%) for cleaner visualization
    try:
        cutoffs = df.groupby(category_col)[price_col].quantile(0.9)
        df = df[df[price_col] <= df[category_col].map(cutoffs)]
    except Exception:
        pass

    categories = sorted(df[category_col].unique(), key=str)
    
    # Calculate trade value per category to scale violin widths
    trade_col = None
    if 'trade_value_eur' in df.columns:
        trade_col = 'trade_value_eur'
    elif 'trade_value_CONST_2017' in df.columns:
        trade_col = 'trade_value_CONST_2017'
    elif 'trade_value' in df.columns:
        trade_col = 'trade_value'
    elif 'quantity' in df.columns:
        trade_col = 'quantity'
    
    if trade_col:
        trade_values = df.groupby(category_col)[trade_col].sum()
        max_trade = trade_values.max()
        min_trade = trade_values.min()
        # Scale to width range (0.3 to 1.0)
        widths = []
        for cat in categories:
            if cat in trade_values.index:
                norm_val = (trade_values[cat] - min_trade) / (max_trade - min_trade) if max_trade > min_trade else 0.5
                widths.append(0.3 + norm_val * 0.7)  # Range from 0.3 to 1.0
            else:
                widths.append(0.5)
    else:
        widths = [0.5] * len(categories)

    # Prepare data for violinplot
    data_by_cat = [df[df[category_col] == cat][price_col].values for cat in categories]

    # Plot using matplotlib's violinplot for width control
    fig, ax = plt.subplots(figsize=(14, 7))
    
    parts = ax.violinplot(data_by_cat, positions=range(len(categories)), widths=widths,
                          showmeans=True, showmedians=True)
    
    # Color the violins
    for pc in parts['bodies']:
        pc.set_facecolor('steelblue')
        pc.set_alpha(0.7)
    
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.set_xlabel(get_label(category_col))
    ax.set_ylabel(get_label(price_col))
    ax.set_title('Reference Price Distribution by Product (All Years Combined, Excl. top 10% outliers)\nViolin width proportional to trade value per category')
    ax.grid(axis='y', alpha=0.3)
    
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
        plt.close(fig)
    return fig


def plot_trade_value_and_quantity(file: str = 'A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet', value_col: str = 'trade_value_eur', quantity_col: str = 'quantity', year: int = None, save: Path = None):
    df = load_model_input(file)
    
    y_col = 'year' if 'year' in df.columns else 'Year'
    if year is not None and y_col in df.columns:
        df = df[df[y_col] == year]
        
    if 'category' in df.columns:
        cat_col = 'category'
    elif 'Product' in df.columns:
        cat_col = 'Product'
    elif 'exporter_Region' in df.columns:
        cat_col = 'exporter_Region'
    else:
        cat_col = y_col

    # Fallback columns if EUR/constant-price fields are not present
    if value_col not in df.columns:
        value_col = 'trade_value_CONST_2017' if 'trade_value_CONST_2017' in df.columns else (
            'trade_value' if 'trade_value' in df.columns else df.columns[0]
        )
    if quantity_col not in df.columns:
        quantity_col = 'quantity' if 'quantity' in df.columns else df.columns[0]

    # Unit Conversion for cleaner axes
    # Value: EUR -> Billion EUR (or USD -> Billion USD if the value_col fell back to a USD source)
    df[value_col] = df[value_col] / 1e9
    # Quantity: kg -> Million tons (1e9 kg = 1 Mt) or kg -> tons. 
    # Usually 'quantity' in trade data is kg. 1 Mt = 1e9 kg. 
    df[quantity_col] = df[quantity_col] / 1e9 

    # Aggregate
    agg_value = df.groupby(cat_col, as_index=False)[value_col].sum().sort_values(value_col, ascending=False)
    agg_qty = df.groupby(cat_col, as_index=False)[quantity_col].sum().sort_values(quantity_col, ascending=False)

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))
    
    # Value Plot
    sns.barplot(data=agg_value, x=cat_col, y=value_col, palette='rocket', ax=ax1)
    ax1.set_xlabel('')
    ax1.set_ylabel(get_label(value_col))
    ax1.set_title('Total Traded Value (Global)')
    ax1.tick_params(axis='x', rotation=45)

    # Quantity Plot
    sns.barplot(data=agg_qty, x=cat_col, y=quantity_col, palette='mako', ax=ax2)
    ax2.set_xlabel(get_label(cat_col))
    ax2.set_ylabel(get_label(quantity_col))
    ax2.set_title('Total Traded Quantity (Global)')
    ax2.tick_params(axis='x', rotation=45)

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
        plt.close(fig)
    return fig


def generate_pdf_report(output_pdf: Path = Path('outputs/model_inputs_report.pdf'), production_args: dict = None, transport_args: dict = None, trade_args: dict = None):
    production_args = production_args or {}
    transport_args = transport_args or {}
    trade_args = trade_args or {}

    figs = []

    # 1. Transport Costs (Now creates 2 plots on 1 page)
    try:
        print("Generating Transport Plots...")
        f_trans = plot_transport_costs_by_category(**transport_args)
        figs.append(f_trans)
    except Exception as e:
        print('Warning: transport plot failed:', e)

    # 2. Trade Value/Quantity
    try:
        print("Generating Trade Value/Qty Plots...")
        f_trade_both = plot_trade_value_and_quantity(**trade_args)
        figs.append(f_trade_both)
    except Exception as e:
        print('Warning: trade value/quantity plot failed:', e)

    # 3. Trade Prices (Violin)
    try:
        print("Generating Trade Price Distribution...")
        f_trade_violin = plot_trade_ref_price_violin(**trade_args)
        figs.append(f_trade_violin)
    except Exception as e:
        print('Warning: trade violin plot failed:', e)

    # 4. Production
    try:
        print("Generating Production Plots...")
        f_prod = plot_production_by_region(**production_args)
        figs.append(f_prod)
    except Exception as e:
        print('Warning: production plot failed:', e)

    # 5. Production by Category Grid (8 categories per page)
    try:
        print("Generating Production by Category Grid...")
        prod_year = production_args.get('year') if production_args else None
        prod_file = production_args.get('file', 'A_4_steel_production_categorised_region.parquet') if production_args else 'A_4_steel_production_categorised_region.parquet'
        grid_figs = plot_production_by_category_grid(file=prod_file, year=prod_year)
        if grid_figs:
            figs.extend(grid_figs)
    except Exception as e:
        print('Warning: production grid plot failed:', e)

    # Write PDF
    output_pdf = Path(output_pdf)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    
    with PdfPages(output_pdf) as pdf:
        # Title Page
        summary_fig = plt.figure(figsize=(8.5, 11))
        summary_fig.text(0.5, 0.9, 'Model Inputs Report', fontsize=20, weight='bold', ha='center')
        
        info_text = f"Report generated from: {BASE_DIR}\n\n"
        if transport_args: info_text += f"Transport Data: {transport_args.get('file')} (Year: {transport_args.get('year')})\n"
        if trade_args: info_text += f"Trade Data: {trade_args.get('file')} (Year: {trade_args.get('year')})\n"
        if production_args: info_text += f"Production Data: {production_args.get('file')} (Year: {production_args.get('year')})\n"
            
        summary_fig.text(0.1, 0.8, info_text, fontsize=12, family='monospace')
        pdf.savefig(summary_fig)
        plt.close(summary_fig)

        # Figures
        for fig in figs:
            pdf.savefig(fig)
            plt.close(fig)
            
    print(f'Success! Report saved to: {output_pdf}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Quick plots from model_inputs')
    sub = parser.add_subparsers(dest='cmd')

    # Production Command
    p1 = sub.add_parser('production')
    p1.add_argument('--file', default='A_4_steel_production_categorised_region.parquet')
    p1.add_argument('--year', type=int)
    p1.add_argument('--top', type=int, default=20)
    p1.add_argument('--save', type=str)

    # Transport Command
    p2 = sub.add_parser('transport')
    p2.add_argument('--file', default='A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet')
    p2.add_argument('--year', type=int)
    p2.add_argument('--top', type=int, default=20)
    p2.add_argument('--save', type=str)

    # Report Command
    p3 = sub.add_parser('report')
    p3.add_argument('--out', type=str, default='outputs/input_report/model_inputs_report.pdf')
    p3.add_argument('--production-file', type=str, default='A_4_steel_production_categorised_region.parquet')
    p3.add_argument('--transport-file', type=str, default='A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet')
    p3.add_argument('--year', type=int)
    p3.add_argument('--top', type=int, default=20)
    p3.add_argument('--trade-file', type=str, default='A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet')

    # Production Grid Command (8 categories per page)
    p4 = sub.add_parser('production-grid')
    p4.add_argument('--file', default='A_4_steel_production_categorised_region.parquet')
    p4.add_argument('--year', type=int)
    p4.add_argument('--save', type=str, default='outputs/input_report/production_by_category_grid.pdf')

    args = parser.parse_args()
    
    if args.cmd == 'production':
        savep = Path(args.save) if args.save else (DEFAULT_REPORT_DIR / 'production_by_region.png')
        savep.parent.mkdir(parents=True, exist_ok=True)
        fig = plot_production_by_region(file=args.file, year=args.year, top_n=args.top, save=savep)
        print(f'Saved: {savep}')
            
    elif args.cmd == 'transport':
        savep = Path(args.save) if args.save else (DEFAULT_REPORT_DIR / 'transport_costs_by_category.png')
        savep.parent.mkdir(parents=True, exist_ok=True)
        fig = plot_transport_costs_by_category(file=args.file, year=args.year, top_n=args.top, save=savep)
        print(f'Saved: {savep}')
            
    elif args.cmd == 'report':
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        prod_args = {'file': args.production_file, 'year': args.year, 'top_n': args.top}
        trans_args = {'file': args.transport_file, 'year': args.year, 'top_n': args.top}
        trade_args = {'file': args.trade_file, 'year': args.year}
        generate_pdf_report(output_pdf=outp, production_args=prod_args, transport_args=trans_args, trade_args=trade_args)
    
    elif args.cmd == 'production-grid':
        savep = Path(args.save) if args.save else (DEFAULT_REPORT_DIR / 'production_by_category_grid.pdf')
        savep.parent.mkdir(parents=True, exist_ok=True)
        figs = plot_production_by_category_grid(file=args.file, year=args.year, save=savep)
        print(f'Saved: {savep}')
    
    else:
        # Default behavior: generate full PDF report
        print("No command specified. Generating default PDF report...")
        outp = Path('outputs/input_report/model_inputs_report.pdf')
        outp.parent.mkdir(parents=True, exist_ok=True)
        prod_args = {'file': 'A_4_steel_production_categorised_region.parquet', 'year': None, 'top_n': 20}
        trans_args = {'file': 'A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet', 'year': None, 'top_n': 20}
        trade_args = {'file': 'A_3f_categorised_regional_bilateral_trade_and_transport_costs_REMIND.parquet', 'year': None}
        generate_pdf_report(output_pdf=outp, production_args=prod_args, transport_args=trans_args, trade_args=trade_args)

