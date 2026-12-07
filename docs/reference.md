# API Reference

This page documents the main utility functions and modules in the ATLAS-Trade pipeline.

## Core Utilities (`src/utils.py`)

The `src/utils.py` module contains reusable functions across all processing pipelines, organized in three sections:

### Region Mapping & Lookup Functions
- **`load_and_clean_region_map(map_path)`** - Load region mapping CSV with JSON cache fallback
- **`create_region_alias_map(region_df, clean_names=True)`** - Melt region aliases to long format
- **`create_unm49_to_region_dict(region_df)`** - Build fast lookup dictionaries {unm49: (iso3, RegionCode)}
- **`map_regions_to_trade(trade_df, region_df)`** - Merge region data into bilateral trade dataframes
- **`read_mapping_csv(map_path, encodings=None)`** - Read mapping CSV with fallback encodings

### General Utility Functions
- **`clean_string(val)`** - Normalize strings (remove non-breaking spaces, collapse whitespace)
- **`filter_year_columns(df, start_year=None)`** - Identify and filter numeric year columns
- **`melt_to_long_format(df, year_cols, id_vars, ...)`** - Convert wide-format to long-format dataframes
- **`read_excel_with_header(file_path, header_keyword)`** - Read Excel files with dynamic header detection

### Domain-Specific Processing Functions
- **`categorize_steel_products(df, hs_col="k")`** - Map HS codes to steel categories (used by A_2a, A_5)
- **`map_unctad_chunk(chunk, lookup_dict, col_name)`** - Map UNCTAD columns to ISO3/Region (used by A_3a)
- **`add_constant_usd_column(df, year_col, value_col, target_year)`** - EUR deflation with cet_units (used by A_4)

## Configuration (`config/definitions.py`)

Contains domain-level constants and mappings:
- **`HS_CATEGORY_MAP`** - Mapping of HS codes to steel product categories
- **`UNCTAD_CODES`** - UNCTAD transport cost codes
- **`OUTPUT_FOLDER`** - Path to processed data directory
- **`FINAL_OUTPUT`** - Path to model inputs directory
- Regional code mappings and year ranges

## Pre-Processing Modules

Located in `src/pre_processing/`:

### A_1: Regional Mapping Processing
File: `A_1_processing_regions.py`

### A_2a: BACI Bilateral Trade Processing
File: `A_2a_BACI_bilateral_trade_new.py`
- Uses: `load_and_clean_region_map()`, `map_regions_to_trade()`, `categorize_steel_products()`

### A_3a: UNCTAD Transport Costs Filtering
File: `A_3a_UNCTAD_filtering.py`
- Uses: `map_unctad_chunk()`, `create_unm49_to_region_dict()`

### A_3b: UNCTAD Transport Costs Aggregation
File: `A_3b_UNCTAD_aggregation.py`
- Uses: `melt_to_long_format()`, `filter_year_columns()`

### A_4: WorldSteel Steel Production Processing
File: `A_4_WorldSteel_Steel_Production_data_processing.py`
- Uses: `add_constant_usd_column()`, `load_and_clean_region_map()`

### A_5: GEM & OECD Steel Capacity Processing
File: `A_5_GEM_OECD_Steel_Capacity_data_processing.py`
- Uses: `categorize_steel_products()`, `load_and_clean_region_map()`
