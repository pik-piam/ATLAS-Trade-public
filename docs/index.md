# ATLAS-Trade Documentation

Welcome to the ATLAS-Trade project documentation. This project implements a data processing and validation pipeline for steel trade and production datasets.

## About ATLAS-Trade

ATLAS-Trade processes and validates steel trade and production data from multiple sources:
- **BACI**: Bilateral trade statistics (HS codes)
- **UNCTAD**: Transport costs and freight rates
- **WorldSteel**: Steel production data (BOF/EAF breakdown)
- **GEM/OECD**: Steel capacity data by country and region

## Quick Start

The main validation/orchestration script is located at:
```
src/atlas_trade/4_main_validation.py
```

Individual processing steps are in `src/pre_processing/`:
- `A_1_processing_regions.py` - Region mapping
- `A_2a_BACI_bilateral_trade_new.py` - Trade data processing
- `A_3a_UNCTAD_filtering.py` - Transport costs filtering
- `A_3b_UNCTAD_aggregation.py` - Transport costs aggregation
- `A_4_WorldSteel_Steel_Production_data_processing.py` - Production data
- `A_5_GEM_OECD_Steel_Capacity_data_processing.py` - Capacity data

## Documentation

- **[User Guide](user_guide.md)** - Installation, CLI reference, and how to run the steel trade model (`run/run_future_scenarios.py`)
- **[Model Documentation](model_documentation.md)** - Mathematical formulation of the model variants (Armington-CES, green/grey CES nesting, CET)
- **[Climate Club Guide](climate_club_guide.md)** - CLI reference for the climate-club coalition-formation ABM (`run/run_climate_club.py`)
- **[API Reference](reference.md)** - Function signatures and module documentation for the data pre-processing pipeline
- **[Configuration](reference.md#configuration-configdefinitionspy)** - Constants and paths in `config/definitions.py`

## Key Features

- **Modular design**: Each processing step is independent and reusable
- **Centralized utilities**: Common functions in `src/utils.py`
- **Domain constants**: HS code mappings and regional definitions in `config/definitions.py`
- **Type hints**: Full type annotations for better IDE support
- **Documentation**: Comprehensive docstrings and this reference guide
