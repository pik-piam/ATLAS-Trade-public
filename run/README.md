Run UNCTAD processing
=====================

This folder contains a simple runner for the UNCTAD processing steps.

Prerequisites
-------------
- Install dependencies and activate the environment with [pixi](https://pixi.sh) (the project's only supported package manager — see `docs/user_guide.md`):

```powershell
pixi install
pixi shell
```

Run
---

From the repository root run:

```powershell
python scripts\run_unctad.py
```

What it does
------------
- Calls `filter_unctad_raw_data()` from `src/atlas_trade/A_3a_UNCTAD_filtering.py`
- Then calls `process_unctad_aggregation()` from `src/atlas_trade/A_3b_UNCTAD_aggregation.py`
 - Also runs BACI processing: calls `process_trade_data()` from `src/atlas_trade/BACI_test.py`.

- Also processes WorldSteel production: calls `process_worldsteel_production()` from `src/atlas_trade/A_4_WorldSteel_Steel_Production_data_processing.py` (writes production inputs to `data/model_inputs/`).
	 - Requires BACI files in `data/raw_data/BACI_HS92_V202601/` (see `config/definitions.py` `BACI_FOLDER`).
	 - Outputs: `data/model_inputs/steel_trade_iso3_category.csv` and `data/model_inputs/SteelTrade_by_Remindcode_Category.csv`.
	 - Note: BACI processing can be slow and memory-heavy; ensure the venv has required packages and enough memory.

Notes
-----
- The runner inserts `src/` into `sys.path` so the `atlas_trade` package imports work without modifying existing modules.
- For more control add `argparse` to `scripts/run_unctad.py`.
