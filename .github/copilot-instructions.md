## Repository-specific Copilot instructions

This file helps AI coding agents get productive quickly in the ATLAS-Trade repository.

- **Project purpose:** Data processing and validation pipeline for steel trade and production datasets (BACI, UNCTAD, WorldSteel, GEM/OECD capacity). The codebase mixes script-style ETL (in `src/atlas_trade`) and exploratory notebooks in `old_ipynb`.

- **Key entry points:**
  - Main validation/run script: [src/atlas_trade/4_main_validation.py](src/atlas_trade/4_main_validation.py)
  - Modular processing steps: [src/atlas_trade/A_1_processing_regions.py](src/atlas_trade/A_1_processing_regions.py) through [src/atlas_trade/A_5_GEM_OECD_Steel_Capacity_data_processing.py](src/atlas_trade/A_5_GEM_OECD_Steel_Capacity_data_processing.py)
  - Analysis/figure helper: [Trade_Figure/TradeFigure.py](Trade_Figure/TradeFigure.py)

- **Configuration & constants:** the canonical place for constants and mapping logic is [config/definitions.py](config/definitions.py#L1-L200). Example: `get_steel_category()` implements HS4/HS6 mapping rules used across processing.

- **Data layout:**
  - Raw inputs: `Data/Model_inputs/`
  - Cleaned/derived outputs used by downstream steps: `Data/Processed_data/` (and subfolders such as `_outputs_steel72/`).

- **Conventions & patterns to preserve**
  - Script ordering by numeric prefix (A_1 → A_5) represents pipeline stages; keep this sequence when adding or modifying steps.
  - Processing code favors small, standalone scripts that read from `Data/Model_inputs` and write to `Data/Processed_data` rather than a single monolith.
  - Mapping and domain logic live in `config/definitions.py` (modify here when changing classification rules such as HS mapping).

- **Typical developer workflow (how to run things locally)**

  1. Install dependencies and activate the environment with [pixi](https://pixi.sh) (the project's only supported package manager — see `docs/user_guide.md`):

```powershell
pixi install
pixi shell

# run main validation script
python src/atlas_trade/4_main_validation.py
```

  2. Notebooks in `old_ipynb/` are used for exploratory data checks; prefer running core ETL via the `src/atlas_trade` scripts for deterministic outputs.

- **What to look for when editing/adding processing code**
  - Keep input/output filenames and column names consistent with existing files under `Data/Processed_data/`.
  - Prefer small helper functions that can be unit-tested in isolation (e.g., `get_steel_category()` in `config/definitions.py`).
  - When adding a new step, follow the numeric filename convention (e.g., `A_6_...`), and update any orchestration in `4_main_validation.py`.

- **Integration points & external deps**
  - Dependencies are declared in `pyproject.toml` and locked in `pixi.lock`; common packages include `pandas` and other data libraries. Use `pixi run <cmd>` or `pixi shell` for consistency.
  - Data files are stored inside the repo; external sources are expected to be pre-downloaded into `Data/Model_inputs`.

- **Examples of actionable tasks for AI agents**
  - Update HS code classification: edit `get_steel_category()` in [config/definitions.py](config/definitions.py#L1-L200) and run `A_2_...` (trade processing) to regenerate processed outputs.
  - Add a new preprocessing step: create `src/atlas_trade/A_6_<task>.py`, read from `Data/Model_inputs`, write to `Data/Processed_data`, and call it from `4_main_validation.py`.

- **Files to inspect when uncertain**
  - [config/definitions.py](config/definitions.py#L1-L200) — classification constants and mapping functions
  - [src/atlas_trade/4_main_validation.py](src/atlas_trade/4_main_validation.py) — orchestration of pipeline steps
  - `Data/Processed_data/` — expected outputs and naming conventions

- **Do not change without confirmation**
  - Large refactors of data layout or renaming of `Data/Processed_data` files: coordinate with the maintainer to avoid breaking notebooks and downstream analysis.

If anything above is unclear or you want this adjusted (more examples, test-run commands, or CI instructions), tell me which area to expand.
