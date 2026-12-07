# ATLAS-Trade: User Guide

User guide for running the Armington-CES green-vs-grey steel trade model.

## Prerequisites

- **Python 3.11** is required (as specified in `pyproject.toml`)
- **[Pixi](https://pixi.sh)** is the only supported package manager for this project — install it first.
- **A GAMS license** is required. The solver ([src/core_equation.py](../src/core_equation.py)) is built on [GAMSPy](https://gamspy.readthedocs.io/), which needs a valid GAMS license to solve anything beyond toy-sized problems. Without one, model runs will fail or silently hit size limits. Obtain a license (or a demo/community license, if sufficient for your problem size) before proceeding.
- **Model input data**: this repository does not include or auto-fetch `data/raw_data/`, `data/processed_data/`, or `data/model_inputs/` — they are git-ignored and the DVC remote configured in `.dvc/config` currently points at a local path on the maintainer's machine, not a shared/public remote. This data is produced by [ATLAS-Trade_data-pipeline](https://github.com/philouhawi/ATLAS-Trade_data-pipeline), which is currently a **private** repository. To get access, request it from the GitHub admin of that repo. There is currently no self-service way to pull the data otherwise.

## Installation

### 1. Install Pixi

This project uses [pixi](https://pixi.sh) as its **only** supported package manager. `pixi install` reads its configuration directly from `[tool.pixi.*]` in `pyproject.toml` — there is no separate `pixi.toml` and no separate manual dependency-install step.

**Platform note:** `pyproject.toml`'s `[tool.pixi.workspace]` declares `platforms = ["win-64", "linux-64", "osx-64", "osx-arm64"]`. Linux/macOS support has not yet been tested end-to-end (including whether the GAMS solver behaves identically there) — if `pixi install` or a model run fails on your platform, report it rather than assuming it's supported.

### 2. Clone the Repository

**Important:** Clone the `tradephilouhawi` branch, not `main`:

```bash
git clone -b tradephilouhawi https://github.com/pik-piam/ATLAS-Trade.git
cd ATLAS-Trade
```

### 3. Install Dependencies

Install all dependencies (including development dependencies) using pixi:

```bash
pixi install
```

This creates a pixi environment with all required packages resolved from `pyproject.toml` / locked in `pixi.lock`.

### 4. Activate the Environment

To activate the pixi environment:

```bash
pixi shell
```

This will start a new shell with the environment activated. Alternatively, you can run commands directly in the environment:

```bash
pixi run python run/run_future_scenarios.py
```

---

## Steps for Parameter Calibration

Before running future projections, you must first generate the parameter caches.

#### 1. Calibration

The calibration script computes parameters for all years (1995-2024):

```Python
python run/run_history_calibration.py
```

Also accepts `--region-set {REMIND,ATLAS}` (default: `REMIND`) — see [Region Set](#region-set)
below. Under `ATLAS`, diagnostic plots go to `calibration_ATLAS`/`comparison_ATLAS`-suffixed
output folders so they don't overwrite REMIND's.

Also accepts `--good {steel,plastics}` (default: `steel`) — see [Traded Good](#traded-good)
below. `--good plastics` calibrates the primary-plastics composite good and writes to
`calibration_plastics`-suffixed folders.

#### 2. Validation

 The validation script creates the cache file that `run_future_scenarios.py` requires.

```Python
python run/run_history_validation.py
```

Also accepts `--region-set {REMIND,ATLAS}` — **must match** whichever `--region-set` you plan
to pass to `run_future_scenarios.py`/`run_climate_club.py` later, since each region set gets
its own cache file (`full_results_cache.pkl` under `validation/` for REMIND;
`full_results_cache_ATLAS.pkl` under `validation_ATLAS/` for ATLAS) so the two never collide
or silently overwrite each other.

Also accepts `--good {steel,plastics}`, which likewise gets its own folder
(`validation_plastics/`) and cache, and must match the `--good` passed to
`run_future_scenarios.py` later. The cache records which good it was built for, so a mismatch
prints a warning.

Also accepts `--elasticity-profile <name>` (default: `default`) for **elasticity sensitivity runs**.
The calibrated shares (`alpha`, `PM0`, `theta_ces`, `PDC0`, `theta_cet`) are backed out from base-year
data *conditional on* `sigma_imp`/`sigma_dom`/`sigma_exp`. A sensitivity run at a different sigma that
reused the default shares would not reproduce the benchmark, so its result would mix the behavioural
response with a benchmark break. Run validation once per profile that changes one of those three
elasticities (`sigma_imp_4/6/10`, `sigma_dom_2.5/3.8/4.5`), then pass the same `--elasticity-profile` to
`run_future_scenarios.py`/`run_climate_club.py`; they pick up the matching cache from
`validation__<profile>/` (with `--region-set ATLAS`: `validation_ATLAS__<profile>/`) and warn if the
cache was calibrated at different elasticities. Profiles that only change `sigma_tech`, `eta_s` or `eps_d`
don't enter the calibration and reuse the default cache (running validation for them is a no-op).
The two flags combine: `--good plastics --elasticity-profile sigma_dom_5.5` writes to
`validation_plastics__sigma_dom_5.5/`. The valid profiles depend on the good
(`ELASTICITY_PROFILES_BY_GOOD` in `config/model_settings.py`).

---

## Model usage

After having computed the parameters (`run_history_calibration.py`) and created the parameter cache (`run_history_validation.py`), you can run the model.

But **CAUTION: The model has a set of CLI switches with which you can configure the model run as you deem fit (see below).** Make use of them to set up the model you like to have.

Most generally, you can run the model with:

```Python
python run/run_future_scenarios.py
```

**This will run the default CLI setup:**

```Python
python run_future_scenarios.py --run-model both --alpha-green historic --projection-years 2035,2040,2050 --co2price all --green-grey-share-mode equal --export-subsidy False --export-subsidy-pct 1.0 --calib-year 2022 --scenario-PkBudg 1000 --all
```

---

## Model Variants

The solver ([src/core_equation.py](../src/core_equation.py)) implements three model formulations, documented in detail in [docs/model_documentation.md](model_documentation.md):

| Variant                                                     | Function                        | Reached via                                | Status                                                 |
| ------------------------------------------------------------ | -------------------------------- | -------------------------------------------- | -------------------------------------------------------- |
| Single-technology Armington-CES (aggregate only)            | `_solve_trade_model_no_cet_legacy` | `--run-model single-res` / `single-fossil` / `single-scrap` | Legacy / backward-compatibility                        |
| Armington-CES with per-technology CES Nesting (2-tech green/grey, or 3-tech green/grey/scrap) | `_solve_trade_model_no_cet`        | `--run-model green-grey` (or `both`); `--run-model green-grey-scrap` for 3-tech       | **Primary / recommended** for future projections |
| CET (Constant Elasticity of Transformation)                 | `_solve_trade_model_cet`           | `MODEL_VARIANT_DEFAULT = "cet"` in `config/model_settings.py` | **Deprecated** — kept for backward compatibility only |

`MODEL_VARIANT_DEFAULT` in [config/model_settings.py](../config/model_settings.py) selects between `"no_cet"` (recommended) and `"cet"` (deprecated) — it is not exposed as a CLI switch, so switching to the deprecated CET variant means editing that file directly.

Within `no_cet`, the `green_grey_nest` driver (set internally based on `--run-model`) controls whether technologies are split:

- `"ces"` — per-technology CES nesting with independent supply and demand: fossil vs RES (2-tech) for `--run-model green-grey`/`both`, or fossil vs RES vs scrap (3-tech) for `--run-model green-grey-scrap`. Which technologies are active is driven by `drivers["supply_curves_by_tech"]`'s keys, not hardcoded.
- `"none"`/`"original"`/`"legacy"` — aggregate-only, single-technology mode. Used for `--run-model single-res`/`single-fossil`/`single-scrap`, and for historical validation runs.

### Model Selection Guide

| Use case                          | Recommended variant | Nesting mode |
| ---------------------------------- | -------------------- | -------------- |
| Historical validation             | `no_cet`           | `none`      |
| Future projections (multi-tech)   | `no_cet`           | `ces`       |
| Single-technology runs            | `no_cet` (legacy path via `_no_cet_legacy`) | `none`      |
| Elasticity-profile sensitivity (`sigma_dom`/`sigma_imp`/`sigma_tech`) | `no_cet`           | `ces`       |

---

## CLI Options for the model (in run_future_scenarios.py)

#### Traded Good

| Switch     | Default   | Options                | Description                   |
| ---------- | --------- | ---------------------- | ----------------------------- |
| `--good` | `steel` | `steel`, `plastics` | Which traded good to project. |

`--good plastics` projects the primary-plastics composite good (UNEP NGP primary HS codes). It
needs a plastics validation cache first (`run_history_validation.py --good plastics`) and differs
from steel in four ways:

- **Demand** comes from the A_6c remind-mfa fabrication file, used directly (no REMIND
  technology-share multiplication), under a single `Baseline` scenario — so `--scenario-PkBudg`
  has no effect.
- **Supply** is isoelastic: no fitted cost curves exist, so each region's supply is anchored at
  its calibrated base-year (price, quantity) point with elasticity `eta_s`. `--grey-supply-source`
  is therefore ignored.
- **No technology split**: the green/grey CES nest is collapsed to one technology, so
  `--run-model` must be `green-grey` and `--green-grey-share-mode` must be `single-fossil`
  (the default for plastics) or `single-RES`.
- **No carbon pricing**: requires `--co2price none`, because the A_7 CO2 intensities are
  steel-specific. See "Plastics Good" in [model_documentation.md](model_documentation.md).

Plastics requires `--region-set REMIND` (its production/demand inputs exist only at H12
resolution) and writes to its own `outputs/<variant>/future_plastics/` tree, with `_good-plastics`
appended to the cache key, so steel and plastics results never collide. 

#### Region Set

| Switch            | Default  | Options            | Description                                                                                                  |
| ----------------- | -------- | ------------------- | -------------------------------------------------------------------------------------------------------------- |
| `--region-set`  | `REMIND` | `REMIND`, `ATLAS` | Region taxonomy to run against: REMIND's 12-region (H12) mapping, or ATLAS's 27-region mapping.               |

**Must match** the `--region-set` used when the calibration cache being loaded (via
`run_history_validation.py`) was built — see [Steps for Parameter Calibration](#steps-for-parameter-calibration)
above. If they don't match, the run prints a warning and tells you to re-run
`run_history_validation.py` with the right `--region-set`.

Two things to know before running with `--region-set ATLAS`:

- `--green-grey-share-mode shares` is fully supported: ATLAS's DRI-share data is mirrored from
  each region's designated REMIND parent (e.g. `KOR` mirrors `JPN`, `TUR` mirrors `NEU`) — see
  [docs/atlas_region_expansion_plan.md](atlas_region_expansion_plan.md) for the full mapping
  and rationale.
- The default `--grey-supply-source` is `steel_iq`, which has full ATLAS coverage (27 of 27
  regions, including `CAM`). The `gsct-YYYY` sources only have grey/fossil supply-curve
  coverage for 12 non-H12 ATLAS region codes — see below.

#### Grey/Fossil Supply-Curve Source

| Switch                     | Default      | Options                                    | Description                                                                                          |
| --------------------------- | ------------ | -------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `--grey-supply-source`   | `steel_iq` | `steel_iq`, `steel_iq-<scenario>`, `gsct-2015` … `gsct-2021` | Grey/fossil steel supply-curve data source: the Steel-IQ fit (route group depends on `--run-model`: `combined` for 2-tech, `fossil_unabated` for the 3-tech `green-grey-scrap` bundle; `steel_iq` is the `baseline_2026` track), a Steel-IQ input-cost sensitivity scenario `steel_iq-<scenario>` (same files and route-group logic, also usable with scrap), or a specific year of the Transition Zero GSCT fit (no scrap-EAF equivalent). |

**Steel-IQ sensitivity scenarios** (`steel_iq-<scenario>`): the `A_11d` files carry, next to
`baseline_2026`, iron-ore and coking-coal price-shock scenarios. Use them via e.g.
`--grey-supply-source steel_iq-iron_ore_up10`; the source is part of the cache key, so runs
never overwrite each other.

Each scenario has fits for 2030–2050, like the baseline, so a projection year is matched to its
own fit year and the difference to the baseline isolates the price shock. Available scenarios
(`STEEL_IQ_SCENARIOS` in `config/model_settings.py`):

- iron-ore ladder: `iron_ore_up5`, `iron_ore_up10`, `iron_ore_up15`, `iron_ore_up37_5`,
  `iron_ore_up50`
- coking-coal-and-coal ladder: `coking_coal_and_coal_up10/20/30/50/75/100`
- six paired shocks: `combined_iron5_coal10`, `combined_iron10_coal20`,
  `combined_iron15_coal30`, `combined_iron25_coal50`, `combined_iron37_5_coal75`,
  `combined_iron50_coal100`

These are also what the `--mode sensitivity` reports sweep (`GREY_SUPPLY_SWEEP_SOURCES`; one
extra cached run per entry, so trim it there if 17 is more than you need). The list is
hard-coded and checked against the data by `tests/test_grey_supply_scenarios.py` -- re-run
that test after regenerating `A_11d`. Scenarios in the files that only carry a single
"baseline"-year snapshot (e.g. `baseline_2035`) are deliberately not selectable.

See [Region Set](#region-set) above for ATLAS-specific coverage caveats.

| Switch          | Default  | Options                                                     | Description                                                                                      |
| --------------- | -------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `--run-model` | `both` | `green-grey`, `green-grey-scrap`, `single-res`, `single-fossil`, `single-scrap`, `both` | Run the 2-tech green-grey model, the 3-tech green-grey-scrap model, a single-tech model, or `both` (green-grey + single-res + single-fossil -- green-grey-scrap/single-scrap require explicit selection). Each bundle writes to its own `outputs/<variant>/future/<bundle>/` folder. |

#### Execution Stages

| Switch            | Default         | Options | Description                                            |
| ----------------- | --------------- | ------- | ------------------------------------------------------ |
| (no flag)         | Runs all stages | -       | Default behavior when no stage flags are specified     |
| `--all`         | Runs all stages | -       | Explicitly run model, sensitivity, and visualization   |
| `--model`       | Runs all stages | -       | Run only the model stage                               |
| `--sensitivity` | Runs all stages | -       | Run model and the single-tech elasticity sensitivity sweep (single-res/single-fossil only — green-grey has no in-model sweep; see [Understanding Outputs](#understanding-outputs)) |
| `--viz`         | Runs all stages | -       | Run only visualization stage (requires existing cache) |

#### Calibration Year

The calibration year can be adjusted according to changing assumptions and preferences with regard to the year / 3-year average the parameters are calibrated to. It can be a year / average between 1995-2024.

The default is **2022** (`FUTURE_BASE_CALIB_YEAR` in [config/model_settings.py](../config/model_settings.py)) — the most recent year where all input datasets (production, trade flows, transport and trade costs) are complete, and the recommended year for future-projection analysis.

| Switch           | Default  | Options                                               | Description                                                                                                              |
| ---------------- | -------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `--calib-year` | `2022` | `<year>`, `base`, `average`, `average-<year>` | Specific year (1995-2024, default 2022), `VALID_BASE_YEAR` (2015), most recent smoothed params, or smoothed params for specific year |

##### Examples

- `--calib-year 2022`: Use raw calibrated parameters from year 2022 (`FUTURE_BASE_CALIB_YEAR`) — default behavior
- `--calib-year 2020`: Use raw calibrated parameters from year 2020
- `--calib-year base`: Use `VALID_BASE_YEAR` (2015) — this is the calibration/validation-range anchor used by `run_history_calibration.py`/`run_history_validation.py`, not the recommended year for projections; use it only if you specifically need the validation baseline
- `--calib-year average`: Use 3-year smoothed parameters ending at `VALID_YEAR_MAX` (2024)
- `--calib-year average-2020`: Use 3-year smoothed parameters ending at year 2020

> **Note:** `run/analyze_policy_sensitivity.py`, `run/visualize_calib_year_trade_sweep.py`, and `src/viz_resource_shuffling.py` (not `run_future_scenarios.py`) each have their own `--base-calib-year` CLI switch for their reference/central run, but all of them default to the same `FUTURE_BASE_CALIB_YEAR` constant in [config/model_settings.py](../config/model_settings.py), so they can't drift apart from each other or from the `run_future_scenarios.py` default above.

#### Projection Years

It is suggested to run one year (e.g. detailing 2035) alone, as this saves compute time. Moreover, this is a static model, and so comparing results across different times offers limited insights.

| Switch                 | Default                 | Options                       | Description                                                                   |
| ---------------------- | ----------------------- | ----------------------------- | ----------------------------------------------------------------------------- |
| `--projection-years` | `2035,2040,2050` | Comma-separated list of years | Years to use for projections and sensitivity sweeps (e.g.,`2030,2040,2050`) |

Examples

- `--projection-years 2035`: Uses 2035 as the projection year.

#### Carbon Pricing

| Switch         | Default | Options                                   | Description                                                                        |
| -------------- | ------- | ----------------------------------------- | ---------------------------------------------------------------------------------- |
| `--co2price` | `all` | `all`, `cbam`, `domestic`, `none` | Run all three CO2 price configs, only CBAM+CO2, only domestic CO2, or no CO2 price |
| `--co2-int-src` | `steel-iq` | `steel-iq`, `remind` | CO2 intensities (emission factors) for carbon tax/CBAM/export subsidy: Steel-IQ intensities matching each technology's supply curve (route group and Steel-IQ scenario, 2026 values), or the older REMIND-share-weighted A_7 intensities. Non-default runs get a `_co2int-remind` cache-key suffix. See [model_documentation.md](model_documentation.md#emission-factors-co2-intensities). |
| `--cbam-basis` | `tech` | `tech`, `import_mix`, `production_mix` | Emission intensity the CBAM and export rebate are charged on: each technology its own (RES exempt); the average of the exporter's shipments to the importer; or the average of the exporter's production. Averaged bases apply one charge per tonne to every technology (RES included) and are solved inside the model. Green-grey(-scrap) runs only. Non-default runs get a `_cbam-imp` / `_cbam-prod` cache-key suffix, so pass the same flag to `--viz` and the `viz_*` CLIs. See [model_documentation.md](model_documentation.md#cbam-basis---cbam-basis). |
| `--cbam-import-weight` | `0` | float in [0, 1] | With `--cbam-basis tech`: share `W` of the import-average CBAM in a blend with the per-tech one -- every tonne of good e from i to j pays `gap * [(1-W) * ef_e,i + W * ef_imp,ij]`, the export rebate blended alike (`0` = per tech, `1` = `import_mix`). Non-zero weights get a `_cbam-impw<pct>` cache-key suffix. Sweep and diagnostics: `run/run_cbam_mix_sweep.py`, then `run/plot_cbam_mix_sweep.py`. |
| `--cbam-rebate-import-weight` | same as `--cbam-import-weight` | float in [0, 1] | The export rebate's own import-average weight `W_R`: rebate = `rgap * [(1-W_R) * ef_e,i + W_R * ef_imp,ij]`. A value different from the CBAM weight adds `_cbam-impw<pct>-rbw<pct>` to the cache key. Grid sweep: `run/run_cbam_mix_sweep.py --rebate-weights ...`. |

**How carbon pricing works** (additive per-unit cost; verified against [src/policy.py](../src/policy.py), which matches [docs/model_documentation.md](model_documentation.md)'s formulation):

- **Carbon tax**: `carbon_price_dict[region] = emission_factor[region] * carbon_price[region]` (EUR/t steel). Applied only to fossil production — RES/HBI steel always has `carbon_price_tech["RES", i] = 0`. Added to both the supply price and the domestic price: `psc_e[e,i] = exp_supply_curve(...) + carbon_price_tech[e,i]`, then `pd_e[e,i] = psc_e[e,i] + carbon_price_tech[e,i]`.
- **Emission factors**: by default (`--co2-int-src steel-iq`) the Steel-IQ intensity of the same route group as the technology's supply curve — fossil `combined` (green-grey, single-fossil) or `fossil_unabated` (green-grey-scrap), scrap `scrap_eaf` — and of the same Steel-IQ scenario as `--grey-supply-source`. Single-tech runs price each technology on its own basis: single-scrap uses the scrap intensity, and single-RES is carbon-exempt.
- **CBAM** (bilateral border adjustment): `cbam[i,j] = emission_factor[i] * max(0, carbon_price[j] - carbon_price[i])`, with `carbon_price` in EUR/tCO2, applied to imports from an origin `i` with a lower carbon price than the destination `j`. CBAM is only ever computed when carbon tax is also enabled — there's no "CBAM without carbon tax" combination, which is why `--co2price` only exposes `all`/`cbam`/`domestic`/`none`, not a CBAM-only toggle.

#### Export Subsidy

| Switch                   | Default   | Options             | Description                                                                                                                                                                                                                                              |
| ------------------------ | --------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--export-subsidy`     | `False` | `True`, `False` | Enable/disable export subsidy for fossil steel from CO2-pricing regions. NOTE: only if`--export-subsidy` is mentioned as CLI switch, an export-subsidy is applied. The argument`--export-subsidy True` or `--export-subsidy False` are incorrect |
| `--export-subsidy-pct` | `1.0`   | Float value         | Percentage of carbon price to use as export subsidy (1.0 = 100%)                                                                                                                                                                                         |

Formula (same `carbon_price_dict` as above): for regions with `carbon_price_dict[region] > 0`, `export_subsidy[region] = carbon_price_dict[region] * export_subsidy_pct`; otherwise `0`.

#### Carbon-Policy Coalition

| Switch          | Default | Options                    | Description |
| --------------- | ------- | -------------------------- | ----------- |
| `--coalition` | none    | Region codes, space-separated | Regions that join EUR's carbon-policy regime, e.g. `--coalition NEU CAZ JPN`. |

Each listed region adopts EUR's CO2 price (EUR/tCO2) for every projection year. All instruments are built from that price, so a member is fully integrated:
- it pays the domestic carbon cost (its own emission factor times EUR's price);
- it charges CBAM on imports from less-priced regions;
- with `--export-subsidy`, it rebates exports to less-priced regions.

There is no CBAM or rebate between members and EUR, because their price gap is zero. `--co2price` still applies: `none` switches everything off, and `domestic` keeps only the domestic cost. Works under both `--region-set REMIND` and `ATLAS`. Unknown codes are rejected, and `EUR` itself is ignored.

The members are added to the cache key as `_coal-` plus their two-letter codes, sorted (e.g. `--coalition NEU CAZ` gives `_coal-CA-NE`). A code whose first two letters are shared with another region keeps its full code (ATLAS: CAM/CAN, SAF/SAM). More than 6 members become `_coal<n>-<hash>` to stay under Windows' path-length limit. `--viz` needs the same `--coalition` as the run that produced the cache.

#### Green/Grey Steel Configuration

The model supports data-driven green/grey steel production shares using DRI_Share values from `A_7_CBAM_merged.parquet` (`A_7_CBAM_merged_ATLAS.parquet` under `--region-set ATLAS`). This replaces the fixed 0.5 RES share with scenario/year/region-specific values. For any year before 2050, however, the DRI share is so insignificant, that it does not allow for a robust analysis of the shifts in trade.

| Switch                      | Default      | Options                                      | Description                                                       |
| --------------------------- | ------------ | -------------------------------------------- | ----------------------------------------------------------------- |
| `--alpha-green`           | `historic` | `historic`, `homogenous`/`homogeneous` | Use historic alpha values or homogeneous alpha across all regions |
| `--green-grey-share-mode` | `equal`    | `equal`, `shares`, `single-RES`, `single-fossil`, `single-scrap` | Split demand equally among active technologies, or use A_5b's DRI_Share/BF_BOF_Share/SCRAP_Share data; `single-*` pins one technology's share to 1.0 |

#### PKBudg Scenario Selection

The model supports running different REMIND PKBudg scenarios (PkBudg650 and PkBudg1000) to analyze steel trade under different carbon budget constraints.

| Switch                | Default  | Options                     | Description                                            |
| --------------------- | -------- | --------------------------- | ------------------------------------------------------ |
| `--scenario-PkBudg` | `1000` | `650`, `1000`, `both` | Run only PkBudg650, only PkBudg1000, or both scenarios |

##### Examples

- `--scenario-PkBudg 1000`: Run only PkBudg1000 scenario (default, faster execution)
- `--scenario-PkBudg 650`: Run only PkBudg650 scenario
- `--scenario-PkBudg both`: Run both PkBudg650 and PkBudg1000 scenarios

#### Default CLI setup

`python run_future_scenarios.py --run-model both --alpha-green historic --projection-years 2035,2040,2050 --co2price all --green-grey-share-mode equal --export-subsidy False --export-subsidy-pct 1.0 --calib-year 2022 --scenario-PkBudg 1000 --all`

---

## Common Workflows

### Workflow 1: Quick Model Test (2–5 minutes)

```powershell
python run/run_future_scenarios.py --run-model green-grey --model
```

Produces the pickle cache and Excel summary only — no figures (skips the time-consuming visualization stage).

### Workflow 1b: Plastics Projection

```powershell
python run/run_history_validation.py --good plastics
python run/run_future_scenarios.py --good plastics --co2price none --model
```

The first command builds the plastics parameter cache; the second projects plastics trade
(`--run-model green-grey` and `--green-grey-share-mode single-fossil` are the plastics defaults).
Vary the supply elasticity with `--elasticity-profile eta_s_1.0` / `eta_s_3.0`.

### Workflow 2: Full Analysis (15–30 minutes)

```powershell
python run/run_future_scenarios.py --run-model green-grey
```

Produces model results (cache + Excel), the complete figure set, and diagnostic outputs. (The `--run-model green-grey` selection above has no in-model sensitivity sweep; pass `--run-model single-res`/`single-fossil`/`both` for the single-tech elasticity sweep, or see [Understanding Outputs](#understanding-outputs) for the green-grey calib-year/elasticity-profile sweep tools.)

### Workflow 3: Replot Only (1–2 minutes)

After modifying `src/viz_projection.py`, regenerate figures without re-running the solver:

```powershell
python run/run_future_scenarios.py --run-model green-grey --viz
```

This loads the cached results for your **exact** CLI configuration and regenerates figures from them. It must be run with the same `--calib-year`, `--co2price`, `--alpha-green`, `--green-grey-share-mode`, `--scenario-PkBudg`, export-subsidy flags, and elasticity profile as the run that produced the cache — see [Understanding Outputs](#understanding-outputs) for why, and [Troubleshooting](#troubleshooting) if it can't find one.

### Workflow 4: Compare Technologies

```powershell
# 2-tech model (RES and fossil together)
python run/run_future_scenarios.py --run-model green-grey --model

# 3-tech model (RES, fossil, and scrap-EAF together)
python run/run_future_scenarios.py --run-model green-grey-scrap --model

# Single-tech models separately, for comparison
python run/run_future_scenarios.py --run-model single-res --model
python run/run_future_scenarios.py --run-model single-fossil --model
python run/run_future_scenarios.py --run-model single-scrap --model
```

Each command writes to its own `outputs/<variant>/future/<bundle>/` folder (`green_grey`,
`green_grey_scrap`, `single_tech`), so results from every configuration accumulate side by
side rather than overwriting each other.

Multi-tech results land in `outputs/output_no_cet/future/green_grey/cache/`; single-tech results in `outputs/output_no_cet/future/single_tech/cache/` (result keys prefixed `..._SINGLE_RES` / `..._SINGLE_fossil`).

---

## Understanding Outputs

For the default `no_cet` variant, everything is written under `outputs/output_no_cet/future/`:

```
outputs/output_no_cet/future/
├── green_grey/
│   └── cache/
│       ├── future_results_cache_<cache_key>.pkl
│       ├── future_projections_summary_green_grey.xlsx  # only with --excel (off by default)
│       └── <cache_key[:40]>_<hash8>/          # one folder per configuration, holds that run's figures
│           └── *.png
└── single_tech/
    ├── cache/                                  # same pattern, bundle_name="single_tech"
    └── sensitivity_diagnostics_single_tech-<years>.pkl / .csv   # only with --sensitivity
outputs/run_manifest.csv                         # append-only log of every run's full configuration
```

Green-grey has no in-model sensitivity sweep or diagnostics file — for green-grey sensitivity, generate caches at several `--calib-year`/`--elasticity-profile` values (run `run_history_validation.py --elasticity-profile <name>` first for each `sigma_imp`/`sigma_dom` profile, see [Validation](#2-validation)) and compare them with `run/analyze_policy_sensitivity.py` or `src/viz_carbon_accounting.py`/`src/viz_resource_shuffling.py --mode sensitivity` (see [docs/viz_cli_guide.md](viz_cli_guide.md)).

### Cache file (`.pkl`)

The cache filename is **deterministic and configuration-specific** — built from every CLI switch that affects results: `--run-model`, `--co2price`, `--alpha-green`, `--green-grey-share-mode`, export-subsidy state, `--scenario-PkBudg`, projection years, `--calib-year`, the resolved `sigma_dom`/`sigma_imp`/`sigma_tech` elasticity values, `--co2price-bound`, `--grey-supply-source`, and `--region-set`. The latter two are **always** present in the filename (never omitted for being "the default"), specifically so a cache's data source stays legible even after `GREY_SUPPLY_SOURCE_DEFAULT`/`REGION_SET` themselves change in a later version of the code. Example:

`future_results_cache_green-grey_cbam_historic_dri_noexportsidy_1000_2050_calib-base_sdom2.5_simp6.0_stech6.0_bound-MID_grey-steel_iq_region-REMIND.pkl`

Re-running with **identical** settings overwrites the same file rather than creating a new one — intentional, so unchanged configurations don't accumulate duplicate caches. Every value used to build the filename is also stored inside the pickle itself, in a `meta` dict (`{"scenarios_dfs": ..., "sensitivity_results": ..., "meta": {...}}`), along with a run timestamp and git commit hash — so full provenance for any cache file is always recoverable by opening it, without having to decode the filename.

### Figures

The figures folder for a run is derived from the same cache key: truncated to 40 characters plus an 8-character hash of the full key (to stay under Windows' `MAX_PATH`). Figures are saved **flat** inside this folder — there are no `figures_total/`/`figures_green/`/`figures_grey/` subfolders. Technology-specific figures are instead distinguished by filename suffix: `_total`, `_green`, `_grey` (e.g. `Scenarios_Steel_Supply_Trends_green.png`). The full cache key behind any figures folder is always recoverable from the pickle's `meta["cache_key"]` or from `run_manifest.csv`.

### Excel summary

Off by default — pass `--excel` to write it. Unlike the cache and figures, the Excel summary filename is **not** parameterized by configuration — it is always `future_projections_summary_<bundle_name>.xlsx` (e.g. `future_projections_summary_green_grey.xlsx`), so it would be **overwritten every time you run that bundle**, regardless of which CLI switches you used. Since everything in it is reconstructible from the (configuration-keyed) `.pkl` cache, prefer `--viz` to regenerate figures for a specific run rather than relying on this file. If you do use `--excel` and need to keep output from more than one configuration, copy the file out before rerunning with different settings.

### Region diagnostics (per-region CO2 emissions)

`run_future_scenarios.py` no longer writes a `region_diagnostics.csv` (it was a fixed, non-configuration-keyed filename that every run silently overwrote). The same per-region CO2 data is reconstructed on demand from the `.pkl` cache via `viz_carbon_accounting.build_region_diagnostics_from_cache()` — this is what `python src/viz_carbon_accounting.py` (default `--mode single`) now uses automatically, picking the most recently modified `future_results_cache_*.pkl` if `--input` isn't given.

### `outputs/run_manifest.csv`

Append-only CSV, one row per run, recording: `timestamp`, `cache_key`, `bundle_name`, `calib_year`, `elasticity_profile`, `elasticities`, `alpha_green`, `co2price_mode`, `green_grey_share_mode`, `grey_supply_source`, `scenario_pkbudg`, `projection_years`, `export_subsidy`, `export_subsidy_pct`, `run_model`, `git_commit`, `cache_path`, `figures_dir`. Use it to find or compare past runs without opening every pickle.

---

## Troubleshooting

### Excel file cannot be written

**Cause**: File is open in another application (Excel, LibreOffice). The write raises `PermissionError`, which is caught — the run continues, prints a warning, and skips the Excel write rather than failing outright.

### `--viz` raises `FileNotFoundError` / figures don't regenerate

**Cause**: Under the current cache-key scheme (see [Understanding Outputs](#understanding-outputs)), `--viz` looks for a cache file matching your **exact** CLI configuration. If any switch (`--calib-year`, `--co2price`, `--alpha-green`, `--green-grey-share-mode`, `--scenario-PkBudg`, export-subsidy flags, or elasticity profile) differs from the run that produced the cache, `--viz` will not find it — even if a cache exists for a *different* configuration.

**Diagnosis**: The error message lists every cache file actually present in the bundle directory, plus which switches to check.

**Fix**: Either match your CLI switches to an existing cache, or regenerate one: `python run/run_future_scenarios.py --run-model green-grey --model` (with the switches you want), then `--viz`.
