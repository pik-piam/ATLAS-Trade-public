# ATLAS-Trade: User Guide

How to install and run the ATLAS-Trade model: an Armington-CES trade model for green and grey
steel (and for primary plastics), solved as a mixed complementarity problem with GAMSPy.

The workflow has three steps, all run from the repository root:

1. **Calibrate and validate** against historical data (`run/run_history_calibration.py`,
   `run/run_history_validation.py`). Validation writes the calibration cache the projections
   load.
2. **Project** future trade, production and prices (`run/run_future_scenarios.py`).
3. **Analyse** the saved runs with the plotting scripts (see [Plotting and analysis](#plotting-and-analysis)
   and the [Visualization CLI Guide](viz_cli_guide.md)).

---

## Prerequisites

- **[Pixi](https://pixi.sh)** is the only supported package manager. It reads its configuration
  from `[tool.pixi.*]` in `pyproject.toml` and installs Python 3.11 itself.
- **A GAMS license.** The solver is built on [GAMSPy](https://gamspy.readthedocs.io/) and the
  PATH solver; without a license, model runs fail or hit the demo size limits.
- **Model input data** in `data/model_inputs/`. They are not part of this repository; they are
  produced by [ATLAS-Trade_data-pipeline](https://github.com/pik-piam/ATLAS-Trade_data-pipeline-public),
  which writes them there. `data/model_inputs/` is git-ignored.

## Installation

```bash
git clone https://github.com/pik-piam/ATLAS-Trade-public.git
cd ATLAS-Trade-public
pixi install
```

Run scripts either inside `pixi shell` or with `pixi run python <script>`. The examples below
use plain `python` and assume an activated `pixi shell`.

The test suite and linters are in the `dev` environment:

```bash
pixi run -e dev python -m pytest
```

Several tests read `data/model_inputs/` and need the model inputs in place; some of them also
need a GAMS license. The environments are declared for Windows, Linux and macOS; only Windows
has been tested end to end.

---

## 1. Calibration and validation

### Calibration plots

```bash
python run/run_history_calibration.py
```

Calibrates the Armington share parameters for every year from 1995 to 2024 (and their 3-year
rolling average) and saves plots of them, as a check of parameter stability. It writes to
`outputs/output_no_cet/calibration/`. This step is optional: the projections read the cache
from the validation step.

### Validation (required before projections)

```bash
python run/run_history_validation.py
```

Calibrates the parameters for 2015-2024, solves each historical year with the 2015 parameters
in the aggregate (single-good) model, compares the result with observed trade, production and
prices, and saves validation plots and the calibration cache
`outputs/output_no_cet/validation/full_results_cache.pkl`.

Both scripts take the same three options, and the projection must use the same values:

| Switch | Default | Options | Description |
|---|---|---|---|
| `--good` | `steel` | `steel`, `plastics` | Traded good. Plastics writes to `..._plastics` folders. |
| `--region-set` | `REMIND` | `REMIND`, `ATLAS` | REMIND's 12 regions (H12) or ATLAS's 27 regions. ATLAS writes to `..._ATLAS` folders. Plastics requires `REMIND`. |
| `--elasticity-profile` | `default` | see [Elasticity profiles](#elasticity-profiles) | Validation only. Profiles that change `sigma_imp` or `sigma_dom` need their own calibration and write to `validation__<profile>/`. |

The calibrated shares depend on `sigma_imp` and `sigma_dom`. A sensitivity run with different
values on the default calibration would not reproduce the base year, so run validation once per
profile that changes one of them, then pass the same `--elasticity-profile` to the projection.
Profiles that only change `sigma_tech`, `eta_s` or `eps_d` reuse the default cache.

---

## 2. Projections

```bash
python run/run_future_scenarios.py
```

With no options this runs the 2-tech steel model (`--run-model green-grey`) for 2035, 2040 and
2050, without CO2 price, with a domestic CO2 price and with a CBAM, and then draws the figures.
Every option that changes results is part of the cache filename, so runs with different options
are stored side by side.

### Common runs

```bash
# 2-tech steel model (fossil vs green), model only
python run/run_future_scenarios.py --model

# 3-tech steel model (fossil vs green vs scrap-EAF), with the export rebate
python run/run_future_scenarios.py --run-model green-grey-scrap --export-subsidy --model

# MIC3: fossil steel only, EUR plant costs shifted by the MIC3 policy track
python run/run_future_scenarios.py --green-grey-share-mode single-fossil \
    --grey-supply-source steel_iq-mic3_policy --model

# Plastics (validation must have run with --good plastics)
python run/run_future_scenarios.py --good plastics --co2price none --model

# Redraw the figures of an existing run (same options as the run, plus --viz)
python run/run_future_scenarios.py --model --viz
python run/run_future_scenarios.py --viz
```

### Model and technologies

| Switch | Default | Options | Description |
|---|---|---|---|
| `--good` | `steel` | `steel`, `plastics` | Traded good (see [Plastics](#plastics)). |
| `--run-model` | `green-grey` | `green-grey`, `green-grey-scrap` | 2-tech (fossil, RES) or 3-tech (fossil, RES, scrap-EAF) model. In the 2-tech model the fossil curve is the Steel-IQ `combined` route group (blast furnace and scrap-EAF together); in the 3-tech model it is `fossil_unabated` and scrap gets its own `scrap_eaf` curve. |
| `--green-grey-share-mode` | `equal` (steel), `single-fossil` (plastics) | `equal`, `shares`, `single-RES`, `single-fossil`, `single-scrap` | Technology demand shares: equal split, REMIND route shares from A_5b, or the whole demand on one technology. `single-scrap` needs `green-grey-scrap`. |
| `--alpha-green` | `historic` | `historic`, `homogeneous` | Import-origin shares of green steel: the calibrated ones, or equal shares across origins. |
| `--scrap-cap` / `--no-scrap-cap` | on | | Global cap on scrap-EAF output from REMIND-MFA scrap availability (A_6d). 3-tech model only; capped runs carry `_scap` in the cache key. |

With `single-fossil`, the CES nest is collapsed to one technology but the model is otherwise
the same. Steel single-fossil runs use the Steel-IQ `total` curve (`_gtot` in the cache key),
which covers all of REMIND's production rather than only the non-DRI part.

### Supply curves

| Switch | Default | Description |
|---|---|---|
| `--grey-supply-source` | `steel_iq` | Fossil (and scrap) supply curves. See below. |
| `--region-set` | `REMIND` | Must match the validation cache. |

Sources for `--grey-supply-source`:

- `steel_iq`: the Steel-IQ plant-cost fits, `baseline_2026` track, with fits for 2030-2050.
  Each projection year uses the nearest fit year.
- `steel_iq-mic3_baseline`, `steel_iq-mic3_policy`, `steel_iq-mic3_policy_notrend`: the
  `baseline_2026` curves with EUR's plant costs shifted in parallel by the MIC3 (FORECAST
  industry model) cost changes: the baseline trend, trend plus policy effect, or the policy
  effect only. All other regions are unchanged, and the CO2 intensities are the
  `baseline_2026` ones. MIC3's costs include its own route switches, so the shifted fossil
  curve stands for all EUR steel: use these with `--green-grey-share-mode single-fossil`.
- `steel_iq-<scenario>`: input-cost sensitivity tracks of the same files: iron-ore
  (`iron_ore_up5` ... `iron_ore_up50`), coking-coal and coal (`coking_coal_and_coal_up10` ...
  `_up100`), paired shocks (`combined_iron5_coal10` ... `combined_iron50_coal100`) and
  minimum-utilisation tracks (`baseline_2026_mu_75`, `_mu_85`, `_mu_95`). The list is
  `STEEL_IQ_SCENARIOS` in `config/model_settings.py`.
- `steel_iq-mu75`, `-mu85`, `-mu95`, `-recon`, `-mu85r`: earlier separate fit files, kept for
  comparison with older runs.
- `gsct-2015` ... `gsct-2021`: Transition Zero GSCT fits for one year (no scrap-EAF curve;
  under ATLAS they cover only 12 regions).

Green steel (RES) always uses the TRACE supply curves (A_10a).

### Carbon policy

| Switch | Default | Options | Description |
|---|---|---|---|
| `--co2price` | `all` | `all`, `cbam`, `domestic`, `none` | `all` runs three configurations: no CO2 price, domestic CO2 price, and CO2 price with CBAM. The others run one of them. |
| `--co2price-bound` | `MID` | `LOW`, `MID`, `HIGH`, `MAX` | EU ETS price trajectory (A_8). |
| `--export-subsidy` | off | flag | Also run each CO2-price configuration with an export rebate for EUR's fossil exports to lower-priced regions. |
| `--export-subsidy-pct` | `1.0` | float | Share of the CO2-price gap refunded by the rebate. |
| `--cbam-basis` | `tech` | `tech`, `import_mix`, `production_mix` | Emission intensity the CBAM and the rebate are charged on: each technology its own (RES exempt), the average of the exporter's shipments to the importer, or the average of the exporter's production. The averages are solved inside the model. |
| `--co2-int-src` | `steel-iq` | `steel-iq`, `remind` | CO2 intensities: Steel-IQ (A_7b, same route group and scenario as the supply curve) or the REMIND-share-weighted A_7 values. |

Only EUR carries a CO2 price in the price file. The carbon cost is added per tonne to the
fossil (and scrap) producer price; RES is exempt. The CBAM on a flow from `i` to `j` is
`emission_factor[i] * max(0, price[j] - price[i])`, and the export rebate is the mirror image.
With `--co2price all`, scenario keys get the suffixes `_NO_CO2PRICE`, `_DOMESTIC_CO2PRICE` and
`_CBAM` (plus `_EXPORTSUBSIDY100` with `--export-subsidy`). See the
[Model Documentation](model_documentation.md#carbon-pricing-and-cbam-implementation) for the
formulas.

### Calibration year and price basis

| Switch | Default | Description |
|---|---|---|
| `--calib-year` | `2022` | Year whose calibrated parameters the projection starts from: a year (1995-2024), `average-<year>` (3-year smoothed), `average` (smoothed, latest year) or `base` (2015, the validation anchor). 2022 is the most recent year with complete data. |
| `--calib-price-basis` | `mix_adjusted` (steel), `unit_value` (plastics) | Base-year price per region used in calibration: `unit_value` (observed export unit value), `mix_adjusted_uv`, `mix_adjusted` or `cost`. Every basis except `unit_value` recalibrates the chosen `--calib-year` at run time and needs a specific year. |
| `--price-wedge-path` | `constant` | `mix_adjusted` only: keep the price wedge constant, or `linear_to_<YYYY>` to fade it out. |
| `--wedge-avg`, `--wedge-lambda`, `--wedge-benchmark`, `--wedge-form` | off, `1.0`, `mean`, `mult` | `mix_adjusted` variants. |

The price bases and wedge options are explained in
[Calibration price basis](calibration_price_basis.md).

### Elasticity profiles

| Switch | Default | Description |
|---|---|---|
| `--elasticity-profile` | `default` | Named set of elasticities from `config/model_settings.py`. |

Steel (`DEFAULT_ELAS`: `sigma_dom` 6, `sigma_imp` 8, `sigma_tech` 8, `eta_s` 1.2, `eps_d` 0.1)
has one-at-a-time profiles (`sigma_imp_4/6/8/10`, `sigma_dom_2.5/3.8/4.5/6.0`,
`sigma_tech_4/6/8/10`) and joint ones (`all_low`, `all_mid`, `all_high`). Plastics
(`sigma_dom` 3.3, `sigma_imp` 6.6, `eta_s` 2.0) has `eta_s_0.5/1.0/1.5/3.0` and
`sigma_dom_5.5`. Profiles that change `sigma_imp` or `sigma_dom` need their own validation run
(see [Validation](#validation-required-before-projections)).

### Scenarios, years and stages

| Switch | Default | Description |
|---|---|---|
| `--scenario-PkBudg` | `1000` | REMIND demand scenario: `650`, `1000` or `both`. Steel only; plastics has one scenario. |
| `--projection-years` | `2035,2040,2050` | Comma-separated years (demand data cover 2025-2070). One year is fastest. |
| `--model` | | Run the model and write the cache. |
| `--viz` | | Draw the figures (alone: from the existing cache of the same configuration). |
| `--all` | | Model and figures (the same as no stage flag). |
| `--excel` | off | Also write an Excel summary. Its filename is not configuration-specific, so it is overwritten by every run. |

### Plastics

`--good plastics` projects the primary-plastics composite good. Compared with steel:

- demand comes from the remind-mfa plastics fabrication data (A_6c), one `Baseline` scenario;
- supply is isoelastic around each region's calibrated base point (no cost curves exist), so
  `--grey-supply-source` does not apply and `--elasticity-profile eta_s_*` varies the supply
  response;
- there is no technology split: `--run-model green-grey` with `--green-grey-share-mode single-fossil`;
- there is no carbon policy yet: `--co2price none` is required, because the CO2 intensities are
  steel-specific;
- only `--region-set REMIND` is supported, and results go to `outputs/output_no_cet/future_plastics/`.

See [Plastics Trade Model](model_documentation.md#plastics-trade-model-good-plastics).

---

## Outputs

```
outputs/output_no_cet/
├── calibration/                    calibration plots (run_history_calibration.py)
├── validation/                     validation plots + full_results_cache.pkl
├── validation_plastics/            the same for --good plastics (_ATLAS, __<profile> alike)
├── future/
│   ├── green_grey/
│   │   ├── cache/<cache key>.pkl   one cache per configuration
│   │   └── cache/<key prefix>_<hash>/   that run's figures
│   ├── green_grey_scrap/           the same for --run-model green-grey-scrap
│   └── calib_prices/               recalibration diagnostics per price basis
└── future_plastics/                plastics runs
outputs/run_manifest.csv            one row per run with its full configuration
```

The folder name `output_no_cet` dates from an earlier model version and is kept so existing
caches stay valid.

**Cache key.** The cache filename is built from every option that changes results, for example

```
green-grey_all_hist_single-fossil_noexpsdy_1000_2035-2050_cal-22_sdom6.0_simp8.0_stech8.0_CO2-MID_steel-iq-mic3-policy_REMIND_pb-mixw_gtot_grey-steel_iq-mic3_policy.pkl
```

Running the same configuration again overwrites its cache. Each cache also stores a `meta`
dictionary with the full configuration, a timestamp and the git commit, and every run appends
a row to `outputs/run_manifest.csv`.

**Cache contents.** `{"scenarios_dfs": {scenario key: {table name: DataFrame}}, "meta": {...}}`.
The tables include bilateral flows (`q_ij`, per technology `q_ij_e`), production (`qsc`,
`qsc_e`), demand (`qdc`, `qd_e`), price indices and EUR/t prices (`pd`, `pm`, `pdc`, `psc_e`,
`p_ij_e`, `price_per_tonne`), money flows (`money_flows`) and CO2 emissions
(`co2_emissions`). Quantities are in tonnes, with `_Mt` columns added.

---

## Plotting and analysis

All plotting scripts read saved caches and never run the model. Most take `--run-model`,
`--year` and a cache path or the options that identify one; run any of them with `--help`.

| Script | What it shows |
|---|---|
| `run/compare_runs.py` | PDF comparing two or more runs (`--cache a.pkl --cache b.pkl`): global metrics, regional trade, bilateral flows. |
| `run/plot_trade_and_production_by_region.py` | Imports, exports and production per region: history (validation cache) and projection (a future cache). Default: the latest single-fossil cache; `--good plastics` for plastics. |
| `run/plot_carbon_revenue_mekko.py` | EU ETS revenue, CBAM revenue and export rebate as a Mekko chart. |
| `run/plot_trade_mekko.py`, `run/plot_eur_trade_mekko.py` | Trade by region and technology; EUR's imports and exports by partner. |
| `run/plot_production_share_mekko.py`, `run/plot_demand_production_mekko.py` | Production by region and technology; demand by source and production by use. |
| `run/plot_production_destinations.py` | Where a region's production goes. |
| `run/plot_eur_shuffling.py`, `run/plot_cross_price_effects.py` | How EUR's production and trade shift between policies, and why. |
| `run/plot_market_equilibrium.py` | Supply and demand diagrams for one region's markets. |
| `src/viz_carbon_accounting.py`, `src/viz_resource_shuffling.py`, `src/viz_resource_shuffling_scrap.py` | CO2 waterfalls and resource-shuffling charts, per run or as calib-year/elasticity sensitivity reports. See the [Visualization CLI Guide](viz_cli_guide.md). |
| `run/analyze_policy_sensitivity.py` | Runs both of the above for a base configuration and its calib-year/elasticity sweeps. |
| `run/visualize_calib_year_trade_sweep.py`, `run/check_elasticity_calibyear_grid.py` | Trade flows into a region across calibration years; which sweep caches exist. |
| `run/build_bilateral_trade_tables.py`, `run/build_preference_share_tables.py` | PDF tables of historical bilateral trade (A_3f) and of the calibrated preference shares (validation cache). |
| `run/run_inputs_report.py` | PDF report of the model input files in `data/model_inputs/` (written to `outputs/input_report/`). |

---

## Troubleshooting

**`--viz` cannot find a cache.** `--viz` looks for the cache of exactly the configuration given
on the command line. Pass the same options as the run that produced it; the error message lists
the caches that exist.

**`No calibration cache at ...`.** Run `run/run_history_validation.py` with the same `--good`,
`--region-set` and `--elasticity-profile` first.

**Paths longer than 260 characters on Windows.** Cache filenames are long. The scripts open
them with the `\\?\` long-path prefix, but other tools may not; keep the repository close to
the drive root if this causes problems.

**Excel file cannot be written.** The file is open in another program. The run continues and
skips the Excel summary.
