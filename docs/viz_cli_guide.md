# Visualization CLI Guide: CO2 Waterfalls & Resource Shuffling

CLI reference for `src/viz_carbon_accounting.py` and
`src/viz_resource_shuffling.py` (plus its 3-technology
variant `src/viz_resource_shuffling_scrap.py`) — the scripts that turn
`run_future_scenarios.py` output into CO2-waterfall diagrams and DOMESTIC→CBAM
resource-shuffling charts, respectively.

Both scripts share the same two-mode shape:

- **`--mode single`** (default): the original, per-run PNG figures.
- **`--mode sensitivity`**: a multi-page PDF showing how those same figures move across a
  calib-year and/or elasticity-profile sweep — reusing the same
  `--base-calib-year`/`--calib-year-start`/`--calib-year-end` sweep machinery as
  `run/analyze_policy_sensitivity.py` (see
  [user_guide.md](user_guide.md#calibration-year-and-price-basis) for what calibration years mean).

Both `--mode sensitivity` reports are **visualize-only**: they load pre-existing
cache files (`outputs/output_no_cet/future/<bundle>/cache/<cache key>.pkl`) produced by `run_future_scenarios.py` and never run the
model. If a required cache is missing, they fail loudly with the exact
`run_future_scenarios.py` command needed to produce it — they never silently fall back to
"whatever cache happens to exist."

Both scripts read the same cache schema and default `--export-subsidy` to `True`, so for a
given sweep config (`--base-calib-year`, `--base-elasticity-profile`, etc.) they resolve to
the **identical** cache file by default — generate it once with
`run_future_scenarios.py --model --export-subsidy` and both reports can use it.

---

## src/viz_carbon_accounting.py

Generates CO2-emissions waterfall diagrams comparing `NO_CO2PRICE` → `DOMESTIC_CO2PRICE` →
`CBAM` (and the export-subsidy variants), from a cache `.pkl` (per-region CO2
data is reconstructed from it via `build_region_diagnostics_from_cache()`). `run_future_scenarios.py`
no longer writes a `region_diagnostics.csv` — that was a fixed, non-configuration-keyed filename
every run silently overwrote — but an existing legacy CSV from an older run is still accepted.

### `--mode single` (default)

```powershell
python src/viz_carbon_accounting.py
```

| Switch           | Default          | Options            | Description                                                           |
| ----------------- | ---------------- | ------------------- | ----------------------------------------------------------------------- |
| `--input`, `-i`  | auto-detected    | path to a `.pkl` cache (or a legacy CSV) | Path to cache `.pkl`; dispatched on file suffix |
| `--output-dir`, `-o` | same dir as input | directory          | Where to save the figures                                             |
| `--year`, `-y`   | first year found | `<year>`            | Specific year to plot, if the data has a `year` column                |

If `--input` is omitted, the script uses a legacy `region_diagnostics.csv` if one exists, and
otherwise the most recently modified cache `.pkl` in any `cache/` folder under the repo. If you have caches from more than one
configuration (calib-year, elasticity-profile, co2price mode, ...), pass `--input` explicitly
rather than relying on "most recent."

**Output**: up to 14 PNGs in `--output-dir` — the standard 3-transition set
(`NO_CO2PRICE→DOMESTIC`, `NO_CO2PRICE→CBAM`, `NO_CO2PRICE→DOMESTIC→CBAM`), each with a
`NORMALIZED` (baseline = 100) variant, plus export-subsidy comparisons and the 4-stage chain
(`NO_CO2PRICE→DOMESTIC→CBAM→CBAM+ExportSubsidy`) if export-subsidy scenarios are present in
the cache.

##### Examples

- `python src/viz_carbon_accounting.py --input outputs/output_no_cet/future/green_grey/cache/<cache key>.pkl`
- `python src/viz_carbon_accounting.py --input outputs/output_no_cet/future/green_grey/cache/<cache key>.pkl --output-dir /tmp/figs --year 2035`

### `--mode sensitivity`

```powershell
python src/viz_carbon_accounting.py --mode sensitivity
```

Builds one PDF covering the 4-stage `NO_CO2PRICE→DOMESTIC→CBAM→CBAM+ExportSubsidy` waterfall,
absolute and normalized:

1. Config summary page.
2. Reference run's own chart — absolute, then normalized (plain).
3. Reference run's own chart — absolute, then normalized — with a **violin overlay** showing
   the spread across every sensitivity run (all 4 stage-total bars and every per-region change
   bar).
4. Calib-year sweep, then elasticity-profile sweep, each as `--rows-per-page` stacked
   mini-charts per page (absolute, then normalized) — one row per sensitivity run.
5. Summary table: totals per run (baseline/stage1/stage2/final Mt, final-vs-baseline %).

| Switch                       | Default                                                      | Options                                | Description                                                                                   |
| ----------------------------- | ------------------------------------------------------------ | ---------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `--cache-dir`                | `outputs/output_no_cet/future/green_grey/cache`             | directory                              | Where cache `.pkl` files live                                                 |
| `--output-pdf`                | `<cache-dir>/../CarbonWaterfallSensitivityReport_<year>.pdf` | path                                    | Output PDF path                                                                                |
| `--year`, `-y`                | `2035`                                                      | `<year>`                               | Projection year to compare                                                                     |
| `--base-calib-year`           | `2022` (`FUTURE_BASE_CALIB_YEAR`)                          | see [user_guide.md](user_guide.md#calibration-year-and-price-basis) | Reference run's calibration year                                                               |
| `--base-elasticity-profile`   | `default`                                                   | any profile in `ELASTICITY_PROFILES` | Reference run's elasticity profile                                                             |
| `--calib-year-start`          | `2018`                                                      | `<year>`                               | First calib-year in the sweep                                                                  |
| `--calib-year-end`            | `2024`                                                      | `<year>`                               | Last calib-year in the sweep (sweep = every year in range, plus every `average-<year>` in range) |
| `--rows-per-page`             | `3`                                                          | int                                     | Sensitivity runs stacked per PDF page                                                          |
| `--run-model`                 | `green-grey`                                                | `green-grey`, `green-grey-scrap` | Must match the cache-generating run's `--run-model`; also selects the default `--cache-dir` (each bundle reads from its own `outputs/output_no_cet/future/<bundle>/cache` folder) |
| `--co2price`                  | `all`                                                       | `all`, `cbam`, `domestic`, `none`      | Must match the cache-generating run's `--co2price`                                             |
| `--alpha-green`               | `historic`                                                  | `historic`, `homogeneous`              | Must match the cache-generating run's `--alpha-green`                                          |
| `--green-grey-share-mode`     | `equal`                                                     | `equal`, `shares`, `single-RES`, `single-fossil`, `single-scrap` | Must match the cache-generating run's `--green-grey-share-mode`                                |
| `--scenario-PkBudg`           | `1000`                                                      | `650`, `1000`, `both`                  | Must match the cache-generating run's `--scenario-PkBudg`                                      |
| `--export-subsidy`            | **`True`**                                                  | flag                                    | The `CBAM+ExportSubsidy` final stage only exists in caches generated with `--export-subsidy`   |
| `--no-export-subsidy`         | —                                                             | flag                                    | Turn `--export-subsidy` off (only meaningful if you've adapted the report for a non-subsidy chain) |
| `--export-subsidy-pct`        | `1.0`                                                       | float                                   | Must match the cache-generating run's `--export-subsidy-pct`                                   |

> `--export-subsidy` defaults to **`True`** because the chart this report targets specifically
> needs the `CBAM+ExportSubsidy` scenario, which only exists in caches produced with
> `run_future_scenarios.py --export-subsidy`. `viz_resource_shuffling.py --mode sensitivity`
> below defaults to the same `True`, so both reports resolve to the identical cache file for
> a given sweep config — generate it once and both can use it.

##### Examples

- Default config (requires the reference + full calib-year sweep caches at `calib-year=2022`,
  `elasticity-profile=default`, `--export-subsidy`, to already exist):
  `python src/viz_carbon_accounting.py --mode sensitivity`
- Using a different reference elasticity profile (useful if you haven't generated the
  `default`-profile export-subsidy caches yet, but have another profile's):
  `python src/viz_carbon_accounting.py --mode sensitivity --base-elasticity-profile sigma_imp_4`
- Explicit paths and year:
  `python src/viz_carbon_accounting.py --mode sensitivity --cache-dir outputs/output_no_cet/future/green_grey/cache --output-pdf outputs/output_no_cet/future/green_grey/CarbonWaterfallSensitivityReport_2035.pdf --year 2035`

---

## src/viz_resource_shuffling.py

Generates bilateral trade-flow / supply-demand percentage-change heatmaps and DOMESTIC→CBAM
absolute-change bar charts, from a cache `.pkl`. Best-effort: if the cache
also contains a CBAM+ExportSubsidy scenario (`CBAM_EXPORTSUBSIDY100`, produced by
`run_future_scenarios.py --export-subsidy`), everything is additionally generated for
DOMESTIC→CBAM+ExportSubsidy — skipped with a warning (not an error) if that scenario isn't
in the cache.

### `--mode single` (default)

```powershell
python src/viz_resource_shuffling.py
```

| Switch                | Default                        | Options              | Description                                                        |
| ---------------------- | ------------------------------- | ---------------------- | ---------------------------------------------------------------------- |
| `--input`, `-i`       | most recently modified cache  | path to a `.pkl`      | Pickle cache file                                                   |
| `--year`, `-y`        | first year found               | `<year>`              | Specific year to analyze                                            |
| `--output-dir`, `-o`  | same dir as input              | directory             | Where to save the figures                                           |
| `--scenario-patterns` | `NO_CO2PRICE DOMESTIC CBAM`   | 3 substring patterns  | Patterns used to match scenario keys inside the cache               |

If `--input` is omitted, it picks the **most recently modified**
cache `.pkl` in `outputs/output_no_cet/future/green_grey/cache`. This is a
"newest file wins" heuristic, not a "the one matching your intended config" guarantee — if
you've been running several configurations, pass `--input` explicitly.

**Output**: bilateral trade-flow heatmaps, supply/demand heatmaps, absolute-quantity tables,
and 2 DOMESTIC→CBAM absolute-change bar charts (`AbsoluteChanges_DOMESTIC_to_CBAM_<year>.png`
and a 3×4 per-region grid version). If a CBAM+ExportSubsidy scenario is present, also: 2 more
heatmap comparisons (NO_CO2PRICE→CBAM+ExportSubsidy, DOMESTIC→CBAM+ExportSubsidy) and 2 more
bar charts (`AbsoluteChanges_DOMESTIC_to_CBAM_EXPORTSUBSIDY100_<year>.png` and its per-region
grid version).

##### Examples

- `python src/viz_resource_shuffling.py --input outputs/output_no_cet/future/green_grey/cache/<cache key>.pkl`
- `python src/viz_resource_shuffling.py --year 2035 --scenario-patterns NO_CO2PRICE DOMESTIC_CO2PRICE CBAM`

### `--mode sensitivity`

```powershell
python src/viz_resource_shuffling.py --mode sensitivity
```

Builds one PDF for the DOMESTIC→CBAM absolute-change chart:

1. Config summary page.
2. Reference run's own chart (plain).
3. Reference run's own chart, with a **violin overlay** of the spread across every sensitivity
   run.
4. One sub-chapter per sensitivity dimension (calib-year, sigma_dom, sigma_imp, sigma_tech,
   co2price-bound, grey-supply-source), each as `--rows-per-page` stacked mini-charts per
   page — one row per sensitivity run. The grey-supply-source dimension sweeps the Steel-IQ
   iron-ore / coking-coal scenarios (`GREY_SUPPLY_SWEEP_SOURCES` in `config/model_settings.py`)
   against the reference; each needs its own cached run (`--grey-supply-source steel_iq-<scenario>`).
5. Best-effort: if any cached run has a CBAM+ExportSubsidy scenario, steps 2-4 repeat for a
   second DOMESTIC→CBAM+ExportSubsidy section (skipped, with a warning, if no cached run has
   it).
6. Summary table: the aggregate (grey/green) shuffling factor per run, across both sections
   (a **Policy** column distinguishes `CBAM` from `CBAM+ExportSubsidy` rows).

| Switch                       | Default                                                | Options                                | Description                                                                      |
| ----------------------------- | -------------------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------ |
| `--cache-dir`                | `outputs/output_no_cet/future/green_grey/cache`         | directory                               | Where cache `.pkl` files live                                    |
| `--output-pdf`                | `<cache-dir>/../ShufflingSensitivityReport_<year>.pdf`  | path                                     | Output PDF path                                                                   |
| `--year`, `-y`                | `2035`                                                  | `<year>`                                | Projection year to compare                                                        |
| `--base-calib-year`           | `2022` (`FUTURE_BASE_CALIB_YEAR`)                      | see [user_guide.md](user_guide.md#calibration-year-and-price-basis) | Reference run's calibration year                                                  |
| `--base-elasticity-profile`   | `default`                                               | any profile in `ELASTICITY_PROFILES` | Reference run's elasticity profile                                                |
| `--calib-year-start`          | `2018`                                                  | `<year>`                                | First calib-year in the sweep                                                     |
| `--calib-year-end`            | `2024`                                                  | `<year>`                                | Last calib-year in the sweep (sweep = every year in range, plus every `average-<year>`) |
| `--rows-per-page`             | `4`                                                      | int                                      | Sensitivity runs stacked per PDF page                                             |
| `--run-model`                 | `green-grey`                                            | `green-grey`, `green-grey-scrap` | Must match the cache-generating run's `--run-model`; also selects the default `--cache-dir` |
| `--co2price`                  | `all`                                                   | `all`, `cbam`, `domestic`, `none`       | Must match the cache-generating run's `--co2price`                               |
| `--alpha-green`               | `historic`                                              | `historic`, `homogeneous`               | Must match the cache-generating run's `--alpha-green`                            |
| `--green-grey-share-mode`     | `equal`                                                 | `equal`, `shares`, `single-RES`, `single-fossil`, `single-scrap` | Must match the cache-generating run's `--green-grey-share-mode`                  |
| `--scenario-PkBudg`           | `1000`                                                  | `650`, `1000`, `both`                   | Must match the cache-generating run's `--scenario-PkBudg`                        |
| `--export-subsidy`            | `True`                                                  | flag                                     | Controls which cache is loaded (shares the cache `viz_carbon_accounting.py --mode sensitivity` already requires by default). Also determines whether the DOMESTIC→CBAM+ExportSubsidy section (item 5 above) has anything to show. |
| `--no-export-subsidy`         | —                                                          | flag                                     | Turn `--export-subsidy` off (targets a lighter cache that doesn't include the export-subsidy scenarios) |
| `--export-subsidy-pct`        | `1.0`                                                   | float                                    | Only relevant if `--export-subsidy` is set                                        |

##### Examples

- `python src/viz_resource_shuffling.py --mode sensitivity`
- Widen the calib-year sweep: `python src/viz_resource_shuffling.py --mode sensitivity --calib-year-start 2015 --calib-year-end 2024`
- Explicit paths and year: `python src/viz_resource_shuffling.py --mode sensitivity --cache-dir outputs/output_no_cet/future/green_grey/cache --output-pdf outputs/output_no_cet/future/green_grey/ShufflingSensitivityReport_2035.pdf --year 2035`

---

## src/viz_resource_shuffling_scrap.py

The same figures and the same two modes as `src/viz_resource_shuffling.py`, for caches of the
3-technology model (`run_future_scenarios.py --run-model green-grey-scrap`): every chart and
table is split into fossil, RES and scrap-EAF. The CLI is the same; `--run-model` defaults to
`green-grey-scrap`, so the default cache folder is
`outputs/output_no_cet/future/green_grey_scrap/cache`.

---

## Shared sensitivity concepts

- **Reference run**: the `--base-calib-year` / `--base-elasticity-profile` config — always
  included, and the baseline the violin overlays and "vs-reference" comparisons are drawn
  against.
- **Calib-year sweep**: every year from `--calib-year-start` to `--calib-year-end` inclusive,
  plus `average-<year>` for the same range (3-year smoothed parameters ending at `<year>` — see
  [user_guide.md](user_guide.md#calibration-year-and-price-basis)), excluding the reference year (it's always
  shown separately, first).
- **Elasticity-profile sweep**: the one-at-a-time profiles in `ELASTICITY_PROFILES`
  (`config/model_settings.py`: `sigma_imp_*`, `sigma_dom_*`, `sigma_tech_*`) except
  `--base-elasticity-profile` itself. The joint profiles (`all_low`, `all_mid`, `all_high`) are
  not swept by default. Profiles that change `sigma_imp` or `sigma_dom` need their own
  validation cache (see [user_guide.md](user_guide.md#validation-required-before-projections)).
- **Cache resolution is deterministic, not a directory scan**: for each `(calib-year,
  elasticity-profile)` pair, the cache filename is re-derived from all the other CLI switches
  (same logic as `run_future_scenarios.py`'s cache-key builder — see
  [user_guide.md](user_guide.md#outputs)). All non-sweep switches above
  (`--run-model`, `--co2price`, `--alpha-green`, `--green-grey-share-mode`,
  `--scenario-PkBudg`, `--export-subsidy[-pct]`) must match the config the caches were actually
  generated with, or they won't be found.
- **Missing caches fail loudly**: if any required `(calib-year, elasticity-profile)` cache is
  missing, both scripts raise `FileNotFoundError` listing every missing cache and the exact
  `run/run_future_scenarios.py ... --model` command to generate it.
