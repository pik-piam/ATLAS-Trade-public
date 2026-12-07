# Model review and fix plan (non-game runs)

Internal working document. Written 2026-10-09.

**Code state reviewed:** branch `tradephilouhawi`, HEAD `a38a197`, plus uncommitted work. That work includes Philip's de-normalisation of `eq_ces_dom` / `eq_ces_imp`.

**Scope:** the trade model itself (`src/core_equation.py`, calibration, supply curves, projections, validation). The climate-club game (`src/club/*`, `run/run_climate_club.py`) is out of scope and untouched. It only reads `qsc_e`, `psc_e`, `q_ij_e` and `carbon_policy` from a solve, and nothing proposed here renames these.

**Where the numbers come from** (all under `outputs/output_no_cet/`, read-only):

| Label | Cache / file |
|---|---|
| Baseline green-grey 2025–2050 | `future/green_grey/cache/green-grey_all_hist_equal_noexpsdy_1000_2025-2050_cal-22_sdom6.0_simp8.0_stech8.0_CO2-MID_steel-iq_REMIND.pkl` (commit `857f02a`, 2026-09-23; uses A_7 REMIND emission intensities) |
| Green-grey 2035 (current) | `future/green_grey/cache/green-grey_all_hist_equal_expsdy100_1000_2035_cal-22_..._steel-iq_REMIND_dri-fix.pkl` |
| Green-grey-scrap 2035 (current) | `future/green_grey_scrap/cache/grn-gry-scrp_all_hist_equal_expsdy100_1000_2035_cal-22_..._steel-iq_REMIND_dri-fix.pkl` |
| Single-tech | `future/single_tech/cache/single-{fossil,fossil-fulldem,res,scrap}_..._steel-iq_REMIND.pkl` |
| Validation | `validation/Validation_Yearly_Metrics.csv`, `validation/full_results_cache.pkl` |

All numbers below were produced **before** the de-normalisation of the top level. They have to be re-measured after the equation fixes.

---

## 1. Diagnostics

### R1. Tonnes are not conserved

Before Philip's change, the CES model had:
- the top level (domestic vs import) **normalised**;
- the technology level and the origin level **unnormalised**;
- the two equations that would add technologies back up (`eq_agg_qd_tech`, `eq_agg_qm_tech`) defined, but missing from `matches`, so not in the model.

GAMSPy builds the model from `matches` only (`Model(equations=None)`; checked in `gamspy/_model.py`). So Σ_e qd_e ≠ qd and Σ_i q_ij_e ≠ qm_e. Supply clearing (`qsc_e = qd_e + Σ_j q_ij_e`) then clears more tonnes than were demanded.

Baseline green-grey run, scenario `PkBudg1000_NO_CO2PRICE` (the domestic-price and CBAM settings are similar):

| Year | Fixed demand D (Mt) | Production Σ qsc (Mt) | Gap (Mt) | Σ q_ij (Mt) | Σ qm (Mt) | Σ qm_e (Mt) |
|---|---|---|---|---|---|---|
| 2025 | 1,821.6 | 1,996.9 | **+175.3 (+9.6%)** | 355.6 | 318.0 | 346.9 |
| 2030 | 1,868.9 | 2,041.6 | +172.7 | 408.3 | 365.8 | 396.8 |
| 2035 | 1,941.3 | 2,110.9 | +169.6 | 449.1 | 406.1 | 438.4 |
| 2040 | 2,022.5 | 2,186.8 | +164.3 | 479.3 | 437.0 | 468.9 |
| 2045 | 2,102.1 | 2,255.2 | +153.1 | 531.0 | 489.5 | 520.1 |
| 2050 | 2,189.9 | 2,346.3 | **+156.4 (+7.1%)** | 593.0 | 548.8 | 582.0 |

Consequences:
- Production, trade and **CO2 are inflated** by the phantom tonnes.
- The diagnostic `_tech_demand_ratio` ("healthy if > 0.5") hides the problem. In a tonne-consistent model it must be exactly 1.
- `helper/diagnose_global_balance.py` suggests the gap had been noticed before.

**After the de-normalisation of the top level (current working copy):** all three levels are now unnormalised CES. That is internally consistent as a CES system, but **it does not close the gap**:
- The fixed demand (A_6b fabrication demand, tonnes) is still written into `qdc`, which is now a CES *composite*, not tonnes.
- Σ_e qd_e + Σ_e Σ_i q_ij_e (physical tonnes) ≠ D in general.
- The gap will change in size and may change sign; it will not vanish. The tonnage closure in section 2.3 (i) is what makes it vanish.

### R2. The demand system differs between validation and projection

| Level | Green-grey model (now, working copy) | Legacy model (validation, single-tech) | Xiurong's branch (`origin/tradeXiurong11`) |
|---|---|---|---|
| Top: domestic vs import | unnormalised CES (was normalised until this week) | unnormalised CES | unnormalised CES |
| Technology | unnormalised CES | — | — |
| Origin (bilateral) | unnormalised CES | unnormalised CES | unnormalised CES |
| Alpha renormalisation | removed (`25b41b0`, 21 Sep) | none | none |
| Demand | fixed `qdc` (tonnes into a composite) | endogenous, `qdc0·demand_scale·(pdc/pdc0)^−ε` | endogenous |
| Supply | Steel-IQ / TRACE curves via the registry | `A_sup·(pd − cp)^η_s` anchored on 2022 | `A_sup` |

With the top level de-normalised, the *functional form* now matches across the three. The remaining differences are the **demand closure** (fixed tonnes vs a demand function on the composite) and the **supply side**. So validation still does not test the projection model.

Calibration ([parameters.py](../src/parameters.py)) is already written for unnormalised CES:
- θ from θ/(1−θ) = (qd/qm)·(pd/pm)^σ;
- α = (q/QM)·(p/PM)^σ with QM = value/PM;
- QDC0 = value/PDC0, a composite, not tonnes.

### R3. The projection does not reproduce the base year

Demand-side parameters are calibrated at **2022 export unit values** (BACI value / weight; [processing.py:330-339](../src/processing.py#L330-L339)). The projection supply side uses **Steel-IQ cost-curve prices**.

| Region | PD0 2022 (€/t) | PM0 2022 | θ_ces 2022 | Observed production 2022 (Mt) | Model production 2025, no CO2 price (Mt) | Model pd 2025 (€/t) |
|---|---|---|---|---|---|---|
| CHA | 1,069 | 1,157 | 0.957 | 1,039 | 1,081 | 525 |
| EUR | 1,328 | 1,098 | 0.899 | 142 | **201** | 638 |
| USA | 1,435 | 1,180 | 0.893 | 81 | **121** | 630 |
| JPN | 966 | 1,180 | 0.770 | 89 | 88 | 501 |
| IND | 924 | 1,246 | 0.733 | 125 | 169 | 503 |
| MEA | 592 | 1,275 | 0.018 | 65 | **16.5** | 436 |
| REF | 636 | 1,247 | 0.253 | 86 | 56 | 431 |
| OAS | 1,114 | 1,130 | 0.588 | 131 | 157 | 571 |

Mechanism:
- With σ_dom = 6 and σ_imp = 8, preference parameters absorb the 2022 relative prices raised to the 6th–8th power.
- When the price level and the ranking change (cost curves), trade shares jump by the same power.
- USA's 2022 price is 1.4× the world level, so α_USA,j is large. In projection the USA price is only about 1.2× the others, so (1.4/1.2)^8 ≈ 3.4× more exports. The USA becomes a 40–80 Mt net exporter.
- MEA is the reverse: in 2022 it is cheap but imports 98%, so θ_MEA is tiny. In projection its relative price rises, and domestic supply collapses to 16.5 Mt.

Also in [processing.py:339](../src/processing.py#L339): a region with no exports gets `ref_price = 1.0` €/t.

### R4. Capacity (`max_supply_Mt`) is never read

Production compared with the `max_supply_Mt` of the curve that is actually loaded (nearest fit year, `baseline_2026` track; TRACE `combined` for RES). Only cells more than 0.5 Mt over capacity are counted. Older runs include the R1 phantom tonnes.

| Setup (cache) | Cells over | Worst cases |
|---|---|---|
| single-fossil 2025–2070 | 5 (REF 2025–30) | REF +9% |
| single-fossil-fulldem 2025–2070 | 207, 10 regions | REF +183% (117 vs 41 Mt), JPN +59% (122 vs 77), CHA +57% (1,163 vs 739), NEU +50%, EUR +34% (185 vs 138), MEA +30%, LAM +25% |
| single-RES 2030–2070 | 6 (JPN 2045–70) | JPN +308% (41 vs 10 Mt) |
| single-scrap 2025–2070 | 76, 11 regions | JPN +316%, REF +282%, CHA +166% (891 vs 90), EUR +89%, CAZ +65%, IND +41% |
| green-grey 2025–2050 (older, `857f02a`), fossil | 115, 10 regions | SSA +340% (123 vs 8), EUR +70% (235 vs 138), IND +57%, USA +42% (158 vs 92), OAS +40%, REF +32%, LAM +31% |
| green-grey dri-fix 2035 (current), fossil | 7 | EUR +12% (160 vs 143), USA +11%, SSA +4% |
| green-grey-scrap dri-fix 2035 (current) | 42 | **scrap:** EUR +35% (107 vs 79), IND +33%, USA +25%, CAZ +24%, SSA +24%, CHA +5%; **fossil:** NEU +33%, EUR +16% (80 vs 69), USA +5% |

Caveat: the single-tech rows are **not** Steel-IQ results (see R7). They compare a 2022-anchored elasticity curve with Steel-IQ capacity.

The Steel-IQ grey fits are identical for 2030–2050 (same R², costs and parameters); only `max_supply_Mt` changes with the year, and that column is ignored. So the "multi-year" grey curve is effectively one static curve.

**Assessment.** For fossil in the current runs this is minor and can be treated as a reported bound. For **scrap-EAF** it is a red flag: scrap supply is limited by scrap availability, and current runs exceed capacity by 24–35% in six regions.

**No global scrap limit either.** Beyond the regional capacities, nothing limits total scrap-EAF output to the scrap that actually exists worldwide in a year. Scrap-EAF steel can grow without bound if its price is low enough. Plan: section 3.3a.

### R5. Validation is weak

From `Validation_Yearly_Metrics.csv` (legacy model, "fixed" method, 2015 base):

| Metric | 2016 | 2018 | 2020 | 2021 | 2022 | 2024 |
|---|---|---|---|---|---|---|
| Bilateral flows: MAPE % | 79 | 114 | 192 | 199 | 314 | **1,405** |
| Bilateral flows: R² | 0.95 | 0.73 | 0.55 | 0.66 | 0.45 | 0.61 |
| Price: R² | 0.68 | 0.52 | 0.48 | **−0.48** | **−1.24** | 0.24 |
| Production: R² | 0.998 | 0.998 | 0.996 | 0.997 | 0.994 | 0.990 |

- Production R² is close to automatic: supply is anchored on base output, demand is scaled by observed consumption, and China dominates an unweighted 12-region cross-section.
- Validation uses the legacy `A_sup` supply, not the Steel-IQ / TRACE curves, so the projection supply side is never validated.

### R6. Solver status is ignored in future runs

[run_future_scenarios.py:875-878](../run/run_future_scenarios.py#L875-L878) stores every result and prints "OK" without checking `res["status"]`. Non-converged solves can reach caches and figures.

### R7. Single-tech runs ignore the supply curves

- `--run-model single-res|single-fossil|single-scrap` uses `green_grey_nest="none"` ([run_future_scenarios.py:1210](../run/run_future_scenarios.py#L1210)), which goes to `_solve_trade_model_no_cet_legacy`.
- `drivers["supply_curves_by_tech"]` is `{}` for single-tech, because `tech_drivers` is empty when `trade_tech` is set ([run_future_scenarios.py:776-791](../run/run_future_scenarios.py#L776-L791), [run_future_scenarios.py:864](../run/run_future_scenarios.py#L864)). The single-tech curve (`hbi_driver`) is only logged.
- The legacy solver uses `qsc = A_sup·(pd − cp)^η_s` with `A_sup = QSC0 / PD0^η_s` ([core_equation.py:1224-1228](../src/core_equation.py#L1224-L1228), [core_equation.py:1319](../src/core_equation.py#L1319)), anchored on each region's **2022 total steel output** and its 2022 export price.
- So single-RES "green supply" is each region's total 2022 output at a 2022 price.

### R8. Reported `psc` is never solved

- In the green-grey model the variable `psc` appears in no equation and is not in `matches`. It returns its starting value (= PD0, the 2022 export unit value).
- It feeds the "Producer Price PSC" panel ([viz_projection.py:322](../src/viz_projection.py#L322)) and the production value `vsc = qsc·psc` ([run_future_scenarios.py:674](../run/run_future_scenarios.py#L674)).
- The legacy path (`psc = pd`, matched) is correct.
- The club uses `psc_e`, which is correct.

### R9. Latent bugs and documentation mismatches

| Item | Location | Effect |
|---|---|---|
| `qdc0` not divided by `Q_SCALE` in the CES path (the legacy path does divide) | [core_equation.py:480](../src/core_equation.py#L480) vs [core_equation.py:1221](../src/core_equation.py#L1221) | 1e6 error whenever demand is endogenous in the CES path |
| `eps_d` has no effect in projections (demand always fixed) but is a sensitivity dimension | `config/model_settings.py` `SENSITIVITY_VALUES` | that sensitivity is a no-op |
| CET path: `effective_cost_scale` undefined | [core_equation.py:1520](../src/core_equation.py#L1520) | NameError if exp curves are present |
| CET path: carbon price (€/t) added to a quantity | [core_equation.py:1566-1568](../src/core_equation.py#L1566-L1568) | unit error |
| Dead `eq_agg_qd_tech` / `eq_agg_qm_tech` and commented normalised blocks | [core_equation.py:870-909](../src/core_equation.py#L870-L909), [core_equation.py:963-966](../src/core_equation.py#L963-L966) | confusing; the commented bilateral version also lacks `export_subsidy` |
| Docs: technology/bilateral demands written normalised, with the exponent misplaced as (β·ratio)^σ | `model_documentation.md`, Model 2 | doc ≠ code |
| Docs: `pd_e = psc_e + carbon_price_tech` | `model_documentation.md`, carbon section | would double-count carbon; the code has `pd_e = psc_e` (correct) |
| Docs: Model 1 supply equation without carbon price; MCP table names `eq_supply_exp_e` | `model_documentation.md` | stale |
| Stale comment "sigma fits not in the registry" | [projection.py:424-429](../src/projection.py#L424-L429) | misleading |

### R10. Result plausibility (baseline green-grey run, 2025)

| Observation | Numbers |
|---|---|
| EUR produces far above demand with no carbon price | demand 155 Mt, production 201 Mt (2025) and 256 Mt (2050) |
| USA becomes a large net exporter | demand 93, production 121, imports 12 (2025); production 165 vs demand 90 (2050) |
| MEA collapses although it has the cheapest fossil price | pd_fossil 394 €/t, production 16.5 Mt, imports 66 of 80 Mt |
| China exports about 260 Mt in 2050 | demand 562, production 803 |
| Leakage, domestic carbon price only | EU CO2 −95 Mt, rest of world +114 Mt → about **120%** |
| Leakage with CBAM | EU −52 Mt, rest of world +49 Mt → about **96%** |
| CBAM pushes EU imports below the no-policy level | 24.5 → 8.6 Mt |
| Green steel stays marginal | 24 Mt (2025) → 140–185 Mt (2050), with β = 0.5 everywhere ("equal") |
| CO2 halves while fossil output rises (A_7 intensities fall over time) | 4.83 → 2.36 Gt; fossil 1,973 → 2,206 Mt |

Most of these trace back to R1 + R3 (+ R4).

---

## 2. Equations first

### 2.1 Normalised or unnormalised: the two consistent options

Every level has to follow one convention, and the price indices have to match it.

**Option A: unnormalised CES at every level + tonnage closure (chosen; the top-level part is already done).**
- Demands: `x_k = X·a_k·(P/p_k)^σ`, with CES dual price indices `P = (Σ a_k·p_k^(1−σ))^(1/(1−σ))`.
- Quantities at intermediate levels (qdc, qd, qm, qm_e) are composites. Only the **leaves** are tonnes:
  - `qd_e[e,j]`: domestic tech-e steel;
  - `q_ij_e[e,i,j]`: shipped tonnes.
- Physical demand is imposed on the leaves (closure below).

**Option B: normalised share system ("CES-logit in tonnes") at every level.**
- Shares `s_k = a_k·p_k^(−σ) / Σ a_m·p_m^(−σ)`, and price indices replaced by share-weighted average prices `P = Σ s_k·p_k`.
- Tonnes add up by construction, as in GCAM-type models.

| | A: CES + closure | B: normalised shares |
|---|---|---|
| Mass balance | via one closure equation per region | by construction |
| Welfare / EV, consistent expenditure function | yes (`pdc·qdc` = spending) | no |
| Elasticities citable from GTAP / Armington literature | yes | only as logit price sensitivities |
| Consistent with the existing calibration in `parameters.py` | yes, as written | partly (θ, α scale cancels; PM0, PDC0 must become unit values) |
| Consistent with Xiurong's model / merge cost | yes, small | diverges at every level |
| Effort from the current working copy | closure + clean-up | re-normalise 3 levels + new price indices + recalibrate |
| Interpretation burden | composite ≠ tonnes; report both the `pdc` index and the average €/t | low |

**Choice: A.** It is the textbook Armington structure, keeps Xiurong alignment (`25b41b0`, legacy equations), supports a welfare analysis for an economics journal, and needs one new equation. B is only preferable for an energy/IAM outlet that does not need welfare.

The standing decision to keep (σ_imp − 1) in the PM0 calibration stays harmless under A. α = (q/QM)·(p/PM)^σ with QM = V/PM reproduces the base year for any PM0, because the scale is absorbed by QM.

### 2.2 Current status of option A

| Step | Status |
|---|---|
| Top level `eq_ces_dom` / `eq_ces_imp` unnormalised | **done** (working copy, denominators commented out) |
| Technology level unnormalised | already |
| Origin level unnormalised, no alpha renormalisation | already (`25b41b0`) |
| Tonnage closure | **open** — *Note: finished* |
| Remove dead aggregation equations and commented blocks | open — *Note: finished (dead equations removed; commented normalised forms kept on purpose)* |
| Diagnostics as tonnage checks | open — *Note: finished* |
| `qdc0 / Q_SCALE` | open — *Note: finished* |
| Report `pdc` (index) and average €/t separately | open — *Note: finished* |
| `psc` fix | open — *Note: finished* |
| Remove the CET path | open |
| Rewrite the equations in `model_documentation.md` from the code | open — *Note: finished for the CES model section (now Model 1); other sections still stale* |

### 2.3 Open steps for option A

**(i) Tonnage closure, in the CES and legacy paths.** *Note: finished (incl. validation with observed tonnes).*

```
eq_tonnes[j]:  Σ_e qd_e[e,j] + Σ_e Σ_{i≠j} q_ij_e[e,i,j]  =  D_j        ⊥  qdc[j]
```

- `qdc` becomes an endogenous composite (a Variable), no longer a Parameter fixed to tonnes.
- `D_j` is the current `drivers["exog_qdc"]` (tonnes / Q_SCALE).
- Supply clearing is already in tonnes (`qsc_e = qd_e + Σ_j q_ij_e`), so Σ_i qsc_i = Σ_j D_j holds exactly.
- Legacy path (no technology dimension): `qd[j] + Σ_i q_ij[i,j] = D_j ⊥ qdc[j]`.
- **Validation:** pass observed apparent consumption in tonnes as D_j, instead of scaling the composite with `demand_scale`.
- **Price-elastic demand, if wanted later:** apply it to tonnes, `D_j = D0_j·(pdc_j/pdc0_j)^(−ε)`, as a separate equation. Otherwise drop `eps_d` from the sensitivities.
- **Base year:** at calibration prices the closure reproduces the observed leaves, and QDC0 = value/PDC0 is consistent with them.
- **Starting value:** initialise `qdc.l` at D·(QDC0 / tonnes0) to help PATH.

**(ii) Clean-up.** *Note: finished (commented normalised forms kept on purpose; bilateral one now includes the export subsidy).*
- Delete `eq_agg_qd_tech`, `eq_agg_qm_tech` and the commented normalised blocks ([core_equation.py:870-909](../src/core_equation.py#L870-L909), [core_equation.py:963-966](../src/core_equation.py#L963-L966)).
- Remove the unmatched `psc` variable from the CES model (see vi).

**(iii) Diagnostics as tonnage checks.** *Note: finished.*
- `_tech_demand_ratio` becomes (Σ leaf tonnes) / D_j, which must be 1 ± solver tolerance.
- `imp_clearing_residual` becomes D_j − leaf tonnes per region.
- Assert / warn when the deviation exceeds 1e-6 relative.

**(iv) `qdc0` scaling.** *Note: finished.* Divide by `Q_SCALE` in the CES path ([core_equation.py:480](../src/core_equation.py#L480)), as the legacy path does.

**(v) Prices to report.** *Note: finished (`p_ij_e`, `pm_avg_e`, `price_per_tonne`, `money_flows`; freight/tariff split skipped).*
- `pdc` is a CES index.
- Also report the average delivered price per tonne:

  ```
  p̄_j = (Σ_e pd_e·qd_e + Σ_{e,i} p_ij,e·q_ij_e) / D_j
  ```

  where `p_ij,e = pd_e[e,i]·(1+tc) + cbam − subsidy`.
- Figures that say "€/t" should use p̄.

**(vi) `psc`, post-solve.** *Note: finished.*
- `psc_i = Σ_e psc_e·qsc_e / Σ_e qsc_e`: tonnage-weighted producer price, including carbon cost.
- `psc_net_i` excludes `carbon_price_tech`.
- `vsc = Σ_e psc_e·qsc_e`.
- Keep the key `"psc"` and column `price_agg` so downstream code works.
- Backfill in `_load_bundle_outputs` for existing caches: recompute from cached `psc_e` / `qsc_e`.
- Rejected alternatives:
  - adding `psc·qsc = Σ psc_e·qsc_e` to the MCP: same numbers, pointless block;
  - reporting `pd`: that is a demand-side index of domestic varieties, not a producer price.

**(vii) Remove the CET path** and `src/core_equation_old.py` (broken, deprecated).

**(viii) Documentation.** *Note: finished for the CES model section (now Model 1).* Rewrite Model 2 in `model_documentation.md` from the code:
- unnormalised CES at all levels;
- the closure;
- the price indices;
- `pd_e = psc_e`;
- the MCP pairing table;
- the units (composite vs tonnes).

### 2.4 Tests to write first (they should fail on the current code)

*Note: finished — all six written (plus an xfail documenting the zero-share elasticity-curve edge case; ATLAS 2022 benchmark xfail for re-exports).*

| Test | Assertion |
|---|---|
| Mass balance | Σ_i qsc_i = Σ_j D_j and, per region, leaf tonnes = D_j (relative 1e-6) |
| Benchmark replication | solving the calibration year at calibration prices, with no policy, reproduces observed q_ij, qd and qsc (relative 1e-6) — legacy path first, then CES with a single active technology |
| Homogeneity | scaling every cost, carbon price and per-unit wedge by k scales all prices by k and leaves all quantities unchanged |
| Zero policy | carbon price 0 with CBAM on equals the no-policy solve |
| `psc` identity | `psc·qsc = Σ_e psc_e·qsc_e`, and `psc` differs from PD0 |
| Club unaffected | `tests/test_club_payoff.py` passes unchanged |

Run with `pixi run -e dev python -m pytest tests/`.

---

## 3. Later phases

### 3.1 Demand calibration: heterogeneous history, homogeneous projection (R3)

*Note: finished (branch `calib-price-basis`; method and results in [calibration_price_basis.md](calibration_price_basis.md)). `--calib-price-basis` offers `unit_value`, `mix_adjusted_uv` (Option 1), `mix_adjusted` (Option 2: relative premium Γ_i on the Steel-IQ cost level, every supply curve scaled by Γ_i, wedge path `constant` or `linear_to_<YYYY>`, i.e. P1/P2 below) and `cost` (Option 3: Steel-IQ cost at observed output). Option 2 is the working default for results; future runs and the climate club both support it. Different from the plan below, or still open: no crude-steel-equivalent conversion (layer 1); the premium comes from the A_3h shift-share `price_idx`, not the hedonic regression (kept as a diagnostic, without bootstrap standard errors or shrinkage yet); `CALIB_PRICE_BASIS_DEFAULT` in `config/model_settings.py` is still `unit_value`; validation still calibrates at unit values; the capacity cap in the cost evaluation (CHA, LAM, MEA, REF) is undecided.*

**Problem.**
- A_3f carries product categories within HS72_core. 2022 unit values (€/t): `crude`/`ccast` ≈ 735, rebar 689, hot-rolled long 913, hot-rolled coil 969, flat 1,033, coated sheet 1,088, tubular 1,705.
- EUR's and USA's export unit values (1,328 / 1,435) reflect a finished and specialty product mix.
- Calibration reads them as prices, so α absorbs the premium.
- Projections price a homogeneous good off cost curves, so the premium disappears from the price but stays in α.

**Literature.**
- Unit value = price × quality: Schott (2004, QJE); Hummels & Klenow (2005, AER); Hallak & Schott (2011, QJE); Khandelwal (2010, REStud); Feenstra & Romalis (2014, QJE); Baldwin & Harrigan (2011, AEJ: Micro).
- For steel: Boorstein & Feenstra (1991), quality upgrading in US steel imports.
- In Armington models, preference ("taste") parameters absorb quality. An explicit quality shifter in effective units (utility over λ_i·q_i) gives α_ij = α̃_ij·λ_i^(σ−1) and a quality-adjusted price p_i/λ_i.

**Approach (three layers).**
1. **One product basis.** Convert HS72_core trade to crude-steel equivalents with worldsteel's crude-steel-equivalent (CSE) factors per category, so trade and crude production match.
2. **Split the unit value.**
   - (a) Composition-adjusted price: each exporter valued at a common world basket of categories (Törnqvist / Laspeyres). Removes product mix only.
   - (b) Hedonic regression on the bilateral × category panel: `ln uv_ijk,t = γ_i,t + δ_k,t + ζ_j,t + β·ln dist_ij + ε`, giving λ_i = exp(γ_i − mean γ). Shrink λ toward the overall mean for exporters with few categories (SSA, CAZ).
   - Use (b) as the main estimate and (a) as a robustness check (new `src/quality.py`).
3. **Calibrate at homogeneous, supply-consistent prices.**
   - PD0_i = c_i(q_i,obs): the base Steel-IQ curve evaluated at observed base-year output, so the projection curve passes through the calibration point by construction.
   - Calibrate α̃ and θ at these prices and carry λ_i explicitly.
   - **Quality paths in projection:**
     - P1: λ held constant;
     - P2: λ → 1 linearly by 2050 (proposed default);
     - P3: λ = 1 from the first projection year.
   - **Robustness alternative:** a calibrated markup μ_i = p_market,i − c_i(q_obs) (regional hot-rolled-coil benchmark prices), decaying to 0.

**Validation then uses the same model and calibration logic.** Report value-weighted metrics, and a calibration year before 2022 or the 3-year average.

**Trade-offs.**
- Preferences still carry home bias, contracts and non-tariff measures (standard, but state it).
- A Steel-IQ base-year price is a cost-model price, not a market price (the markup case covers this).

**Files:** `src/parameters.py`, `src/processing.py` (also the `fillna(1.0)` reference price), new `src/quality.py`, `config/model_settings.py` (`CALIB_PRICE_BASIS`, `QUALITY_PATH`).

### 3.2 Single-tech routing (R7)

- In `_solve_trade_model_no_cet_legacy`, build the supply equation from the curve registry when a curve dict is present: `curve_class_for(...).build_group_equation(..., tech_set=None)`. The registry already supports the 1-D case. Match it to `pd`, like `eq_supply`.
- Keep `A_sup` only as the fallback for validation years.
- In `_run_scenario`, pass `hbi_driver` into the drivers instead of only logging it.
- Alternative: run single-tech through the CES model with `tech_share_override` (single-RES/fossil/scrap already exist). One code path, but slower.

### 3.3 Capacity as a bound (R4)

- Always report a capacity-exceedance table per run (region × technology × year, production against `max_supply_Mt`).
- Enforce the bound for **scrap** (and optionally the others) as an MCP complementarity with a scarcity rent:

  ```
  psc_e[e,i] = c_e,i(qsc_e) + cp_e,i + mu_e[e,i]
  eq_cap[e,i]:  K[e,i] − qsc_e[e,i] ≥ 0     ⊥  mu_e[e,i] ≥ 0     (only for e in e_cap)
  ```

- The rent enters the price only when the bound binds, and is reported.
- K comes from the same fit year as the curve (`nearest_fit_year`); carry `max_supply_Mt` through `projection.py` into the curve dict.
- Warm-start from the unbounded solution to avoid degeneracy when many bounds bind.

### 3.3a Global scrap availability cap (binding plan)

Written 2026-10-18. Work on its own branch off `tradephilouhawi`. This subsection is the complete scope; anything not listed here is out of scope. *Note: implemented 2026-10-18; cap on by default for green-grey-scrap (`--no-scrap-cap` turns it off).*

**Rule.** Global scrap-EAF output never exceeds the scrap available that year. If the cap does not bind, results are identical to a run without it.

**Formulation** (CES path `_solve_trade_model_no_cet` only):

```
eq_scrap_cap:    S_t − Σ_i qsc_e[scrap,i]  ≥ 0          ⊥  mu_scrap ≥ 0     (one scalar)
supply (scrap):  psc_e[scrap,i] = Γ_i(t)·c_scrap,i(qsc_e) + cp_scrap,i + mu_scrap
```

- `S_t = Σ_regions (value_mt + excess_scrap_mt) / κ` from A_6d for year t: all scrap REMIND-MFA reports (BOF use + EAF use + excess), in Mt of scrap-EAF crude steel. `κ` = tonnes of scrap per tonne of EAF steel. It is computed once per year, before the solve.
- `mu_scrap`: global scarcity rent (€/t). It is added unscaled, like the carbon cost, and is the same in every region, so scrap is treated as freely traded at one world price.
- Because `pd_e = psc_e`, the rent reaches domestic and export prices. CBAM, emission factors, calibration and demand are unchanged.

**Code changes (complete list):**

| File | Change |
|---|---|
| `src/supply_curves.py` | `_slice_carbon_price` and the seven `build_group_equation` methods take an optional `price_shift` term, added to the carbon-price term `cp` (default none, so other callers don't change) |
| `src/core_equation.py`, `_solve_trade_model_no_cet` | only when `"scrap" in active_techs` and a cap is given: scalar Parameter `S`, positive Variable `mu_scrap`, `eq_scrap_cap`; pass `mu_scrap` as `price_shift` to the scrap supply groups; match `eq_scrap_cap: mu_scrap`; return `mu_scrap` and `scrap_cap_Mt` in the result dict |
| `src/core_equation.py`, legacy path | raise `ValueError` if a cap is given (single-scrap and validation are not covered, R7) |
| `config/model_settings.py` | `"SCRAP"` (A_6d) in both `REGION_SET_FILES` entries; `SCRAP_CAP = True`, `SCRAP_PER_T_EAF = 1.1` (κ), `SCRAP_CAP_KEY_TAG = "_scap"`; `scrap_cap_by_year()` computes S_t per year |
| `run/run_future_scenarios.py` | `--scrap-cap` / `--no-scrap-cap`; the green-grey-scrap bundle puts `drivers["scrap_cap_Mt"]` per year (error if a year is missing in A_6d); cache-name tag `_scap` only when the cap applies (MAX_PATH); per-year cap and rent stored as table `scrap_cap`; `scrap_cap` / `scrap_per_t_eaf` in the cache meta |
| `tests/test_scrap_cap.py` | the tests below |

**Strict enforcement.** After each solve, the solver raises an error (it does not just warn) if the solve status is not optimal or if Σ_i qsc_e[scrap,i] > S_t·(1 + 1e-6). No penalty term, no slack variable, no silent fallback to the uncapped model.

**Acceptance tests** (all must pass before merging):

1. Cap above the uncapped scrap output: every result matches the uncapped solve (relative 1e-8), and `mu_scrap = 0`.
2. Cap below the uncapped output: Σ_i qsc_e[scrap,i] = S_t (relative 1e-6), `mu_scrap > 0`, and in every region the scrap price minus (curve cost + carbon cost) equals `mu_scrap`.
3. The existing tests (mass balance, `test_club_payoff.py`) pass unchanged.
4. `pixi run python -m py_compile` on every edited file; one green-grey-scrap 2035 run with the cap on.

**Out of scope:** regional scrap bounds (3.3), scrap trade or transport costs, deducting the scrap used in BF-BOF from the cap, an endogenous scrap supply curve, capacity bounds for other technologies, and single-tech routing (R7).

**Source of `S_t`:** A_6d (`data/model_inputs/A_6d_REMIND-MFA_available_scrap_{REMIND,ATLAS}.parquet`, from the data pipeline's `src/pre_processing/A_6d_REMIND_MFA_available_scrap.py`). It covers both region sets, every year 1900–2100, in Mt of scrap; world totals are identical in both sets. κ = 1.1 t of scrap per t of scrap-EAF steel. World totals:

| Year | BOF scrap | EAF scrap | Excess scrap | Total (Mt scrap) | Cap `S_t` (Mt steel) |
|---|---|---|---|---|---|
| 2022 | 416 | 275 | 35 | 726 | 660 |
| 2035 | 407 | 534 | 25 | 966 | 879 |
| 2050 | 435 | 711 | 43 | 1,190 | 1,081 |

**Known weakness (accepted).** `S_t` gives all scrap to scrap-EAF, including the scrap that REMIND-MFA puts into BOF (about 410–435 Mt a year). The model's fossil (BF-BOF) route does not draw on the cap, so it is an upper limit on scrap-EAF output, not a scrap balance, and binds later than a full balance would.

**First result** (green-grey-scrap, Option 2, CBAM basis tech, PkBudg1000 CBAM): the cap does not bind. Scrap-EAF output is 710 / 834 / 1,074 Mt in 2035 / 2040 / 2050, i.e. 81% / 88% / 99% of the cap, `mu_scrap = 0`, and results are identical to the uncapped run.

### 3.4 Monte Carlo uncertainty analysis

**Scope:** green-grey and green-grey-scrap, 2035 and 2050 first, all three policy settings solved **within each draw** (common random numbers). Policy effects are within-draw differences.

**Priors (to justify in the paper):**

| Parameter | Prior |
|---|---|
| σ_dom | lognormal, median ≈ 3 (GTAP ferrous metals ESUBD ≈ 2.95), 90% band 1.5–6 |
| σ_imp | σ_dom × r, r ~ U(1.5, 2.5) ("rule of two"; keeps σ_imp ≥ σ_dom) |
| σ_tech | log-uniform 3–15 |
| Grey supply curve | categorical: baseline + 17 `STEEL_IQ_SCENARIOS` |
| Green supply curve | baseline × cost multiplier U(0.85, 1.20) (reuse `price_scale` in `from_fit_row`; the stale `dri_fix` variant was removed 2026-10-23) |
| Carbon price | {LOW, MID, HIGH, MAX} or a continuous scale on MID |
| Emission factors | × U(0.9, 1.1) |
| Demand D_j | × U(0.9, 1.1), correlated across regions |
| Quality path | {P1, P2, P3} |
| Technology shares β | {equal, shares} |

**Design.**
1. Morris screening (about 20 trajectories, ≈ 220 draws).
2. Sobol' sequence via `scipy.stats.qmc.Sobol`, N = 512–1024 (scipy 1.17 is installed, so no new dependency).
3. Sobol' S1 / ST via `scipy.stats.sobol_indices` on the top 4–6 inputs.

**Execution.**
- New `src/uncertainty.py`: parameter specs, sampler, draw → (elasticities, driver overrides).
- New `run/run_monte_carlo.py`: per draw, recalibrate (σ_dom and σ_imp enter calibration), solve the three policies per year, return compact metrics.
- `multiprocessing` with spawn, one GAMSPy `Container` per worker. **Check how many concurrent solves the GAMS license allows**; fall back to serial chunks.
- Record solver status, exclude non-optimal solves and report the failure rate.
- Store one parquet per chunk, with short paths (MAX_PATH).

**Metrics:** EU production and imports, global and EU CO2, leakage rate, green share, regional prices, trade-flow distance to the central case, capacity rents.

**Outputs:** median and 5–95% bands, P(leakage > x), S1/ST charts, convergence plots against N.

**Cost:** time one solve first. ≈ 6,000 solves (N = 1,024 × 3 policies × 2 years) at 1–3 s each is about 2–5 h serially.

### 3.5 Remaining fixes

- **Solver status:** check it in `_run_scenario` and store it in the cache meta.
- **Stale comments:** fix [projection.py:424-429](../src/projection.py#L424-L429).
- **Repository hygiene:**
  - Tracked `Data/Model_inputs` (capital D) vs the documented `data/model_inputs`. This breaks on case-sensitive file systems.
  - Tracked `Data/Model_inputs BACKUP`.
  - Clean up `src/atlas_trade/`, root `__init__.py`, `site/`, the LaTeX build files in `docs/`, and the stale `.github/copilot-instructions.md`.
- **Paper configuration:** freeze one tagged configuration. The run manifest shows elasticities drifting between runs.
- **Optional:** add this document to the `mkdocs.yml` navigation.

---

## 4. Sequencing

1. Tests from 2.4 (they should fail now).
2. Option A steps 2.3 (i)–(iv); re-run the tests.
3. 2.3 (v)–(vi) and 3.2.
4. 2.3 (vii)–(viii) (CET removal, documentation).
5. 3.1 (calibration and quality); re-run validation and compare with the current `Validation_Yearly_Metrics.csv`.
6. 3.3 (capacity table; scrap bound).
7. Freeze the paper configuration, then 3.4 (Monte Carlo; smoke test with N = 16, one year, serial).

## 5. Verification after the equation phase

- `pixi run -e dev python -m pytest tests/` passes, including `test_club_payoff.py`.
- `pixi run python -m py_compile` on every edited file.
- Re-run baseline green-grey 2035 and green-grey-scrap 2035. Check:
  - the production gap against Σ D is 0 Mt (was +170 Mt);
  - leaf tonnes = D per region;
  - `psc` differs from PD0 and varies by scenario;
  - every solve's status is optimal.
- Re-run validation and compare trade-flow error and price R² before and after.

## 6. Open decisions

1. ~~Option A or B~~ → **A** (top-level de-normalisation already done).
2. Default quality path: P2 (proposed), P1 or P3.
3. Calibration price basis: cost curve at observed q (proposed), or markup with hot-rolled-coil benchmarks.
4. Capacity bound: enforce for scrap only (proposed), all technologies, or report only. *Note: first step decided: a global scrap availability cap, section 3.3a.*
5. Validation demand closure: observed apparent consumption in tonnes as D (proposed), or keep the endogenous `demand_scale` demand on the composite. *Note: finished — observed tonnes received (domestic sales + imports).*
