# ATLAS Trade Model Documentation

## Overview

This document describes the mathematical formulation of the ATLAS trade models implemented in `core_equation.py`. The models solve Mixed Complementarity Problems (MCP) to determine equilibrium prices, quantities, and trade flows in the global market for steel or primary plastics.

---

## Model Variants

The solver routes to three model formulations:

1. **Armington-CES model with Green/Grey(/Scrap) Nesting** (`_solve_trade_model_no_cet`,
   Model 1 below) -- **the primary model, for multi-technology and single-technology runs
   alike.** A single-technology run is the same model with one technology's share pinned to 1
   (`--green-grey-share-mode single-RES|single-fossil|single-scrap`, i.e.
   `drivers["tech_share_override"]`), so it uses the fitted supply curves and the same demand
   system as the multi-technology runs.
2. **Legacy single-technology Armington-CES model** (`_solve_trade_model_no_cet_legacy`, Model 2
   below) -- the older aggregate formulation without a technology dimension. **Kept only as a
   backup; it is not the model for single-technology runs and should not be used for them.**
   Its supply side is a stylised isoelastic curve anchored on base-year output and price; it
   does not use the fitted supply curves.
3. **CET Model** (`_solve_trade_model_cet`) - Uses Constant Elasticity of Transformation (CET) on the supply side instead of exogenous supply curves. **Deprecated**: Maintained for backward compatibility but not recommended for new work.

> **Where the legacy model is still called (to be migrated):** `run_future_scenarios.py
> --run-model single-res|single-fossil|single-scrap` and its single-tech sensitivity sweep
> still route to `_solve_trade_model_no_cet_legacy` (`green_grey_nest="none"`), and so do
> `run_history_validation.py` (`VALIDATION_GREEN_GREY_NEST = "none"`) and the
> benchmark-replication test. For single-technology results, use
> `--run-model green-grey(-scrap) --green-grey-share-mode single-<tech>` instead.

The model was originally developed for steel and then extended to plastics. The following general sections therefore describe the steel trade model, while a separate section outlines the parameter choices and other specifications for applying the trade model to primary plastics.

### Nesting Configuration

The `green_grey_nest` driver parameter selects the model:

- `"ces"`: the per-technology CES nesting, Model 1 (primary; single-tech via `tech_share_override`)
- `"none"`, `"original"`, `"legacy"`: the legacy aggregate model, Model 2 (backup only)

---

## Common Sets and Aliases

| Symbol | Type  | Description                   | Domain/Records                             |
| ------ | ----- | ----------------------------- | ------------------------------------------ |
| `r`  | Set   | Model regions                 | Region codes (e.g., ["CHA", "EUR", "USA"]) |
| `i`  | Alias | Origin region                 | Same as `r`                              |
| `j`  | Alias | Destination region            | Same as `r`                              |
| `k`  | Alias | Summation index (denominator) | Same as `r`                              |
| `e`  | Set   | Steel types                   | `["fossil", "RES"]` by default, plus `"scrap"` when active -- built dynamically from `drivers["supply_curves_by_tech"].keys()`, not hardcoded (see Green/Grey/Scrap Share Mode below) |
| `f`  | Alias | Technology index              | Same as `e`                              |

---

## Common Parameters

Parameters that appear across multiple model variants:

| Name           | Symbol             | Domain | Description                                                      | Models          |
| -------------- | ------------------ | ------ | ---------------------------------------------------------------- | --------------- |
| `sig_ces`    | $\sigma^{CES}$   | Scalar | CES substitution elasticity between domestic and imported goods  | All             |
| `sig_imp`    | $\sigma^{IMP}$   | Scalar | CES substitution elasticity between different origins of imports | All             |
| `eps_dem`    | $\epsilon^{D}$   | Scalar | Demand elasticity parameter                                      | All             |
| `alpha_imp`  | $\alpha_{ij}$    | [i, j] | Bilateral import preference share parameters                     | All             |
| `theta_ces`  | $\theta^{CES}_j$ | [j]    | Domestic-import preference share (Armington)                     | All             |
| `tc`         | $tc_{ij}$        | [i, j] | Ad-valorem transport (+ tariff) rate between regions, applied as $p \cdot (1+tc_{ij})$; sourced from `OECD_transport_ad-valorem`, falling back per-cell to `Ad-valorem freight rate` | All             |
| `qdc0`       | $QDC0_j$         | [j]    | Base-year consumption quantities (scaled)                        | All             |
| `pdc0`       | $PDC0_j$         | [j]    | Base-year composite prices                                       | All             |
| `scale_dem`  |                    | [j]    | Demand scaling factor from drivers                               | CET, No-CET CES |
| `cbam`       | $cbam_{ij}$      | [i, j] | Carbon Border Adjustment Mechanism parameter                     | CET, No-CET CES |
| `scale_cost` |                    | [i]    | **DEPRECATED**: Cost scaling factor (replaced by carbon_price_tech) | CET, No-CET CES |
| `carbon_price` | $carbon_i$    | [i]    | **NEW**: Additive carbon price per region (EUR/t steel)          | CET, No-CET CES |

---

## Model 1: Armington-CES with Green/Grey(/Scrap) Nesting

The primary model (`_solve_trade_model_no_cet` with `green_grey_nest="ces"`), for
multi-technology and single-technology runs alike. It separates steel by production
technology (`fossil`, `RES` and, when active, `scrap`) and solves a Mixed Complementarity
Problem (MCP) with the PATH solver. A single-technology run is this same model with one
technology's share pinned to 1 (`--green-grey-share-mode single-RES|single-fossil|single-scrap`,
i.e. `drivers["tech_share_override"]`); the zero-share technologies stay in the set `e`, their
demands come out at zero (their lower bounds are relaxed to 0 for this), and the price
aggregators reduce to the remaining technology's price.

### Structure

Every demand level is an **unnormalised CES** (Armington) aggregator with its CES dual price
index. Each region `j` demands a composite of steel, split in three nested levels:

```
qdc[j]  (CES composite, sigma_dom)
├── qd[j]   domestic composite (sigma_tech)
│     └── qd_e[e,j]          domestic steel of technology e        <- tonnes
└── qm[j]   import composite (sigma_tech)
      └── qm_e[e,j]          import composite of technology e (sigma_imp_e)
            └── q_ij_e[e,i,j]  shipments of tech e from origin i  <- tonnes
```

Only the **leaves** are physical quantities (tonnes): `qd_e` (domestic sales of own
production) and `q_ij_e` (shipped tonnes). The intermediate quantities `qdc`, `qd`, `qm` and
`qm_e` are CES composites (index units). They pair with their price indices (`pdc`, `pd`,
`pm`, `pm_e`) so that composite x index = spending, but they do not add up in tonnes. A
composite unit generally takes slightly more than one tonne to deliver when the prices within
a level differ, because CES values a mix of varieties.

Exogenous steel demand is imposed in **tonnes** on the leaves (the *tonnage closure*,
`eq_tonnes`), which pins the composite `qdc`. Together with per-technology market clearing,
global production then equals global demand exactly, in tonnes.

The calibration in `src/parameters.py` (`calibrate_model_params`) uses the same unnormalised
convention: the domestic/import share is calibrated against the import *composite*
`QM = import value / PM0` (not import tonnes), so the model reproduces its calibration year
exactly (`tests/test_benchmark_replication.py`).

### Sets and Aliases

| Symbol | Type  | Description | Records |
| ------ | ----- | ----------- | ------- |
| `r`, `i`, `j`, `k` | Set / aliases | Regions; `i` origin, `j` destination | region codes |
| `e`    | Set   | Technologies | `["fossil", "RES"]`, plus `"scrap"` when `drivers["supply_curves_by_tech"]` has a `scrap` entry (order from `ms.TECH_ORDER_DEFAULT`) |
| `f`    | Alias | Technology summation index | same as `e` |

### Parameters

| Name | Symbol | Domain | Description |
| ---- | ------ | ------ | ----------- |
| `sig_ces` | $\sigma^{D}$ | scalar | Domestic vs import substitution (`sigma_dom`) |
| `sig_tech` | $\sigma^{T}$ | scalar | Substitution between technologies, shared by the domestic and import nests (`sigma_tech`) |
| `sig_imp_e` | $\sigma^{M}_e$ | [e] | Substitution between import origins; per tech from `sigma_imp_fossil` / `sigma_imp_green` / `sigma_imp_scrap` if given, else `sigma_imp` |
| `theta_ces` | $\theta_j$ | [j] | Domestic share parameter of the Armington level (calibrated) |
| `beta_dom`, `beta_imp` | $\beta^{D}_{e,j}$, $\beta^{M}_{e,j}$ | [e, j] | Technology share parameters (equal split, A_5b shares, or `tech_share_override`; see *Green/Grey (/Scrap) Share Mode*) |
| `alpha_imp_tech` | $\alpha_{e,ij}$ | [e, i, j] | Origin share parameters: the calibrated aggregate `alpha_imp` duplicated per technology, used as calibrated (no renormalisation); `alpha_green_mode="homogeneous"` replaces RES's with equal shares |
| `tc` | $tc_{ij}$ | [i, j] | Ad-valorem trade wedge (freight + tariff) |
| `cbam_tech` | $cbam_{e,ij}$ | [e, i, j] | CBAM charged in `j` on tech `e` from `i` (EUR/t); fossil and scrap from their own emission factors, RES 0 |
| `export_subsidy_tech` | $reb_{e,ij}$ | [e, i, j] | Export rebate paid by `i` on flows to `j` (EUR/t); fossil and scrap only, RES 0 |
| `carbon_price_tech` | $cp_{e,i}$ | [e, i] | Domestic carbon cost per tonne produced, $ef_{e,i} \cdot p^{CO_2}_i$; RES 0 |
| `dem_t` | $D_j$ | [j] | Exogenous physical demand (tonnes / `Q_SCALE`), from `drivers["exog_qdc"]` |
| `qdc0`, `pdc0`, `scale_dem`, `eps_dem` | | [j] | Only for endogenous demand (no `exog_qdc`): base composite, base index, demand scale, demand elasticity |
| *(per curve type)* | | [region subset] | Supply-curve parameters, one set per (tech, functional form) group; see *Supply* below |

$\epsilon = 10^{-8}$ guards divisions and powers; `eps_dom_price` / `eps_imp_price` set it to 0
in regions where `tech_share_override` makes a technology share exactly 0/1.

### Variables

All positive; lower bounds $10^{-4}$ (prices) and $10^{-4}/$`Q_SCALE` (quantities), relaxed to 0
only for technology shares forced to exactly 0. `q_ij_e[e,i,i]` is fixed at 0.

| Name | Symbol | Domain | Unit | Description |
| ---- | ------ | ------ | ---- | ----------- |
| `psc_e` | $PS_{e,i}$ | [e, i] | EUR/t | Producer (supply) price of tech `e` in `i`, incl. carbon cost |
| `pd_e` | $PD_{e,i}$ | [e, i] | EUR/t | Price of domestic tech-`e` steel (= `psc_e`) |
| `pm_e` | $PM_{e,j}$ | [e, j] | index | CES import price index of tech `e` in `j` |
| `pd`, `pm` | $PD_j$, $PM_j$ | [j] | index | CES price indices of the domestic and import composites |
| `pdc` | $PC_j$ | [j] | index | CES price index of total steel demand |
| `qsc_e` | $QS_{e,i}$ | [e, i] | t | Production of tech `e` |
| `qsc` | $QS_i$ | [i] | t | Total production |
| `qd_e` | $QD_{e,j}$ | [e, j] | t | Domestic sales of tech `e` (leaf) |
| `q_ij_e` | $Q_{e,ij}$ | [e, i, j] | t | Shipments of tech `e` from `i` to `j` (leaf) |
| `qm_e` | $QM_{e,j}$ | [e, j] | composite | Import composite of tech `e` |
| `qd`, `qm` | $QD_j$, $QM_j$ | [j] | composite | Domestic and import composites |
| `qdc` | $QC_j$ | [j] | composite | Total demand composite |

There is no aggregate producer-price variable: the reported regional `psc` is computed after
the solve (see *Reporting*).

### Equations

#### Supply

**Supply curves (`eq_supply_<form>_<tech>`)**, one equation per (technology, functional form)
group, built by the `SupplyCurve` registry in `src/supply_curves.py`. With $q$ = `qsc_e` in Mt
and $cp$ = `carbon_price_tech`:

| Key | Formula |
| --- | --- |
| `exp` | $PS = scale \cdot \exp\!\big(\min(rate \cdot q,\ 10)\big) + cp$ |
| `power` | $PS = anchor + a \cdot (q^{exponent} - q_{min}^{\,exponent}) + cp$ |
| `linear` / `ols` | $PS = intercept + slope \cdot q + cp$ |
| `log\_linear` | $PS = anchor + a \cdot \ln(\max(q, q_{min}) / q_{min}) + b \cdot (\max(q, q_{min}) - q_{min}) + cp$ |
| `sigma` | $PS = lower + \dfrac{delta}{1 + \exp\!\big(\min(steepness\cdot(midpoint - q),\ 10)\big)} + cp$ |
| `sigma\_anchored` | same logistic, shifted so that $PS(q_{min}) = anchor + cp$ |
| `elasticity` | $q = base\_qty \cdot \left(\dfrac{PS - cp}{base\_price}\right)^{\eta}$ (fallback for regions without a fitted curve, anchored on the region's base-year price and output) |

Fitted parameters come from the data pipeline: green/RES from
`A_10a_trace_supply_curves_selected_fit_{REMIND,ATLAS}.parquet` (TRACE, DRI-fixed, fit years
2030-2050), grey/fossil from `A_11d_steel_iq_supply_curve_selected_fit_{REMIND,ATLAS}_<route>`
(`combined` for green-grey, `fossil_unabated` + `scrap_eaf` for green-grey-scrap; Steel-IQ
input-cost scenarios via `--grey-supply-source steel_iq-<scenario>`). Each projection year
uses the nearest fit year (`projection.nearest_fit_year`). The curves carry an upper quantity
(`max_supply_Mt`) that the model does not enforce.

The carbon cost enters the supply price additively, once. Every curve equation is matched to
the price `psc_e`, whatever its orientation, because `qsc_e` is determined by market clearing.

**Domestic price:**

$$
PD_{e,i} = PS_{e,i} \qquad \text{(eq\_psc\_pd\_e)}
$$

**Market clearing per technology (tonnes):**

$$
QS_{e,i} = QD_{e,i} + \sum_{j \ne i} Q_{e,ij} \qquad \text{(eq\_mkt\_qsc\_e)}
$$

**Total production:**

$$
QS_i = \sum_e QS_{e,i} \qquad \text{(eq\_mkt\_qsc)}
$$

#### Demand

**Tonnage closure** (exogenous demand, the default):

$$
\sum_e QD_{e,j} + \sum_e \sum_{i \ne j} Q_{e,ij} = D_j \qquad \text{(eq\_tonnes)}
$$

With endogenous demand instead (no `exog_qdc`), the composite follows
$QC_j = qdc0_j \cdot scale\_dem_j \cdot (PC_j / pdc0_j)^{-\epsilon^{D}}$ (`eq_qdc_dem`).

**Armington level (domestic vs imports):**

$$
QD_j = QC_j \, \theta_j \left(\frac{PC_j}{PD_j}\right)^{\sigma^{D}}, \qquad
QM_j = QC_j \, (1-\theta_j) \left(\frac{PC_j}{PM_j}\right)^{\sigma^{D}} \qquad \text{(eq\_ces\_dom, eq\_ces\_imp)}
$$

$$
PC_j = \Big(\theta_j \, PD_j^{\,1-\sigma^{D}} + (1-\theta_j)\, PM_j^{\,1-\sigma^{D}}\Big)^{\frac{1}{1-\sigma^{D}}} \qquad \text{(eq\_pdc\_def)}
$$

**Technology level:**

$$
QD_{e,j} = QD_j \, \beta^{D}_{e,j} \left(\frac{PD_j}{PD_{e,j}}\right)^{\sigma^{T}}, \qquad
QM_{e,j} = QM_j \, \beta^{M}_{e,j} \left(\frac{PM_j}{PM_{e,j}}\right)^{\sigma^{T}} \qquad \text{(eq\_dom\_tech\_qty\_ces, eq\_imp\_tech\_qty\_ces)}
$$

$$
PD_j = \Big(\sum_e \beta^{D}_{e,j} \, PD_{e,j}^{\,1-\sigma^{T}}\Big)^{\frac{1}{1-\sigma^{T}}}, \qquad
PM_j = \Big(\sum_e \beta^{M}_{e,j} \, PM_{e,j}^{\,1-\sigma^{T}}\Big)^{\frac{1}{1-\sigma^{T}}} \qquad \text{(eq\_dom\_price\_ces, eq\_imp\_price\_ces)}
$$

#### Trade

**Delivered price** of tech `e` from `i` in `j`:

$$
c_{e,ij} = PD_{e,i}\,(1 + tc_{ij}) + cbam_{e,ij} - reb_{e,ij}
$$

**Import price index per technology:**

$$
PM_{e,j} = \Big(\sum_{i \ne j} \alpha_{e,ij} \, c_{e,ij}^{\,1-\sigma^{M}_e}\Big)^{\frac{1}{1-\sigma^{M}_e}} \qquad \text{(eq\_pm\_e\_def)}
$$

**Bilateral shipments (tonnes):**

$$
Q_{e,ij} = QM_{e,j} \, \alpha_{e,ij} \left(\frac{PM_{e,j}}{c_{e,ij}}\right)^{\sigma^{M}_e} \quad (i \ne j) \qquad \text{(eq\_qij\_dem)}
$$

In the code, $\epsilon$ is added to each price inside the ratios and powers above.

Because every level is unnormalised CES, the spending identities hold exactly,
$PC_j QC_j = PD_j QD_j + PM_j QM_j$, $PD_j QD_j = \sum_e PD_{e,j} QD_{e,j}$,
$PM_{e,j} QM_{e,j} = \sum_{i \ne j} c_{e,ij} Q_{e,ij}$, while quantities add up only at the
leaves.

The normalised (share) forms of the three demand levels are kept as comments in
`core_equation.py` for reference; they are not part of the model.

### MCP Matching

| Equation | ↔ Variable | Role |
| -------- | ---------- | ---- |
| `eq_supply_<form>_<tech>` | `psc_e` | Supply curves |
| `eq_psc_pd_e` | `pd_e` | Domestic price = producer price |
| `eq_mkt_qsc_e` | `qsc_e` | Market clearing per technology (tonnes) |
| `eq_mkt_qsc` | `qsc` | Total production |
| `eq_tonnes` (or `eq_qdc_dem`) | `qdc` | Tonnage closure (or endogenous demand) |
| `eq_ces_dom`, `eq_ces_imp` | `qd`, `qm` | Armington level |
| `eq_pdc_def` | `pdc` | Total price index |
| `eq_dom_tech_qty_ces`, `eq_imp_tech_qty_ces` | `qd_e`, `qm_e` | Technology level |
| `eq_dom_price_ces`, `eq_imp_price_ces` | `pd`, `pm` | Technology-level price indices |
| `eq_pm_e_def` | `pm_e` | Import price index per technology |
| `eq_qij_dem` | `q_ij_e` | Bilateral shipments |

Only the equations listed in `matches` enter the GAMSPy model.

### Starting values

Prices start at the calibrated base levels (`PD0`, `PM0`, `PDC0`); the per-technology prices
`psc_e`/`pd_e` start at `PD0` plus their own carbon cost, which keeps the delivered price
positive at the starting point even with high export rebates. `qdc` starts at the demand in
tonnes. Starting values do not affect the solution.

### Reporting (post-solve)

Computed after the solve; none of these enter the equations.

| Output | Content |
| ------ | ------- |
| `qdc` (`q_tot`) | Tonnes received per region (domestic + imports, all techs) = demand |
| `qdc_composite` (`q_comp`) | The CES composite `qdc` (pairs with `pdc`) |
| `psc` (`price_agg`, `price_agg_net`) | Tonnage-weighted average producer price per region, with and without carbon cost |
| `p_ij_e` | Delivered price per tech/origin/destination, split into producer price, freight + tariff, CBAM and rebate |
| `pm_avg_e`, `price_per_tonne` | Average import and consumer prices per tonne (EUR/t); averages carry a composition effect |
| `money_flows` | Spending split, CBAM revenue, rebates paid, domestic carbon revenue |
| `tonnage_residual`, `_tech_demand_ratio` | Tonnage check: tonnes received vs demand (ratio must be 1) |
| `imp_clearing_residual` | Import tonnes per unit of import composite, per tech and importer (CES variety wedge, not a residual) |
| `co2_emissions` | Production x emission factor (fossil and scrap) |

Use the tonnes and EUR/t outputs for physical and per-tonne results; use the price indices
(`pdc`, `pd`, `pm`, `pm_e`) for welfare and spending.

### HBI market (optional, `--hbi-market`)

Adds a market for HBI upstream of green steel (`drivers["hbi_market"]`, inputs built by
`src/hbi_market.py`; future runs of green-grey and green-grey-scrap only). It is solved in
the same MCP as the steel market, with no outer loop.

**Why one HBI curve per region.** TRACE's integrated green-steel curve (product `combined`,
the RES curve without the HBI market) is exactly its HBI curve (product `hbi`) plus a flat
EAF conversion cost (product `steel`, 152-169 EUR/t by region), on the same quantity axis
(1 t HBI per t steel; both use the same electrolyser load). The HBI curve is therefore the
scarce resource, shared by a region's own green steel and its HBI exports: exporting HBI moves
the region up the curve that its own green steel uses. The RES supply curve is replaced, not
kept alongside, so the resource is not counted twice.

With $\kappa$ = `HBI_PER_T_STEEL` (1, as in TRACE), $c^{EAF}_i$ the conversion cost,
$\tau^H_{ij}$ the HBI trade cost and $s^H$ = `HBI_IMPORT_SURCHARGE` (11 EUR/t), the delivered
price of HBI from $i$ in $j$ is $c^H_{ij} = PH_i (1+\tau^H_{ij}) + s^H$:

$$
PH_i = HBI_i(QH_i) \qquad \text{(eq\_hbi\_supply\_<form>, no carbon price)}
$$

$$
QH_i = QHD_i + \sum_{j \ne i} QH_{ij} \qquad \text{(eq\_hbi\_mkt)}
$$

$$
QHD_j = QHC_j \, \theta_j \left(\frac{PHC_j}{PH_j}\right)^{\sigma^{HD}}, \qquad
QHM_j = QHC_j \, (1-\theta_j) \left(\frac{PHC_j}{PHM_j}\right)^{\sigma^{HD}} \qquad \text{(eq\_hbi\_ces\_dom, eq\_hbi\_ces\_imp)}
$$

$$
PHC_j = \Big(\theta_j \, PH_j^{\,1-\sigma^{HD}} + (1-\theta_j)\, PHM_j^{\,1-\sigma^{HD}}\Big)^{\frac{1}{1-\sigma^{HD}}}, \qquad
PHM_j = \Big(\sum_{i \ne j} \alpha^H_{ij} \, (c^H_{ij})^{\,1-\sigma^{HM}}\Big)^{\frac{1}{1-\sigma^{HM}}}
$$

$$
QH_{ij} = QHM_j \, \alpha^H_{ij} \left(\frac{PHM_j}{c^H_{ij}}\right)^{\sigma^{HM}}
$$

$$
QHD_j + \sum_{i \ne j} QH_{ij} = \kappa \, QS_{RES,j} \qquad \text{(eq\_hbi\_tonnes)}
$$

$$
PHB_j = \frac{PH_j \, QHD_j + \sum_{i \ne j} c^H_{ij} \, QH_{ij}}{QHD_j + \sum_{i \ne j} QH_{ij}} \qquad \text{(eq\_hbi\_cost)}
$$

$$
PS_{RES,i} = c^{EAF}_i + \kappa \, PHB_i \qquad \text{(eq\_supply\_res\_hbi, replaces the RES curve)}
$$

- $\theta_j$ is steel's calibrated domestic share (`theta_ces`).
- $\alpha^H_{ij}$, the import shares by origin, are set with `--hbi-alpha` (both
  `run_future_scenarios.py` and `run_climate_club.py`):
  - `equal` (default): $1/(n-1)$ for every origin, so costs alone decide where HBI comes from.
    The neutral choice for a market with no observed trade structure.
  - `steel`: the run's calibrated steel shares ($\alpha_{ij}$), so HBI trade follows base-year
    steel trade (cache tag `-asteel`). A sensitivity case: today's large steel exporters
    (CHA, OAS) supply most HBI, and cheap-HBI regions with little steel trade (MEA) export far
    less (REMIND 2035, $\sigma^{HM} = 10$: MEA 8 instead of 31 Mt).
  The shares matter even at high $\sigma^{HM}$: a share ratio $\alpha_i/\alpha_k$ acts like a price
  factor $(\alpha_i/\alpha_k)^{1/\sigma}$, so a ratio of 300 is still worth 15% at $\sigma = 40$. Shares
  calibrated to today's (gas-based, 11 Mt) DRI trade were tried and dropped: on the unit-value
  basis, noisy DRI unit values dominate, and tonnage shares carry today's small DRI market into
  a future one.
- $\sigma^{HD}$, $\sigma^{HM}$ are set with `--hbi-sigma-dom` / `--hbi-sigma-imp` (set values tag the
  cache `-sd<v>` / `-si<v>`), else steel's `sigma_dom` / `sigma_imp`. They don't act separately:
  $PHM_j$ moves towards the cheapest origin's delivered price as $\sigma^{HM}$ rises, so a higher
  $\sigma^{HM}$ also lowers the import price the domestic-vs-import nest sees and raises HBI
  imports at an unchanged $\sigma^{HD}$ (REMIND: HBI trade 77 → 137 Mt in 2035 from
  $\sigma^{HM}$ = 10 to 40).
- Both HBI price indices ($PHM_j$, $PHC_j$) are computed in prices relative to a fixed reference
  price $p^{ref}$ (the mean starting HBI price) and scaled back,
  $PHM_j = p^{ref} (\sum_i \alpha^H_{ij} (c^H_{ij}/p^{ref})^{1-\sigma^{HM}})^{1/(1-\sigma^{HM})}$. This is
  identical to the formula above, but keeps the powers near 1; in absolute prices they underflow
  to 0 for $\sigma^{HM} \geq 20$ and the solve fails.
- Green steel pays the average price per tonne of HBI it uses ($PHB$), including the freight,
  tariffs and surcharge paid on imported HBI. With no HBI trade, $PHB_i = PH_i$ and green steel follows
  the old `combined` curve exactly (tested in `tests/test_hbi_market.py`).
- $\tau^H_{ij}$: freight (OECD ad-valorem, backfilled from UNCTAD) plus tariff, from A_3f's
  `driron` category (HS 720310/720390), at the `--calib-year` (or averaged over its 3-year
  window for `average[-Y]`, as for steel). Pairs or cells without DRI data get the median
  rate (freight and tariff separately). Many ATLAS pairs are filled this way.
- $s^H$: a flat surcharge per tonne of imported HBI used (`--hbi-import-surcharge`, default
  11 EUR/t; a non-default value tags the cache `_hbi-s<value>`). It is part of the delivered
  price, so it shifts the choice towards own HBI and adds to the cost of green steel made from
  imported HBI. Not scaled by the calibration price wedge.
- The bilateral flows $QH_{ij}$ are not model variables: the closed form above is substituted
  into `eq_hbi_mkt`, `eq_hbi_tonnes` and `eq_hbi_cost`. Same equilibrium, $n(n-1)$ fewer rows,
  which keeps ATLAS green-grey (2,187 rows with the HBI market) within the 2,500-row PATH limit
  of the current license. ATLAS green-grey-scrap stays over it, with or without the HBI market.
- The calibration price wedge (`--calib-price-basis mix_adjusted`) scales the HBI curve and
  $c^{EAF}$ alike, as it scales the `combined` curve.

| Equation | ↔ Variable |
| -------- | ---------- |
| `eq_hbi_supply_<form>` | `ph` |
| `eq_hbi_mkt` | `qh` |
| `eq_hbi_ces_dom`, `eq_hbi_ces_imp` | `qhd`, `qhm` |
| `eq_hbi_pc_def`, `eq_hbi_pm_def` | `phc`, `phm` |
| `eq_hbi_tonnes` | `qhc` |
| `eq_hbi_cost` | `phb` |
| `eq_supply_res_hbi` | `psc_e` (RES) |

Reporting: `hbi` (per region: green steel, HBI used/own/imported/exported/produced,
`own_hbi_share`, `hbi_price`, `hbi_cost`, import prices, `c_eaf`) and `qh_ij` (bilateral HBI
flows with producer and delivered prices). `run/plot_hbi_market.py --cache <*_hbi.pkl>` plots
the regional split of green steel by HBI origin, with HBI exports.

---

## Model 2: Legacy Single-Technology Armington-CES (Aggregate Only) -- backup only

The older formulation with no technology differentiation (`_solve_trade_model_no_cet_legacy`).
**It is kept as a backup and is not to be used for single-technology runs**: those run in
Model 1 with one technology's share pinned to 1 (see *Model Variants*). Its supply side
(`eq_supply`, an isoelastic curve anchored on base-year output and price) does not use the
fitted supply curves. With exogenous demand it uses the same tonnage closure as Model 1
(`eq_tonnes ⊥ qdc`: domestic sales + imported tonnes = demand). The equations below are
otherwise kept for reference.

### Parameters

| Name      | Symbol       | Domain | Description                                                   |
| --------- | ------------ | ------ | ------------------------------------------------------------- |
| `eps_s` | $\eta^{S}$ | Scalar | Supply elasticity (eta_s)                                     |
| `A_sup` | $A^{S}_i$  | [i]    | Supply curve intercept: QSC0[i]/Q_SCALE / PD0[i]^$\eta^{S}$ |

### Variables

| Name     | Symbol      | Domain | Type           | Description          |
| -------- | ----------- | ------ | -------------- | -------------------- |
| `pd`   | $P^{D}_i$ | [i]    | Positive       | Domestic price       |
| `psc`  | $PSC_i$   | [i]    | Positive       | Supply price         |
| `pm`   | $PM_j$    | [j]    | Positive       | Import price         |
| `pdc`  | $PDC_j$   | [j]    | Positive       | Composite price      |
| `qsc`  | $QSC_i$   | [i]    | Positive       | Production quantity  |
| `qd`   | $QD_j$    | [j]    | Positive       | Domestic demand      |
| `qm`   | $QM_j$    | [j]    | Positive       | Import quantity      |
| `qdc`  | $QDC_j$   | [j]    | Positive/Param | Total demand         |
| `q_ij` | $Q_{ij}$  | [i, j] | Positive       | Bilateral trade flow |

### Equations

#### Supply

**Power Supply:**

```
eq_supply[i]:  qsc[i] = A_sup[i] * pd[i] ^ eps_s
```

$$
qsc_i = A_{sup,i} \cdot pd_i^{\eta_s}
$$

**Supply-Price Link:**

```
eq_psc_pd[i]:  psc[i] = pd[i]
```

$$
psc_i = pd_i
$$

**Market Clearing:**

```
eq_mkt_qsc[i]:  qsc[i] >= qd[i] + Σ[j≠i] q_ij[i,j]
```

$$
qsc_i \geq qd_i + \sum_{j \ne i} q_{ij}
$$

#### Demand

**Composite Price:**

```
eq_pdc_def[j]:  pdc[j] = (θ_ces[j] * pd[j]^(1-σ_ces) + (1-θ_ces[j]) * pm[j]^(1-σ_ces))^(1/(1-σ_ces))
```

$$
pdc_j = \left( \theta_{ces,j} \cdot pd_j^{1-\sigma_{ces}} + (1-\theta_{ces,j}) \cdot pm_j^{1-\sigma_{ces}} \right)^{\frac{1}{1-\sigma_{ces}}}
$$

**Total Demand:**

```
eq_qdc_dem[j]:  qdc[j] = qdc0[j] * scale_dem[j] * ((pdc[j] / (pdc0[j] + ε)) ^ (-ε_dem))
```

$$
qdc_j = qdc0_j \cdot scale\_dem_j \cdot \left( \frac{pdc_j}{pdc0_j + \epsilon} \right)^{-\epsilon_{dem}}
$$

**Domestic Demand:**

```
eq_ces_dom[j]:  qd[j] = qdc[j] * θ_ces[j] * ((pdc[j] + ε) / (pd[j] + ε)) ^ σ_ces
```

$$
qd_j = qdc_j \cdot \theta_{ces,j} \cdot \left( \frac{pdc_j + \epsilon}{pd_j + \epsilon} \right)^{\sigma_{ces}}
$$

**Import Demand:**

```
eq_ces_imp[j]:  qm[j] = qdc[j] * (1 - θ_ces[j]) * ((pdc[j] + ε) / (pm[j] + ε)) ^ σ_ces
```

$$
qm_j = qdc_j \cdot (1 - \theta_{ces,j}) \cdot \left( \frac{pdc_j + \epsilon}{pm_j + \epsilon} \right)^{\sigma_{ces}}
$$

#### Trade

**Import Price:**

```
eq_pm_def[j]:  pm[j] = (Σ[i≠j] α_imp[i,j] * (pd[i] * (1 + tc[i,j]) + cbam[i,j] + ε)^(1-σ_imp))^(1/(1-σ_imp))
```

$$
pm_j = \left( \sum_{i \ne j} \alpha_{imp,ij} \cdot (pd_i \cdot (1 + tc_{ij}) + cbam_{ij} + \epsilon)^{1-\sigma_{imp}} \right)^{\frac{1}{1-\sigma_{imp}}}
$$

**Bilateral Trade:**

```
eq_qij_dem[i,j] (i≠j):  q_ij[i,j] = qm[j] * α_imp[i,j] * ((pm[j] + ε) / (pd[i] * (1 + tc[i,j]) + cbam[i,j] + ε)) ^ σ_imp
```

$$
q_{ij} = qm_j \cdot \alpha_{imp,ij} \cdot \left( \frac{pm_j + \epsilon}{pd_i \cdot (1 + tc_{ij}) + cbam_{ij} + \epsilon} \right)^{\sigma_{imp}} \quad \text{for} \quad i \ne j
$$

### MCP Matching (Legacy)

| Equation       | ↔ Variable | Description         |
| -------------- | ----------- | ------------------- |
| `eq_supply`  | `pd`      | Supply price        |
| `eq_psc_pd`  | `psc`     | Supply price link   |
| `eq_mkt_qsc` | `qsc`     | Production quantity |
| `eq_pdc_def` | `pdc`     | Composite price     |
| `eq_ces_dom` | `qd`      | Domestic demand     |
| `eq_ces_imp` | `qm`      | Import demand       |
| `eq_pm_def`  | `pm`      | Import price        |
| `eq_qij_dem` | `q_ij`    | Bilateral trade     |
| `eq_qdc_dem` | `qdc`     | Total demand        |

---

## Model 3: CET (Constant Elasticity of Transformation)

### Parameters

| Name          | Symbol             | Domain         | Description                                                    |
| ------------- | ------------------ | -------------- | -------------------------------------------------------------- |
| `sig_cet`   | $\sigma^{CET}$   | Scalar         | CET substitution elasticity between domestic and export supply |
| `eta_sup`   | $\eta^{S}$       | Scalar         | Supply elasticity parameter                                    |
| `theta_cet` | $\theta^{CET}_i$ | [i]            | Domestic-export preference share (CET)                         |
| `qsc0`      | $QSC0_i$         | [i]            | Base-year production quantities (scaled)                       |
| `psc0`      | $PSC0_i$         | [i]            | Base-year supply prices                                        |
| `exp_scale` | $scale_i$        | [r_exp_supply] | Exponential supply curve scale parameter                       |
| `exp_rate`  | $rate_i$         | [r_exp_supply] | Exponential supply curve rate parameter                        |

### Variables

| Name     | Symbol      | Domain | Type           | Description                                      |
| -------- | ----------- | ------ | -------------- | ------------------------------------------------ |
| `pd`   | $P^{D}_i$ | [i]    | Positive       | Domestic price                                   |
| `pe`   | $P^{E}_i$ | [i]    | Positive       | Export price                                     |
| `psc`  | $PSC_i$   | [i]    | Positive       | Aggregate supply price                           |
| `pm`   | $PM_j$    | [j]    | Positive       | Import price                                     |
| `pdc`  | $PDC_j$   | [j]    | Positive       | Composite good price                             |
| `qsc`  | $QSC_i$   | [i]    | Positive       | Quantity produced                                |
| `qd`   | $QD_j$    | [j]    | Positive       | Domestic demand quantity                         |
| `qe`   | $QE_i$    | [i]    | Positive       | Export quantity                                  |
| `qm`   | $QM_j$    | [j]    | Positive       | Import quantity                                  |
| `qdc`  | $QDC_j$   | [j]    | Positive/Param | Total composite demand (exogenous or endogenous) |
| `q_ij` | $Q_{ij}$  | [i, j] | Positive       | Bilateral trade flow                             |

### Equations

#### Supply Side

**Exponential Supply (for regions with exp curves):**

```
eq_qsc_sup_exp[i]:  psc[i] = exp_scale[i] * scale_cost[i] * exp(exp_rate[i] * (qsc[i] / 1e6))
```

$$
psc_i = \text{exp\_scale}_i \cdot \text{scale\_cost}_i \cdot \exp\left( \text{exp\_rate}_i \cdot \frac{qsc_i}{10^6} \right)
$$

**Power Supply (for regions without exp curves):**

```
eq_qsc_sup_pow[i]:  qsc[i] = qsc0[i] * ((psc[i] / (psc0[i] * scale_cost[i])) ^ eta_sup)
```

$$
qsc_i = qsc0_i \cdot \left( \frac{psc_i}{psc0_i \cdot \text{scale\_cost}_i} \right)^{\eta_{sup}}
$$

#### CET Nesting

**CET Price Aggregator:**

```
eq_psc_def[i]:  psc[i] = (θ_cet[i] * pd[i]^(1+σ_cet) + (1-θ_cet[i]) * pe[i]^(1+σ_cet))^(1/(1+σ_cet))
```

$$
psc_i = \left( \theta_{cet,i} \cdot pd_i^{1+\sigma_{cet}} + (1-\theta_{cet,i}) \cdot pe_i^{1+\sigma_{cet}} \right)^{\frac{1}{1+\sigma_{cet}}}
$$

**Export Quantity (CET):**

```
eq_cet_qe[i]:  qe[i] = (1 - θ_cet[i]) * qsc[i] * ((pe[i] + ε) / (psc[i] + ε)) ^ σ_cet
```

$$
qe_i = (1 - \theta_{cet,i}) \cdot qsc_i \cdot \left( \frac{pe_i + \epsilon}{psc_i + \epsilon} \right)^{\sigma_{cet}}
$$

**Domestic Quantity (CET):**

```
eq_cet_qd[i]:  qd[i] = θ_cet[i] * qsc[i] * ((pd[i] + ε) / (psc[i] + ε)) ^ σ_cet
```

$$
qd_i = \theta_{cet,i} \cdot qsc_i \cdot \left( \frac{pd_i + \epsilon}{psc_i + \epsilon} \right)^{\sigma_{cet}}
$$

**Export Sum:**

```
eq_qe_sum[i]:  qe[i] = Σ[j≠i] q_ij[i, j]
```

$$
qe_i = \sum_{j \ne i} q_{ij}
$$

#### Demand Side

**Composite Price (CES):**

```
eq_pdc_def[j]:  pdc[j] = (θ_ces[j] * pd[j]^(1-σ_ces) + (1-θ_ces[j]) * pm[j]^(1-σ_ces))^(1/(1-σ_ces))
```

$$
pdc_j = \left( \theta_{ces,j} \cdot pd_j^{1-\sigma_{ces}} + (1-\theta_{ces,j}) \cdot pm_j^{1-\sigma_{ces}} \right)^{\frac{1}{1-\sigma_{ces}}}
$$

**Total Demand:**

```
eq_qdc_dem[j]:  qdc[j] = qdc0[j] * scale_dem[j] * ((pdc[j] / (pdc0[j] + ε)) ^ (-ε_dem))
```

$$
qdc_j = qdc0_j \cdot \text{scale\_dem}_j \cdot \left( \frac{pdc_j}{pdc0_j + \epsilon} \right)^{-\epsilon_{dem}}
$$

**Domestic Demand (CES):**

```
eq_ces_dom[j]:  qd[j] = qdc[j] * θ_ces[j] * ((pdc[j] + ε) / (pd[j] + ε)) ^ σ_ces
```

$$
qd_j = qdc_j \cdot \theta_{ces,j} \cdot \left( \frac{pdc_j + \epsilon}{pd_j + \epsilon} \right)^{\sigma_{ces}}
$$

**Import Demand (CES):**

```
eq_ces_imp[j]:  qm[j] = qdc[j] * (1 - θ_ces[j]) * ((pdc[j] + ε) / (pm[j] + ε)) ^ σ_ces
```

$$
qm_j = qdc_j \cdot (1 - \theta_{ces,j}) \cdot \left( \frac{pdc_j + \epsilon}{pm_j + \epsilon} \right)^{\sigma_{ces}}
$$

#### Trade

**Import Price:**

```
eq_pm_def[j]:  pm[j] = (Σ[i≠j] α_imp[i,j] * (pe[i] * (1 + tc[i,j]) + cbam[i,j] + ε)^(1-σ_imp))^(1/(1-σ_imp))
```

$$
pm_j = \left( \sum_{i \ne j} \alpha_{imp,ij} \cdot (pe_i \cdot (1 + tc_{ij}) + cbam_{ij} + \epsilon)^{1-\sigma_{imp}} \right)^{\frac{1}{1-\sigma_{imp}}}
$$

**Bilateral Trade:**

```
eq_qij_dem[i,j] (i≠j):  q_ij[i,j] = qm[j] * α_imp[i,j] * ((pm[j] + ε) / (pe[i] * (1 + tc[i,j]) + cbam[i,j] + ε)) ^ σ_imp
```

$$
q_{ij} = qm_j \cdot \alpha_{imp,ij} \cdot \left( \frac{pm_j + \epsilon}{pe_i \cdot (1 + tc_{ij}) + cbam_{ij} + \epsilon} \right)^{\sigma_{imp}} \quad \text{for} \quad i \ne j
$$

### MCP Matching

| Equation           | ↔ Variable | Description                |
| ------------------ | ----------- | -------------------------- |
| `eq_psc_def`     | `psc`     | Supply price determination |
| `eq_cet_qe`      | `pe`      | Export price (CET)         |
| `eq_cet_qd`      | `pd`      | Domestic price (CET)       |
| `eq_qe_sum`      | `qe`      | Export quantity            |
| `eq_pdc_def`     | `pdc`     | Composite price            |
| `eq_ces_dom`     | `qd`      | Domestic demand            |
| `eq_ces_imp`     | `qm`      | Import demand              |
| `eq_pm_def`      | `pm`      | Import price               |
| `eq_qij_dem`     | `q_ij`    | Bilateral trade flows      |
| `eq_qsc_sup_exp` | `qsc`     | Exponential supply         |
| `eq_qsc_sup_pow` | `qsc`     | Power supply               |
| `eq_qdc_dem`     | `qdc`     | Total demand               |

---

## Output Structure

All models return a dictionary with the following keys:

### Common Outputs (All Models)

- `status`: Solver exit status
- `q_ij`: Bilateral trade flows (DataFrame with columns: i, j, quantity)
- `qsc`: Production by region (DataFrame with columns: i, production)
- `qd`: Domestic demand by region (DataFrame with columns: i, q_dom)
- `qm`: Import quantity by region (DataFrame with columns: i, q_imp)
- `qdc`: Total demand by region (DataFrame with columns: i, q_tot)
- `pd`: Domestic prices (DataFrame with columns: i, price_dom)
- `pm`: Import prices (DataFrame with columns: i, price_imp)
- `psc`: Supply prices (DataFrame with columns: i, price_agg)
- `pdc`: Composite prices (DataFrame with columns: i, price_comp)
- `alpha_imp`: Bilateral import shares
- `carbon_policy`: Dictionary with carbon_price, cbam_matrix, and emission_factors
- `co2_emissions`: Dictionary with by_region (MtCO2), global (MtCO2), and unit info

### CET-Specific Outputs

- `pe`: Export prices (DataFrame with columns: i, price_exp)
- `qe`: Export quantities (DataFrame with columns: i, export_vol)

### No-CET CES Nesting Outputs

- `qsc_e`: Per-technology production (DataFrame with columns: e, region, production_e)
- `qd_e`: Per-technology domestic demand (DataFrame with columns: e, region, q_dom_e)
- `qm_e`: Per-technology import demand (DataFrame with columns: e, region, q_imp_e)
- `pd_e`: Per-technology domestic prices (DataFrame with columns: e, region, price_dom_e)
- `psc_e`: Per-technology supply prices (DataFrame with columns: e, region, price_supply_e)
- `pm_e`: Per-technology import prices (DataFrame with columns: e, region, price_imp_e)
- `q_ij_e`: Per-technology bilateral flows (DataFrame with columns: e, i, j, quantity_e)
- `alpha_imp_tech`: Per-technology bilateral import shares
- `_tech_demand_ratio`: Diagnostic metric (should be >0.5)
- `imp_clearing_residual`: Import clearing residual check

---

## Indexes and Dimensions

### Region Index

- **i**: Origin/exporting region
- **j**: Destination/importing region
- **r**: Generic region
- **k**: Summation index (for normalization denominators)

### Technology Index

- **e**: Technology type (fossil, RES)
- **f**: Technology summation index

### Domain Conventions

- `[i]`: Single region (origin)
- `[j]`: Single region (destination)
- `[e, i]`: Technology and origin
- `[e, j]`: Technology and destination
- `[i, j]`: Bilateral (origin-destination pair)
- `[e, i, j]`: Technology-specific bilateral

---

## Scaling and Units

### Quantity Scaling

- Internal model quantities are scaled by `Q_SCALE = 1e6` (tonnes)
- Output quantities are unscaled back to original units
- Column names: production, q_dom, q_imp, q_tot, quantity, export_vol

### Price Units

- Prices are in EUR per tonne
- No scaling applied to prices
- Column names: price_dom, price_imp, price_agg, price_comp, price_exp, price_supply_e, price_dom_e, price_imp_e

---

## Diagnostic Metrics

### tech_demand_ratio

```
tech_demand_ratio = (qd_e_total + qm_e_total) / (qd_agg + qm_agg)
```

- Should be >0.5 for healthy per-technology allocation

### Import Clearing Residual

```
residual = qm_e[e,j] - Σ[i≠j] q_ij_e[e,i,j]
```

- Checks consistency between technology-specific import demand and bilateral flows
- Should be close to zero at equilibrium

---

## Configuration Options

### Green-Grey Nesting Modes

| Mode       | Description                                           | Use Case                                     |
| ---------- | ----------------------------------------------------- | -------------------------------------------- |
| `"ces"`  | Full CES nesting with green/RES and fossil separation | Multi-technology and single-technology runs (single-tech via `tech_share_override`) |
| `"none"` | Legacy aggregate model (Model 2)                      | Backup only; not for single-technology runs  |

### Alpha Green Mode

| Mode                               | Description                                 |
| ---------------------------------- | ------------------------------------------- |
| `"historic"`                     | Use historical alpha values from input data |
| `"homogenous"`/`"homogeneous"` | Equal shares across all origins             |

### Variant Selection

| Variant      | Function                      | Description                              |
| ------------ | ----------------------------- | ---------------------------------------- |
| `"cet"`    | `_solve_trade_model_cet`    | CET with domestic-export transformation  |
| `"no_cet"` | `_solve_trade_model_no_cet` | No CET, with optional green/grey nesting |

### Green/Grey (/Scrap) Share Mode

The model supports data-driven per-technology demand shares using A_5b's regional
DRI_Share/BF_BOF_Share/SCRAP_Share values. Which technologies are actually active in
a given solve is not fixed at exactly `{fossil, RES}` -- it's built from whichever tech
keys the caller populates in `drivers["supply_curves_by_tech"]` (see the `e` Set note
under Sets, above). A caller that never populates a `"scrap"` entry gets the original
2-tech model exactly; one that does gets a 3-tech model with `scrap` included in `e`.

| Mode | Description | Data Source |
|------|-------------|-------------|
| `"equal"` | Equal split among whichever technologies are active for this solve (0.5/0.5 for 2-tech, 1/3 each for 3-tech) | `GREEN_GREY_RES_SHARE` config value used only as the final fallback below |
| `"shares"` | Uses scenario/year/region-specific A_5b shares | `A_5b_REMIND_regional_dri_share_and_steel_demand.parquet` (`A_5b_ATLAS_...parquet` under `REGION_SET="ATLAS"`), columns `DRI_Share`/`BF_BOF_Share`/`SCRAP_Share` |

**2-tech vs. 3-tech under `"shares"` mode**: `SCRAP_Share` only exists as its own
column if `scrap` is an active technology. When it isn't, fossil's share is
`1 - DRI_Share` (i.e. `BF_BOF_Share + SCRAP_Share` combined) rather than `BF_BOF_Share`
alone -- scrap's demand stays folded into fossil's, matching the "combined" (not
"fossil_unabated") supply-curve route group used in that configuration (see Supply
Curves). When `scrap` is active, all three A_5b columns are used directly -- they
already sum to 1.0.

**Fallback Logic** (per active technology):
1. Try exact match: scenario + Year + region (column name resolved per region set --
   `remind_region` for REMIND, `atlas_region` for ATLAS; see `config.model_settings.region_set_column("HBI_SHARE", ...)`)
2. Fallback to: scenario + Year + region="World" (World average) -- REMIND's file carries a
   `World` aggregate row; the ATLAS mirror file does not, so this step never matches under
   `REGION_SET="ATLAS"` and step 3 applies directly instead
3. Final fallback: an equal split across the active technologies, with a warning

**Configuration**:
```python
# In config/model_settings.py
GREEN_GREY_SHARE_MODE = "equal"  # or "shares"
GREEN_GREY_RES_SHARE = 0.5       # Fallback value, "equal" mode's 2-tech case only
```

**CLI Usage**:
```powershell
# Equal split (default, backward compatible; 0.5/0.5 for green-grey, 1/3 each for green-grey-scrap)
python run/run_future_scenarios.py --run-model green-grey --model --green-grey-share-mode equal

# Use A_5b share data
python run/run_future_scenarios.py --run-model green-grey --model --green-grey-share-mode shares

# 3-tech (fossil vs RES vs scrap)
python run/run_future_scenarios.py --run-model green-grey-scrap --model --green-grey-share-mode shares
```

Also selectable: `"single-RES"`/`"single-fossil"`/`"single-scrap"` -- these pin one
technology's share to 1.0 (the rest to 0.0) via `drivers["tech_share_override"]`
(a per-tech dict), collapsing the CES nest to a single technology while keeping every
active tech structurally present in `e`. **This is the way to run single-technology
scenarios.** (`--run-model single-res` etc. currently still route to the legacy aggregate
model, Model 2, which is a backup and should not be used for single-technology results --
see *Model Variants*.) `"single-scrap"` requires `--run-model green-grey-scrap`, since
scrap is only a structurally active technology in that bundle.

**Impact on Model**:
- Controls the `beta_dom` and `beta_imp` parameters in the CES nesting
- Determines the initial split between technologies' production in each region
- Affects per-technology supply curves and demand allocation

**Carbon pricing by technology**: fossil pays the full region carbon price/CBAM based on
the fossil emission factor; RES stays exempt (`0.0`); when scrap is active it pays its own
carbon price/CBAM based on the scrap-EAF emission factor. Which emission factors are used is
described under [Emission factors (CO2 intensities)](#emission-factors-co2-intensities); see
`src/policy.py`'s `compute_carbon_policy` docstring for the exact formulas.

---

## Model Selection Guide

| Use Case                          | Recommended Variant | Nesting Mode |
| --------------------------------- | ------------------- | ------------ |
| Future projections (multi-tech)   | no_cet              | ces          |
| Single-technology runs            | no_cet              | ces + `--green-grey-share-mode single-<tech>` |
| Sensitivity analysis (sigma_tech) | no_cet              | ces          |
| Historical validation (current)   | no_cet              | none (legacy model; to be migrated) |

The legacy aggregate model (`green_grey_nest="none"`) is a backup and is not recommended for
any new single-technology work.

**Note**: The CET variant (`cet`) is deprecated and not recommended for new work. Use `no_cet` with `green_grey_nest="ces"` for multi-technology analysis instead.

---

## Carbon Pricing and CBAM Implementation

### Overview

The model implements **additive per-unit carbon pricing** for fossil steel production with optional CBAM (Carbon Border Adjustment Mechanism). This is a **key change** from previous multiplicative approaches.

### Carbon Price Calculation

**Additive Carbon Cost (Per-unit):**
- Formula: `carbon_cost[region] = emission_factor[region] * carbon_price[region]` (EUR/t steel)
- Applied **only to fossil technology**: `carbon_price_tech["fossil", i] = carbon_cost[i]`
- **RES technology exempt**: `carbon_price_tech["RES", i] = 0`

**Implementation in Equations:**
- Supply curve: `psc_e[e,i] = exponential_supply + carbon_price_tech[e,i]`
- Domestic price: `pd_e[e,i] = psc_e[e,i] + carbon_price_tech[e,i]`

### CBAM (Border Adjustment)

**Bilateral CBAM:**
- Formula: `cbam[i,j] = emission_factor[i] * max(0, carbon_price[j] - carbon_price[i])`
- `carbon_price` here is the per-CO2 price (EUR/tCO2), not the per-tonne-steel carbon cost, so regions with the same CO2 price never face a CBAM between them, whatever their emission factors
- Applied to imports when importing region `j` has higher carbon price than exporting region `i`
- Integrated into import price calculations in trade equations

### Carbon-policy coalition (`--coalition`)

Each region $r$ in the coalition $C$ adopts EUR's CO2 price: $p_r := p_{EUR}$ for all $r \in C$
(`policy._resolve_carbon_prices`, before any instrument is computed). Every instrument then
follows from the formulas above and below without further change:

- domestic carbon cost: $ef_{e,r} \cdot p_{EUR}$
- CBAM on imports from less-priced regions
- export rebate on exports to less-priced regions
- the averaged-basis gaps

For $i, j \in C \cup \{EUR\}$, $gap_{ij} = 0$, so members trade with each other free of CBAM and
rebate, as within the EU.

### CBAM basis (`--cbam-basis`)

Which emission intensity the CBAM (and the export rebate) is charged on. Green/grey(/scrap)
model only; a single-technology solve has one good, so every basis equals `tech` there.

| Basis | Charge per tonne of tech $e$ shipped $i \to j$ | RES |
|---|---|---|
| `tech` (default) | $ef_{e,i} \cdot gap_{ij}$ | exempt |
| `import_mix` | $\overline{ef}^{imp}_{ij} \cdot gap_{ij}$, same for every tech | pays |
| `production_mix` | $\overline{ef}^{prod}_{i} \cdot gap_{ij}$, same for every tech | pays |

with $gap_{ij} = \max(0, p_j - p_i)$ for the CBAM and $\max(0, p_i - p_j) \cdot$
`export_subsidy_pct` for the rebate (per-CO2 prices, EUR/tCO2; `policy.compute_cbam_gaps`),
and the averages

$$
\overline{ef}^{imp}_{ij} = \frac{\sum_e ef_{e,i}\, q_{ij,e}}{\sum_e q_{ij,e}}, \qquad
\overline{ef}^{prod}_{i} = \frac{\sum_e ef_{e,i}\, qsc_{e,i}}{\sum_e qsc_{e,i}}
$$

($ef_{RES,i} = 0$). `import_mix` is bilateral: the average of what $i$ actually ships to $j$.

**Endogenous averages.** Both averages depend on solved quantities, so they are model
variables (`ef_imp[i,j]`, `ef_prod[i]`), each defined by the equation above (`eq_ef_imp` /
`eq_ef_prod`, in ratio form with an $\epsilon$ guard) and matched to it in the MCP. Exporters
take the charge as given and it equals the realised mix in equilibrium, so one solve is
enough -- no outer iteration. The averaged charge replaces `cbam_tech`/`export_subsidy_tech`
(set to 0) in `eq_pm_e_def` and `eq_qij_dem`; the domestic carbon price stays per technology.
The averages are bounded to $[0, \max_e ef_{e,i}]$ (never binding at a solution).
`import_mix` solves in two stages: first with `ef_imp` held at its starting value (an ordinary
fixed-charge CBAM), then released, warm-started from that point. Started cold, the
bilateral average swings with the tech mix of single flows and could drag PATH to a spurious
corner (all prices at their floor). Pairs without a gap have `ef_imp` fixed at 0; a
technology that `tech_share_override` keeps out of every import nest carries no border charge.

**Economics.**
- `import_mix`: one charge for every tonne from $i$, so the CBAM no longer changes the
  green/grey price ratio of $i$'s exports. There is no green incentive at the border; the
  charge only shifts demand between origins and towards domestic supply.
- `production_mix`: the charge depends on the exporter's whole production, not on what it
  ships, so shipping only green steel to the CBAM region no longer lowers it. This closes
  the resource-shuffling channel; only changing the home production mix lowers the charge.
- Under both, RES exports pay the averaged CBAM and draw the averaged rebate.

**Reporting.** `carbon_policy["cbam_tech"]` / `["export_subsidy_tech"]`
($\{(e,i,j): \text{EUR/t}\}$) hold what was actually charged under any basis, and
`carbon_policy["cbam_ef_avg"]` holds the solved averages. `p_ij_e`, `money_flows` and
`club_payoff` use the charged values; `cbam_matrix*` remain the per-tech reference values.

**Blend of the per-tech and the import-average CBAM (`--cbam-import-weight W`).** With the
`tech` basis, a weight $w \in [0, 1]$ mixes the two charges:

$$
cbam_{e,ij} = gap_{ij} \left[(1 - w)\, ef_{e,i} + w\, \overline{ef}^{imp}_{ij}\right],
$$

and the export rebate the same way. $w = 0$ is the `tech` basis, $w = 1$ equals
`import_mix`. In the solver the per-tech parameters are scaled by $(1 - w)$ and
$w \cdot gap_{ij} \cdot \overline{ef}^{imp}_{ij}$ is added, with $\overline{ef}^{imp}_{ij}$ solved as
for `import_mix` (same equation, bounds and two-stage solve). Cache keys get
`_cbam-impw<pct>`, cache meta and `carbon_policy` record `cbam_import_weight`.

The export rebate can take its own weight $w_r$ (`--cbam-rebate-import-weight`, default
$w_r = w$): $rebate_{e,ij} = rgap_{ij} [(1 - w_r)\, ef_{e,i} + w_r\, \overline{ef}^{imp}_{ij}]$,
with $\overline{ef}^{imp}_{ij}$ here the mix of EUR's own exports to $j$. In the solver both
weights scale their gap parameter ($w \cdot gap$, $w_r \cdot rgap$) inside the common wedge
$\overline{ef}^{imp}_{ij}(w\, gap_{ij} - w_r\, rgap_{ij})$. Unequal weights get the cache-key tag
`_cbam-impw<pct>-rbw<pct>`; `run_cbam_mix_sweep.py --rebate-weights` runs a $w \times w_r$ grid
(equal-weight points reuse the 1-D sweep's caches) and `plot_cbam_mix_sweep.py
--rebate-weights` plots its CBAM + export-rebate results as line families.
`run/run_cbam_mix_sweep.py` runs a sweep over $w$; `run/plot_cbam_mix_sweep.py` plots global
CO2, green imports to EUR, green production (global/EUR/non-EUR), the EUR / non-EUR
resource-shuffling changes vs DOMESTIC and the shuffling factor against $w$.

### Emission factors (CO2 intensities)

Selected with `--co2-int-src` (`run_future_scenarios.py`, `run_climate_club.py` and the
`viz_*` sensitivity CLIs; default `steel-iq`):

- **`steel-iq`** (default): Steel-IQ plant-level intensities from
  `A_7b_steel_iq_CO2_intensity_{REMIND,ATLAS}_{route_group}.parquet`. Each technology uses the
  **same route group and Steel-IQ scenario as its supply curve**:

  | Setup | Fossil | Scrap-EAF | RES |
  |---|---|---|---|
  | green-grey, single-fossil | `combined` | – | 0 |
  | green-grey-scrap, climate club `--include-scrap` | `fossil_unabated` | `scrap_eaf` | 0 |
  | single-scrap | – | `scrap_eaf` | – |
  | single-RES | – | – | 0 |

  A `steel_iq-<scenario>` grey supply source (e.g. `steel_iq-iron_ore_up10`) selects the
  intensities of that same scenario (`mode = "steel-iq_<scenario>"`). Only the 2026 snapshot
  is used, held constant over all projection years, and the intensities do not depend on the
  REMIND scenario (NPi/PkBudg). Under ATLAS, regions missing from a file (CAM and WSA in
  `fossil_unabated`) take their parent REMIND region's value (LAM and SSA).
- **`remind`**: the REMIND-route-share-weighted CBAM intensities of
  `A_7_CBAM_merged{,_ATLAS}.parquet` (`Weighted_CO2_intensity` for fossil, `SCRAP-EAF` for
  scrap), by REMIND scenario and year.

History validation (`run/run_history_validation.py`) solves every historical year **without
carbon policy** (`carbon_tax_enabled=False`, which also disables CBAM and the export subsidy),
so no emission factors enter it.

In code: `src/projection.py::load_steel_iq_emission_factors` loads them next to the curves in
`load_raw_future_inputs`, and they reach `compute_carbon_policy` as
`drivers["emission_factor"]` / `drivers["emission_factor_scrap"]`, which take precedence over
A_7. The route-group decision is shared with the curves via
`config.model_settings.resolve_grey_route_group`.

### CBAM Mode Control

The model supports four carbon-pricing modes via the `--co2price` CLI argument (see `docs/user_guide.md` for full CLI reference):

| Mode | Carbon Tax | CBAM | Use Case |
|------|--------------|------|----------|
| `"all"` (default) | Runs all three combinations below | Runs all three combinations below | Full comparison sweep |
| `"cbam"` | Enabled | Enabled | Full carbon pricing only |
| `"domestic"` | Enabled | Disabled | Domestic carbon tax only, no border adjustment |
| `"none"` | **Forced to 0** | Disabled | No carbon costs |

**Important**: CBAM is only ever applied when the domestic carbon tax is also enabled — there is no "CBAM without carbon tax" combination. When `--co2price none` is selected, all carbon prices are forced to 0 in `policy.py`, disabling both domestic carbon taxes and CBAM border adjustments.

### Scenario Naming Convention

When `--co2price all` is used, scenario names include suffixes for each of the three configurations:
- `Baseline_NO_CO2PRICE`: No carbon pricing at all
- `Baseline_DOMESTIC_CO2PRICE`: Domestic carbon tax only, no CBAM
- `Baseline_CBAM`: Full carbon pricing with CBAM border adjustment

This allows for direct comparison of results with and without carbon policy impacts. When `--co2price cbam`/`domestic`/`none` is used instead, scenario names carry no suffix.

### Mathematical Changes from Previous Version

**Before (Multiplicative - DEPRECATED):**
```
# ❌ OLD: Multiplicative cost scaling
effective_cost_scale[i] = 1.0 * (1.0 + carbon_cost[i] / PSC0[i])
psc_e[e,i] = exp_supply_curve(...) * scale_cost_tech[e,i]  # scale_cost_tech included carbon cost multiplier
```

**After (Additive - CURRENT):**
```
# ✅ NEW: Additive per-unit carbon cost
carbon_price_tech["fossil", i] = emission_factor[i] * carbon_price[i]  # EUR/t steel
carbon_price_tech["RES", i] = 0.0  # No carbon cost for RES

# Additive implementation
psc_e[e,i] = exp_supply_curve(...) + carbon_price_tech[e,i]
pd_e[e,i] = psc_e[e,i] + carbon_price_tech[e,i]
```

This change ensures that carbon costs are applied as **per-unit additive costs** rather than **ad-valorem (percentage) markups**, which is more economically realistic for carbon pricing.

---

## Plastics Trade Model (`--good plastics`)

Besides steel, the same Armington core runs on a **primary-plastics composite good**.
Configuration lives in `config/model_settings.py` (`GOOD` / `GOODS` / `GOOD_SETTINGS`,
`DEFAULT_ELAS_PLASTICS`, `ELASTICITY_PROFILES_PLASTICS`, `GOOD_FILE_OVERRIDES`) and is selected
with `--good plastics` on `run_history_calibration.py`, `run_history_validation.py` and
`run_future_scenarios.py`.

### Scope

Primary plastics follow the **UNEP NGP** Tool T1.4a "Primary" HS codes (encoded in the
data-pipeline `config.yaml` as `plastics_materials`): polymers in primary forms (HS 3901 splits,
3902-3912, 3914 - **excluding** 3913 natural polymers) plus synthetic rubber (HS 4002). The model
runs on the `primary_plastics` composite category of the A_3f trade input. Production and demand
use the matching mass scope (polymers + rubbers, textile fibres excluded).

### Inputs

| Input | File | Source |
| ----- | ---- | ------ |
| Trade flows, unit values, transport costs, tariffs | `A_3f_..._REMIND.parquet`, category `primary_plastics` | BACI / UNCTAD / OECD via the data pipeline |
| Production (historic, for calibration) | `A_4c_plastics_production_REMIND.parquet` (kt) | remind-mfa `production_by_region_year.csv` |
| Fabrication demand (history + projections) | `A_6c_plastics_fabrication_data_REMIND.parquet` (Mt) | remind-mfa `primary_market__fabrication.csv` |

Both remind-mfa inputs exist only at REMIND-H12 resolution, so plastics runs require
`--region-set REMIND` (enforced by `ms.check_region_set_for_good`).

### Supply representation: isoelastic, no cost curves

Plastics has no equivalent of steel's fitted supply cost curves (TRACE/GSCT/Steel-IQ). Instead,
every (technology, region) pair gets a `supply_curves.ElasticitySupplyCurve` anchored at that
region's own calibrated base-year point:

```
qsc[e,i] = QSC0[i] * ((psc[e,i] - carbon_price[e,i]) / PD0[i]) ** eta_s
```

where `PD0` is the export-weighted unit value from A_3f and `QSC0` is remind-mfa production, both
taken from the plastics validation cache. These drivers are built by
`projection.build_plastics_supply_curve_drivers()` and passed as
`drivers["supply_curves_by_tech"]` exactly like steel's fitted curves - the CES nest dispatches on
the curve's registry type (`"elasticity"`), so **no solver code is plastics-specific**. The curves
are year-invariant by construction, and the elasticity comes from the active elasticity profile,
so `--elasticity-profile eta_s_1.0` genuinely changes the supply response.

### No technology differentiation

Plastics has no green/grey split. Rather than falling back to the older single-technology
aggregate model, plastics projections keep the full-featured green/grey CES nest and **collapse it
to a single technology** everywhere via `drivers["tech_share_override"]`
(`--green-grey-share-mode single-fossil` -> `{"fossil": 1.0, "RES": 0.0}`). All demand and
production therefore sit in one technology bucket while every feature of the CES-nest model
(bilateral per-tech flows, price aggregators, diagnostics, reporting) stays available.

`--run-model` is restricted to `green-grey` for plastics: the `single-*`/`both` bundles build
demand from REMIND technology shares (A_5b) and `green-grey-scrap` needs scrap-EAF curves -
neither exists for plastics.

### Carbon pricing and CBAM: not yet applicable

The CO2 intensities in `A_7_CBAM_merged.parquet` (`Weighted_CO2_intensity`) are **t CO2 per t
steel**, weighted over BF-BOF / DRI-EAF / SCRAP-EAF by REMIND technology shares. They would be
wrong for plastics, whose emissions come from steam cracking and polymerisation. Plastics runs
therefore require `--co2price none`, which zeroes every carbon price, CBAM rate and export
subsidy (`src/policy.py`). Adding plastics carbon policy later means supplying plastics emission
intensities - `compute_carbon_policy` already accepts a `drivers["emission_factor"]` override,
which is the natural extension point.

### Elasticities

| Parameter | Value | Source / rationale |
| --------- | ----- | ------------------ |
| `sigma_dom` | 3.3 | GTAP chemicals/rubber/plastics domestic-vs-import substitution; USITC PET resin staff estimate (4-7, pub 5298 p. II-31f) supports the `sigma_dom_5.5` sensitivity profile |
| `sigma_imp` | 6.6 | GTAP among-import-origins substitution ("rule of two") |
| `eta_s` | 2.0 | USITC PET resin domestic supply elasticity 1-3 (pub 5298 p. II-31), midpoint; short-run polymer supply is capacity-constrained (< ~1), long-run regional cost curves near-flat (> ~3). Sensitivity profiles: 0.5 / 1.0 / 1.5 / 3.0 |
| `eps_d` | 0.1 | USITC PET resin demand elasticity -0.25 to -0.75 (inelastic); steel default kept |
| `sigma_tech` | n/a | Irrelevant: with shares pinned to 1/0 there is no substitution between technologies |

References: USITC Pub. 5298 (*Polyethylene Terephthalate Resin from Canada, China, India and
Oman*, First Review, March 2022), Part II "Elasticity estimates"; GTAP behavioural parameters for
the chemicals/rubber/plastics sector.

---

## File Generated

This documentation is based on `src/core_equation.py` in the ATLAS-Trade model.
