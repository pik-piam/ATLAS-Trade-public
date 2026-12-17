# Calibration price basis

How the base-year price of each region is chosen when the demand side is calibrated
(`--calib-price-basis` in `run/run_future_scenarios.py`, code in `src/calib_prices.py`).
The default for steel is Option 2 (`mix_adjusted`); plastics, which has no supply cost
curves, always uses the observed unit value (`unit_value`).

---

## 1. The problem

The demand side of the model is an Armington CES system. Its preference parameters are
backed out from base-year (2022) shares and prices:

```
alpha_ij = (q_ij / QM_j) * (p_ij / PM_j)^sigma_imp        origin weights (import nest)
theta_j / (1 - theta_j) = (qd_j / QM_j) * (pd_j / pm_j)^sigma_dom   domestic vs import
```

The observed shares are data; the prices are a modelling choice. Whatever price level a
region is given in calibration, its preference parameter is scaled by that price raised to
sigma (6 to 8). The projection must start from the same prices, or the base year is not
reproduced and every share jumps by (calibration price / projection price)^sigma.

Until now:

- **Calibration price** = observed export unit value of `HS72_core` (BACI value / tonnes).
  This mixes finished and specialty products: EUR and USA ship coated sheet, stainless and
  alloy steel; MEA and REF ship semis and rebar. In 2022 the unit values range from
  618 EUR/t (MEA) to 1,653 EUR/t (SSA).
- **Projection price** = Steel-IQ crude-steel cost curves, which are much flatter
  (about 420 to 610 EUR/t).

At sigma = 8 this mismatch dominates the projections: with no carbon price, EUR and USA
become large net exporters and MEA's domestic production collapses.

The three options below replace the calibration price. All three keep the calibration year
(2022), recalibrate alpha, theta and PM0 at run time, and leave the model equations
unchanged.

---

## 2. Building blocks shared by the options

### 2.1 The A_3h export product-mix index (data pipeline)

`A_3h_export_mix_index_{REMIND,ATLAS}.parquet`, built by
`src/pre_processing/A_3h_export_mix_index.py` in the data pipeline.

**Input.** The outlier-corrected country-to-country trade flows at HS6 product level
(`A_3d2`, the same input A_3e/A_3f use), restricted to exactly the model's product scope
`HS72_core` (chapter 72 minus scrap, ferro-alloys, pig iron and DRI) and to flows *between*
regions of the chosen region set (intra-region trade is not modelled). Rows without a
quantity are dropped. Tonnes match A_3f's `HS72_core` exactly.

A_3h answers one question per exporter region and year: *is the region's export unit
value high because it ships expensive products, or because it charges more for the same
products?* It does so in two ways, (a) an exact shift-share decomposition, which the
options use, and (b) a fixed-effects regression, which serves as a diagnostic.

#### (a) Shift-share price index (used by Options 1 and 2)

The idea is to revalue each region's export basket at world prices. If the region's
unit value is high only because of what it ships, the revalued basket is as expensive as
the actual one; if it charges more for the same products, the actual basket is more
expensive than the revalued one.

**Step by step**, for exporter region i in year t, using all inter-region flows in scope:

1. **World price of each HS6 product k**, over all exporters:
   `p_k = sum_i V_ik / sum_i Q_ik` (value and tonnes). The world average over all products
   is `p_w = sum V / sum Q`.
2. **The region's basket**: its tonnage share of each product, `s_ik = Q_ik / Q_i`, and
   its own unit value per product, `p_ik = V_ik / Q_ik`.
3. **Actual unit value**: `uv_i = sum_k s_ik * p_ik`.
4. **Counterfactual unit value**, the same basket at world prices: `uv*_i = sum_k s_ik * p_k`.
5. **The three indices**, all relative to the world average of the same year:

```
uv_idx_i    = uv_i  / p_w      how expensive the region's exports are overall
mix_idx_i   = uv*_i / p_w      the product-mix effect alone
price_idx_i = uv_i  / uv*_i    the region's own pricing, product by product
                               ( = sum_k s_ik p_ik / sum_k s_ik p_k )

uv_idx_i = mix_idx_i x price_idx_i      (exact)
```

**Worked example.** Two products: rebar (world price 600 EUR/t) and coated sheet
(1,200 EUR/t), traded 50/50 worldwide, so `p_w = 900`.

| | Basket (rebar / sheet) | Own prices | uv | uv* (world prices) | uv_idx | mix_idx | price_idx |
|---|---|---|---|---|---|---|---|
| Region A | 20% / 80% | 660 / 1,320 (10% above world) | 1,188 | 1,080 | 1.32 | 1.20 | 1.10 |
| Region B | 80% / 20% | 600 / 1,200 (world) | 720 | 720 | 0.80 | 0.80 | 1.00 |

A's 32% premium splits into 20% from its product mix and 10% from its own pricing.
B is cheap purely because of its mix.

**Properties.**

- *Like-for-like.* `price_idx` compares the region's prices with world prices product by
  product, weighted by what the region actually ships (a Paasche-type index). It is the
  same split Boorstein & Feenstra (1991) use for US steel imports (section 4).
- *Granularity matters.* The finer the products, the more of the gap is recognised as mix.
  A_3h computes the split at HS6 level (`*_hs6`, 137 codes for EUR in 2022) and at the
  level of the 14 worldsteel categories (`*_cat`). Within a category, carbon, stainless
  and alloy steel can differ by a factor of three. For EUR in 2022 the categories find a
  mix effect of only 1.07 (price 1.37); HS6 finds 1.21 (price 1.21). The model uses HS6.
- *What stays in `price_idx`.* Everything except the HS6 product mix: production cost
  differences, markups and protected home markets, quality within an HS6 code, and the
  choice of destination markets (selling to high-price markets raises the realised price).
- *Limits.* A product that one region dominates has a world price close to that region's
  own price, so the region looks "average" for it. Quality differences inside an HS6
  code remain in `price_idx`.

#### (b) Fixed-effects regression (diagnostic only)

A_3h also stores a tonnage-weighted fixed-effects regression of log unit values on
exporter, HS6-product and destination effects (`fe_all`, `fe_carbon`). No option uses it;
it serves as a check of what remains in `price_idx`. The ratio `price_idx / fe` shows how
much of a region's mix-adjusted premium comes from the markets it sells to (e.g. CAZ 1.16
vs 1.07, as it sells largely into the US market).

#### Averages 2019 to 2023 (REMIND, geometric means)

| Region | uv_idx | mix_idx (HS6) | price_idx (HS6) = r_i | mix_idx (categories) | fe_all | fe_carbon | Stainless + alloy share |
|---|---|---|---|---|---|---|---|
| CAZ | 1.13 | 0.97 | 1.16 | 1.07 | 1.07 | 1.07 | 20% |
| CHA | 1.04 | 1.16 | 0.90 | 1.13 | 0.98 | 0.98 | 29% |
| EUR | 1.49 | 1.22 | 1.23 | 1.08 | 1.17 | 1.10 | 31% |
| IND | 0.96 | 1.02 | 0.94 | 0.95 | 0.99 | 1.01 | 12% |
| JPN | 1.02 | 0.95 | 1.07 | 1.03 | 1.12 | 1.08 | 22% |
| LAM | 0.86 | 0.80 | 1.08 | 0.82 | 0.96 | 0.99 | 19% |
| MEA | 0.66 | 0.72 | 0.92 | 0.79 | 0.91 | 0.93 | 3% |
| NEU | 0.87 | 0.90 | 0.97 | 0.95 | 0.95 | 0.97 | 9% |
| OAS | 1.10 | 1.12 | 0.99 | 1.05 | 0.99 | 1.00 | 21% |
| REF | 0.67 | 0.74 | 0.91 | 0.82 | 0.86 | 0.95 | 8% |
| SSA | 1.61 | 1.69 | 0.96 | 1.18 | 0.95 | 0.99 | 38% |
| USA | 1.60 | 1.22 | 1.31 | 1.11 | 1.38 | 1.34 | 33% |

Reading example: SSA's high unit value (1.61) is almost entirely product mix (1.69, mostly
South African stainless); its own pricing is slightly below average (0.96). USA's is half
mix (1.22) and half own pricing (1.31).

#### What enters the model from A_3h

```
r_i = geometric mean over 2019-2023 of price_idx_hs6[i, t]       relative mix-adjusted price
W   = world average export unit value of the calibration year (EUR/t)
```

The five-year average dampens the 2022 energy-price spike and year-to-year noise; the
calibration year itself stays 2022.

### 2.2 Steel-IQ cost at observed output (used by Options 2 and 3)

The grey supply side of the projections is the Steel-IQ cost curve per region
(`A_11d_steel_iq_supply_curve_selected_fit_*_combined.parquet`): a fitted marginal-cost
curve price = c_i(q) (power, exponential or linear form, selected upstream per region),
derived from Steel-IQ's plant-level production costs.

For calibration:

1. **Route group `combined`** (blast furnace and scrap EAF together), for *all* runs,
   including three-technology runs that use `fossil_unabated` + `scrap_eaf` in projection.
   2022 was a grey-steel world, so the calibration is grey-only, and one calibration serves
   both model setups.
2. **Fit year nearest to 2022**: the `baseline_2026` row (`nearest_fit_year`), i.e. the
   same curve the projection uses for its first years.
3. **Evaluation point**: each region's observed 2022 crude-steel production (A_4,
   category `crude`), capped at the curve's `max_supply_Mt`. The cap binds for CHA, LAM,
   MEA and REF, whose 2022 output exceeds Steel-IQ's 2026 capacity; they are priced at the
   top of their curve.

```
c_i = c_i(min(q_i,2022 ; max_supply_i))         EUR/t, from the 2026 Steel-IQ curve
```

The resulting alpha and theta are copied unchanged to every technology (fossil, RES,
scrap), as the model already does: preferences attach to the **origin region**, not to the
technology. Green steel made in EUR inherits EUR's preference weight.

### 2.3 Trade-cost rescaling (all options)

Freight and tariff rates in the model are ad valorem, observed as shares of the unit value.
Applied unchanged to a lower reference price they would shrink the EUR/t wedge (by about
half under Option 3). Each exporter's rate is therefore rescaled so the 2022 wedge in
EUR/t is unchanged:

```
tc'_ij = tc_ij * uv_i / P0_i
```

In projections the rescaled rate is still applied multiplicatively, so freight scales with
the price level from there on.

---

## 3. The three options

All three set the base-year reference price P0_i per region; the rest of the calibration
(`calibrate_model_params`) is unchanged. Setting: `--calib-price-basis` in
`run/run_future_scenarios.py`; code in `src/calib_prices.py`. Default: Option 2
(`mix_adjusted`); `unit_value` gives the old validation-cache calibration.

### Option 1: `mix_adjusted_uv` (mix-adjusted unit value)

```
P0_i = W * r_i
```

The observed price level and spread, with only the product mix removed. The projection is
unchanged (cost curves, no wedge).

### Option 2: `mix_adjusted` (relative mix-adjusted prices on the cost level, with a wedge)

```
Gamma_i = (r_i / c_i) / G        G: production-weighted mean of r_i / c_i, so mean(Gamma) = 1
P0_i    = Gamma_i * c_i          ( = L * r_i, with L about 511 EUR/t in 2022 )
```

Calibration uses Option 1's *relative* prices, but at the Steel-IQ cost *level*. To keep
the base year consistent, the projection multiplies **every technology's** supply curve of
region i by Gamma_i (only the cost part; the carbon price and CBAM are added on top,
unscaled):

```
p_e,i,t = Gamma_i(t) * c_e,i(q) + carbon cost
Gamma_i(t) = 1 + (Gamma_i - 1) * f(t)      f = 1 ("constant", default) or a linear fade to 1
```

Gamma_i is the region's premium over its own production cost that the mix-adjusted data
show, relative to the average region. The "absolute" variant (keeping the common factor
G, about 1.9) was rejected: that factor is mostly finishing costs and the 2022 margin
boom, and would halve the weight of the carbon price and double the green cost premium for
every region.

Further switches change Option 2 (all `mix_adjusted` only; cache-key tags in brackets):

- `--price-wedge-path linear_to_<YYYY>` (`-lin<YYYY>`): Gamma_i fades linearly to 1 between
  the calibration year and YYYY (default `constant`).
- `--wedge-avg` (`-gavg`): Gamma_i (and G) as the geometric mean of the yearly wedges over
  PRICE_REF_YEARS (2019-2023), each year with its own production, instead of the calibration
  year's; P0_i = Gamma_i * c_i at the calibration year.
- `--wedge-lambda LAMBDA` (`-l<100*LAMBDA>`): keep Gamma_i**LAMBDA in base prices and curves;
  the rest goes into alpha/theta. 1 is Option 2 (default), 0 is Option 3.
- `--wedge-benchmark median` (`-gmed`): Gamma_i is divided by its production-weighted
  median M (weights: mean production over PRICE_REF_YEARS with `--wedge-avg`, else the
  calibration year's), so the median region gets Gamma = 1 and is priced at its own cost.
  With China above half of world output, that region is China. All Gammas move by the same
  factor, so relative base-year prices, alpha and theta are unchanged; only the price
  level moves (P0_i = Gamma_i * c_i = r_i * c_CHA / r_CHA). The default `mean` keeps
  mean(Gamma) = 1.
- `--wedge-form add` (`-add`, "Option 2b"): the projection shifts every technology's curve
  of region i by a constant instead of multiplying it:

  ```
  p_e,i,t = c_e,i(q) + m_i(t) + carbon cost        m_i(t) = (Gamma_i(t) - 1) * c_i  (EUR/t)
  ```

  Base-year prices are the same as with `mult` (at the calibration output both give
  Gamma_i * c_i). Away from it, the curve keeps its EUR/t slope, and the green-grey cost
  gap, and so the carbon price at which green becomes competitive, is the same as with cost
  prices (Option 3).
  Exponential curves become the internal type `exp_off` (scale * exp(rate * q) + offset).

### Option 3: `cost` (Steel-IQ cost at observed output)

```
P0_i = c_i
```

Calibration at the same prices the projection starts from. Everything the cost
differences do not explain in the observed shares (product mix, quality, home bias,
destination choice, contracts, protection, and any error in Steel-IQ's cost levels) is
absorbed into alpha and theta.

### 2022 reference prices (REMIND, EUR/t)

| Region | Unit value | Option 1 | Option 2 | Option 3 = c_i | r_i | Gamma_i | Curve capped |
|---|---|---|---|---|---|---|---|
| CAZ | 1,105 | 1,181 | 595 | 521 | 1.16 | 1.14 | |
| CHA | 1,063 | 916 | 462 | 487 | 0.90 | 0.95 | yes |
| EUR | 1,493 | 1,247 | 628 | 570 | 1.23 | 1.10 | |
| IND | 986 | 956 | 482 | 421 | 0.94 | 1.15 | |
| JPN | 966 | 1,090 | 549 | 456 | 1.07 | 1.21 | |
| LAM | 957 | 1,095 | 551 | 496 | 1.08 | 1.11 | yes |
| MEA | 618 | 932 | 469 | 611 | 0.92 | 0.77 | yes |
| NEU | 886 | 989 | 498 | 540 | 0.97 | 0.92 | |
| OAS | 1,128 | 1,000 | 504 | 546 | 0.99 | 0.92 | |
| REF | 675 | 925 | 466 | 476 | 0.91 | 0.98 | yes |
| SSA | 1,653 | 970 | 489 | 466 | 0.96 | 1.05 | |
| USA | 1,627 | 1,332 | 671 | 516 | 1.31 | 1.30 | |

W (2022) = 1,016 EUR/t. Spread of P0 (max/min): unit value 2.7, Option 1 1.5, Option 2 1.5,
Option 3 1.5, but with a different ranking in Option 3 (MEA among the most expensive,
because its cost is taken at the top of its capped curve).

### Checks

- Calibrating at each basis and solving 2022 (single-good model, observed demand, no
  policy) reproduces observed bilateral flows, domestic sales and production to within
  1e-6, with solved prices equal to P0 (`tests/test_calib_prices.py`).
- Curve scaling, wedge paths and the price formulas have unit tests.

---
## 3b. Option 2 in detail: mechanics and what the preference parameters capture

### 3b.1 The demand system that is calibrated

The parameters are calibrated in the single-good (grey) model of 2022 and then copied to
every technology. The two calibrated levels are:

**Origin nest** (which exporter supplies importer j):

```
q_ij = QM_j * alpha_ij * ( PM_j / p_ij )^sigma_imp                         (demand)
PM_j = ( sum_i alpha_ij * p_ij^(1 - sigma_imp) )^(1 / (1 - sigma_imp))     (price index)
p_ij = P0_i * (1 + tc'_ij)                                                 (delivered price)
```

**Top nest** (domestic production vs the import composite):

```
qd_j = QDC_j * theta_j       * ( PDC_j / pd_j )^sigma_dom
QM_j = QDC_j * (1 - theta_j) * ( PDC_j / PM_j )^sigma_dom
pd_j = P0_j
```

Calibration inverts these at the observed 2022 tonnes (q_ij, qd_j) and the chosen prices
P0_i:

```
alpha_ij = ( q_ij / QM_j ) * ( p_ij / PM_j )^sigma_imp
theta_j / (1 - theta_j) = ( qd_j / QM_j ) * ( pd_j / PM_j )^sigma_dom
```

The tonnes are data. The only choice is **P0_i**, and it enters alpha and theta raised to
sigma (8 and 6).

### 3b.2 Option 2 step by step

1. **Relative mix-adjusted price** from A_3h: r_i = geometric mean 2019-2023 of
   `price_idx_hs6` (section 2.1). It contains the region's own pricing for the same HS6
   products, including destination choice, and excludes the product mix.
2. **Cost price** from Steel-IQ: c_i = c_i(min(q_i,2022 ; capacity)) on the 2026
   `combined` curve (section 2.2).
3. **Premium over own cost**: r_i / c_i. Normalised so the production-weighted mean is 1:

   ```
   G       = sum_i w_i (r_i / c_i) / sum_i w_i          w_i = 2022 production
   Gamma_i = (r_i / c_i) / G
   ```

4. **Calibration price**: P0_i = Gamma_i * c_i = r_i / G. Every region's price is
   proportional to its mix-adjusted market price r_i, at an overall level L = 1/G
   (about 511 EUR/t in 2022), i.e. the Steel-IQ cost level.
5. **Freight and tariffs** are rescaled so that their 2022 EUR/t is unchanged:
   `tc'_ij = tc_ij * uv_i / P0_i`, so p_ij = P0_i + f_ij with f_ij = tc_ij * uv_i.
6. **Calibrate** alpha, theta, PM0 with these P0_i (section 3b.1).
7. **Projection**: each technology's producer price in region i is the Steel-IQ/TRACE
   curve scaled by Gamma_i, plus the carbon cost, which is not scaled:

   ```
   p_e,i,t = Gamma_i(t) * c_e,i,t( q_e,i,t ) + CO2price_i,t * EF_e,i
   delivered: p_e,ij,t = p_e,i,t * (1 + tc'_ij) + CBAM_e,ij,t - rebate_e,ij,t
   Gamma_i(t) = 1 + (Gamma_i - 1) * f(t)        f = 1 (constant) or a linear fade to 1
   ```

   In 2022, with the 2026 curve at observed output, p_i = Gamma_i * c_i = P0_i, so the
   projection starts exactly where the calibration is.

### 3b.3 What ends up in prices and what in preferences

Write each region's observed export unit value as the product of four factors:

```
uv_i = K * c_i * Gamma_i * M_i
```

| Factor | Meaning |
|---|---|
| c_i | Steel-IQ crude-steel production cost at observed output |
| Gamma_i | the region's relative premium over its own cost, product mix removed (exporter pricing: markups, protection, quality within HS6, destination choice, and any error in c_i) |
| M_i | product mix (`mix_idx_hs6`) |
| K | a common factor (about 1.9): finishing costs, margins, the 2021-22 price boom |

Suppose the observed shares were generated by "true" preferences alpha*_ij at the
mix-adjusted market prices, s_ij ∝ alpha*_ij * (Gamma_i c_i)^(-sigma). Because
alpha_ij = s_ij * (P0_i / PM_j)^sigma, and a factor common to all exporters cancels
against PM_j, each basis recovers a different preference:

| Basis | P0_i proportional to | alpha_ij proportional to | Where Gamma_i ends up | Where M_i ends up |
|---|---|---|---|---|
| unit value | c_i Gamma_i M_i | alpha*_ij * M_i^sigma | price | price (treated as a price difference) |
| Option 1 | c_i Gamma_i | alpha*_ij | price | neutralised |
| **Option 2** | **c_i Gamma_i** | **alpha*_ij** | **price** | **neutralised** |
| Option 3 | c_i | alpha*_ij * Gamma_i^(-sigma) | inside alpha | neutralised |

So in **Option 2, alpha and theta capture what the observed, mix-adjusted market prices do
not explain about the shares**: taste and quality not visible in prices, home bias,
long-term contracts, non-tariff barriers, geography beyond freight costs. Price premia
stay prices. This is the closest of the three to "preferences" in the usual Armington
sense.

"Neutralised" for the product mix means: a tonne of coated sheet and a tonne of rebar
count as the same tonne at the same price. The mix is neither a price premium nor a
preference; it drops out. (A preference for EUR's product mix that shows up in its
shares is of course still in alpha, as part of taste.)

The same holds for theta: in Option 2, theta_j is home bias net of the price difference
between domestic and imported steel at mix-adjusted market prices; in Option 3 it is
home bias net of the cost difference only.

### 3b.4 How Option 2 relates to Options 1 and 3

**Option 1 calibrates the same preferences as Option 2.** Both set P0_i proportional to
r_i; they differ only in the common level (W, about 1,016 EUR/t, vs L, about 511 EUR/t),
which cancels out of alpha and theta. (Not exactly: freight is a fixed EUR/t at the base,
so its share of the price differs with the level.) The difference is in the projection:
Option 1 uses the cost curves without Gamma, so in the first projection year every
region's price drops from W r_i to c_i, and its share changes by about
(Gamma_i)^(-sigma) relative to the others. That is a smaller version of the original
unit-value jump.

**Option 3 is Option 2 with all additive costs multiplied by Gamma_i.** Demand for
region i's steel is proportional to alpha * p^(-sigma). In projection:

```
Option 2:  alpha*            * ( Gamma_i c_i,t +         tau_i,t )^(-sigma)
Option 3:  alpha* Gamma_i^(-sigma) * ( c_i,t +            tau_i,t )^(-sigma)
         = alpha*            * ( Gamma_i c_i,t + Gamma_i tau_i,t )^(-sigma)
```

where tau stands for every additive EUR/t term (carbon cost, CBAM, rebate). Consequences:

- **Without any additive term, Options 2 and 3 give identical quantities.** This is why the
  no-CO2-price runs coincide.
- **With a carbon price or CBAM, they differ only by the factor Gamma_i on that term.**
  For EUR (Gamma = 1.10) Option 3 makes the carbon cost act 10% stronger than Option 2;
  for USA (1.30) a CBAM on its exports to EUR acts 30% stronger; for MEA (0.77) 23% weaker.
  Since the large players' Gamma is close to 1, the results stay close.
- Freight is a further, smaller difference (it is rescaled per region in both options).

### 3b.5 Within a region: green vs grey

Gamma_i multiplies every technology's curve in region i, and alpha/theta are copied to every
technology. The technology nest compares

```
Option 2:  Gamma_i c_RES,i     vs  Gamma_i c_fossil,i + tau_i
Option 3:          c_RES,i     vs          c_fossil,i + tau_i
```

The green cost premium in EUR/t is scaled by Gamma_i, the carbon cost is not. In a region
with Gamma > 1, a given carbon price closes a smaller part of the (scaled) green premium
than in Option 3; with Gamma < 1, a larger part. The assumption behind this is that a
region's market premium applies to all steel it produces, green or grey.

### 3b.6 Assumptions and limits of Option 2

- Gamma_i is treated as a price premium that persists (constant path) or fades
  (`linear_to_<YYYY>`). It cannot tell markup, protection, quality and cost-curve error
  apart; each would call for a different projection.
- The normalisation (mean Gamma = 1) keeps the overall price level at Steel-IQ costs. The
  common factor K (about 1.9) is dropped on purpose: keeping it would halve the weight of
  every carbon price and double every green premium.
- Destination choice stays in Gamma (it is in `price_idx`, not removed as in the
  regression); a region that sells into high-price markets gets a higher Gamma.
- The capacity cap feeds through: a capped region gets a high c_i and therefore a low
  Gamma (MEA).

---

## 4. Literature

### What the method is built on

| Building block | Literature | How it is used here |
|---|---|---|
| Unit value = price x quality/mix; unit values are biased price measures when the mix differs | Feenstra (1988); Boorstein & Feenstra (1991); Silver (2007, 2010) | Motivation; the shift-share split |
| Decomposing a unit value into product mix and pure price (index-number approach) | **Boorstein & Feenstra (1991)**, applied to US steel imports: unit-value change split into a pure price index, a quality (product-mix) index and a supplier index | Closest precedent for `mix_idx` / `price_idx` (here across exporters in one year instead of over time) |
| Country-product-dummy regression for prices of heterogeneous baskets | Summers (1973); Rao (2005); Diewert (2005) | The A_3h fixed-effects regression is a weighted CPD regression with an added destination dimension |
| Exporter price levels within narrow products, destination effects | Schott (2004); Hallak (2006); Fontagné, Gaulier & Zignago (2008, same BACI HS6 data); Manova & Zhang (2012); Hummels & Skiba (2004); Baldwin & Harrigan (2011) | Specification of the regression (exporter, product, destination effects); why destination matters |
| Quality vs. cost: separating them needs market shares, not only prices | Hummels & Klenow (2005); Khandelwal (2010); Hallak & Schott (2011); Feenstra & Romalis (2014) | Why the residual price gap is not interpreted as quality, and why Armington's alpha is itself the "quality and taste" residual |
| Armington preferences absorb whatever prices do not explain | Armington (1969); standard CGE calibration with base prices set to 1 (the "Harberger convention") | Option 3's interpretation of alpha and theta |
| Calibrate at observed levels, project relative changes | Dekle, Eaton & Kortum (2007) ("exact hat algebra") | Idea behind keeping relative premia (Option 2); not used directly |
| Armington/partial-equilibrium steel and leakage models | Mathiesen & Maestad (2004); Demailly & Quirion (2008); Monjon & Quirion (2011); Böhringer, Balistreri & Rutherford (2012) | Context: these work in value units and so never face the tonnes-plus-cost-curve mismatch ATLAS has |

In a quality-augmented CES model (utility over lambda_i * q_i), the calibrated weight is
alpha_ij = alpha~_ij * lambda_i^(sigma-1) and the relevant price is p_i / lambda_i. Option 3
leaves lambda inside alpha (quality held constant); Option 2
keeps part of the premium as an explicit price wedge, which could be faded out over time.

### References

- Armington, P. S. (1969). A theory of demand for products distinguished by place of production. *IMF Staff Papers*, 16(1), 159–178.
- Baldwin, R., & Harrigan, J. (2011). Zeros, quality, and space: Trade theory and trade evidence. *American Economic Journal: Microeconomics*, 3(2), 60–88.
- Böhringer, C., Balistreri, E. J., & Rutherford, T. F. (2012). The role of border carbon adjustment in unilateral climate policy: Overview of an Energy Modeling Forum study (EMF 29). *Energy Economics*, 34(S2), S97–S110.
- Boorstein, R., & Feenstra, R. C. (1991). Quality upgrading and its welfare cost in U.S. steel imports, 1969–74. In E. Helpman & A. Razin (Eds.), *International Trade and Trade Policy* (pp. 167–186). MIT Press. (NBER Working Paper 2452.)
- Dekle, R., Eaton, J., & Kortum, S. (2007). Unbalanced trade. *American Economic Review*, 97(2), 351–355.
- Demailly, D., & Quirion, P. (2008). European Emission Trading Scheme and competitiveness: A case study on the iron and steel industry. *Energy Economics*, 30(4), 2009–2027.
- Diewert, W. E. (2005). Weighted country product dummy variable regressions and index number formulae. *Review of Income and Wealth*, 51(4), 561–570.
- Feenstra, R. C. (1988). Quality change under trade restraints in Japanese autos. *Quarterly Journal of Economics*, 103(1), 131–146.
- Feenstra, R. C., & Romalis, J. (2014). International prices and endogenous quality. *Quarterly Journal of Economics*, 129(2), 477–527.
- Fontagné, L., Gaulier, G., & Zignago, S. (2008). Specialization across varieties and North–South competition. *Economic Policy*, 23(53), 51–91.
- Hallak, J. C. (2006). Product quality and the direction of trade. *Journal of International Economics*, 68(1), 238–265.
- Hallak, J. C., & Schott, P. K. (2011). Estimating cross-country differences in product quality. *Quarterly Journal of Economics*, 126(1), 417–474.
- Hummels, D., & Klenow, P. J. (2005). The variety and quality of a nation's exports. *American Economic Review*, 95(3), 704–723.
- Hummels, D., & Skiba, A. (2004). Shipping the good apples out? An empirical confirmation of the Alchian-Allen conjecture. *Journal of Political Economy*, 112(6), 1384–1402.
- Khandelwal, A. (2010). The long and short (of) quality ladders. *Review of Economic Studies*, 77(4), 1450–1476.
- Manova, K., & Zhang, Z. (2012). Export prices across firms and destinations. *Quarterly Journal of Economics*, 127(1), 379–436.
- Mathiesen, L., & Maestad, O. (2004). Climate policy and the steel industry: Achieving global emission reductions by an incomplete climate agreement. *The Energy Journal*, 25(4), 91–114.
- Monjon, S., & Quirion, P. (2011). Addressing leakage in the EU ETS: Border adjustment or output-based allocation? *Ecological Economics*, 70(11), 1957–1971.
- Rao, D. S. P. (2005). On the equivalence of weighted country-product-dummy (CPD) method and the Rao-system for multilateral price comparisons. *Review of Income and Wealth*, 51(4), 571–580.
- Schott, P. K. (2004). Across-product versus within-product specialization in international trade. *Quarterly Journal of Economics*, 119(2), 647–678.
- Silver, M. (2007). Do unit value export, import, and terms of trade indices represent or misrepresent price indices? IMF Working Paper 07/121.
- Silver, M. (2010). The wrongs and rights of unit value indices. *Review of Income and Wealth*, 56(S1), S206–S223.
- Summers, R. (1973). International price comparisons based upon incomplete data. *Review of Income and Wealth*, 19(1), 1–16.

Check page and issue numbers against the original before citing.

---

## 5. Pros and cons

### Option 1: mix-adjusted unit value

| Pros | Cons |
|---|---|
| Closest to the data: observed prices, only the product mix removed | Does not remove the mismatch: calibration and projection still use different price levels (about 1,000 vs 500 EUR/t) and partly different rankings, so shares still jump in the first projection year |
| Transparent, citable decomposition (Boorstein & Feenstra) | Keeps the 2022 market price level, including finishing costs and the margin boom |
| No dependence on Steel-IQ cost levels in calibration | Additive EUR/t policies (carbon price, CBAM) are judged against a price level the projection never has |
| Useful as a diagnostic: shows how much of the unit-value mismatch is product mix alone (about half) | |

### Option 2: relative mix-adjusted prices with a wedge

| Pros | Cons |
|---|---|
| Consistent with the projection: the base year is reproduced by construction | More machinery: A_3h input, wedge on every supply curve, extra parameter Gamma |
| Keeps the regions' observed relative premia (e.g. USA 1.30, EUR 1.10) as prices, not as preferences | Gamma mixes several things that cannot be separated with price data (pricing power, protection, quality, cost-curve error) |
| Carbon price and CBAM act on the cost level (relative wedge) | The wedge multiplies green and scrap curves too, assuming a region's premium applies to all its technologies |
| The wedge can be faded out over time (`linear_to_<YYYY>`), a natural sensitivity | In the runs so far it gives almost the same results as Option 3 (the large regions have Gamma close to 1) |
| | Inherits Option 3's dependence on Steel-IQ cost levels and the capacity cap |

### Option 3: Steel-IQ cost at observed output

| Pros | Cons |
|---|---|
| Removes the mismatch by construction: calibration and projection use the same prices | Calibration prices are model costs, not observed prices; any error in Steel-IQ's regional cost levels goes into alpha and theta |
| Simplest: no new data input, no wedge | Everything else (product mix, quality, protection, home bias) is held constant in alpha and theta for the whole projection |
| Standard Armington logic: preferences absorb what costs do not explain | 2026 cost curves evaluated at 2022 output; four regions hit the curve's capacity and are priced at its top (MEA 611 EUR/t, close to its unit value) |
| Carbon price and CBAM have their full relative weight against production cost | No direct way to let premia fade, except by switching to Option 2 |
| Less extreme preference parameters (price spread 1.5 instead of 2.7), easier for the solver | Historical validation cannot use it (no historical cost curves) |
