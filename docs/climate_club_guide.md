# Climate Club ABM Guide: `run/run_climate_club.py`

CLI reference for [run/run_climate_club.py](../run/run_climate_club.py) -- an agent-based
model (ABM) of climate-club coalition formation, built on top of the existing steel trade
model. Each candidate region decides, round by round, whether to join EUR's carbon-policy
bundle (or leave it) based on the payoff the trade model predicts for that region under each
club-membership configuration.

This is a strictly opt-in add-on: running the existing `run/run_future_scenarios.py` or
`run/run_history_validation.py` pipelines is completely unaffected by this module's
existence, and nothing here runs unless you explicitly invoke `run_climate_club.py`.

---

## The model, in one paragraph

The ABM's state is a `ClubState`: which candidate regions currently adopt EUR's carbon
price (`members`), and which optional levers -- CBAM and/or an export rebate -- apply to
that bundle for the run (fixed for the whole game via `--club-levers`, not something
regions individually opt into). Each round has two phases evaluated against a single
status-quo snapshot (this is the *myopic* part -- regions react to the current state, not
to each other's simultaneous moves): a **join phase**, where every non-member compares
its payoff in vs. out, and a **leave phase**, where every current member compares staying
in vs. leaving, against the status quo *after* that round's joins are committed. The game
stops when a club-membership configuration recurs (a fixed point or a cycle), or after
`--rounds` rounds; a game caught in a cycle ends in the cycle's lowest-CO2 state (see "How a
game ends: loops" below). See the module docstrings in `src/club/` for the mechanics, and the
project's climate-club conceptual discussion for the game-theoretic background (Barrett
1994 and Nordhaus 2015's climate-club framing in particular).

## Price and lever games (`--game price`, `--game levers`, `--game price_levers`)

The default `--game membership` is the game described above. Three further games give every
member its **own** policy (`PolicyState` in `src/club/club_state.py`, loop in
`src/club/club_policy_game.py`). In all three, each round is **one simultaneous phase**: every
candidate region picks one option from its menu, all against the same status quo, and all
choices are applied together. EUR is the fixed anchor and never decides. Leaving means no
carbon policy at all (price 0, no CBAM, no rebate).

| Game | Region out | Region in |
| --- | --- | --- |
| `price` | stay out, join at EUR's price, join one level lower, join one level higher | stay, one level lower, one level higher, leave |
| `levers` | stay out, join with CBAM, with rebate only, with CBAM + rebate (at EUR's price) | stay, switch to either other lever set, leave |
| `price_levers` | stay out, join with any of the 3 lever sets at EUR's price or one level lower/higher (9 options) | stay, any of the 3 lever sets at the current price or one level lower/higher (8 options), leave |

- **Price game.** The levels come from `--price-levels` (default `20,60,LOW,MID,HIGH,MAX`,
  the bounds being EUR's ETS price at `--target-year`), sorted by value -- at 2035 that is
  20 < 60 < LOW 100 < HIGH 120 < MID 161.4 < MAX 220. EUR's price (`--co2price-bound`, or
  `--co2price-value` 20/60) must be on the ladder. A member's price sets the CBAM it charges
  on imports (gap to the exporter's price) and the rebate it pays on exports (gap to the
  destination's price); which levers members use is `--club-levers`, as in the membership game.
- **Lever game.** The price is EUR's; each member picks its own lever set. "Price only"
  (neither lever) is not on the menu. EUR keeps `--club-levers`.
- **Price-and-lever game.** Both at once, on the same ladder as the price game: a member can
  move one price level and switch lever set in the same move. Up to 9 options per region and
  round (vs. 3-4 in the other games), so it needs roughly 2-3x as many solves.
- **Per-region levers in the solver.** `drivers["cbam_regions"]` / `["rebate_regions"]`
  (`src/policy.py`): a CBAM on i -> j needs the importer j in `cbam_regions`, a rebate the
  exporter i in `rebate_regions`. Absent (every other caller), the global switches alone decide.
- **Choosing among the options.** (1) Each option is compared with staying put under the
  decision criteria; it counts if the criteria favor it -- joining vs. staying out and
  staying vs. leaving exactly as in the membership game (`--in-tolerance` favors being in),
  a price/lever change within the club without the tolerance. (2) Among the options that
  count, the region takes the best on the first `--payoff-indicators` entry (deterministic:
  the highest; logit: softmax `P(k) = exp(s_k/T) / sum_j exp(s_j/T)`, which for two options
  is the logit formula above). If none counts, it stays put.
- **Stopping.** A state (every member's policy) recurring -- a fixed point or a cycle -- or
  `--rounds`. A cycle ends in its lowest-CO2 state, as in the membership game (next section).
- **Cache.** A state in which every member holds EUR's policy is the membership game's state:
  same drivers and the same cache key, so those solves are shared. Other states add a segment
  for the members that differ, e.g. `_pol-CHAp120c_IN-CHA-IND` (`p<price>`, `c` CBAM,
  `r` rebate); long keys collapse to `_state-<hash>`.
- **Outputs.** The trajectory has one row per (round, region, option): `action`,
  `policy_from`, `policy_to`, `accepted`, `chosen`, `score`, and `payoff_alt/cur/diff`
  (option vs. staying, first indicator); the per-indicator columns follow the IN-side
  convention (for `leave`, "in" is staying). The summary adds `game`, `final_policies`,
  `anchor_policy`, `price_ladder` and `states_by_round`; `payoff_components.parquet` gets a
  `club_policies` column.

Each round costs about 3 solves per candidate region.

## How a game ends: loops

Every game stops when a state comes back at the same point of a round (membership game:
after a join phase or after a leave phase; policy games: after a round). If nothing changed
since the state first appeared, the game **settled**. Otherwise it is caught in a **loop**
of several states, and which of them it happened to stop on is an accident of where the
loop was cut.

Since 2026-11-15 a game in a loop **ends in the loop state with the lowest world steel CO2
emissions** -- the solver's `co2_emissions` (fossil and scrap steel x emission factor; green
steel and HBI count 0) summed over all regions, EUR included (`src/club/club_cycle.py`).
Ties go to the state reached first in the loop. If a loop state has no emissions (e.g.
`--co2-int-src remind` runs), the game keeps the state where the loop was cut and prints a
warning. Settled games are unaffected.

Example (ATLAS, `--game price_levers`, prodh payoff, EUR at CBAM + rebate MID): USA, BRA,
SSM and CAN cycle through three states (world CO2 3537.8, 3508.7 and 3513.6 Mt/yr); the
game ends in the second (CAN in at 220, USA and BRA at 161, SSM at 120), which emits 29 Mt
less than the state where the loop was cut. Letting the four regions decide one at a time
instead of simultaneously did not remove the loop (it shrank to two states), which is why
the loop is resolved by this rule rather than by changing the move order.

The trajectory still records the game as played. The summary JSON says how it ended:

| Field | Contents |
| --- | --- |
| `end` | `settled`, `cycle` or `round_limit` |
| `final_members` (`final_policies`) | the state the game ends in -- for a cycle, the lowest-CO2 loop state |
| `loop_cut_members` (`loop_cut_policies`) | where play stopped (the final state before this rule) |
| `cycle_resolution` | `lowest_co2`, or `loop_cut_no_co2` (cycle only) |
| `cycle_states` | every loop state with `world_co2_mt` (cycle only) |

`run/resolve_club_cycles.py` applies the rule to runs made before it existed, without
re-running them: it replays each game's states from its trajectory, takes the loop states'
CO2 from `payoff_components.parquet`, and rewrites the summary with the fields above (plus
`cycle_resolved_by`). `--membership-grids` limits it to the games shown in the membership-grid
figures (done 2026-11-15: 15 of their 312 games ended in a loop); `--dry-run` lists the
changes; `--redo` resolves again summaries the script already rewrote. For the policy games
the loop states' policies come from the summary's `states_by_round` (the payoff table has
no policy string for some states). The membership grids (`run/plot_climate_club_membership_grid.py`) show the final
state and keep the loop mark (↻) in their "End" row.

## Terminology note: payoff, not payout

This guide and the code consistently say **payoff** -- the game-theoretic value driving a
region's join/leave decision, the standard term in the coalition-stability literature this
design follows. **Payout** would imply an actual disbursed sum; that word does describe one
specific *component* of the payoff formula (`subsidy_outlay`, a government paying out an
export rebate), but the overall decision-relevant quantity a region compares is its payoff,
not a payout.

## Payoff indicators and decision criteria

`src/club/club_payoff.py` computes eight payoff **indicators** per region (see its
docstring for the full derivation), each summed over all technologies (fossil, RES, and
scrap when active):

```
total[r]            = gross_revenue[r] + cbam_revenue[r] - subsidy_outlay[r]       (the v1 payoff)
sales_revenue[r]    = sum_e (psc_e[e,r] - cp_e[e,r]) * qsc_e[e,r]                  (= gross_revenue - domestic carbon tax)
producer_surplus[r] = sales_revenue[r] - sum_e integral_0^qsc_e[e,r] MC_e,r(s) ds
production[r]       = sum_e qsc_e[e,r]                                             (tonnes)
production_incl_hbi[r] = production[r] + hbi_exports[r]                            (tonnes; --hbi-market)
consumer_surplus[r] = -consumer_spending[r]                                        (only changes are meaningful)
welfare[r]          = consumer_surplus[r] + producer_surplus[r] + policy_revenue[r]
ps_plus_carbon_revenue[r] = producer_surplus[r] + policy_revenue[r]
```

- **`total`** counts steel sales at the tax-inclusive supply price plus CBAM revenue minus
  export-rebate outlays. It assumes the region's own government keeps and recycles the
  domestic carbon-tax revenue (the standard revenue-neutral assumption), so the region's
  policy revenue counts toward its payoff.
- **`sales_revenue`** is steel sales only: the producer price net of the per-tonne carbon
  cost `cp_e`, times quantity. No policy revenue at all.
- **`producer_surplus`** is the rent above marginal cost: `sales_revenue` minus the area under
  each technology's supply (marginal-cost) curve, carbon price excluded
  (`SupplyCurve.integral()` in `src/supply_curves.py`). Below a curve's `q_min` the cost is
  held flat at its `q_min` value, and negative marginal costs are floored at 0. Both
  choices only move the cost of the first `q_min` Mt, so they cancel in the in-vs-out
  *difference* a decision uses (as long as production stays above `q_min` in both states).
  Surplus *levels* should be read with that caveat.
- **`production`** is total steel output in tonnes (all technologies, for domestic use and
  export): a quantity objective rather than a value one, for a region that wants to produce
  as much steel as possible whatever the price (industrial-policy or employment motive).
  Because it is in tonnes rather than EUR, combine it with the value indicators under
  `--payoff-normalization relative` if one logit temperature should treat them alike.
- **`production_incl_hbi`** (`prodh`) adds the tonnes of HBI the region exports to other
  regions to its steel tonnes, so a region also values HBI made for export. HBI used for its
  own green steel is already in its steel tonnes and is not counted again. (Until 2026-11-13
  it added all HBI produced, own use included, which counted every green tonne made from own
  HBI twice and biased `prodh` towards high carbon prices; trajectories and
  `payoff_components.parquet` rows written before then carry the old definition.) Equal to
  `production` without `--hbi-market`.
- **`consumer_surplus`** is minus what the region's steel buyers pay (`consumer_spending`, the
  solver's `money_flows["spending"]`). That covers domestic sales at the producer price plus
  imports at the delivered price `p_prod*(1+tc) + CBAM - rebate`. Demand is fixed in tonnes,
  so there is no demand curve and the *level* of consumer surplus is undefined. Buyers take
  the same tonnes in every state, though, so the *change* is exact: dCS = -d(spending). A
  decision only uses that change.
- **`welfare`** is `consumer_surplus + producer_surplus + policy_revenue` (carbon tax + CBAM -
  rebates): the region's national welfare change from steel. CBAM paid by its buyers and
  collected by its government nets out. The trade wedge `tc` (freight + tariff) counts as a
  cost; tariff revenue is not counted as government income. Like `consumer_surplus`, only
  differences mean anything, and the level's `|out|` is arbitrary, so
  `--payoff-normalization relative` isn't meaningful for these two. Use `absolute`.
- **`ps_plus_carbon_revenue`** is welfare without the consumer side: producer surplus plus
  the government's carbon revenue (carbon tax + CBAM - rebates). A region joins if this is
  larger IN than OUT. Outside the club it has no own carbon policy (no tax, CBAM or rebate),
  so its OUT value is simply its producer surplus.

The returned dict also carries the components (`gross_revenue`, `domestic_tax_component`,
`cbam_revenue`, `subsidy_outlay`, `policy_revenue = tax + CBAM - subsidy`,
`production_cost`, `consumer_spending`), so `total = sales_revenue + policy_revenue`.

**Decision criteria** (`DecisionCriteria` in `src/club/club_decision.py`) pick which
indicators a region's join/stay decision uses and how they combine. Each indicator k gets
its own probability `p_k` from the decision rule (logit or deterministic), and these
combine as independent events:

| `--indicator-aggregation` | Decide IN when ... | Probability |
| --- | --- | --- |
| `all` | every indicator favors IN | `prod p_k` |
| `majority` | more than half favor IN (2 of 3, 2 of 2) | P(at least floor(n/2)+1 of n) |
| `at-least` | at least `--min-indicators` favor IN | P(at least k of n) |

With `--decision-rule deterministic` every `p_k` is 0 or 1, so this is simply counting
indicators with a positive in-minus-out difference.

`--in-tolerance T` lets the IN option be up to a share `T` of `|OUT|` worse and still count
as favoured: IN is compared against `OUT - T*|OUT|` (e.g. `0.05`: a region joins, or stays
in, even if that costs it up to 5%). It applies in both the join and the leave phase. A
join-only allowance would make a region join at -3% and leave again one phase later. It is
refused for `consumer_surplus` and `welfare`, whose levels are arbitrary. The run id gets
a `_tol<pct>` tag, and `decision_criteria.in_tolerance` is recorded in the summary JSON. Each decision still draws one random
number, so a seeded run with the default `--payoff-indicators total` reproduces v1
trajectories exactly.

`--payoff-normalization relative` feeds `(in - out) / |out|` to the rule instead of raw EUR
values. Raw payoff differences are on the order of 1e8-1e10 EUR, so with `absolute` a logit
`--temperature` of 0.5 is effectively deterministic, and one temperature can't fit
indicators of different magnitudes. With `relative`, `--temperature 0.05` means "a 5% gain
gives ~73% join probability" for every indicator.

Examples:

```powershell
# v1 behaviour
python run/run_climate_club.py
# producer surplus only
python run/run_climate_club.py --payoff-indicators producer_surplus
# 2 of 3 must favor joining
python run/run_climate_club.py --payoff-indicators total,sales_revenue,producer_surplus --indicator-aggregation majority
# both revenue-side indicators must favor joining, logit on relative gains
python run/run_climate_club.py --payoff-indicators sales_revenue,producer_surplus --indicator-aggregation all `
    --payoff-normalization relative --temperature 0.05
```

The criteria never enter the solve cache key: one set of cached solves serves every
indicator/aggregation choice (see Output locations).

### With the HBI market (`--hbi-market`)

Green steel is then made from HBI bought on its own market (see the HBI market section of
`docs/model_documentation.md`), and the payoffs split green steel into two stages:

- **EAF stage**: green steel sells at `c_EAF + average HBI price paid`, exactly its cost, so
  it earns no surplus.
- **HBI stage**: the region's HBI producers sell at the HBI price, at home and abroad; their
  surplus is `HBI price x HBI produced - area under the region's HBI curve`.

In the formulas: `gross_revenue` (and so `total` and `sales_revenue`) adds HBI export sales at
the HBI producer price (`hbi_export_revenue`) and subtracts imported HBI at its delivered price
(`hbi_import_spending`). Green steel's sales include the value of the HBI in it, so without the
deduction imported HBI would count twice across regions (as the exporter's HBI sales and in the
importer's green steel sales). `total` and `sales_revenue` are therefore the value the region
adds itself, not its gross sales. RES's production cost is `c_EAF x q_RES + area under the own
HBI curve up to HBI produced`, instead of the area under the RES curve, so `producer_surplus`
(and `ps_plus_carbon_revenue`, `welfare`) is the same whichever side the imported HBI is
deducted on. Freight, tariff and the import surcharge on imported HBI are costs, like the steel
trade wedge. With no HBI trade this equals the RES-curve result. `production` stays steel
tonnes; HBI output and HBI exports (tonnes) are reported as `hbi_production` and
`hbi_exports`. All HBI components are in `payoff_components.parquet`.

### CBAM and the export subsidy are mutually exclusive per trade flow

Both are bilateral and gap-based, computed in `src/policy.py::compute_carbon_policy()`
from the same region-pair price gap, just in opposite directions:

```
cbam[i->j]     = ef_i * max(0, price[j] - price[i])   # importer pricier -> border charge
subsidy[i->j]  = ef_i * max(0, price[i] - price[j])   # exporter pricier -> rebate
```

`price` is the per-CO2 carbon price (EUR/tCO2), not the per-tonne-steel carbon cost
`carbon_price_dict[reg] = ef_reg * price[reg]`. Since these conditions are opposite-signed
on the same gap, at most one of `cbam_dict[(i,j)]` / `export_subsidy_dict[(i,j)]` is ever
nonzero for a given directional flow -- a region only draws a rebate on exports to a *less*
carbon-priced destination (exactly the case CBAM doesn't already tax), never to an equally-
or more-priced one. In particular, two club members adopting the same carbon price see no
CBAM or subsidy between them, whatever their emission factors.

**Note (fixed 2026-09-27)**: earlier versions computed the gap from `carbon_price_dict`
(`ef * price`) instead of `price`. That scaled every CBAM by the importer's own emission
factor and produced CBAM/rebates between regions sharing the same carbon price (the dirtier
exporter got a rebate, the cleaner one paid CBAM). Climate-club and CBAM/export-subsidy
results cached before this fix are affected and should be re-run.

## CLI reference

```powershell
python run/run_climate_club.py --target-year 2035 --club-levers cbam,export_subsidy
```

| Switch | Default | Description |
| --- | --- | --- |
| `--game` | `membership` | `membership` (join / stay out / leave EUR's bundle), `price`, `levers` or `price_levers` -- see "Price and lever games". |
| `--price-levels` | `20,60,LOW,MID,HIGH,MAX` | `--game price` / `price_levers` only: price levels, numbers (EUR/tCO2) and/or ETS bounds at `--target-year`, sorted by value. EUR's price must be one of them. |
| `--target-year` | `2035` | Year to solve the club game at. |
| `--region-set` | `REMIND` | `REMIND` or `ATLAS` -- same semantics as `run_future_scenarios.py --region-set`. Must match whichever region set the calibration cache being loaded was built with (see Prerequisites below); a mismatch prints a warning rather than failing silently. |
| `--grey-supply-source` | `steel_iq` | Same semantics as `run_future_scenarios.py --grey-supply-source`. The default (`steel_iq`) has full ATLAS coverage (27 of 27 regions, including `CAM`); `gsct-YYYY` sources only cover 12 non-H12 region codes under `--region-set ATLAS` and have no scrap-EAF equivalent. `steel_iq-<scenario>` selects a Steel-IQ input-cost sensitivity scenario (e.g. `steel_iq-iron_ore_up10`) instead of the baseline. |
| `--include-scrap` | off | Model scrap-EAF as a third technology alongside RES/fossil, matching `run_future_scenarios.py --run-model green-grey-scrap`. Requires a Steel-IQ `--grey-supply-source` (`steel_iq`, the default, or `steel_iq-<scenario>`). |
| `--scrap-cap` / `--no-scrap-cap` | on | With `--include-scrap`: global scrap availability cap on scrap-EAF output at the target year (A_6d, as in `run_future_scenarios.py`). When it binds, a world scarcity rent is added to the scrap price, which counts as surplus of the scrap producers. Capped states carry `_scap` in the cache key; `--no-scrap-cap` gives the uncapped model and its earlier keys. |
| `--hbi-market` | off | HBI market upstream of green steel, same semantics as `run_future_scenarios.py --hbi-market` (works with and without `--include-scrap`). Payoffs as in "With the HBI market" above. Adds `_hbi` to the solve cache key; earlier keys are unchanged. Plot such runs with `plot_climate_club_coalition_grid.py --hbi-market` and the same HBI options. |
| `--hbi-import-surcharge` | `11` | EUR per t of imported HBI, on top of freight and tariff. A non-default value tags the key `_hbi-s<value>`. |
| `--hbi-sigma-dom`, `--hbi-sigma-imp` | steel's | HBI only: elasticity between domestic and imported HBI, and between HBI import origins (default: the profile's `sigma_dom` / `sigma_imp`). Set values tag the key `-sd<value>` / `-si<value>`, e.g. `_hbi-sd10-si10`. |
| `--hbi-alpha` | `equal` | HBI import shares by origin: `equal` (1/(n-1) for every origin) or `steel` (the run's calibrated steel shares, so HBI trade follows base-year steel trade; tags the key `-asteel`). See the HBI market section of `docs/model_documentation.md`. |
| `--co2-int-src` | `steel-iq` | CO2 intensities for the carbon price/CBAM/export subsidy, same semantics as `run_future_scenarios.py --co2-int-src`: Steel-IQ intensities matching the supply curves (fossil `combined`, or `fossil_unabated` + `scrap_eaf` with `--include-scrap`), or `remind` for the older A_7 intensities. The solve cache key carries the region set, grey supply source, `-scrap` flag and (if non-default) this source, so games on different inputs never share a cached solve. |
| `--cbam-basis` | `tech` | Emission intensity the CBAM and export rebate are charged on, same semantics as `run_future_scenarios.py --cbam-basis`: `tech` (per technology, RES exempt), `import_mix` (average of each exporter's shipments to the importer) or `production_mix` (average of each exporter's production). Under the averaged bases RES pays too, and `cbam_revenue`/`subsidy_outlay` count it. Non-default bases add `_cbam-imp`/`_cbam-prod` to the solve cache key. |
| `--cbam-import-weight` / `--cbam-rebate-import-weight` / `--cbam-blend-basis` | `0` / = CBAM weight / `import_mix` | Blend of the per-tech and an average-intensity CBAM (and export rebate) with `--cbam-basis tech`, same semantics as `run_future_scenarios.py`. Part of the solve cache key (`_cbam-impw<pct>[-rbw<pct>]`; nothing for 0, so earlier keys are unchanged). |
| `--calib-year` | `config.model_settings.FUTURE_BASE_CALIB_YEAR` | Same semantics as `run_future_scenarios.py --calib-year` (`base`, `average`, `average-YEAR`, or a specific year). Requires an existing calibration cache -- see Prerequisites below. |
| `--elasticity-profile` | `default` | Named profile from `config.model_settings.ELASTICITY_PROFILES`. |
| `--co2price-bound` | `MID` | EU ETS price trajectory bound: `LOW`/`MID`/`HIGH`/`MAX`. This is also the price member regions adopt. |
| `--scenario` | `PkBudg1000` | REMIND/demand scenario name. |
| `--club-levers` | `cbam` | Comma-separated optional levers applied to the whole club bundle: `cbam`, `export_subsidy`, both, or neither. Carbon price itself is not a lever here -- it's what membership means. The export rebate, when on, always refunds 100% of the bilateral carbon-cost gap (not configurable). |
| `--candidate-regions` | every model region except EUR | Comma-separated region codes eligible to join. |
| `--rounds` | `20` | Maximum join/leave rounds before stopping (the game may stop earlier on convergence/cycle). |
| `--decision-rule` | `deterministic` | `deterministic` (pure best-response, no randomness) or `logit` (stochastic best-response). The default was `logit` until 2026-11-12; at `--temperature 0.5` with absolute (EUR) payoffs that made the same decisions, since any realistic payoff gap gives a probability of ~1. Summaries now record `decision_rule` (and `temperature` for logit). |
| `--temperature` | `0.5` | Logit temperature, in the units of the payoff difference: EUR under `absolute` (so 0.5 is effectively deterministic), a share under `relative` (0.01: a 1% gain gives 73%, 3% gives 95%). Ignored for `deterministic`. |
| `--seed` | unseeded | RNG seed for the decision rule, for reproducible runs. |
| `--payoff-indicators` | `total` | Comma-separated indicators the decision is based on: any of `total`, `sales_revenue`, `producer_surplus`, `production`, `consumer_surplus`, `welfare`, `ps_plus_carbon_revenue`. See "Payoff indicators and decision criteria" above. |
| `--indicator-aggregation` | `all` | How several indicators combine: `all`, `majority`, or `at-least`. Irrelevant with one indicator. |
| `--min-indicators` | -- | Number of indicators that must favor IN; only with `--indicator-aggregation at-least` (1 to number of indicators). |
| `--in-tolerance` | `0` | Share of `\|OUT\|` by which joining / staying in may be worse and still be chosen (both phases). Not for `consumer_surplus`/`welfare`. See "Payoff indicators and decision criteria". |
| `--payoff-normalization` | `absolute` | `absolute` (raw EUR payoffs, v1) or `relative` (`(in - out) / abs(out)`), which makes `--temperature` comparable across indicators. |
| `--export-diagnostics` | off | Force **one** solve (the initial status-quo state) to also write the LaTeX/PDF equation export and a PATH solver log file. Every other solve in the run never does this regardless of this flag -- see "Why diagnostics default to off" below. |
| `--full-cache` | off | Cache the complete `solve_trade_model()` return dict per club state instead of the slim payoff-relevant subset. Larger cache files; only needed if you want a climate-club cache file loadable by existing viz tools the way `future_results_cache_*.pkl` is. |
| `--output-subdir` | -- | Write the run's trajectory parquet and summary JSON to `climate_club/<NAME>/` instead of `climate_club/trajectories/`, e.g. `--output-subdir quantities`. The solve cache and `payoff_components.parquet` stay shared in `climate_club/cache/`. |
| `--clear-club-cache` | off | Delete every cached climate-club solve before running. Safe any time -- the cache is fully regenerable. |

### Prerequisites

`run_climate_club.py` reuses `run_history_validation.py`'s calibration cache rather than
recalibrating -- it never touches raw production/trade data itself. Run this first (once,
or whenever you need a `--calib-year` this hasn't already produced):

```powershell
python run/run_history_validation.py
```

which produces `outputs/output_no_cet/validation/full_results_cache.pkl` for the default
`--region-set REMIND`, or `outputs/output_no_cet/validation_ATLAS/full_results_cache_ATLAS.pkl`
for `--region-set ATLAS` (pass the matching `--region-set` to `run_climate_club.py` too). If
it's missing, `run_climate_club.py` fails fast with the exact path it looked for.

## Output locations

| Path | Contents |
| --- | --- |
| `outputs/output_no_cet/future/climate_club/cache/` | One pickle per unique (variant, year, scenario, calib_year, elasticities, bound, lever-bundle, club-membership) solve actually computed. Filenames are human-readable, e.g. `climate_club_cache_no_cet_2035_PkBudg1000_calib-2022_sdom3.8_simp8.0_stech8.0_bound-MID_lvl-cbam_IN-CHA.pkl`. Reused across separate runs, not just within one -- see `src/club/club_cache.py`'s module docstring. The key does not include the decision criteria, so every indicator/aggregation choice reuses the same solves. New files also store the supply curves the solve used (schema 2) and the consumer `money_flows` (schema 3). On load, the stored curves are compared against the current run's curves, and a mismatch prints a stale-cache warning (the key can't detect a curve-data update). A file missing a now-required result field (e.g. `money_flows` in pre-schema-3 files) is re-solved in place the first time a run needs it, so older caches upgrade themselves state by state. |
| `outputs/output_no_cet/future/climate_club/cache/payoff_components.parquet` | One row per (`cache_key`, `region`) for every club state any run has evaluated: all seven indicators plus their components, for all model regions. Upserted at the end of each run, and independent of the decision criteria. Lets you re-score a trajectory under different criteria offline, without solving or loading pickles. Removed by `--clear-club-cache`. Safe for parallel runs (lock file, atomic replace). Holds only values derived from the cached solves: `run/rebuild_payoff_components.py` regenerates it. |
| `outputs/output_no_cet/future/climate_club/trajectories/` | `trajectory_<run_id>.parquet` and `trajectory_<run_id>_summary.json` per run. The default `run_id` ends in the criteria tag, e.g. `..._ind-tot-sr-ps_maj`. The parquet has one row per round/region/decision-type. `payoff_in/out/diff` hold the first listed indicator (v1 meaning). Per indicator there are `<ind>_in`, `<ind>_out`, `<ind>_diff`, `<ind>_rel_diff` and `<ind>_prob` columns, plus `n_favoring_in` and the combined `probability`/`decision`. The summary JSON has final membership (and per-region policies in the policy games), rounds run, how the game ended (`end`, and for a loop `loop_cut_members` / `cycle_states`; see "How a game ends: loops"), and `decision_criteria`. |
| `outputs/output_no_cet/future/climate_club/logs/` | PATH solver log, only written with `--export-diagnostics`. |
| `outputs/climate_club_run_manifest.csv` | Append-only index of every *new* solve (not cache hits) across all runs -- separate from the main `outputs/run_manifest.csv` to keep that file uncluttered. |

### Why diagnostics default to off, even for the first solve

`export_model_to_pdf()`/`append_equations_to_tex()` (used by `--export-diagnostics`) render
the model's *equation structure*, not the data going into a particular solve -- every ABM
round uses the same structure, and that artifact already gets produced by any ordinary
`run_future_scenarios.py` run using the same `no_cet`/`green_grey_nest="ces"`
configuration. There's no scenario-specific information to lose by skipping it, which is
why the ABM skips it for every solve by default rather than special-casing "the first one."
Use `--export-diagnostics` only if you've changed the model's equations and want to force a
fresh export from inside the ABM path specifically.

## Worked example

```powershell
python run/run_climate_club.py `
  --target-year 2035 `
  --calib-year base --elasticity-profile default --co2price-bound MID `
  --scenario PkBudg1000 `
  --club-levers cbam,export_subsidy `
  --candidate-regions CHA,IND,REF,MEA,SSA,OAS,LAM,NEU,JPN,CAZ,USA `
  --rounds 20 --decision-rule logit --temperature 0.5 --seed 42
```

What happens:

1. Loads the calibration cache for `calib-year base` and calibrates nothing itself.
2. Solves the status-quo state (only EUR in the club) -- cached.
3. **Join phase**: each of the 11 candidate regions gets a counterfactual solve ("region X
   joins"), a payoff comparison against the status quo, and a logit decision.
4. Commits the round's joiners as the new status quo; solves it (cached).
5. **Leave phase**: every current member gets a counterfactual solve ("region X leaves") and
   a stay/leave decision against the post-join status quo.
6. Repeats for up to 20 rounds, stopping early if a membership configuration recurs.
7. Writes the cache files, trajectory parquet, JSON summary, and a manifest row for every
   *new* solve.

Re-running the identical command later reuses every previously-computed club-state solve
from cache and only computes newly-encountered states.

## Extending the decision rule

`src/club/club_decision.py`'s `DecisionRule` interface (`probability()` / `decide()`) is the
extension point for moving beyond the current myopic model to belief-based expectations,
within-round best-response iteration, or short-horizon lookahead -- each becomes a new
`DecisionRule` subclass there, without touching `src/club/club_game.py`'s round loop. Wire a
new rule into the CLI via `src/club/club_decision.py::build_decision_rule()`.
