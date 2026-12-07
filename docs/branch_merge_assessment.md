# Merging `tradeXiurong11` into `tradephilouhawi` — Assessment & Approach

**Status: assessment/planning document only — nothing described here has been executed.**

## Context

`tradephilouhawi` (current branch) and `tradeXiurong11` (colleague Xiurong Hu's branch, remote-only) have been developed in parallel for ~4 months and both need to end up as one branch eventually. This document assesses how hard that merge will actually be and lays out a recommended approach. All findings below come from directly interrogating the git history (`git log`, `git diff --stat`, and a real, non-destructive `git merge-tree` simulation of the merge) rather than assumptions, so the conflict list is exact, not estimated.

## Bottom line

**Hard but tractable — plan for ~6–10 focused working days, not a quick merge.** The branches share a real common ancestor from 4 months ago and have been synced before (Xiurong's history contains several past merges *from* `tradephilouhawi`), so this is a "re-sync after a long parallel stretch," not a reconciliation of two alien codebases. Git's own merge simulation shows the textual-conflict surface is concentrated in **11 files**, not scattered everywhere — and about half of those turn out to be trivial once actually inspected. The real difficulty isn't git mechanics; it's that several of the conflicts encode genuine **scientific/design decisions** (a different regional-aggregation scheme, a different core elasticity value, a different projection horizon, one branch deleting the CBAM/export-subsidy module outright) that need Xiurong's input to resolve correctly, not just careful merging.

## Divergence facts

- Merge base: `afb330b` "Refactor scripts/ → run/, unify data processing, simplify future scenarios" — 2026-04-27.
- `tradephilouhawi`: 87 commits since the base, tip `e1b6a82` (2026-08-19). Diff vs base: 79 files, +15,330/−6,455 lines.
- `origin/tradeXiurong11`: only 3 commits since the base, tip `c3afe01` (2026-08-18). Diff vs base: 366 files, +521,713/−1,281 lines — **but 333 of those 366 files (91%) are new raw data files under `Data/Model_inputs/`** (parquet/csv/mif dumps like a 239k-line SSP scenario CSV and a 58k-line population CSV); only **30 are `.py` files**. The eye-catching "+521k lines" is data bulk, not code complexity.
- The working tree had 6 uncommitted modified files (`.github/copilot-instructions.md`, `.gitignore`, `docs/viz_cli_guide.md`, `run/analyze_policy_sensitivity.py`, `run/build_bilateral_trade_tables.py`, `src/viz_resource_shuffling.py`) plus one untracked file, `docs/atlas_region_expansion_plan.md`, at the time of this assessment. That untracked doc turns out to be directly relevant (see below).

## Ground-truth conflict inventory (from a real `git merge-tree` simulation)

11 paths conflict. Severity reflects actual inspection of each diff, not just the conflict *type*:

| File | Type | Severity | Why |
|---|---|---|---|
| `Data/Model_inputs/A_10a_trace_supply_curves_aggregated_ATLAS.parquet` | add/add (binary) | Data decision | Both sides independently added a same-named file with **different binary content** (57KB vs 39KB) — git cannot merge binaries; a human/data decision is required. |
| `config/model_settings.py` | content | **High (semantic)** | Both restructured this shared config, and worse, disagree on real parameter values — see below. |
| `run/README.md` | modify/delete | Low | Xiurong deleted it, philouhawi expanded it — trivial, keep philouhawi's. |
| `run/run_future_scenarios.py` | content | **Very high** | Both did 1,000+ line rewrites of the same orchestration script. New functions don't collide by name, but they're woven through the same control flow/CLI/main() — needs hand reassembly, not hunk-by-hunk resolution. |
| `run/run_history_validation.py` | content | Moderate | philouhawi's change is only 21 lines (trivial); Xiurong added ~630 lines of new validation-metrics infra (r2/mape/rmse/msle). Take Xiurong's, reapply philouhawi's small tweak. |
| `src/core_equation.py` | content | Moderate | philouhawi heavily reworked the CET/no-CET solvers; Xiurong added one self-contained new function (`_solve_autarky_no_cet`). Low real overlap — should port cleanly. |
| `src/parameters.py` | content | **Low (looks scarier than it is)** | Flagged as conflicted, but philouhawi's actual change is 3 trivial edits (moved an import, added a comment) against Xiurong's substantial rewrite. Easy once you see the real diff. |
| `src/policy.py` | modify/delete | **High (semantic)** | Xiurong's branch **deleted this file outright** — it held all CBAM carbon-price and export-subsidy logic. philouhawi expanded it. Nothing in Xiurong's rewritten `parameters.py`/`core_equation.py` absorbed this logic — confirmed by grepping for cbam/policy/export_subsidy in both, zero hits. Default to keeping philouhawi's, but confirm with Xiurong this was an intentional scope choice, not a regression. |
| `src/projection.py` | content | **High** | `build_future_scenario_drivers()` — the *same* function, both sides added a genuinely different new parameter for unrelated features (philouhawi: `scenarios`; Xiurong: `base_qdc0`) that both need to coexist in one merged signature. |
| `src/visualization/viz_projection.py` | content (rename + edit) | **Very high** | Xiurong moved this file into a new `src/visualization/` package; philouhawi rewrote ~1,200 lines of it in place at the old path. Classic worst-case git scenario (rename collides with heavy edit). |
| `uv.lock` | modify/delete | Low (mechanical) | philouhawi deleted the lockfile from git entirely; Xiurong still tracks it. Resolve by regenerating fresh post-merge, never hand-merge a lockfile. |

## Non-conflicting differences that matter anyway

These won't produce git conflict markers (only one side touches the line, so it "auto-merges") but silently change model behavior if not deliberately reconciled:

- **Regional aggregation scheme**: Xiurong's `FILE_REGION_MAPPING` now points at `regionmapping_ATLAS27_REMIND12_TRACE15.csv` (27-region ATLAS mapping); philouhawi's is still on the 12-region REMIND/H12 mapping. This is the single biggest hidden landmine — it's a data/methodology mismatch, not a text conflict. **This overlaps directly with the currently-untracked `docs/atlas_region_expansion_plan.md`**, which independently scopes exactly this REMIND-H12 → ATLAS-27 transition (blocking data gaps, schema mismatches, code-side hardcoding to fix — including in `src/policy.py` and `src/viz_projection.py`, the very files also in conflict above). Xiurong's `projection.py` additions (`_expand_trace_table_to_new_regions`, `_expand_supply_fits_to_new_regions`, etc.) suggest their branch already has real progress toward this. Recommend treating "unify the region mapping" as a shared prerequisite workstream, informed by both the merge and that plan doc — not something to silently resolve as a side effect of conflict resolution.
- **Core elasticity value**: `DEFAULT_ELAS["eps_d"]` = 0.1 (philouhawi, unchanged from base) vs 0 (Xiurong's). A scientific calibration choice, not a style choice.
- **Projection horizon**: `PROJ_YEARS` 2025–2070 (philouhawi) vs 2025–2050 (Xiurong's).
- **Validation window**: `VALID_YEAR_MIN` 2015 vs 2011.
- **`GENERATE_FIGURES`**: `True` vs `False` — minor but a silent-behavior-change risk.
- **Data-management convention drift**: both branches independently abandoned the DVC pointer (`Data/Model_inputs/model_inputs.dvc`, deleted on philouhawi's side too) and started committing raw parquet/CSV files directly into git — contradicting the documented "DVC-tracked, pulled from the sibling pipeline repo" convention in `CLAUDE.md`. Worth fixing once during this merge (pick DVC or committed-files, not both) rather than perpetuating two ad hoc conventions.

## Recommended approach (phased)

**Phase 0 — Preconditions (~½ day)**
- Decide the fate of the 6 dirty files and commit `docs/atlas_region_expansion_plan.md` (it's genuinely useful reference material for Phase 4, not just a stray file).
- Create a dedicated integration branch off `tradephilouhawi` (e.g. `merge/xiurong11`) — never attempt this directly on `tradephilouhawi` or `main`.
- Fetch/track `origin/tradeXiurong11` as a real local branch so history and blame are easy to reference during resolution.

**Phase 1 — Mechanical conflicts, low/moderate severity (~1–2 days)**
Resolve easiest-first to shrink the diff before tackling the hard files:
- `run/README.md`, `uv.lock` — pick a side; regenerate the lockfile with `pixi install`/`uv lock` afterward rather than hand-merging it.
- `src/parameters.py` — reapply philouhawi's 3-line change on top of Xiurong's rewrite.
- `run/run_history_validation.py` — take Xiurong's rewrite, reapply philouhawi's 21-line tweak.
- `src/core_equation.py` — take philouhawi's as base, port in Xiurong's self-contained `_solve_autarky_no_cet`.
- Verify (don't blindly trust) the files `merge-tree` auto-merged cleanly: `pyproject.toml`, `src/variants.py`.

**Phase 2 — Semantic/config conflicts, ideally with Xiurong (~1–2 days + coordination)**
- `config/model_settings.py`: reconcile line-by-line; treat `eps_d`, `PROJ_YEARS`, `VALID_YEAR_MIN`, `GENERATE_FIGURES`, and the region-mapping file as decisions requiring a short sync with Xiurong, not something to pick unilaterally.
- `src/policy.py`: confirm with Xiurong whether the CBAM/export-subsidy module was intentionally out of scope for their branch or an unintended drop; default to keeping philouhawi's.
- `src/projection.py`: manually combine both new `build_future_scenario_drivers()` parameters (`scenarios` and `base_qdc0`) into one signature, threading both through `build_future_demand_drivers`.

**Phase 3 — The two hard files (~2–4 days)**
- `run/run_future_scenarios.py`: since new functions don't collide by name but are woven through shared control flow/CLI, resolve structurally — map each side's function list, decide a target call graph, and reassemble by hand rather than trusting hunk-by-hunk conflict markers.
- `src/visualization/viz_projection.py`: keep philouhawi's rewritten content, physically relocate it into `src/visualization/` (adopting Xiurong's package restructure), then re-diff against Xiurong's version to pull in anything region-expansion-specific that's missing.

**Phase 4 — Data reconciliation (parallel track, timeline depends on Xiurong/pipeline coordination)**
- Resolve the one true binary add/add conflict by regenerating from the data-pipeline repo rather than arbitrarily picking a committed copy.
- Decide the `Data/Model_inputs` convention going forward (DVC vs. committed files) once, here.
- Sequence this alongside `docs/atlas_region_expansion_plan.md` so the region-mapping decision is made once, not twice.

**Phase 5 — Validation (~1–2 days minimum)**
- `pixi run python -m py_compile` on every touched file.
- Run `run_history_calibration.py` / `run_history_validation.py` on the merged branch and diff results against both parents' last-known-good outputs — silent parameter changes (`eps_d`, region mapping, projection years) can change results with no code-level error.
- Run `run_future_scenarios.py` end-to-end for at least one scenario representative of each side's new features (an Armington-preference scenario from Xiurong's work; a CBAM/export-subsidy run from philouhawi's) to confirm both survived reconciliation.

## Immediate next steps

1. Decide what to do with the currently-dirty working tree before any merge work starts.
2. Get a short sync with Xiurong Hu on the four genuinely-scientific decisions (region mapping, `eps_d`, projection horizon, `policy.py`'s fate) — these aren't resolvable from the code alone.
3. Create the integration branch and start with Phase 1's easy wins to validate the approach before investing real time in Phase 3's two hard files.
