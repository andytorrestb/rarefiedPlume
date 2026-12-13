# Plate Resolution Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For every finished plate-unigas-2 case (25 plate + 5 free), report whether the mesh and time step resolve the flow, using the criterion that applies to each cell type of the hybrid USP-DSMC solver, broken down by flow region.

**Architecture:** A pure module (`plumetools/plateugf/resolution.py`) computes per-cell metrics from arrays and summarises them per region. A thin reader turns a reconstructed case into those arrays and writes `results/resolution.yaml` plus slice maps. A family step (`plumetools/plateugf/resolutionfamily.py`) gathers all cases into one table and heatmaps. A `msub` script runs both. It only reads the run output, so no solver change and no reruns.

**Tech Stack:** Python 3 (numpy, pandas, PyYAML, matplotlib), pytest, bash/PBS (`msub`).

**Spec:** No separate spec file. The design is the "Design" section below. It was agreed in conversation on 2026-12-13 and is grounded in Vasileiadis et al. 2025, *uniGasFoam*, CPC 310:109532 (§2.2, §3.4–3.5, eqs. 9–13), and in `uniGasFoam/src/lagrangian/uniGas/hybridDecomposition/derived/localKnudsen/localKnudsen.C`.

## Design

Cell type is read from `uniGasCollisionModelId` (1 = DSMC, 0 = USP) at the judged time. A cell "has gas" when `rhoN_Ar > 0` and `translationalT_Ar > 0`.

| Cell type | Criterion | Source of values | Limit |
|---|---|---|---|
| DSMC | effective collision spacing / λ (accounts for sparse sub-cells) | `cai2012ugf.verdict.effective_spacing_over_mfp` | gate `max_effective_spacing_over_mfp` (= case.yaml `checks.max_cell_over_mfp`, default 1.0); also report fraction over the solver target `adaptive.max_sub_cell_size_mfp_ratio` (0.5) |
| DSMC | Δt / mean collision time | `timeStepMCTRatio_Ar` | `verdict.max_time_step_mct_ratio` (0.2) |
| DSMC | particles per cell above n/n0 floor | `uniGasRhoNMean_Ar` (0 where `rhoN_Ar` = 0) | `min_particles_per_dsmc_cell` (5) |
| USP | **cell gradient number** G = h · max(\|∇ρ\|/ρ, \|∇T\|/T, \|∇U\|/max(\|U\|, u0)), h = largest cell extent | sampled means `rhoN_Ar`, `translationalT_Ar`, `UMean_Ar`; ∇ by the solver's stencil (max over face neighbours of \|ΔQ\|/\|Δc\|) | `max_usp_gradient_number` = **0.2 (provisional, owner to confirm)** |
| USP | **split check:** Kn_GLL recomputed from the sampled means (same formula, λ = `variableHardSphereMeanFreePath_Ar`) | as above | USP cell flagged if > `decomposition.breakdown_max` (0.05) |
| wall cells (any type) | cell extent normal to the plate (x) / λ | extents, mfp | reported only |

u0 = sqrt(2 k T / m) (most probable speed, as in eq. 9 and the solver). The solver's own `KnGLL` field is smoothed 5 passes and time-averaged, so it can hide steep gradients. The split check recomputes it from the long-time means without smoothing.

Regions use `viz.regions(x, standoff_m)`. **plume** = near_nozzle ∪ mid_plume (0 < x < 0.75 s), **impingement** = before_plate (0.75 s ≤ x < s) minus wall cells, **wall** = owner cells of the `plate` patch faces, **downstream** = beside_behind_plate (x ≥ s), plus **all**. A free twin uses s = `meta.standoff_over_D` × `nozzle.exit_diameter_m` and has an empty wall region.

## Global Constraints

- Work on branch `feat/resolution-check` off `main`. Commit code and tests only. Never commit anything under `results/` or `cases/*/Cases/`.
- No solver change, no rebuild, no case regeneration. The module only reads case files and writes only under `<case>/results/` and `cases/plate-unigas-2/results/resolution/`.
- Login node: nothing over ~1 min. A single unit-test file is OK there. The full suite and every real-case run go through `msub` (shortq, 2 h), never `qsub`. Check the job's comment right after submitting (RM-failure mail loop).
- Mean field name comes from `unigas.yaml` `fields.mean_field` (`Ar`), never hard-coded.
- Limits come from the case's own `unigas.yaml` and `case.yaml` through `cai2012ugf.verdict.resolve_limits` and `cai2012ugf.settings.load_settings`. The one new limit, `max_usp_gradient_number = 0.2`, is a module constant `USP_GRADIENT_LIMIT`, reported in the YAML so it is visible.
- Excluded cells are counted, never silently dropped: no gas, mfp not finite or ≥ `verdict.SENTINEL`, or model id not 0/1.

## Review Focus

1. **Cells with no gas or a sentinel mean free path** (behind the plate, domain corners). They must be excluded from every metric and counted, with no NaN in any statistic or warning noise. → Task 1 `test_empty_and_sentinel_cells_are_excluded_and_counted`.
2. **A free twin** (`plate: null`). Regions come from `meta.standoff_over_D` with an empty wall region, and no reader crash. → Task 1 `test_free_twin_regions_have_no_wall`, Task 2 `test_free_twin_context`.
3. **Near-stagnation cells** (|U| → 0 in front of the plate). The velocity gradient must use max(|U|, u0) so G does not blow up. → Task 1 `test_velocity_gradient_uses_thermal_speed_floor`.
4. **A gas cell next to an empty cell.** The pair is skipped, so an empty neighbour does not create a fake 100 % jump. → Task 1 `test_empty_neighbour_does_not_create_gradient`.
5. **The newest time lacks `C`/`V`/`uniGasCollisionModelId`** (written only by Allpost at some times). The reader picks the newest time that has all of them, and errors naming the missing file if none does. → Task 2 `test_picks_newest_complete_time`.

---

### Task 1: Per-cell metrics and region summary (pure)

**Files:**
- Create: `plumetools/plateugf/resolution.py`
- Test: `tests/unit/test_plateugf_resolution.py`

**Interfaces:**
- Consumes: `cai2012ugf.verdict.effective_spacing_over_mfp(extents, sub_cell_levels, particles, mfp)`, `verdict._stats(values, limit)`, `verdict.SENTINEL`; `plateugf.viz.regions(x, standoff_m)`.
- Produces:
  - `USP_GRADIENT_LIMIT: float = 0.2`
  - `face_gradients(centres: ndarray (n,3), owner: ndarray (n_int,), neighbour: ndarray (n_int,), values: ndarray (n,), valid: ndarray[bool] (n,)) -> ndarray (n,)`: per cell, the max over internal-face neighbours of |Δvalue|/|Δcentre|, counting only pairs where both cells are valid; 0 where there is none. Use `np.maximum.at`.
  - `relative_gradients(centres, owner, neighbour, *, rho_n, temperature, velocity (n,3), molecular_mass_kg: float) -> ndarray (n,3)`: columns |∇ρ|/ρ, |∇T|/T, |∇U|/max(|U|, u0); NaN rows where the cell has no gas.
  - `region_masks(centres, *, standoff_m: float, wall_cells: ndarray[int]) -> dict[str, ndarray[bool]]` with keys `plume, impingement, wall, downstream, all` (`impingement` excludes wall cells).
  - `assess_arrays(fields: dict, *, n0: float, limits: dict, regions: dict) -> dict`. `fields` keys: `collision_model_id, particles, mfp, extents, sub_cell_levels, time_step_mct_ratio, number_density, rel_grad`. `limits` keys: `max_effective_spacing_over_mfp, dsmc_sub_cell_target, max_time_step_mct_ratio, min_particles_per_dsmc_cell, occupancy_floor_n_over_n0, max_usp_gradient_number, breakdown_max`. Returns `{"limits": limits, "regions": {name: region_doc}}`, where `region_doc` = `{"cells", "excluded", "dsmc": {"cells", "effective_spacing_over_mfp" (stats vs gate), "fraction_over_sub_cell_target", "time_step_mct_ratio", "particles_above_floor", "cells_below_particle_minimum"}, "usp": {"cells", "gradient_number" (stats vs limit), "split_flagged": int, "split_flagged_fraction"}, "wall_normal_extent_over_mfp"}` (stats; only in `wall`). Also returns per-cell arrays under key `"_cells"`: `{"gradient_number", "effective_spacing_over_mfp", "split_flagged"}` for the figures in Task 3. Strip it before writing the YAML.
  - G = `extents.max(axis=1) * nanmax(rel_grad, axis=1)`; split Kn_GLL = `mfp * nanmax(rel_grad, axis=1)`.

- [ ] **Step 1: Write the failing tests**

Use a 1-D chain of 5 cells along x (centres 0..4 m, internal faces (0,1),(1,2),(2,3),(3,4)), all extents 1 m.
  - `test_face_gradient_matches_linear_profile`: values 2x+1 → `face_gradients` = 2 everywhere.
  - `test_empty_neighbour_does_not_create_gradient`: values [1,1,1,1,0] with cell 4 invalid → cell 3 gradient 0.
  - `test_velocity_gradient_uses_thermal_speed_floor`: |U| = 0, 0, 1, 1, 1 m/s along x, T = 300 K, m = 6.63e-26 → column 2 of cell 1 ≈ 1/u0 (u0 = sqrt(2·1.380649e-23·300/6.63e-26)), `rel=1e-9`.
  - `test_relative_gradients_nan_without_gas`: rho_n[2] = 0 → row 2 all NaN, other rows finite.
  - `test_region_masks_split_along_axis`: centres x = 0.5, 1.5, 2.5, 3.5, 4.5; standoff 4; wall_cells [3] → plume = cells 0–2, wall = cell 3, impingement empty, downstream = cell 4.
  - `test_free_twin_regions_have_no_wall`: same centres, wall_cells empty int array → `wall.sum() == 0`, impingement = cell 3.
  - `test_assess_dsmc_and_usp_metrics`: ids [1,1,0,0,0], extents 1 m, mfp 1 m; rel_grad max per USP cell 0.1, 0.5, 0.1 → `usp.gradient_number.max == 0.5`, `fraction_over_limit == 1/3`, `split_flagged == 3` (λ·0.1 > 0.05).
  - `test_empty_and_sentinel_cells_are_excluded_and_counted`: one cell with number_density 0, one with mfp = SENTINEL, one with id 2 → `regions["all"]["excluded"] == 3`; no NaN in any stats value (walk the dict).

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/unit/test_plateugf_resolution.py -q` (login node OK)
Expected: FAIL, `ModuleNotFoundError: plumetools.plateugf.resolution`.

- [ ] **Step 3: Implement the functions in `plumetools/plateugf/resolution.py`**

Module docstring: the Design table above, in short.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/unit/test_plateugf_resolution.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git checkout -b feat/resolution-check
git add plumetools/plateugf/resolution.py tests/unit/test_plateugf_resolution.py
git commit -m "plateugf.resolution: per-cell USP/DSMC resolution metrics by region"
```

### Task 2: Case reader, YAML report and CLI

**Files:**
- Modify: `plumetools/plateugf/resolution.py`
- Modify: `plumetools/plateugf/workflow.py` (subcommand `resolution check <case_dir> [--time T]`)
- Test: `tests/unit/test_plateugf_resolution.py`

**Interfaces:**
- Consumes: Task 1 functions; `cai2012ugf.verdict.mesh_extents(case_dir)`, `verdict._read(time_dir, name, n)`, `verdict.resolve_limits(settings.verdict, cfg.checks)`; `rarefaction.foam._mesh_topology(case_dir)`; `mesh.boundary.read_boundary(case_dir)` (`PatchInfo.start_face`, `.n_faces`); `cai2012ugf.settings.load_settings(case_dir)` (`.fields.mean_field`, `.verdict`, `.adaptive.max_sub_cell_size_mfp_ratio`, `.decomposition.breakdown_max`); `nozzleplume.config.load_case_config`; `nozzleplume.exitstate.from_config(cfg).number_density_per_m3`; `plateugf.post._times`.
- Produces:
  - `REQUIRED_FIELDS = ("C", "V", "uniGasCollisionModelId")`
  - `judged_time(case_dir: Path) -> str`: newest time directory holding all of `REQUIRED_FIELDS`. Raises `PostError` naming the missing file(s) of the newest time when none qualifies.
  - `case_context(case_dir: Path) -> dict`: keys `standoff_m, plate` (tuple `(x0, x1, y_half, z_half)` or `None`), `wall_patch` (str or `None`), `label, n0, molecular_mass_kg, limits`. For a free twin, `standoff_m = meta.standoff_over_D * nozzle.exit_diameter_m`.
  - `check_case(case_dir: Path, time: str | None = None) -> dict`: writes `<case>/results/resolution.yaml` (header comment `# GENERATED by plumetools.plateugf.resolution`, then `time`, `case`, the `assess_arrays` document without `_cells`) and returns the full result including `_cells`.

- [ ] **Step 1: Write the failing tests**
  - `test_picks_newest_complete_time(tmp_path)`: time dirs `0.1` (all three files) and `0.2` (no `C`) → `"0.1"`; with `0.1` also missing `V` → `PostError` whose message contains `"C"`.
  - `test_free_twin_context(tmp_path)`: monkeypatch `load_case_config` to return a config with `plate=None`, `meta={"standoff_over_D": 25, ...}`, exit diameter 0.2 → `standoff_m == 5.0`, `plate is None`, `wall_patch is None`.

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/unit/test_plateugf_resolution.py -q`
Expected: the two new tests FAIL (`AttributeError`).

- [ ] **Step 3: Implement `judged_time`, `case_context`, `check_case` and the CLI subcommand**

Wall cells = `owner[start_face:start_face + n_faces]` of the `plate` patch (`cfg.plate_diagnostics.wall_patch`, else `"plate"`). The CLI prints one line per region: `region: dsmc spacing p95/max, dt/tau max, usp G p95/max, split_flagged`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/unit/test_plateugf_resolution.py -q`
Expected: all pass.

- [ ] **Step 5: Real-case smoke run (msub)**

From `cases/plate-unigas-2`: `msub -v CMD="python -m plumetools.plateugf resolution check cases/plate-unigas-2/Cases/Kn0p01_zD25" runPytest.sh`, then `checkjob <id>` for the comment.
Expected: the job log shows the per-region lines. `Cases/Kn0p01_zD25/results/resolution.yaml` exists, `all.cells` = 321814, and `all.dsmc.cells + all.usp.cells + all.excluded == 321814`.

- [ ] **Step 6: Commit**

```bash
git add plumetools/plateugf/resolution.py plumetools/plateugf/workflow.py tests/unit/test_plateugf_resolution.py
git commit -m "plateugf.resolution: case reader, resolution.yaml and CLI"
```

### Task 3: Slice maps of the resolution metrics

**Files:**
- Modify: `plumetools/plateugf/viz.py` (`draw` gains `fields: dict = FIELDS, keys: dict = _KEYS, prefix: str = "slice"`; default behaviour unchanged)
- Modify: `plumetools/plateugf/resolution.py` (`check_case` also draws)
- Test: `tests/unit/test_plateugf_resolution.py`, `tests/unit/test_plateugf_viz.py` (existing test must still pass unchanged)

**Interfaces:**
- Consumes: Task 2 `check_case` result `_cells`; `viz.draw`.
- Produces: `RESOLUTION_FIELDS` (viz-style dict) for `model` (DSMC/USP, linear 0–1), `spacing` (DSMC effective spacing/λ, log 0.01–10), `gradient` (USP G, log 1e-3–10), `split` (flagged USP cells, 0/1). Files `results/resolution-<field>-<plane>.png`. A free twin with `plate=None` draws without the plate outline (pass `plate=(0, 0, 0, 0)`).

- [ ] **Step 1: Write the failing test**

`test_resolution_slices_written(tmp_path)`: synthetic data as in `test_plateugf_viz.py::test_slices_write_one_image_per_field_and_plane`, plus the four keys → written names == `resolution-{model,spacing,gradient,split}-{y0,z0}.png`.

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/unit/test_plateugf_resolution.py tests/unit/test_plateugf_viz.py -q`
Expected: the new test FAILS, the viz tests pass.

- [ ] **Step 3: Add the `draw` parameters and the drawing call in `check_case`**

- [ ] **Step 4: Run the tests to verify they pass**

Same command. Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add plumetools/plateugf/viz.py plumetools/plateugf/resolution.py tests/unit/test_plateugf_resolution.py
git commit -m "plateugf.resolution: slice maps of cell type, spacing, USP gradient, split flags"
```

### Task 4: Family table, heatmaps and the sweep runner

**Files:**
- Create: `plumetools/plateugf/resolutionfamily.py`
- Modify: `plumetools/plateugf/workflow.py` (subcommand `resolution family <cases_dir> --output <dir>`)
- Create: `cases/plate-unigas-2/runResolution.sh` (PBS: shortq, walltime 2:00:00, nodes=1:ppn=4, `-N resolution`; `CASES` env var, default all `Cases/*/`; runs `check` per case, logs and continues past a failing case, then `family`; exits non-zero if any case failed)
- Test: `tests/unit/test_plateugf_resolutionfamily.py`

**Interfaces:**
- Consumes: `Cases/*/results/resolution.yaml` (Task 2 schema); `familyplots.kn_tag`.
- Produces:
  - `family_table(cases_dir: Path) -> pd.DataFrame` with one row per (case, region) and columns `case, kn, zd` (`inf` for free), `region, dsmc_cells, usp_cells, excluded, dsmc_spacing_p95, dsmc_spacing_max, dsmc_spacing_frac_over, dsmc_frac_over_sub_cell_target, dsmc_dt_tau_max, dsmc_below_min_particles, usp_G_p95, usp_G_max, usp_G_frac_over, usp_split_flagged_frac, wall_extent_over_mfp_p95`. `kn` and `zd` are parsed from the case name (`Kn0p01_zD25` → 0.01, 25.0).
  - `draw_heatmaps(table, out_dir) -> list[Path]`: for the regions `impingement`, `wall` and `all`, one Kn × zD heatmap each of `dsmc_spacing_frac_over`, `usp_G_frac_over` and `usp_split_flagged_frac`, annotated with values.
  - Output: `cases/plate-unigas-2/results/resolution/resolution_family.csv` + `resolution-<metric>-<region>.png`.

- [ ] **Step 1: Write the failing tests**
  - `test_family_table_parses_names_and_regions(tmp_path)`: write two minimal `resolution.yaml` (`Kn0p01_zD25`, `Kn0p01_free`) → 2 × 5 rows; the `zd` of the free row is `inf`; `usp_G_max` matches the YAML.
  - `test_case_without_report_is_skipped(tmp_path)`: a third case dir with no YAML → absent from the table, no error.

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/unit/test_plateugf_resolutionfamily.py -q`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `family_table`, `draw_heatmaps`, the CLI subcommand and `runResolution.sh`**

- [ ] **Step 4: Run the new tests, then the full suite via msub**

Run: `python -m pytest tests/unit/test_plateugf_resolutionfamily.py -q`, then from `cases/plate-unigas-2`: `msub runPytest.sh` and `checkjob <id>`.
Expected: all pass, and the full unit suite reports no failures.

- [ ] **Step 5: Run the sweep**

From `cases/plate-unigas-2`: `msub runResolution.sh`, then `checkjob <id>`.
Expected: 30 `Cases/*/results/resolution.yaml`, `results/resolution/resolution_family.csv` with 150 rows (30 × 5), the 9 heatmaps, and job exit 0.

- [ ] **Step 6: Commit (code only)**

```bash
git add plumetools/plateugf/resolutionfamily.py plumetools/plateugf/workflow.py cases/plate-unigas-2/runResolution.sh tests/unit/test_plateugf_resolutionfamily.py
git commit -m "plateugf: resolution family table, heatmaps and sweep runner"
```

## After the plan (decisions, not code)

- **Confirm or change `USP_GRADIENT_LIMIT` (0.2)** once the distributions are in. The YAML keeps the full statistics, so changing the limit means re-running `check` only.
- **Mesh-convergence pair:** if the impingement or wall regions fail (DSMC spacing over the gate, large G, or many split-flagged USP cells), rerun one case (Kn0p01_zD25 is the first candidate) with `plate_refinement_level` + 1 and compare loads and profiles. That is a run, decided separately.
