# Plate-load discrepancy diagnostics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In-run wall, injection and virtual-surface tallies in an isolated uniGasFoam build, plate-free twins of the plate cases, and a Python comparison (Cai ↔ free twin ↔ plate) with startup and uncertainty analysis and three figures, from one command.

**Architecture:** uniGasFoam gains passive per-event tallies (wall impacts, insertions, deletions) in `boundaryMeasurements` and a new `uniGasFields` model, `uniGasPlateDiagnostics`. The model writes:
- one reduced row per step (`history.dat`);
- block sums (`blocks.dat`) under `postProcessing/plateDiagnostics/<startTime>/`;
- a master-only checkpoint in `<t>/uniform/plateDiagnostics`.

`plumetools.plateugf` gains:
- a reader;
- statistics;
- Cai extensions;
- metrics;
- figures;
- the case generation for a new study `cases/plate-diagnostics/` (plate cases + `plate: null` twins).

**Tech Stack:** OpenFOAM v2512 + the uniGasFoam fork (C++), Python 3 (numpy, pandas, matplotlib, PyYAML, pytest), PBS via `msub` on VEGA.

**Spec:** `docs/superpowers/specs/2026-12-04-plate-diagnostics-design.md`

## Global Constraints

- Never modify `cases/cai2012-unigas/**` or `cases/plate-unigas/**`. Never write into their `Cases/`.
- Never change:
  - the numerical method, the boundary conditions, `nEquivalentParticles`, or the legs;
  - `writeInterval`, or the existing `uniGasVolFields` entries.

  New solver code draws no random numbers and does not modify particle state.
- uniGasFoam work happens only in the worktree `/scratch/torresfa/OpenFOAM/uniGasFoam-diag` (branch `feat/plate-diagnostics` off `ce427b3`). The checkout `/scratch/torresfa/OpenFOAM/uniGasFoam` is never switched or edited.
- Builds run only in an msub job, with `WM_PROJECT_USER_DIR=/home2/torresfa/OpenFOAM/torresfa-v2512-diag`. Never write the production `$FOAM_USER_LIBBIN` or `$FOAM_USER_APPBIN` (memory: SIGBUS on NFS).
- Submit with `msub`, never `qsub`. Nothing longer than ~1 min runs on the login node; focused `pytest` files are fine. At most 4 jobs queued.
- The main checkout `/scratch/torresfa/OpenFOAM/rarefiedPlume` holds the owner's uncommitted work (`transient.py` and others). Work only in the worktree `.claude/worktrees/plate-diagnostics` and never touch the main checkout.
- Solver output covers the **modelled quarter**. Symmetry multiplicity (4) and mirror factors (×2 for a half-plate from the quarter) are applied only in `plumetools/plateugf/diagio.py`. Solid angle is applied only in `diagnostics.angular`.
- Heat sign: positive into the plate (`Q = (Ein − Eout)/dt`), as in `nozzleplume.post`.
- Half plate: s > 0 of the mirrored full plate, with `F_half = Σ F_x` and `M_half = Σ s F_x`, about the centreline through (H, 0, 0), as in `family.half_plate`.
- Sphere radii (1, 2, 4) m = 5, 10, 20 Dₑ (Dₑ = 0.2 m). Planes at x = H. Rectangle half-sizes = the plate's 17.07 × 5.94 m.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## File formats (contract between C++ and Python)

`postProcessing/plateDiagnostics/<startTime>[_<k>]/history.dat`: `<startTime>` is `runTime.timeName()` at construction. If the directory exists, `_1`, `_2`, … are appended. Comment header:

```
# plateDiagnostics history v1
# wallPatch plate
# columns step t dt mInj mBackflow mInc Ein Eout Q Fx Fy Fz mIncUp QUp FxUp ShearAbsUp FxHalfY MHalfY FxHalfZ MHalfZ nParcels nGuardViolations
# kinds counter time step total total total total total rate rate rate rate total rate rate rate rate rate rate rate instant total
# units - s s kg kg kg J J W N N N kg W N N N Nm N Nm - -
```

The data rows are whitespace-separated, `%.10g`. Notes on the columns:
- `total` means summed over the step's events;
- `rate` means total/dt or Σ_f fDBF·A_f (an impulse/dt);
- the `Up` columns are faces with n̂·x̂ < −0.5;
- `ShearAbsUp` = Σ_f |fD_t|·A_f over the upstream faces, with fD_t = fD − (fD·n̂)n̂;
- `FxHalfY` = Σ F_x and `MHalfY` = Σ y_f F_x over all quarter faces; the same with z for the `HalfZ` pair;
- `mBackflow` = mass deleted at `backflowPatch`;
- a free twin (no `wallPatch`) writes 0 in every wall column.

`.../blocks.dat` has a header that repeats the geometry:

```
# plateDiagnostics blocks v1
# blockInterval 0.00025
# sphereRadii 1 2 4
# theta 90 90            (nThetaBins thetaMaxDeg)
# planes 5 17.07 5.94    (x halfY halfZ; repeated per plane)
# bandsY 0 17.07 40
# bandsZ 0 5.94 20
# cos 18
# columns block tStart tEnd sumDt tally i j value
```

Each `tally` has its own i and j:

| tally | i | j |
|---|---|---|
| `sphereOut`, `sphereIn` | radius | θ-bin |
| `planeFwdY`, `planeBwdY` | plane | y-band of the crossing point's \|y\| |
| `planeFwdZ`, `planeBwdZ` | plane | z-band |
| `planeRectFwd`, `planeRectBwd` | plane | 0 |
| `wallY{mInc,Ein,Eout,Fx,Fy,Fz}` | y-band | 0 |
| `wallZ{…}` | z-band | 0 |
| `wallYCos`, `wallZCos` | band | cos θ_inc bin |
| `mInj`, `mBackflow` | 0 | 0 |

Masses are in kg, energies in J, and forces as impulse in N·s. Only non-zero values are written.

## Review Focus

1. **A run resumed from a write that precedes rows already flushed by the crashed segment.** The reader must drop those rows; no t may appear twice. The test goes in Task 1 (`test_segments_drop_rows_after_next_start`).
2. **A rebalancing re-split mid-run copies `uniform/` to every rank.** The totals must not be multiplied by the rank count. The test goes in Task 7 (`diag-check restart`, whose blocks check compares summed blocks with summed rows after the forced re-split).
3. **A sphere that does not fit the domain** (a user enlarges R). The run must fail at start-up with a message naming R and the domain bound, not report silently truncated hemispheres. The test goes in Task 6 (`fit` FatalError in the smoke job with R = 10).
4. **A case still in startup, or with too few post-settling batches.** The comparison must still write `summary.json`, with `flags` set, rather than crash or report a σ of 0. The test goes in Task 9 (`test_short_series_flags_insufficient`).
5. **A free twin or plate case with no `postProcessing/plateDiagnostics`** (sampling not enabled). `compare` must exit 2 with a message naming the case. The test goes in Task 11 (`test_compare_missing_diagnostics_exits_2`).

---

### Task 1: Reader for history and block files

**Files:**
- Create: `plumetools/plateugf/diagio.py`
- Test: `tests/unit/test_plateugf_diagio.py`

**Interfaces:**
- Produces:
  - `read_history(case_dir: Path) -> pd.DataFrame`: the segments concatenated and deduplicated; columns as in the header, plus `segment: str`.
  - `read_blocks(case_dir: Path) -> tuple[BlockGeometry, pd.DataFrame]`: the last segment wins per `block`.
  - `@dataclass BlockGeometry(block_interval: float, sphere_radii: list[float], n_theta: int, theta_max_deg: float, planes: list[tuple[float,float,float]], bands_y: tuple[float,float,int], bands_z: tuple[float,float,int], n_cos: int)`.
  - `symmetry_multiplicity(case_dir: Path) -> int`: `2**len(case.yaml domain.symmetry_planes)`.
  - `segments(case_dir) -> list[Path]`.
  - `DiagnosticsMissing(FileNotFoundError)`.

- [ ] **Step 1: Write failing tests** using synthetic files written by a test helper `_write_segment(tmp, name, rows, header=...)`:
  - `test_history_columns_and_kinds`: the columns equal the header list; reading a header with the wrong version raises `ValueError`.
  - `test_segments_drop_rows_after_next_start`: segment `0` has t = 1..10 and segment `5` has t = 6..8. The result has t = 1..5, 6, 7, 8, each exactly once.
  - `test_same_start_suffix_supersedes`: segments `5` and `5_1` both exist. Only `5_1` contributes rows after t = 5.
  - `test_blocks_last_segment_wins`: block 3 appears in two segments, and the later value is returned.
  - `test_missing_raises`: an empty case raises `DiagnosticsMissing`, with the case path in the message.
  - `test_multiplicity_from_case_yaml`: `symmetry_planes [y, z]` gives 4; `[]` gives 1.
- [ ] **Step 2:** Run `python -m pytest tests/unit/test_plateugf_diagio.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement. Segments are ordered by (float start, suffix k). Segment s keeps rows with `t <= start(s+1) + 1e-12·max(1, t)`.
- [ ] **Step 4:** Re-run. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(plateugf): reader for plateDiagnostics history and block files`.

### Task 2: New study, free-plume twins and the diagnostics dictionary entry

**Files:**
- Modify: `plumetools/nozzleplume/config.py` (add `"plate_diagnostics"` to `_TOP_LEVEL`; nozzleplume ignores it).
- Modify: `plumetools/plateugf/generation.py` (study keys `diagnostics:` and `free_twins:`; free-twin config).
- Modify: `plumetools/plateugf/dictionaries.py` (no plate patch entry when `cfg.plate is None`; append the field entry).
- Modify: `plumetools/plateugf/collisionless.py` (`Model` with `cfg.plate is None` gives the plume density only).
- Create: `plumetools/plateugf/diagdict.py` (renders the `uniGasPlateDiagnostics` entry).
- Create: `cases/plate-diagnostics/{study.yaml,generate_cases.py,hpc_env.sh,README.md}`, and `baseCase/` copied from `cases/plate-unigas/baseCase` with `meta.unigas_commit: pending-diag`.
- Test: `tests/unit/test_plateugf_diaggen.py`

**Interfaces:**
- Produces:
  - `diagdict.render_entry(cfg_raw: dict) -> str`: the `field { fieldModel uniGasPlateDiagnostics; … }` text from `cfg_raw["plate_diagnostics"]`.
  - `diagdict.default_block_interval(cfg_raw: dict) -> float`: `sampling_domain_transits × x_max_m / U0 / 100`.
  - `generation.free_twin_config(plate_cfg: dict) -> dict`.
  - Case names `Kn<k>_zD<h>` and `Kn<k>_free` (the twin of `Kn<k>_zD25`; `plate_diagnostics.planes` at x = H of that zD).
- `plate_diagnostics` schema in `case.yaml`:
  - `wall_patch: plate|null`, `backflow_patch: nozzle`, `origin_m: [0,0,0]`;
  - `sphere_radii_m: [1.0, 2.0, 4.0]`, `n_theta_bins: 90`, `theta_max_deg: 90`;
  - `planes: [{x_m, half_y_m, half_z_m}]` (twins only);
  - `bands_y: [0, half_y, 40]`, `bands_z: [0, half_z, 20]`, `n_cos_bins: 18`;
  - `block_interval_s: null` (→ default), `flush_rows: 2000`, `surface_clearance_fraction: 0.5`.

- [ ] **Step 1: Write failing tests:**
  - `test_entry_renders_all_keys`: the rendered text contains `sphereRadii (1 2 4);`, `nThetaBins 90;`, `bandsY (0 17.07 40);`, `blockInterval`, and `wallPatch plate;`. A twin has no `wallPatch` line.
  - `test_default_block_interval`: Kn100_zD25 (x_max 7.0, U0 = 706.95, 3 transits) gives `3*7/706.95/100` to rel 1e-9.
  - `test_free_twin_config`:
    - `plate` is None;
    - `domain` is identical to the zD25 case;
    - a `box` refinement region named `virtualPlate` at `mesh.plate_refinement_level` spans x ∈ [5.0, 5.25], y ∈ [0, 17.07], z ∈ [0, 5.94];
    - `plate_diagnostics.planes == [{x_m: 5.0, half_y_m: 17.07, half_z_m: 5.94}]`.
  - `test_boundaries_dict_without_plate`: the free-twin `boundariesDict` has no `plate` and no `uniGasDiffuseWallPatch`.
  - `test_field_dict_keeps_existing_entries`: `fieldPropertiesDict` still holds both `uniGasVolFields` entries byte-identical to the production render, and appends the diagnostics entry last.
  - `test_collisionless_no_plate`: `Model(cfg_twin).density(points)` equals the plume-only term at 5 points.
  - `test_generate_pilot_dry_run`: `generation.generate(study_root, dry_run=True)` plans exactly `Kn100_zD25, Kn0p01_zD25, Kn100_free, Kn0p01_free`.
- [ ] **Step 2:** Run `python -m pytest tests/unit/test_plateugf_diaggen.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** `study.yaml` = plate-unigas's with:
  - `kn_cases` = Kn100, Kn0p01;
  - `standoffs_over_D: [25]`;
  - `free_twins: true`;
  - a `diagnostics:` block that copies into every case's `plate_diagnostics`.

  `hpc_env.sh` sources `../plate-unigas/hpc_env.sh`, then exports `WM_PROJECT_USER_DIR=/home2/torresfa/OpenFOAM/torresfa-v2512-diag` and re-derives `FOAM_USER_APPBIN`, `FOAM_USER_LIBBIN`, `PATH` and `LD_LIBRARY_PATH` with the diag dirs first. It also re-exports `OMPI_MCA_mca_base_env_list` after that.

  The `README.md` covers:
  - how to enable sampling (the entry);
  - choosing `block_interval_s` (≥ 50 blocks per sampling leg, ≥ 20 steps per block; the default is leg/100; history is per step regardless);
  - restarts (new segment dirs; never delete `postProcessing/plateDiagnostics`).
- [ ] **Step 4:** Re-run the new tests, then `python -m pytest tests/unit/test_plateugf_generation.py tests/unit/test_plateugf_dictionaries.py tests/unit/test_plateugf_collisionless.py -q`. Expected: all pass, and existing tests are unchanged.
- [ ] **Step 5:** Commit: `feat(plate-diagnostics): new study, free-plume twins, diagnostics dictionary entry`.

### Task 3: Solver worktree, isolated build and solver test harness

**Files:**
- Create (uniGasFoam worktree): `git -C /scratch/torresfa/OpenFOAM/uniGasFoam worktree add -b feat/plate-diagnostics /scratch/torresfa/OpenFOAM/uniGasFoam-diag ce427b3`
- Create: `cases/plate-diagnostics/runBuild.sh` (shortq, 2 h, 32 cores)
- Create: `cases/plate-diagnostics/runSolverTest.sh` (shortq, 2 h, 12 cores)
- Create: `plumetools/plateugf/diagcheck.py`
- Test: `tests/unit/test_plateugf_diagcheck.py`

**Interfaces:**
- Produces:
  - `runBuild.sh`: sources the study `hpc_env.sh`; refuses if `$FOAM_USER_LIBBIN` does not contain `torresfa-v2512-diag`; builds with `./Allwmake $PBS_NP` in `UNIGAS_DIR=/scratch/torresfa/OpenFOAM/uniGasFoam-diag`; writes `$FOAM_USER_APPBIN/uniGasFoam.commit`; sets `meta.unigas_commit` in the study's `baseCase/case.yaml`.
  - `runSolverTest.sh`: env `TEST=<name>` and `CASES="..."`. For each case under `cases/plate-diagnostics/Tests/<case>` (staged by `generate_cases.py --smoke`, both a plate and a twin), it runs `./Allmesh` if needed, then `./Allrun -np 12 --stop-at-transits ${TRANSITS:-2}`, then `python -m plumetools.plateugf diag-check <case> --test $TEST`. It exits non-zero on the first failure.
  - `diagcheck.check(case_dir: Path, test: str) -> list[tuple[str, bool, str]]`, plus the CLI step `diag-check` in `workflow.py`.

- [ ] **Step 1: Write failing tests** for `diagcheck` on synthetic output (Task 1 helpers):
  - `test_identity_heat_passes`: Σ(dt·Q)/Σdt over sampling rows equals the field heat to 1e-7 → pass.
  - `test_identity_heat_fails_on_mismatch`: a 1e-3 mismatch → fail with both numbers in the message.
  - `test_history_monotonic_t_and_step`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3: Implement `diagcheck`.**
  - `test="history"`: every Task 1 invariant.
  - `test="identity"`: A1. History means over rows with t > `average_start_s` (from `workflow.run_window`) and t ≤ the final write, compared with:
    - `post.read_plate(case)` heat (`(q·A).sum()`, quarter) vs Σ(dt·Q)/Σdt;
    - `F_x` vs `Fx`;
    - `half_plate` vs `FxHalfY×2` and `MHalfY×2`.

    The tolerance is 1e-6 relative.
  - `test="blocks"`: Σ over blocks of `wallYmInc` equals Σ rows `mInc`, and Σ `mInj` equals Σ rows `mInj` (rel 1e-9).
  - `test="restart"`: no duplicated t; step continuous (Δstep = 1); `blocks` passes.

  The extended `generate_cases.py --smoke` stages `Tests/Kn100_zD25` and `Tests/Kn100_free` with the plate-unigas smoke overrides.
- [ ] **Step 4:** Re-run the unit tests (pass). Then create the solver worktree, `msub runBuild.sh` on the *unmodified* `ce427b3`, and check: the job ends `<<< Completed: build`, `ls /home2/torresfa/OpenFOAM/torresfa-v2512-diag/platforms/*/bin/uniGasFoam` exists, and the production `$FOAM_USER_APPBIN/uniGasFoam.commit` is unchanged (`md5sum` before and after).
- [ ] **Step 5:** Commit (rarefiedPlume): `feat(plate-diagnostics): isolated uniGasFoam build and solver test harness`.

### Task 4: Per-event wall, insertion and deletion tallies (C++)

**Files (uniGasFoam-diag):**
- Modify: `src/lagrangian/uniGas/boundaryMeasurements/boundaryMeasurements.{H,C}`, `boundaryMeasurementsI.H`
- Modify: `src/lagrangian/uniGas/boundaries/basic/uniGasPatchBoundary/uniGasPatchBoundary.{H,C}`
- Modify: `src/lagrangian/uniGas/boundaries/basic/uniGasGeneralBoundary/uniGasGeneralBoundary.C` (each `cloud_.addNewParcel` call site)
- Modify: `src/lagrangian/uniGas/boundaries/derived/patchBoundaries/uniGasDeletionPatch/uniGasDeletionPatch.C`

**Interfaces:**
- Produces (in `boundaryMeasurements`, sized like `qBF` as `[typeId][patch][face]`, zeroed in `clean()`):
  - `List<List<scalarField>> incidentMassBF_`, `incidentEnergyBF_`, `reflectedEnergyBF_`;
  - `List<List<List<scalarField>>> incidentCosBF_` (`[typeId][patch][cosBin]` per face: a `scalarField` of size `nFaces*nCosBins`; `nCosBins` is set by `setCosBins(label)`, default 0 = off);
  - `scalarField insertedMassPatch_`, `deletedMassPatch_` (size nPatches).

  Accessors share these names without the trailing underscore, plus `nCosBins()`.
- In `uniGasPatchBoundary`:
  - `measurePropertiesBeforeControl` stores `preMass_ = nParticle·m`, `preU_ = U` and `preIE_` (existing);
  - `measurePropertiesAfterControl` adds `nParticle·m` to `incidentMassBF`, `nParticle·preIE_` to `incidentEnergyBF`, `nParticle·postIE` to `reflectedEnergyBF`, and, if `nCosBins() > 0`, `nParticle·m` to bin `min(int(cosθ·nCos), nCos−1)` with `cosθ = max(0, −preU_·n̂/|preU_|)`;
  - `nParticle = cloud_.nParticle()*CWF*RWF`, as in the existing `deltaQ`.
- At every `addNewParcel` in `uniGasGeneralBoundary.C`: `bm.insertedMassPatch()[patchId_] += cloud_.nParticle()*CWF*RWF*cloud_.constProps(typeId).mass();`.
- In `uniGasDeletionPatch::controlParticle`, before `keepParticle=false`: the same, into `deletedMassPatch()[patchId_]`, using `p.typeId()` and the parcel's cell weights.

- [ ] **Step 1:** Extend `diagcheck` with `test="wall-identity-raw"`. It is used after Task 5 (A1 at step level: `Q·dt == Ein − Eout` per row, rel 1e-9 where |Q| > 0). Write the unit test `test_row_energy_identity` and run it. Expected: FAIL.
- [ ] **Step 2:** Implement the C++ changes above. Existing `rhoNBF`/`qBF`/`fDBF` lines are untouched (`git diff` shows only additions in those functions).
- [ ] **Step 3:** Implement `wall-identity-raw` in `diagcheck`; the unit tests pass.
- [ ] **Step 4:** `msub runBuild.sh`. Expected: the build succeeds with no new warnings in the `log.Allwmake` diff vs Task 3.
- [ ] **Step 5:** Commit in uniGasFoam-diag: `feat: passive per-event wall, insertion and deletion tallies`; in rarefiedPlume: `feat(plateugf): diag-check wall-identity-raw`.

### Task 5: `uniGasPlateDiagnostics` model, history rows (C++)

**Files (uniGasFoam-diag):**
- Create: `src/lagrangian/uniGas/macroscopicProperties/derived/plateDiagnostics/uniGasPlateDiagnostics/uniGasPlateDiagnostics.{H,C}`
- Modify: `src/lagrangian/uniGas/Make/files`

**Interfaces:**
- `TypeName("uniGasPlateDiagnostics")`, `addToRunTimeSelectionTable(uniGasField, uniGasPlateDiagnostics, dictionary)`, the constructor signature as for `uniGasForceSurface`.
- Dictionary keys, exactly as `diagdict.render_entry` writes them:
  - `typeIds`, `wallPatch` (optional), `backflowPatch`, `origin`;
  - `sphereRadii`, `nThetaBins`, `thetaMaxDeg`;
  - `planes` (list of dicts `x halfY halfZ`);
  - `bandsY`, `bandsZ` (min max n), `nCosBins`;
  - `blockInterval`, `flushRows`, `surfaceClearanceFraction`.
- `calculateField()` per step:
  1. Builds the row from the step's `boundaryMeasurements` over `wallPatch` faces: `Q = Σ qBF·A`, `F = Σ fDBF·A`, the upstream subset, the half-plate sums, `mInc`, `Ein`, `Eout`, `mInj = Σ insertedMassPatch`, `mBackflow = deletedMassPatch[backflowPatch]`.
  2. One `reduce(FixedList<scalar, N>, sumOp)` for the summed columns, plus `nParcels` via `returnReduce(cloud_.size(), sumOp<label>())`.
  3. The master appends the row to `DynamicList<FixedList<scalar,22>> buffer_`.
  4. The master flushes when `buffer_.size() >= flushRows` or `mesh_.time().writeTime()` (append mode, `std::ofstream`, then `flush()`).
- `writeField()`: flushes at write time; the destructor flushes.
- At construction, `nCosBins` is passed to `cloud_.boundaryFluxMeasurements().setCosBins(n)`. The step counter `step_` starts at 0 here; Task 7 restores it.

- [ ] **Step 1:** Stage the smoke tests (`python cases/plate-diagnostics/generate_cases.py --smoke`). Confirm with `grep uniGasPlateDiagnostics Tests/*/system/fieldPropertiesDict` (2 hits).
- [ ] **Step 2:** Implement the model. Bands, blocks, crossings and checkpoint are left for Tasks 6–7, but their dictionary keys are read now. Then `msub runBuild.sh`.
- [ ] **Step 3:** `msub -v TEST=history,CASES="Kn100_zD25 Kn100_free" runSolverTest.sh`, then (after it ends) run `diag-check` with `identity` and `wall-identity-raw` on `Tests/Kn100_zD25`. Expected: every check prints `PASS`. The twin's wall columns are all 0 and its `mInj > 0`.
- [ ] **Step 4:** Record in `cases/plate-diagnostics/README.md` the per-step overhead: the smoke `ExecutionTime` with vs without the entry (a second run with the entry removed). The overhead must be < 5 % on the smoke run.
- [ ] **Step 5:** Commit in uniGasFoam-diag: `feat: uniGasPlateDiagnostics per-step history`; in rarefiedPlume: the README update.

### Task 6: Spanwise bands, cos histograms, block sums, virtual-surface crossings (C++)

**Files (uniGasFoam-diag):** modify `uniGasPlateDiagnostics.{H,C}`.

**Interfaces:**
- Block index `k = floor(t_end / blockInterval + 1e-9)`. When the step's `k` exceeds `currentBlock_`, the master writes the reduced current block to `blocks.dat` (`tStart = currentBlock_·τ`, `tEnd = (currentBlock_+1)·τ`, `sumDt`, non-zero entries only), zeroes it, and sets `currentBlock_ = k`. The local accumulators are reduced (`sumOp` over one `scalarField`) only at block close.
- **Wall bands:** per face, band index `floor((|c_y| − min)/(max − min)·n)`, clipped to [0, n−1]. Faces outside [min, max] are skipped (counted in no band).
- **Crossings,** for each parcel with `x1 = p.position() − origin` and `x0 = x1 − p.U()·dt`:
  - per sphere: if `|x0| < R ≤ |x1|` → `sphereOut`; if `|x1| < R ≤ |x0|` → `sphereIn`; the crossing point is from the segment root in [0, 1]; θ = acos(x_c/R) in degrees; bin `floor(θ/θmax·nθ)`; skipped if θ ≥ θmax;
  - per plane: if `x0.x() < X ≤ x1.x()` → `Fwd`; the reverse → `Bwd`; the crossing point is (|y_c|, |z_c|), binned in bandsY/bandsZ; the `planeRect*` total applies if |y_c| ≤ halfY and |z_c| ≤ halfZ;
  - the mass is `cloud_.nParticle()·CWF·RWF·m`.
- **Guard,** per step: `vmax = returnReduce(max |U|, maxOp)`. If `vmax·dt > surfaceClearanceFraction · clearance_`, then `nGuardViolations += 1`. `clearance_` is computed once: the min over spheres and planes of the distance to the non-symmetry, non-nozzle boundary, i.e. the min over spheres of (x_max − R, y_max − R, z_max − R) using `mesh_.bounds()`, and for planes (x_max − X) and the distance to the wall patch bounding box (if any).
- **Fit check at construction:** `FatalErrorInFunction` if R ≥ min(x_max, y_max, z_max) of `mesh_.bounds()` or X ≥ x_max. The message names R or X and the bound.

- [ ] **Step 1:** Implement, then `msub runBuild.sh`.
- [ ] **Step 2:** `msub -v TEST=blocks,CASES="Kn100_zD25 Kn100_free" runSolverTest.sh`. Expected: `blocks` PASS for both. `Tests/Kn100_free/.../blocks.dat` holds `sphereOut`, `planeFwdY` and `planeRectFwd` rows; the plate test case holds `wallYCos`.
- [ ] **Step 3: Fit-check test.** Edit a copy of `Tests/Kn100_free` (`Tests/Kn100_free_badR`) to set `sphereRadii (1 2 10)` and run it in the same job pattern. Expected: the run fails, and `log.uniGasFoam` contains `sphere radius 10` and the bound.
- [ ] **Step 4:** Commit in uniGasFoam-diag: `feat: band, block and virtual-surface tallies with guard and fit check`.

### Task 7: Checkpoint, restart and rebalancing (C++)

**Files (uniGasFoam-diag):** modify `uniGasPlateDiagnostics.{H,C}`.

**Interfaces:**
- At `writeTime()`, the master writes `IOdictionary` `<t>/uniform/plateDiagnostics` with `step` (label), `currentBlock` (label), `blockSumDt` (scalar), `blockValues` (scalarField, already reduced) and `version 1`. Other ranks write nothing. This follows the `writeOut()` pattern of `uniGasForceSurface`.
- At construction, **only `Pstream::master()`** reads it with `READ_IF_PRESENT`; the others start at zero. A comment states why: `decomposePar` copies `uniform/` to every rank.
- The segment directory naming is as in the File formats section.

- [ ] **Step 1:** Implement, then `msub runBuild.sh`.
- [ ] **Step 2: Restart job** `runSolverTest.sh` with `TEST=restart`, `CASES=Kn100_zD25`:
  1. Run to 1 transit.
  2. Run on to 2 transits (a resume from the last write).
  3. Run `reconstructPar -latestTime` + `decomposePar -force -latestTime` (a forced re-split), then continue to 3 transits.
  4. Run `diag-check restart` and `diag-check identity`.

  Expected: all PASS. `history.dat` exists in 3 segment dirs. No t is duplicated after dedup.
- [ ] **Step 3:** Commit in uniGasFoam-diag: `feat: master-only checkpoint of plateDiagnostics totals`; tag the commit `plate-diagnostics-v1`.

### Task 8: Cai analytical extensions

**Files:**
- Modify: `plumetools/plateugf/caiplate.py`
- Test: `tests/unit/test_plateugf_caiplate.py` (add tests)

**Interfaces:**
- Consumes: the existing `_disk`, `_radial_table`, `moments`.
- Produces:
  - `flux_vector(points, *, radius_m, number_density, speed, temperature_K, mass_kg, n_radial=…, n_azimuthal=…) -> np.ndarray (n,3)`: the number-flux vector.
  - `sphere_mass_flux(R_m, theta_deg: np.ndarray, **exit) -> np.ndarray`: the outward radial mass flux at (R, θ) [kg m⁻² s⁻¹], azimuthally symmetric.
  - `plate_arrivals(points, **exit, wall_temperature_K) -> dict(mass_flux, incident_energy_flux, reflected_energy_flux)` per point (x = H face). Reflected = incident number flux × 2kT_w (diffuse full accommodation).
  - `injected_mass_rate(**exit) -> float`: the analytic one-sided Maxwellian flux through the exit disk, `n A (c_m/(2√π)) [e^{−s²} + √π s(1+erf s)] m`.

- [ ] **Step 1: Write failing tests:**
  - `test_flux_vector_x_matches_moments`: component x equals `moments()["flux"]` (rel 1e-10).
  - `test_far_field_mass_conservation`: ∫ sphere_mass_flux · 2πR² sinθ dθ over [0, π/2] at R = 20 m equals `injected_mass_rate` within 0.5 %. (The nozzle sits on the domain face, so the backward hemisphere carries nothing collisionless; the residual is discretisation.)
  - `test_plate_heat_matches_plate_loads`: (incident − reflected) energy flux equals `plate_loads(...)["heat_flux"]` (rel 1e-8) at 10 plate points.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement on the existing disk quadrature, with the same Maxwellian moments already tabulated by `_radial_table`; add the transverse components by the same angular integration.
- [ ] **Step 4:** Run the tests: pass. The existing caiplate tests are unchanged.
- [ ] **Step 5:** Commit: `feat(caiplate): flux vector, sphere flux, plate arrivals, injected mass rate`.

### Task 9: Statistics: binning, settling, batch means, flags

**Files:**
- Create: `plumetools/plateugf/diagstats.py`
- Test: `tests/unit/test_plateugf_diagstats.py`

**Interfaces:**
- `time_bin(t, dt, y, width) -> pd.DataFrame[t_start, t_end, sum_dt, mean]`: Δt-weighted; a step goes to the bin of its end time.
- `mser5(bin_means: np.ndarray) -> int`: the truncation index (MSER on batches of 5; minimum over the first half).
- `batch_means(t, dt, y, t0, n_batches) -> dict(mean, sem, n, batch_len)`.
- `steady(t, dt, y, *, t_min_settle=None, base_batches=20) -> dict`, with:
  - `settle_t`, `mean`, `sem` (from `base_batches`);
  - `sensitivity`: max |sem_k/sem_1 − 1| over batch lengths ×1, ×2, ×4;
  - `flags: list[str]` ⊆ {`no_settle`, `few_batches`, `batch_sensitivity`}.
  - The thresholds are module constants `MIN_BATCHES = 10` and `MAX_SENSITIVITY = 0.25`.

- [ ] **Step 1: Write failing tests:**
  - `test_time_bin_variable_dt`: two steps of dt 1 and 3 with y 1 and 5 → a mean of 4.
  - `test_mser5_finds_transient`: an exponential start (τ = 50 steps) plus noise → settle within the first 300 of 2000.
  - `test_batch_sem_white_noise`: σ = 1, 10⁵ samples → sem ≈ σ/√N within 20 %.
  - `test_short_series_flags_insufficient`: 30 samples → `few_batches` in `flags`, `sem` is NaN, nothing raises.
  - `test_never_settles_flags`: a linear ramp → `no_settle`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests: pass.
- [ ] **Step 5:** Commit: `feat(plateugf): diagnostics statistics (binning, MSER-5, batch means, flags)`.

### Task 10: Metrics: angular, capture, heat budget, spanwise, loads reproduction

**Files:**
- Create: `plumetools/plateugf/diagnostics.py`
- Test: `tests/unit/test_plateugf_diagnostics.py`

**Interfaces:**
- Consumes: Task 1 (`read_history`, `read_blocks`, `symmetry_multiplicity`), Task 8 (Cai), Task 9 (`steady`), and `post.read_plate`, `post.compare`, `family.half_plate`, `workflow.run_window`.
- Produces, each returning a DataFrame plus a dict of scalars, everything at full-plume or full-plate scale:
  - `angular(case_dir, *, t0) -> (df[R_m, theta_lo, theta_hi, dmdOmega_out, dmdOmega_in, dmdOmega_cai, source], dict[R → {mdot_out, mdot_net, theta50, theta90, theta50_cai, theta90_cai}])`. `dmdOmega = mult · m_bin / (Σdt · ΔΩ_full)`, with `ΔΩ_full = 2π(cosθ_lo − cosθ_hi)`. θ50 and θ90 are found by linear interpolation of the cumulative outward flow.
  - `capture(free_dir, plate_dir, *, t0_free, t0_plate) -> dict`: `{mdot_inj_{free,plate,cai}, f_cai, f_free_fwd, f_free_net, f_plate_inc, plate_over_free, plate_over_cai}`. Each f is normalised by that run's own measured `mInj` rate (Cai by `injected_mass_rate`). Every value carries a `_sem` sibling, from block-level batch means.
  - `heat_budget(plate_dir, *, t0) -> dict`: `{mdot_inc, e_net, Q, mdot_inc_cai, e_net_cai, Q_cai, ln_ratio_mdot, ln_ratio_e, ln_ratio_Q}` with `ln_ratio_Q == ln_ratio_mdot + ln_ratio_e` exactly.
  - `spanwise(plate_dir, *, time=None) -> (df[axis, s_m, cumfrac_sim, cumfrac_cai], dict[axis → {F_half, M_half, arm, arm_cai, F_half_sem, M_half_sem}])`, from `post.read_plate` face pressures and `half_plate` conventions; the σ comes from block tallies of `wallYFx` and `wallZFx`.
  - `shear(plate_dir) -> dict`: `{shear_abs_field (post.compare ∫|τ|dA), band_tangential_abs (Σ_bands |⟨F_t⟩|), shear_abs_step_mean (history ShearAbsUp, startup only)}` plus the per-band mean cos θ_inc.
  - `reproduce_existing(case_dir) -> dict`: A0. It recomputes through these code paths and compares with the stored `results/cai_comparison.yaml` and `plate_summary.yaml`; `{ok: bool, items: {name: (stored, recomputed, rel)}}` with tolerance 1e-9.
  - `loads_history(case_dir) -> dict`: for `Fx`, `ShearAbsUp`, `Q`, `MHalfY` (×mult as applicable): `steady(...)` results plus `settle_t`.
  - `compare(free_dir, plate_dir, out_dir) -> Path` (`summary.json`): every metric above, `flags`, `settle_t` per load, the `guard_violations` total and `acceptance` {A0, A1, A4, A5} booleans with numbers. It also writes the CSVs `angular.csv`, `capture.csv`, `heat_budget.csv`, `spanwise.csv`, `history_binned.csv`.

- [ ] **Step 1: Write failing tests** on synthetic cases built by a fixture that writes a `case.yaml`, history/blocks files and a minimal plate patch:
  - `test_solid_angle_applied_once`: uniform 1 kg in each of 90 θ-bins, Σdt = 1, mult 4 → `dmdOmega` ∝ 1/ΔΩ, and Σ dmdOmega·ΔΩ = 360 kg/s.
  - `test_theta50_isotropic`: an isotropic flux over the hemisphere → θ50 = 60°.
  - `test_heat_budget_log_additive`.
  - `test_capture_normalised_by_own_injection`.
  - `test_spanwise_matches_half_plate`: the final cumulative point equals `half_plate` F_half, and `arm` = M/F.
  - `test_reproduce_existing_on_production_case`: read-only on `cases/plate-unigas/Cases/Kn100_zD25`; skipped if absent; `ok` is True.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests: pass.
- [ ] **Step 5:** Commit: `feat(plateugf): matched Cai/free/plate diagnostics metrics and summary.json`.

### Task 11: Figures, one-command compare, msub wrapper

**Files:**
- Create: `plumetools/plateugf/diagplots.py`
- Modify: `plumetools/plateugf/workflow.py` (subcommand `diagnostics compare FREE PLATE [--out DIR]`, default out `cases/plate-diagnostics/results/diagnostics/<Kn>/`)
- Create: `cases/plate-diagnostics/runCompare.sh` (normalq, 4 h, 4 cores; env `PAIRS="Kn100 Kn0p01"`)
- Test: `tests/unit/test_plateugf_diagplots.py`

**Interfaces:**
- `diagplots.angular_vs_radius(df, out) -> Path`: one panel per R, dṁ/dΩ vs θ for the free twin (out), the plate run (out and in, dashed) and Cai (black), with θ50 and θ90 ticks. A lower strip shows the free/Cai ratio.
- `diagplots.spanwise_cumulative(df, scal, out) -> Path`: cumulative F_n fraction vs s/(L/2) for y and z, sim vs Cai, with the arm M_half/F_half marked.
- `diagplots.plate_budget(capture, heat, out) -> Path`: left, bars of arrival fraction (Cai, free x = H, plate incident); right, the log-ratio decomposition ln Q = ln ṁ + ln e, with error bars from `_sem`.
- `runCompare.sh` runs `python -m plumetools.plateugf diagnostics compare Cases/<Kn>_free Cases/<Kn>_zD25` per pair and prints the `summary.json` path and its `flags`.
- The figures follow the repository's existing matplotlib style (`familyplots.py`), consulting the dataviz skill for colours. They are written as PNG and PDF.

- [ ] **Step 1: Write failing tests:**
  - `test_three_figures_written`: on the Task 10 fixtures, `compare` writes `angular-vs-radius.png`, `spanwise-cumulative.png`, `plate-budget.png` and `summary.json`.
  - `test_compare_missing_diagnostics_exits_2`: the CLI on a case without `postProcessing/plateDiagnostics` exits 2, and stderr names the case.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Add `README.md` sections "Running a matched comparison" and "Output".
- [ ] **Step 4:** Run the tests: pass. Then run the full suite in an msub job: `msub -v CMD="python -m pytest tests/unit -q"` via a one-off `cases/plate-diagnostics/runPytest.sh` (shortq, 1 h). Expected: no new failures against the six known pre-existing ones (memory: listed in the rebalancing ledger).
- [ ] **Step 5:** Commit: `feat(plateugf): diagnostics figures, compare command, runCompare.sh`.

### Task 12: Pilot runs and acceptance report

**Files:**
- Create: `cases/plate-diagnostics/runPilot.sh` (a login-node submitter; it only calls `msub`)
- Create: `cases/plate-diagnostics/Cases/{Kn100_zD25,Kn0p01_zD25,Kn100_free,Kn0p01_free}` (`python generate_cases.py`)
- Create: `cases/plate-diagnostics/results/pilot-acceptance.md`

**Interfaces:**
- `runPilot.sh` submits 4 jobs, using each case's `runMesh.sh` + `runCase.sh` merged as `runMeshRun.sh` (normalq 24 h, 192 cores) generated per case:
  1. `Kn100_zD25` then `Kn100_free`, in one job;
  2. `Kn0p01_zD25`;
  3. `Kn0p01_free`;
  4. `runCompare.sh` with `-l depend=afterok:<1>:<2>:<3>`.

  Before submitting it checks `showq -u torresfa` for room for 4.

- [ ] **Step 1:** Verify that the build commit is the `plate-diagnostics-v1` tag (`cat $FOAM_USER_APPBIN/uniGasFoam.commit` in the diag env) and that every pilot `case.yaml` `meta.unigas_commit` matches.
- [ ] **Step 2:** Run A0 on the production cases first (`python -m plumetools.plateugf diagnostics reproduce cases/plate-unigas/Cases/Kn100_zD25` and `Kn0p01_zD25`; read-only, < 1 min). Expected: `ok: true` for both. Stop and report if not.
- [ ] **Step 3:** Run `bash runPilot.sh` and record the job ids in `pilot-acceptance.md`.
- [ ] **Step 4:** After completion, run `diag-check identity` and `diag-check blocks` on all four cases. Fill `pilot-acceptance.md` with:
  - A0;
  - A1 numbers;
  - A2: the new-run plate loads (from `post.compare`) vs production `cai_comparison.yaml`, |Δ| ≤ 2σ with σ from `loads_history`;
  - A3 (from Task 7);
  - A4: Kn100 free-twin θ50/θ90, capture vs Cai within 2σ;
  - A5: mass closure;
  - per-load settle times;
  - flags;
  - guard violations;
  - wall-clock and overhead.

  Any failed item is reported as failed, with its numbers.
- [ ] **Step 5:** Commit: `docs(plate-diagnostics): pilot acceptance report`.
