# Sphere flow fields and first-hit counting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show where the sampling spheres sit and what the gas does on them (density slices with overlays, field profiles against θ, maps on the 4 m sphere), and count each molecule's plate arrival once, alongside the existing impact-counted totals.

**Architecture:** A per-particle plate-hit counter in the diagnostics solver build splits every plate tally into first and repeat hits (history v2 + a hit-number histogram in blocks). Python reads v1 and v2, adds first-hit metrics and four figures, and samples the time-averaged cell fields at sphere points (nearest cell centre) beside Cai's analytical moments. The two plate pilot cases are rerun on the new build.

**Tech Stack:** OpenFOAM v2512 + uniGasFoam-diag (C++), Python 3 (numpy, scipy, pandas, matplotlib), pytest, Moab `msub` on VEGA.

**Spec:** `docs/superpowers/specs/2026-12-04-sphere-fields-and-first-hits-design.md` (extends `2026-12-04-plate-diagnostics-design.md`; previous plan `docs/superpowers/plans/2026-12-04-plate-diagnostics.md`).

## Global Constraints

- Never modify `cases/cai2012-unigas/**` or `cases/plate-unigas/**`; never touch the main checkout `/scratch/torresfa/OpenFOAM/rarefiedPlume` (owner's uncommitted work). Work only in the worktree `.claude/worktrees/plate-diagnostics`, branch `feat/plate-diagnostics`.
- Never change the numerical method, boundary conditions, `nEquivalentParticles`, legs, `writeInterval` or the existing `uniGasVolFields` entries. New solver code draws no random numbers and changes no particle state except the new counter.
- Solver work only in `/scratch/torresfa/OpenFOAM/uniGasFoam-diag` (branch `feat/plate-diagnostics`). Builds only in an msub job with `WM_PROJECT_USER_DIR=/home2/torresfa/OpenFOAM/torresfa-v2512-diag`; check the production md5 file (`.superpowers/sdd/2026-12-04-plate-diagnostics/production-md5.txt`) before and after (must stay OK). Never rebuild while a job using the diag install runs (memory: SIGBUS on NFS).
- `msub` only, never `qsub`; nothing over ~1 min on the login node (focused pytest files are fine); at most 4 queued jobs; `msub -v` lists use "+", not commas.
- Quarter domain: symmetry multiplicity (4) and half-plate factors are applied only in `plumetools/plateugf/diagio.py`, as now.
- The sampling-window averages are the `*_Ar` fields (`load_settings(case).fields.mean_field`); `*_ArWindow` are per-write-interval averages and are not used.
- Colours: free `#0072B2`, plate `#D55E00`, Cai black. Figures PNG + PDF via `diagplots._save`.
- Sphere radii (1, 2, 4) m = 5, 10, 20 Dₑ (Dₑ = 0.2 m); plate face at x = 5 m, plate 34.14 × 11.88 m, thickness 0.25 m.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## File formats (contract between C++ and Python)

History v2 = v1 with six step-total columns appended and header `# plateDiagnostics history v2`:

```
... nParcels nGuardViolations mIncFirst EinFirst EoutFirst FxFirst mIncUpFirst QUpFirst
kinds  ... total total total rate total rate
units  ... kg J J N kg W
```

"First" = impacts whose pre-impact `wallHits` is 0. Repeat = total − first (Python). A free twin writes 0.

Blocks v2 (`# plateDiagnostics blocks v2`, header adds `# hits 8`): new tally `wallHits`, i = hit number − 1 (0 … 7, where 7 means ≥ 8), j = 0, value = incident mass [kg]. Σ over i of `wallHits` = Σ of `wallYmInc` over bands (same events).

## Review Focus

1. **Counter lost on restart or re-split** (lagrangian `wallHits` field not written/read, or dropped by reconstruct/decompose): first hits jump up after each segment. Pinned by Task 3's restart smoke: no step in `mIncFirst/mInc` beyond 5σ of its neighbours at segment boundaries, and the restored field has non-zero entries.
2. **Clones made by cell weighting get a fresh counter**: first hits over-counted, first-hit fraction > 1. Pinned by Task 4 metric check `first_fraction <= 1 + 3σ` (flag `first_hits_exceed_injected`) and Task 7's acceptance on Kn0p01.
3. **v1 pilot outputs** must still read: `first_hits` is `null`, flag `no_first_hits`, nothing crashes. Pinned by Task 4 test on a v1 fixture.
4. **Sphere points outside the mesh or inside the plate** sampled from a far cell: Task 5 marks points whose nearest centre is farther than one local cell size (cbrt V) as NaN; test with a point outside a toy mesh.
5. **Free twin case.yaml without a usable plate**: sphere sampling and the geometry figure use Cai's `analytical.moments` and draw no plate for the free twin; Task 6 test runs `compare` on fixtures for both kinds.

---

### Task 1: Reader for history v2 and blocks v2

**Files:**
- Modify: `plumetools/plateugf/diagio.py`
- Test: `tests/unit/test_plateugf_diagio.py`

**Interfaces:**
- Produces: `diagio.HISTORY_COLUMNS_V2: list[str]` (v1 + `FIRST_COLUMNS`), `diagio.FIRST_COLUMNS = ["mIncFirst","EinFirst","EoutFirst","FxFirst","mIncUpFirst","QUpFirst"]`; `read_history` accepts v1 and v2, returns the v2 columns with NaN for a v1 file plus `attrs["version"]` (1 or 2); `BlockGeometry.n_hits: int` (0 for v1).

- [ ] **Step 1: Write failing tests** `test_history_v2_columns`, `test_v1_history_has_nan_first_columns` (a v1 file reads; first columns all NaN; `attrs["version"] == 1`), `test_blocks_v2_hits_header` (`geometry.n_hits == 8`, rows with tally `wallHits` kept). Extend the fixture writer `_history_text(rows, version)` to write the v2 header and columns.
- [ ] **Step 2: Run** `msub -v CMD="python -m pytest tests/unit/test_plateugf_diagio.py -q -p no:cacheprovider" runPytest.sh` (from `cases/plate-diagnostics`). Expected: the three new tests FAIL, the rest pass.
- [ ] **Step 3: Implement** version-aware header parsing in `read_history` / `_geometry`; mixing v1 and v2 segments in one case raises `ValueError` naming both.
- [ ] **Step 4: Run** the same job. Expected: all pass.
- [ ] **Step 5: Commit** `feat(plateugf): read plateDiagnostics history/blocks v2`.

### Task 2: Per-particle plate-hit counter (C++)

**Files (all under `src/lagrangian/uniGas/` in uniGasFoam-diag):**
- Modify: `parcels/uniGasParcel.H`, `parcels/uniGasParcelI.H`, `parcels/uniGasParcelIO.C`, `parcels/uniGasParcel.C`
- Modify: `clouds/uniGasCloud.H`, `clouds/uniGasCloud.C`
- Test: `cases/plate-diagnostics/runSolverTest.sh` new check `wallhits-field` (rarefiedPlume worktree)

**Interfaces:**
- Produces: `label uniGasParcel::wallHits() const` and `label& wallHits()`; constructors and `uniGasCloud::addNewParcel(..., const labelList& vibLevel, const label wallHits = 0)` (defaulted trailing argument, so insertion/initial fill/reaction callers stay unchanged); lagrangian field `wallHits` written with the cloud (read-if-present, default 0); included in the parcel stream (`sizeofFields`, `operator<<`, stream constructor).
- Behaviour: `uniGasParcel::hitWallPatch` increments `wallHits_` **after** `controlParticle(*this, td)` returns (so measurements inside see the pre-impact count). The six weighting clone sites in `uniGasCloud.C` (≈ lines 1386–1568) pass `p->wallHits()`.

- [ ] **Step 1: Write the failing check** in `runSolverTest.sh`: mode check `wallhits-field` reads `<latestTime>/lagrangian/*/wallHits` across processors with `plumetools.foamio.volfield.read_internal_field` (a `labelField`) and requires: file present in every processor; for a plate case max ≥ 1; for a `_free` case all 0. Prints `PASS/FAIL  wallhits_field ...`.
- [ ] **Step 2: Run** on the current build (Kn100_zD25 smoke, 0.5 transit, `msub -v CASE=Kn100_zD25,TEST=wallhits-field runSolverTest.sh` with "+" if several). Expected: FAIL "no wallHits field".
- [ ] **Step 3: Implement** the member, accessors, IO (`IOField<label> wallHits(c.newIOobject("wallHits", IOobject::READ_IF_PRESENT))`, default 0 when absent or size mismatched → FatalError only on size mismatch with the file present), stream size and the increment; pass it at the clone sites.
- [ ] **Step 4: Build** in an msub job (`runBuild.sh` as in the previous plan, diag install, md5 OK before/after); rerun Step 2 on Kn100_zD25 and Kn100_free. Expected: PASS both; the existing `history`, `blocks`, `identity`, `wall-identity-raw` checks still PASS.
- [ ] **Step 5: Commit** (uniGasFoam-diag) `feat: per-parcel wallHits counter, persisted and cloned`; (rarefiedPlume) `test(plate-diagnostics): wallhits-field solver check`.

### Task 3: First/repeat split tallies, history v2, hit histogram (C++)

**Files:**
- Modify: `boundaryMeasurements/boundaryMeasurements.{H,C}` (per-face `incidentMassFirstBF`, `incidentEnergyFirstBF`, `reflectedEnergyFirstBF`, `fDFirstBF`; per-patch `incidentHitsBF` of size faces × `nHitBins` = 8, like `incidentCosBF`)
- Modify: `boundaries/basic/uniGasPatchBoundary/uniGasPatchBoundary.C` (tally beside the existing incident tallies at ≈ line 307, using `p.wallHits() == 0` and bin `min(p.wallHits(), 7)`)
- Modify: `macroscopicProperties/derived/plateDiagnostics/uniGasPlateDiagnostics/uniGasPlateDiagnostics.{H,C}` (history v2 columns, blocks v2 `wallHits` tally and `# hits 8`)
- Test: `plumetools/plateugf/diagcheck.py` new test `first-hits`; `tests/unit/test_plateugf_diagcheck.py`

**Interfaces:**
- Consumes: Task 1 reader, Task 2 `wallHits()`.
- Produces: `diagcheck` test name `first-hits` with results `first_le_total` (every row: 0 ≤ mIncFirst ≤ mInc·(1+1e-12), same for mIncUpFirst ≤ mIncUp), `first_energy_identity` (per row |QUpFirst·dt| ≤ |EinFirst−EoutFirst| bound as for v1's `row_energy_identity`, relative 1e-12), `hits_hist_sum` (Σ `wallHits` blocks = Σ `wallYmInc` blocks, rel ≤ 1e-9), `segment_continuity` (at each segment start the ratio mIncFirst/mInc over the 50 rows after differs from the 50 rows before by < 5 combined SEM).

- [ ] **Step 1: Write failing unit tests** for `diagcheck.first_hit_checks(h, blocks)` on fixtures: a consistent v2 case passes all four; a row with mIncFirst > mInc fails `first_le_total`; a histogram off by 1 % fails `hits_hist_sum`; a jump of the first fraction at a segment boundary fails `segment_continuity`.
- [ ] **Step 2: Run** via `runPytest.sh`. Expected: FAIL (function missing).
- [ ] **Step 3: Implement** `first_hit_checks` and register `first-hits` in `TESTS` (v1 history → single result `first_hits` False "history v1: no first-hit columns").
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Implement the C++ tallies**, build (msub, md5 OK), run the smoke on Kn100_zD25 (0.5 transit) with checks `history+blocks+identity+wall-identity-raw+first-hits` and on Kn100_free with `history+blocks+wall-identity-raw`. Expected: all PASS; on the free twin all first columns are 0.
- [ ] **Step 6: Restart smoke** `msub -v CASE=Kn100_zD25,MODE=restart runSolverTest.sh` (12 → 8 ranks re-split, as job 87277) with `first-hits` and `wallhits-field` added to its checks. Expected: all PASS, 3 segments, `segment_continuity` PASS.
- [ ] **Step 7: Overhead** `MODE=overhead` on Kn100_free and on Kn100_zD25 (whole node, ppn=192, alternating, 5 runs). Expected: report the numbers beside +7.1 %; a ruling if the plate case exceeds +10 %.
- [ ] **Step 8: Commit** (uniGasFoam-diag) `feat: first-hit split tallies, history/blocks v2`; tag `plate-diagnostics-v2`; (rarefiedPlume) `feat(plateugf): first-hit checks`; update `baseCase`/pinned commit as the previous plan's Task 3 did.

### Task 4: First-hit metrics and plate-budget figure

**Files:**
- Modify: `plumetools/plateugf/diagnostics.py` (new `first_hits(plate_dir, t0) -> dict`, called from `compare`), `plumetools/plateugf/diagplots.py` (`plate_budget(capture, heat, first, out)`)
- Test: `tests/unit/test_plateugf_diagnostics.py`, `tests/unit/test_plateugf_diagplots.py`

**Interfaces:**
- Produces `summary.json["first_hits"]`:
  `{"f_first": ṁ_first/ṁ_inj, "f_first_sem", "hits_per_molecule": ṁ_inc/ṁ_first, "hits_per_molecule_sem", "e_first": (Ein−Eout)_first/m_first [J/kg] (upstream face: QUp/mIncUp analogues), "e_repeat", "e_cai", "ln_ratio_mdot_first", "ln_ratio_e_first", "hit_number_fraction": [8 values, Σ = 1]}` or `null` with flag `no_first_hits` (v1 or free twin). Flag `first_hits_exceed_injected` when `f_first > 1 + 3·f_first_sem`. SEMs from `diagstats.batch_means` over the same window as `heat_budget`.
- Figure `plate-budget`: left panel adds bar "plate, first hits" after "plate, incident"; new third panel "energy per kg": Cai, first hits, repeat hits (kJ/kg); without first hits the figure is as now.

- [ ] **Step 1: Write failing tests:** `test_first_hits_metrics` (synthetic v2 history: f_first, hits_per_molecule, e_first/e_repeat to 1e-12), `test_first_hits_null_for_v1` (null + flag), `test_first_hits_exceed_flag`, `test_plate_budget_with_first_hits` (three axes, bar labels include "first hits").
- [ ] **Step 2: Run** via `runPytest.sh`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the two test files. Expected: PASS.
- [ ] **Step 5: Commit** `feat(plateugf): first-hit metrics and budget panel`.

### Task 5: Sphere sampling of the averaged fields

**Files:**
- Create: `plumetools/plateugf/spherefields.py`
- Test: `tests/unit/test_plateugf_spherefields.py`

**Interfaces:**
- Consumes: `viz.read`-style inputs: `C`, `V`, `rhoN_<mean>`, `UMean_<mean>`, `translationalT_<mean>`, `Ma_<mean>`, `KnGLL` at the final time; `plumetools.cai2012.analytical.moments(x, y, z, nozzle_radius_m, speed_ratio)`.
- Produces:
  - `arc_points(radius: float, theta_deg: np.ndarray, plane: str) -> np.ndarray` (plane `"y"`: points in z = 0, i.e. (R cos θ, R sin θ, 0); `"z"`: (R cos θ, 0, R sin θ)).
  - `map_points(radius, theta_deg, phi_deg) -> np.ndarray` (φ from +y toward +z).
  - `sample(centres, volumes, fields: dict[str, np.ndarray], points) -> dict[str, np.ndarray]` — nearest cell centre (`scipy.spatial.cKDTree`); NaN where the distance exceeds `cbrt(V)` of that cell.
  - `cai_at(points, cfg) -> dict` with `n` [m⁻³], `U_r` [m/s], `T` [K], `Ma`.
  - `sphere_profiles(case_dir, radii, theta_deg) -> pd.DataFrame` columns `radius plane theta n U_r T Ma Kn n_cai U_r_cai T_cai Ma_cai`; `sphere_map(case_dir, radius, theta_deg, phi_deg) -> dict[str, np.ndarray]` (2-D arrays).
- θ grid: the angular tally's bin centres (`(i + 0.5)·thetaMax/nTheta`); φ grid 0–90° in 2° steps.
- Mach: simulated `Ma_<mean>`; Cai: |U|/sqrt(γ k T/m) with γ = 5/3 (argon, no internal DoF from case.yaml).

- [ ] **Step 1: Write failing tests:** `test_arc_points_geometry` (R = 2, θ = 90° in plane "z" → (0, 0, 2)); `test_sample_nearest_and_outside` (toy 3×3×3 unit-cell grid: a point inside returns its cell's value; a point 5 cells away is NaN); `test_cai_axis_matches_centerline` (`cai_at` on the axis equals `centerline_profile` density and temperature to 1e-6); `test_radial_velocity_projection` (uniform U = (1,0,0) at θ = 60° → U_r = 0.5).
- [ ] **Step 2: Run** via `runPytest.sh`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(plateugf): sample averaged fields on the diagnostic spheres`.

### Task 6: Sphere figures and compare integration

**Files:**
- Modify: `plumetools/plateugf/diagplots.py` (new `geometry_density(free, plate, geom, out)`, `sphere_profiles(free_df, plate_df, out)`, `sphere4_maps(free_map, plate_map, out)`; `angular_vs_radius` panel titles "R = 1 m (5 Dₑ)")
- Modify: `plumetools/plateugf/diagnostics.py` (`compare(..., fields=True)`), `plumetools/plateugf/workflow.py` (`diagnostics compare ... [--no-fields]`)
- Modify: `cases/plate-diagnostics/runCompare.sh` (before compare, for each case without `C`/`V` at the final time: `postProcess -func writeCellCentres -time <t>` and `-func writeCellVolumes`)
- Modify: `cases/plate-diagnostics/README.md` (the four new outputs)
- Test: `tests/unit/test_plateugf_diagplots.py`

**Interfaces:**
- `geometry_density`: 2 rows (free, plate) × 2 columns (y = 0 plane, z = 0 plane); `tripcolor` of n/n₀ on the touching cells as `viz.draw` does (log, 1e-7 … 1); overlaid: the three sphere arcs (θ 0–90°), the plate rectangle (plate case only), the virtual plate at x = 5 m (free twin only, dashed), the nozzle exit. Output `geometry-density.{png,pdf}`.
- `sphere_profiles`: rows = n/n₀ (log), U_r, T, Ma, Kn (log); columns = R 1, 2, 4 m; lines free / plate / Cai; solid y-plane, dashed z-plane. Output `sphere-profiles.{png,pdf}`.
- `sphere4_maps`: rows = fields, columns = free, plate, plate/free; axes θ × φ. Output `sphere4-maps.{png,pdf}`.
- `summary.json["sphere_fields"]`: per radius, plane and case: n, T and U_r at θ = 0 and θ50, and the plate/free density ratio at θ90; `null` + flag `no_fields` when `C`/`V` are missing and `fields=True`.

- [ ] **Step 1: Write failing tests:** `test_sphere_figures_written` (fixtures with toy C, V and fields → three new files, PNG + PDF); `test_compare_writes_sphere_fields` (`summary.json["sphere_fields"]` present); `test_compare_no_fields_flag` (fixtures without C → `no_fields`, no crash); `test_angular_titles_show_de`.
- [ ] **Step 2: Run** via `runPytest.sh`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the diag test files, then the full unit suite (`msub runPytest.sh`). Expected: new tests PASS; full suite failures only the 7 pre-existing at a21f0e0.
- [ ] **Step 5: Commit** `feat(plateugf): sphere-field figures and density overlay in compare`.

### Task 7: Rerun the plate pilot cases and update the acceptance report

**Files:**
- Modify: `cases/plate-diagnostics/Cases/Kn100_zD25`, `Kn0p01_zD25` (solver pin → v2 tag, via the generator as before)
- Modify: `cases/plate-diagnostics/results/pilot-acceptance.md`, `results/diagnostics/**`

- [ ] **Step 1:** `msub -v CASES="Kn100_zD25+Kn0p01_zD25" runPilotCase.sh` with checks extended by `first-hits+wallhits-field` for plate cases (free twins are not rerun). Expected: both finish, all checks PASS.
- [ ] **Step 2:** `msub runCompare.sh` (both Kn). Expected: exit 0, flags none (or only documented ones); the four new figures written.
- [ ] **Step 3:** Fill the report: a "First hits" section (f_first ± σ, hits per molecule, e_first / e_repeat / e_Cai, hit-number fractions, for both Kn) and "A2 again": the new plate loads against production over production's window within 2σ (this is also the passivity check: the counter changes no physics). Any failed item is reported as failed with its numbers.
- [ ] **Step 4: Commit** `docs(plate-diagnostics): first-hit pilot and sphere-field figures`.
