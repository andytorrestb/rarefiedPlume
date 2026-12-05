# Sphere 3-D View and Cone Cross-Section Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Static images of the diagnostic spheres in 3-D (cutaway and per-radius quarters) and of the circles a θ = 30° cone cuts on them, plus the two sampling fixes.

**Architecture:** `spherefields` samples (grids for every radius, cone circles); `diagplots` draws (matplotlib `plot_surface` with face colours, polar rings); `diagnostics.compare` wires them in behind `fields=True`, with a new `cone_theta` argument and CLI `--cone-theta`.

**Tech Stack:** Python 3, numpy, pandas, matplotlib (mplot3d), scipy cKDTree; pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-sphere-3d-and-cone-section-design.md`

## Global Constraints

- Static PNG + PDF only (via `diagplots._save`); no new dependency.
- Sampling only through `spherefields.sample` (nearest cell centre).
- Grids: θ step 1° (0.5..89.5 centres), φ step 2° (0..90) per quarter.
- Fields and order: `spherefields.FIELDS` (n, U_r, T, Ma, Kn); n and Kn on log colour scales; one colour scale shared by free and plate in each figure.
- Tests: focused pytest files may run on the login node (< 1 min); the full suite via `msub -v CMD="python -m pytest tests -q -p no:cacheprovider" runPytest.sh` from `cases/plate-diagnostics`.

## Review Focus

1. All-NaN field on one radius (e.g. sphere inside the plate) — figures still draw, no exception from colour normalisation.
2. Free twin with no plate geometry (`geom["plate"] is None`) — 3-D and quarters draw without the outline.
3. `--cone-theta` 0 or ≥ 90 — refused with a clear error by the CLI, not a blank figure.
4. Log colour scale with zeros/negatives (U_r can be negative) — U_r linear, n/Kn clipped to positive.
5. Toy meshes in the tests are coarse: the new off-mesh bound must still return NaN for a point well outside.

---

### Task 1: Sampling fixes

**Files:** Modify `plumetools/plateugf/spherefields.py` (`sample`, `_at`); Test `tests/unit/test_plateugf_spherefields.py`.

**Interfaces:** Produces `sample(...)` with off-mesh bound `dist > sqrt(3) * cbrt(V)`; `_at(data, points)` sets `T` and `Ma` to NaN where `T < T_MIN_K` (module constant `T_MIN_K = 1.0`).

- [ ] **Step 1: Failing tests** — `test_sample_stretched_cell_inside`: one cell of size 4 × 1 × 1 (V = 4, centre (2, .5, .5)), point (3.9, .5, .5) → value, not NaN (old bound cbrt(4)=1.59 < 1.9 fails it); point (20, .5, .5) → NaN. `test_cold_cells_masked`: toy data with T = [300, 0.0] and Ma = [5, 7e7] → `_at` returns T, Ma NaN for the second point, n kept.
- [ ] **Step 2: Run** `python -m pytest tests/unit/test_plateugf_spherefields.py -q -p no:cacheprovider`. Expected: the two new tests FAIL.
- [ ] **Step 3: Implement** the bound and the mask.
- [ ] **Step 4: Run** same command. Expected: all pass. Also `tests/unit/test_plateugf_diagplots.py` passes.
- [ ] **Step 5: Commit** `fix(plateugf): sphere sampling keeps stretched cells, masks cold cells`.

### Task 2: Cone cross-section

**Files:** Modify `spherefields.py`, `diagplots.py`, `diagnostics.py` (`compare`), `workflow.py` (CLI); Test `test_plateugf_spherefields.py`, `test_plateugf_diagplots.py`.

**Interfaces:**
- Produces `spherefields.cone_section(data: dict, radii, theta_deg: float, phi_deg: np.ndarray, *, exit_state) -> pd.DataFrame` with columns `radius, phi, n, U_r, T, Ma, Kn, n_cai, U_r_cai, T_cai, Ma_cai` (points `map_points(R, [θ], φ)`).
- `collect(..., cone_theta: float = 30.0)` adds `"cone": {"theta": θ, "free": df, "plate": df}`.
- `diagplots.cone_section(free: pd.DataFrame, plate: pd.DataFrame, theta: float, out: Path) -> Path`: top row 2 polar axes (free, plate) of n/n0-free rings (one annulus per radius at r = R sin θ, mirrored φ → 0..360 via φ, 180−φ, 180+φ, 360−φ), bottom row n, U_r, T, Kn vs φ, one colour per radius, solid plate, dashed free, dotted Cai.
- `compare(..., cone_theta: float = 30.0)` writes `cone_section.csv` and `cone-section.png`; CLI `diagnostics compare --cone-theta DEG` (0 < DEG < 90, else argparse error).

- [ ] **Step 1: Failing tests** — `test_cone_section_points_on_circle` (with toy data and `_exit()`: 3 radii × len(φ) rows; Cai n at φ = 0 equals Cai n at φ = 90 to rtol 1e-12, since Cai is axisymmetric); `test_cone_section_figure_written` (PNG and PDF exist, size > 0); in `test_compare_writes_sphere_fields` add `cone-section.png` and `cone_section.csv`; `test_cli_cone_theta_refused` (`workflow.main([... "--cone-theta", "95"])` raises SystemExit).
- [ ] **Step 2: Run** both test files. Expected: new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** both files. Expected: pass.
- [ ] **Step 5: Commit** `feat(plateugf): cone cross-section of the spheres`.

### Task 3: 3-D cutaway and per-radius quarters

**Files:** Modify `spherefields.py` (`collect`), `diagplots.py`, `diagnostics.py`; Test `test_plateugf_diagplots.py`.

**Interfaces:**
- `collect` adds `"maps_all": {"free": {R: map}, "plate": {R: map}}` (each `sphere_map` on θ 1°, φ 2°) — `maps` (largest radius) stays for `sphere4_maps`.
- `diagplots.sphere_3d(free: dict, plate: dict, geom: dict, field: str, out: Path) -> Path`: two 3-D axes; each radius drawn over the four mirrored quarters except the one facing the camera (cutaway), face colours from the field on the shared norm; plate outline (rectangle at x = geom["plate"][0], ±half-sizes) when `geom["plate"]`; nozzle axis line x ∈ [0, 5.5]; equal aspect; elev 20°, azim −60°.
- `diagplots.sphere_quarters(free: dict, plate: dict, geom: dict, field: str, out: Path) -> Path`: 2 × len(radii) 3-D axes, the modelled quarter only.
- `compare` writes `sphere-3d-<field>.png` and `sphere-quarters-<field>.png` for every field key in `FIELDS`.

- [ ] **Step 1: Failing tests** — `test_sphere_3d_and_quarters_written` (toy maps for 3 radii, every field, PNG+PDF exist); `test_sphere_3d_no_plate_and_all_nan` (geom["plate"] None, one radius all-NaN → writes); compare test asserts `sphere-3d-n.png`, `sphere-quarters-Kn.png`.
- [ ] **Step 2: Run** test file. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** test files; then full suite via runPytest.sh. Expected: only the 7 known pre-existing failures.
- [ ] **Step 5: Commit** `feat(plateugf): 3-D sphere cutaway and quarter views`; README `cases/plate-diagnostics/README.md` lists the new outputs and `--cone-theta`.
- [ ] **Step 6: Real data** `msub -q shortq -l walltime=2:00:00 -v PAIRS=Kn100 runCompare.sh`; read the images; flags none.
