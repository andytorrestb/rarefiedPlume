# Ray Profiles Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fields and velocity components along rays at θ = 5, 10, 20, 40, 60, 80° from the nozzle, per case and across Kn.

**Architecture:** `spherefields` gains ray sampling (reusing `sample`, `decompose`, `cai_at`); `collect` adds `rays`; `compare` writes `ray_profiles.csv` and `ray-profiles.png`; `spherefamily` reads `ray_profiles.csv` and writes `ray-family.png`.

**Tech Stack:** Python 3, numpy, pandas, matplotlib; pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-ray-profiles-design.md`

## Global Constraints

- Default rays `RAY_THETAS = (5, 10, 20, 40, 60, 80)` [deg]; CLI `--ray-thetas 5,10,20` (each 0 < θ < 90).
- Points: `np.geomspace(0.25, R_end, 200)` per ray and plane; R_end = plate face hit or 1.5 × the largest sphere-free domain extent (then trailing off-mesh NaN points are dropped).
- Plate tuple as in `compare`: (x_face, x_back, half_y, half_z); y-plane uses half_y, z-plane half_z.
- Ray direction: y-plane (cos θ, sin θ, 0), z-plane (cos θ, 0, sin θ).
- Tests on the login node (< 1 min per file).

## Review Focus

1. Ray that misses the plate (z-plane 60°, 80°: half_z = 5.94 m) — runs to the mesh edge, not to an imaginary plate.
2. Free twin has no plate patch: it must be cut at the plate case's R_end for the same ray, not sampled behind the plate.
3. Off-mesh tail dropped but interior NaN (cold cells) kept as NaN.
4. `--ray-thetas` with 0 or 90 refused.
5. Old result dirs without `ray_profiles.csv` — ray-family skips them with a note.

---

### Task 1: Ray sampling

**Files:** Modify `plumetools/plateugf/spherefields.py`; Test `tests/unit/test_plateugf_spherefields.py`.

**Interfaces:** `ray_end(theta_deg: float, plane: str, plate: tuple | None, r_max: float) -> float`; `ray_profiles(data: dict, thetas, *, exit_state, plate: tuple | None, r_max: float, n_points: int = 200) -> pd.DataFrame` columns `theta, plane, R` + `SIM_KEYS` + `{k}_cai` for `CAI_KEYS`; `collect(..., plate=None, ray_thetas=RAY_THETAS)` adds `"rays": {"free": df, "plate": df}` (both from the plate geometry).

- [ ] **Step 1: Failing tests:** `test_ray_end_hits_plate` (y-plane 40°, plate (5, 5.25, 17.07, 5.94) → 5/cos 40°); `test_ray_end_misses_plate` (z-plane 60° → r_max); `test_ray_end_no_plate` (None → r_max); `test_ray_profiles_columns_and_cut` (toy fields: R increasing, ≤ R_end, Cai columns, off-mesh tail dropped); `test_ray_radial_flow_alpha_zero` (toy U radial → alpha ≈ 0 on the ray).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** spherefields + diagplots files. Expected: pass.
- [ ] **Step 5: Commit** `feat(plateugf): sample the fields along rays from the nozzle`.

### Task 2: Per-case figure and CLI

**Files:** Modify `diagplots.py`, `diagnostics.py`, `workflow.py`; Test `test_plateugf_diagplots.py`.

**Interfaces:** `diagplots.ray_profiles(free: DataFrame, plate: DataFrame, geom: dict, out: Path) -> Path`; `compare(..., ray_thetas=RAY_THETAS)`; CLI `--ray-thetas`.

- [ ] **Step 1: Failing tests:** `test_ray_profiles_figure_written`; compare test asserts `ray-profiles.png`, `ray_profiles.csv`; `test_cli_ray_thetas` (parse "5,40" → (5.0, 40.0); "0,40" and "5,90" → SystemExit).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: pass.
- [ ] **Step 5: Commit** `feat(plateugf): ray profiles in diagnostics compare`.

### Task 3: Across cases

**Files:** Modify `spherefamily.py`, `diagplots.py`, README; Test `test_plateugf_spherefamily.py`.

**Interfaces:** `load` adds `"rays"` (DataFrame or None); `diagplots.ray_family(cases: dict, out: Path) -> Path | None` (None when no case has rays); `write` also writes `ray-family.png`.

- [ ] **Step 1: Failing tests:** `test_ray_family_written` (two synthetic cases with ray CSVs); `test_ray_family_skips_old` (one case without → still drawn, note printed); `test_ray_family_none` (no case has rays → None, sphere outputs still written).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** spherefamily + diagplots. Expected: pass.
- [ ] **Step 5: Commit** `feat(plateugf): ray profiles across cases`.
- [ ] **Step 6: Real data:** `msub runCompare.sh` (both Kn); read ray-profiles (both Kn) and ray-family.
