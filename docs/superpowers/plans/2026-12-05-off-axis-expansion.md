# Off-Axis Expansion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sideways speed, flow angle and mass spread on the spheres, per case and across Kn.

**Architecture:** Velocity decomposition in `spherefields` (sim and Cai), carried through `FIELDS` into every sphere figure; `spherefamily` adds rows and θ50/θ90/α metrics; compare rerun.

**Tech Stack:** Python 3, numpy, pandas, matplotlib; pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-off-axis-expansion-design.md`

## Global Constraints

- Unit vectors at p = (x, y, z), r = |p|, ρ = √(y²+z²): e_r = p/r; e_θ = (−ρ/r, x y/(r ρ), x z/(r ρ)); ρ = 0 → U_θ, α NaN.
- α in degrees = degrees(atan2(U_θ, U_r)); U_⊥ = √(U_y² + U_z²).
- `FIELDS` order: n, U_r, U_theta, U_perp, alpha, T, Ma, Kn; labels `$U_\theta$ [m/s]`, `$U_\perp$ [m/s]`, `$\alpha$ [deg]`; all linear.
- Tests on the login node (< 1 min per file).

## Review Focus

1. θ = 0 exactly (on the axis) — NaN, no division warning escalated to error.
2. Old `sphere_profiles.csv` without U_theta/U_perp/alpha — family figure and CSV still written, new rows blank.
3. α where U_r ≈ 0 (stagnation in plate cases) — atan2 gives ±90°, no inf.
4. θ50/θ90 when the outward flux is all zero (bad case) — NaN.
5. sphere4-maps difference colour scale for α (±45°) — not the log ratio.

---

### Task 1: Velocity decomposition

**Files:** Modify `plumetools/plateugf/spherefields.py`, `plumetools/plateugf/diagplots.py` (`sphere4_maps`); Test `tests/unit/test_plateugf_spherefields.py`, `tests/unit/test_plateugf_diagplots.py`.

**Interfaces:** Produces `decompose(points, velocity) -> dict` with `U_r, U_theta, U_perp, alpha`; `_at`, `cai_at`, `sphere_profiles`, `sphere_map`, `cone_section` output these keys (Cai: `U_theta_cai`, `U_perp_cai`, `alpha_cai`).

- [ ] **Step 1: Failing tests:** `test_decompose_radial_flow` (velocity ∥ p at θ = 30° → U_theta 0, alpha 0, U_perp = |U| sin 30°); `test_decompose_tangential_flow` (velocity ∥ e_θ → alpha 90, U_r 0); `test_decompose_on_axis_nan`; `test_cai_flow_nearly_radial` (|alpha_cai| < 5° at R = 4 m, θ ≤ 60°); `test_profiles_carry_new_fields` (columns present in `sphere_profiles`).
- [ ] **Step 2: Run** the spherefields file. Expected: FAIL.
- [ ] **Step 3: Implement**; `sphere4_maps` uses the difference for keys in {U_r, U_theta, U_perp, alpha} (±300 m/s, ±45°).
- [ ] **Step 4: Run** both files. Expected: pass.
- [ ] **Step 5: Commit** `feat(plateugf): sideways speed and flow angle on the spheres`.

### Task 2: Family rows and spread metrics

**Files:** Modify `plumetools/plateugf/spherefamily.py`, `plumetools/plateugf/diagplots.py` (`sphere_family`), README; Test `tests/unit/test_plateugf_spherefamily.py`.

**Interfaces:** `spread(angular: DataFrame, radius: float, column: str) -> tuple[float, float]` (θ50, θ90 by linear interpolation of the cumulative Σ column·ΔΩ); `metrics` adds `theta50_free, theta90_free, theta50_plate, theta90_plate, theta50_cai, theta90_cai, alpha_free`.

- [ ] **Step 1: Failing tests:** `test_spread_uniform` (dm/dΩ uniform over 0–90° → θ50 = 60°, since 1 − cos θ = 0.5); `test_spread_zero_nan`; `test_alpha_free_weighted` (α_free − α_Cai = 3° everywhere → 3.0); `test_family_old_csv` (profiles without the new columns → figure + CSV written, alpha_free NaN); existing two-case figure test draws 6 rows.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** spherefamily + diagplots files. Expected: pass.
- [ ] **Step 5: Commit** `feat(plateugf): off-axis expansion across cases`.
- [ ] **Step 6: Real data:** `msub -v PAIRS="Kn100 Kn0p01" runCompare.sh` (normalq, ~15 min); read sphere-profiles, sphere-family and the CSV; commit regenerated results with the Task 7 report of the earlier plan.
