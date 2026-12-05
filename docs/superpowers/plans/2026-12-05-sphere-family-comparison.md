# Sphere Profiles Across Cases Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One figure and one table comparing the sphere profiles of every Kn case, normalised by Cai.

**Architecture:** New `plumetools/plateugf/spherefamily.py` reads each `results/diagnostics/<Kn>/` (sphere_profiles.csv, angular.csv) → metrics DataFrame and normalised profiles; `diagplots.sphere_family` draws; `workflow` adds `diagnostics family`; `runCompare.sh` calls it.

**Tech Stack:** Python 3, numpy, pandas, matplotlib; pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-sphere-family-comparison-design.md`

## Global Constraints

- Inputs: only the CSVs `diagnostics compare` writes; no field re-reading.
- Profiles: mean of the y- and z-plane arcs (`plane` column), per case/radius/θ.
- Kn value from directory name: `Kn0p01` → 0.01, `Kn100` → 100.
- Tests on the login node (< 1 min each file); full suite via runPytest.sh with `tests/unit`.

## Review Focus

1. A Kn directory without `sphere_profiles.csv` (run with `--no-fields`) — skipped with a printed note, others still drawn.
2. `theta10` when the ratio never exceeds 1.1 → NaN, and when it exceeds at the first bin → that bin's θ.
3. NaN samples in a profile (off-mesh, cold cells) — ignored by the RMS and the ratio, not propagated to the whole metric.
4. A single Kn case — figure and table still written.
5. Cai zero/NaN at θ near 90° — excluded from ratios (no inf).

---

### Task 1: Metrics

**Files:** Create `plumetools/plateugf/spherefamily.py`; Test `tests/unit/test_plateugf_spherefamily.py`.

**Interfaces:** Produces `kn_value(name: str) -> float`; `load(results_dir: Path) -> dict[str, dict]` (name → {"kn", "profiles": DataFrame averaged over planes, "angular": DataFrame}), skipping incomplete dirs with a print; `metrics(case: dict) -> pd.DataFrame` columns `kn, radius, rms_ln_free, theta10, backflow, ur_axis_ratio`.

- [ ] **Step 1: Failing tests** (synthetic CSVs written in tmp_path): `test_kn_value` (Kn0p01 → 0.01, Kn100 → 100, Kn1 → 1); `test_metrics_exact` — free n = 2·n_cai everywhere → rms_ln_free = ln 2; plate n = free n for θ < 40, 3× above → theta10 = first θ centre ≥ 40; angular in = 0.25·out → backflow = 0.25; U_r plate = 0.5 free at first bin → ur_axis_ratio = 0.5; `test_theta10_never_nan`; `test_nan_samples_ignored` (a NaN n row leaves rms finite and equal); `test_load_skips_incomplete` (a dir with only angular.csv is absent from the dict).
- [ ] **Step 2: Run** `python -m pytest tests/unit/test_plateugf_spherefamily.py -q -p no:cacheprovider`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Weight per θ bin = dmdOmega_cai × (cos θ_lo − cos θ_hi) of the free case's angular rows at that radius, matched by bin order to the profile θ centres.
- [ ] **Step 4: Run** same. Expected: pass.
- [ ] **Step 5: Commit** `feat(plateugf): sphere metrics across cases`.

### Task 2: Figure, CLI, runCompare

**Files:** Modify `plumetools/plateugf/diagplots.py`, `plumetools/plateugf/workflow.py`, `cases/plate-diagnostics/runCompare.sh`, `cases/plate-diagnostics/README.md`; Test `tests/unit/test_plateugf_spherefamily.py`.

**Interfaces:** `diagplots.sphere_family(cases: dict, out: Path) -> Path`; `spherefamily.write(results_dir: Path, out_dir: Path | None = None) -> Path` (writes `sphere_family.csv` and the figure into `results_dir/family`, returns the CSV path; raises `FileNotFoundError` if no case is complete); CLI `diagnostics family [results_dir]` → exit 0, or 2 with a message when nothing is complete.

- [ ] **Step 1: Failing tests:** `test_family_figure_two_cases` and `test_family_figure_one_case` (PNG + PDF exist); `test_write_outputs` (CSV rows = cases × radii); `test_cli_family_empty_exits_2`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement**; `runCompare.sh` runs `python -m plumetools.plateugf diagnostics family results/diagnostics` after the loop (failure → STATUS 1).
- [ ] **Step 4: Run** the file and `test_plateugf_diagplots.py`. Expected: pass.
- [ ] **Step 5: Commit** `feat(plateugf): sphere profiles across cases (diagnostics family)`.
- [ ] **Step 6: Real data:** `msub -q shortq -l walltime=0:30:00 -v CMD="python -m plumetools.plateugf diagnostics family cases/plate-diagnostics/results/diagnostics" runPytest.sh` (or the login node if < 1 min); read the figure and CSV.
