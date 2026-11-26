# Cai2012 uniGasFoam family comparison — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One re-runnable command that compares every finished `cases/cai2012-unigas` case with Cai's collisionless solution across Kn_e — centreline, rays at 5/10/20/40/80°, and the meridional plane — writing 17 figures, the tables behind them and a metadata file.

**Architecture:** `plumetools/cai2012ugf/family.py` loads each case's existing `results/` CSVs, builds line profiles (centreline from `centerline_extended.csv`, rays by wedge-binning `meridional_plane.csv`), computes signed/absolute errors and totals, and writes tables + metadata; `plumetools/cai2012ugf/familyplots.py` draws the figures from those tables. No OpenFOAM reads, no jobs.

**Tech Stack:** Python 3.12, numpy, pandas, PyYAML, matplotlib (Agg), pytest.

**Spec:** `docs/superpowers/specs/2026-11-25-cai-ugf-family-comparison-design.md`

## Global Constraints

- Inputs only: `Cases/<case>/results/{comparison.yaml, centerline_extended.csv, meridional_plane.csv}`; never write inside `Cases/`.
- Quantities and keys: `n` = n/n0, `u` = velocity×√β₀ (`U_sqrt_beta0` on the centreline, `uR` on rays and plane), `T` = T/T0, `p` = p/p0. Absolute-error scale: 1 for n, T, p; S0 (from `comparison.yaml` → `metrics`/case `S0`, default 2.0) for u.
- Cai values: the `*_analytical` columns (never `*_analytical_axis`).
- Validity: Cai n/n0 ≥ 1e-3; on the plane also `occupied == 1` and `nozzle_lip_zone == 0`; finite values; relative error needs Cai ≠ 0.
- Signed relative error ε = (sim − Cai)/Cai; absolute error |sim − Cai|/scale.
- Lines: `centreline`, `theta05`, `theta10`, `theta20`, `theta40`, `theta80` (θ = 5, 10, 20, 40, 80°); wedge half-width 1.25°, both half-planes pooled, bins of 0.1 D along R/D, bin value = plain mean of its valid cells.
- Plane totals area-weighted (cell area from neighbour spacing of the unique x and z centre coordinates); unweighted also tabulated.
- Kn_e colours: one fixed map (viridis) over log10 Kn_e ∈ [−4, 2], identical in every figure.
- Labels: symbols only (`$n/n_0$`, `$u\sqrt{\beta_0}$`, `$T/T_0$`, `$p/p_0$`, `$x/D$`, `$R/D$`, `$\varepsilon_n$` …, `$\mathrm{Kn}_e$`); no titles except a short line tag; PNG 300 dpi + PDF.
- Default output: `cases/cai2012-unigas/results/family/`. Login node: every command here must finish in < 1 min.

## Review Focus

1. **A case whose `results/` lacks a CSV or `comparison.yaml`** (Kn0p001, Kn0p0001 today) → listed under `skipped` in metadata with the reason; never a crash. → test in Task 1.
2. **A ray bin or a whole ray with no valid cells** (80° at low density, beyond the plane window) → NaN bins dropped from profiles and totals; an empty line gives NaN totals and a figure without that Kn_e curve, not an exception. → test in Task 2.
3. **Only one finished case, or Kn_e values outside the colour range** → figures still draw; colour clipped to the map ends. → test in Task 4.
4. **Cai value exactly 0 where sim is not** (relative error undefined) → excluded from ε and its stats, still in the absolute error. → test in Task 3.
5. **Re-run into an existing output directory** → files overwritten, stale figures for lines/quantities removed by name only (no `rm -r` of the directory). → test in Task 5.

---

### Task 1: Case discovery and loading

**Files:**
- Create: `plumetools/cai2012ugf/family.py`
- Test: `tests/unit/test_cai2012ugf_family.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class FamilyCase: name: str; kn: float; time: str; status: str; speed_ratio: float; centreline: pandas.DataFrame; plane: pandas.DataFrame`
  - `discover_cases(cases_dir: Path) -> tuple[list[FamilyCase], dict[str, str]]` — cases sorted by Kn_e descending; second item maps skipped case name → reason.
  - Test fixture helper (in the test module, reused by later tests): `make_case_dir(root: Path, name: str, kn: float, *, plane: pandas.DataFrame, centreline: pandas.DataFrame) -> Path` writing the three files with the real column names.

- [ ] **Step 1: Write the failing tests**

```python
def test_discovers_complete_cases_sorted_by_kn(tmp_path):
    make_case_dir(tmp_path, "Kn1_np1x", 1.0, plane=uniform_plane(), centreline=line())
    make_case_dir(tmp_path, "Kn100_np1x", 100.0, plane=uniform_plane(), centreline=line())
    cases, skipped = family.discover_cases(tmp_path)
    assert [c.name for c in cases] == ["Kn100_np1x", "Kn1_np1x"]
    assert cases[0].kn == 100.0 and cases[0].status == "non-production" and skipped == {}

def test_incomplete_case_is_skipped_with_reason(tmp_path):
    make_case_dir(tmp_path, "Kn1_np1x", 1.0, plane=uniform_plane(), centreline=line())
    (tmp_path / "Kn0p001_np1x" / "results").mkdir(parents=True)
    cases, skipped = family.discover_cases(tmp_path)
    assert [c.name for c in cases] == ["Kn1_np1x"]
    assert "comparison.yaml" in skipped["Kn0p001_np1x"]
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `timeout 60 .venv/bin/python -m pytest tests/unit/test_cai2012ugf_family.py -q`
Expected: FAIL (`ModuleNotFoundError` / no `discover_cases`).

- [ ] **Step 3: Implement `FamilyCase` and `discover_cases`** — `kn`, `time`, `name` from `comparison.yaml` `case`, `status` from `production.status`, `speed_ratio` from `case.S0` if present else 2.0.

- [ ] **Step 4: Run the tests**

Run: `timeout 60 .venv/bin/python -m pytest tests/unit/test_cai2012ugf_family.py -q`
Expected: PASS.

- [ ] **Step 5: Commit** — `feat(cai2012ugf): family comparison — case discovery`

---

### Task 2: Line profiles (centreline and rays)

**Files:**
- Modify: `plumetools/cai2012ugf/family.py`
- Test: `tests/unit/test_cai2012ugf_family.py`

**Interfaces:**
- Consumes: `FamilyCase` (Task 1).
- Produces:
  - `QUANTITIES: tuple[str, ...] = ("n", "u", "T", "p")`
  - `LINES: dict[str, float | None] = {"centreline": None, "theta05": 5.0, "theta10": 10.0, "theta20": 20.0, "theta40": 40.0, "theta80": 80.0}`
  - `line_profile(case: FamilyCase, line: str, *, half_width_deg: float = 1.25, bin_D: float = 0.1) -> pandas.DataFrame` — columns `s` (x/D or R/D at bin centre), `n_cells`, and for each q in QUANTITIES `{q}_sim`, `{q}_cai`, `{q}_valid` (bool). Rows only where `n_cells > 0`.

- [ ] **Step 1: Write the failing tests**

```python
def test_ray_pools_both_half_planes_and_bins_along_R(tmp_path):
    plane = uniform_plane()                       # 0.1 D cells, x 0..10, z -5..5, sim = 1.1 * cai
    case = load_one(tmp_path, plane=plane)
    prof = family.line_profile(case, "theta20")
    sel = plane_cells_in_wedge(plane, 20.0, 1.25)  # test helper, independent numpy
    assert prof["n_cells"].sum() == len(sel)
    assert np.all(np.diff(prof["s"]) > 0) and prof["s"].max() <= np.hypot(10, 5)
    assert np.allclose(prof["n_sim"] / prof["n_cai"], 1.1)

def test_centreline_uses_bin_matched_cai_columns(tmp_path):
    case = load_one(tmp_path)
    prof = family.line_profile(case, "centreline")
    assert np.allclose(prof["u_cai"], case.centreline["U_sqrt_beta0_analytical"])

def test_empty_ray_gives_empty_profile_not_error(tmp_path):
    case = load_one(tmp_path, plane=uniform_plane(z_max=0.05))   # no cells at 80 deg
    prof = family.line_profile(case, "theta80")
    assert len(prof) == 0 and set(prof.columns) >= {"s", "n_sim", "n_cai"}

def test_plane_validity_excludes_lip_unoccupied_and_density_floor(tmp_path):
    plane = uniform_plane(); plane.loc[0, "nozzle_lip_zone"] = 1; plane.loc[1, "occupied"] = 0
    plane.loc[2, "n_over_n0_analytical"] = 5e-4
    v = family.plane_valid(load_one(tmp_path, plane=plane).plane)
    assert not v[0] and not v[1] and not v[2] and v[3:].all()
```
(also `plane_valid(plane: DataFrame) -> numpy.ndarray[bool]`, exported for Task 3.)

- [ ] **Step 2: Run them to make sure they fail** — same command; Expected: FAIL (no `line_profile`).

- [ ] **Step 3: Implement `line_profile` and `plane_valid`** — wedge: φ = degrees(atan2(|z|, x)), keep |φ − θ| ≤ half-width and valid cells; R = hypot(x, z); bin edges `np.arange(0, R.max() + bin_D, bin_D)`; per-bin plain mean of sim and Cai per quantity; `{q}_valid` true where the bin had ≥ 1 valid cell and finite values. Centreline: rows of `centerline_extended.csv`, `s = x_over_D`, valid by the density floor.

- [ ] **Step 4: Run the tests** — Expected: PASS.

- [ ] **Step 5: Commit** — `feat(cai2012ugf): family comparison — centreline and ray profiles`

---

### Task 3: Errors, totals and tables

**Files:**
- Modify: `plumetools/cai2012ugf/family.py`
- Test: `tests/unit/test_cai2012ugf_family.py`

**Interfaces:**
- Consumes: `line_profile`, `plane_valid`, `QUANTITIES`, `LINES`.
- Produces:
  - `error_stats(sim, cai, *, valid, scale: float, weights=None) -> dict[str, float]` — keys `n_valid`, `rms_rel`, `mean_rel`, `max_rel`, `rms_abs`, `mean_abs`, `max_abs` (|·|, fractions); weights normalised internally; NaN when nothing valid.
  - `plane_cell_areas(plane: DataFrame) -> numpy.ndarray` — dx(x_i)·dz(z_i) from midpoints of the sorted unique centre coordinates (end cells mirror their inner half-spacing).
  - `family_tables(cases: list[FamilyCase]) -> tuple[DataFrame, DataFrame, DataFrame]`:
    - `lines` long table: `case, kn, line, s, quantity, sim, cai, rel, abs, valid`
    - `totals`: `case, kn, region (line name or "plane"), quantity, weighting ("area" | "cell" | "bin"), n_valid, rms_rel, mean_rel, max_rel, rms_abs, mean_abs, max_abs`
    - `plane` long table for the field map: `case, kn, x, z, quantity, rel, valid`

- [ ] **Step 1: Write the failing tests**

```python
def test_error_stats_unweighted_matches_masked_metrics():
    rng = np.random.default_rng(1); cai = rng.uniform(0.1, 1, 50); sim = cai * rng.uniform(0.8, 1.2, 50)
    valid = rng.uniform(size=50) > 0.2
    ours = family.error_stats(sim, cai, valid=valid, scale=2.0)
    ref = comparison.masked_metrics(sim, cai, name="q", valid=valid, scale=2.0)
    for k in ("rms", "mean", "max"):
        assert ours[f"{k}_rel"] == pytest.approx(ref[f"q_{k}_rel_error"])
        assert ours[f"{k}_abs"] == pytest.approx(ref[f"q_{k}_abs_error"])

def test_zero_cai_excluded_from_relative_only():
    s = family.error_stats(np.array([1.0, 0.5]), np.array([1.0, 0.0]), valid=np.array([True, True]), scale=1.0)
    assert s["max_rel"] == 0.0 and s["max_abs"] == pytest.approx(0.5)

def test_area_weighting_on_graded_grid():
    plane = graded_plane()             # fine cells near the exit carry error 1, coarse cells error 0
    a = family.plane_cell_areas(plane)
    assert a.sum() == pytest.approx(plane_extent_area(plane), rel=1e-6)

def test_family_tables_have_every_region_quantity_and_signed_error(tmp_path):
    cases = [load_one(tmp_path, name="Kn1_np1x", kn=1.0)]
    lines, totals, plane = family.family_tables(cases)
    assert set(totals["region"]) == set(family.LINES) | {"plane"}
    assert set(totals.query("region == 'plane'")["weighting"]) == {"area", "cell"}
    assert np.allclose(lines.query("quantity == 'n' and valid")["rel"], 0.1)   # sim = 1.1 cai
```

- [ ] **Step 2: Run them to make sure they fail** — Expected: FAIL (no `error_stats`).

- [ ] **Step 3: Implement `error_stats`, `plane_cell_areas`, `family_tables`** — line totals use weighting `"bin"` (equal per bin); plane totals both `"area"` and `"cell"`; u's absolute scale = `case.speed_ratio`.

- [ ] **Step 4: Run the tests** — Expected: PASS.

- [ ] **Step 5: Commit** — `feat(cai2012ugf): family comparison — errors, totals, tables`

---

### Task 4: Figures

**Files:**
- Create: `plumetools/cai2012ugf/familyplots.py`
- Test: `tests/unit/test_cai2012ugf_familyplots.py`

**Interfaces:**
- Consumes: the three tables from `family_tables` (Task 3), `QUANTITIES`, `LINES`.
- Produces: `draw_all(lines: DataFrame, totals: DataFrame, plane: DataFrame, out_dir: Path) -> list[Path]` — writes, as `.png` (300 dpi) and `.pdf`:
  - `profiles_<line>` ×6 — 2×2 (n, u, T, p) vs s; colour = Kn_e (`kn_colour(kn)`), solid sim, dashed Cai; n log-y; one Kn_e legend.
  - `error_<line>` ×6 — 2×2 signed ε vs s; zero line.
  - `total_<q>` ×4 — `area`-weighted plane + bin-weighted lines: RMS relative error vs Kn_e, log–log; one marker/linestyle per region.
  - `field_error` ×1 — rows = quantities, columns = Kn_e; ε on (x/D, z/D) via `pcolormesh` on the pivoted grid; per-row symmetric `TwoSlopeNorm`, limit L = min(1, 98th percentile |ε|); one colour bar per row.
  - `kn_colour(kn: float) -> tuple` — viridis at (log10 kn + 4)/6, clipped to [0, 1].

- [ ] **Step 1: Write the failing tests**

```python
def test_draw_all_writes_17_figures_in_both_formats(tmp_path):
    lines, totals, plane = family.family_tables(fake_family(tmp_path, kns=(100.0, 1.0, 0.01)))
    paths = familyplots.draw_all(lines, totals, plane, tmp_path / "out")
    stems = {p.stem for p in paths}
    assert len(stems) == 17 and {p.suffix for p in paths} == {".png", ".pdf"}

def test_single_case_and_out_of_range_kn_still_draw(tmp_path):
    lines, totals, plane = family.family_tables(fake_family(tmp_path, kns=(1e3,)))
    assert len(familyplots.draw_all(lines, totals, plane, tmp_path / "out")) == 34

def test_kn_colour_is_fixed_and_clipped():
    assert familyplots.kn_colour(1e2) == familyplots.kn_colour(1e5)
    assert familyplots.kn_colour(1.0) != familyplots.kn_colour(0.01)
```
(`fake_family` lives in `tests/unit/test_cai2012ugf_family.py` beside `make_case_dir`; import it.)

- [ ] **Step 2: Run them to make sure they fail** — `timeout 60 .venv/bin/python -m pytest tests/unit/test_cai2012ugf_familyplots.py -q`; Expected: FAIL.

- [ ] **Step 3: Implement `familyplots.py`** — `matplotlib.use("Agg")`; a module rc dict (serif, 9 pt, thin lines, inward ticks) applied with `plt.rc_context`; labels exactly as in Global Constraints; profile/error panel tag = line name rendered as `centreline` / `$\theta = 20^\circ$`.

- [ ] **Step 4: Run the tests** — Expected: PASS.

- [ ] **Step 5: Commit** — `feat(cai2012ugf): family comparison — figures`

---

### Task 5: Command, metadata, first real run

**Files:**
- Modify: `plumetools/cai2012ugf/family.py` (add `write_outputs`, `main`)
- Modify: `cases/cai2012-unigas/README.md` (one short "Family comparison" section)
- Test: `tests/unit/test_cai2012ugf_family.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: `python -m plumetools.cai2012ugf.family [CASES_DIR] [OUT_DIR]` (defaults `cases/cai2012-unigas/Cases`, `cases/cai2012-unigas/results/family`); `write_outputs(cases, skipped, out_dir) -> list[Path]` writing `lines.csv`, `totals.csv`, `plane_error.csv`, `metadata.yaml`, and the figures.
- `metadata.yaml` keys: `generated`, `cases` (name, Kn_e, time, status), `skipped` (name → reason), `reference` (Cai collisionless, `*_analytical` columns), `symbols` (each label → meaning), `definitions` (ε, absolute scale, totals, weighting, wedge 2.5°, bin 0.1 D, plane velocity = u_R vs `comparison.yaml`'s u_x), `exclusions` (density floor 1e-3, lip 0.1 D, unoccupied), `figures` (file → one-line description), `statement: non-production; no tolerances applied`.

- [ ] **Step 1: Write the failing tests**

```python
def test_main_writes_tables_metadata_and_figures(tmp_path):
    fake_family(tmp_path, kns=(100.0, 1.0)); out = tmp_path / "family"
    assert family.main([str(tmp_path), str(out)]) == 0
    meta = yaml.safe_load((out / "metadata.yaml").read_text())
    assert {c["name"] for c in meta["cases"]} == {"Kn100_np1x", "Kn1_np1x"}
    assert "u_R" in meta["definitions"]["plane_velocity"]
    assert (out / "totals.csv").is_file() and len(list(out.glob("*.pdf"))) == 17

def test_rerun_overwrites_and_keeps_unrelated_files(tmp_path):
    fake_family(tmp_path, kns=(1.0,)); out = tmp_path / "family"; out.mkdir(); (out / "notes.txt").write_text("x")
    family.main([str(tmp_path), str(out)]); family.main([str(tmp_path), str(out)])
    assert (out / "notes.txt").read_text() == "x" and len(list(out.glob("*.png"))) == 17
```

- [ ] **Step 2: Run them to make sure they fail** — Expected: FAIL (no `main`).

- [ ] **Step 3: Implement `write_outputs`, `main`; add the README section** (the command, where outputs go, that it skips unfinished cases and is safe to re-run).

- [ ] **Step 4: Run the family tests** — `timeout 60 .venv/bin/python -m pytest tests/unit/test_cai2012ugf_family.py tests/unit/test_cai2012ugf_familyplots.py -q`; Expected: PASS.

- [ ] **Step 5: First real run**

Run: `cd /scratch/torresfa/OpenFOAM/rarefiedPlume && time timeout 55 .venv/bin/python -m plumetools.cai2012ugf.family`
Expected: < 55 s; `results/family/` holds 17 PNG + 17 PDF, 3 CSV, `metadata.yaml`; metadata lists Kn100, Kn10, Kn1, Kn0p1, Kn0p01 and skips Kn0p001, Kn0p0001. (If over 55 s, run it in an `msub -q shortq` job instead.) Open `total_T.png` and `profiles_centreline.png` and check by eye: five Kn_e curves, Cai dashed, labels symbols only.

- [ ] **Step 6: Commit** — code, tests, README (not the generated `results/family/`, which is git-ignored with `Cases/`; check `git status` and do not force-add) — `feat(cai2012ugf): family comparison command and metadata`
