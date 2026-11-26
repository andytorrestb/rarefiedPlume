# Plate-unigas Family Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A rerunnable family-level comparison of the 21 plate-impingement cases with Cai's collisionless diffuse-plate model: line profiles, local/total errors, mirrored integrated loads and moments, two plot sets.

**Architecture:** A new layer `plumetools/plateugf/family.py` (tables) + `familyplots.py` (figures) that only reads each case's existing `case.yaml` and `results/{cai_comparison.csv,cai_comparison.yaml,plate_loads.csv,plate_summary.yaml}`. Error statistics, Kn colours and the save helper are imported from `plumetools.cai2012ugf`. Output to `cases/plate-unigas/results/family/`.

**Tech Stack:** Python 3.12, numpy, pandas, PyYAML, matplotlib (Agg), pytest; run with `.venv/bin/python`.

**Spec:** `docs/superpowers/specs/2026-11-26-plate-ugf-family-comparison-design.md`

## Global Constraints

- Read only; never write inside `Cases/<case>/`; never submit jobs. Login-node safe (whole run < 1 min).
- No behaviour change to `plumetools.plateugf.post`, `caiplate`, or `plumetools.cai2012ugf.*`.
- Mirroring is explicit: 4 images (x, ±y, ±z) with forces (F_x, ±F_y, ±F_z); no ×4 shortcut for moments.
- Relative error only where Cai ≥ `REL_FLOOR = 1e-3` × its peak on that line/face; absolute error everywhere.
- Normalisation: s/H (H = `plate.standoff_m`); p/p_C0, q/q_C0 (Cai at the face nearest the plate centre); τ/τ_C,max (Cai peak on that line, or on the face for face tables).
- Stand-off colours (Okabe–Ito) z/D 25 `#0072B2` ○, 50 `#009E73` □, 100 `#D55E00` △; Kn_e colours = `cai2012ugf.familyplots.kn_colour`. Sim solid + markers, Cai dashed same colour. Non-`sampling` leg drawn hollow.
- Default pivots: `plate_centre` (H,0,0); `wing_root` (H, −L_y/2, 0); `station_cm` (H, −L_y/2 − 30, 0) flagged `placeholder: true`. Per case H and L_y = `plate.size_y_m`, so pivots are written as offsets relative to the plate centre in `pivots.yaml`.
- Differences are reported, never judged; no "agrees/valid" wording in labels or metadata.
- Every figure written as PNG (300 dpi) and PDF.

## Review Focus

1. A case still running (no `results/`) or post-processed in the startup leg — expected: skipped with reason, or included and flagged hollow; never a crash. → Task 1 tests.
2. A Kn_e with only one or two stand-offs finished (set 2) or a stand-off with one Kn_e (set 1) — expected: the figure still draws with what exists. → Task 6 test.
3. Cai shear is 0 at the plate centre and Cai loads tiny at far plate edges — expected: no inf/NaN relative errors; those faces excluded from relative stats, kept in absolute. → Task 2 test.
4. Faces with snappy micrometre jitter around y = 0 / z = 0 — expected: both centreline rows selected exactly once each. → Task 2 test.
5. An edited `pivots.yaml` with a user's real station-CM arm — expected: respected on rerun, not overwritten. → Task 4 test.

---

### Task 1: Case discovery and loading

**Files:**
- Create: `plumetools/plateugf/family.py`
- Create: `tests/unit/plate_family_fixtures.py` (synthetic case writer, shared by all tests)
- Test: `tests/unit/test_plateugf_family.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class PlateCase: name: str; kn: float; zd: float; standoff_m: float; size_y_m: float; size_z_m: float; time: str; leg: str; faces: pd.DataFrame; loads: pd.DataFrame; summary: dict`
    (`faces` = `cai_comparison.csv` as read; `loads` = `plate_loads.csv` as read).
  - `load_case(case_dir: Path) -> PlateCase` (raises `FamilyError` with a one-line reason).
  - `discover_cases(cases_dir: Path) -> tuple[list[PlateCase], dict[str, str]]` — cases sorted by (zd, −kn); dict = skipped name → reason.
  - `class FamilyError(RuntimeError)`.
  - Fixture: `write_case(root: Path, name: str, *, kn: float, zd: float, leg: str = "sampling", n: int = 12, cell: float = 0.5, standoff_m: float | None = None) -> Path` — a quarter plate of n×n uniform faces (plus an equal lee set with zero loads and 2 edge faces), loads from `caiplate.plate_loads` scaled by `1 + 0.1/kn` so errors are known; writes all five input files with the real column names.

- [ ] **Step 1: Write failing tests**

```python
def test_discover_sorts_and_skips(tmp_path):
    write_case(tmp_path, "Kn1_zD50", kn=1.0, zd=50)
    write_case(tmp_path, "Kn10_zD25", kn=10.0, zd=25)
    (tmp_path / "Kn0p1_zD25").mkdir()                       # running, no results
    cases, skipped = family.discover_cases(tmp_path)
    assert [c.name for c in cases] == ["Kn10_zD25", "Kn1_zD50"]
    assert "Kn0p1_zD25" in skipped and "results" in skipped["Kn0p1_zD25"]

def test_malformed_yaml_is_skipped_not_raised(tmp_path):
    d = write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25)
    (d / "results" / "cai_comparison.yaml").write_text("{: bad")
    cases, skipped = family.discover_cases(tmp_path)
    assert cases == [] and "Kn1_zD25" in skipped

def test_startup_leg_is_loaded_and_marked(tmp_path):
    write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25, leg="startup")
    (case,), _ = family.discover_cases(tmp_path)
    assert case.leg == "startup" and case.zd == 25 and case.kn == 1.0
```

- [ ] **Step 2: Run** `timeout 60 .venv/bin/python -m pytest tests/unit/test_plateugf_family.py -q` — Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** `PlateCase`, `FamilyError`, `load_case`, `discover_cases`. Kn_e from `meta.knudsen`, z/D from `meta.case_name` suffix cross-checked with `plate.standoff_m / nozzle.exit_diameter_m` (mismatch → `FamilyError`). Missing column in either CSV → `FamilyError` naming it.
- [ ] **Step 4: Run** same command — Expected: PASS.
- [ ] **Step 5: Commit** `git add plumetools/plateugf/family.py tests/unit/plate_family_fixtures.py tests/unit/test_plateugf_family.py && git commit -m "feat(plateugf): family case discovery"`

### Task 2: Lines, local errors, face errors and totals

**Files:** Modify `plumetools/plateugf/family.py`; Test `tests/unit/test_plateugf_family.py`

**Interfaces:**
- Consumes: `PlateCase`; `plumetools.cai2012ugf.family.error_stats(sim, cai, *, valid, scale, weights=None)`.
- Produces:
  - `QUANTITIES = ("p", "tau", "q")`; columns map `{"p": ("p_sim_pa","p_cai_pa"), "tau": ("tau_sim_pa","tau_cai_pa"), "q": ("q_sim_w_per_m2","q_cai_w_per_m2")}`.
  - `REL_FLOOR = 1e-3`.
  - `centre_scales(case) -> dict[str, float]` — `{"p": p_C0, "q": q_C0, "tau": τ_C,max over the face}`.
  - `line_table(case, line: str) -> pd.DataFrame`, line ∈ `("along_y", "along_z")`; columns: `case, kn, zd, leg, line, s_m, s_over_H, area_m2` and per q: `{q}_sim, {q}_cai` (normalised), `{q}_rel` (signed, NaN below floor), `{q}_abs` (signed, / scale).
  - `face_table(case) -> pd.DataFrame` — same columns with `y_over_H, z_over_H` instead of `s_*`, line = `"face"`.
  - `totals_table(cases) -> pd.DataFrame` — one row per case × region (`along_y`, `along_z`, `face`) × q, with `error_stats` keys; lines unweighted, face area-weighted.

- [ ] **Step 1: Write failing tests**

```python
def test_line_rows_selected_once_despite_jitter(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25, n=12, jitter=5e-7))
    t = family.line_table(case, "along_y")
    assert len(t) == 12 and t["s_m"].is_monotonic_increasing

def test_known_error_and_normalisation(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))
    t = family.line_table(case, "along_y")
    assert np.nanmax(np.abs(t["p_rel"] - 0.1)) < 1e-12          # sim = 1.1 * Cai
    assert t["p_cai"].iloc[0] == pytest.approx(1.0)              # p/p_C0 at the centre face
    assert t["tau_cai"].max() == pytest.approx(1.0)

def test_floor_masks_zero_shear_without_nan_in_abs(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25, zero_centre_shear=True))
    t = family.face_table(case)
    assert t["tau_rel"].isna().any() and t["tau_abs"].notna().all()
    assert np.isfinite(t["tau_rel"].dropna()).all()

def test_totals_regions_and_weighting(tmp_path):
    cases = [family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))]
    tot = family.totals_table(cases)
    assert set(tot["region"]) == {"along_y", "along_z", "face"}
    assert tot.query("quantity == 'p'")["rms_rel"].to_numpy() == pytest.approx(0.1)
```

(The fixture gains `jitter: float = 0.0` and `zero_centre_shear: bool = False` keywords here.)

- [ ] **Step 2: Run** — Expected: FAIL (AttributeError).
- [ ] **Step 3: Implement** — row selection: `abs(across) <= 0.51 * sqrt(area)` as in `post.profiles`, sorted by `along`; the centre face for p_C0/q_C0 = the face with smallest `hypot(y, z)`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `git commit -am "feat(plateugf): family lines, local and total errors"`

### Task 3: Mirroring and integrated loads

**Files:** Modify `plumetools/plateugf/family.py`; Test `tests/unit/test_plateugf_family_loads.py`

**Interfaces:**
- Produces:
  - `mirror(points: np.ndarray, forces: np.ndarray) -> tuple[np.ndarray, np.ndarray]` — (n,3),(n,3) → (4n,3),(4n,3) per the Global Constraints images.
  - `sim_forces(case, scope: str) -> tuple[points, forces, heat]` — scope `"whole"` (all faces, F = fD·A) or `"upstream"` (side == 1); heat = q·A per face.
  - `cai_forces(case) -> tuple[points, forces, heat]` — upstream faces; F_x = p_cai·A; (F_y, F_z) = τ_cai·A·(y, z)/r (0 at r = 0); points at x = H.
  - `integrated_table(cases) -> pd.DataFrame` — rows case × quantity (`Fx_N`, `Q_W`, `tau_int_N`) × scope (`whole`, `upstream`); columns `sim, cai, ratio`. Cai is the same for both scopes. `tau_int_N` = Σ|τ|·A × 4.
  - `summary_check(case) -> float` — max relative difference between the family's whole-plate F_x, Q and `plate_summary.yaml` (`force_on_plate_n[0]`, `heat_load_w`).

- [ ] **Step 1: Write failing tests**

```python
def test_mirror_quadruples_axial_and_cancels_lateral():
    p = np.array([[5.0, 1.0, 2.0]]); f = np.array([[3.0, 0.4, 0.7]])
    P, F = family.mirror(p, f)
    assert P.shape == (4, 3) and F.sum(axis=0) == pytest.approx([12.0, 0.0, 0.0])
    assert sorted(map(tuple, P[:, 1:])) == [(-1, -2), (-1, 2), (1, -2), (1, 2)]

def test_integrated_matches_plate_summary(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))
    assert family.summary_check(case) < 1e-9
    t = family.integrated_table([case]).set_index(["quantity", "scope"])
    assert t.loc[("Fx_N", "upstream"), "ratio"] == pytest.approx(1.1)
```

- [ ] **Step 2: Run** `timeout 60 .venv/bin/python -m pytest tests/unit/test_plateugf_family_loads.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement.** Sign convention verified on real data: on upstream faces `fD_x_pa == pressure_pa > 0`, `fD_y,fD_z` point outward.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `git add -A plumetools/plateugf/family.py tests/unit/test_plateugf_family_loads.py && git commit -m "feat(plateugf): mirrored integrated plate loads"`

### Task 4: Pivots, moments, centres of pressure

**Files:** Modify `plumetools/plateugf/family.py`; Test `tests/unit/test_plateugf_family_loads.py`

**Interfaces:**
- Consumes: `mirror`, `sim_forces`, `cai_forces`.
- Produces:
  - `DEFAULT_PIVOTS = {"plate_centre": {"offset_m": [0, 0, 0], "note": ...}, "wing_root": {"offset_y_half_span": -1.0, ...}, "station_cm": {"offset_y_half_span": -1.0, "extra_m": [0, -30, 0], "placeholder": True, ...}}` — offsets relative to the plate centre (H, 0, 0).
  - `load_pivots(path: Path) -> dict` — writes `DEFAULT_PIVOTS` if absent, else reads unchanged.
  - `pivot_point(case, spec: dict) -> np.ndarray` — (H, 0, 0) + `offset_m` + `offset_y_half_span`·(0, L_y/2, 0) + `extra_m`.
  - `moment(points, forces, pivot) -> np.ndarray` — Σ (r − P) × F on already-mirrored arrays.
  - `half_plate(points, forces, axis: str) -> dict` — axis `"y"` or `"z"`: over mirrored faces with coordinate > 0: `F_half_N`, `M_half_Nm` (Σ s·F_x), `s_cp_m`.
  - `moment_table(cases, pivots) -> pd.DataFrame` — rows case × item (each pivot; `half_y`, `half_z`) × source (sim whole, sim upstream, cai); columns `Mx, My, Mz` (pivots) or `F_half_N, M_half_Nm, s_cp_m, s_cp_over_H` (halves), plus `placeholder` bool.

- [ ] **Step 1: Write failing tests**

```python
def test_moment_identity_for_symmetric_load(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))
    P, F, _ = family.sim_forces(case, "whole")
    pivot = np.array([5.0, -8.0, 1.5])
    c = np.array([case.standoff_m, 0.0, 0.0])
    assert family.moment(P, F, pivot) == pytest.approx(np.cross(c - pivot, F.sum(axis=0)), abs=1e-12)
    assert family.moment(P, F, c) == pytest.approx([0, 0, 0], abs=1e-12)

def test_half_plate_centre_of_pressure_of_uniform_load():
    ys = np.array([0.5, 1.5]); pts = np.column_stack([np.full(2, 5.0), ys, np.full(2, 0.5)])
    P, F = family.mirror(pts, np.tile([1.0, 0, 0], (2, 1)))
    h = family.half_plate(P, F, "y")
    assert h["F_half_N"] == 4.0 and h["s_cp_m"] == pytest.approx(1.0)

def test_user_pivots_survive_rerun(tmp_path):
    path = tmp_path / "pivots.yaml"
    family.load_pivots(path)
    data = yaml.safe_load(path.read_text()); data["station_cm"].update(extra_m=[0, -55, 3], placeholder=False)
    path.write_text(yaml.safe_dump(data))
    assert family.load_pivots(path)["station_cm"]["extra_m"] == [0, -55, 3]
```

- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `git commit -am "feat(plateugf): plate moments about ISS pivots and half-plate centres of pressure"`

### Task 5: Outputs, metadata and CLI

**Files:** Modify `plumetools/plateugf/family.py`; Test `tests/unit/test_plateugf_family.py`

**Interfaces:**
- Produces:
  - `DEFAULT_CASES = ROOT/"cases/plate-unigas/Cases"`, `DEFAULT_OUT = ROOT/"cases/plate-unigas/results/family"`.
  - `write_outputs(cases, skipped, out_dir, *, draw: bool = True) -> list[Path]` — writes `lines.csv` (both lines, all cases), `face_error.csv`, `totals.csv`, `integrated.csv`, `moments.csv`, `pivots.yaml` (via `load_pivots`), `metadata.yaml`; calls `familyplots.draw_all` when `draw`.
  - `main(argv=None) -> int` — `python -m plumetools.plateugf.family [CASES] [OUT] [--no-figures]`; prints one line per case (Kn_e, z/D, leg, F ratio, Q ratio) and the skipped list; returns 0 even when some are skipped, 1 when none load.
  - `metadata.yaml` keys: `generated_by`, `nomenclature` (every symbol used in labels and columns, with definition and unit), `rel_floor`, `normalisation`, `pivots` (resolved per case + `placeholder`), `colours` (Kn rule, stand-off hex+marker), `cases` (name → kn, zd, time, leg, summary_check), `skipped`, `note: "Differences are reported, not judged."`

- [ ] **Step 1: Write failing tests**

```python
def test_write_outputs_files_and_metadata(tmp_path):
    for kn, zd in ((10.0, 25), (1.0, 25), (1.0, 50)):
        write_case(tmp_path / "C", f"Kn{kn:g}_zD{zd}", kn=kn, zd=zd)
    cases, skipped = family.discover_cases(tmp_path / "C")
    family.write_outputs(cases, skipped, tmp_path / "out", draw=False)
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"lines.csv", "face_error.csv", "totals.csv", "integrated.csv",
            "moments.csv", "pivots.yaml", "metadata.yaml"} <= names
    meta = yaml.safe_load((tmp_path / "out" / "metadata.yaml").read_text())
    assert {"p", "tau", "q", "s_over_H", "s_cp_over_H"} <= set(meta["nomenclature"])
    assert meta["pivots"]["station_cm"]["placeholder"] is True

def test_main_returns_1_when_nothing_loads(tmp_path):
    (tmp_path / "C").mkdir()
    assert family.main([str(tmp_path / "C"), str(tmp_path / "out"), "--no-figures"]) == 1
```

- [ ] **Step 2–4:** run (FAIL), implement, run (PASS) with `timeout 60 .venv/bin/python -m pytest tests/unit/test_plateugf_family*.py -q`.
- [ ] **Step 5: Commit** `git commit -am "feat(plateugf): family outputs, metadata and CLI"`

### Task 6: Figures

**Files:**
- Create: `plumetools/plateugf/familyplots.py`
- Test: `tests/unit/test_plateugf_familyplots.py`

**Interfaces:**
- Consumes: tables from Tasks 2–5; `cai2012ugf.familyplots.kn_colour, kn_text, _save, KN_LABEL`.
- Produces:
  - `STANDOFF_STYLE = {25: ("#0072B2", "o"), 50: ("#009E73", "s"), 100: ("#D55E00", "^")}`; `standoff_style(zd) -> tuple[str, str]` (unknown z/D → grey `#7f7f7f`, marker `D`).
  - `draw_all(lines, faces, totals, integrated, moments, out_dir) -> list[Path]`, figures per spec "Figures":
    set 1 per z/D present: `zD<h>_profiles_along_y|z`, `zD<h>_error_along_y|z`, `zD<h>_face_error`;
    set 2 per Kn_e present: `Kn<tag>_profiles_along_y|z`, `Kn<tag>_error_along_y|z` (tag as case names, e.g. `Kn0p01`);
    family: `total_error_lines`, `total_error_face`, `integrated_ratio`, `moments`.
  - Profiles: 3 panels (p, τ, q), x = s/H, sim solid+marker, Cai dashed same colour; error figures: signed ε with a zero line; face error: rows Kn_e × columns p/τ/q, `RdBu_r`, symmetric limits at the 98th percentile of |ε| (saturating colour bar), grey for floored faces.
  - Hollow markers (`markerfacecolor="none"`) for `leg != "sampling"`.

- [ ] **Step 1: Write failing tests**

```python
def test_colour_sets_are_disjoint():
    kn_rgbs = {mcolors.to_hex(familyplots.kn_colour(k)) for k in (100, 10, 1, .1, .01, 1e-3, 1e-4)}
    assert not kn_rgbs & {c for c, _ in familyplots.STANDOFF_STYLE.values()}

def test_draw_all_counts(tmp_path):
    tables = build_tables(tmp_path, [(10.0, 25), (1.0, 25), (1.0, 50), (1.0, 100)])
    paths = familyplots.draw_all(*tables, tmp_path / "out")
    stems = {p.stem for p in paths}
    # set 1: 3 z/D x 5; set 2: 2 Kn x 4; family: 4
    assert len(stems) == 15 + 8 + 4 and {p.suffix for p in paths} == {".png", ".pdf"}

def test_single_standoff_kn_still_draws(tmp_path):
    tables = build_tables(tmp_path, [(10.0, 25)])
    assert len(familyplots.draw_all(*tables, tmp_path / "out")) == 2 * (5 + 4 + 4)
```

(`build_tables` lives in `plate_family_fixtures.py`: writes cases, discovers, returns the five tables in `draw_all` order.)

- [ ] **Step 2–4:** run (FAIL), implement, run (PASS): `timeout 120 .venv/bin/python -m pytest tests/unit/test_plateugf_familyplots.py -q`.
- [ ] **Step 5: Commit** `git add plumetools/plateugf/familyplots.py tests/unit/test_plateugf_familyplots.py tests/unit/plate_family_fixtures.py && git commit -m "feat(plateugf): family figures by stand-off and by Kn_e"`

### Task 7: Run on the real sweep and check

**Files:** none new (outputs under `cases/plate-unigas/results/family/`, not committed except `pivots.yaml` if the user wants it tracked).

- [ ] **Step 1:** Full unit suite: `timeout 300 .venv/bin/python -m pytest tests/unit -q` — Expected: all pass (new + existing).
- [ ] **Step 2:** `timeout 60 .venv/bin/python -m plumetools.plateugf.family` — Expected: ≥ 14 cases loaded, running/unmeshed ones listed as skipped, exit 0.
- [ ] **Step 3:** Check `metadata.yaml` `summary_check` < 1e-9 for every case, and `moments.csv` `plate_centre` |M| ≤ 1e-9·F·L_y.
- [ ] **Step 4:** Look at `zD25_profiles_along_y.png`, `Kn1_profiles_along_y.png`, `zD50_face_error.png`, `integrated_ratio.png`, `moments.png`: legends outside panels, colours as specified, Cai curves visible per case.
- [ ] **Step 5:** Commit any fixes; report the family table to the user.
