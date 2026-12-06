# Plate Loads vs Time Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show, per diagnostic run and across Kn, that the plate loads reached a steady state and how many transits it took.

**Architecture:** A small pure module `plumetools/plateugf/loadstime.py` (running mean, convergence time, family loader) feeds two new figures in `diagplots.py`; `diagnostics.compare` writes the per-case figure and the new CSV/JSON columns, `spherefamily.write` the family figure. Settling detection (`diagstats.steady`) is unchanged.

**Tech Stack:** Python 3, numpy, pandas, matplotlib (Agg), pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-loads-vs-time-design.md`

## Global Constraints

- Settling detection unchanged; the figure's numbers are `summary.json`'s.
- matplotlib only; every figure PNG + PDF via `diagplots._save`; `figures=False` skips figures, not CSV/JSON.
- Loads: `diagnostics.LOADS` = Fx, ShearAbsUp, Q, MHalfY (same factors as `loads_history`).
- Old results without the new columns: the family figure skips that case with a printed note.
- VEGA: jobs with msub only; nothing over ~1 min on the login node (focused pytest files are fine); venv python `/scratch/torresfa/OpenFOAM/rarefiedPlume/.venv/bin/python` with `PYTHONPATH=<worktree>`.

## Review Focus

- A load flagged `few_batches` (sem NaN): `converged_t` NaN, no band, the figure still draws.
- A history shorter than one block interval / a settle time after the last block: running mean all NaN, no crash.
- Cai reference missing (unit fixtures, `cai=False`): no dashed line, no crash.
- Transit unknown (no exit state): per-case figure has no top axis; family figure skips that case with a note.
- Family with one case only, or a case dir with summary.json but no `running_mean` column.

---

### Task 1: Running mean, convergence time, compare's CSV/JSON

**Files:**
- Create: `plumetools/plateugf/loadstime.py`
- Modify: `plumetools/plateugf/diagnostics.py` (`compare`: binned loop ~L667, `summary` dict)
- Test: `tests/unit/test_plateugf_loadstime.py`

**Interfaces:**
- Produces:
  - `loadstime.running_mean(t, dt, y, t0: float, at) -> np.ndarray` — Δt-weighted cumulative mean of the steps with `t > t0`, evaluated at each time in `at` (steps with `t <= at`); NaN where `at <= t0` or no step yet. The value at `at >= t[-1]` equals `diagstats.batch_means(t, dt, y, t0, n)["mean"]`.
  - `loadstime.converged_t(t_end, running, mean, sem, k=2.0) -> float` — the earliest `t_end[i]` such that every finite `running[j]`, j ≥ i, satisfies `|running[j]-mean| <= k*sem`; NaN if `sem` or `mean` is not finite or no finite running value.
  - `history_binned.csv` gains column `running_mean` (per load, `t0 = settle_t` of that load, evaluated at `t_end`).
  - `summary.json`: `loads.<load>.converged_t`; `window.t_transit` (= plate stand-off / exit speed, `None` when either is unavailable).

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_plateugf_loadstime.py`:
  - `test_running_mean_matches_batch_mean`: t = 0.01·(1..1000), dt = 0.01, y = 1 + 0.1·sin(t); `running_mean(t, dt, y, 2.0, [t[-1]])[0] == approx(diagstats.batch_means(t, dt, y, 2.0, 10)["mean"], rel=1e-12)`.
  - `test_running_mean_nan_before_t0`: same series, `at=[1.0, 2.0, 2.5]` → first two NaN, third = mean of y over 2.0 < t ≤ 2.5.
  - `test_converged_t_step`: t_end = 1..10, running = [5,4,3,1.05,0.97,1.01,1,1,1,1], mean 1, sem 0.025 → `converged_t == 4.0` (|1.05−1| = 0.05 ≤ 0.05).
  - `test_converged_t_nan_sem`: sem NaN → NaN.
  - `test_compare_writes_running_and_converged` (reuse `_pair` from `tests.unit.test_plateugf_diagplots`): after `diagnostics.compare(free, plate, out, cai=False, fields=False, figures=False)`, `history_binned.csv` has `running_mean`, its last finite value per load equals `summary["loads"][load]["mean"]` (rel 1e-9), every load has key `converged_t`, and `summary["window"]` has key `t_transit`.

- [ ] **Step 2: Run, expect FAIL** — `PYTHONPATH=. $PY -m pytest tests/unit/test_plateugf_loadstime.py -q -p no:cacheprovider` → ModuleNotFoundError / KeyError.

- [ ] **Step 3: Implement** `running_mean` (cumsum of dt·y and dt over `t > t0`, `np.searchsorted(t, at, side="right")`), `converged_t`; in `compare`, add `running_mean` to each load's binned frame (`t0 = history[column]["settle_t"]`, same `factor`), add `converged_t` to `summary["loads"]` (computed before the summary dict, so build binned before it), and `t_transit` from `_plate_tuple(plate_dir)[0] / _exit(free_dir)["speed"]` inside `try/except Exception: None`.

- [ ] **Step 4: Run, expect PASS**; also `tests/unit/test_plateugf_diagplots.py tests/unit/test_plateugf_diagnostics.py` stay green.

- [ ] **Step 5: Commit** `feat(plateugf): running mean and convergence time of the plate loads`.

### Task 2: Per-case `loads-vs-time` figure

**Files:**
- Modify: `plumetools/plateugf/diagplots.py` (new `loads_vs_time`, module docstring figure list), `plumetools/plateugf/diagnostics.py` (`compare` figures block)
- Test: `tests/unit/test_plateugf_loadstime.py`

**Interfaces:**
- Consumes: Task 1's `history_binned` frame (columns t_start, t_end, sum_dt, mean, load, running_mean) and `summary` dict.
- Produces: `diagplots.loads_vs_time(binned: pd.DataFrame, summary: dict, out: Path) -> Path`. Layout: 4 rows (LOADS order) × 2 columns, `sharex=True`.
  - Left: block mean (thin, plate colour), running mean (thick), `axvspan` before `window.average_start_plate` (grey, "startup"), `axvline` at `settle_t` (dotted), `axhspan(mean ± 2 sem)` from settle_t when sem finite, Cai dashed black when present — `Q`: `heat_budget.Q_cai`, `ShearAbsUp`: `shear.shear_abs_cai`, `MHalfY`: `spanwise.y.M_half_cai`, Fx: none; load flags as panel text.
  - Right: `|running/mean − 1|` on log y (floor 1e-6), `axhline(2 sem/|mean|)`, `axvline(converged_t)` when finite.
  - Top secondary x axis in t/t_transit on the top row when `window.t_transit` is finite.
  - `compare` calls it when `figures` → `out_dir/"loads-vs-time.png"`.

- [ ] **Step 1: Failing tests:**
  - `test_loads_vs_time_written`: `compare(..., cai=False, fields=False)` on `_pair` writes `loads-vs-time.png` and `.pdf` (size > 0).
  - `test_loads_vs_time_layout` (monkeypatch `diagplots._save` to capture the fig, call `loads_vs_time` on the compare outputs read back): 8 data axes; right-column axes have `get_yscale() == "log"`.
  - `test_loads_vs_time_nan_sem`: set every load's `sem` to NaN and `converged_t` to NaN in the summary dict → still returns a path, no exception.
- [ ] **Step 2: Run, expect FAIL** (AttributeError: no `loads_vs_time`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS** (whole file + `test_plateugf_diagplots.py`).
- [ ] **Step 5: Commit** `feat(plateugf): loads-vs-time figure per diagnostic pair`.

### Task 3: Family figure `loads-time-family`

**Files:**
- Modify: `plumetools/plateugf/loadstime.py` (`load_family`), `plumetools/plateugf/diagplots.py` (`loads_time_family`), `plumetools/plateugf/spherefamily.py` (`write`)
- Test: `tests/unit/test_plateugf_loadstime.py`

**Interfaces:**
- Consumes: per Kn dir `summary.json` (loads.*.mean, window.t_transit) and `history_binned.csv` with `running_mean`.
- Produces:
  - `loadstime.load_family(results_dir: Path) -> dict[str, dict]` — `Kn*` dirs (pattern as `spherefamily.load`, ordered by `spherefamily.kn_value`) with both files, a `running_mean` column and a finite `t_transit`: `{"kn": float, "binned": DataFrame, "summary": dict}`; others skipped with a printed note naming the dir and the reason.
  - `diagplots.loads_time_family(cases: dict, out: Path) -> Path | None` — one row per load, one curve per Kn (block mean / steady mean vs t_end / t_transit), horizontal line at 1; None when `cases` is empty.
  - `spherefamily.write` also calls `diagplots.loads_time_family(loadstime.load_family(results_dir), out_dir / "loads-time-family.png")`.
- [ ] **Step 1: Failing tests** (build case dirs by running `compare` on two `_pair`s copied to `Kn100`, `Kn0p01`, then patch `t_transit` into each summary since fixtures have no exit state):
  - `test_load_family_orders_and_skips`: Kn0p01 before Kn100; a third dir `Kn1` with summary but `history_binned.csv` lacking `running_mean` is skipped and named in stdout; a dir with `t_transit` null is skipped with a note.
  - `test_loads_time_family_written`: returns path; PNG + PDF exist; 4 axes.
  - `test_loads_time_family_none`: `{}` → None.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS** (+ `test_plateugf_spherefamily.py`).
- [ ] **Step 5: Commit** `feat(plateugf): loads-time-family across Kn`.

### Task 4: README, real data, report

**Files:**
- Modify: `cases/plate-diagnostics/README.md` (outputs table: `loads-vs-time`, `loads-time-family`, `running_mean`, `converged_t`, `t_transit`), `cases/plate-diagnostics/results/pilot-acceptance.md` (short "Loads vs time" section: settle_t, converged_t, in s and transits, per load per Kn)
- Results: `cases/plate-diagnostics/results/diagnostics/{Kn100,Kn0p01}/loads-vs-time.*`, `family/loads-time-family.*`, `summary.json`s

- [ ] **Step 1:** `cd cases/plate-diagnostics && msub runCompare.sh` (shortq is enough if runCompare's header allows; otherwise as written). Expected: job exits 0, both pairs + family.
- [ ] **Step 2:** Read both `loads-vs-time.png` and `loads-time-family.png`; check the last running-mean value equals summary mean and `converged_t` ≥ `settle_t` for every load.
- [ ] **Step 3:** Write the README rows and the report section from the real numbers.
- [ ] **Step 4:** Plate-diagnostics test set: `PYTHONPATH=. $PY -m pytest tests/unit -q -p no:cacheprovider -k "plateugf or loadstime"` with the two known pre-existing failures deselected (`test_plateugf_familyplots.py::test_single_case_still_draws`, `test_plateugf_workflow.py::test_check_build_mismatch_reports`) — via a job if it exceeds ~1 min on the login node.
- [ ] **Step 5: Commit** `docs(plate-diagnostics): loads vs time — figures and convergence times`.
