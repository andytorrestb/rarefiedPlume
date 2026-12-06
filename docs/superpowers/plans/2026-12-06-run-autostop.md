# Run auto-stop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each plate-diagnostics run ends its startup leg once its monitored series have settled, and ends its sampling leg once every sampled mean is within 0.5 %, with today's leg lengths as hard caps.

**Architecture:** A pure Python check (`plumetools/plateugf/autostop.py`) decides from `history.dat`; a CLI (`python -m plumetools.plateugf autostop check|apply`) wraps it; `Allrun` runs it from a watcher beside the rebalance watcher, stops the solver with `stopAt writeNow`, and `apply` rewrites the leg controlDicts and the averaging start so every existing reader (`run_window`, `resume-plan`, `finished`, `diagnostics compare`) sees the shortened run.

**Tech Stack:** Python 3 (numpy, pandas, PyYAML), bash, OpenFOAM `foamDictionary`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-06-run-autostop-design.md`

## Global Constraints

- Scope: `cases/plate-diagnostics` only; `plate-unigas` and `cai2012-unigas` cases and Allruns are not changed.
- No solver change, no rebuild (diagnostics build `8ba0451`).
- `diagstats.steady` / `batch_means` / `mser5` unchanged.
- Defaults: `precision 0.005` (2 SEM / |mean|), `min_startup_plate_transits 2.0`, `settled_window_plate_transits 1.0`, `min_sampling_plate_transits 3.0`, `check_minutes 10`, `consecutive 2`, `enabled true`.
- Plate transit = plate stand-off / exit speed (as `diagnostics.compare`'s `t_transit`); a twin uses its `twin_of`'s stand-off (`standoff_over_D` × exit diameter).
- Plate series: `Fx`, `ShearAbsUp`, `Q`, `MHalfY` with `loads_history`'s factors. Twin series: `nParcels`, and backflow rate `mBackflow / dt`.
- Never rewrite a dictionary the solver may re-read in place: write `<file>.autostop`, then `os.replace`.
- Off switches: case.yaml `autostop.enabled: false`, or a file `NO_AUTOSTOP` in the case.
- Job/login rules: nothing over ~1 min on the login node; jobs via `msub`; never rebuild while jobs run; edit a running script only via write-new + `mv`.

## Review Focus

1. **A resubmission after an auto-stop** (walltime or a crash right after the write): `resume-plan` must plan the sampling leg from t_s, not re-run the startup; `apply` must be idempotent (a second `apply` on an already-applied case changes nothing). → Task 2 test `test_apply_is_idempotent`, Task 4 test `test_resubmit_after_startup_stop_runs_sampling`.
2. **A history with too few rows** (fresh start, or the first minutes of a resumed leg; segment directories with only a header) → `check` returns continue, never raises. → Task 1 `test_short_history_continues`.
3. **A stop write that is not complete on every rank** when the solver ends (killed during the write): `apply` must use the newest *complete* time (`scan(case).latest`), and refuse to rewrite (exit 2, logged) if it is not after the previous averaging start's leg start. → Task 2 `test_apply_uses_newest_complete_time`.
4. **Rebalance and auto-stop in the same pass:** both markers present → auto-stop handled, no re-split. → Task 4 `test_autostop_wins_over_rebalance`.
5. **A noisy series whose mean is ~0** (e.g. a near-zero `MHalfY` component or twin backflow at Kn100): relative precision is undefined → that series uses an absolute floor: precision is met when 2 SEM ≤ `precision × max(|mean|, floor)` with `floor` = 1e-3 × the series' peak |batch mean|. → Task 1 `test_zero_mean_series_uses_floor`.

---

### Task 1: The check — `autostop.py`

**Files:**
- Create: `plumetools/plateugf/autostop.py`
- Test: `tests/unit/test_plateugf_autostop.py`

**Interfaces:**
- Consumes: `diagio.read_history(case_dir) -> pd.DataFrame`, `diagio.symmetry_multiplicity(case_dir) -> int`, `diagstats.steady`, `diagstats.batch_means`, `diagnostics.LOADS`, `diagnostics._exit(case_dir)["speed"]`.
- Produces:
  - `@dataclass(frozen=True) class Config: enabled: bool; precision: float; min_startup_plate_transits: float; settled_window_plate_transits: float; min_sampling_plate_transits: float; check_minutes: float; consecutive: int` and `load_config(case_dir: Path) -> Config` (case.yaml `autostop`, defaults above when absent; `NO_AUTOSTOP` file forces `enabled=False`).
  - `plate_transit_s(case_dir: Path) -> float`
  - `monitored(history: pd.DataFrame, case_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]` — name → (t, dt, y).
  - `@dataclass class Verdict: ok: bool; reason: str; numbers: dict`
  - `startup_verdict(series, now: float, t_plate: float, cfg: Config) -> Verdict`
  - `sampling_verdict(series, t_s: float, now: float, t_plate: float, cfg: Config) -> Verdict`

- [ ] **Step 1: Write the failing tests** (synthetic series: t on a uniform step 1e-6 s, t_plate = 1e-3 s so a plate transit is 1000 steps)

```python
def test_step_then_noise_settles_after_minimum():      # y = 1 + exp(-t/0.3 ms) + N(0, 0.01)
    v = autostop.startup_verdict(series, now=t[-1], t_plate=1e-3, cfg=DEFAULTS)   # 4 transits of data
    assert v.ok and v.numbers["Fx"]["settle_t"] < 2e-3
def test_never_before_min_startup():                   # same signal, only 1.5 transits of data
    assert not autostop.startup_verdict(...).ok and "min_startup" in v.reason
def test_linear_drift_never_settles():                 # y = 1 + 50 t + noise, 6 transits
    assert not autostop.startup_verdict(...).ok
def test_halves_disagree_blocks_stop():                # settled, then a 2 % step in the last half-transit
    assert not v.ok and "halves" in v.reason
def test_sampling_precise_after_minimum():             # stationary noise, 0.1 % rel SEM, 3.5 transits after t_s
    assert autostop.sampling_verdict(series, t_s, now, 1e-3, DEFAULTS).ok
def test_sampling_never_before_min_sampling():         # same, 2.9 transits after t_s
    assert not v.ok and "min_sampling" in v.reason
def test_sampling_imprecise_continues():               # 5 % noise, few steps: 2 SEM / mean > 0.5 %
    assert not v.ok and v.numbers["Fx"]["rel2sem"] > 0.005
def test_short_history_continues():                    # 30 rows; and an empty frame
    assert not v.ok   # no exception
def test_zero_mean_series_uses_floor():                # MHalfY ~ N(0, 1e-6) beside Fx ~ 1
    assert autostop.sampling_verdict(...).ok
def test_monitored_plate_and_twin(tmp_path):           # case.yaml plate vs plate: null + a history frame
    assert set(plate_series) == {"Fx", "ShearAbsUp", "Q", "MHalfY"}
    assert set(twin_series) == {"nParcels", "backflow"}
def test_load_config_defaults_and_off_switch(tmp_path):
    assert autostop.load_config(case).precision == 0.005
    (case / "NO_AUTOSTOP").touch(); assert not autostop.load_config(case).enabled
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest -q tests/unit/test_plateugf_autostop.py`
Expected: FAIL (`ModuleNotFoundError: plumetools.plateugf.autostop`)

- [ ] **Step 3: Implement `autostop.py`**

Startup rule, per series, on rows with t ≤ now: `steady(t, dt, y)` without `no_settle`; `now − settle_t ≥ settled_window_plate_transits × t_plate`; halves test on (settle_t, now]: |m₁ − m₂| ≤ 3·√(sem₁² + sem₂²) with each half's `batch_means(..., n_batches=10)`; and `now ≥ min_startup_plate_transits × t_plate`. Sampling rule: `now − t_s ≥ min_sampling_plate_transits × t_plate`; per series `batch_means(t, dt, y, t_s, 20)` with `n ≥ 20`; `2·sem ≤ precision·max(|mean|, floor)` (Review Focus 5). `numbers` holds per series `settle_t`, `mean`, `sem`, `rel2sem`, `n`. Consecutive passes are NOT counted here (Task 2).

- [ ] **Step 4: Run to verify they pass** — same command, Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add plumetools/plateugf/autostop.py tests/unit/test_plateugf_autostop.py
git commit -m "feat(autostop): settled / precise verdicts on the per-step history"
```

### Task 2: CLI `autostop check` / `autostop apply`

**Files:**
- Modify: `plumetools/plateugf/autostop.py` (add `check_case`, `apply_case`, `main`)
- Modify: `plumetools/plateugf/workflow.py` (`build_parser`/`main`: an `autostop` step that forwards to `autostop.main(argv[1:])`, as the old `transient` forwarding did)
- Test: `tests/unit/test_plateugf_autostop.py`

**Interfaces:**
- Consumes: Task 1; `workflow.run_window(case_dir) -> (average_start_s, end_time_s)`; `workflow.scan(case_dir).latest -> (time_str, ...) | None`.
- Produces:
  - `check_case(case_dir: Path, leg: str, now: float | None = None) -> Verdict` — `leg` ∈ {`startup`, `sampling`}; `now` default = last history row's t; keeps the consecutive-pass count in `.autostop-state.json` (`{"leg": ..., "passes": n}`; reset when the leg or a failing verdict changes it); returns `ok` only at `passes ≥ consecutive`; on ok writes `.autostop-<leg>` (JSON: leg, t, reason, numbers).
  - `apply_case(case_dir: Path) -> str | None` — if `.autostop-startup`: with t_s = newest complete time: `controlDict.startup endTime t_s`, `controlDict.sampling endTime t_s + (old end − old average_start)`, `fieldPropertiesDict` first `resetAtOutputUntilTime` → t_s; if `.autostop-sampling`: `controlDict.sampling endTime` = newest complete time. Each file via `<file>.autostop` + `os.replace`; appends one line to `autostop.log` (`<iso time> leg=… t=… old=… new=… reason=…`); renames the marker to `.autostop-<leg>.applied`. Returns a one-line summary or None when no marker.
  - CLI: `python -m plumetools.plateugf autostop check <case> --leg L` → exit 0 = stop, 1 = continue, 2 = cannot decide (message); `... autostop apply <case>` → exit 0 (applied or nothing to do), 2 = refused; `... autostop status <case>` prints `autostop.log`.

- [ ] **Step 1: Write the failing tests** (a generated plate-diagnostics case in `tmp_path` via `generation.generate(study, only=["Kn100_zD25"], estimate=False)` with its controlDicts written as `Allmesh --dict-only` would — reuse the fixture `test_plateugf_diaggen.py` uses; a synthetic `postProcessing/plateDiagnostics/0/history.dat` in the v2 format; fake time dirs `<t>/` complete for `scan`)

```python
def test_check_needs_two_consecutive_passes(case):
    assert autostop.check_case(case, "startup").ok is False      # first pass
    assert autostop.check_case(case, "startup").ok is True       # second pass
    assert json.loads((case / ".autostop-startup").read_text())["leg"] == "startup"
def test_failing_check_resets_count(case): ...                   # pass, fail, pass -> not ok
def test_apply_startup_rewrites_window(case):                    # newest complete time 0.03
    autostop.apply_case(case)
    assert workflow.run_window(case) == pytest.approx((0.03, 0.03 + (END - AVG)))
    assert "resetAtOutputUntilTime      0.03;" in (case / "system/fieldPropertiesDict").read_text()
    assert "leg=startup" in (case / "autostop.log").read_text()
def test_apply_sampling_makes_finished(case): ...                # then workflow.finished(case) is True
def test_apply_is_idempotent(case): ...                          # second apply: no file changes, returns None
def test_apply_uses_newest_complete_time(case): ...              # an incomplete newer time dir is ignored
def test_cli_exit_codes(case): ...                               # check -> 1 then 0; apply -> 0
```

- [ ] **Step 2: Run to verify they fail** — `.venv/bin/python -m pytest -q tests/unit/test_plateugf_autostop.py -k "check or apply or cli"`; Expected: FAIL (`AttributeError: check_case`).

- [ ] **Step 3: Implement** `check_case`, `apply_case`, `main` and the `workflow` forwarding. Edit only the first `resetAtOutputUntilTime` (the running-mean entry); the window entry stays.

- [ ] **Step 4: Run to verify they pass** — same command plus `tests/unit/test_plateugf_workflow.py`; Expected: PASS (except the known stale `test_check_build_mismatch_reports`).

- [ ] **Step 5: Commit** — `git commit -m "feat(autostop): check/apply CLI rewriting the leg window"`

### Task 3: Configuration through the generator

**Files:**
- Modify: `cases/plate-diagnostics/study.yaml` (an `autostop:` block with the Global Constraints defaults, commented)
- Modify: `plumetools/plateugf/generation.py` (`_with_twins`: copy `study["autostop"]` into every `cfg["autostop"]`, twins included)
- Test: `tests/unit/test_plateugf_diaggen.py`

**Interfaces:** Produces: `case.yaml` top-level `autostop:` mapping read by `autostop.load_config`.

- [ ] **Step 1: Failing test** `test_autostop_block_copied_to_every_case(generated)`: every `Cases/*/case.yaml` has `autostop.precision == 0.005` and `autostop.min_sampling_plate_transits == 3.0`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest -q tests/unit/test_plateugf_diaggen.py` — Expected: FAIL (KeyError `autostop`).
- [ ] **Step 3: Implement** the copy and the study block.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(plate-diagnostics): autostop settings from study.yaml"`

### Task 4: Allrun watcher and apply

**Files:**
- Modify: `cases/plate-diagnostics/baseCase/Allrun`
- Test: `tests/unit/test_allrun_autostop.py` (new; reuses the stub tools and `Family` helpers of `tests/unit/test_allrun_rebalance.py` — import them, do not copy)

**Interfaces:** Consumes Task 2's CLI (`autostop check|apply`, exit codes) and Task 3's `case.yaml` block.

- [ ] **Step 1: Failing tests** (plate-diagnostics family; stub plan `stop:…` for the leg that auto-stops; a settled synthetic `history.dat` placed before the run; `AUTOSTOP_CHECK_S=1` env override of the cadence for tests)

```python
def test_startup_autostop_moves_window_and_runs_sampling(run): # solver calls: startup(stopped), sampling(end)
    assert run.solver_calls == ["startup", "sampling"]
    assert "leg=startup" in run.case_file("autostop.log")
def test_sampling_autostop_finishes_run(run): ...               # finished passes; reconstruct/convert ran
def test_no_autostop_file_disables(run): ...                    # NO_AUTOSTOP: no check calls, legs run to endTime
def test_autostop_wins_over_rebalance(run): ...                 # both markers: no resplit logged
def test_resubmit_after_startup_stop_runs_sampling(run): ...    # second Allrun: resume-plan -> sampling from t_s
def test_check_error_never_stops_run(run): ...                  # check exits 2 every time: legs run to endTime
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest -q tests/unit/test_allrun_autostop.py` — Expected: FAIL.
- [ ] **Step 3: Implement** in `Allrun`: factor the rebalance watcher's copy → `foamDictionary -entry stopAt -set writeNow` → rename into `request_stop <marker> <message>`; add `start_autostop_watcher` (loop: sleep `${AUTOSTOP_CHECK_S:-check_minutes×60}`, `$PYTHON -m plumetools.plateugf autostop check . --leg $LEG`; exit 0 → `request_stop`, end loop; 1 → continue; 2 → log once, continue) started with every leg's solver unless disabled, stopped with `stop_watcher`; after the solver returns and the watchers are stopped, `$PYTHON -m plumetools.plateugf autostop apply .` (exit 2 → `die`), before the rebalance handling, and skip the re-split when an auto-stop was applied. Header comment: a paragraph "Auto-stop" beside "Rebalancing".
- [ ] **Step 4: Run** the new tests and `tests/unit/test_allrun_rebalance.py tests/unit/test_allrun_restart.py` — Expected: PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(plate-diagnostics Allrun): auto-stop watcher and window rewrite"`

### Task 5: Replay on the recorded histories (depends only on Task 1: run it right after Task 1 so a bad rule is caught before Tasks 2–4)

**Files:**
- Modify: `plumetools/plateugf/autostop.py` (`replay(case_dir: Path, every_steps: int) -> dict`; CLI `autostop replay <case> [--every-steps N]`, default N from the run's steps per 10 min of wall clock in `log.uniGasFoam` `ClockTime`)
- Test: `tests/unit/test_plateugf_autostop.py` (`test_replay_on_synthetic_matches_verdicts`)

**Interfaces:** `replay` returns `{"t_startup_stop", "t_sampling_stop", "plate_transits_saved", "mean_vs_full": {series: rel diff}, "full_settle_t": {series: t}}`.

- [ ] **Step 1–4:** test, fail, implement (walk the history in `every_steps` strides, apply the startup then sampling verdicts with the consecutive rule; compare the sampled mean over (t_startup_stop, t_sampling_stop] with `loads_history`'s full-run steady mean), pass.
- [ ] **Step 5: Run the replay** in a `shortq` job on every recorded history (`.claude/worktrees/plate-diagnostics/cases/plate-diagnostics/Cases/{Kn100,Kn0p01}_{zD25,free}`, the `.v1` copies, and `cases/plate-diagnostics/Cases/Kn100_{zD25,free}`). Expected, for every case: `t_startup_stop` ≥ every series' `full_settle_t`; |`mean_vs_full`| ≤ 0.005; record the transits saved. A failure goes back to Task 1's rule before any live test.
- [ ] **Step 6:** write the table into the spec as §7 "Replay results"; commit.

### Task 6: Outputs that report it

**Files:**
- Modify: `plumetools/plateugf/diagnostics.py` (`compare`: `summary["autostop"]` = parsed `autostop.log` of each case, `[]` when absent)
- Modify: `cases/cai2012-unigas/runSweep.sh` (twin done log line without `results/`; write via `.new` + `mv`)
- Modify: `cases/plate-diagnostics/README.md` (an "Auto-stop" section: rules, defaults, `NO_AUTOSTOP`, `autostop.log`, `autostop status`)
- Test: `tests/unit/test_plateugf_diagnostics.py`, `tests/unit/test_runsweep.py`

- [ ] **Step 1–4:** tests `test_summary_carries_autostop_decisions`, `test_twin_done_log_names_no_results`; fail; implement; pass.
- [ ] **Step 5: Commit.**

### Task 7: Regenerate and test live

- [ ] **Step 1:** `python generate_cases.py --no-estimate` in `cases/plate-diagnostics`; check every `Cases/*/Allrun` equals `baseCase/Allrun` and every `case.yaml` has `autostop`. Commit the regenerated cases.
- [ ] **Step 2:** smoke run: `msub -v TEST=autostop,CASES=Kn100_zD25 runSolverTest.sh` (add a `TEST=autostop` branch: a `Tests/` copy whose `case.yaml` `autostop` uses `min_startup_plate_transits 0.5`, `min_sampling_plate_transits 0.5`, `check_minutes 1`; run Allrun; then `autostop status`, `finished`, `Allpost`). Expected: both legs auto-stop, `finished` passes, `Allpost` completes.
- [ ] **Step 3:** the Kn100 pair through the submitter: move `sweep/diag/Kn100_*.state` and `compare-Kn100.state` to `sweep/diag/pre-autostop/`, `./Allclean` both cases, start `SWEEP_PLATE_CASES="Kn100_free Kn100_zD25" PLATE=../plate-diagnostics PLATE_STATE=diag nohup setsid bash runSweep.sh …`. Expected: both runs show two auto-stop lines in `autostop.log`, the compare passes A0/A1/A4/A5, and `sweep complete` is logged.
- [ ] **Step 4:** report run lengths vs the 2026-12-05 Kn100 runs; the full sweep is started only on the owner's word.
