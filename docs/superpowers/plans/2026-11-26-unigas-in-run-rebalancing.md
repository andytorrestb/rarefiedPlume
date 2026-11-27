# uniGas in-run rebalancing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every 24 h of wall clock, inside the same PBS job, stop uniGasFoam
cleanly, re-split the case by the measured particles per cell, and continue.
This applies through the startup leg and once at the start of the sampling
leg, for the Cai and the plate families.

**Architecture:**
- **Python** (one new module, `plumetools/cai2012ugf/rebalance.py`, with a
  CLI) does every decision and file operation: per-rank counts, imbalance,
  averaging check, measured weights, the scotch dict, cleanup, the
  `rebalance.log` line.
- **Each family's `Allrun`** gains a small shell block: a wall-clock watcher
  that sets `stopAt writeNow`, a refit of `writeInterval` on startup resumes,
  and a call to the re-split sequence before the solver relaunches.
- **Everything is opt-in** through `REBALANCE_HOURS`, and existing behaviour
  is unchanged without it.

**Tech Stack:** bash, Python 3 (numpy, pytest), OpenFOAM v2512
(`reconstructPar`, `decomposePar`, `foamDictionary`), Torque/Moab (`msub`,
`qstat -f`, `mjobctl`/`canceljob`).

**Spec:** `docs/superpowers/specs/2026-11-26-unigas-in-run-rebalancing-design.md`

## Global Constraints

- **Never touch running jobs** 84145 (Cai Kn0p001), 84375 and 84386 (plate
  Kn0p001_zD25/zD50). Never edit or replace `Cases/<running case>/Allrun`.
- **Existing `plumetools` functions and CLI behaviour stay unchanged.** New
  code goes in new modules and subcommands only.
- **No uniGasFoam rebuild.**
- **Submit with `msub`.** Nothing over about 1 min on the login node: run
  single new test files there, and the full suite through a job. At most
  4 jobs per user (running ones count), and at most 6 nodes per user.
- **Starting values:** re-split only if busiest ÷ mean − 1 ≥ **0.5** and
  walltime left ≥ **7200 s**. `CELL_COST` stays **1.0**. Period:
  `REBALANCE_HOURS=24`.
- **Averaging check:** every `processor*/<t>/uniform/volFieldsMethod_*` must
  show `nTimeSteps 0` and `timeCounter 0`, or no re-split.
- **Failure marker:** `REBALANCE_FAILED` in the case directory. `Allrun`
  refuses to start while it exists.
- **Python on VEGA:** source `cases/cai2012-unigas/hpc_env.sh` first (it puts
  `.venv/bin/python` on PATH).

## Review Focus

1. **A rank holding no particles at all.** It has no
   `lagrangian/uniGas/typeId`, which must count as 0, not as an error (plate
   ranks with 0 particles exist today). Test in Task 1.
2. **Uniform-list syntax in lagrangian files.** `264{0}`, `0()`, and an
   `N` line followed by `(` must all parse. Test in Task 1.
3. **A watcher firing after the solver already ended on its own.** It must
   neither leave `stopAt writeNow` behind nor leave a stray `sleep` running.
   Test in Task 3 (solver ends first; then assert `controlDict` and the
   process list).
4. **Running outside PBS** (no `PBS_JOBID`): walltime left counts as
   unlimited, not 0. Test in Task 2.
5. **A re-split whose decomposePar result loses particles.** It must write
   `REBALANCE_FAILED`, exit non-zero, and refuse every later `Allrun`. Test in
   Task 3, with a decomposePar stub that drops a rank's cloud.

---

### Task 1: Per-rank particle counts, imbalance, averaging check

**Files:**
- Create: `plumetools/cai2012ugf/rebalance.py`
- Test: `tests/unit/test_cai2012ugf_rebalance.py`

**Interfaces:**
- Produces:
  - `CLOUD = "uniGas"`
  - `lagrangian_count(path: Path) -> int`: the list length in the header of
    a lagrangian field file.
  - `rank_counts(case_dir: Path, time: str) -> np.ndarray`: one int per
    `processorN`, ordered by N, 0 where the file is missing.
  - `imbalance(counts: np.ndarray) -> float`: `(max − mean) / mean`, 0.0
    for an all-zero array.
  - `unreset_averages(case_dir: Path, time: str) -> list[Path]`: every
    `processor*/<time>/uniform/volFieldsMethod_*` whose `nTimeSteps` or
    `timeCounter` is not 0. A missing or unreadable entry counts as not 0.

- [ ] **Step 1: Write the failing tests**

```python
def test_counts_read_every_list_form(tmp_path):
    for n, body in ((0, "264{0}"), (1, "0()"), (2, "3\n(\n1\n2\n3\n)")):
        write_rank_typeid(tmp_path, n, "0.1", body)   # helper: FoamFile header + body
    (tmp_path / "processor3" / "0.1").mkdir(parents=True)  # no cloud at all
    assert rank_counts(tmp_path, "0.1").tolist() == [264, 0, 3, 0]

def test_processor_order_is_numeric(tmp_path):     # processor10 after processor9
    ...
    assert rank_counts(tmp_path, "0.1").tolist() == list(range(11))

def test_imbalance_matches_unigas_log():
    assert imbalance(np.array([1, 1, 1, 5])) == pytest.approx(1.5)   # (5-2)/2
    assert imbalance(np.zeros(4)) == 0.0

def test_zeroed_averages_pass_and_live_ones_are_named(tmp_path):
    write_vol_method(tmp_path, 0, "0.1", "Ar", n_time_steps=0, time_counter=0)
    write_vol_method(tmp_path, 1, "0.1", "Ar", n_time_steps=40, time_counter=40)
    write_vol_method(tmp_path, 1, "0.1", "ArWindow", n_time_steps=0, time_counter=0)
    bad = unreset_averages(tmp_path, "0.1")
    assert [p.relative_to(tmp_path).as_posix() for p in bad] == [
        "processor1/0.1/uniform/volFieldsMethod_Ar"]

def test_missing_counter_entry_is_not_reset(tmp_path): ...
```

Fixture headers copy the live files' shape (FoamFile block, divider line,
`nTimeSteps      0;`, `timeCounter     0;`).

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest -q tests/unit/test_cai2012ugf_rebalance.py`
Expected: ImportError on `plumetools.cai2012ugf.rebalance`.

- [ ] **Step 3: Implement the four functions and `CLOUD` in `rebalance.py`**

- Read only the first ~4 KB of each lagrangian file: the count is the first
  line after the FoamFile block that starts with digits, cut at `{` or `(`.
- `ascii` only: raise `RebalanceError` (new, subclass of `RuntimeError`) on a
  `format binary;` header.
- Parse `volFieldsMethod_*` with a regex on `^\s*(nTimeSteps|timeCounter)\s+(\S+);`,
  stopping at the first list entry. These files can be large on big ranks.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest -q tests/unit/test_cai2012ugf_rebalance.py`
Expected: all pass.

- [ ] **Step 5: Commit**

`git add plumetools/cai2012ugf/rebalance.py tests/unit/test_cai2012ugf_rebalance.py && git commit -m "feat(cai2012ugf): per-rank particle counts and the averaging check for rebalancing"`

---

### Task 2: Measured weights, scotch dict, cleanup, decision, CLI

**Files:**
- Modify: `plumetools/cai2012ugf/rebalance.py`
- Test: `tests/unit/test_cai2012ugf_rebalance.py`

**Interfaces:**
- Consumes: Task 1's functions. `write_field(path, values)` and `CELL_COST`
  from `plumetools.plateugf.weights`, imported inside the functions that use
  them (no module-level import).
- Produces:
  - `cell_counts(case_dir: Path, time: str) -> np.ndarray`: particles per
    global cell, from the reconstructed `<time>/lagrangian/uniGas/positions`.
    The cell label is the last integer on each `(x y z) celli` line. Length =
    `nCells` from the `note` in `constant/polyMesh/owner`.
  - `write_measured_weights(case_dir: Path, time: str) -> Path`: writes
    `<time>/decompositionWeight` = `cell_counts + CELL_COST`.
  - `write_rebalance_dict(case_dir: Path, source: Path) -> Path`: writes
    `system/decomposeParDict.rebalance` with `numberOfSubdomains` copied from
    `source`, `method scotch;` and `weightField decompositionWeight;`.
  - `clear_averages(case_dir: Path, time: str) -> int`: deletes
    `uniform/volFieldsMethod_*` under every `processor*/<time>` and under
    `<time>`, and returns how many files it deleted.
  - `walltime_left() -> float | None`: `Walltime.Remaining` from
    `qstat -f $PBS_JOBID`, or `None` when `PBS_JOBID` is unset or `qstat`
    fails.
  - `Decision` (dataclass): `go: bool`, `reason: str`, `imbalance: float`,
    `total: int`.
  - `decide(case_dir: Path, time: str, *, min_imbalance: float = 0.5,
    walltime_left_s: float | None, min_walltime_s: float = 7200) -> Decision`.
    The checks run in this order: averaging check, then walltime, then
    imbalance. The first failure is the reason.
  - `log(case_dir: Path, **fields) -> None`: appends one `key=value` line,
    with a UTC timestamp, to `rebalance.log`.
  - CLI, `python -m plumetools.cai2012ugf.rebalance <step> <case_dir> --time T`.
    Every step prints a one-line human summary on stdout, except as noted:

    | Step | Extra arguments | Prints | Exit code |
    |---|---|---|---|
    | `decide` | `--min-imbalance`, `--min-walltime` | `REBALANCE=0\|1`, `REBALANCE_TOTAL=<int>`, `REBALANCE_IMBALANCE=<%.4g>` on stdout for `eval`; the reason on stderr | 0 |
    | `total` | | the summed rank count | 0 |
    | `weights` | | summary | 0 |
    | `dict` | `--source <dict>` | summary | 0 |
    | `clear` | | summary | 0 |
    | `log` | `key=value ...` | summary | 0 |

- [ ] **Step 1: Write the failing tests**

```python
def test_cell_counts_from_positions(tmp_path):
    write_owner(tmp_path, n_cells=5)
    write_positions(tmp_path, "0.1", cells=[0, 3, 3, 4])
    assert cell_counts(tmp_path, "0.1").tolist() == [1, 0, 0, 2, 1]

def test_weights_are_counts_plus_cell_cost(tmp_path):
    ...; w = read_internal_field(write_measured_weights(tmp_path, "0.1"))
    assert np.allclose(w, [2, 1, 1, 3, 2])

def test_rebalance_dict_keeps_rank_count(tmp_path):
    src = write_dict(tmp_path, "numberOfSubdomains 192;\nmethod simple;\ncoeffs { n (4 6 8); }\n")
    text = write_rebalance_dict(tmp_path, src).read_text()
    assert "numberOfSubdomains 192;" in text and "method scotch;" in text
    assert "weightField decompositionWeight;" in text and "simple" not in text

def test_clear_removes_only_averaging_state(tmp_path):
    # uniform/time and uniform/lagrangian survive
    ...

def test_decide_refuses_live_averages_first(tmp_path):        # reason mentions the file
def test_decide_refuses_short_walltime(tmp_path):              # walltime_left_s=3600 -> go False
def test_decide_unlimited_walltime_outside_pbs(tmp_path, monkeypatch):
    monkeypatch.delenv("PBS_JOBID", raising=False)
    assert walltime_left() is None
    assert decide(..., walltime_left_s=None).go is True       # imbalanced fixture
def test_decide_skips_balanced(tmp_path):                      # imbalance 0.2 -> go False
def test_cli_decide_prints_evalable_lines(tmp_path):           # subprocess; parse KEY=value
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest -q tests/unit/test_cai2012ugf_rebalance.py`
Expected: the new tests fail with AttributeError/ImportError.

- [ ] **Step 3: Implement the functions above and the argparse `main()`**

- `main()` mirrors the style of `plumetools/cai2012ugf/hpc.py`'s `main()`.
- `decide`'s stdout values must pass the `[A-Za-z0-9.+\-]*` check used by
  `RestartPlan.shell()`.
- `cell_counts` streams the positions file line by line (16M particles on
  Cai Kn0p001) and uses `np.bincount(labels, minlength=n_cells)`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest -q tests/unit/test_cai2012ugf_rebalance.py`
Expected: all pass.

- [ ] **Step 5: Commit**

`git commit -m "feat(cai2012ugf): measured weights, scotch dict and the rebalance decision"`

---

### Task 3: Plate `Allrun`: watcher, writeInterval refit, re-split

**Files:**
- Modify: `cases/plate-unigas/baseCase/Allrun` (only baseCase; no `Cases/*`
  file in this task)
- Test: `tests/unit/test_allrun_rebalance.py`

**Interfaces:**
- Consumes: Task 2's CLI.
- Produces, for Task 4 to copy verbatim:
  - `Allrun` option `--rebalance-every HOURS` (a decimal is allowed); the
    environment `REBALANCE_HOURS` sets the default. Unset or empty means off.
  - Files in the case: `rebalance.log`, `REBALANCE_FAILED`,
    `.rebalance-stop` (the watcher's mark, removed by `Allrun`),
    `system/decomposeParDict.rebalance`.

Behaviour to add. Nothing changes when rebalancing is off:

1. **At start:** if `REBALANCE_FAILED` exists, `die` with its contents and
   "remove it after checking".
2. **On a resume inside the startup leg:** after the per-leg
   `cp system/controlDict.$LEG system/controlDict` (and after the
   `--stop-at-transits` block), set `writeInterval` to
   `aligned_interval(endTime − RESUME, writeInterval)`. This reuses the
   existing python one-liner pattern and `foamDictionary`.
3. **Before the solver launch, when `NP > 1`, `RESUME` is set and
   `DECOMPOSE = none`:**
   - `eval` the output of `rebalance decide . --time $RESUME`, passing
     `walltime_left` through the CLI (it reads `PBS_JOBID` itself).
   - On `REBALANCE=1`, run in order, each through the existing `run`
     helper so failures surface:
     1. `reconstructPar -newTimes`;
     2. `rebalance weights`;
     3. `rebalance dict --source <system/decomposeParDict or $OVERRIDE>`;
     4. `decomposePar -force -time $RESUME -decomposeParDict system/decomposeParDict.rebalance`;
     5. `rebalance clear`;
     6. `rebalance total`.
   - If the new total ≠ `REBALANCE_TOTAL`: write `REBALANCE_FAILED` (both
     totals and the time), log the failure, and `die`.
   - Otherwise log `before`, `after` (`imbalance` from a fresh `decide`
     read), and the seconds per step.
   - On `REBALANCE=0`: log the reason, then continue as today.
4. **When `DECOMPOSE = latest` and rebalancing is on:** use measured weights
   and the rebalance dict instead of `weights_for`, if the averaging check
   passes. Otherwise keep the existing path.
5. **Watcher:** armed only when `LEG = startup` and rebalancing is on.
   - Started just before `solve`, as a background subshell. After
     `REBALANCE_HOURS × 3600` s it runs
     `foamDictionary system/controlDict -entry stopAt -set writeNow` and
     touches `.rebalance-stop`.
   - After `solve` returns, kill the subshell and its `sleep` (`pkill -P`;
     bash defers a trap until `sleep` ends), then remove `.rebalance-stop`.
   - The per-leg `cp` restores `stopAt` on the next pass, so no explicit
     restore is needed. Assert it in a test.
6. **The capped-leg `break`:** the existing `if [ "$CAPPED" -eq 1 ]; then … break`
   after `solve` must not fire when the watcher stopped the run
   (`.rebalance-stop` existed): go round the loop instead. Without this,
   Task 6's `--stop-at-transits` test would end at its first watcher stop.
   Add `test_watcher_stop_in_capped_leg_continues`.
7. **Echo** one line per decision to stdout (this lands in `output.log`).

- [ ] **Step 1: Write the failing stubbed-Allrun tests**

Fixture:
- Copy the `family` fixture approach of `tests/unit/test_plateugf_generation.py`.
- Generate one small case (Smoke `Kn100_zD25`) into `tmp_path`.
- Produce its dictionaries as `Allmesh` does without meshing (see the
  `--dict-only` hint in `plumetools/plateugf/workflow.py:run_window`).
- Add `system/decomposeParDict` with 2 ranks.
- Run `Allrun` with `--skip-build-check`.

Stubs, on PATH, following `tests/unit/test_allrun_restart.py`:
- They log calls.
- `mpirun`/`uniGasFoam` write a new checkpoint `RESUME+0.1` on both ranks
  with the given per-rank typeIds and zeroed `volFieldsMethod_Ar`. When the
  env `STUB_WAIT_FOR_STOP=1` is set, they first poll `system/controlDict`
  until `stopAt writeNow`.
- `reconstructPar` writes `<t>/lagrangian/uniGas/positions`.
- `decomposePar` writes processor dirs with typeId counts from
  `STUB_SPLIT="a b"`.
- `foamDictionary` really edits, via a small sed.
- `qstat` is absent.

```python
def test_off_by_default_changes_nothing(case): ...               # no rebalance.log, calls as today
def test_watcher_stops_startup_leg_and_resplits(case):            # REBALANCE_HOURS=0.0005, imbalanced
    # calls: mpirun, reconstructPar -newTimes, decomposePar -force -time T -decomposeParDict ...rebalance, mpirun
    # rebalance.log has one 'go' line; system/controlDict stopAt endTime afterwards
def test_balanced_resume_skips_resplit(case): ...                 # log reason 'imbalance'
def test_sampling_resume_with_live_averages_skips(case): ...      # nTimeSteps 40 -> no decomposePar
def test_writeinterval_refit_on_startup_resume(case): ...         # endTime-RESUME divisible by new interval
def test_watcher_cleaned_up_when_solver_ends_first(case): ...     # Review Focus 3
def test_lost_particles_write_marker_and_block_reruns(case): ...  # Review Focus 5: second run dies on marker
```

- [ ] **Step 2: Run them to verify they fail**

Run, through a short job because the fixture alone takes about 40 s:
`msub -q normalq -l nodes=1:ppn=4,walltime=00:30:00 -N ugf-test-allrun-rebalance` on a
script that sources `cases/cai2012-unigas/hpc_env.sh` and runs
`python -m pytest -q tests/unit/test_allrun_rebalance.py`.
Expected: failures on the missing option and on behaviour.

- [ ] **Step 3: Implement the behaviour above in `cases/plate-unigas/baseCase/Allrun`**

Document the new option in the header comment block (`--help` prints it).

- [ ] **Step 4: Run them to verify they pass** (same job command). Expected: all pass.

- [ ] **Step 5: Commit**

`git commit -m "feat(plate-unigas): 24 h in-run rebalancing in Allrun (opt-in)"`

---

### Task 4: Port to the Cai `Allrun`

**Files:**
- Modify: `cases/cai2012-unigas/baseCase/Allrun`
- Test: `tests/unit/test_allrun_rebalance.py` (parametrise the fixture over
  both families)

**Interfaces:**
- Consumes: Task 3's block, copied with the family's CLI names
  (`plumetools.cai2012ugf.hpc` in place of `plumetools.plateugf`). The
  rebalance CLI is shared.

There is no `weights_for` in Cai. Behaviour 4 applies only when rebalancing
is on: the latest-path decompose then uses measured weights and the rebalance
dict. A fresh Cai start stays on `simple` until its first re-split; there are
no particles to measure at t = 0. This is how the spec's "new cases have it
from the start" is met: the dict is written on demand by `rebalance dict`, so
`generate_cases.py` needs no change.

- [ ] **Step 1:** Parametrise the Task 3 tests to also generate a Cai case
  (`cases/cai2012-unigas/generate_cases.py` into `tmp_path`, or the
  `baseCase` with its `case.yaml`). Run them in a job and verify the Cai
  variants fail.
- [ ] **Step 2:** Port the block into the Cai `Allrun`.
- [ ] **Step 3:** Run the same job and verify all pass in both families.
- [ ] **Step 4:** Commit: `git commit -m "feat(cai2012-unigas): 24 h in-run rebalancing in Allrun (opt-in)"`

---

### Task 5: `runCase.sh` promotion of `Allrun.next`, and the setting

**Files:**
- Modify: `cases/plate-unigas/baseCase/runCase.sh`,
  `cases/cai2012-unigas/baseCase/runCase.sh`
- Modify: `cases/plate-unigas/hpc_env.sh`, `cases/cai2012-unigas/hpc_env.sh`
  (append `export REBALANCE_HOURS=${REBALANCE_HOURS-24}`, so that
  `REBALANCE_HOURS=` in the environment turns it off)
- Test: `tests/unit/test_allrun_rebalance.py::test_runcase_promotes_allrun_next`

**Interfaces:**
- Produces: if `Allrun.next` exists, `runCase.sh` runs
  `mv -f Allrun.next Allrun` and logs `promoted Allrun.next`. It does this
  right after the `case.yaml` check and before `bash ./Allrun`.

- [ ] **Step 1:** Write the test: run `runCase.sh` with
  `PBS_O_WORKDIR=<tmp case>`, a stub `Allrun.next` that echoes
  `NEW`, and a stub `hpc_env.sh`. Assert that `NEW` is in `output.log` and
  that `Allrun.next` is gone.
- [ ] **Step 2:** Run the test and verify it fails.
- [ ] **Step 3:** Implement the change in both `runCase.sh` files and both
  `hpc_env.sh` files.
- [ ] **Step 4:** Run the test and verify it passes.
- [ ] **Step 5:** Run the full unit suite in a job:
  `python -m pytest -q tests/unit -m "not needs_openfoam"`. Expected: no new
  failures. Compare against a run of the same command at the commit before
  Task 1, if it has failures.
- [ ] **Step 6:** Commit: `git commit -m "feat(unigas): promote Allrun.next at job start; REBALANCE_HOURS=24"`

---

### Task 6: Real validation job on 1 node

**Files:**
- Create: `cases/plate-unigas/RebalanceTest/` (a throwaway copy, git-ignored
  if `cases/*/Cases` already is; otherwise not committed)
- Create: `cases/plate-unigas/runRebalanceTest.sh` (the job script, committed)

**The case copy:**
- Copy from `cases/plate-unigas/Cases/Kn0p01_zD25` (310k cells; finished;
  2.8× imbalance in production):
  - `constant/`, `system/`, `case.yaml`, `unigas.yaml`;
  - the scripts from `baseCase`;
  - **no** `processor*` and **no** time directories other than `0/`.
- Set `numberOfSubdomains 48`, so it fits one node.
- Keep the predicted `0/decompositionWeight`.

**The job script:**
- `#PBS -q normalq`, `-l nodes=1:ppn=48,walltime=03:00:00`.
- Sources `hpc_env.sh`, prints a marker line `PROBE=original`, then runs
  `REBALANCE_HOURS=0.25 ./Allrun --stop-at-transits 1.5`. Pick the transit
  count from `--stop-at-transits` timing so the run lasts about 1–1.5 h, with
  at least two watcher stops in the startup leg.

- [ ] **Step 1:** Build the copy and the script on the login node (file
  copies only; well under a minute).
- [ ] **Step 2:** Free the slot, in this exact order:
  1. Write `held-rebalance - 0 0` to
     `cases/cai2012-unigas/sweep/plate/Kn0p001_zD100.state`, keeping the
     previous state in `Kn0p001_zD100.state.before-rebalance-hold`.
  2. Append a line to `sweep/sweep.log`.
  3. Cancel 84601 (`canceljob 84601` or `mjobctl -c 84601`).
  4. Confirm with `showq -u $USER` that it is gone and that no new job
     appeared within one poll (5 min).
- [ ] **Step 3:** Submit with `msub runRebalanceTest.sh`. Immediately after,
  edit the submitted script on disk so it prints `PROBE=edited`. This is the
  PBS-copy probe.
- [ ] **Step 4:** When it ends, check every item below. Each must hold:
  - the `.o` file shows `PROBE=original` (so PBS runs its own copy and
    editing a running case's `runCase.sh` is safe);
  - `rebalance.log` has ≥ 2 `go` lines with equal before and after totals;
  - after each re-split, the imbalance is lower than before (from
    `Maximum imbalance` in `log.uniGasFoam`, just before and just after);
  - the solver resumes from the stop time, and `log.uniGasFoam` shows no
    re-initialisation (`Number of particles` is continuous);
  - `system/controlDict` ends on `stopAt endTime`;
  - the per-step seconds are recorded.
- [ ] **Step 5:** Estimate the re-split cost at Kn0p0001 scale. Scale the
  reconstruct and decompose seconds by cells and particles: 23.3M cells,
  against this case's 310k. **If the estimate exceeds 2 h, stop and bring
  it to the owner before Task 7.**
- [ ] **Step 6:** Commit the job script and a short results note appended to
  the spec, under "Validation results".

---

### Task 7: Deploy and release the held cases

**Files (outside git, by hand):**
- `Cases/{Kn0p001_zD100,Kn0p0001_zD25,Kn0p0001_zD50}`
- the sweep states
- `Cases/<running>/Allrun.next`
- `Cases/<running>/runCase.sh`

- [ ] **Step 1: Held plate cases (not running).**
  - Copy `baseCase/Allrun` into each case.
  - Apply Task 5's `runCase.sh` change by editing each case's own
    `runCase.sh`, keeping its `nodes=2` and walltime lines.
  - Then `diff` each case's `runCase.sh` against `baseCase` and expect only
    the PBS resource lines to differ.
- [ ] **Step 2: Cai Kn0p0001.** Do nothing: reviving it is the owner's call
  (its state is `failed` on purpose).
- [ ] **Step 3: Running cases** (Cai Kn0p001, plate Kn0p001_zD25,
  Kn0p001_zD50):
  - Write the new script as `Allrun.next` (`cp` to a temp name in the same
    directory, then `mv` to `Allrun.next`). **Do not touch `Allrun`.**
  - Edit their `runCase.sh` the same way. This is allowed only because the
    Task 6 probe showed `PROBE=original`; if it did not, skip this step and
    report.
- [ ] **Step 4: Restore the three held states.**
  - `Kn0p001_zD100` goes back to `resume - 2 <epoch>`, so the sweep submits
    try 3 from its checkpoints.
  - The two Kn0p0001 cases go back to the `.before-rebalance-hold` contents.
  - Append a line to `sweep/sweep.log`.
- [ ] **Step 5: Check the submitter's next pass.** Run
  `DRY_RUN=1 bash cases/cai2012-unigas/runSweep.sh` and expect it to
  submit only within the 4-job cap. Then watch `sweep/sweep.log` for the
  real pass.
- [ ] **Step 6: Update memory** (`cai2012-unigas-sweep.md`): rebalancing on
  every 24 h, `REBALANCE_FAILED` meaning, `Allrun.next` promotion.
- [ ] **Step 7: Final report to the owner:**
  - measured timings;
  - which cases now carry the change;
  - which pick it up at their next resubmission.
