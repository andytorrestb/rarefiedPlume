# Plate-unigas sweep in the shared submitter — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One login-node submitter (`cases/cai2012-unigas/runSweep.sh`) drives the two remaining cai2012 cases and all 21 plate-unigas cases (mesh → run → post), cheapest first, within VEGA's 4-job limit.

**Architecture:** The existing poll loop gains a plate-family pass after the cai2012 pass, with its own per-case state machine in `sweep/plate/<case>.state`. Two env-driven modes (`ONESHOT=1`, `DRY_RUN=1`) plus overridable `PYTHON`/`SWEEP_ENV`/`PLATE` make it testable from pytest with fake `msub`/`showq` on `PATH`. The generator gains per-Kn `n_subdomains` / `mesh_walltime` overrides that also rewrite the `#PBS` lines.

**Tech Stack:** bash, Python 3 (pytest, PyYAML), Moab `msub`/`showq` on Torque, OpenMPI 5.0.2, uniGasFoam.

**Spec:** `docs/superpowers/specs/2026-11-25-plate-unigas-sweep-submitter-design.md`

## Global Constraints

- Jobs are submitted with `msub` only, never `qsub`.
- Nothing over ~1 min on the login node; anything longer goes through `msub` (shortq for tests).
- Never more than 4 of the user's jobs in `showq` (`MAX_QUEUED=4`).
- Never cancel, resubmit or re-key the cai2012 jobs 83366 (Kn0p001_np1x) and 83376 (Kn0p0001_np1x); cai2012 state keys stay `sweep/<case>.state`, unchanged.
- **The new submitter must be running before 2026-11-28 20:00** (83366/83376 hit walltime around 2026-11-28 22:30). If it isn't, restart the old one from `sweep/runSweep.old.sh` (saved in Task 3).
- Plate order: Kn100, Kn10, Kn1, Kn0p1, Kn0p01, Kn0p001, Kn0p0001; within each, zD25, zD50, zD100.
- Kn0p001 and Kn0p0001 plate cases: `n_subdomains: 384`, `#PBS -l nodes=2:ppn=192`. All others: 192, `nodes=1:ppn=192`.
- Kn0p0001 plate mesh jobs: `#PBS -l walltime=120:00:00`.
- `MAX_TRIES=15` run jobs per case, for both families.
- Quarter domain as generated (symmetry planes y, z); no geometry changes.
- Work on branch `feat/plate-sweep-submitter`; the repo is on `main`.

## Review Focus

1. **showq lag right after msub:** a plate job submitted < `GRACE` (180 s) ago and absent from `showq` must not count as ended. → test in Task 3.
2. **msub refusal (5th job, transient error):** empty job id leaves the state unchanged and is retried next pass; no `running -` state. → test in Task 3.
3. **Mesh job killed at walltime** (no `FAILED` line in the `.e` file): success requires `constant/polyMesh/owner` and `0/decompositionWeight`; otherwise `meshfailed`. → test in Task 3.
4. **Restart over live cai2012 state:** cai2012 `running` jobs still in `showq` get no new submission, and the plate pass only uses the slots left. → test in Task 3.
5. **2-node launch silently on one node:** `mpirun -np 384` oversubscribing one node instead of spreading over two. → Task 2's probe job.

---

### Task 1: Per-Kn rank and mesh-walltime overrides in the generator

**Files:**
- Modify: `plumetools/plateugf/generation.py` (`PlannedCase`, `plan_cases`, `case_config`, `write_case`)
- Modify: `cases/plate-unigas/study.yaml` (`kn_cases`)
- Test: `tests/unit/test_plateugf_generation.py`

**Interfaces:**
- Produces: `PlannedCase.n_subdomains: int | None`, `PlannedCase.mesh_walltime: str | None` (both default `None`); `kn_cases` entries may carry optional keys `n_subdomains` and `mesh_walltime`.
- `case_config` writes `cfg["dsmc"]["n_subdomains"] = planned.n_subdomains` when set.
- `write_case` rewrites, in the copied scripts only, `#PBS -l nodes=1:ppn=192` → `#PBS -l nodes={ceil(n/192)}:ppn=192` in `runCase.sh` (from `cfg["dsmc"]["n_subdomains"]`), and `#PBS -l walltime=48:00:00` → `#PBS -l walltime={mesh_walltime}` in `runMesh.sh` (from `cfg["meta"]["mesh_walltime"]`, set by `case_config` when the planned case has one). `baseCase/` is never modified.

- [ ] **Step 1: Branch and commit the spec**

```bash
git switch -c feat/plate-sweep-submitter
git add docs/superpowers/specs/2026-11-25-plate-unigas-sweep-submitter-design.md docs/superpowers/plans/2026-11-25-plate-unigas-sweep-submitter.md
git commit -m "docs(plate-unigas): design and plan for the shared sweep submitter"
```

- [ ] **Step 2: Write the failing tests**

```python
def test_dense_cases_get_384_ranks_on_two_nodes(family):
    generation.generate(family, only=["Kn0p001_zD25", "Kn0p0001_zD100", "Kn0p01_zD25"], estimate=False)
    cases = family / "Cases"
    for name, ranks, nodes in [("Kn0p001_zD25", 384, 2), ("Kn0p0001_zD100", 384, 2), ("Kn0p01_zD25", 192, 1)]:
        cfg = yaml.safe_load((cases / name / "case.yaml").read_text(encoding="utf-8"))
        assert cfg["dsmc"]["n_subdomains"] == ranks
        assert f"#PBS -l nodes={nodes}:ppn=192" in (cases / name / "runCase.sh").read_text()
    assert "#PBS -l nodes=1:ppn=192" in (family / "baseCase" / "runCase.sh").read_text()


def test_kn0p0001_mesh_gets_120h(family):
    generation.generate(family, only=["Kn0p0001_zD50", "Kn0p001_zD50"], estimate=False)
    assert "#PBS -l walltime=120:00:00" in (family / "Cases" / "Kn0p0001_zD50" / "runMesh.sh").read_text()
    assert "#PBS -l walltime=48:00:00" in (family / "Cases" / "Kn0p001_zD50" / "runMesh.sh").read_text()
```

- [ ] **Step 3: Run them to make sure they fail**

Run: `timeout 60 python -m pytest tests/unit/test_plateugf_generation.py -k "384 or 120h" -v`
Expected: 2 FAILED (n_subdomains 192 / nodes=1). If the timeout trips, run the file via an `msub -q shortq` job instead.

- [ ] **Step 4: Implement the overrides; edit study.yaml**

`study.yaml`:
```yaml
  - {name: Kn0p001, Kn: 0.001, n_subdomains: 384}
  - {name: Kn0p0001, Kn: 0.0001, n_subdomains: 384, mesh_walltime: "120:00:00"}
```
Use plain string replacement on the exact `#PBS` lines; raise `GenerationError` if the line to replace is missing (a template drift must not silently produce a 1-node 384-rank job).

- [ ] **Step 5: Run the whole generation test file**

Run: `timeout 60 python -m pytest tests/unit/test_plateugf_generation.py -v`
Expected: all PASS (the existing 7 plus the 2 new).

- [ ] **Step 6: Regenerate the six dense cases**

```bash
cd cases/plate-unigas
timeout 60 python generate_cases.py --only Kn0p001_zD25 Kn0p001_zD50 Kn0p001_zD100 Kn0p0001_zD25 Kn0p0001_zD50 Kn0p0001_zD100 --no-estimate
grep -H "nodes=" Cases/Kn0p00*/runCase.sh; grep -H walltime Cases/Kn0p0001_*/runMesh.sh; grep -H n_subdomains Cases/Kn0p00*/case.yaml
git diff --stat Cases/Kn0p01_zD25   # expect no change
```
Expected: six `nodes=2:ppn=192`, three `walltime=120:00:00`, six `n_subdomains: 384`; other cases untouched.

- [ ] **Step 7: Commit**

```bash
git add plumetools/plateugf/generation.py tests/unit/test_plateugf_generation.py cases/plate-unigas/study.yaml cases/plate-unigas/Cases/Kn0p00*
git commit -m "feat(plate-unigas): 384 ranks on 2 nodes for Kn0p001/Kn0p0001; 120 h Kn0p0001 mesh"
```

---

### Task 2: Prove a 384-rank job spreads over two nodes

**Files:**
- Create: `cases/plate-unigas/runTwoNodeProbe.sh`
- Modify (only if the probe fails): `cases/plate-unigas/baseCase/Allrun:263`, then regenerate the six dense cases as in Task 1 Step 6

**Interfaces:**
- Consumes: `cases/plate-unigas/hpc_env.sh`.
- Produces: either "plain `mpirun -np N` works on 2 nodes" or an Allrun whose `solve mpirun` line carries `--hostfile "$PBS_NODEFILE"` when `PBS_NODEFILE` is set.

- [ ] **Step 1: Write the probe job**

`#PBS -q shortq`, `-l nodes=2:ppn=192,walltime=00:10:00`, `-N plate-2node-probe`; sources `../plate-unigas/hpc_env.sh` from `$PBS_O_WORKDIR`, then `mpirun -np 384 hostname | sort | uniq -c`.

- [ ] **Step 2: Submit and read the output**

Run: `cd cases/plate-unigas && msub runTwoNodeProbe.sh`, then once it leaves `showq`: `cat plate-2node-probe.o<id>`
Expected PASS: two distinct hostnames, `192` each. FAIL: one hostname with 384, or an mpirun "not enough slots" error.

- [ ] **Step 3 (only on FAIL): add `--hostfile "$PBS_NODEFILE"` to Allrun's mpirun when set; re-probe with the same mpirun form; regenerate the six dense cases**

Expected after fix: two hostnames, 192 each.

- [ ] **Step 4: Commit**

```bash
git add cases/plate-unigas/runTwoNodeProbe.sh [cases/plate-unigas/baseCase/Allrun cases/plate-unigas/Cases/Kn0p00*]
git commit -m "test(plate-unigas): two-node 384-rank probe"
```

---

### Task 3: Plate family in `runSweep.sh`, with test modes

**Files:**
- Modify: `cases/cai2012-unigas/runSweep.sh`
- Test: `tests/unit/test_runsweep.py` (new)

**Interfaces:**
- Env knobs (all optional): `ONESHOT=1` one poll pass, no sleep, then exit; `DRY_RUN=1` print `DRY msub <dir> <args>` instead of submitting, write no state, ignore and leave the pid file (implies ONESHOT); `SWEEP_ENV` (default `./hpc_env.sh`) the file sourced for the environment; `PYTHON` (default `python`) used for the `finished` checks; `PLATE` (default `$FAMILY/../plate-unigas`) the plate family root; `STATE` stays `$FAMILY/sweep`.
- Plate case list: `PLATE_CASES` built in script order Kn100 … Kn0p0001 × zD25, zD50, zD100 (21 names).
- Plate state `sweep/plate/<case>.state`: `phase jobid tries submitted_epoch`; phases `pending → meshing → ready → running → (resume|needpost) → post → done`, terminal `meshfailed | failed | postfailed`.
- msub args: mesh `-N pm-<case> runMesh.sh`; run `-N pr-<case> runCase.sh`; post `-N pp-<case> runPost.sh` (queue, nodes, walltime come from each script's `#PBS` lines).
- Mesh success when the job has ended and: no `^FAILED` in `<casedir>/pm-<case>.e<id>`, and `constant/polyMesh/owner` and `0/decompositionWeight` exist. Run finished: `$PYTHON -m plumetools.plateugf finished <casedir>`. Post failed: `^FAILED` in `<casedir>/pp-<case>.e<id>`.
- Each poll: the cai2012 pass first (unchanged logic), then the plate pass using the same running `nq` counter. Exit only when both families have nothing remaining. Log lines from the plate pass start with `plate/<case>:`.

- [ ] **Step 1: Save the live script as the fallback**

```bash
cp cases/cai2012-unigas/runSweep.sh cases/cai2012-unigas/sweep/runSweep.old.sh
```
**Edit only a copy, `runSweep.next.sh`, until Task 4.** Bash reads a running script from disk as it goes, so editing `runSweep.sh` in place could break the live PID 3342814.

- [ ] **Step 2: Write the failing tests**

The fixture builds `tmp/cai/` (a copy of `runSweep.next.sh` named `runSweep.sh`, `Cases/<7 cai cases>/`, `sweep/mesh.state` = `done 1 1 0`, five cai states `done`, `Kn0p001_np1x` and `Kn0p0001_np1x` `running 83366 1 0` / `running 83376 1 0`) and `tmp/plate/Cases/<21 cases>/`. It puts on `PATH` a fake `showq` that prints a line `<id> <user> Running ...` for each id in `tmp/queue`, and a fake `msub` that appends `<cwd-basename> <args>` to `tmp/msub.log`, appends a new id (from 90000 up) to `tmp/queue` and prints it. A fake `python` exits 0 iff `<casedir>/FINISHED` exists. It runs with `ONESHOT=1 SWEEP_ENV=/dev/null PLATE=tmp/plate PYTHON=tmp/bin/python`. Helper `run_pass()` returns the new msub.log lines.

```python
def test_fills_two_free_slots_with_first_plate_meshes(sweep):
    sweep.queue("83366", "83376")
    assert sweep.run_pass() == ["Kn100_zD25 -N pm-Kn100_zD25 runMesh.sh",
                                "Kn100_zD50 -N pm-Kn100_zD50 runMesh.sh"]
    assert sweep.state("plate/Kn100_zD25").split()[0] == "meshing"

def test_cai_running_jobs_never_resubmitted(sweep):
    sweep.queue("83366", "83376")
    sweep.run_pass(); sweep.run_pass()
    assert not any("np1x" in l for l in sweep.msub_log())

def test_respects_four_job_limit(sweep):
    sweep.queue("83366", "83376", "1", "2")
    assert sweep.run_pass() == []

def test_fresh_job_missing_from_showq_is_not_ended(sweep):          # Review Focus 1
    sweep.set_state("plate/Kn100_zD25", f"meshing 90001 1 {int(time.time())}")
    sweep.queue("83366", "83376")
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "meshing"

def test_msub_refusal_leaves_state_pending(sweep):                 # Review Focus 2
    sweep.queue("83366", "83376"); sweep.msub_fails()
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25") .split()[0] == "pending"

def test_mesh_without_polymesh_is_meshfailed_and_next_case_proceeds(sweep):  # Review Focus 3
    sweep.set_state("plate/Kn100_zD25", "meshing 90001 1 0")       # ended, no owner file, no FAILED
    sweep.queue("83366", "83376")
    new = sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "meshfailed"
    assert new[0].startswith("Kn100_zD50 -N pm-")

def test_meshed_case_submits_run_then_post_then_done(sweep):
    case = sweep.plate_case("Kn100_zD25")
    (case / "constant/polyMesh").mkdir(parents=True); (case / "constant/polyMesh/owner").touch()
    (case / "0").mkdir(); (case / "0/decompositionWeight").touch()
    sweep.set_state("plate/Kn100_zD25", "meshing 90001 1 0"); sweep.queue("83366", "83376")
    assert sweep.run_pass()[0] == "Kn100_zD25 -N pr-Kn100_zD25 runCase.sh"
    sweep.dequeue_all_but("83366", "83376"); sweep.age_state("plate/Kn100_zD25")
    (case / "FINISHED").touch()
    sweep.run_pass()                                               # run ended + finished -> needpost
    assert "pp-Kn100_zD25 runPost.sh" in " ".join(sweep.run_pass() + sweep.msub_log())

def test_unfinished_run_resubmits_until_max_tries(sweep):
    sweep.set_state("plate/Kn100_zD25", "running 90001 15 0"); sweep.queue("83366", "83376")
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "failed"

def test_plate_order_is_cheapest_first(sweep):
    assert sweep.plate_cases()[:4] == ["Kn100_zD25", "Kn100_zD50", "Kn100_zD100", "Kn10_zD25"]
    assert sweep.plate_cases()[-3:] == ["Kn0p0001_zD25", "Kn0p0001_zD50", "Kn0p0001_zD100"]

def test_dry_run_writes_no_state_and_submits_nothing(sweep):
    sweep.queue("83366", "83376")
    out = sweep.run_pass(env={"DRY_RUN": "1"}, capture_stdout=True)
    assert "DRY msub" in out and sweep.msub_log() == [] and not (sweep.state_dir / "plate").exists()
```
(`plate_cases()` runs the script with `PRINT_PLATE_CASES=1`, which prints the list and exits; add that knob.) `age_state` rewrites the epoch field to 0 so `GRACE` has passed.

- [ ] **Step 3: Run them to make sure they fail**

Run: `timeout 60 python -m pytest tests/unit/test_runsweep.py -v`
Expected: all FAIL (no plate pass, no ONESHOT).

- [ ] **Step 4: Implement in `runSweep.next.sh`**

Keep the cai2012 functions and state format as they are. Turn the body of the `while :` loop into `cai_pass` and `plate_pass` functions that share `nq` and set `remaining`. Header comment: document both families, the env knobs, and the restart procedure.

- [ ] **Step 5: Run the tests**

Run: `timeout 60 python -m pytest tests/unit/test_runsweep.py -v`
Expected: all PASS. Also `bash -n cases/cai2012-unigas/runSweep.next.sh` gives no output.

- [ ] **Step 6: Commit**

```bash
git add cases/cai2012-unigas/runSweep.next.sh tests/unit/test_runsweep.py
git commit -m "feat(cai2012-unigas): sweep submitter also drives the 21 plate-unigas cases"
```

---

### Task 4: Cut over the live submitter

**Files:**
- Modify: `cases/cai2012-unigas/runSweep.sh` (replaced by `runSweep.next.sh` via `mv`)
- Modify: `/home2/torresfa/.claude/projects/-scratch-torresfa-OpenFOAM/memory/cai2012-unigas-sweep.md` (+ `MEMORY.md` line)

- [ ] **Step 1: Dry run against the live state**

Run: `cd cases/cai2012-unigas && DRY_RUN=1 bash runSweep.next.sh`
Expected: no `np1x` submission (83366/83376 are in showq); exactly `MAX_QUEUED − (jobs in showq)` lines `DRY msub …Kn100_zD25 -N pm-Kn100_zD25 runMesh.sh`, then `Kn100_zD50`; `sweep/` unchanged (`ls -l sweep` before and after).

- [ ] **Step 2: Back up state, stop the old submitter, swap, start**

```bash
cp -a sweep sweep.bak-20261125
kill "$(cat sweep/sweep.pid)"; sleep 2; tail -1 sweep/sweep.log    # "submitter stopped (signal)"
mv runSweep.next.sh runSweep.sh
nohup setsid bash runSweep.sh > sweep/sweep.out 2>&1 < /dev/null &
```
Expected: `sweep/sweep.pid` holds the new PID; `ps -p $(cat sweep/sweep.pid)` shows `bash runSweep.sh`.

- [ ] **Step 3: Verify the first pass**

Run: `tail -5 sweep/sweep.log; showq -u $USER; cat sweep/plate/Kn100_zD25.state`
Expected: log shows `plate/Kn100_zD25: submitted runMesh.sh as <id>` and the same for zD50; showq lists 83366, 83376 and two `pm-` jobs (4 total); no new cai2012 lines.

- [ ] **Step 4: Check the quarter domain after the first mesh (when Kn100_zD25 reaches `ready`/`running`)**

Run: `grep -E "^\s*[a-zA-Z_0-9]+$|type" ../plate-unigas/Cases/Kn100_zD25/constant/polyMesh/boundary | paste - - | grep -i symm`
Expected: two symmetry patches (the y0 and z0 planes).

- [ ] **Step 5: Update memory and commit**

Memory: one submitter (`cai2012-unigas/runSweep.sh`) drives both families since 2026-11-25; plate state in `sweep/plate/`; fallback copy `sweep/runSweep.old.sh`.

```bash
git add cases/cai2012-unigas/runSweep.sh
git commit -m "chore(cai2012-unigas): live submitter now drives plate-unigas too"
```
