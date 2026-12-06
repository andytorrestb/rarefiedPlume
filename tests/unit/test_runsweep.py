"""The shared sweep submitter (cases/cai2012-unigas/runSweep.sh) driving the
cai2012 cases and the 21 plate-unigas cases, against fake msub/showq/python.

Plan: docs/superpowers/plans/2026-11-25-plate-unigas-sweep-submitter.md, Task 3.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(os.environ.get("SWEEP_SCRIPT", ROOT / "cases" / "cai2012-unigas" / "runSweep.sh"))
CAI = ["Kn0p1_np1x", "Kn1_np1x", "Kn10_np1x", "Kn100_np1x", "Kn0p01_np1x", "Kn0p001_np1x", "Kn0p0001_np1x"]
PLATE = [f"{kn}_zD{zd}" for kn in ("Kn100", "Kn10", "Kn1", "Kn0p1", "Kn0p01", "Kn0p001", "Kn0p0001")
         for zd in (25, 50, 100)]

FAKE_SHOWQ = """#!/bin/bash
# fake showq: one line per job id in $SWEEP_TEST/queue; fails if $SWEEP_TEST/showq.fail exists
[ -f "$SWEEP_TEST/showq.fail" ] && { echo "showq: cannot connect to server" >&2; exit 1; }
echo "active jobs------------------------"
n=0
while read -r id; do [ -n "$id" ] && { echo "$id $(id -un) Running 192 1:00:00 now"; n=$((n+1)); }; done < "$SWEEP_TEST/queue"
echo "Total jobs:  $n"
"""
FAKE_MSUB = """#!/bin/bash
# fake msub: logs '<cwd basename> <args>', queues and prints a new id; refuses if msub.fail exists
[ -f "$SWEEP_TEST/msub.fail" ] && { echo "ERROR: job limit" >&2; exit 1; }
[ -f "$SWEEP_TEST/msub.garbage" ] && { echo "ERROR: rejected by policy"; exit 0; }
n=$(cat "$SWEEP_TEST/next_id"); echo $((n + 1)) > "$SWEEP_TEST/next_id"
echo "$(basename "$PWD") $*" >> "$SWEEP_TEST/msub.log"
echo "$n" >> "$SWEEP_TEST/queue"
echo ""; echo "$n"
"""
FAKE_PYTHON = """#!/bin/bash
# fake python: '-m <module> finished <casedir>' succeeds iff <casedir>/FINISHED exists
[ "$3" = finished ] && [ -f "$4/FINISHED" ]
"""


class Sweep:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.cai = tmp / "cai"
        self.plate = tmp / "plate"
        self.state_dir = self.cai / "sweep"
        self.bin = tmp / "bin"
        for d in (self.cai, self.state_dir, self.bin):
            d.mkdir(parents=True, exist_ok=True)
        shutil.copy(SCRIPT, self.cai / "runSweep.sh")
        for c in CAI:
            (self.cai / "Cases" / c).mkdir(parents=True)
        for c in PLATE:
            (self.plate / "Cases" / c).mkdir(parents=True)
        (self.state_dir / "mesh.state").write_text("done 1 1 0\n")
        for c in CAI[:5]:
            self.set_state(c, "done 1 1 0")
        self.set_state("Kn0p001_np1x", "running 83366 1 0")
        self.set_state("Kn0p0001_np1x", "running 83376 1 0")
        for name, body in (("showq", FAKE_SHOWQ), ("msub", FAKE_MSUB), ("python", FAKE_PYTHON)):
            path = self.bin / name
            path.write_text(body)
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        (tmp / "queue").write_text("")
        (tmp / "next_id").write_text("90000\n")
        (tmp / "msub.log").write_text("")

    # ---- queue -------------------------------------------------------------
    def queue(self, *ids: str) -> None:
        (self.tmp / "queue").write_text("".join(f"{i}\n" for i in ids))

    def dequeue_all_but(self, *ids: str) -> None:
        self.queue(*ids)

    def msub_fails(self) -> None:
        (self.tmp / "msub.fail").touch()

    def msub_garbage(self) -> None:
        (self.tmp / "msub.garbage").touch()

    def showq_fails(self) -> None:
        (self.tmp / "showq.fail").touch()

    def msub_log(self) -> list[str]:
        return [l for l in (self.tmp / "msub.log").read_text().splitlines() if l]

    # ---- state -------------------------------------------------------------
    def _state_path(self, key: str) -> Path:
        return self.state_dir / f"{key}.state"

    def state(self, key: str) -> str:
        p = self._state_path(key)
        return p.read_text().strip() if p.exists() else "pending - 0 0"

    def set_state(self, key: str, value: str) -> None:
        p = self._state_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value + "\n")

    def age_state(self, key: str) -> None:
        fields = self.state(key).split()
        fields[3] = "0"
        self.set_state(key, " ".join(fields))

    def plate_case(self, name: str) -> Path:
        return self.plate / "Cases" / name

    def mesh_ok(self, name: str) -> None:
        case = self.plate_case(name)
        (case / "constant" / "polyMesh").mkdir(parents=True)
        (case / "constant" / "polyMesh" / "owner").touch()
        (case / "0").mkdir()
        (case / "0" / "decompositionWeight").touch()

    # ---- running -----------------------------------------------------------
    def _env(self, extra: dict | None = None) -> dict:
        env = dict(os.environ, SWEEP_TEST=str(self.tmp), ONESHOT="1", SWEEP_ENV="/dev/null",
                   PLATE=str(self.plate), PYTHON=str(self.bin / "python"),
                   PATH=f"{self.bin}:{os.environ['PATH']}")
        env.update(extra or {})
        return env

    def run_pass(self, env: dict | None = None) -> list[str]:
        before = len(self.msub_log())
        proc = subprocess.run(["bash", str(self.cai / "runSweep.sh")], env=self._env(env),
                              capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        self.stdout = proc.stdout
        return self.msub_log()[before:]

    def plate_cases(self) -> list[str]:
        return self.plate_cases_env({})

    def plate_cases_env(self, extra: dict) -> list[str]:
        proc = subprocess.run(["bash", str(self.cai / "runSweep.sh")],
                              env=self._env({"PRINT_PLATE_CASES": "1", **extra}),
                              capture_output=True, text=True, timeout=30)
        return proc.stdout.split()


@pytest.fixture
def sweep(tmp_path):
    return Sweep(tmp_path)


def test_fills_two_free_slots_with_first_plate_meshes(sweep):
    sweep.queue("83366", "83376")
    assert sweep.run_pass() == ["Kn100_zD25 -N pm-Kn100_zD25 runMesh.sh",
                                "Kn100_zD50 -N pm-Kn100_zD50 runMesh.sh"]
    assert sweep.state("plate/Kn100_zD25").split()[:2] == ["meshing", "90000"]


def test_cai_running_jobs_never_resubmitted(sweep):
    sweep.queue("83366", "83376")
    sweep.run_pass()
    sweep.run_pass()
    assert not any("np1x" in line for line in sweep.msub_log())
    assert sweep.state("Kn0p001_np1x") == "running 83366 1 0"


def test_respects_four_job_limit(sweep):
    sweep.queue("83366", "83376", "1", "2")
    assert sweep.run_pass() == []


def test_fresh_job_missing_from_showq_is_not_ended(sweep):
    sweep.set_state("plate/Kn100_zD25", f"meshing 90001 0 {int(time.time())}")
    sweep.queue("83366", "83376")
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "meshing"


def test_msub_refusal_leaves_state_pending(sweep):
    sweep.queue("83366", "83376")
    sweep.msub_fails()
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "pending"


def test_showq_failure_changes_nothing(sweep):
    sweep.set_state("plate/Kn100_zD25", "meshing 90001 0 0")
    sweep.showq_fails()
    assert sweep.run_pass() == []
    assert sweep.state("plate/Kn100_zD25") == "meshing 90001 0 0"
    assert sweep.state("Kn0p001_np1x") == "running 83366 1 0"


def test_mesh_without_polymesh_is_meshfailed_and_next_case_proceeds(sweep):
    sweep.set_state("plate/Kn100_zD25", "meshing 90001 0 0")
    sweep.queue("83366", "83376")
    new = sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "meshfailed"
    assert new[0] == "Kn100_zD50 -N pm-Kn100_zD50 runMesh.sh"


def test_mesh_with_failed_line_is_meshfailed(sweep):
    sweep.mesh_ok("Kn100_zD25")
    (sweep.plate_case("Kn100_zD25") / "pm-Kn100_zD25.e90001").write_text("FAILED: exit=1\n")
    sweep.set_state("plate/Kn100_zD25", "meshing 90001 0 0")
    sweep.queue("83366", "83376")
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "meshfailed"


def test_meshed_case_submits_run_then_post_then_done(sweep):
    sweep.mesh_ok("Kn100_zD25")
    sweep.set_state("plate/Kn100_zD25", "meshing 90001 0 0")
    sweep.queue("83366", "83376")
    assert sweep.run_pass()[0] == "Kn100_zD25 -N pr-Kn100_zD25 runCase.sh"
    assert sweep.state("plate/Kn100_zD25").split()[0::2] == ["running", "1"]

    sweep.dequeue_all_but("83366", "83376")
    sweep.age_state("plate/Kn100_zD25")
    (sweep.plate_case("Kn100_zD25") / "FINISHED").touch()
    assert sweep.run_pass()[0] == "Kn100_zD25 -N pp-Kn100_zD25 runPost.sh"

    sweep.dequeue_all_but("83366", "83376")
    sweep.age_state("plate/Kn100_zD25")
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "done"


def test_unfinished_run_is_resubmitted(sweep):
    sweep.set_state("plate/Kn100_zD25", "running 90001 3 0")
    sweep.queue("83366", "83376")
    assert sweep.run_pass()[0] == "Kn100_zD25 -N pr-Kn100_zD25 runCase.sh"
    assert sweep.state("plate/Kn100_zD25").split()[2] == "4"


def test_unfinished_run_fails_at_max_tries(sweep):
    sweep.set_state("plate/Kn100_zD25", "running 90001 15 0")
    sweep.queue("83366", "83376")
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "failed"


def test_failed_post_is_postfailed(sweep):
    (sweep.plate_case("Kn100_zD25") / "pp-Kn100_zD25.e90001").write_text("FAILED: exit=2\n")
    sweep.set_state("plate/Kn100_zD25", "post 90001 1 0")
    sweep.queue("83366", "83376")
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "postfailed"


def test_plate_order_is_cheapest_first(sweep):
    assert sweep.plate_cases() == PLATE


def test_dry_run_writes_no_state_and_submits_nothing(sweep):
    sweep.queue("83366", "83376")
    sweep.run_pass(env={"DRY_RUN": "1"})
    assert "DRY msub" in sweep.stdout and "Kn100_zD25" in sweep.stdout
    assert sweep.msub_log() == []
    assert not (sweep.state_dir / "plate").exists()


def test_cai_job_ended_takes_its_freed_slot_before_plate(sweep):
    sweep.queue("83376", "1", "2")                       # 83366 (cai Kn0p001) ended, unfinished
    assert sweep.run_pass()[0] == "Kn0p001_np1x -N ugf-Kn0p001 runCase.sh"
    assert sweep.state("Kn0p001_np1x").split()[0::2] == ["running", "2"]


def test_failed_run_is_failed_not_resubmitted(sweep):
    (sweep.plate_case("Kn100_zD25") / "pr-Kn100_zD25.e90001").write_text("FAILED: exit=1\n")
    sweep.set_state("plate/Kn100_zD25", "running 90001 1 0")
    sweep.queue("83366", "83376")
    assert not any("pr-Kn100_zD25" in line for line in sweep.run_pass())
    assert sweep.state("plate/Kn100_zD25").split()[0] == "failed"


def _all_before_done(sweep, case):
    for c in PLATE[:PLATE.index(case)]:
        sweep.set_state(f"plate/{c}", "done 1 1 0")


def test_two_node_run_held_until_marker(sweep):
    _all_before_done(sweep, "Kn0p001_zD25")
    (sweep.plate_case("Kn0p001_zD25") / "runCase.sh").write_text("#PBS -l nodes=2:ppn=192\n")
    sweep.set_state("plate/Kn0p001_zD25", "ready - 0 0")
    sweep.queue("83366", "83376")
    assert not any("pr-Kn0p001_zD25" in line for line in sweep.run_pass())
    assert sweep.state("plate/Kn0p001_zD25").split()[0] == "ready"
    sweep.dequeue_all_but("83366", "83376")               # the later cases' meshes took the slots
    (sweep.state_dir / "plate" / "2node.ok").touch()
    assert sweep.run_pass()[0] == "Kn0p001_zD25 -N pr-Kn0p001_zD25 runCase.sh"


def test_malformed_state_does_not_stop_submitter(sweep):
    sweep.set_state("plate/Kn100_zD25", "running 90001 2")   # hand-edited, no epoch
    sweep.queue("83366", "83376")
    new = sweep.run_pass()
    assert "Kn100_zD50 -N pm-Kn100_zD50 runMesh.sh" in new
    assert "sweep complete" not in (sweep.state_dir / "sweep.log").read_text()


def test_non_numeric_msub_output_is_a_refusal(sweep):
    sweep.queue("83366", "83376")
    sweep.msub_garbage()
    sweep.run_pass()
    assert sweep.state("plate/Kn100_zD25").split()[0] == "pending"


# ---- one-off extra jobs (sweep/extra/<name>.job: "<dir> <msub args...>") ----
def add_extra(sweep, name: str, dirname: str = "syncdir") -> Path:
    d = sweep.tmp / dirname
    d.mkdir(exist_ok=True)
    extra = sweep.state_dir / "extra"
    extra.mkdir(exist_ok=True)
    job = extra / f"{name}.job"
    job.write_text(f"{d} -N {name} syncResults.sh\n")
    return job


def test_extra_job_takes_free_slot_before_sweep(sweep):
    job = add_extra(sweep, "sync")
    sweep.queue("83376", "1", "2")                       # one free slot; cai Kn0p001 also wants it
    assert sweep.run_pass() == ["syncdir -N sync syncResults.sh"]
    assert not job.exists()
    assert (sweep.state_dir / "extra" / "sync.job.90000").exists()
    assert "extra/sync: submitted" in (sweep.state_dir / "sweep.log").read_text()


def test_extra_job_waits_while_queue_full(sweep):
    job = add_extra(sweep, "sync")
    sweep.queue("83366", "83376", "1", "2")
    assert sweep.run_pass() == []
    assert job.exists()


def test_extra_job_msub_refusal_keeps_it_for_retry(sweep):
    job = add_extra(sweep, "sync")
    sweep.queue("83366", "83376")
    sweep.msub_fails()
    sweep.run_pass()
    assert job.exists()


def test_submitted_extra_job_is_not_resubmitted(sweep):
    add_extra(sweep, "sync")
    sweep.queue("83366", "83376")
    sweep.run_pass()
    sweep.queue("83366", "83376")
    assert not any("syncResults.sh" in l for l in sweep.run_pass())


def test_pending_extra_job_does_not_keep_finished_sweep_alive(sweep):
    for c in CAI:
        sweep.set_state(c, "done 1 1 0")
    for c in PLATE:
        sweep.set_state(f"plate/{c}", "done 1 1 0")
    add_extra(sweep, "sync")
    sweep.queue("1", "2", "3", "4")                      # full: the extra cannot go in
    sweep.run_pass(env={"ONESHOT": "0", "POLL": "1"})    # must exit, not loop
    assert "sweep complete" in (sweep.state_dir / "sweep.log").read_text()


# ---- plate-diagnostics: own state dir, free twins, per-Kn compare --------------
# PLATE=<plate-diagnostics> PLATE_STATE=diag: the state lives in sweep/diag/,
# <Kn>_free runs just before <Kn>_zD25 when Cases/<Kn>_free exists, and
# runCompare.sh (PAIRS=<Kn>) follows once both of a Kn are done.
DIAG_ENV = {"PLATE_STATE": "diag"}


def add_twins(sweep, kns=("Kn100", "Kn10", "Kn1", "Kn0p1", "Kn0p01", "Kn0p001", "Kn0p0001")):
    for kn in kns:
        sweep.plate_case(f"{kn}_free").mkdir(parents=True)
    (sweep.plate / "runCompare.sh").write_text("#PBS -N diag-compare\n")


def test_plate_state_knob_keeps_old_state_apart(sweep):
    sweep.set_state("plate/Kn100_zD25", "done 1 1 0")          # the production sweep's
    sweep.queue("83366", "83376")
    assert sweep.run_pass(env=DIAG_ENV)[0] == "Kn100_zD25 -N pm-Kn100_zD25 runMesh.sh"
    assert sweep.state("diag/Kn100_zD25").split()[0] == "meshing"
    assert sweep.state("plate/Kn100_zD25") == "done 1 1 0"


def test_free_twin_runs_just_before_its_zd25(sweep):
    add_twins(sweep)
    order = sweep.plate_cases()
    assert order[:4] == ["Kn100_free", "Kn100_zD25", "Kn100_zD50", "Kn100_zD100"]
    assert order.index("Kn0p0001_free") == order.index("Kn0p0001_zD25") - 1
    assert len(order) == 28


def test_case_list_override(sweep):
    add_twins(sweep)
    assert sweep.plate_cases_env({"SWEEP_PLATE_CASES": "Kn100_free,Kn100_zD25"}) == \
        ["Kn100_free", "Kn100_zD25"]


def _both_done(sweep, kn="Kn100"):
    sweep.set_state(f"diag/{kn}_free", "done 1 1 0")
    sweep.set_state(f"diag/{kn}_zD25", "done 2 1 0")


def test_compare_submitted_once_pair_is_done(sweep):
    add_twins(sweep)
    _both_done(sweep)
    sweep.queue("83366", "83376")
    new = sweep.run_pass(env=DIAG_ENV)
    assert new[0] == "plate -N dc-Kn100 -v PAIRS=Kn100 runCompare.sh"
    assert sweep.state("diag/compare-Kn100").split()[:2] == ["running", "90000"]
    sweep.queue("83366", "83376", "90000", "90001")
    assert not any("runCompare" in l for l in sweep.run_pass(env=DIAG_ENV))


def test_compare_waits_for_both_runs(sweep):
    add_twins(sweep)
    sweep.set_state("diag/Kn100_free", "done 1 1 0")
    sweep.set_state("diag/Kn100_zD25", "post 2 1 0")
    sweep.queue("83366", "83376", "2")
    assert not any("runCompare" in l for l in sweep.run_pass(env=DIAG_ENV))
    assert sweep.state("diag/compare-Kn100").split()[0] == "pending"


def test_compare_done_needs_completed_line(sweep):
    add_twins(sweep)
    _both_done(sweep)
    sweep.set_state("diag/compare-Kn100", "running 90005 1 0")
    (sweep.plate / "dc-Kn100.o90005").write_text("<<< Completed: diagnostics compare Kn100\n")
    sweep.queue("83366", "83376")
    sweep.run_pass(env=DIAG_ENV)
    assert sweep.state("diag/compare-Kn100").split()[0] == "done"


def test_compare_without_completed_line_is_comparefailed(sweep):
    add_twins(sweep)
    _both_done(sweep)
    sweep.set_state("diag/compare-Kn100", "running 90005 1 0")
    (sweep.plate / "dc-Kn100.o90005").write_text(            # the environment loaded, then it died
        "<<< Completed: load OpenFOAM environment\n### Kn100\n")
    sweep.queue("83366", "83376")
    sweep.run_pass(env=DIAG_ENV)
    assert sweep.state("diag/compare-Kn100").split()[0] == "comparefailed"


def test_compare_skipped_when_a_run_failed_and_sweep_can_finish(sweep):
    add_twins(sweep, kns=("Kn100",))
    for c in CAI:
        sweep.set_state(c, "done 1 1 0")
    for c in ["Kn100_free"] + PLATE:
        sweep.set_state(f"diag/{c}", "done 1 1 0")
    sweep.set_state("diag/Kn100_free", "failed 1 1 0")
    sweep.queue()
    sweep.run_pass(env={**DIAG_ENV, "ONESHOT": "0", "POLL": "1"})   # must exit, not loop
    assert sweep.state("diag/compare-Kn100").split()[0] == "skipped"
    log = (sweep.state_dir / "sweep.log").read_text()
    assert "sweep complete" in log and "diag/compare-Kn100=skipped" in log


def test_no_runcompare_means_no_compare(sweep):
    for kn in ("Kn100",):
        sweep.plate_case(f"{kn}_free").mkdir(parents=True)
    _both_done(sweep)
    sweep.queue("83366", "83376")
    assert not any("runCompare" in l for l in sweep.run_pass(env=DIAG_ENV))


def test_two_node_marker_read_from_plate_state_dir(sweep):
    for c in PLATE[:PLATE.index("Kn0p001_zD25")]:
        sweep.set_state(f"diag/{c}", "done 1 1 0")
    (sweep.plate_case("Kn0p001_zD25") / "runCase.sh").write_text("#PBS -l nodes=2:ppn=192\n")
    sweep.set_state("diag/Kn0p001_zD25", "ready - 0 0")
    (sweep.state_dir / "plate").mkdir(exist_ok=True)
    (sweep.state_dir / "plate" / "2node.ok").touch()          # the production marker: not this one
    sweep.queue("83366", "83376")
    assert not any("pr-Kn0p001_zD25" in l for l in sweep.run_pass(env=DIAG_ENV))
    sweep.queue("83366", "83376")
    (sweep.state_dir / "diag" / "2node.ok").touch()
    assert sweep.run_pass(env=DIAG_ENV)[0] == "Kn0p001_zD25 -N pr-Kn0p001_zD25 runCase.sh"


def test_twin_done_log_names_no_results(sweep):
    add_twins(sweep)
    sweep.set_state("diag/Kn100_free", "post 90001 1 0")
    sweep.set_state("diag/Kn100_zD25", "post 90002 1 0")
    sweep.queue("83366", "83376")
    sweep.run_pass(env=DIAG_ENV)
    log = (sweep.state_dir / "sweep.log").read_text()
    twin = [l for l in log.splitlines() if "Kn100_free: done" in l]
    assert twin and "results" not in twin[0]
    plate = [l for l in log.splitlines() if "Kn100_zD25: done" in l]
    assert plate and "results" in plate[0]
