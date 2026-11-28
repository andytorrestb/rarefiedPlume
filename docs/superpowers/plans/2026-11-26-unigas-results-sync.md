# uniGas Results Sync Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An msub job that copies family-level and per-case results of cai2012-unigas and plate-unigas into `~/unigas-results/`, skipping unchanged files and keeping old versions of replaced ones.

**Architecture:** One bash script, `cases/syncResults.sh`, with a PBS header. It runs one `rsync` per family with include filters and `--backup --backup-dir`, then appends a summary line to `sync.log`. A bash test builds a fake source tree in a temp dir and runs the script outside PBS through `SRC_ROOT`/`DEST` overrides.

**Tech Stack:** bash, rsync (`/usr/bin/rsync`), PBS/Moab (`msub`).

**Spec:** `docs/superpowers/specs/2026-11-26-unigas-results-sync-design.md`

## Global Constraints

- Submit with `msub`, never `qsub`. The queue is `shortq`, with `nodes=1:ppn=1` and `walltime=0:30:00`.
- Default destination is `$HOME/unigas-results`; `DEST` overrides it.
- Families: `cai2012-unigas`, `plate-unigas`, both under `cases/`.
- Copy only `<family>/results/**` and `<family>/Cases/*/results/**`. Exclude `*.lock`.
- Never pass `--delete`.
- Superseded files go to `$DEST/_replaced/<YYYY-MM-DD_HHMM>/<family>/<original relative path>`.
- `DRYRUN=1` means rsync `-n`, with nothing written. That includes `sync.log` and `_replaced/`.
- Log line appended to `$DEST/sync.log`: `<ISO time> job=<PBS_JOBID|local> copied=<n> replaced=<n>`.
- The script writes nothing outside `$DEST`.

## Review Focus

- A family missing on disk, or a family with no `Cases/` yet: the script warns, skips that family, and the other one still syncs.
- A file name shared across families (`totals.csv`): both copies are kept, each under its own family path.
- Running a second time with no changes: `copied=0 replaced=0`, and no new `_replaced/` dir is created.
- Paths with spaces or odd characters inside results: they're copied intact (rsync quoting, `"$var"` everywhere).
- A run started outside PBS with no `SRC_ROOT`: the script defaults to its own directory (`cases/`) and does not fail on the unset `PBS_O_WORKDIR`.

---

### Task 1: syncResults.sh with local test

**Files:**
- Create: `cases/syncResults.sh` (executable)
- Test: `cases/tests/test_syncResults.sh` (executable)

**Interfaces:**
- Produces: `syncResults.sh`, driven by the env vars `SRC_ROOT` (default: `$PBS_O_WORKDIR` if set, else the script's dir), `DEST` (default `$HOME/unigas-results`), `DRYRUN` (0/1) and `STAMP` (default `date +%F_%H%M`; tests override it). Exit 0 on success. Prints `<family>: copied=<n> replaced=<n>` per family.

- [ ] **Step 1: Write the failing test** `cases/tests/test_syncResults.sh`. It uses `set -eu` and `T=$(mktemp -d)`, builds `$T/src/{cai2012-unigas,plate-unigas}/results/family/totals.csv` (different content), `$T/src/cai2012-unigas/Cases/Kn1_np1x/{results/centerline.csv,log.uniGasFoam,processor0/x}`, `$T/src/cai2012-unigas/results/cost-model.yaml.lock`, and `$T/src/plate-unigas/Cases/Kn1_zD50/results/my plot.png`. It then asserts the following, each with `fail "<msg>"`:
  1. `DRYRUN=1 SRC_ROOT=$T/src DEST=$T/dst STAMP=s0 syncResults.sh`: `$T/dst` has no regular files.
  2. First real run (`STAMP=s1`): both `totals.csv` files exist with their own content; `Kn1_np1x/results/centerline.csv` and `Kn1_zD50/results/my plot.png` exist; `log.uniGasFoam`, `processor0` and `*.lock` are absent; `sync.log` has 1 line containing `copied=4 replaced=0`.
  3. Second run with nothing changed (`STAMP=s2`): the new `sync.log` line has `copied=0 replaced=0`, and `$T/dst/_replaced/s2` does not exist.
  4. Change cai `totals.csv` (new content plus `touch -d '+1 min'`), then run (`STAMP=s3`): the dst file has the new content, and `_replaced/s3/cai2012-unigas/results/family/totals.csv` has the old content; `replaced=1`.
  5. Delete the source `centerline.csv`, then run (`STAMP=s4`): the dst copy still exists.
  6. `rm -rf $T/src/plate-unigas`, then run (`STAMP=s5`): exit 0, stderr contains `WARNING: plate-unigas`.
  
  It ends with `echo PASS`.

- [ ] **Step 2: Run it.** Command: `bash cases/tests/test_syncResults.sh`. Expected: FAIL, with `syncResults.sh` not found.

- [ ] **Step 3: Implement `cases/syncResults.sh`.**
  - Use a PBS header in the style of `cai2012-unigas/runBuild.sh` (`-q shortq`, `-l walltime=0:30:00`, `-l nodes=1:ppn=1`, `-N unigas-sync`), `set -eo pipefail`, and the same ERR trap.
  - Header comments list the usage lines: `msub cases/syncResults.sh`, `msub -v DRYRUN=1 ...` and `msub -v DEST=... ...`.
  - Per family, run `rsync -a --itemize-changes [-n] --backup --backup-dir="$DEST/_replaced/$STAMP/$fam" --include='/results/***' --include='/Cases/' --include='/Cases/*/' --include='/Cases/*/results/***' --exclude='*.lock' --exclude='*' "$SRC_ROOT/$fam/" "$DEST/$fam/"`. The `*.lock` exclude must come before the `***` includes, so put it first.
  - Count with itemize output: lines matching `^>f\+{9}` are copied and other lines matching `^>f` are replaced.
  - Create `$DEST` and append `sync.log` only when `DRYRUN` is not 1.

- [ ] **Step 4: Run the test.** Command: `bash cases/tests/test_syncResults.sh`. Expected: `PASS`. This takes well under a minute on tiny files, so it's fine on the login node.

### Task 2: Real dry run, then real sync via msub

**Files:** none new.

- [ ] **Step 1:** From `cases/`, run `msub -v DRYRUN=1 syncResults.sh`. When the job ends, check that `unigas-sync.o<id>` lists the files of both families, that there are no `processor*` or log files, and that `~/unigas-results` was not created.
- [ ] **Step 2:** Run `msub syncResults.sh`. Check that `~/unigas-results/{cai2012-unigas,plate-unigas}/results/family/totals.csv` exist, that `du -sh ~/unigas-results` is about 250–300 MB, and that `sync.log` has one line.
- [ ] **Step 3:** Run `msub syncResults.sh` again. Expected: the `sync.log` line shows `copied=0 replaced=0`, unless the sweep has written new results in the meantime.
