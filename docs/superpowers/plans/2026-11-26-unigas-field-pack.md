# uniGas Field Pack Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `cases/packFields.sh` — an msub job that writes one `.tar.gz` per uniGas case holding its latest time step (minus `lagrangian/`), `constant/`, `system/` and `<case>.foam`, into `~/unigas-fields/`.

**Architecture:** One bash script; per case: find latest numeric root time dir, skip if archived, else `tar | pigz` to `.partial`, `mv`, then move older archives of that case to `_replaced/`. Local bash test on a fake tree via `SRC_ROOT`/`DEST`/`STAMP`.

**Tech Stack:** bash, GNU tar, `/usr/bin/pigz`, PBS/Moab `msub`.

**Spec:** `docs/superpowers/specs/2026-11-26-unigas-field-pack-design.md`

## Global Constraints

- Families `cai2012-unigas`, `plate-unigas`; cases = `<family>/Cases/*/`.
- PBS: `-q shortq`, `-l nodes=1:ppn=16`, `-l walltime=2:00:00`, `-N unigas-fields`. Submit with `msub`.
- `DEST` default `$HOME/unigas-fields`; archive path `$DEST/<family>/<case>_t<time>.tar.gz`, top folder inside `<case>/`.
- Archive contains `<case>/<time>/` (no `lagrangian/`), `<case>/constant/`, `<case>/system/`, `<case>/<case>.foam` (empty). Nothing from `processor*`, logs, `results/`.
- Latest time: largest numeric (`sort -g`) root dir name; `0` or none → skip with `<family>/<case>: no time step beyond 0, skipped`.
- Write `<archive>.partial`, then `mv`. Older `<case>_t*.tar.gz` → `$DEST/_replaced/<STAMP>/<family>/` only after the new one is complete.
- `DRYRUN=1` writes nothing (no dirs, no log). Per-case failure → `WARNING: <family>/<case>: ...`, continue, exit 1 at end.
- `$DEST/pack.log` line: `<ISO time> job=<PBS_JOBID|local> archived=<n> skipped=<n> replaced=<n> bytes=<n>`.
- Compression threads: `${PBS_NP:-4}`.

## Review Focus

- Time names `0.0557`, `0.06304822`, `1e-05`, `10` sort numerically, not lexically — test uses `0.9` vs `0.10000001` vs `1e-05`.
- A stale `.partial` from an interrupted run is overwritten and does not count as archived — test it.
- Case dir with spaces in a path above it (`SRC_ROOT` with a space) — test uses a temp root with a space.
- Non-numeric dirs that look like times (`0.orig`, `constant`) are not picked as latest — test includes `0.orig`.
- Family missing → warning, other family proceeds (same as syncResults.sh) — test it.

---

### Task 1: packFields.sh with local test

**Files:**
- Create: `cases/packFields.sh`
- Test: `cases/tests/test_packFields.sh`

**Interfaces:**
- Produces: `packFields.sh` env interface `SRC_ROOT` (default `$PBS_O_WORKDIR`, else script dir; `cases/` fallback as in syncResults.sh), `DEST`, `DRYRUN`, `STAMP`. Stdout per case `<family>/<case>: archived|skipped|replaced <file>`.

- [ ] **Step 1: Write the failing test** `cases/tests/test_packFields.sh` (`set -eu`, temp root `"$(mktemp -d)/src root"`). Fake cases: `cai2012-unigas/Cases/A` with time dirs `0`, `0.9`, `0.10000001`, `1e-05`, `0.orig`, `0.9/lagrangian/pos`, `0.9/p`, `0.9/uniform/time`, `constant/polyMesh/owner`, `system/controlDict`, `processor0/0.9/p`, `log.x`; `cai2012-unigas/Cases/B` with only `0/`; `plate-unigas/Cases/C` with `0`, `0.5/p`, constant, system. Asserts:
  1. `DRYRUN=1`: exit 0, DEST does not exist, stdout mentions `A_t0.9.tar.gz`.
  2. Real run `STAMP=s1`: `cai2012-unigas/A_t0.9.tar.gz` and `plate-unigas/C_t0.5.tar.gz` exist; `tar -tzf` of A lists `A/0.9/p`, `A/0.9/uniform/time`, `A/constant/polyMesh/owner`, `A/system/controlDict`, `A/A.foam`, and no `lagrangian`, `processor`, `log.x`, `0.orig`, `A/0/`; no `B_t*`; stdout has `B: no time step beyond 0`; `pack.log` line has `archived=2 skipped=0 replaced=0`; no `*.partial` left.
  3. Rerun `STAMP=s2`: `archived=0 skipped=2`; no `_replaced/s2`.
  4. Add `A/1.5/p`, run `STAMP=s3`: `A_t1.5.tar.gz` exists, `A_t0.9.tar.gz` gone from the family dir and present in `_replaced/s3/cai2012-unigas/`; `replaced=1`.
  5. Stale partial: `echo junk > $DEST/plate-unigas/C_t0.5.tar.gz.partial`, delete `C_t0.5.tar.gz`, run: `C_t0.5.tar.gz` exists and passes `gzip -t`; no `.partial`.
  6. `rm -rf` plate family, run: exit 0, stderr `WARNING: plate-unigas`.
  7. Failure isolation: make `A/1.5/p` unreadable (skip if root) and add `A/2/p`... instead: make `A/system` unreadable after adding `A/2/p`; run: exit non-zero, stderr `WARNING: cai2012-unigas/A`, no `A_t2.tar.gz` and no `.partial`; restore perms.
  Ends `echo PASS`.
- [ ] **Step 2: Run** `bash cases/tests/test_packFields.sh` → Expected: FAIL (script missing).
- [ ] **Step 3: Implement `cases/packFields.sh`.** Latest time: `find "$case" -maxdepth 1 -mindepth 1 -type d -printf '%f\n' | grep -E '^[0-9.eE+-]+$' | sort -g | tail -1`. Archive: `tar -C "$case/.." -cf - --exclude="$name/$t/lagrangian" "$name/$t" "$name/constant" "$name/system"` plus the `.foam` file (create in a temp dir and `tar -C tmp --append` is not possible with a pipe — instead use `--transform`-free approach: write `<case>.foam` via a second `-C "$tmp" "$name/$name.foam"` operand in the same tar command) piped to `pigz -p "$NP"` > `.partial`; check both pipeline statuses (`PIPESTATUS`); on failure `rm -f` the partial.
- [ ] **Step 4: Run** `bash cases/tests/test_packFields.sh` → Expected: `PASS`. Also `bash cases/tests/test_syncResults.sh` → `PASS`.

### Task 2: Real dry run, then real pack via the sweep submitter

- [ ] **Step 1:** `echo "/scratch/torresfa/OpenFOAM/rarefiedPlume/cases -v DRYRUN=1 packFields.sh" > cases/cai2012-unigas/sweep/extra/fields-dry.job` (or `msub` directly if a slot is free). Check `unigas-fields.o<id>`: every finished case listed with a source size, Kn0p001/Kn0p0001 at `0` skipped, `~/unigas-fields` not created.
- [ ] **Step 2:** queue the real run the same way (`fields.job` without `-v DRYRUN=1`). Check: one archive per finished case, `gzip -t` on one archive passes, `tar -tzf` lists no `lagrangian`, `pack.log` one line, job walltime used well under 2 h.
