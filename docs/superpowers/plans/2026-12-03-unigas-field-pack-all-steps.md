# uniGas field archives: all time steps (implementation plan)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `cases/packFields.sh` archives every time step of every uniGas
case, one `.tar.gz` per step, plus one mesh archive per case. It packs
incrementally and is safe to run while cases are running.

**Architecture:**
- This rewrites the bash script in place.
- The per-case loop becomes: pack the mesh archive if it is missing, then
  loop over every numeric time directory and pack the ones that are missing
  and settled.
- Kept from the current script:
  - writing to `.partial` and then `mv`;
  - per-case warnings, with exit 1 at the end;
  - `DRYRUN`;
  - `pack.log`.
- The `_replaced/` logic is removed.

**Tech Stack:** bash, tar, pigz, PBS/Moab (`msub`).

**Spec:** `docs/superpowers/specs/2026-12-03-unigas-field-pack-all-steps-design.md`

## Global Constraints
- Writes only under `$DEST`. The default is `$HOME/unigas-fields`.
- Layout:
  - `$DEST/<family>/<case>/<case>_mesh.tar.gz` holds `constant/`, `system/`
    and an empty `<case>.foam`;
  - `$DEST/<family>/<case>/<case>_t<time>.tar.gz` holds `<time>/` minus
    `<time>/lagrangian`;
  - every archive is rooted at `<case>/`.
- Time directories match `^[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$` in the
  case root, `0` included. Nothing comes from `processor*`.
- Existing archives are skipped. The mesh archive is never refreshed.
- Settling: a directory (`<time>/`, or `constant/` for the mesh) is skipped
  and counted as `inprogress` when any file in it has an mtime newer than
  `SETTLE_MIN` minutes. The default is `SETTLE_MIN=30`.
- PBS header: `-q normalq`, `-l walltime=24:00:00`, `-l nodes=1:ppn=16`,
  `-N unigas-fields`.
- Old flat archives `$DEST/<family>/<case>_t*.tar.gz` are never touched.
  When any exist, one line is printed:
  `NOTE: <n> old latest-only archive(s) in $DEST/<family>/ duplicate the new layout; delete by hand when satisfied`.
- `pack.log` line:
  `<iso time> job=<id> archived=<n> skipped=<n> inprogress=<n> bytes=<n>`.
- `DRYRUN=1` prints one `would pack` line per archive, each with its source
  size, plus a final `dry-run total: <human size>` line. It writes nothing.

## Review Focus
1. **Walltime kill mid-archive.** The next run deletes the stale `.partial`
   and packs that step again. This is covered by the stale-partial test.
2. **`constant/` still being written by a re-mesh** (plate Kn0p0001_zD100).
   The mesh archive must wait until it settles, just like a time step does.
   The test touches `constant/`.
3. **Exponent time names such as `1e-05`.** They are packed as their own
   step, under their literal name.
4. **Old flat archives in `$DEST/<family>/`.** They must stay byte-identical
   and trigger the NOTE line.
5. **A case directory with no time dirs at all** (plate Kn0p0001_zD100 is
   empty right now). It is skipped with
   `<family>/<case>: no time directories, skipped` and is not an error.

---

### Task 1: All-steps packer, with its test

**Files:**
- Modify: `cases/packFields.sh` (header comment, PBS lines and the per-case
  loop; remove `latest_time` and `_replaced`)
- Test: `cases/tests/test_packFields.sh` (rewritten)

**Interfaces:**
- Consumes: env `SRC_ROOT`, `DEST`, `DRYRUN`, `SETTLE_MIN` (new) and
  `PBS_NP`. `STAMP` is no longer needed and is dropped.
- Produces: the archive layout and the `pack.log` format from Global
  Constraints.

- [ ] **Step 1: Rewrite the test.** Keep the existing fixture style: the
  space in the path, case A with `0`, `0.10000001`, `1e-05`, `0.orig`,
  `0.9/lagrangian`, `processor0`; B with only `0`; C in plate. Run every
  call with `SETTLE_MIN=0`, unless the call is testing settling. Assertions:
  1. **Dry run.**
     - Exit 0, and `$D` is not created.
     - Output contains `A_t0.9.tar.gz`, `A_mesh.tar.gz` and `dry-run total:`.
  2. **First run.**
     - These archives exist under `$D/cai2012-unigas/A/`:
       `A_mesh.tar.gz`, `A_t0.tar.gz`, `A_t1e-05.tar.gz`,
       `A_t0.10000001.tar.gz`, `A_t0.9.tar.gz`. There are no others,
       because `0.orig` is not a time.
     - `B/B_mesh.tar.gz` and `B/B_t0.tar.gz` exist.
     - `A_t0.9` contains `A/0.9/p` and `A/0.9/uniform/time`. It contains
       nothing matching `lagrangian`, `processor`, `constant` or `system`.
     - `A_mesh` contains `A/constant/polyMesh/owner`,
       `A/system/controlDict` and `A/A.foam`. It contains no time dir.
     - The `pack.log` line ends with `archived=10 skipped=0 inprogress=0`.
       A has 5 archives, B has 2 and C has 3 (mesh, t0, t0.5).
     - No `.partial` files remain.
  3. **Rerun.** `archived=0 skipped=10`.
  4. **New step.** Add `A/1.5`. The next run gives `archived=1`, and
     `A_t0.9` is still present.
  5. **Settling.** Add `C/0.7`, then run with `SETTLE_MIN=30`.
     - Output contains `plate-unigas/C: 0.7 in progress`, and
       `C_t0.7.tar.gz` does not exist.
     - Run again after `touch -d '2 hours ago'` on the files in `C/0.7`:
       it is now packed.
  6. **Mesh settling.** Create case D with `0/`, `constant/polyMesh/owner`
     and `system/`. Run with `SETTLE_MIN=30`.
     - `D_mesh.tar.gz` does not exist, and output contains
       `D: mesh in progress`.
  7. **Stale partial.** Keep the current test 5, with the new paths.
  8. **One case failing.** Keep the current test 6: chmod `A/2`, which is
     unreadable, and C still gets packed.
  9. **Old flat archive.** Create `$D/cai2012-unigas/A_t0.9.tar.gz` with
     the content `old`.
     - After a run, the file still contains `old`.
     - Output contains `NOTE: 1 old latest-only archive(s)`.
  10. **Empty case.** `mkdir $S/plate-unigas/Cases/E`. Output contains
      `plate-unigas/E: no time directories, skipped`, and the exit code
      is 0.
  11. **Missing family.** Keep the current test 7.

- [ ] **Step 2: Run the test and confirm it fails.**
  Run: `bash cases/tests/test_packFields.sh`.
  Expected: `FAIL: ...`, because the new layout is missing.

- [ ] **Step 3: Implement the changes in `cases/packFields.sh`.**
  - Add helper `time_dirs <case>`. It prints every matching dir name, one
    per line, sorted with `sort -g`.
  - Add helper `settled <dir>`. It returns 0 when
    `find <dir> -newermt "-${SETTLE_MIN} minutes" -print -quit` prints
    nothing.
  - Add `pack <key> <out> <tar args...>`. Move the existing
    `.partial` / PIPESTATUS / warn block into it, so the mesh archive and
    the step archives share one code path. It updates `archived` and
    `bytes`, or `errors`.
  - Update the header comment to describe the new layout, `SETTLE_MIN`,
    and how to resubmit after a walltime kill.

- [ ] **Step 4: Run the test and confirm it passes.**
  Run: `bash cases/tests/test_packFields.sh`.
  Expected: `PASS`.
  Also run `bash -n cases/packFields.sh`.

- [ ] **Step 5: Commit** (only these files, because the tree has unrelated
  edits):

```bash
git add cases/packFields.sh cases/tests/test_packFields.sh \
  docs/superpowers/specs/2026-12-03-unigas-field-pack-all-steps-design.md \
  docs/superpowers/plans/2026-12-03-unigas-field-pack-all-steps.md
git commit -m "feat(packFields): archive every time step, mesh once per case"
```

### Task 2: Dry run on VEGA (owner submits)
- [ ] Ask the owner to submit
  `cd cases && msub -v DRYRUN=1 packFields.sh`. Read `unigas-fields.o<id>`:
  the `dry-run total:` line gives the cost in home space. The owner decides
  whether to submit the real `msub packFields.sh`.
