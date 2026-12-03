# uniGas field archives: all time steps (design, short)

Supersedes the "latest step only" part of 2026-11-26-unigas-field-pack-design.md.

## Intent
The owner wants every written time step of each uniGas case (cai2012-unigas
and plate-unigas) archived to home, so that the full time history can be
opened in ParaView, not just the last step.

## Scope
- Goals:
  - archive every numeric time directory of every case;
  - store the mesh once per case;
  - a re-run packs only the steps that are new, so running cases are picked
    up incrementally.
- Non-goals (unchanged from the earlier design):
  - `lagrangian/`;
  - `processor*/`;
  - logs and `results/`, which `syncResults.sh` already handles.
- Anti-goals:
  - packing a time step that is still being written, then skipping it
    forever because its archive exists;
  - re-copying the 1 GB mesh into every step;
  - writing anywhere outside `$DEST`.

## Approaches
1. **One archive per step, plus a mesh archive per case (picked by the
   owner).**
   - Incremental and does not duplicate the mesh.
   - The cost is many files to download.
2. One archive per case with all steps.
   - Simplest to download.
   - Has to be rebuilt in full whenever a step is added: tens of GB each
     time, and it does not fit in shortq.
3. Option 1 with a step filter (`STEPS=latest|sampling|all`).
   - The owner chose all steps, so the filter is not needed.

## Design
- **Script.** Same script, `cases/packFields.sh`, rewritten in place.
- **Layout.** Under `$DEST/<family>/<case>/` (default `DEST=~/unigas-fields`):
  - `<case>_mesh.tar.gz` holds `constant/`, `system/` and an empty
    `<case>.foam`;
  - `<case>_t<time>.tar.gz` holds `<time>/` without `lagrangian/`, one
    archive per numeric time directory in the case root, including `0`.
  - Each archive unpacks to `<case>/...`, so extracting all of a case's
    archives into one folder gives a case ParaView can open with every
    step.
- **Skip rule.** An archive that already exists is skipped. The mesh
  archive is packed once and not refreshed (my call: polyMesh does not
  change, and `system/` edits do not matter for viewing).
- **Running cases.** A time directory with any file modified in the last
  30 minutes is skipped this run and logged as "in progress", so a
  half-written step is never archived (my call; override with
  `SETTLE_MIN`).
- **Writes.** Unchanged from the earlier design:
  - write to `.partial`, then `mv` to the final name;
  - one failure warns, the remaining cases continue, and the job exits 1
    at the end;
  - `DRYRUN=1` lists what would be packed, with source sizes and a total.
- **Old flat archives.** `$DEST/<family>/<case>_t*.tar.gz` from the
  latest-only version are left untouched. The script prints a note that
  they duplicate the new layout and can be deleted by hand. The
  `_replaced/` logic goes away, because the new layout never replaces an
  archive.
- **Job.** `normalq`, `walltime=24:00:00`, `nodes=1:ppn=16` (my call:
  hundreds of steps will not finish within shortq's 2 hours). Because
  finished steps are skipped, a run cut off by the walltime simply resumes
  on the next submit.
- **Log.** `pack.log` gets one line per run, with counts for archived,
  skipped, in progress and bytes.

## Added after the final review
- A case holding only `0/` is not packed yet: Allmesh can still re-mesh it and
  re-initialise `0/`. Once a later step exists the mesh is final.
- A case with `REBALANCE_FAILED` is skipped, because it may hold a partial
  reconstruction.
- A root `<t>/` missing entries that `processor0/<t>/` has is treated as a
  partial reconstruction and skipped for this run.

## Left to the builder
- Update `cases/tests/test_packFields.sh` to cover:
  - several steps per case and the mesh archive;
  - the in-progress skip, made testable with `SETTLE_MIN=0` or `touch -d`;
  - a re-run that adds only new steps;
  - `lagrangian/` and `processor*/` excluded.
