# uniGas last-time-step field archives — design (short)

## Intent
Make the flow fields of each finished uniGas case easy to download and open
in ParaView on a laptop: one compressed archive per case holding the last
time step and the mesh, kept in a home folder separate from the results sync
(`~/unigas-results`, see 2026-11-26-unigas-results-sync-design.md).

## Scope
- Goals: for every case of cai2012-unigas and plate-unigas, archive the
  latest written time step + mesh as one `.tar.gz`; rerunning skips cases
  already archived at that time; a newer time step gives a new archive and
  the old one is kept aside.
- Non-goals: `lagrangian/` (particles, ~half the size), earlier time steps,
  `processor*/` (decomposed copies), logs, results/ (the results sync has those).
- Anti-goals: a half-written archive that looks complete; archiving a case
  still at time `0`; anything written outside the destination.

## Approaches
1. **Per-case `.tar.gz` (picked).** Compressed (~4-6x on ascii fields),
   one file per case to download, unpacks to an openable case.
2. Uncompressed rsync copy — fastest job, but tens of GB in thousands of
   small files to download.
3. `foamToVTK -latestTime` — smallest, but needs OpenFOAM + compute and
   drops the OpenFOAM case layout.

## Design
- Script `cases/packFields.sh` (my call: sits beside `syncResults.sh`),
  PBS header, `shortq`, `nodes=1:ppn=16`, `walltime=2:00:00` (my call:
  shortq max; tens of GB of reads + pigz on 16 cores should take well under
  an hour). Submitted with `msub`, or queued through the sweep submitter's
  `sweep/extra/<name>.job`.
- Destination `~/unigas-fields/` (`DEST` override). Layout:
  `<family>/<case>_t<time>.tar.gz`.
- Latest time = the largest numeric directory name in the case root (not in
  `processor*`). Cases whose latest time is `0`, or with no time dir, are
  skipped with a log line.
- Archive contents, rooted at a top folder `<case>/`:
  `<time>/` minus `<time>/lagrangian/`, `constant/` (polyMesh +
  dictionaries), `system/`, and an empty `<case>.foam`.
- Written with `tar | pigz -p $PBS_NP` to `<name>.tar.gz.partial`, then
  `mv` to the final name, so an interrupted run never leaves a complete-
  looking archive. A stale `.partial` is removed and redone on the next run.
- Skip rule: `<family>/<case>_t<time>.tar.gz` exists → skip. When a case
  has a newer time, its older `<case>_t*.tar.gz` moves to
  `_replaced/<YYYY-MM-DD_HHMM>/<family>/` after the new one is complete.
  (My call, same as the results sync; costs home space for each old
  archive — delete `_replaced/` by hand when not needed.)
- `DRYRUN=1`: lists what it would archive/skip/replace with source sizes,
  writes nothing.
- Log: one line per run appended to `$DEST/pack.log` (time, job id,
  archived/skipped/replaced counts, bytes written). Per-case lines in the
  job's `.o` file.
- One case failing (tar/pigz error) warns and the rest continue; the job
  exits non-zero at the end.

## Left to the builder
- Test layout: a local bash test like `cases/tests/test_syncResults.sh`
  with a fake case tree (numeric time dirs, `lagrangian/`, `processor0/`).
- Time-name sorting must be numeric (`0.0557` vs `0.06304822` vs `1e-05`).
