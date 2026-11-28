# uniGas results sync to home — design (short)

## Intent
One msub job that copies the results of both uniGas families (cai2012-unigas,
plate-unigas) from /scratch into a dedicated folder in the home directory,
skipping files already copied and unchanged, so results survive outside scratch.

## Scope
- Goals: copy family-level `results/` and every `Cases/<case>/results/` of both
  families; incremental (unchanged files skipped); old versions of regenerated
  files kept.
- Non-goals: case data (time dirs, processor*, logs), Smoke/, Prototype/,
  other case families.
- Anti-goals: one family's `totals.csv`/`lines.csv` overwriting the other's;
  silently losing a previous version of a plot.

## Approaches
1. Plain rsync mirror — simplest; regenerated files overwrite old ones.
2. **Mirror + dated history of replaced files (picked).** rsync `--backup
   --backup-dir`; main tree is always latest, superseded copies move to
   `_replaced/<timestamp>/` with their original relative path.
3. Dated hard-linked snapshots (`--link-dest`) — full history, but a new tree
   per run; harder to browse for "latest".

Picked 2: latest results in one place, nothing lost, extra space only on change.

## Design
- Destination: `~/unigas-results/` (my call), layout mirrors source paths:
  `<family>/results/...`, `<family>/Cases/<case>/results/...`.
- Script: `cases/syncResults.sh` (my call: shared by both families, so it sits
  next to them rather than inside one). Submitted with `msub` on `shortq`,
  1 core, 30 min walltime.
- One rsync per family with include filters (`results/***`,
  `Cases/*/results/***`, exclude everything else and `*.lock`), `-a`
  (size+mtime skip), `--backup --backup-dir=../_replaced/<YYYY-MM-DD_HHMM>`.
  Never `--delete`: a file removed on scratch stays in home.
- Variables via `msub -v`: `DEST=` override, `DRYRUN=1` (rsync `-n`, lists what
  would be copied/replaced).
- Log: rsync `--itemize-changes` summary in the job's .o file; a one-line
  record appended to `~/unigas-results/sync.log` (time, job id, files copied,
  files replaced).
- Writes only under the destination; safe to run while sweep jobs are running
  (it reads scratch, never touches the uniGasFoam libs on /home2).
