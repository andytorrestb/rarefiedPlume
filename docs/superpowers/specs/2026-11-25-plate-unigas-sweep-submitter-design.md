# Plate-unigas sweep: one submitter for both families — design (short)

Date: 2026-11-25. Size: a small change (one script generalised, one generator option, a restart).

## Intent

Mesh, run and post-process all 21 plate-impingement cases (`cases/plate-unigas`,
7 Kn_e × z/D 25/50/100) unattended, through the same background submitter that
manages the cai2012-unigas sweep, without disturbing the cai2012 jobs in flight
(83366 Kn0p001, 83376 Kn0p0001; ~3 days of walltime left). Thesis work; no
deadline pressure. Cheapest cases first.

## Goals / non-goals / anti-goals

- **Goal:** all 21 cases reach `done` (results/ written by runPost.sh) with no hand-holding beyond reading the log.
- **Goal:** the quarter domain as configured (symmetry planes y = 0, z = 0) — no geometry change.
- **Non-goal:** validating results, the cost model, changing any cai2012 case.
- **Anti-goal:** a cai2012 job cancelled, duplicated, or left unmonitored; exceeding VEGA's 4-queued-jobs limit.

## Approaches

- **A. A second submitter for plate-unigas beside `runSweep.sh`.** Leaves the running
  process alone; two processes count the same 4 slots, so they can occasionally race for a 5th.
- **B. Generalise `runSweep.sh` to manage both families, then restart it. (Chosen.)**
  One arbiter for the queue, one log. Costs a stop/restart of the live submitter; acceptable
  because the submitter keeps its state in `sweep/*.state` and never touches jobs, and the
  cai2012 jobs have ~3 days before the submitter needs to act on them.

## Decisions (the user's)

- All 21 cases, Kn0p0001 included, in the current configuration.
- Order: Kn_e 100 → 10 → 1 → 0.1 → 0.01 → 0.001 → 0.0001.
- Kn_e 100 … 0.01: 1 node, 192 ranks. Kn_e 0.001 and 0.0001: 2 nodes, **384** ranks.
- Jobs go through `msub` (never qsub); login node only sleeps and polls.

## Design (my calls, marked)

1. **Ranks for the dense cases.** Add a per-Kn override of `dsmc.n_subdomains` to
   `study.yaml` (Kn0p001, Kn0p0001 → 384) and teach `generate_cases.py` /
   `plumetools.plateugf.generation` to apply it and to write
   `#PBS -l nodes=2:ppn=192` into that case's `runCase.sh`. Regenerate only those six
   cases (`--only …`); none holds results. *Call:* override in study.yaml rather than
   hand-editing generated files, which say "do not edit".
2. **Multi-node MPI.** Confirm `mpirun -np 384` in Allrun spreads across both PBS nodes
   (OpenMPI with Torque/tm support, or pass `--hostfile $PBS_NODEFILE`). *Builder must verify*
   before the first 384-rank job; a short shortq test is fine.
3. **Order within a Kn_e:** z/D 25 → 50 → 100 (fewest steps first). *Call.*
4. **Plate per-case pipeline** in the submitter: `pending → mesh (runMesh.sh) → run
   (runCase.sh, resubmit on walltime) → post (runPost.sh) → done`; a failed mesh marks the
   case `meshfailed` and moves on. Finished check: `python -m plumetools.plateugf finished`.
   Every phase is one queued job, so a case never holds two slots at once.
5. **Queue order across families:** cai2012 jobs keep priority (its two remaining cases
   resubmit/post as today); plate cases fill whatever slots are free, in the order above.
6. **State keys:** cai2012 keys unchanged (no migration); plate keys `plate/<case>.state`
   under the same `sweep/` dir. Log lines prefixed with the family.
7. **Limits:** MAX_TRIES 15 per case (as now); revisit for plate Kn0p0001 once its first run
   gives a rate. Kn0p0001 mesh jobs get `walltime=120:00:00` (serial snappyHexMesh at
   24–34M cells may exceed the template's 48 h). Node memory is ~1.5 TB, so the 106–147 GB
   estimate is not a constraint. *Calls.*
8. **Restart procedure:** dry-run the new script's plan (prints what it would submit, submits
   nothing) → back up `sweep/` → `kill` the old PID (its trap logs the stop) → start the new
   one with `nohup setsid` → check the log shows 83366/83376 recognised as running and no
   duplicate submission.
9. **Quarter-domain check:** after each mesh, confirm the y0/z0 symmetry patches exist
   (Allmesh's `flatten-symmetry` step already requires them); no other geometry work.

## Left to the builder

Where the per-family hooks live in the script (functions vs. a small table), the dry-run
flag's name, and the exact log wording.
