# uniGas runs: re-split by measured particles every 24 h inside the job (design)

Approved in outline by the owner on 2026-11-26 in conversation (approach, 24 h
period, freeze during sampling). Follows
[`2026-11-25-plate-unigas-weighted-split-design.md`](2026-11-25-plate-unigas-weighted-split-design.md),
whose predicted weights were accepted as "blind to collisions at low Kn_e";
this design is what that blindness now costs.

## Why

The low-Kn runs take weeks to months; Cai Kn0p0001 (~48 days) was cancelled.
Output is not the cost: each write takes 10–20 s, about 0.1% of the run.
The cost is load imbalance. Each step waits for the busiest rank, and the
per-rank particle counts at the latest checkpoints are:

| case | split | ranks | busiest ÷ mean |
|---|---|---|---|
| Cai Kn0p001 (job 84145, running) | `simple` 4×6×8 | 192 | 7.6× (median rank 8k, top four ~630k) |
| Cai Kn0p0001 (cancelled) | `simple` | 192 | ~34× (log's `Maximum imbalance`) |
| plate Kn0p001_zD25 (84375, running) | scotch, predicted weights | 384 | 5.0× |
| plate Kn0p01_zD25 (finished) | scotch, predicted weights | 384 | 2.8× |

(`Maximum imbalance` in log.uniGasFoam is 100·(max − mean)/mean of particles
per rank, from `uniGasDynamicLoadBalancing.C`.)

Success: the long low-Kn cases finish in a fraction of their present time,
with results bit-for-bit as trustworthy as today's.

## Goals

- Every 24 h of wall clock, inside the same job, stop the solver cleanly,
  re-split the case by the **measured** particles per cell, and continue,
  so that the queue spot is kept (the cluster is busy).
- Works for both families: Cai (`cases/cai2012-unigas`) and plate
  (`cases/plate-unigas`).
- Ready for the next submissions, including the queued plate
  Kn0p001_zD100 (job 84601, may be changed) and the Kn0p0001 cases.

## Non-goals

- Rebalancing during the sampling leg (see Freeze, below).
- `redistributePar`, or dynamic load balancing inside uniGasFoam. No
  solver rebuild.
- Changing the physics: `nEquivalentParticles`, `maxTimeStepMCTRatio`,
  `endTime`s stay as they are.

## Anti-goals (a failure even if it runs)

- **Touching the running jobs** 84145 (Cai Kn0p001), 84375 and 84386 (plate
  Kn0p001_zD25/zD50) in any way, including editing a file they will read
  later (see Constraints).
- Silently corrupting or resetting the sampled time averages that are
  compared with Cai's analytical solution.
- Losing or duplicating particles across a re-split.

## Constraints

- **Running bash scripts.** bash reads a script while it runs, and those jobs run
  `bash ./Allrun` from the case directory. Never edit or replace
  `Cases/<running case>/Allrun` while that job runs. PBS/Torque runs its own
  copy of the submitted `runCase.sh`, so editing the case's `runCase.sh`
  should be safe. **The builder must confirm this on VEGA before relying on
  it.**
- **Shared Python.** The running jobs still call `plumetools` (`resume-plan`,
  `mark-restart`, reconstruct/convert, post). New code goes in new modules
  and new subcommands only. Existing functions and CLI behaviour stay
  unchanged by default.
- **No rebuild.** Never rebuild uniGasFoam while jobs run (NFS, SIGBUS).
  None is needed.
- **VEGA rules.** Submit with `msub`. Nothing over about 1 min on the login
  node. At most 4 queued jobs per user, so a test job competes with the
  sweep for a slot.
- `/home2` and `/scratch` are NFS. Expect slow small-file I/O on 384
  processor directories.

## The averaging hazard, and the freeze

uniGas keeps its running time averages per rank in
`processorN/<t>/uniform/volFieldsMethod_<field>`, a `localIOdictionary` of
lists indexed by that rank's own cells (`uniGasVolFields::readIn/writeOut`,
with `averagingAcrossManyRuns true`). `reconstructPar`/`decomposePar` do not
remap these. After a re-split every rank would read lists sized for another
rank's cells. The existing "latest" re-decompose path in `Allrun` has only
ever run at t = 0, so it has never met this.

What the case dictionaries guarantee (`system/fieldPropertiesDict`):

- `Ar` (the sampled mean) resets at every write until `average_start_s`
  (`resetAtOutputUntilTime`), then accumulates to the end.
- `ArWindow` resets at every write through the end.

So in the **startup leg** every checkpoint's accumulators are zero. This was
confirmed in the live checkpoints: `nTimeSteps 0; timeCounter 0;` on Cai
Kn0p001 t = 0.016714492 and plate Kn0p001_zD25 t = 0.01991646. After a
re-split these files can be deleted from every rank, and uniGas starts
fresh, correctly sized accumulators (it reads them `READ_IF_PRESENT`).

**Freeze (owner's decision):**

- Re-split every 24 h through the startup leg.
- Re-split once more at the first start of the sampling leg (the checkpoint
  at `average_start_s`).
- Never re-split after that.

The startup leg is most of each run: 80% of Cai Kn0p001 (0.050 of 0.063 s)
and about two-thirds of the plate runs. The flow should be roughly steady
by sampling, so the split from the start of sampling should stay good.

**Self-enforcing check:** a re-split proceeds only if, on every rank, every
`uniform/volFieldsMethod_*` at the resume time has `nTimeSteps 0` and
`timeCounter 0`. Otherwise it skips the re-split, logs why and resumes on
the old split. This covers the start-of-sampling checkpoint too: if the
reset there did not happen at that exact write, the check refuses.

The other per-rank state under `uniform/` must be handled the same way:

- `uniform/boundaries/…` (boundary measurement accumulators).
- `uniform/lagrangian/uniGas/cloudProperties` (per-processor
  `particleCount`).
- `uniform/functionObjects/`.
- `uniform/time` (global; fine).

The builder must read what each holds and settle it:

- **Zero at a startup checkpoint, or safe to drop:** delete, or regenerate
  for the new rank layout.
- **Neither:** treat as a blocker, and bring it back to the owner.

## Approaches considered

**Stopping at 24 h:**

1. **Wall-clock watcher (chosen).** Next to the solver, `Allrun` starts a
   background timer. At 24 h it sets `stopAt writeNow` in `system/controlDict`
   (`runTimeModifiable yes`), so the solver writes a checkpoint and exits
   cleanly. Exact, and standard OpenFOAM.
2. Chunks of simulated time capped by `endTime` from a rate estimate. Reuses
   the leg cap, but the rate drifts as the plume develops, so chunks drift
   off 24 h. Not chosen.

**Re-splitting:**

1. **Serial reconstruct → measured weights → `decomposePar` with scotch
   (chosen).** Standard tools, reuses the restart path. Costs the node sitting
   mostly idle while one core works. A t = 0 decompose of the 23.3M-cell
   plate Kn0p0001_zD50 mesh took about 6 min; with particles and the
   reconstruct, the guess is 15–40 min. Measure it.
2. `redistributePar -parallel`. Fast, but moving uniGas parcels and their
   `uniform/` state with it is unproven. A silent particle-loss bug would
   cost more than the minutes saved. Kept as a later upgrade if (1) proves
   slow.

## The design (as decided)

**Opt-in.** A setting, off by default, switches it on, for example
`REBALANCE_HOURS=24` in each family's `hpc_env.sh`, passed by `runCase.sh`
to `Allrun`. With it unset, `Allrun` behaves exactly as today.

**In the `Allrun` leg loop (both families):**

1. **Watcher.** Arm the watcher only in the startup leg. Its 24 h clock
   starts at each solver launch. When the solver ends early on `writeNow`,
   put `stopAt` back as it was, then go round the loop again.
   - **The leg must still end on a write** (my call, from the builder
     check). `adjustableRunTime` writes only at startTime + k·writeInterval.
     After a `writeNow` stop at an arbitrary time, the resumed startup leg
     would reach `average_start_s` without writing. The next pass would then
     hit the "made no progress" guard, and the freeze would lose its
     start-of-sampling checkpoint.
   - **The fix:** on every resume inside the startup leg, refit
     `writeInterval` with the existing `aligned_interval(endTime − resume,
     writeInterval)`, exactly as the `--stop-at-transits` code already does.
     Startup checkpoints then land slightly more often than once per transit.
     Nothing downstream reads startup-leg write times, and their accumulators
     are reset at each write anyway.
   - Do this in `system/controlDict` after the per-leg copy, so
     `controlDict.startup` stays pristine.
2. **Re-split decision.** On every pass of the loop that resumes from a
   checkpoint, re-split if all of these hold:
   - the measured imbalance at the resume time is at least 50%;
   - the averaging check passes (this alone enforces the freeze: it passes in
     startup and at the start of sampling, never later);
   - there is enough walltime left to re-split and still run a useful
     while (threshold: builder's call, about 2 h).

   Otherwise resume on the current split. It doesn't matter how the previous
   run ended (watcher, walltime kill, resubmission): a resubmitted job
   re-splits at its start too (my call).
3. **Re-split steps:**
   1. `reconstructPar -time <resume>`.
   2. Write `<resume>/decompositionWeight` from the measured particles per
      cell (below).
   3. `decomposePar -force -time <resume>` with a dedicated
      `system/decomposeParDict.rebalance` (scotch,
      `weightField decompositionWeight`, same `numberOfSubdomains`). It goes
      through the existing `DECOMP_ARGS`/`-decomposeParDict` mechanism, and
      the case's own `decomposeParDict` stays unedited.
   4. Clean `uniform/` per the averaging section.
   5. Run the existing `mark-restart`.
   6. Verify that the total particle count equals the count before the
      re-split. Otherwise:
      - stop the job with an error;
      - leave the reconstructed time in place;
      - write a `REBALANCE_FAILED` marker in the case.

      With that marker present, `Allrun` refuses to start (my call). The plate
      sweep already marks a FAILED run as failed. But for Cai, `runSweep.sh`
      resubmits unfinished runs up to 15 times, and those jobs would otherwise
      resume from the suspect split. The owner removes the marker after looking.
4. **Logging.** Each re-split writes one line to `output.log` and appends
   to `rebalance.log` (time, before/after busiest ÷ mean, particle totals,
   duration of each step, or the reason it was skipped).
5. **Later decomposes.** Once a re-split has happened, later plain
   resubmissions use `decomposeParDict.rebalance` too, whenever `Allrun`
   decomposes. This applies, for example, if the rank count changes.

**Measured weights:**

- weight = particles in the cell + `CELL_COST` (1.0, as in
  `plateugf/weights.py`).
- Particles per cell are counted from the reconstructed cloud at the resume
  time (the cell label in the lagrangian `positions` file), not from a
  time-averaged field.
- New module `plumetools/foamio/rebalance.py` with CLI subcommands for:
  measuring per-rank imbalance from a decomposed time, the averaging check,
  writing measured weights, and the `uniform/` cleanup.
- Shared by both families.

**Cai specifics.** The re-split uses the scotch dict above in place of
`simple` (4 6 8). The first re-split of a Cai run therefore also replaces
the geometric split. `generate_cases.py` (decomposeParDict at about line 483)
and `baseCase` gain the rebalance dict, so new cases have it from the start.

**Deploying without touching running jobs:**

- **baseCases** (both families): updated directly.
- **Cases with no job running or queued** (plate Kn0p0001_zD25/zD50/zD100,
  Cai Kn0p0001): refresh the scripts. Reviving Cai Kn0p0001 is the
  owner's call. Its state is `failed` on purpose.
- **Holding the sweep (owner-directed, 2026-11-26):**
  - **Now:** hand-set the sweep states of plate Kn0p001_zD100,
    Kn0p0001_zD25 and Kn0p0001_zD50 (`cases/cai2012-unigas/sweep/plate/*.state`)
    to a phase `runSweep.sh` leaves alone ("unknown phase; left alone"),
    keeping the previous state beside each one. This stops the submitter
    from refilling a freed slot with old scripts.
  - **When the test job is ready to submit:** cancel queued 84601 (plate
    Kn0p001_zD100, try 2). It is blocked anyway by the per-user limit of
    6 nodes (5 in use, it needs 2), and the 4-jobs-per-user cap counts it.
    Cancelling it frees the slot for the test.
  - **After validation:** refresh the held cases' scripts and restore their
    states (Kn0p001_zD100 resumes from its checkpoints as try 3).
- **Running cases** (Cai Kn0p001, plate Kn0p001_zD25/zD50):
  - stage the new script as `Allrun.next`;
  - the new `runCase.sh` moves `Allrun.next` over `Allrun` at job start,
    before calling it;
  - edit `runCase.sh` only once PBS's copying of job scripts has been
    confirmed.

  Cai Kn0p001 needs one more resubmission (about 4.4 days of solver time
  left against about 3 d 20 h of walltime), so it picks the change up
  there.
- `cases/cai2012-unigas/runSweep.sh` (the login-node submitter) needs no
  change unless the builder finds it must. It has uncommitted edits;
  leave those alone.

**Validation before deploying:**

1. **Unit tests** (`tests/unit`, pytest):
   - weight writer;
   - imbalance measure;
   - averaging check (zero and non-zero fixtures);
   - `uniform/` cleanup;
   - skip rules;
   - `Allrun` loop behaviour with the solver stubbed (watcher stop → re-split
     → resume; sampling → no re-split).
2. **One test job via `msub` on 1 node** (48–96 ranks, fitting under the
   6-node user limit), normalq with a few hours' walltime. Run it on a
   throwaway copy of a small finished or startup-leg case, with the period
   shortened to about 15 min. It must show:
   - particle total conserved across the re-split;
   - imbalance down;
   - the solver continuing from the same time;
   - a sampling-leg pass skipping the re-split;
   - the re-split step timings recorded.
3. **The step timings** feed the expected idle cost on the Kn0p0001
   meshes. If a re-split there would take more than about 2 h, bring that
   back to the owner before deploying.

## Left to the builder

- How the watcher is written. It must be killed when the solver ends on
  its own, and must not fire twice.
- How the remaining walltime is read (PBS environment or `qstat -f`).
- The exact skip thresholds (50% imbalance and about 2 h are the starting
  calls).
- Whether `reconstructPar` needs `-newTimes` or `-time`, and how to keep the
  case directory from filling with a reconstructed copy every 24 h (deleting
  the reconstructed time once decomposed is fine, keeping the latest).
- Choice of test case and fixture layout.
- Commit granularity.

## Validation results (2026-11-26/27)

**1-node test (job 84623).** A throwaway 48-rank copy of plate Kn0p01_zD25, started on a deliberately poor `simple` split, with the period shortened to 6 min.

| Re-split at t | Particles (equal before and after) | Busiest ÷ mean − 1 | Time |
|---|---|---|---|
| 0.00215 | 479,879 | 12.5 → 0.62 | 29 s |
| 0.00472 | 1,055,134 | 10.4 → 0.29 | 39 s |
| 0.00729 | 1,629,138 | 6.8 → 0.20 | 45 s |
| 0.01005 | 2,244,205 | 1.5 → 0.14 | 53 s |

- **Continuity:** the solver carried on without re-initialising: 479,555 particles before the stop, 481,493 one step after.
- **Speed:** at about 0.5M particles, throughput went from 236k to 1,648k particle-steps/s (about 7×).
- **Walltime floor:** the < 2 h skip fired as designed.
- **PBS:** a job script edited after `msub` ran as submitted (PBS runs its own copy).

**Production: Cai Kn0p001 (job 84704, 192 ranks).**
- **First re-split** at t = 0.022050997: busiest ÷ mean − 1 went from 6.56 to 0.43, with 16,095,553 particles before and after.
- **Time:** about 36 min (reconstruct 1791 s, decompose 363 s). It was mostly the one-off reconstruct of every older startup write and the NFS deletion of 192 processor directories.
- **Speed:** step time went from 8.10 s to 2.58 s per 10 steps at the same particle count (about 3.1×).

**Found and fixed along the way (pre-existing):**
- `foamio/checkpoints.py` refused to resume when a rank's cloud was empty: uniGas then writes only its 8 own fields, with no `positions`.
- `runSweep.sh` skipped every poll while exactly one job was queued, because `showq` then prints "Total job:".

**Measurement note:** uniGas's own "Maximum imbalance" log line reads about 100% after a split, because it counts under-loaded and empty ranks. The speed-relevant figure is busiest ÷ mean − 1, as logged in `rebalance.log`.
