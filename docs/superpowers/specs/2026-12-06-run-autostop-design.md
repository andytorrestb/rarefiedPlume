# Auto-stop: end each leg of a plate-diagnostics run once the loads say so — design

Date: 2026-12-06. Status: owner decisions recorded (§6); for approval.
Study: `cases/plate-diagnostics` (the diagnostics build; `plate-unigas` and
`cai2012-unigas` are not touched).

## 1. Intent

The loads-vs-time figures of the pilot show the runs are much longer than the
plate loads need. In plate transits (stand-off / exit speed):

| | loads settle by | startup ends | run ends | 2 SEM / mean at the end |
|---|---|---|---|---|
| Kn100_zD25 | 1.8 – 3.6 | 8.4 | 12.7 | 0.04 – 0.07 % |
| Kn0p01_zD25 | 5.3 – 6.2 | 8.4 | 12.7 | 0.07 – 0.13 % |

The full 28-case diagnostics sweep is about to start, and its low-Kn cases take
weeks. The owner wants each run to stop on its own once the loads show it can
(both of these, owner decision 2026-12-06):

1. **Startup → sampling early:** end the startup leg as soon as every plate load
   has settled, and start averaging there.
2. **Sampling → done early:** end the sampling leg as soon as every plate
   load's sampled mean is precise enough.

The fixed lengths in the generated controlDicts stay as hard caps: a run never
goes longer than today.

### Goals
- Shorter runs with the same post-processing: `Allpost`, `runCompare.sh`, the
  family and correction-factor tables work unchanged on an auto-stopped run.
- Every decision recorded in the case (`autostop.log`), with the numbers behind it.
- Resubmission-safe: a run stopped by walltime, rebalancing or auto-stop resumes
  correctly on any later `runCase.sh`.

### Non-goals
- No solver change, no rebuild (build `8ba0451` stays).
- No auto-stop for the production build (`plate-unigas`, `cai2012-unigas`): it
  writes no per-step history.
- No change to the settling statistics themselves (`diagstats.steady`,
  `batch_means`).

### Anti-goals (a failure even if it runs)
- Averaging that starts before the loads settled (a biased mean).
- A run reported finished whose sampled means miss the precision target
  (other than by hitting the old cap, which is logged as such).
- A stop that leaves the case unresumable or makes `finished` / `resume-plan`
  disagree with what was run.
- Editing `system/controlDict` in place while the solver re-reads it.

## 2. What exists (recon)

- **Legs.** `Allrun` runs `controlDict.startup` (to `average_start_s`, one write
  per domain transit), then `controlDict.sampling` (to `end_time_s`, 4 writes per
  transit). `workflow.run_window` takes `average_start_s` and `end_time_s` from
  those two files' `endTime`; `resume-plan`, `finished` and
  `diagnostics._start` all read it there.
- **Averaging start.** `system/fieldPropertiesDict`, first `uniGasVolFields`
  entry: `resetAtOutputUntilTime <average_start_s>` (read at solver start).
- **Stopping a running solver.** The rebalance watcher in `Allrun`: copy
  `controlDict`, `foamDictionary -entry stopAt -set writeNow`, rename over it;
  uniGasFoam re-reads it and stops with a write. Proven on production runs.
- **Per-step loads.** `postProcessing/plateDiagnostics/<start>/history.dat`
  (master rank, one row per step, all segments; `diagio.read_history` merges
  segments and drops rows past a crashed segment's last checkpoint). Columns
  include `Fx ShearAbsUp Q MHalfY` (plate cases), `nParcels mInj mBackflow`
  (all cases). Twins (`wallPatch none`) have zero wall loads.
- **Statistics.** `diagnostics.loads_history` → `diagstats.steady` per load:
  MSER-5 settling time (flag `no_settle` when the truncation is in the second
  half), batch-means mean and SEM after it (≥ 10 batches of ≥ 20 steps).

## 3. Approaches

- **A. A watcher in `Allrun` beside the rebalance watcher — chosen.** Every few
  minutes `python -m plumetools.plateugf autostop check .` reads the history,
  decides, and on a stop sets `stopAt writeNow` the same way. Reuses the stop
  mechanism, the statistics and the resume logic; no rebuild. Reacts within the
  check interval (minutes of a multi-day run).
- B. In the solver (C++ in `uniGasPlateDiagnostics`): exact step, but a rebuild
  (never while jobs run) and a second implementation of the statistics.
- C. In the sweep submitter, between jobs: jobs are up to 120 h, so it would
  save almost nothing.

## 4. Design

### 4.1 The check — `plumetools/plateugf/autostop.py`

`check(case_dir, leg, now) -> Decision(stop: bool, reason, numbers)`, pure on
the history, unit-testable on recorded histories. The monitored series:

- **plate case:** `Fx`, `ShearAbsUp`, `Q`, `MHalfY` (as `loads_history`).
- **free twin:** `nParcels` (the domain's particle count) and the backflow rate
  `mBackflow`: the twin has no plate; the particle count is the standard DSMC
  steadiness signal. *(My call; see §6.)*

**Startup leg — stop when every series has settled:** for each, on the history
so far, `steady()` reports no `no_settle`, its post-settling window is at least
`settled_window_transits` (default 1 plate transit) long, and the two halves of
that window agree (|mean₁ − mean₂| ≤ 3 × the combined SEM). All series pass on
**two consecutive checks**; never before `min_startup_transits` (default 2 plate
transits). The averaging start is then the stop write's time, `t_s`, which is
after every settling time by construction.

**Sampling leg — stop when every series is precise enough:** batch means over
`(t_s, now]` (`batch_means`, ≥ 20 batches of ≥ 20 steps) give
`2 × SEM / |mean| ≤ precision` (default **0.5 %**) for every plate load (for a
twin, `nParcels` and the backflow rate), on two consecutive checks, and the
sampling leg is at least `min_sampling_transits` long (default **3 plate
transits** ≈ 2.1 domain transits, owner decision: today's sampling is 4.2; the
averaged face fields of `Allpost` need time, not only the integrals, and the
compare still gets ~70 blocks at the generated block interval).

Defaults live in `study.yaml` under `autostop:` and are copied to `case.yaml`
by the generator (as `diagnostics:` is); `enabled: false` turns it off for a case.

### 4.2 Allrun

- A second watcher, `autostop_watcher`, started with each leg's solver: every
  `check_minutes` (default 10) it runs the check; on `stop` it sets
  `stopAt writeNow` (copy, `foamDictionary`, rename — the rebalance watcher's
  code, factored into one `request_stop` helper) and leaves
  `.autostop-<leg>` holding the decision. Both watchers stopped together.
- After the solver returns, if `.autostop-startup` exists and the newest
  complete time `t_s` < old `average_start_s`:
  1. `controlDict.startup`: `endTime t_s` (so `run_window`, `resume-plan`,
     `finished` and the compare's window all see the new averaging start);
  2. `controlDict.sampling`: `endTime t_s + old sampling length` (before the
     old end, since t_s < old `average_start_s`; a whole number of sampling
     `writeInterval`s, so the cap still ends on a write);
  3. `fieldPropertiesDict`: `resetAtOutputUntilTime t_s` in the mean entry;
  4. append the decision to `autostop.log`; the loop then plans the sampling leg
     as usual. Each file rewritten via a temporary copy and `mv`.
- If `.autostop-sampling` exists: `controlDict.sampling` `endTime` = the newest
  complete time, so `finished` passes and the run ends as today (reconstruct,
  convert). Logged.
- The mean entry's averaging state at `t_s` is a reset one (t_s was still before
  the old `resetAtOutputUntilTime`, so the write at t_s reset it), so the resumed
  sampling leg accumulates from t_s exactly.
- Nothing else at run time reads the window from `case.yaml`: `Allrun` reads
  the leg controlDicts each pass and never regenerates them.
- Rebalancing (startup only) is unchanged; a rebalance stop and an auto-stop in
  the same check window: auto-stop wins (no re-split before sampling).
- A file `NO_AUTOSTOP` in the case (like `NO_REBALANCE`) turns it off.

### 4.3 Elsewhere
- `runSweep.sh`: nothing (a stopped run is "finished" through the rewritten
  `endTime`). Fix the log line that claims `results/` for twins.
- `Allpost`, `runCompare.sh`, `family`, `corrections`: unchanged; the compare
  already reads the window from the controlDicts. `summary.json` gains
  `autostop` (the decisions from `autostop.log`) so the figures can mark them.

## 5. Testing
1. Unit: the check on synthetic histories (step + noise, slow drift, a late
   transient) — stops after settling, never on a drift, never before the minimum.
2. **Replay** the recorded histories (pilot Kn100/Kn0p01 plate + twins, v1 and
   v2, and the Kn100 test runs of 2026-12-05) through the check at the
   10-minute cadence: the startup stop must fall after the full-run MSER settling
   time of every load, and the sampled mean from `t_s` to the sampling stop must
   agree with the full run's steady mean within the 0.5 % target. Report the
   transits saved per case.
3. `Allrun` with the watcher on the smoke case (`runSolverTest.sh`, 12 ranks,
   short legs, a test `autostop` block) through msub: both stops fire, the
   dictionaries are rewritten, a resubmission after each stop resumes correctly,
   `finished` passes, `Allpost` + `diagnostics compare` run.
4. The Kn100 pair again through `runSweep.sh` (like 2026-12-05) with auto-stop on.

## 6. Decided by the owner / left to the builder
- Owner (2026-12-06): both stops; approach A; precision 0.5 % (2 SEM / |mean|)
  per load; minimum sampling 3 plate transits (chosen over today's 3 domain
  transits: the sampling stop matters most at low Kn, where the loads settle late
  and startup savings are small; face maps ~18 % noisier); twins watched through
  `nParcels` and the backflow rate.
- Builder (my calls): the halves test and the two-consecutive-checks rule;
  minimum startup 2 plate transits; settled window ≥ 1 plate transit; 10-minute
  cadence.
- Expected saving (pilot, plate transits, today 12.7): Kn100 ≈ 7.6 (−40 %),
  Kn0p01 ≈ 10.2 (−20 %); the replay (§5.2) gives the real numbers.

## 7. Replay results (plan Task 5, 2026-12-06)

The rule above, replayed on every recorded history (checks every 200 steps ≈
0.2 plate transits, two consecutive passes, the leg caps of a real run). Plate
transits; every run is 12.7 long today, startup cap 8.45.

| run | startup ends (by) | latest settling | sampling ends | saved | max \|mean − full\| |
|---|---|---|---|---|---|
| Kn100_zD25 (pilot v2) | 6.41 (verdict) | 3.55 | 9.63 | 3.0 (24 %) | 0.03 % |
| Kn100_zD25 (pilot v1) | 5.42 (verdict) | 4.82 | 8.68 | 4.0 (31 %) | 0.03 % |
| Kn100_zD25 (2026-12-05) | 5.73 (verdict) | 3.80 | 8.96 | 3.7 (29 %) | 0.08 % |
| Kn100_free (pilot, 2026-12-05) | 8.45 (cap) | 6.34 | 11.6 | 1.0–1.1 (8 %) | 0.01 % |
| Kn0p01_zD25 (pilot v2, v1) | 8.45 (cap) | 6.21 | 11.5 | 1.2 (9 %) | 0.14 % |
| Kn0p01_free (pilot) | 6.38 (verdict) | 5.07 | 9.41 | 3.3 (26 %) | 0.03 % |

Both acceptance checks hold on every run: startup never ends before the
full-run settling time of any series, and the sampled means agree with the
full runs within 0.14 % (target 0.5 %).

The savings are below §6's estimate because MSER-5 places the truncation in
the first half of the data it sees: a series that settles at T passes at ~2 T
at the earliest, so wherever 2 T exceeds the startup cap (Kn0p01, the Kn100
twin) only the sampling leg is shortened. A trailing-window test (the last
plate transit against the one before) was replayed as an alternative and
rejected: it began averaging at 2.6 plate transits on Kn0p01 (settles ~6) and
before MHalfY had settled at Kn100 (bias −0.2 to −0.3 %), the first anti-goal.
