# cases/plate-diagnostics — why Cai and USP–DSMC predict different plate loads

In-run sampling for the plate-impingement cases and their plate-free twins. It
measures four things:

- plume widening (outward mass flux vs polar angle on hemispheres of 5, 10 and 20 Dₑ);
- plate capture (the forward flow through the plate rectangle at x = H vs the incident wall mass);
- the wall heat budget (arrival rate × energy per unit mass);
- the spanwise redistribution behind the bending moment.

Design: [`docs/superpowers/specs/2026-12-04-plate-diagnostics-design.md`](../../docs/superpowers/specs/2026-12-04-plate-diagnostics-design.md).
Plan: [`docs/superpowers/plans/2026-12-04-plate-diagnostics.md`](../../docs/superpowers/plans/2026-12-04-plate-diagnostics.md).

This study is separate: `cases/cai2012-unigas` and `cases/plate-unigas` are never
modified, and the solver is a separate build (`hpc_env.sh`).

## Cases

| case | what |
|---|---|
| `Kn100_zD25`, `Kn0p01_zD25` | the plate cases, with the same settings as `plate-unigas`, plus sampling |
| `Kn100_free`, `Kn0p01_free` | the plate-free twins (`plate: null`) |

The plate-free twins share the plate case's domain, mesh cones, particle weight
and legs. The plate's refinement level is kept as a box (`virtualPlate`), so the
mesh at x = H matches. They sample a virtual plane at x = H.

`python generate_cases.py` writes them. `python generate_cases.py --smoke` writes
the solver tests in `Tests/`.

## Enabling the sampling

Sampling is one entry, `uniGasPlateDiagnostics`, appended to
`system/fieldPropertiesDict`. `./Allmesh` writes it whenever `case.yaml` has a
`plate_diagnostics` section (filled from `study.yaml`'s `diagnostics:` block). It
needs the diagnostics build (`msub runBuild.sh`); the production build does not
know the model and stops at start-up.

The two existing `uniGasVolFields` entries, the write interval and everything
else are unchanged.

## Choosing the block interval

The per-step history (`history.dat`, one row per solver step) does not depend
on any interval.

`block_interval_s` only sets how the angular, plane and spanwise tallies are
summed into blocks (`blocks.dat`). Aim for at least 50 blocks over the sampling
leg (for batch-means uncertainty) and at least 20 solver steps per block (so a
block is not dominated by one step). The default, `null`, is the sampling leg
divided by 100.

## Restarts

Each solver start writes a new `postProcessing/plateDiagnostics/<startTime>/`.
The running totals are checkpointed with every normal write in
`<t>/uniform/plateDiagnostics`, and read back by the master rank only, so a
rebalancing re-split does not multiply them. The reader
(`plumetools.plateugf.diagio`) drops rows that a crashed segment wrote after its
last checkpoint.

**Never delete `postProcessing/plateDiagnostics`.**

## Running a matched comparison

One command per exit Knudsen number, once both runs of the pair have finished
(the free twin `<Kn>_free` and the plate case `<Kn>_zD25`):

    msub runCompare.sh                              # every pair in PAIRS ("Kn100 Kn0p01")
    msub -v PAIRS=Kn100 runCompare.sh               # one pair
    msub -W depend=afterok:<plate>:<free> runCompare.sh

Each pair runs `python -m plumetools.plateugf diagnostics compare Cases/<Kn>_free
Cases/<Kn>_zD25 [--out DIR]`. It exits 2, naming the case, when a run has no
`postProcessing/plateDiagnostics` (the sampling was not enabled). The same command works
on any matched pair of the sweep: give it the two case directories.

The steady window of the plate case starts at the later of the sampling leg's
start (`average_start_s`) and the MSER-5 settling time of every load history.
The free twin's window starts at its sampling leg's start.

## Output

`results/diagnostics/<Kn>/`:

| file | contents |
|---|---|
| `summary.json` | every metric with its standard error (`*_sem`), the window, the settling time of each load, `flags`, the guard-violation total, and acceptance `A0` (stored loads reproduced), `A1` (history = averaged fields), `A4` (free capture vs Cai within 2σ), `A5` (injected − backflow = net sphere outflow) |
| `angular.csv` | dṁ/dΩ outward/inward per θ bin and radius, free twin and plate run, with Cai's |
| `capture.csv` | arrival fractions: Cai, free twin at x = H (forward, net), plate incident (repeat impacts counted); ratios |
| `heat_budget.csv` | upstream face: ṁ_inc, Q, e = Q/ṁ_inc, against Cai's; ln Q/Q_C = ln ṁ/ṁ_C + ln e/e_C |
| `spanwise.csv` | cumulative normal-force fraction vs y and z, sim and Cai |
| `history_binned.csv` | each load's history in block-width time bins |
| `angular-vs-radius.png/.pdf`, `spanwise-cumulative.png/.pdf`, `plate-budget.png/.pdf` | the three figures |

All values are for the full plate or the full plume: the symmetry multiplicity is
applied once, in the post-processing. `M_half` and `F_half` are for half the plate,
using `family.half_plate`'s definition and axis. Flags: `no_settle`, `few_batches`
and `batch_sensitivity` (per load; the standard error is not trustworthy);
`no_fields` (no averaged fields, so the spanwise load comes from the wall bands);
`no_run_window`; `guard_violations:<n>` (crossings may have been missed: shorten
Δt or move the sampling surfaces).

## Cost of the sampling

Measured on the smoke free twin (`Kn100_free`, 2 transits, 12 ranks, a whole node to
itself; `msub -q normalq -l nodes=1:ppn=192 -v TEST=overhead,CASES=Kn100_free,TRANSITS=2
runSolverTest.sh`), rank-0 solver CPU over five alternating runs:

| build | with sampling | without | overhead |
|---|---|---|---|
| uniGasFoam-diag c1a7cf8 | 37.91, 37.35, 37.65 s | 35.59, 34.71 s | +7.1 % (spreads 1.5 %, 2.5 %) |

The cost is one pass over the parcels each step (crossings of the hemispheres and
planes). Only parcels in cells within |U|·Δt of a surface are traced, and the skip is
exact (`TEST=verify-near`: 0 crossings among skipped parcels). This case is the worst
case: nearly collisionless, so each parcel's own step is cheap. Collisional cases pay a
smaller share. Timings on a shared node (12 of 192 cores) swung by more than the
effect, from −20 % to +136 %, so measure on a whole node.
