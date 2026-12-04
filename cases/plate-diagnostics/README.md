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
