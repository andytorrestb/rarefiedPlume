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

## Auto-stop

`Allrun` ends each leg once the per-step history says it is done, instead of
running to the fixed `average_start_s` / `end_time_s` (those stay as caps).
A watcher runs `python -m plumetools.plateugf autostop check . --leg <leg>`
every `check_minutes` and stops the solver with `stopAt writeNow` after
`consecutive` passing checks in a row.

| Leg | Stops when | Monitored |
|---|---|---|
| startup | every load has settled (MSER-5, no `no_settle` flag) for `settled_window_plate_transits`, the two halves of that stretch agree (within 3·√2 SEM), and at least `min_startup_plate_transits` have run | plate: `Fx`, `ShearAbsUp`, `Q`, `MHalfY`; twin: `nParcels`, backflow rate |
| sampling | at least `min_sampling_plate_transits` of averaging, ≥ 20 batch means, and 2·SEM/\|mean\| ≤ `precision` for every load | same |

A plate transit is the stand-off divided by the nozzle exit speed. Defaults
(override under `autostop:` in `study.yaml` or a case's `case.yaml`):

```yaml
autostop:
  enabled: true
  precision: 0.005                    # 2 SEM / |mean|
  min_startup_plate_transits: 2.0
  settled_window_plate_transits: 1.0
  min_sampling_plate_transits: 3.0
  check_minutes: 10.0
  consecutive: 2
```

After the solver (and at the start of every job, for a job killed in between)
`autostop apply .` moves the window: a startup stop at `t_s` sets the startup
endTime and the averaging start to `t_s` and the sampling endTime to
`t_s + (end_time_s − average_start_s)`; a sampling stop sets the sampling
endTime to the stop time. An auto-stop wins over a rebalance stop (no re-split
before sampling).

- Turn it off for one case: `touch NO_AUTOSTOP` in the case directory.
- Decisions: `autostop.log` (one line each; `autostop status .` prints it);
  check output: `log.autostop`. The compare's `summary.json` carries both
  cases' decisions under `autostop`.
- What it would have saved on a finished run: `autostop replay .`.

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
| `history_binned.csv` | each load's history in block-width time bins; `running_mean`: the Δt-weighted mean of the steps after that load's settling time, up to the bin's end (its last value is `summary.json`'s steady mean) |
| `loads-vs-time.png/.pdf` | plate run, Fx, ∫\|τ\|dA (upstream), Q, M_half,y against t (top axis t/t_transit): block means, running mean, startup shaded, settling time, steady mean ± 2 SEM, Cai where defined; right, \|running/steady − 1\| with the 2 SEM/\|mean\| level and `converged_t`. `summary.json` `loads.<load>.converged_t`: the first block end after which the running mean stays within 2 SEM of the steady mean; `window.t_transit` = stand-off / exit speed. A `converged_t` near the end of the run means the run is too short to show a plateau: the running mean meets the final mean at the end by construction |
| `sphere_profiles.csv` | the averaged fields (n, U_r, T, Ma, Kn) on each sphere against θ, in the y-plane (z = 0) and z-plane (y = 0), free twin and plate case, with Cai's n, U_r, T, Ma |
| `angular-vs-radius.png/.pdf`, `spanwise-cumulative.png/.pdf`, `plate-budget.png/.pdf` | the three flux and load figures |
| `geometry-density.png/.pdf` | where the spheres are: n/n₀ on the two symmetry planes with the sphere arcs, the plate (plate case), the virtual plate (free twin, dashed) and the exit (red) |
| `sphere-profiles.png/.pdf` | the gas on the spheres: n, U_r, T, Ma, Kn against θ; free twin, plate case, Cai; solid y-plane, dashed z-plane |
| `sphere4-maps.png/.pdf` | the same fields over θ × azimuth on the largest sphere; free, plate and plate/free |
| `sphere-3d-<field>.png/.pdf` | the spheres in 3-D (field = n, U_r, T, Ma, Kn): the modelled quarter mirrored to the forward half, nested, the quarter facing the viewer cut away; plate outline; free and plate side by side |
| `sphere-quarters-<field>.png/.pdf` | each sphere alone, the modelled quarter only, free (top) and plate (bottom) |
| `cone-section.png/.pdf`, `cone_section.csv` | the circles a cone of half-angle θ (default 30°) cuts on the spheres: rings seen down the axis coloured by n, and n, U_r, T, Kn around each circle with Cai |
| `ray-profiles.png/.pdf`, `ray_profiles.csv` | n, U_r, U_θ, U_⊥, α, T along rays from the nozzle at θ = 5, 10, 20, 40, 60, 80° (`--ray-thetas`), both symmetry planes, against R; free, plate, Cai; each ray stops at the plate face if it meets it (the free twin at the same R) |

Across the compared cases, `runCompare.sh` then writes
`results/diagnostics/family/` (`python -m plumetools.plateugf diagnostics family
[results/diagnostics]`, from the CSVs above only):

| file | content |
|---|---|
| `sphere-family.png/.pdf` | against θ on each sphere: n, U_r, U_⊥ over Cai's, α − α_Cai, T over Cai's, and the outward mass flux per steradian over Cai's; one colour per Kn, plate solid, free dashed |
| `ray-family-plate.png/.pdf`, `ray-family-free.png/.pdf` (`-raw`: the same in units, Cai dotted per Kn) | plate cases and free twins on separate figures: the ray profiles of every Kn over Cai's (α as a difference), y-plane; cases compared before the rays are left out |
| `loads-time-family.png/.pdf` | every Kn's plate loads over their steady means against t/t_transit (block means thin, running means thick, settling time as a dot): how many transits each Kn needs; cases compared before loads-vs-time are left out |
| `sphere_family.csv` | per Kn and radius: `rms_ln_free` (Cai-mass-flux-weighted RMS of ln(n_free/n_Cai): collisions), `theta10` (smallest θ with n_plate/n_free > 1.1: reach of the plate), `backflow` (inward/outward mass flow, plate case), `ur_axis_ratio` (U_r plate/free on the axis), `theta50_*`/`theta90_*` (angles holding 50/90 % of the outward mass flow; free, plate, Cai), `alpha_free` (Cai-flux-weighted mean α_free − α_Cai) |

The sphere velocities are split into U_r (outward from the exit centre),
U_θ (along the sphere, positive away from the axis), U_⊥ = √(U_y² + U_z²)
(sideways from the axis) and the flow angle α = atan2(U_θ, U_r): 0 for
straight flight from the nozzle. In plate cases, where outgoing and reflected
gas overlap, these are the mean of both streams; the mass-flux row and
θ50/θ90 (molecules counted) do not have that limitation.

**First hits** (history v2, solver `plate-diagnostics-v2`). Every parcel counts its
plate impacts (`wallHits`, written with the cloud, kept through restarts and
re-splits). An impact is a *first hit* when the parcel had not hit the plate
before. `summary.json["first_hits"]`: `f_first` (first-hit mass rate over the
injected rate, whole plate: each molecule arrives once, so ≤ 1), `f_first_up`
(upstream face, comparable with the incident fraction and Cai), `hits_per_molecule`
(all impacts over first hits), `e_first` and `e_repeat` (net energy delivered per kg
by first and by repeat hits, upstream face) against `e_cai`, and
`hit_number_fraction` (share of the incident mass on its 1st, 2nd, … ≥ 8th hit).
The impact-counted totals (`f_plate_inc`, the heat decomposition) are unchanged.
`plate-budget` gains the first-hit bar and an energy-per-kg panel.

The sphere fields need the cell centres and volumes at the last time;
`runCompare.sh` writes them (`postProcess -func writeCellCentres/writeCellVolumes`)
when they are missing. `--no-fields` skips the sphere sampling; `--cone-theta DEG` sets the cone
angle (0 < DEG < 90). Sphere samples read NaN off the mesh and, for T and Ma,
in cells with T_tr < 1 K (too few parcels for a temperature).

All values are for the full plate or the full plume: the symmetry multiplicity is
applied once, in the post-processing. `M_half` and `F_half` are for half the plate,
using `family.half_plate`'s definition and axis. Flags: `no_settle`, `few_batches`
and `batch_sensitivity` (per load; the standard error is not trustworthy);
`no_fields` (no averaged fields, so the spanwise load comes from the wall bands);
`no_sphere_fields` (no C/V or fields: the sphere figures are skipped);
`no_first_hits` (history v1 or no wall); `first_hits_exceed_injected` (more first
hits than injected molecules: the counter was lost somewhere);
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
