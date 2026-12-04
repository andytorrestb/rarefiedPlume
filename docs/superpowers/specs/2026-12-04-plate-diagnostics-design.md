# Plate-load discrepancy diagnostics: in-run sampling for Cai vs USP–DSMC

Date: 2026-12-04. Status: draft for owner approval.
Study: `cases/plate-diagnostics/` (new; the Cai free-plume study `cases/cai2012-unigas`
and the production plate study `cases/plate-unigas` are never modified).

## 1. Intent

Cai's collisionless solution and the uniGasFoam hybrid USP–DSMC runs give different
plate loads (normal force, shear, heat, half-span bending). The thesis needs to say
*why*. Four mechanisms are measured directly, in-run, instead of inferred from
time-averaged fields:

1. **Plume widening:** collisions spread the plume, so less mass is aimed at the plate.
2. **Plate capture:** the fraction of the emitted mass that actually reaches the plate,
   with the plate present versus without it.
3. **Wall heat transfer:** whether a heat discrepancy comes from the arrival rate, from
   the energy delivered per unit arriving mass, or from both.
4. **Spanwise redistribution:** how the normal load and shear spread across the span,
   which sets the bending moment arm.

Success is a matched comparison per Knₑ (Cai ↔ simulated free plume ↔ simulated plate)
that decomposes each load ratio into these terms, with sampling uncertainties, from
one command.

### Goals
- In-run, event-level tallies in a uniGasFoam build kept separate from production.
- One globally reduced history row per solver step, for startup and uncertainty
  analysis in Python.
- Separate angular (hemisphere) and spanwise (plate band) tallies, written as block sums.
- Plate-free "free-plume twins" of the plate cases on the same mesh pipeline.
- A pilot at Knₑ = 100 (baseline) and 0.01 (discrepancy), H/Dₑ = 25.
- A workflow that is reusable across the 21-case sweep.

### Non-goals
- No change to the numerical method, the boundary conditions, the particle weight, the
  write cadence (`writeInterval`) or the existing averaged fields.
- No reruns of, or writes into, `cai2012-unigas` or `plate-unigas`.
- No attribution of differences specifically to near-wall collisions. That needs an
  extra control; see §9.

### Anti-goals (a failure even if it runs)
- Any change in production results, or in the production install, while this is developed.
- Diagnostics that cannot reproduce the existing integrated loads from the same events.
- Double-counted or lost samples across restarts or rebalancing re-splits.
- Solid-angle or symmetry factors applied twice (or not at all).

## 2. What exists today (recon)

- **Wall events.** `uniGasPatchBoundary::measurePropertiesBeforeControl` and
  `...AfterControl` run once per particle–wall impact (diffuse plate). They add to the
  per-face arrays in `boundaryMeasurements`:
  - `qBF += nParticle·(E_pre − E_post)/(Δt·A_f)`, positive into the wall;
  - `fDBF += nParticle·(p_pre − p_post)/(Δt·A_f)`.

  Incident and reflected energy are *not* kept separately. `rhoNBF`/`rhoMBF` are
  1/|Uₙ|-weighted density estimators summed over both legs, not an incident-mass count.
- **Reset cadence.** `uniGasCloud::evolve()` runs: move → `fields_.calculateFields()` →
  collisions → `fields_.writeFields()` → `boundaryMeas_.clean()` (every step). So any
  `uniGasFields` model sees exactly one step's wall tallies in `calculateField()`.
  `uniGasVolFields` integrates `Δt·qBF` and `Δt·fDBF` into `surfaceHeatTransfer_Ar` and
  `fD_Ar`:
  - `Ar` (reset at each write until `average_start_s`, then accumulated);
  - `ArWindow` (reset every write).
- **Checkpointing.** `averagingAcrossManyRuns` writes per-rank accumulators to
  `<t>/uniform/volFieldsMethod_<field>` at write times and reads them on start.
- **Restarts and rebalancing.** `Allrun` + `plumetools.plateugf resume-plan`; 24 h
  in-run re-split (`REBALANCE_HOURS`), frozen during sampling.
- **Post-processing (reused unchanged).** All of these live in `plumetools.plateugf`:
  - `post.read_plate`, `post.compare`: upstream-face `F_n`, `∫|τ| dA`, heat; heat
    positive into the plate; symmetry multiplicity 4;
  - `family.half_plate`: `F_half = Σ F_x`, `M_half = Σ s F_x` over the mirrored full
    plate's half s > 0 (s = y or z); reference axis = the plate centreline through
    (H, 0, 0);
  - `caiplate.moments` / `plate_loads`: Cai's collisionless field at arbitrary points,
    integrated over the nozzle disk.
- **Free-plume study.** `cai2012-unigas` is a full-3-D box, 10 Dₑ long and ±10 Dₑ wide.
  It cannot host R = 20 Dₑ or x = 25 Dₑ, so it is left alone (owner decision).
- **Plate domain** (zD25): a quarter domain (symmetry y = 0, z = 0) with x ∈ [0, 7 m],
  y ≤ 19.07 m, z ≤ 7.94 m; nozzle on the x = 0 face; plate upstream face at x = 5 m.
  Pilot cost: Kn100_zD25 ran in 0.5 h; Kn0p01_zD25 in 3.7 h at 192 ranks, with
  ~20 k and ~120 k steps.

## 3. Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | A new `uniGasFields` model plus additive per-event lines in the wall-impact routine and the inflow patch | Small, isolated solver diff; sees each step's events before the reset; checkpoints like existing models | **Chosen** (owner) |
| B | A `CloudFunctionObject` (`postFace`) hook | Called after the wall reflection, so no incident energy; blind to virtual surfaces; still needs the wall change | Rejected |
| C | Post-processing of saved fields only | No per-step history; cannot split incident from reflected energy | Rejected |

Free-plume reference: plate-free twins on the plate-family mesh pipeline (**chosen**,
owner) rather than stretching the Cai study's full-3-D graded mesh. Stretching would
cost about 4× (no symmetry), and its mesh would differ from the plate case's.

## 4. Solver changes (uniGasFoam, branch `feat/plate-diagnostics` off `ce427b3`)

All additions are passive. They draw no random numbers, change no particle state and
alter no existing accumulator.

### 4.1 Per-event wall tallies (`uniGasPatchBoundary`)

These are kept only when `measurePropertiesAtWall_` is on. New per-face arrays go in
`boundaryMeasurements` and are cleared in `clean()` with the others:

| array | per impact adds |
|---|---|
| `incidentMassBF` | `nParticle·m` |
| `incidentEnergyBF` | `nParticle·E_pre` (translational + internal, the same terms as `preIE_`) |
| `reflectedEnergyBF` | `nParticle·E_post` |
| `incidentCosBF` (per face × N_cos bins) | `nParticle·m` into bin of cos θ_inc = −U_pre·n̂ / \|U_pre\| |

The momentum transfer per face is already in `fDBF` (× Δt·A_f gives the step impulse).
It is reused, not duplicated. "Incident" counts every impact, including repeat impacts
of the same molecule. `nParticle` uses the existing `nParticle·CWF·RWF`.

Identity by construction, checked in tests:
`Σ_f qBF·A_f·Δt = Σ (incidentEnergy − reflectedEnergy)` for every step.

### 4.2 Injected mass (`uniGasFreeStreamInflowPatch`)

Add a per-step counter of mass inserted, `nParticle·m` per inserted parcel. The cloud
exposes it, and it is cleared each step. Parcels deleted back through the nozzle patch
are counted separately by the deletion patch, as backflow mass.

### 4.3 New field model `uniGasPlateDiagnostics`

It is enabled by adding one entry to `system/fieldPropertiesDict`. No other file
changes. In `calculateField()` (once per step, after the move, before collisions and
the reset):

1. **Wall step totals** over the configured wall patch, local then reduced:
   - incident mass;
   - incident energy and reflected energy;
   - `F_x`, `F_y`, `F_z` impulse;
   - `Σ |fD_t|·A_f` (the per-step shear-magnitude integral, see §5);
   - `Σ s·F_x` and `Σ F_x` over the modelled quarter for s = y and s = z;
   - all of the above also for the upstream face only (n̂·x̂ < −0.5).

   Faces are the whole plate patch, which are the faces `heat_load_w` and
   `half_plate(sim_whole)` use.
2. **Spanwise bands.** Per band of face-centre |y| (N_y bands over [0, L_y/2]) and |z|
   (N_z bands over [0, L_z/2]), accumulate:
   - incident mass;
   - energy in and energy out;
   - `F_x`, `F_y`, `F_z` impulse;
   - incident-mass histogram over cos θ_inc.

   These are block sums, not per step.
3. **Virtual-surface crossings by back-tracing.** For every parcel, x₁ = position now
   and x₀ = x₁ − U·Δt.
   - **Spheres** of radius R about the nozzle centre: a crossing is counted when |x₀| < R ≤ |x₁|
     (outward) or the reverse (inward). The crossing point is solved on the segment. The
     mass is binned by its polar angle θ from +x (N_θ bins over [0°, θ_max]).
   - **Planes** x = X: forward and backward crossings are binned by the crossing point's
     (|y|, |z|) into the same spanwise bands, plus an in-rectangle total for
     |y| ≤ L_y/2, |z| ≤ L_z/2.

   This is exact for straight flight. It is also exact across specular symmetry planes
   through the axis, because the mirrored segment has the same |x|, θ, x, |y| and |z|.
   It assumes no wall reflection and no deletion within the same step near a surface.
   A guard is evaluated each step: max(|U|)·Δt must be below
   `surfaceClearanceFraction` × the minimum distance from any surface to a non-symmetry
   boundary. Violations are counted and written to the history (column
   `nGuardViolations`). Injected parcels (partial first step) back-trace behind the nozzle
   plane, which lies inside every sphere, so their counts are unaffected.
4. **History row** (one per step, reduced with a single `reduce` of a fixed-length list).
   It is appended to an in-memory buffer, then flushed every `flushRows` rows, at every
   write time and at the end.
5. **Block sums.** Fixed-size bins accumulate over a physical-time grid of width
   `blockInterval` anchored at t = 0, so block k = [kτ, (k+1)τ). When a step's end time
   crosses a block edge, the block is reduced and written as one record, then zeroed.
   Steps are assigned whole to the block containing their end time. Records carry their
   Σ Δt, so variable Δt is exact.

#### Dictionary entry (generated)

```
field
{
    fieldModel              uniGasPlateDiagnostics;
    timeProperties          { sampleInterval 1; resetAtOutput off; }
    uniGasPlateDiagnosticsProperties
    {
        typeIds             (Ar);
        wallPatch           plate;          // omit in a free-plume twin
        origin              (0 0 0);        // nozzle centre
        sphereRadii         (1 2 4);        // m: 5, 10, 20 De; must fit (checked)
        nThetaBins          90;  thetaMaxDeg 90;
        planes              ( { x 5.0; halfY 17.07; halfZ 5.94; } );   // free twin only
        bandsY              (0 17.07 40);   // min max n (face-centre |y|)
        bandsZ              (0 5.94 20);
        nCosBins            18;
        blockInterval       2.5e-4;         // s
        flushRows           2000;
        surfaceClearanceFraction 0.5;
    }
}
```

#### Output (OpenFOAM convention: `postProcessing/plateDiagnostics/<startTime>/`)

These are new files per run segment and are never rewritten:

- `history.dat`: one row per step, ASCII, `%.10g`, with a commented header that names
  every column and its kind:

  | column | kind | unit |
  |---|---|---|
  | `step` | counter (global, persisted) | – |
  | `t` | end-of-step time | s |
  | `dt` | step size | s |
  | `mInj` | step total | kg |
  | `mBackflow` | step total | kg |
  | `mInc` | step total (all impacts incl. repeats) | kg |
  | `Ein`, `Eout` | step total | J |
  | `Q` | step-averaged rate = (Ein−Eout)/dt, + into plate | W |
  | `Fx`, `Fy`, `Fz` | step-averaged rate = impulse/dt | N |
  | `FxUp`, `ShearAbsUp`, `QUp`, `mIncUp` | as above, upstream face | N, N, W, kg |
  | `FxHalfY`, `MHalfY`, `FxHalfZ`, `MHalfZ` | step-averaged rates over the modelled quarter: Σ F_x, Σ s F_x | N, N m |
  | `nParcels`, `nGuardViolations` | instantaneous / step total | – |

  All wall and injection columns are for the **modelled quarter**. Symmetry factors are
  applied once, in Python (§5).
- `blocks/*.dat`: one record per completed block, as long-format rows of
  (block start, block end, ΣΔt, tally, index…, value):
  - spheres: outward and inward mass per (R, θ-bin);
  - planes: forward and backward mass per band, in-rectangle totals;
  - wall bands: per band, plus cos histograms.

#### Restart and rebalancing

At write times the model writes `<t>/uniform/plateDiagnostics` with:
- the global step counter;
- the partially filled current block (already reduced);
- the history-buffer flush state.

Only the master rank reads it back on start; the other ranks start at zero. Every
accumulator is a global total, so this survives any re-decomposition (`decomposePar`
copies `uniform/` to every rank; reading it on all ranks would multiply the totals).
A segment starting at time t_s writes a new `postProcessing/plateDiagnostics/<t_s>/`.
The reader keeps, from each segment, only rows with t ≤ the next segment's t_s. That
drops rows written after the last checkpoint of a crashed or walltime-killed segment,
so nothing is double-counted or lost. Block records are keyed by block index, and the
last segment's record wins.

### 4.4 Build isolation

- The uniGasFoam branch lives in a separate git worktree
  (`/scratch/torresfa/OpenFOAM/uniGasFoam-diag`). The production checkout is never
  switched.
- The build goes to a separate user install (`WM_PROJECT_USER_DIR=…/torresfa-v2512-diag`)
  in a compute job. Production `$FOAM_USER_LIBBIN` and `$FOAM_USER_APPBIN` are never
  written, so there is no SIGBUS risk to running jobs.
- The study's `hpc_env.sh` puts that install first, and `meta.unigas_commit` names the
  branch commit, so `check-build` stays meaningful.

## 5. Analysis (Python, `plumetools/plateugf/diagnostics.py` + `diagplots.py`)

Readers concatenate and deduplicate segments as in §4.3. Symmetry multiplicity
(4, from `case.yaml` `domain.symmetry_planes`) and mirror factors are applied in one place.

- **Startup and settling.** The per-step series of F_n (`Fx`), `ShearAbsUp`, `Q` and
  `M_half` are time-binned in Python (Δt-weighted). The settling time per load comes from
  MSER-5 truncation, reported per load and as the max.
- **Steady mean and uncertainty.** Steady means are taken over post-settling,
  non-overlapping batches (batch means, Δt-weighted), with the standard error from the
  batch variance. Sensitivity is checked over batch lengths (×1, ×2, ×4 of a base
  length). If the standard error has not plateaued, the case is flagged.
- **Insufficient sampling** is flagged when any of these holds:
  - fewer than 10 post-settling batches;
  - settling is not found before the end;
  - the batch-length sensitivity exceeds 25 %;
  - guard violations are non-zero.
- **Shear metric.** `ShearAbsUp` is the per-step ∫|τ| dA from single-step face values.
  Its noise biases it upward, so it serves the startup history only. The comparable
  steady metric is ∫|⟨τ⟩| dA from the time-averaged per-face field (`post.compare`,
  unchanged). The band tallies give ⟨τ⟩ per band and the incident-angle distribution.
  The report compares the band-resolved |⟨F_t⟩| with the existing ∫|τ| dA.

### Diagnostics

1. **Angular redistribution** (free twin; plate run outward flux too). The quantities
   are dṁ/dΩ(θ) = m_bin / (Σ Δt · ΔΩ_bin), with ΔΩ_bin = 2π(cos θ₁ − cos θ₂) for the full
   sphere, and modelled-quarter mass × 4. The 4 and ΔΩ are applied once, here.
   - Report, per R: total outward mass flow (the net of outward and inward is reported too),
     and θ₅₀ and θ₉₀ enclosing 50 % and 90 % of the outward flow.
   - Cai: outward radial mass flux on the same sphere from the `caiplate` disk
     integration, extended to the radial flux component.
   - The plate run's inward crossings quantify the plate gas reaching back to each R.
2. **Plate capture.** All quantities are normalized by the measured injected rate
   ṁ_inj (net of nozzle backflow is also reported):
   - Cai: forward mass flow through the plate rectangle at x = H;
   - free twin: forward (and net) mass flow through the virtual rectangle at x = H;
   - plate run: incident wall mass rate on the upstream face (repeat impacts counted).

   The ratio plate ÷ free twin quantifies how introducing the plate changes arrivals.
3. **Heat budget** (same faces as `heat_load_w`). The report gives ṁ_inc,
   e_net = (Ėin − Ėout)/ṁ_inc and Q = ṁ_inc·e_net, and decomposes
   ln(Q_DSMC/Q_Cai) = ln(ṁ ratio) + ln(e ratio). Cai's ṁ_inc and incident energy come
   from the same disk integration, with re-emission at 2kT_w per molecule.
4. **Bending.** The cumulative normal-force fraction F(<s)/F_half against s for s = y
   and s = z, and the moment arm M_half/F_half, come from the existing face pressures
   (`family.half_plate` conventions, Cai and DSMC). The band tallies give the uncertainty.

### Acceptance

- **A0 (before any new diagnostic is interpreted).** From the production cases' saved
  data, recompute the integrated loads through the new code path: the same faces and the
  same time/window, through `post.compare` and `family.half_plate`. These must match the
  stored `cai_comparison.yaml` / family tables to round-off.
- **A1 (in-run identity).** In each new run, the Δt-weighted mean of the history's `Q`,
  `Fx` and `MHalfY` over the sampling window must equal the field-based heat load, force
  and M_half from that run's final `surfaceHeatTransfer_Ar` / `fD_Ar` to ≤ 1e-6 relative.
  They are the same events, so this verifies the sign convention and the factors.
- **A2 (reruns).** New-run integrated loads must agree with production within the
  measured sampling uncertainty (|Δ| ≤ 2σ combined).
- **A3 (restart).** A Kn100 pilot copy stopped at a mid-sampling write and resumed,
  including one forced re-split, must have no gap or overlap in t. Summed blocks must equal
  summed rows. The step counter must be continuous.
- **A4 (collisionless check).** At Knₑ = 100, the free-twin hemisphere fluxes and plate
  capture must match Cai within uncertainty.
- **A5 (mass closure).** In the free twin, ṁ_inj − backflow ≈ the total outward flow at
  each R, within uncertainty.

### Deliverables

- One command: `python -m plumetools.plateugf diagnostics compare Cases/Kn100_free
  Cases/Kn100_zD25` → `results/diagnostics/<Kn>/`, containing:
  - `summary.json` (machine-readable: every metric with its σ, flags, settling times);
  - `angular.csv`, `capture.csv`, `heat_budget.csv`, `spanwise.csv`, `history_binned.csv`;
  - figures: `angular-vs-radius.png`, `spanwise-cumulative.png`, `plate-budget.png`.

  `runCompare.sh` wraps it as an msub job.
- `README.md` in the study: how to enable sampling (the dictionary entry), how to choose
  `blockInterval`, and the restart rules.
- Choosing `blockInterval`: aim for ≥ 50 blocks over the sampling leg and ≥ 20 steps per
  block. The default is (sampling-leg length)/100. It does not affect the per-step history.

## 6. The new study `cases/plate-diagnostics/`

- **Its own files:** `study.yaml`, `generate_cases.py`, `hpc_env.sh` (sources
  plate-unigas's, then puts the diagnostics install first), `runBuild.sh`, `runCompare.sh`
  and `README.md`. Pilot `Cases/`: `Kn100_zD25`, `Kn0p01_zD25`, `Kn100_free`,
  `Kn0p01_free` (free twins carry H = 25 Dₑ for their virtual plane).
- **Reuse.** Cases are generated by the existing `plumetools.plateugf.generation`, which
  gains two options:
  - `diagnostics:` (writes the dictionary entry above);
  - `plate.present: false`, for the free twin, with this behaviour:
    - the same blockMesh domain and the same cone refinement regions;
    - the plate surface is not snapped;
    - the plate's refinement level is kept as a box of the plate's size, so the mesh at
      x = H matches;
    - collisionless decomposition weights without the plate.

  Production cases are not regenerated.
- **Same everything else:** `unigas.yaml`, particle weight, legs and `writeInterval`.
  Runs use the existing `Allrun` / `runCase.sh` / rebalancing unchanged.
- **Jobs.** These respect the 4-queued-job limit:
  - mesh and run are one job per case;
  - Kn100 free and plate run sequentially in one job;
  - the compare job depends (`afterok`) on the other three.

## 7. Calls made by Claude (owner may override)

- The study name `cases/plate-diagnostics`, the solver worktree path and the install
  directory.
- Back-tracing for virtual surfaces, with a guard, instead of a tracking-loop hook.
- Wall and injection columns written per modelled quarter; factors applied in Python.
- Per-step shear-magnitude column kept for startup only; the steady shear metric is
  field-based.
- Hemispheres only over θ ≤ 90°: the nozzle sits on the domain's upstream face.
- MSER-5 for settling; batch means with a 25 % sensitivity threshold and ≥ 10 batches.
- Block grid anchored at t = 0; steps assigned to blocks whole by end time.
- The free twin keeps the plate's refinement box so meshes match near x = H.

## 8. Risks

- The per-step cost of back-tracing is one extra pass over the parcels, a few % of a
  step. It is measured in the Kn100 pilot and reported.
- The extra reduction per step is one `reduce` of about 30 doubles, negligible at 192
  ranks. Kn0p01 runs about 120 k steps; at about 25 columns and %.10g the history is
  about 30 MB per case.
- If the Kn0p01 free twin is much more expensive than its plate case, that is still
  about hours, not days.

## 9. Left open / follow-ups

- Attribution of the plate-vs-free difference to near-wall collisions specifically needs
  an additional control, for example a specular or absorbing plate. It is out of scope.
- Extending to the full sweep is a matter of `generate_cases.py --only …`. The 2-node
  Kn0p001/0p0001 cases need the plate study's multi-node env, which is inherited.
