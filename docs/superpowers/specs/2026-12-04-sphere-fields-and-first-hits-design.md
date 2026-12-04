# Sphere flow fields and first-hit counting — design

Extends the plate-diagnostics study (`cases/plate-diagnostics`, spec
`2026-12-04-plate-diagnostics-design.md`). Status: draft for approval.

## Why

The pilot answered *what* differs between Cai and USP–DSMC at Kn_e = 0.01 (heat −24 %,
shear +41 %, normal force −3 %, force centre moved outward), but two of its figures are
hard to trust without seeing where the numbers come from:

1. The angular figure samples mass flux on spheres of R = 1, 2, 4 m around the nozzle.
   Nothing shows where those spheres sit relative to the plume and the plate (the plate
   face is at x = 5 m, so the 4 m sphere passes 1 m in front of it), or what the gas is
   doing there.
2. The plate's incident mass rate is 1.34 × the injected rate. It counts **impacts**, so
   a molecule that hits three times counts three times. It reads as if mass were
   created. The total stays (it is the right quantity for the heat decomposition), but it
   needs a once-per-molecule companion.

## Goals

- **G1 — where the spheres are.** Side views (x–y and x–z planes through the axis) of the
  time-averaged number density, with the three sphere arcs, the plate, the virtual plate
  (free twin) and the nozzle drawn on top; free twin and plate case, each Kn_e.
- **G2 — flow fields along the spheres (main figure).** For each sphere, against polar
  angle θ (0–90°, same bins as the angular tally): number density, radial velocity,
  translational temperature, Mach number and local Knudsen number (`KnGLL`); along both
  symmetry planes (y-plane and z-plane, because the plate is 34 × 12 m, not round);
  lines for free twin, plate case and Cai (Cai has no Knudsen line).
- **G3 — maps on the 4 m sphere.** Colour maps over θ × azimuth (0–90° × 0–90°, the
  quarter domain) of the same fields, free twin and plate case, plus the plate/free ratio
  — the sphere where the plate's rectangular shape matters.
- **G4 — count each molecule once.** A per-particle plate-hit counter; every plate tally
  split into first hits and repeat hits; new metrics: first-hit arrival fraction
  (≤ 1 by construction), mean hits per arriving molecule, and energy per kg for first vs
  repeat hits. The existing impact-counted totals and figures stay.

## Non-goals

- No change to the production solver install, production cases, or `cases/plate-unigas`.
- No change to numerics, boundary conditions, or the full-field write interval.
- No 3D renders or animations.
- No new runs of the free twins: G4 needs a wall, and their fields for G1–G3 exist.

## Anti-goals (would be a failure even if it ran)

- The counter changes particle motion or the random-number sequence (the diagnostics are
  passive; the existing identity checks must still pass at the same tolerances).
- Counters reset or double on restart, re-split or processor transfer, so "first hits"
  jump at segment boundaries.
- A first-hit fraction that can exceed 1, or first + repeat ≠ total.

## Constraints

- Solver work only in `uniGasFoam-diag` (branch `feat/plate-diagnostics`), built into the
  diag install; production md5 check before and after every build.
- All runs, builds and sampling through `msub`; nothing over ~1 min on the login node;
  at most 4 queued jobs.
- Quarter domain: tallies are for the modelled quarter, ×4 (symmetry multiplicity) for
  full-plate numbers, as now.
- History file: new columns appended as `plateDiagnostics history v2`; the reader keeps
  reading v1 files (pilot outputs stay readable).

## Approaches considered

**Sphere fields (G2/G3).** (A) profiles against θ along the two symmetry planes;
(B) θ × azimuth maps over each sphere; (C) both, maps only on the 4 m sphere.
**Chosen: C** (user). A lines up with the angular flux figure and with Cai at every θ;
the map adds the full-surface view only where the plate breaks axisymmetry.

**Sphere picture (G1).** (A) geometry schematic from the case settings; (B) the same
outlines over the simulated density. **Chosen: B** (user): it also shows the plume and
the dense layer in front of the plate that the spheres cut through.

**Once-per-molecule counting (G4).** (A) per-particle counter in the solver; (B) an
estimate from existing tallies without a solver change — rejected, it cannot separate
first from repeat hits. **Chosen: A** (user). Within A: a dedicated per-particle field
rather than spare bits of the existing `newParcel` integer — *my call*: clearer, gives the
hit number, not just a flag; costs a larger edit to the parcel class.

## Design decisions

### G4 — the counter (solver)

- `uniGasParcel` gains `label wallHits_` (0 at insertion and initial fill). It is
  written and read with the other parcel fields (read-if-present, default 0, so older
  restart files load), sent with the parcel on processor transfer, and copied to clones
  made by cell/radial weighting (a clone represents the same molecules).
- At each wall interaction on the diagnostics' wall patch, the tallies are taken with the
  **pre-impact** count: hit number k = `wallHits` + 1; then `wallHits` is incremented.
  The plate is the only wall in these cases; the counter counts hits on any wall patch,
  and only the diagnostics' wall patch is tallied.
- Split tallies (per face, like the existing ones): incident mass, incoming energy,
  reflected energy and wall force for first hits (k = 1); repeats are total − first, so
  the identity first + repeat = total is exact by construction. The upstream-face split
  is reported too (QUp, mIncUp), because Cai's decomposition uses that face.
- A hit-number histogram of incident mass, k = 1 … K−1 and ≥ K (*my call*: K = 8).
- History v2 appends step totals `mIncFirst EinFirst EoutFirst FxFirst mIncUpFirst
  QUpFirst`; blocks gain the hit-number histogram tally.

### G4 — metrics and figure (Python)

- First-hit arrival fraction ṁ_first / ṁ_inj (check: ≤ 1 within its σ; flag otherwise).
- Mean hits per arriving molecule ṁ_inc / ṁ_first.
- Energy per kg, first vs repeat: (Ein − Eout)/m for each class.
- Heat decomposition extended: first-hit and repeat-hit contributions to
  ln(Q/Q_Cai) shown beside the existing three bars.
- `plate-budget` figure: arrival-fraction panel gains a "plate, first hits" bar next to
  "plate, incident"; a third panel shows energy per kg (Cai, first hits, repeat hits).
- `summary.json` gains a `first_hits` block; v1 histories give `null` there and a flag
  `no_first_hits`.

### G1–G3 — sampling and figures (Python + one sampling job per case)

- Source fields: the sampling-window averages at the final time (the `*Window` fields if
  they are the window average — the builder confirms against `run_window`).
- Fields: number density, radial velocity component, translational temperature, Mach,
  `KnGLL` (*my call* on this set; user did not object).
- Cai: `plumetools.cai2012.analytical.moments` at the same points (density, velocity,
  temperature; Mach from those); no Cai Knudsen line.
- Points: G2 — θ at the angular-tally bin centres on each sphere, in the y-plane and the
  z-plane (just inside the symmetry planes); G3 — the same θ grid × azimuth 0–90° on
  the 4 m sphere; G1 — the two axial planes over the whole domain.
- Figures (PNG + PDF, same colours as now: free `#0072B2`, plate `#D55E00`, Cai black):
  `geometry-density.*` (G1), `sphere-profiles.*` (G2: rows = fields, columns = spheres,
  solid y-plane / dashed z-plane), `sphere4-maps.*` (G3).
- One command: `diagnostics compare` gains these figures; `--no-fields` skips them.
- The angular figure's panel titles also show R/D_e (5, 10, 20).

### Validation

- Unit tests for the new reader columns, metrics, sampling geometry and figures.
- Solver smoke (Kn100 plate case): the existing identity, block and energy checks still
  pass; first + repeat = total per row exactly; first-hit fraction ≤ 1; the per-row loads
  equal the previous build's for the same run (counter is passive).
- Restart smoke: counters survive a restart and a re-split (no jump in the first-hit rate
  at segment boundaries; same harness as job 87277).
- Overhead re-measured on a whole node; report it beside the current +7.1 %.
- Re-run the two plate pilot cases (Kn100_zD25, Kn0p01_zD25) on the new build; the
  acceptance report gains the first-hit section and the new figures.

## Left to the builder

- How the sampling is done (OpenFOAM `sample` with point sets in a job, or reading the
  decomposed fields with the written cell centres in Python) — whichever is exact to the
  cell value and fits a short job.
- Exact normalisations and axis ranges of the new figures.
- Where in the wall-interaction code the counter is incremented, as long as tallies use
  the pre-impact count and particle motion is unchanged.
