# Plate-unigas sweep: family-level comparison with Cai's impingement model — design

Date: 2026-11-26. Status: draft for approval.
Sibling of `2026-11-25-cai-ugf-family-comparison-design.md` (the free-plume family).

## Intent

The 21 plate-impingement cases (`cases/plate-unigas`, Kn_e 100 … 1e-4 × z/D 25/50/100,
uniGasFoam hybrid USP-DSMC, quarter geometry) each already compare their upstream face
with Cai's collisionless plume on a fully diffuse plate (`plumetools.plateugf.caiplate`,
`results/cai_comparison.*`). What is missing is the family view: how the departure from
Cai's model in pressure, shear and heat flux, and in the plate-integrated loads, grows
as Kn_e falls and changes with stand-off. Like the free-plume family, this is diagnostic
data for future work; nothing is validated or judged. The plate is 34.14 × 11.88 m, the
size of one ISS solar-array wing, so integrated loads are also reported as moments
about points that matter for ISS operations.

## Goals

- Local comparison along two straight lines on the upstream face: the plate's two
  centrelines, along y (span, 34 m) and along z (chord, 12 m). Quantities: pressure p,
  shear magnitude |τ|, heat flux q. Both models with fully diffuse walls at T_w.
- Local errors along each line and over the whole upstream face (a face-error map).
- Total (line- and face-aggregated) errors: RMS / mean / max of the relative and the
  scaled-absolute error, as in the free-plume family.
- Integrated quantities, simulation vs Cai, for the full plate (quarter × 4):
  normal force F_x, heat load Q, ∫|τ| dA, and moments (see Moments).
- Two plot sets: one per stand-off coloured by Kn_e (as the free-plume family), and
  one per Kn_e coloured by stand-off, to compare z/D 25/50/100 directly.
- Rerunnable as cases finish; a case without finished post-processing is skipped with
  the reason recorded.
- Concise scientific labels; the nomenclature lives in a metadata file.

## Non-goals / anti-goals

- No new simulation, re-post-processing or batch job: read only what each case's
  `runPost.sh` already wrote. The 14 finished cases' results are not touched.
- No change to `plumetools.plateugf.post` or `caiplate` behaviour.
- No verdicts ("agrees", "valid"): report differences.
- Anti-goal: a moment that silently hides the quarter-geometry mirroring (all moments
  are computed by explicit mirroring, not by a symmetry shortcut).
- Anti-goal: figures whose colours collide between the two sets (a Kn colour must
  never be mistaken for a stand-off colour).

## Approaches (user picked A)

- **A — new plate family layer (picked).** `plumetools/plateugf/family.py` and
  `familyplots.py` read each case's existing CSV/YAML results; shared pieces
  (`error_stats`, `kn_colour`, metadata style) are imported from
  `plumetools.cai2012ugf`. Seconds on the login node; fits rerun-as-cases-finish.
- B — extend `cai2012ugf/family.py` to both families: one tool, but rays-in-a-gas and
  faces-on-a-plate differ enough to fill it with branches.
- C — extend per-case `plateugf/post.py` and re-post every case: needs batch jobs and
  rewrites finished cases' results.

## Decided with the user

- Approach A; native execution style as before.
- Lines on the plate, local + total errors, against Cai's diffuse-wall model.
- Integrated F, Q multiplied by 4 (quarter geometry); moments account for each
  mirrored image's arm.
- Moments serve both uses (user accepted "both" — "looks good"):
  station-level torque about the wing root and the station centre of mass, and the
  structural half-wing centre of pressure / bending moment.
- Plot set 1: one set per stand-off, coloured by Kn_e. Plot set 2: one set per Kn_e,
  coloured by stand-off with a scientific, distinct colour scheme.

## Design (builder's calls marked *Call*)

### Inputs per case (`cases/plate-unigas/Cases/<case>/`)

- `case.yaml`: Kn_e, stand-off H = `plate.standoff_m`, plate size, T_w, D, z/D.
- `results/cai_comparison.csv`: per upstream face y, z, area, p/|τ|/q sim and Cai.
- `results/cai_comparison.yaml`: `time`, `leg` (sampling / startup).
- `results/plate_loads.csv`: every plate face (upstream side +1, lee −1, edge 0) with
  x, y, z, area, p, |τ|, q and the force density vector `fD_{x,y,z}` (Pa).
- `results/plate_summary.yaml`: `symmetry_multiplicity` (4), already-scaled totals
  (a cross-check: the family's F_x and Q must reproduce them to 1e-9 relative).

A case is skipped (reason recorded) if any file is missing or malformed; a `leg` other
than `sampling` is included but flagged in the outputs and drawn hollow.

### Lines

Faces touching z = 0 (along y) and y = 0 (along z), with the same rule as
`post.profiles`: face centre within 0.51·√area of the plane. Coordinate
s/H (s = y or z, H = stand-off), so lines from different stand-offs share one
angular-like axis (s/H = tan of the angle off the plume axis seen from the exit).
*Call*: values normalised by Cai's at the plate centre at that stand-off:
p/p_C0, q/q_C0; shear by Cai's peak on that line, τ/τ_C,max (Cai's τ is 0 at the
centre). Cai's normalised curves nearly collapse across stand-offs, which makes
set 2 a direct comparison.

### Errors

- Local: signed relative error ε = (sim − Cai)/Cai per face, and scaled absolute
  error (sim − Cai)/scale with scale = p_C0, q_C0, τ_C,max.
- *Call*: relative error only where Cai ≥ 1e-3 of its line/face peak (avoids the
  τ = 0 centre and far edges); absolute error everywhere.
- Totals: `cai2012ugf.family.error_stats`, unweighted along lines (faces are near
  uniform there), area-weighted over the whole upstream face.

### Integrated quantities (full plate)

Built by explicit mirroring: each quarter face i at (x, y, z) with force
F_i = fD_i·A_i has images (x, ±y, ±z) with force (F_x, ±F_y, ±F_z) — 4 images.
Totals are sums over all images (= ×4 for F_x and Q).

- Simulation: whole plate (all faces, fD) and upstream face only.
- Cai: upstream face only (it predicts no load on the lee face); F = p_C n_x A plus
  shear τ_C along the outward radial direction (y, z)/r — exact for Cai's
  axisymmetric plume.
- Reported: F_x, Q, ∫|τ| dA, and the moments below; sim, Cai, ratio sim/Cai.

### Moments

M_P = Σ_images (r_i − P) × F_i (N·m), all three components. With the plume centred
and normal, M_P = (c − P) × F_total exactly, so station-level moment errors equal the
force error — reported anyway, with a unit test asserting the identity.

Pivots (*Call*, editable in a `pivots.yaml` next to the outputs, defaults written on
first run):

- `plate_centre` (H, 0, 0): sanity, must be ≈ 0.
- `wing_root` (H, −L_y/2, 0): the beta-gimbal end of the wing; root bending about z,
  |M_z| = F_x·L_y/2.
- `station_cm`: the station's centre of mass, for the attitude-disturbance torque.
  **Placeholder** default (H, −L_y/2 − 30 m, 0), flagged as such in metadata until
  the user sets a real arm.

Structural, distribution-sensitive (the part that differs from the force error):

- Half-wing (y > 0, both z images) bending moment about the chord centreline,
  M_y-half = Σ y F_x, and its centre of pressure y_cp = M / F_x,half.
- Half-chord (z > 0) likewise, z_cp.
- Reported as sim, Cai, ratio and y_cp/H, z_cp/H.

### Colours and labels

- Kn_e: `cai2012ugf.familyplots.kn_colour` (viridis on fixed log range) — unchanged,
  so a Kn_e has the same colour in both families.
- Stand-off: *Call* Okabe–Ito, colour-blind safe and not on viridis:
  z/D 25 `#0072B2` (blue), 50 `#009E73` (green), 100 `#D55E00` (vermilion), with
  redundant markers ○ □ △.
- Simulation solid with markers; Cai dashed in the same colour.
- Labels: $p/p_{C,0}$, $q/q_{C,0}$, $\tau/\tau_{C,\max}$, $y/H$, $z/H$, $\varepsilon_p$,
  $\mathrm{Kn}_e$, $z/D$; definitions in `metadata.yaml`.

### Figures (PNG + PDF), `cases/plate-unigas/results/family/`

Set 1, per stand-off (×3): `zD<h>_profiles_along_y`, `_profiles_along_z`
(3 panels p, τ, q), `zD<h>_error_along_y`, `_error_along_z`, `zD<h>_face_error`
(rows Kn_e, columns p/τ/q, diverging map on the plate quarter).
Set 2, per Kn_e (×7, as available): `Kn<k>_profiles_along_y`, `_along_z`,
`Kn<k>_error_along_y`, `_along_z`.
Family totals: `total_error_lines` (RMS ε vs Kn_e, lines per stand-off, panels per
quantity × line), `total_error_face`, `integrated_ratio` (F_x, Q, ∫|τ| sim/Cai vs Kn_e,
whole plate and upstream), `moments` (pivot moments and y_cp/H, z_cp/H vs Kn_e).

### Tables and metadata

`lines.csv` (case, Kn_e, z/D, line, s/H, sim, Cai, ε, abs error per quantity),
`totals.csv` (per case × line/face × quantity: `error_stats` keys),
`integrated.csv` (per case × quantity × scope: sim, Cai, ratio),
`moments.csv` (per case × pivot: M sim/Cai components, plus half-wing values),
`metadata.yaml` (nomenclature, floors, pivots, colours, cases used / skipped and why,
per-case time and leg, plate_summary cross-check result).

### Entry point

`python -m plumetools.plateugf.family [CASES] [OUT]` (defaults
`cases/plate-unigas/Cases`, `cases/plate-unigas/results/family`). Login-node safe.

### Tests (TDD, `tests/unit/`)

Synthetic plate quarters: line selection; normalisation; error floors; mirroring
gives ×4 for F_x, Q and zero net F_y, F_z; the moment identity
M_P = (c − P) × F for a symmetric load; y_cp of a known distribution; colour sets
disjoint; skip reasons; figure count.

## Left to the builder

- Exact panel layout and figure sizes; marker sizes.
- Whether to factor `_save`/legend helpers out of `cai2012ugf.familyplots` or import
  them as they are (prefer importing, no behaviour change to the free-plume code).
- Face-error map rendering (scatter of face centres vs `tripcolor`).
