# Cai2012 uniGasFoam sweep: family-level comparison with Cai — design

Date: 2026-11-25. Size: a project (one new module, ~17 figures, tables, metadata).

## Intent

Compare the uniGasFoam hybrid USP-DSMC free-plume cases (`cases/cai2012-unigas`)
with Cai's collisionless analytical solution **across the Kn_e sweep**, on the
centreline, on off-centre rays, and over the meridional plane. The output is
diagnostic data for future work and cases: breadth over polish of any one
metric. Initial results now with the 5 finished cases (Kn_e = 100, 10, 1, 0.1,
0.01); the same command is re-run when Kn_e = 0.001 finishes (Kn_e = 1e-4 was
cancelled 2026-11-25), picking up whatever cases have results.

## Goals

- Per-Kn_e comparison of sim vs Cai on the centreline and on rays from the
  exit centre at θ = 5°, 10°, 20°, 40°, 80° (user's angles).
- Error **localized** (along each line) and **total** (one number per line per
  Kn_e, and over the whole meridional plane) — user's request.
- **One dedicated figure per comparison across the Kn_e sweep**; related panels
  may be grouped as subplots (user's request).
- Concise, publication-quality labels; descriptions and nomenclature in a
  metadata file, not on the figures (user's request).
- Every number behind a figure written to CSV/YAML.
- Re-runnable in seconds; discovers finished cases itself.

## Non-goals / anti-goals

- No new solver post-processing, no OpenFOAM reads, no jobs: it consumes the
  per-case outputs `Allcompare.py` already wrote (`results/`).
- No change to any case or to the per-case pipeline.
- No validation verdicts or tolerances (Cai's reported errors are not
  tolerances here, as in `comparison.yaml`). Anti-goal: figures that imply a
  pass/fail.
- Anti-goal: busy figures — titles/legends that carry paragraphs.

## Approaches (user picked A)

- **A. Family script over existing per-case outputs (chosen).** Reads each
  case's `results/centerline_extended.csv` and `results/meridional_plane.csv`,
  samples rays from the plane, computes errors, draws figures. Seconds, login
  node, re-runnable. Cost: rays come from the centre-plane slice, noisier at
  low density than an azimuthal average.
- B. Recompute from raw 3-D OpenFOAM fields with azimuthal averaging: better
  statistics, needs a job per run, ~2× the code. Possible later upgrade behind
  the same figures.
- C. Extend each case's `Allcompare.py` + family plotter: re-post every case,
  more moving parts, same figures as A.

## Decided with the user

- Quantities: all four Cai provides — n/n0, velocity, T/T0, p/p0.
- Error measures: signed relative error (sim − Cai)/Cai, and absolute error
  normalised as in `comparison.yaml` (scale 1 for n, T, p; S0 for velocity).
- Total error: RMS, mean |·| and max |·| per line, and over the meridional plane.
- Exclusions: reuse `comparison.yaml`'s — Cai n/n0 < 1e-3 (density floor) and
  cells within 0.1 D of the nozzle lip (`nozzle_lip_zone`), and unoccupied cells.
- Figures (one file each):
  1. Profiles, one per line (6): 2×2 panels (n, u, T, p) vs distance; colour =
     Kn_e, solid = sim, dashed = Cai; n on a log axis.
  2. Localized error, one per line (6): same layout, signed relative error vs
     distance.
  3. Total error vs Kn_e, one per quantity (4): RMS relative error vs Kn_e (log
     x); one curve per line plus the plane.
  4. Field error map (1): rows = quantities, columns = Kn_e, signed relative
     error on the meridional plane, shared diverging colour scale per row.
- Outputs: CSV/YAML of all numbers + `metadata.yaml` (symbols, definitions,
  floors, cases used and their times, provenance).

## Design (builder's calls marked *Call*)

- Module `plumetools/cai2012ugf/family.py`; CLI
  `python -m plumetools.cai2012ugf.family <Cases dir> <out dir>` (*Call*:
  default out `cases/cai2012-unigas/results/family/`). Pure functions for
  loading, ray sampling, metrics; one function per figure; matplotlib Agg,
  as in `plumetools/cai2012/post.py`.
- Case discovery: every `Cases/*/results/comparison.yaml` with both CSVs;
  Kn_e from `comparison.yaml` `case.Kn`. Cases missing results are listed in
  metadata as skipped, not an error.
- Centreline: from `centerline_extended.csv` (has p/p0); velocity = axial
  U√β₀, distance x/D.
- Rays (*Call*): wedge sampling on the meridional plane — cells whose polar
  angle from the exit centre (atan2(|z|, x)) lies in θ ± 1.25° (2.5° wedge, as
  the existing angular profile's bins), **both half-planes pooled** (axisymmetry
  doubles the samples), binned along R/D (bin width 0.1 D, *Call*), cell values
  averaged per bin. Velocity on rays = u_R√β₀ (speed along the ray; equals the
  axial speed on the axis). Distance = R/D from the exit centre.
- Sim and Cai values are the per-cell pairs already in the CSVs — no new
  analytical evaluation.
- Centreline Cai values are the bin-matched `*_analytical` columns (as
  `comparison.centerline_extended` uses), not `*_analytical_axis`.
- Errors: unsigned statistics via `plumetools.cai2012ext.comparison.masked_metrics`
  where it fits (same definitions as the per-case `comparison.yaml`); the signed
  localized error (sim − Cai)/Cai is computed separately (`masked_metrics`
  returns only |·| statistics).
- **Velocity on the plane = u_R√β₀** (*Call*, from the builder check): the same
  quantity as the rays (and the axial speed on the axis), so the plane and ray
  curves in figure 3 measure one thing. `comparison.yaml`'s plane velocity is
  the axial u_x, whose Cai value is small at large angles and inflates its
  relative error; metadata states the difference.
- **Plane totals are area-weighted** (*Call*, from the builder check): the
  centre-plane grids differ across the sweep (uniform 0.1 D at Kn_e = 100–1,
  graded and exit-packed at 0.1 and 0.01), so per-cell averages would put
  mesh, not physics, into the Kn_e trend. Cell area from the neighbour
  spacing of the (rectilinear-per-case) centre-plane grid. The unweighted
  per-cell values are also written to the tables, for continuity with
  `comparison.yaml`; figures use the weighted ones.
- Rays end where they leave the plane window (x/D ≲ 10, |z|/D ≲ 5): R/D ≈ 10
  at 5°, ≈ 7.8 at 40°, ≈ 5.1 at 80°; profiles share one R/D axis range per
  figure.
- Every case is non-production (`comparison.yaml`); metadata records each
  case's production status. Kn0p001 and Kn0p0001 currently have no comparison
  outputs and are listed as skipped.
- Plot style (*Call*): one consistent Kn_e colour map (sequential, ordered by
  log Kn_e), fixed across all figures; axis labels as symbols
  (`$n/n_0$`, `$u\sqrt{\beta_0}$`, `$T/T_0$`, `$p/p_0$`, `$x/D$`, `$R/D$`,
  `$\varepsilon_n$` …); no titles beyond the line/θ tag; PNG at 300 dpi plus
  PDF (*Call*, for papers).
- Tests: unit tests on synthetic plane data (ray wedge selection, pooling,
  binning, metrics on a known error, case discovery and skipping) and one
  smoke test drawing every figure from a tiny fake family.

## Left to the builder

File naming of figures/tables, exact metadata layout, colour map choice within
the rule above, figure sizes.
