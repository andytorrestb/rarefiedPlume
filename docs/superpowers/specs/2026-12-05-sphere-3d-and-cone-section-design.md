# Sphere 3-D view and cone cross-section — design (short)

Follows `2026-12-04-sphere-fields-and-first-hits-design.md`.

## Intent

The user wants to *see* where the sphere data comes from: the diagnostic
spheres (R = 1, 2, 4 m) as surfaces in 3-D, coloured by the flow fields, and
the circle a cone of fixed expansion angle (default θ = 30°) cuts on each
sphere. Free twin beside plate case, so the plate's backflow is visible.

## Approaches

- **Interactive HTML (plotly) — chosen by the user.** Rotate/zoom in a
  browser, a menu switches the field. Needs `plotly` added to the venv.
- Static matplotlib 3-D from fixed viewpoints — no new dependency, but the
  nested spheres hide each other. Not chosen.

## Outputs (per Kn pair, in `results/diagnostics/<Kn>/`)

1. `sphere-3d.html` — the whole forward half of each sphere (the modelled
   quarter mirrored across y = 0 and z = 0), the three radii nested, plate
   outline at x = 5 m; free twin and plate case side by side; field menu:
   n (log), U_r, T_tr, Ma, Kn_GLL (log). Self-contained (plotly.js inlined,
   opens offline).
2. `sphere-quarters.html` — the modelled quarter only (as simulated, not
   mirrored), one panel per radius (1, 2, 4 m), free and plate rows, same
   field menu; plate outline in each panel.
3. `cone-section.png/.pdf` (matplotlib, thesis-ready) — at θ = 30°
   (`--cone-theta`): top row, the three circles seen down the nozzle axis as
   rings coloured by the field (mirrored to 360°), free vs plate; bottom row,
   n, U_r, T, Kn around each circle vs azimuth φ, with Cai's value (constant
   in φ) as a line.
4. `cone_section.csv` — the values behind figure 3.

## Fixes folded in (from the Kn100 v2 figures)

- Ma (and the ratio maps) blow up to ~1e8 in near-empty cells: cells with
  n below 1e-6 × the sphere's maximum n read NaN for Ma and T.
- False NaN gaps at θ ≈ 32°, 44°: the "off the mesh" test uses
  cbrt(V); stretched cells fail it. Use the cell's half-diagonal bound
  (√3/2 × the largest cell dimension, estimated as 2 × cbrt(V) when only V
  is known) — points truly outside the mesh are still far past that.

## Constraints

- Sampling reuses `spherefields.sample` (nearest cell centre, no
  interpolation), so the 3-D view shows exactly the numbers in the other
  figures.
- `--no-fields` skips all of these; a missing plotly gives a flag
  `no_plotly` and skips the HTML, not the run.
- HTML size: θ step 1°, φ step 2° per quarter → well under 20 MB each.

## Left to the builder

Colour scales per field (shared between free and plate), camera start
position, ring widths.
