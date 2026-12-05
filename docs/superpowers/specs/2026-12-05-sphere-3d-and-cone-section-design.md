# Sphere 3-D view and cone cross-section — design (short)

Follows `2026-12-04-sphere-fields-and-first-hits-design.md`.

## Intent

The user wants to *see* where the sphere data comes from: the diagnostic
spheres (R = 1, 2, 4 m) as surfaces in 3-D, coloured by the flow fields, and
the circle a cone of fixed expansion angle (default θ = 30°) cuts on each
sphere. Free twin beside plate case, so the plate's backflow is visible.

## Approaches

- Interactive HTML (plotly) — first chosen, then withdrawn by the user: the
  results live on the HPC and are looked at as images, so everything is a
  static PNG/PDF.
- **Static matplotlib 3-D — chosen.** Nested spheres would hide each other,
  so the full view is a cutaway (the quadrant facing the camera removed, like
  a cut onion) and every radius is also drawn on its own.

## Outputs (per Kn pair, in `results/diagnostics/<Kn>/`, PNG + PDF)

1. `sphere-3d-<field>.png` for field in n, U_r, T, Ma, Kn — the forward half
   of each sphere (the modelled quarter mirrored across y = 0 and z = 0),
   radii 1, 2, 4 m nested as a cutaway, plate outline at x = 5 m and the
   nozzle axis drawn; two columns, free twin and plate case; one shared
   colour bar (log for n and Kn).
2. `sphere-quarters-<field>.png` — the modelled quarter only (as simulated,
   not mirrored), one panel per radius (1, 2, 4 m), rows free and plate,
   same colour bar, plate outline in each panel.
3. `cone-section.png` — at θ = 30° (`--cone-theta`): top row, the three
   circles seen down the nozzle axis as rings coloured by the field
   (mirrored to 360°), free vs plate; bottom row, n, U_r, T, Kn around each
   circle vs azimuth φ, with Cai's value (constant in φ) as a line.
4. `cone_section.csv` — the values behind figure 3.

## Fixes folded in (from the Kn100 v2 figures)

- Ma (and the ratio maps) blow up to ~1e8 in near-empty cells, where too
  few parcels give T_tr ≈ 0: Ma and T read NaN where T_tr < 1 K. (A density
  cut does not work: the bad cell is at 3e-5 of the sphere's peak n.)
- False NaN gaps at θ ≈ 32°, 44°: the "off the mesh" test uses
  cbrt(V); stretched cells fail it. Use the cell's half-diagonal bound
  (√3/2 × the largest cell dimension, estimated as 2 × cbrt(V) when only V
  is known) — points truly outside the mesh are still far past that.

## Constraints

- Sampling reuses `spherefields.sample` (nearest cell centre, no
  interpolation), so the 3-D view shows exactly the numbers in the other
  figures.
- `--no-fields` skips all of these. No new dependency (matplotlib only).
- Grid: θ step 1°, φ step 2° per quarter.

## Left to the builder

Colour scales per field (shared between free and plate), camera angle,
ring widths, which quadrant is cut away.
