# Ray profiles — design (short)

## Intent

The user wants to understand every velocity comparison along straight lines
from the nozzle: rays at fixed polar angle θ, fields against distance — the
other slice through the same data as the spheres (fixed R). Chosen: angles
(not more spheres; a 40 D_e = 8 m sphere would pass the plate at 5 m).

## Approaches

- **Rays at fixed θ from the nozzle exit centre — chosen.** θ = 5, 10, 20,
  40, 60, 80° (`--ray-thetas`), in both symmetry planes (y-plane z = 0, solid;
  z-plane y = 0, dashed — the plate is wider in y, so they differ).
- More spheres: only partly possible past the plate. Not chosen.

## Sampling

Same nearest-cell sample as the spheres (fields n, U_r, U_θ, U_⊥, α, T, Ma,
Kn; Cai at the same points). Points log-spaced in R from 0.25 m (2.5 nozzle
radii, clear of the exit) to the ray's end: the plate's upstream face when the
ray meets it (R = x_plate / cos θ, if the lateral position there is within the
plate half-size of that plane), else the last on-mesh point. Free twin and
plate case use the same points (the free ray is cut at the same R).

## Outputs

Per Kn (`results/diagnostics/<Kn>/`):
- `ray-profiles.png/.pdf` — columns the rays, rows n (log), U_r, U_θ, U_⊥, α, T;
  free (blue), plate (vermillion), Cai (black); x = R [m], log; vertical
  marks at the spheres (1, 2, 4 m) and the plate face where the ray meets it.
- `ray_profiles.csv` — all samples.

Across cases (`results/diagnostics/family/`):
- `ray-family.png/.pdf` — same layout, rows n, U_r, U_⊥ over Cai's,
  α − α_Cai, T over Cai's; one colour per Kn, plate solid, free dashed; y-plane.

Same caveat as the spheres: in plate cases velocities blend outgoing and
reflected gas where both are present.
