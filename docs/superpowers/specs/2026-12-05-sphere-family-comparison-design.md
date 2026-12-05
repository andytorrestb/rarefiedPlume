# Sphere profiles across cases — design (short)

## Intent

The sphere profiles are the most useful view (user). Compare them across the
Kn cases and put numbers on two separate effects: what collisions do to the
plume (free twin vs Cai) and how far the plate's influence reaches upstream
(plate vs free twin).

## Approaches

- **Normalise by each case's own Cai and overlay, plus a metrics table —
  chosen** (user: "looks good"). Raw profiles differ by ~1e4 in density
  between Kn; Cai (collisionless, no plate) is the common yardstick.
- Overlay raw profiles: unreadable across 4 decades. Not chosen.
- Ratio plate/free only: hides the collision effect. Not chosen.

## Outputs (`results/diagnostics/family/`)

1. `sphere-family.png/.pdf` — columns: the spheres (1, 2, 4 m); rows
   n/n_Cai (log), U_r/U_r,Cai, T/T_Cai; one colour per Kn; plate solid, free
   dashed; line at 1. Mean of the y- and z-plane arcs.
2. `sphere_family.csv` — per Kn and radius:
   - `rms_ln_free`: mass-flux-weighted RMS of ln(n_free/n_Cai) over θ, weight
     = Cai's dm/dΩ × solid angle of the bin (from `angular.csv`).
   - `theta10`: smallest θ where n_plate/n_free > 1.1 (NaN if never).
   - `backflow`: plate case Σ dm/dΩ_in ΔΩ / Σ dm/dΩ_out ΔΩ (from `angular.csv`).
   - `ur_axis_ratio`: U_r plate / U_r free at the first θ bin.

## Inputs and wiring

Reads only what `diagnostics compare` already writes per Kn
(`sphere_profiles.csv`, `angular.csv`), so it is cheap and works for any
number of cases. CLI: `python -m plumetools.plateugf diagnostics family
[RESULTS_DIR]` (default `results/diagnostics` beside `Cases/`); Kn order from
the directory name (`Kn0p01` → 0.01). `runCompare.sh` runs it after the pairs.
A Kn directory missing either CSV is skipped with a note.

## Left to the builder

Colours (sequential by log Kn), axis limits.
