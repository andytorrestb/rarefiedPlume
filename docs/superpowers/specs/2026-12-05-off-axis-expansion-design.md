# Off-axis expansion on the spheres — design (short)

## Intent

The user asked whether the sphere graphs capture the off-axis expansion and
wants a more direct comparison, e.g. the velocity perpendicular to the flow.
All three readings were chosen ("can we do all three"):

- **A. sideways speed** U_⊥ = √(U_y² + U_z²) (perpendicular to the nozzle axis);
- **B. turning** U_θ, the velocity along the sphere (positive away from the
  axis), and the flow angle α = atan2(U_θ, U_r) in degrees — 0 for gas in
  straight flight from the nozzle, so non-zero α is deflection;
- **C. mass spread** dm/dΩ_out / dm/dΩ_Cai against θ, and θ50, θ90 (angles
  enclosing 50 / 90 % of the outward mass flow) from the angular tally.

## Approaches

Velocities come from the same nearest-cell `UMean` sample as U_r (no new
run); Cai's from the same `analytical.moments` vector. C uses `angular.csv`
(molecules counted). Considered and set aside: a cylindrical-radius velocity
only (mostly geometry, U sin θ). Caveat to keep in captions/README: where
outgoing and reflected streams overlap (plate cases), UMean is a blend — α and
U_θ describe neither stream; C does not have that problem.

## Changes

1. `spherefields`: `_at` and `cai_at` return `U_theta`, `U_perp`, `alpha`;
   `FIELDS` gains them (after U_r), so `sphere-profiles`, `sphere4-maps`,
   `sphere-3d-*`, `sphere-quarters-*`, `cone-section` CSV and
   `sphere_profiles.csv` carry them. In `sphere4-maps` the third column is the
   plate − free difference for every velocity and for α (±300 m/s, ±45°).
   On the axis (θ = 0) U_θ and α are undefined → NaN.
2. `spherefamily` / `sphere-family`: rows n/n_Cai, U_r/U_r,Cai,
   U_⊥/U_⊥,Cai, α − α_Cai [deg], T/T_Cai, dm/dΩ_out / dm/dΩ_Cai.
   `sphere_family.csv` gains `theta50_{free,plate,cai}`,
   `theta90_{free,plate,cai}` and `alpha_free` (Cai-mass-flux-weighted mean
   of α_free − α_Cai: the free plume's net turning). Old CSVs without the new
   columns: those rows are blank, nothing fails.
3. Rerun `runCompare.sh` (both Kn) to regenerate everything.
