# Plate-diagnostics pilot — acceptance

Solver: uniGasFoam-diag `plate-diagnostics-v1` (c1a7cf8). Cases: `Cases/Kn100_zD25`,
`Kn100_free`, `Kn0p01_zD25` and `Kn0p01_free` (H/D_e = 25).

| job | what |
|---|---|
| 87289 | Kn100_zD25, then Kn100_free |
| 87290 | Kn0p01_zD25 |
| 87291 | Kn0p01_free |
| 87292 | runCompare.sh (afterok on the three above) |

## A0: stored loads reproduced (production cases, read-only, before the pilot)

`python -m plumetools.plateugf diagnostics reproduce` on `cases/plate-unigas/Cases/Kn100_zD25`
and `Kn0p01_zD25`: **ok** for both. All 8 stored loads (normal force, heat and shear,
sim and Cai; plate_summary heat and force) matched with relative difference 0.0.

## A1–A5: pending (filled in after the runs)
