# Plate-diagnostics pilot — acceptance

**Update 2026-12-05 (v2):** the plate cases were rerun with `plate-diagnostics-v2`
(8ba0451: per-parcel wall-hit counter, first-hit tallies); see "v2 rerun" at the end.
The sections up to "Caveat" are the v1 pilot (2026-12-04), whose output is kept in
`Cases/Kn100_zD25.v1` and `Cases/Kn0p01_zD25.v1`.

Solver: uniGasFoam-diag `plate-diagnostics-v1` (c1a7cf8). Cases: `Cases/Kn100_zD25`,
`Kn100_free`, `Kn0p01_zD25` and `Kn0p01_free` (H/D_e = 25).

| job | what |
|---|---|
| 87289 | Kn100_zD25, then Kn100_free |
| 87290 | Kn0p01_zD25 |
| 87291 | Kn0p01_free |
| 87292 | runCompare.sh (afterok): cancelled, see below |
| 87324 | Kn100 checks + comparison, rerun after fix 5e15001 |
| 87326 | Kn0p01 checks + comparison (after 87290/87291) |

**Incident (87289).** Both Kn100 cases failed `step_continuous` ("1 step jump")
at the restart between Allrun legs. The data on disk were continuous (13253 → 13254);
the Python merge dropped the last pre-restart row because it cut segments at the
next directory's name, 0.059749381, which is 2.7e-9 below the true restart time
0.0597493811588 (tolerance 1e-9). Fixed in 5e15001: segments are cut by step number,
and window edges taken from directory names are snapped to the step they name
(three regression tests from these numbers, RED on the old code). 87292 could no longer
start (afterok) and was cancelled; 87324/87326 ran the checks and comparisons instead.

## A0: stored loads reproduced (production cases, read-only, before the pilot)

`python -m plumetools.plateugf diagnostics reproduce` on `cases/plate-unigas/Cases/Kn100_zD25`
and `Kn0p01_zD25`: **ok** for both. All 8 stored loads (normal force, heat and shear,
sim and Cai; plate_summary heat and force) matched with relative difference 0.0.

## Run checks (all PASS)

| case | wall clock (run) | step continuity | blocks vs rows (mInj, wall mInc) | per-step energy identity |
|---|---|---|---|---|
| Kn100_zD25 | 2212 s | 0 jumps | 0, 1.2e-15 | 7.1e-16 |
| Kn100_free | 1265 s | 0 jumps | 0, — (no wall) | 0 |
| Kn0p01_zD25 | 13742 s | 0 jumps | 0, 1.6e-14 | 1.2e-15 |
| Kn0p01_free | 4029 s | 0 jumps | 1.6e-16, — | 0 |

Guard violations 0; comparison flags: none (both Kn).

## A1: history vs the existing averaged wall fields — PASS

Δt-weighted history mean over the averaging window against the solver's own field
average (quarter model):

| | Q | Fx | FxHalfY | MHalfY |
|---|---|---|---|---|
| Kn100_zD25 | 5.7e-12 | 5.5e-13 | 5.5e-13 | 1.2e-10 |
| Kn0p01_zD25 | 1.7e-12 | 1.2e-12 | 1.2e-12 | 4.2e-11 |

## A2: pilot loads vs production (`cases/plate-unigas`, `cai_comparison.yaml`) — PASS

Same window as production (t = 0.0597494 → 0.0896309 s), full plate (×4), σ = batch-means
SEM of the pilot (20 equal-time batches). The runs are independent, so the noise of the
difference is ≈ √2 σ; the 2σ test on the pilot σ alone is the stricter one.

| | pilot | production | diff | in σ |
|---|---|---|---|---|
| Kn100 normal force [N] | 1.080135e-4 ± 2.8e-8 | 1.080533e-4 | −3.7e-4 | −1.43 |
| Kn100 heat [W] | 0.0274415 ± 9.1e-6 | 0.0274513 | −3.6e-4 | −1.08 |
| Kn0p01 normal force [N] | 1.044259 ± 4.1e-4 | 1.044623 | −3.5e-4 | −0.88 |
| Kn0p01 heat [W] | 206.959 ± 0.119 | 207.058 | −4.8e-4 | −0.83 |
| Kn100 shear ∫\|τ\| [N] | 3.01609e-5 | 3.01568e-5 | +1.4e-4 | (no σ: field) |
| Kn0p01 shear ∫\|τ\| [N] | 0.421898 | 0.421814 | +2.0e-4 | (no σ: field) |

Note: `summary.json` `loads.*.mean` averages from each load's MSER-5 settle time
(Fx from t ≈ 0.032 s), a longer window than production's; it is the steady mean, not
the production number. Use the table above for like-for-like comparison.

## A3: restart, re-split and checkpointed accumulators — PASS (job 87277)

0 → 1 transit on 12 ranks, `rebalance clear`, 1 → 1.5 on 8 ranks, 1.5 → 2 plain restart:
3 segments, 0 step jumps, blocks vs rows 5.8e-16 / 7.1e-16, identity Q 2.6e-12,
Fx 2.9e-12, MHalfY 3.6e-10, per-step energy 1.5e-15.

## A4: Kn100 plate-free twin vs Cai — PASS

| R sphere | θ50 sim / Cai [°] | θ90 sim / Cai [°] |
|---|---|---|
| 1 | 20.928 / 20.913 | 39.069 / 39.057 |
| 2 | 20.692 / 20.678 | 38.785 / 38.773 |
| 4 | 20.635 / 20.619 | 38.710 / 38.702 |

Capture through the virtual plate: free 0.98979 ± 0.00037, Cai 0.98984 (free/Cai 0.99995).
(At Kn0p01 the same comparison is the physics, not an acceptance test: θ50 is
+1.9° / +2.6° / +3.1° wider than Cai; see the Kn0p01 summary.)

## A5: mass closure on the free twin — PASS

ṁ_inj − ṁ_backflow against the net outward flow through each sphere: Kn100 within
1.2e-4, Kn0p01 within 2.9e-4 (all `ok`).

## Cost

Sampling adds +7.1 % solver CPU (whole-node, 5 alternating runs, job 87284; spread
1.5 % / 2.5 %). Verify-near: 0 missed crossings (87224, 87285).

## Caveat found in the pilot

The history column `ShearAbsUp` sums per-step |τ| over faces; per-step sampling noise
biases it upward (Kn0p01: 0.713 N against 0.422 N from the time-averaged field). Use the
field shear (`shear.shear_abs_field`) as the shear load; `ShearAbsUp` is only for
settling and trend.

## v2 rerun (2026-12-05)

Solver `plate-diagnostics-v2` (8ba0451). Plate cases regenerated clean (a v2 history
cannot continue a v1 one); free twins not rerun (they have no wall).

| job | what |
|---|---|
| 87526 | build 8ba0451 (production md5 unchanged) |
| 87527 / 87528 | smoke Kn100_zD25 16/16 PASS, Kn100_free 12/12 PASS |
| 87552 | restart with 12 → 8 rank re-split, 17/17 PASS (first-hit share continuous, 1.6 σ) |
| 87553 / 87554 | cost, whole node: +6.1 % (plate) / +4.4 % (free) solver CPU |
| 87584 | pilot rerun Kn100_zD25, Kn0p01_zD25: 32/32 checks PASS (incl. `wallhits-field`, `first-hits`) |
| 87585, 87828, 87837, 87842, 87844 | `runCompare.sh`, flags none (later runs add the figures below) |

### A2 again: v2 loads vs production — PASS (also the passivity check)

Same window and method as A2 above (t = 0.0597494 → 0.0896309 s, ×4, 20 batches; the
same script reproduces the v1 rows of A2 to rounding).

| | v2 pilot | production | diff | in σ |
|---|---|---|---|---|
| Kn100 normal force [N] | 1.080379e-4 ± 4.1e-8 | 1.080533e-4 | −1.4e-4 | −0.38 |
| Kn100 heat [W] | 0.0274358 ± 1.2e-5 | 0.0274513 | −5.7e-4 | −1.33 |
| Kn0p01 normal force [N] | 1.044358 ± 4.6e-4 | 1.044623 | −2.5e-4 | −0.58 |
| Kn0p01 heat [W] | 206.952 ± 0.14 | 207.058 | −5.1e-4 | −0.75 |
| Kn100 shear ∫\|τ\| [N] | 3.01679e-5 | 3.01568e-5 | +3.7e-4 | (no σ: field) |
| Kn0p01 shear ∫\|τ\| [N] | 0.421752 | 0.421814 | −1.5e-4 | (no σ: field) |

All within 2σ: the hit counter and the first-hit tallies do not change the plate loads.

### First hits

Each parcel carries the number of times it has hit the wall; an impact is a *first
hit* when that number is 0. Fractions are of the injected mass flow; ± batch SEM.

| | Kn100 | Kn0p01 |
|---|---|---|
| first-hit fraction (whole plate = upstream face) | 0.9899 ± 0.0004 | 0.7314 ± 0.0003 |
| impacts per arriving molecule | 1.0001 ± 0.0005 | 1.827 ± 0.001 |
| impacts that are hit no. 1 / 2 / 3 / 4 / ≥5 | 99.99 % / 0.01 % / – | 54.7 / 24.1 / 11.0 / 5.2 / 5.0 % |
| energy delivered per kg, first hits [kJ/kg] | 282.6 | 206.6 |
| … repeat hits [kJ/kg] | 131.7 | 98.9 |
| Cai [kJ/kg] | 282.7 | 282.7 |
| ln(ṁ_first / ṁ_Cai), ln(e_first / e_Cai) | +0.006, −0.0004 | −0.297, −0.313 |

So mass is not created: at Kn0p01 only 73 % of the injected molecules reach the plate
on their first flight (Cai: 99 %), and those that do return for 1.8 impacts each on
average — the 1.34 × incident mass of the v1 report is repeat impacts. Kn100 matches
Cai on every count.

### Figures added (per Kn in `results/diagnostics/<Kn>/`, across Kn in `family/`)

- `plate-budget` — first-hit arrival and energy per kg beside the totals and Cai.
- `geometry-density` — n/n0 on the symmetry planes with the spheres and the plate.
- `sphere-profiles`, `sphere4-maps`, `sphere-3d-<field>`, `sphere-quarters-<field>` —
  n, U_r, U_θ, U_⊥, α, T, Ma, Kn on the 1, 2, 4 m spheres (profiles, maps, 3-D).
- `cone-section` — the circles a 30° cone cuts on the spheres.
- `ray-profiles` — the same fields along rays at θ = 5–80° to the plate face.
- `family/sphere-family`, `family/ray-family`, `family/sphere_family.csv` — every Kn
  over Cai's: collision effect (`rms_ln_free`, `alpha_free`), reach of the plate
  (`theta10`, `backflow`, `ur_axis_ratio`), spread (`theta50_*`, `theta90_*`).

In plate cases the cell-averaged velocities and T mix outgoing and reflected gas where
both are present (T up to 8 × Cai is that mixture, not heating); the angular tally and
the first-hit numbers count molecules and do not have that limitation.


## Loads vs time (steady state)

Figures `diagnostics/<Kn>/loads-vs-time.png` and `diagnostics/family/loads-time-family.png`
(compare job 87880, 2026-12-05). Plate run, from the per-step `history.dat`;
t_transit = stand-off / exit speed = 7.07 ms; runs end at 89.6 ms = 12.7 transits; the
startup leg (field averaging off) ends at 59.7 ms = 8.4 transits.

`settle_t`: MSER-5 settling time (unchanged method). `converged_t`: the first block end
after which the running mean (from `settle_t`) stays within 2 SEM of the steady mean.

| Kn_e | load | settle_t [transits] | converged_t [transits] | SEM / mean |
|---|---|---|---|---|
| 100 | Fx | 2.5 | 4.9 | 1.9e-4 |
| 100 | ∫\|τ\|dA (up) | 2.8 | 8.4 | 3.4e-4 |
| 100 | Q | 1.8 | 8.2 | 2.3e-4 |
| 100 | M_half,y | 3.5 | 6.6 | 3.1e-4 |
| 0.01 | Fx | 5.8 | 7.3 | 3.6e-4 |
| 0.01 | ∫\|τ\|dA (up) | 5.8 | 7.8 | 4.2e-4 |
| 0.01 | Q | 5.3 | 8.0 | 5.4e-4 |
| 0.01 | M_half,y | 6.2 | 10.2 | 6.7e-4 |

- Every load settles before the startup leg ends (8.4 transits), so the averaged fields
  start on a steady plate. Kn_e = 0.01 needs about twice the transits of Kn_e = 100
  (5–6 against 2–3.5): its loads approach slowly, and Q overshoots by ~17 % at
  1.3 transits before decaying.
- All running means are within 2 SEM (≤ 0.13 %) of their final values by 10.2 transits.
  The latest, M_half,y at Kn_e = 0.01, leaves 2.5 transits of margin before the end of
  the run. For the remade cases, the current 12.7 transits are enough at these two Kn; a
  case where `converged_t` falls in the last ~2 transits needs a longer run.
