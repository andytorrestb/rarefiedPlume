# Plate-diagnostics pilot — acceptance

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

