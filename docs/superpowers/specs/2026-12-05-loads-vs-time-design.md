# Plate loads vs time (steady-state tracking) — design (short)

Follows `2026-12-04-sphere-fields-and-first-hits-design.md`.

## Intent

The study's cases will be remade with the plate diagnostics on. For each one
the user wants to *see* that the plate loads reached a steady state, and how
many transits that took, so the remade runs can be sized. The numbers already
exist (`diagnostics.loads_history`: settling time, steady mean, batch SEM, from
the per-step `history.dat`), but no figure draws them.

## Approaches

- **Per-step history of the diagnostic runs — chosen.** Every step is in
  `history.dat`; no field reconstruction, cheap, runs inside
  `diagnostics compare` / `family`.
- Field-write transient post (`transient.py`, uncommitted in the main checkout,
  never run) — for the production sweep, which has no history. Not needed:
  old cases are not retrofitted. Left parked.

## Outputs

1. `results/diagnostics/<Kn>/loads-vs-time.png|pdf` (plate case; the free twin
   carries no plate loads). Rows Fx, ∫|τ|dA (upstream), Q, M_halfY.
   - Left: block means (thin), running mean from the load's settling time (thick; its last value is the summary's steady mean),
     startup shaded, settling time (dotted vertical), steady mean ± 2 SEM band
     after settling, Cai's value dashed where the summary has one (Q, shear,
     M_half), flags (`no_settle`, `few_batches`, `batch_sensitivity`) in the panel.
   - Right: |running mean / steady mean − 1| on a log axis, with the
     2 SEM / |mean| level: under it and staying there = steady within noise.
2. `results/diagnostics/family/loads-time-family.png|pdf`: one row per load,
   one curve per Kn, block mean / that case's steady mean vs t / t_transit.
3. `history_binned.csv` gains `running_mean`; `summary.json` `loads.<load>`
   gains `converged_t` — the start of the first block after which the running
   mean stays within 2 SEM of the steady mean (NaN if never / SEM NaN).

## Constraints

- Settling detection (`diagstats.steady`) unchanged; numbers in the figure are
  the ones in `summary.json`.
- matplotlib only; PNG + PDF; `--no-figures` skips the figures, not the CSV/JSON.
- Old `summary.json` / `history_binned.csv` without the new columns: family
  figure skips that case with a note (as `ray-family` does).

## Left to the builder (my calls, user-approved)

- Running mean counted from each load's settling time (the window of the
  summary's steady mean, so the two agree exactly; amended from `average_start`
  while planning); per-case figure in seconds with
  t/t_transit on a top axis if the transit is known; family figure in
  t/t_transit (t_transit = plate stand-off / exit speed).
- Tests on toy histories with a known settling time; real-data check by
  rerunning `runCompare.sh` on the v2 pilot.
