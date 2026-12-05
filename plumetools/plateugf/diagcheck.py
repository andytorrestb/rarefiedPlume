r"""Checks on a solver test's plateDiagnostics output (``runSolverTest.sh``).

    python -m plumetools.plateugf diag-check <case> --test history|identity|wall-identity-raw|blocks|restart

Each check is ``(name, ok, message)``; the command prints one line per check and
exits 1 if any failed.

* ``history``: t strictly increasing, dt > 0, step continuous (+1 per row).
* ``identity`` (acceptance A1): over the sampling window (average_start_s, final
  write], the Δt-weighted mean of the history's ``Q``, ``Fx``, ``FxHalfY`` and
  ``MHalfY`` equals the same quantity from the run's averaged plate fields
  (``fD_Ar``, ``surfaceHeatTransfer_Ar``: the same wall events), to 1e-6.
* ``wall-identity-raw``: per row, ``Q dt == Ein - Eout`` (the solver's own heat
  bookkeeping against the new incident/reflected tallies), to 1e-9 of max(Ein, Eout).
* ``blocks``: the block sums equal the row sums (incident mass, injected mass).
* ``restart``: ``history`` and ``blocks`` across several segments.

All quantities are for the modelled quarter, as the solver writes them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plumetools.plateugf import diagio

IDENTITY_RTOL = 1.0e-6
ROW_RTOL = 1.0e-9
BLOCK_RTOL = 1.0e-9
TESTS = ("history", "identity", "wall-identity-raw", "blocks", "restart", "wallhits-field")

Result = tuple[str, bool, str]


def _rel(a: float, b: float) -> float:
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0.0 else abs(a - b) / scale


def history_checks(h: pd.DataFrame) -> list[Result]:
    t, dt, step = (h[c].to_numpy(float) for c in ("t", "dt", "step"))
    out = []
    bad_t = np.flatnonzero(np.diff(t) <= 0.0)
    out.append(("t_increasing", bad_t.size == 0,
                f"{bad_t.size} non-increasing t" + (f", first at t = {t[bad_t[0]]:.10g}" if bad_t.size else "")))
    out.append(("dt_positive", bool(np.all(dt > 0.0)), f"min dt = {dt.min():.3g}"))
    jumps = np.flatnonzero(np.diff(step) != 1)
    out.append(("step_continuous", jumps.size == 0,
                f"{jumps.size} step jumps" + (f", first after step {int(step[jumps[0]])}" if jumps.size else "")))
    return out


def window_mean(h: pd.DataFrame, column: str, t_start: float, t_end: float) -> float:
    """Δt-weighted mean of ``column`` over rows with t_start < t <= t_end."""
    t_start, t_end = diagio.snap_time(h, t_start), diagio.snap_time(h, t_end)
    lo, hi = t_start * (1 + diagio.TIME_RTOL), t_end * (1 + diagio.TIME_RTOL)
    w = h[(h["t"] > lo) & (h["t"] <= hi)]
    if w.empty:
        return float("nan")
    return float((w[column] * w["dt"]).sum() / w["dt"].sum())


def identity(h: pd.DataFrame, *, t_start: float, t_end: float, field: dict) -> list[Result]:
    out = []
    for column, expected in field.items():
        got = window_mean(h, column, t_start, t_end)
        rel = _rel(got, expected)
        out.append((f"identity_{column}", bool(rel <= IDENTITY_RTOL),
                    f"history {got:.10g} vs field {expected:.10g} (rel {rel:.2e})"))
    return out


def row_energy_identity(h: pd.DataFrame) -> list[Result]:
    q_dt = (h["Q"] * h["dt"]).to_numpy(float)
    net = (h["Ein"] - h["Eout"]).to_numpy(float)
    # The scale is the operands, not the net: Ein ~ Eout on an accommodating wall,
    # so the net cancels and relative to it any rounding would be amplified.
    scale = np.maximum.reduce([np.abs(q_dt), np.abs(h["Ein"].to_numpy(float)),
                               np.abs(h["Eout"].to_numpy(float))])
    rel = np.divide(np.abs(q_dt - net), scale, out=np.zeros_like(scale), where=scale > 0)
    worst = int(np.argmax(rel)) if rel.size else 0
    return [("row_energy_identity", bool(rel.size == 0 or rel.max() <= ROW_RTOL),
             f"max |Q dt - (Ein - Eout)| / max(Ein, Eout) = {rel.max() if rel.size else 0:.2e}"
             + (f" at t = {h['t'].iloc[worst]:.10g}" if rel.size else ""))]


def block_checks(h: pd.DataFrame, blocks: pd.DataFrame) -> list[Result]:
    """Every row's step lies in a block (blocks cover the history), so block sums
    of a per-step total equal the row sum over the blocks' time span."""
    out = []
    t0, t1 = float(blocks["tStart"].min()), float(blocks["tEnd"].max())
    rows = h[(h["t"] > t0 * (1 + diagio.TIME_RTOL)) & (h["t"] <= t1 * (1 + diagio.TIME_RTOL))]
    for tally, column in (("mInj", "mInj"), ("wallYmInc", "mInc")):
        b = float(blocks.loc[blocks["tally"] == tally, "value"].sum())
        r = float(rows[column].sum())
        rel = _rel(b, r)
        out.append((f"blocks_{tally}", bool(rel <= BLOCK_RTOL), f"blocks {b:.10g} vs rows {r:.10g} (rel {rel:.2e})"))
    return out


def _field(case_dir: Path) -> tuple[dict, str]:
    from plumetools.plateugf import family, post
    loads = post.read_plate(case_dir)
    forces = loads.force_density * loads.areas[:, None]
    half = family.half_plate(loads.centres, forces, "y")
    return {"Q": float((loads.heat_flux * loads.areas).sum()),
            "Fx": float(forces[:, 0].sum()),
            "FxHalfY": 0.5 * half["F_half_N"],          # the half plate is two quarters
            "MHalfY": 0.5 * half["M_half_Nm"]}, loads.time


def _times(directory: Path) -> list[str]:
    out = []
    for entry in Path(directory).iterdir():
        try:
            float(entry.name)
        except ValueError:
            continue
        if entry.is_dir():
            out.append(entry.name)
    return sorted(out, key=float)


def wallhits_field_checks(case_dir: Path, *, plate: bool) -> list[Result]:
    """The per-parcel plate-hit counter is written by every rank at the latest time;
    some parcel has hit the plate (plate case) or none has (free twin)."""
    case_dir = Path(case_dir)
    ranks = sorted(case_dir.glob("processor[0-9]*"), key=lambda p: int(p.name[9:]))
    if not ranks:
        ranks = [case_dir]
    times = _times(ranks[0])
    if not times:
        return [("wallhits_present", False, f"no time directory in {ranks[0]}")]
    time = times[-1]
    files = [next(iter((r / time / "lagrangian").glob("*/wallHits")), None) for r in ranks]
    missing = [r.name for r, f in zip(ranks, files) if f is None]
    out = [("wallhits_present", not missing,
            f"t = {time}: {len(ranks) - len(missing)}/{len(ranks)} rank(s) wrote wallHits"
            + (f"; missing on {', '.join(missing[:5])}" if missing else ""))]
    values = np.concatenate([diagio.read_label_field(f) for f in files if f is not None] or [np.zeros(0)])
    top = int(values.max()) if values.size else 0
    hit = int((values > 0).sum())
    ok = (top >= 1) if plate else (top == 0 and values.size > 0)
    out.append(("wallhits_values", bool(ok),
                f"{hit} of {values.size} parcels have hit the wall, max {top} "
                f"({'plate case: expect some' if plate else 'free twin: expect none'})"))
    return out


def check(case_dir: Path, test: str) -> list[Result]:
    case_dir = Path(case_dir)
    if test not in TESTS:
        raise ValueError(f"unknown test {test!r}; one of {TESTS}")
    h = diagio.read_history(case_dir)
    if test == "wallhits-field":
        return wallhits_field_checks(case_dir, plate=bool(h["mInc"].sum() > 0))
    if test == "history":
        return history_checks(h)
    if test == "wall-identity-raw":
        return row_energy_identity(h)
    if test == "identity":
        from plumetools.plateugf.workflow import run_window
        average_start, _ = run_window(case_dir)
        field, time = _field(case_dir)
        return identity(h, t_start=average_start, t_end=float(time), field=field)
    _, blocks = diagio.read_blocks(case_dir)
    if test == "blocks":
        return block_checks(h, blocks)
    return history_checks(h) + block_checks(h, blocks) + [
        ("segments", len(diagio.segments(case_dir)) >= 2,
         f"{len(diagio.segments(case_dir))} segment(s)")]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="diag-check", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--test", required=True, choices=TESTS)
    args = parser.parse_args(argv)
    results = check(args.case_dir, args.test)
    for name, ok, message in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<24} {message}")
    return 0 if all(ok for _, ok, _ in results) else 1
