"""Plate loads vs time: has each load reached its steady state, and when?

From the per-step ``history.dat`` of a diagnostic run (see
:func:`plumetools.plateugf.diagnostics.loads_history`):

* :func:`running_mean` -- the Δt-weighted mean of the steps after ``t0`` (the
  load's settling time), as it accumulates; its final value is the summary's
  steady mean exactly (same steps, same weights as ``diagstats.batch_means``);
* :func:`converged_t` -- the earliest time after which the running mean stays
  within ``k`` standard errors of the steady mean;
* :func:`load_family` -- the binned histories of every Kn case, for the
  ``loads-time-family`` figure.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


def running_mean(t, dt, y, t0: float, at) -> np.ndarray:
    """Δt-weighted mean of the steps with ``t0 < t <= a``, for each ``a`` in ``at``;
    NaN where no such step exists."""
    t, dt, y = (np.asarray(v, float) for v in (t, dt, y))
    at = np.atleast_1d(np.asarray(at, float))
    keep = t > t0
    t, dt, y = t[keep], dt[keep], y[keep]
    w = np.concatenate([[0.0], np.cumsum(dt)])
    wy = np.concatenate([[0.0], np.cumsum(dt * y)])
    i = np.searchsorted(t, at * (1.0 + 1e-12), side="right")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = wy[i] / w[i]
    out[(i == 0) | (at <= t0)] = np.nan
    return out


def converged_t(t_end, running, mean: float, sem: float, k: float = 2.0) -> float:
    """Earliest ``t_end[i]`` with every finite ``running[j]``, j >= i, within
    ``k * sem`` of ``mean``; NaN if ``mean``/``sem`` are not finite or nothing is."""
    if not (math.isfinite(mean) and math.isfinite(sem)):
        return math.nan
    t_end, running = np.asarray(t_end, float), np.asarray(running, float)
    finite = np.isfinite(running)
    if not finite.any():
        return math.nan
    outside = finite & (np.abs(running - mean) > k * sem * (1.0 + 1e-12) + 1e-300)
    first = int(np.flatnonzero(finite)[0])
    if outside.any():
        first = max(first, int(np.flatnonzero(outside)[-1]) + 1)
    return float(t_end[first]) if first < len(t_end) else math.nan


def load_family(results_dir: Path) -> dict[str, dict]:
    """Every ``Kn*`` directory of ``results_dir`` with ``summary.json``, a
    ``history_binned.csv`` that has ``running_mean`` and a known transit time,
    ordered by Kn; the others are skipped with a printed note."""
    from plumetools.plateugf.spherefamily import kn_value
    cases = {}
    for d in sorted(Path(results_dir).iterdir()):
        if not d.is_dir() or not re.fullmatch(r"Kn[0-9]+(?:p[0-9]+)?", d.name):
            continue
        summ, binned = d / "summary.json", d / "history_binned.csv"
        if not (summ.is_file() and binned.is_file()):
            print(f"    {d.name}: no summary.json / history_binned.csv: not in loads-time-family")
            continue
        b = pd.read_csv(binned)
        s = json.loads(summ.read_text(encoding="utf-8"))
        transit = (s.get("window") or {}).get("t_transit")
        if "running_mean" not in b:
            print(f"    {d.name}: history_binned.csv has no running_mean (compared before loads-vs-time):"
                  f" not in loads-time-family")
            continue
        if transit is None or not math.isfinite(float(transit)) or float(transit) <= 0:
            print(f"    {d.name}: transit time unknown: not in loads-time-family")
            continue
        cases[d.name] = {"kn": kn_value(d.name), "binned": b, "summary": s}
    return dict(sorted(cases.items(), key=lambda kv: kv[1]["kn"]))
