r"""Auto-stop of a plate-diagnostics run: end each leg once the loads say so.

Spec: docs/superpowers/specs/2026-12-06-run-autostop-design.md

The decision is made on the per-step history of the diagnostics build
(``postProcessing/plateDiagnostics/*/history.dat``, :func:`diagio.read_history`)
for a set of monitored series (:func:`monitored`):

* a plate case: the four plate loads of :data:`diagnostics.LOADS` (full plate,
  ``MHalfY`` as the half plate);
* a free twin (``plate: null``): the particle count ``nParcels`` and the
  backflow rate ``mBackflow / dt``.

**Startup** (:func:`startup_verdict`): stop once every series has settled
(MSER-5, :func:`diagstats.steady`, without ``no_settle``), has been settled for
``settled_window_plate_transits``, and the two halves of its settled window
agree (|m1 - m2| <= 3 sqrt(2) sem1, sem1 from the first half); never before
``min_startup_plate_transits``.

**Sampling** (:func:`sampling_verdict`): stop once every series' mean since the
averaging start ``t_s`` has 2 SEM <= ``precision`` x max(|mean|, floor) over 20
batch means; never before ``min_sampling_plate_transits`` after ``t_s``. The
floor is 0 for the plate loads, 1e-3 x the mean injection rate for the
twin's backflow (zero in a near-collisionless plume).

Times are in plate transits (stand-off / exit speed, :func:`plate_transit_s`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import yaml

from plumetools.plateugf import diagio, diagstats

#: Rows a series needs before any verdict (fresh starts, the first minutes of a leg).
MIN_ROWS = 100
HALVES_BATCHES = 10
SAMPLING_BATCHES = 20
HALVES_K = 3.0
BACKFLOW_FLOOR = 1e-3


@dataclass(frozen=True)
class Config:
    enabled: bool = True
    precision: float = 0.005
    min_startup_plate_transits: float = 2.0
    settled_window_plate_transits: float = 1.0
    min_sampling_plate_transits: float = 3.0
    check_minutes: float = 10.0
    consecutive: int = 2


class Series(NamedTuple):
    t: np.ndarray
    dt: np.ndarray
    y: np.ndarray
    floor: float = 0.0


@dataclass
class Verdict:
    ok: bool
    reason: str
    numbers: dict


def _case_yaml(case_dir: Path) -> dict:
    return yaml.safe_load((Path(case_dir) / "case.yaml").read_text(encoding="utf-8")) or {}


def load_config(case_dir: Path) -> Config:
    """``case.yaml``'s ``autostop`` over the defaults; a ``NO_AUTOSTOP`` file
    in the case turns it off."""
    raw = _case_yaml(case_dir).get("autostop") or {}
    known = {f.name: f.type for f in fields(Config)}
    values = {}
    for key, value in raw.items():
        if key not in known:
            continue
        field_type = {"bool": bool, "float": float, "int": int}[str(known[key])]
        values[key] = field_type(value)
    cfg = Config(**values)
    if (Path(case_dir) / "NO_AUTOSTOP").exists():
        cfg = Config(**{**cfg.__dict__, "enabled": False})
    return cfg


def plate_transit_s(case_dir: Path) -> float:
    """Plate stand-off / exit speed; a twin uses its plate case's stand-off."""
    from plumetools.plateugf.diagnostics import _exit
    cfg = _case_yaml(case_dir)
    plate = cfg.get("plate") or {}
    if plate:
        standoff = float(plate["standoff_m"])
    else:
        standoff = float(cfg["meta"]["standoff_over_D"]) * float(cfg["nozzle"]["exit_diameter_m"])
    return standoff / float(_exit(case_dir)["speed"])


def monitored(history: pd.DataFrame, case_dir: Path) -> dict[str, Series]:
    """The series the verdicts watch, by name (see the module docstring)."""
    t, dt = history["t"].to_numpy(float), history["dt"].to_numpy(float)
    if _case_yaml(case_dir).get("plate"):
        from plumetools.plateugf.diagnostics import LOADS
        mult = diagio.symmetry_multiplicity(case_dir)
        return {name: Series(t, dt, (mult if kind == "mult" else 2.0) * history[name].to_numpy(float))
                for name, kind in LOADS.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        injection = float(np.nanmean(history["mInj"].to_numpy(float) / dt)) if len(dt) else 0.0
        backflow = history["mBackflow"].to_numpy(float) / dt
    return {"nParcels": Series(t, dt, history["nParcels"].to_numpy(float)),
            "backflow": Series(t, dt, backflow, BACKFLOW_FLOOR * abs(injection))}


def _upto(s: Series, now: float, after: float | None = None) -> Series:
    keep = s.t <= now * (1.0 + 1e-12)
    if after is not None:
        keep &= s.t > after
    return Series(s.t[keep], s.dt[keep], s.y[keep], s.floor)


def _join(problems: list[str]) -> str:
    return "; ".join(problems)


def startup_verdict(series: dict[str, Series], now: float, t_plate: float, cfg: Config) -> Verdict:
    """Has every series settled by ``now``? (see the module docstring)"""
    problems, numbers = [], {}
    if now < cfg.min_startup_plate_transits * t_plate:
        problems.append(f"min_startup: t = {now:.6g} s < {cfg.min_startup_plate_transits:g} plate transits")
    for name, full in series.items():
        s = _upto(full, now)
        if s.t.size < MIN_ROWS:
            problems.append(f"{name}: {s.t.size} rows")
            numbers[name] = {"rows": int(s.t.size)}
            continue
        st = diagstats.steady(s.t, s.dt, s.y)
        settle = float(st["settle_t"])
        entry = {"settle_t": settle, "mean": st["mean"], "sem": st["sem"], "flags": st["flags"]}
        if "no_settle" in st["flags"]:
            problems.append(f"{name}: no_settle")
        window = now - settle
        if window < cfg.settled_window_plate_transits * t_plate:
            problems.append(f"{name}: settled for {window / t_plate:.2f} < "
                            f"{cfg.settled_window_plate_transits:g} plate transits")
        mid = 0.5 * (settle + now)
        a, b = _upto(s, mid, after=settle), _upto(s, now, after=mid)
        if a.t.size and b.t.size:
            h1 = diagstats.batch_means(a.t, a.dt, a.y, settle, HALVES_BATCHES)
            h2 = diagstats.batch_means(b.t, b.dt, b.y, mid, HALVES_BATCHES)
            # Both halves' error from the first half's: a late change inflates the
            # second half's own batch SEM and would hide itself.
            diff, sigma = abs(h1["mean"] - h2["mean"]), math.sqrt(2.0) * h1["sem"]
            entry.update(halves_diff=diff, halves_sigma=sigma)
            if not (math.isfinite(diff) and math.isfinite(sigma)):
                problems.append(f"{name}: halves (too few batches)")
            elif diff > HALVES_K * sigma:
                problems.append(f"{name}: halves differ by {diff:.3g} > {HALVES_K:g} x {sigma:.3g}")
        else:
            problems.append(f"{name}: halves (empty)")
        numbers[name] = entry
    return Verdict(not problems, _join(problems) or "every series settled", numbers)


def sampling_verdict(series: dict[str, Series], t_s: float, now: float, t_plate: float,
                     cfg: Config) -> Verdict:
    """Is every series' mean since ``t_s`` precise enough at ``now``?"""
    problems, numbers = [], {}
    if now - t_s < cfg.min_sampling_plate_transits * t_plate:
        problems.append(f"min_sampling: {(now - t_s) / t_plate:.2f} < "
                        f"{cfg.min_sampling_plate_transits:g} plate transits since t_s")
    for name, full in series.items():
        s = _upto(full, now, after=t_s)
        if s.t.size < MIN_ROWS:
            problems.append(f"{name}: {s.t.size} rows since t_s")
            numbers[name] = {"rows": int(s.t.size)}
            continue
        b = diagstats.batch_means(s.t, s.dt, s.y, t_s, SAMPLING_BATCHES)
        scale = max(abs(b["mean"]), s.floor)
        two_sem = 2.0 * b["sem"]
        if not math.isfinite(two_sem):
            rel = math.inf
        elif two_sem == 0.0:
            rel = 0.0
        else:
            rel = two_sem / scale if scale > 0 else math.inf
        numbers[name] = {"mean": b["mean"], "sem": b["sem"], "rel2sem": rel, "n": b["n"]}
        if b["n"] < SAMPLING_BATCHES:
            problems.append(f"{name}: {b['n']} full batches < {SAMPLING_BATCHES}")
        elif rel > cfg.precision:
            problems.append(f"{name}: 2 SEM / mean = {rel:.3g} > {cfg.precision:g}")
    return Verdict(not problems, _join(problems) or "every series precise", numbers)
