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

import json
import math
import os
import re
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


# --------------------------------------------------------------------------- #
# replay on a recorded history
# --------------------------------------------------------------------------- #

def replay_series(series: dict[str, Series], t_plate: float, cfg: Config, every_steps: int,
                  caps: tuple[float, float] | None = None) -> dict:
    """Where the auto-stop would have stopped this history, checking every
    ``every_steps`` steps with the consecutive-pass rule; the sampled mean over
    (startup stop, sampling stop] against the full run's steady mean.
    ``caps``: the run's (average_start_s, end_time_s): startup ends at the
    first at the latest, and sampling lasts at most their difference, as in a
    real run (``startup_by`` / ``sampling_by``: ``verdict`` or ``cap``)."""
    first = next(iter(series.values()))
    t_all = first.t
    t_start = t_stop = None
    start_by = stop_by = None
    passes = 0
    for i in range(every_steps, t_all.size + 1, every_steps):
        now = float(t_all[i - 1])
        if t_start is None and caps and now >= caps[0]:
            t_start, start_by, passes = caps[0], "cap", 0
        if t_start is not None and caps and now >= t_start + (caps[1] - caps[0]):
            t_stop, stop_by = t_start + (caps[1] - caps[0]), "cap"
            break
        if t_start is None:
            v = startup_verdict(series, now, t_plate, cfg)
        else:
            v = sampling_verdict(series, t_start, now, t_plate, cfg)
        passes = passes + 1 if v.ok else 0
        if passes >= cfg.consecutive:
            passes = 0
            if t_start is None:
                t_start, start_by = now, "verdict"
            else:
                t_stop, stop_by = now, "verdict"
                break
    full_settle, mean_vs_full = {}, {}
    for name, s in series.items():
        st = diagstats.steady(s.t, s.dt, s.y)
        full_settle[name] = float(st["settle_t"])
        if t_start is not None and t_stop is not None:
            w = _upto(s, t_stop, after=t_start)
            sampled = float((w.dt * w.y).sum() / w.dt.sum())
            mean_vs_full[name] = (sampled - st["mean"]) / max(abs(st["mean"]), s.floor, 1e-300)
    t_end = float(t_all[-1]) if t_all.size else 0.0
    return {"t_startup_stop": t_start, "t_sampling_stop": t_stop, "t_end": t_end,
            "startup_by": start_by, "sampling_by": stop_by,
            "t_plate": t_plate, "full_settle_t": full_settle, "mean_vs_full": mean_vs_full,
            "plate_transits_saved": (t_end - t_stop) / t_plate if t_stop is not None else 0.0}


def wall_seconds(case_dir: Path) -> float:
    """The solver's wall clock over every segment of ``log.uniGasFoam`` (its
    ClockTime restarts with each solver run)."""
    total, last = 0.0, 0.0
    for match in re.finditer(r"ClockTime = ([0-9.eE+-]+) s",
                             (Path(case_dir) / "log.uniGasFoam").read_text(errors="replace")):
        value = float(match.group(1))
        if value < last:
            total += last
        last = value
    return total + last


def replay(case_dir: Path, every_steps: int | None = None, minutes: float | None = None) -> dict:
    """:func:`replay_series` on a case's recorded history; ``every_steps``
    defaults to the steps of ``minutes`` (default ``check_minutes``) of the
    recorded run's wall clock."""
    case_dir = Path(case_dir)
    cfg = load_config(case_dir)
    history = diagio.read_history(case_dir)
    if every_steps is None:
        per_s = len(history) / max(wall_seconds(case_dir), 1e-9)
        every_steps = max(1, int(per_s * 60.0 * (minutes or cfg.check_minutes)))
    from plumetools.plateugf.workflow import run_window
    try:
        caps = run_window(case_dir)
    except Exception:                            # no controlDicts here: uncapped
        caps = None
    result = replay_series(monitored(history, case_dir), plate_transit_s(case_dir), cfg,
                           every_steps, caps=caps)
    result.update(case=case_dir.name, every_steps=every_steps)
    return result


# --------------------------------------------------------------------------- #
# the case: check (the watcher's question) and apply (Allrun, after the solver)
# --------------------------------------------------------------------------- #

STATE = ".autostop-state.json"
LOG = "autostop.log"
LEGS = ("startup", "sampling")


class AutostopError(RuntimeError):
    """The case cannot be decided on or rewritten as it is."""


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return str(value)


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".autostop")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def check_case(case_dir: Path, leg: str, now: float | None = None) -> Verdict:
    """The verdict of ``leg`` at ``now`` (default: the newest history row),
    counting consecutive passes in ``.autostop-state.json``; ``ok`` only once
    they reach ``consecutive``, and then ``.autostop-<leg>`` records the stop."""
    from plumetools.plateugf.workflow import run_window
    if leg not in LEGS:
        raise AutostopError(f"leg must be one of {LEGS}, got {leg!r}")
    case_dir = Path(case_dir)
    cfg = load_config(case_dir)
    if not cfg.enabled:
        return Verdict(False, "auto-stop disabled", {})
    try:
        history = diagio.read_history(case_dir)
    except Exception as exc:                       # no postProcessing yet, a header being written
        raise AutostopError(f"no usable history: {exc}") from exc
    if not len(history):
        raise AutostopError("the history has no rows yet")
    series = monitored(history, case_dir)
    t_plate = plate_transit_s(case_dir)
    now = float(history["t"].iloc[-1]) if now is None else float(now)
    if leg == "startup":
        verdict = startup_verdict(series, now, t_plate, cfg)
    else:
        verdict = sampling_verdict(series, run_window(case_dir)[0], now, t_plate, cfg)
    state_path = case_dir / STATE
    try:
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
    except ValueError:
        state = {}
    same_run = state.get("leg") == leg and now >= float(state.get("t", 0.0)) * (1.0 - 1e-9)
    passes = int(state.get("passes", 0)) if same_run else 0    # rows went back: resumed or cleaned
    passes = passes + 1 if verdict.ok else 0
    _write_atomic(state_path, json.dumps({"leg": leg, "passes": passes, "t": now}))
    if verdict.ok and passes < cfg.consecutive:
        return Verdict(False, f"pass {passes} of {cfg.consecutive}: {verdict.reason}", verdict.numbers)
    if verdict.ok:
        avg, end = run_window(case_dir)
        _write_atomic(case_dir / f".autostop-{leg}", json.dumps(
            {"leg": leg, "t": now, "t_plate": t_plate, "average_start": avg, "end": end,
             "reason": verdict.reason,
             "numbers": _clean(verdict.numbers)}, default=_json_default))
    return verdict


_END_TIME = re.compile(r"^(\s*endTime\s+)([^;]+)(;)", re.M)
_RESET_UNTIL = re.compile(r"(resetAtOutputUntilTime\s+)([^;]+)(;)")


def _set_first(path: Path, pattern: re.Pattern, value: float) -> None:
    text = path.read_text(encoding="utf-8")
    new, n = pattern.subn(lambda m: f"{m.group(1)}{value:.12g}{m.group(3)}", text, count=1)
    if n != 1:
        raise AutostopError(f"{path}: no {pattern.pattern!r} to rewrite")
    _write_atomic(path, new)


def _log(case_dir: Path, **items) -> str:
    from datetime import datetime, timezone
    line = " ".join([datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")]
                    + [f"{k}={v}" for k, v in items.items()])
    with open(Path(case_dir) / LOG, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return line


def read_log(case_dir: Path) -> list[dict]:
    """The decisions in ``autostop.log``, oldest first: ``time`` (UTC stamp) plus
    each ``key=value``, numbers as floats; ``[]`` when there is no log."""
    path = Path(case_dir) / LOG
    if not path.exists():
        return []
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if not parts:
            continue
        entry: dict = {"time": parts[0]}
        for item in parts[1:]:
            key, sep, value = item.partition("=")
            if not sep:
                continue
            try:
                entry[key] = float(value)
            except ValueError:
                entry[key] = value
        out.append(entry)
    return out


def apply_case(case_dir: Path) -> str | None:
    """After the solver: carry out a recorded stop (``.autostop-<leg>``) on the
    leg controlDicts and the averaging start, at the newest complete time; the
    marker is then renamed ``.applied``. ``None`` when there is nothing to do."""
    from plumetools.foamio.checkpoints import scan
    from plumetools.plateugf.workflow import run_window
    case_dir = Path(case_dir)
    system = case_dir / "system"
    for leg in LEGS:
        marker = case_dir / f".autostop-{leg}"
        if not marker.exists():
            continue
        try:
            decision = json.loads(marker.read_text())
        except ValueError:
            decision = {}
        latest = scan(case_dir).latest
        t = float(latest[0]) if latest else 0.0
        avg, end = run_window(case_dir)
        # the window as it was at the decision: a retry after a part-done rewrite
        # recomputes from it (all three rewrites set values, so they repeat safely)
        avg = float(decision.get("average_start", avg))
        end = float(decision.get("end", end))
        reason = str(decision.get("reason", "")).replace(" ", "_")[:200]
        t_decided = float(decision.get("t", 0.0))
        if 0.0 < t < t_decided * (1.0 - 1e-6):
            # the stop write did not complete: the loads were shown settled (or
            # precise) at t_decided, not at t; leave the window, let the leg run on
            line = _log(case_dir, leg=leg, t=f"{t:.12g}", decided=f"{t_decided:.12g}",
                        action="stop_write_incomplete", reason=reason)
            os.replace(marker, marker.with_name(marker.name + ".stale"))
            (case_dir / STATE).unlink(missing_ok=True)
            return line
        if leg == "startup":
            if t <= 0.0:
                raise AutostopError(f"startup stop requested but the newest complete time is {t:g}")
            if t >= avg * (1.0 - 1e-9):
                line = _log(case_dir, leg=leg, t=f"{t:.12g}", action="none_reached_cap", reason=reason)
            else:
                new_end = t + (end - avg)
                # controlDict.startup last: it is what run_window reads as the averaging start
                _set_first(system / "fieldPropertiesDict", _RESET_UNTIL, t)
                _set_first(system / "controlDict.sampling", _END_TIME, new_end)
                _set_first(system / "controlDict.startup", _END_TIME, t)
                line = _log(case_dir, leg=leg, t=f"{t:.12g}", old_average_start=f"{avg:.12g}",
                            new_end=f"{new_end:.12g}", old_end=f"{end:.12g}", reason=reason)
        else:
            if t <= avg * (1.0 + 1e-9):
                raise AutostopError(f"sampling stop requested but the newest complete time {t:g} "
                                    f"is not after the averaging start {avg:g}")
            if t >= end * (1.0 - 1e-9):
                line = _log(case_dir, leg=leg, t=f"{t:.12g}", action="none_reached_cap", reason=reason)
            else:
                _set_first(system / "controlDict.sampling", _END_TIME, t)
                line = _log(case_dir, leg=leg, t=f"{t:.12g}", old_end=f"{end:.12g}", reason=reason)
        os.replace(marker, marker.with_name(marker.name + ".applied"))
        (case_dir / STATE).unlink(missing_ok=True)
        return line
    return None


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="python -m plumetools.plateugf autostop",
                                     description="Auto-stop of a plate-diagnostics run.")
    steps = parser.add_subparsers(dest="step", required=True)
    check = steps.add_parser("check", help="exit 0: stop the leg now; 1: carry on; 2: cannot decide")
    check.add_argument("case_dir", type=Path)
    check.add_argument("--leg", choices=LEGS, required=True)
    apply = steps.add_parser("apply", help="carry out a recorded stop (exit 2: refused)")
    apply.add_argument("case_dir", type=Path)
    conf = steps.add_parser("config", help="AUTOSTOP_ENABLED=0|1 AUTOSTOP_EVERY_S=<s>, for Allrun to eval")
    conf.add_argument("case_dir", type=Path)
    status = steps.add_parser("status", help="print autostop.log")
    status.add_argument("case_dir", type=Path)
    rep = steps.add_parser("replay", help="where the auto-stop would have stopped a recorded run")
    rep.add_argument("case_dir", type=Path, nargs="+")
    rep.add_argument("--every-steps", type=int)
    rep.add_argument("--minutes", type=float)
    args = parser.parse_args(argv)
    if args.step == "check":
        try:
            verdict = check_case(args.case_dir, args.leg)
        except AutostopError as exc:
            print(f"autostop: cannot decide: {exc}")
            return 2
        print(f"autostop {args.leg}: {'STOP' if verdict.ok else 'continue'}: {verdict.reason}")
        return 0 if verdict.ok else 1
    if args.step == "apply":
        try:
            line = apply_case(args.case_dir)
        except AutostopError as exc:
            print(f"autostop: refused: {exc}")
            return 2
        print(f"autostop: {line}" if line else "autostop: nothing to apply")
        return 0
    if args.step == "config":
        cfg = load_config(args.case_dir)
        print(f"AUTOSTOP_ENABLED={int(cfg.enabled)} AUTOSTOP_EVERY_S={cfg.check_minutes * 60.0:g}")
        return 0
    if args.step == "status":
        log = Path(args.case_dir) / LOG
        print(log.read_text() if log.exists() else "autostop: no decisions yet", end="")
        return 0
    for case in args.case_dir:
        print(json.dumps(_clean(replay(case, args.every_steps, args.minutes)), default=_json_default))
    return 0
