"""Auto-stop of plate-diagnostics runs (plumetools.plateugf.autostop).

Spec: docs/superpowers/specs/2026-12-06-run-autostop-design.md
Plan: docs/superpowers/plans/2026-12-06-run-autostop.md

Synthetic series: one solver step per microsecond and a plate transit of 1 ms,
so a plate transit is 1000 steps.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
import yaml

from plumetools.plateugf import autostop

DT = 1e-6
T_PLATE = 1e-3
DEFAULTS = autostop.Config(enabled=True, precision=0.005, min_startup_plate_transits=2.0,
                           settled_window_plate_transits=1.0, min_sampling_plate_transits=3.0,
                           check_minutes=10.0, consecutive=2)


def _series(y, floor=0.0, t0=0.0):
    y = np.asarray(y, float)
    t = t0 + DT * np.arange(1, y.size + 1)
    return autostop.Series(t, np.full(y.size, DT), y, floor)


def _noise(n, sigma, seed=0):
    return np.random.default_rng(seed).normal(0.0, sigma, n)


def _transits(x):
    return int(round(x * T_PLATE / DT))


# ---- startup -------------------------------------------------------------------
def test_step_then_noise_settles_after_minimum():
    n = _transits(4)
    t = DT * np.arange(1, n + 1)
    s = {"Fx": _series(1.0 + np.exp(-t / 2e-4) + _noise(n, 0.01))}
    v = autostop.startup_verdict(s, now=float(t[-1]), t_plate=T_PLATE, cfg=DEFAULTS)
    assert v.ok, v.reason
    assert v.numbers["Fx"]["settle_t"] < 2e-3


def test_never_before_min_startup():
    n = _transits(1.5)
    t = DT * np.arange(1, n + 1)
    s = {"Fx": _series(1.0 + np.exp(-t / 2e-4) + _noise(n, 0.01))}
    v = autostop.startup_verdict(s, now=float(t[-1]), t_plate=T_PLATE, cfg=DEFAULTS)
    assert not v.ok and "min_startup" in v.reason


def test_linear_drift_never_settles():
    n = _transits(6)
    t = DT * np.arange(1, n + 1)
    s = {"Fx": _series(1.0 + 50.0 * t + _noise(n, 0.01))}
    v = autostop.startup_verdict(s, now=float(t[-1]), t_plate=T_PLATE, cfg=DEFAULTS)
    assert not v.ok


def test_halves_disagree_blocks_stop():
    n = _transits(4.5)
    y = 1.0 + _noise(n, 0.01)
    y[-_transits(0.5):] += 0.02
    s = {"Fx": _series(y)}
    v = autostop.startup_verdict(s, now=DT * n, t_plate=T_PLATE, cfg=DEFAULTS)
    assert not v.ok and "halves" in v.reason


def test_every_series_must_settle():
    n = _transits(4)
    t = DT * np.arange(1, n + 1)
    s = {"Fx": _series(1.0 + _noise(n, 0.01)), "Q": _series(1.0 + 50.0 * t + _noise(n, 0.01, seed=1))}
    v = autostop.startup_verdict(s, now=float(t[-1]), t_plate=T_PLATE, cfg=DEFAULTS)
    assert not v.ok and "Q" in v.reason


def test_short_history_continues():
    s = {"Fx": _series(1.0 + _noise(30, 0.01))}
    assert not autostop.startup_verdict(s, now=30 * DT, t_plate=T_PLATE, cfg=DEFAULTS).ok
    assert not autostop.sampling_verdict(s, t_s=0.0, now=30 * DT, t_plate=T_PLATE, cfg=DEFAULTS).ok
    empty = {"Fx": _series([])}
    assert not autostop.startup_verdict(empty, now=0.0, t_plate=T_PLATE, cfg=DEFAULTS).ok
    assert not autostop.sampling_verdict(empty, t_s=0.0, now=0.0, t_plate=T_PLATE, cfg=DEFAULTS).ok


# ---- sampling ------------------------------------------------------------------
T_S = 5e-3


def test_sampling_precise_after_minimum():
    n = _transits(3.5)
    s = {"Fx": _series(1.0 + _noise(n, 0.05), t0=T_S)}
    v = autostop.sampling_verdict(s, t_s=T_S, now=T_S + n * DT, t_plate=T_PLATE, cfg=DEFAULTS)
    assert v.ok, v.reason
    assert v.numbers["Fx"]["rel2sem"] < 0.005


def test_sampling_never_before_min_sampling():
    n = _transits(2.9)
    s = {"Fx": _series(1.0 + _noise(n, 0.05), t0=T_S)}
    v = autostop.sampling_verdict(s, t_s=T_S, now=T_S + n * DT, t_plate=T_PLATE, cfg=DEFAULTS)
    assert not v.ok and "min_sampling" in v.reason


def test_sampling_imprecise_continues():
    n = _transits(3.5)
    s = {"Fx": _series(1.0 + _noise(n, 0.5), t0=T_S)}
    v = autostop.sampling_verdict(s, t_s=T_S, now=T_S + n * DT, t_plate=T_PLATE, cfg=DEFAULTS)
    assert not v.ok and v.numbers["Fx"]["rel2sem"] > 0.005


def test_sampling_ignores_rows_before_t_s():
    n = _transits(3.5)
    y = np.concatenate([np.full(_transits(2), 50.0), 1.0 + _noise(n, 0.05)])
    s = {"Fx": _series(y, t0=T_S - _transits(2) * DT)}
    v = autostop.sampling_verdict(s, t_s=T_S, now=T_S + n * DT, t_plate=T_PLATE, cfg=DEFAULTS)
    assert v.ok and v.numbers["Fx"]["mean"] == pytest.approx(1.0, abs=0.01)


def test_zero_mean_series_uses_floor():
    n = _transits(3.5)
    s = {"Fx": _series(1.0 + _noise(n, 0.05), t0=T_S),
         "backflow": _series(np.abs(_noise(n, 1e-9, seed=3)), floor=1e-3 * 1.0, t0=T_S)}
    v = autostop.sampling_verdict(s, t_s=T_S, now=T_S + n * DT, t_plate=T_PLATE, cfg=DEFAULTS)
    assert v.ok, v.reason


# ---- the case: series, transit, configuration ----------------------------------
def _history(n=200):
    rng = np.random.default_rng(5)
    cols = {c: rng.normal(1.0, 0.01, n) for c in ("Fx", "ShearAbsUp", "Q", "MHalfY", "nParcels")}
    cols.update(t=DT * np.arange(1, n + 1), dt=np.full(n, DT), mInj=np.full(n, 2e-9),
                mBackflow=np.zeros(n))
    return pd.DataFrame(cols)


def _case(tmp_path, plate: bool):
    cfg = {"domain": {"symmetry_planes": ["y", "z"]}, "nozzle": {"exit_diameter_m": 0.2},
           "meta": {"standoff_over_D": 25},
           "plate": {"standoff_m": 5.0, "size_y_m": 4.0, "size_z_m": 2.0} if plate else None}
    d = tmp_path / ("plate" if plate else "free")
    d.mkdir()
    (d / "case.yaml").write_text(yaml.safe_dump(cfg))
    return d


def test_monitored_plate_and_twin(tmp_path):
    plate = autostop.monitored(_history(), _case(tmp_path, plate=True))
    twin = autostop.monitored(_history(), _case(tmp_path, plate=False))
    assert set(plate) == {"Fx", "ShearAbsUp", "Q", "MHalfY"}
    assert set(twin) == {"nParcels", "backflow"}
    assert plate["Fx"].y.mean() == pytest.approx(4.0, rel=0.01)        # symmetry multiplicity 4
    assert plate["MHalfY"].y.mean() == pytest.approx(2.0, rel=0.01)    # half plate: 2
    assert twin["backflow"].floor == pytest.approx(1e-3 * 2e-9 / DT)   # 1e-3 x injection rate


def test_load_config_defaults_and_off_switch(tmp_path):
    case = _case(tmp_path, plate=True)
    cfg = autostop.load_config(case)
    assert cfg == DEFAULTS
    raw = yaml.safe_load((case / "case.yaml").read_text())
    raw["autostop"] = {"precision": 0.01, "min_sampling_plate_transits": 4.0}
    (case / "case.yaml").write_text(yaml.safe_dump(raw))
    cfg = autostop.load_config(case)
    assert cfg.precision == 0.01 and cfg.min_sampling_plate_transits == 4.0 and cfg.consecutive == 2
    (case / "NO_AUTOSTOP").touch()
    assert not autostop.load_config(case).enabled


# ---- replay (Task 5) -------------------------------------------------------------
def test_replay_on_synthetic_matches_verdicts():
    n = _transits(10)
    t = DT * np.arange(1, n + 1)
    s = {"Fx": _series(1.0 + np.exp(-t / 2e-4) + _noise(n, 0.05))}
    r = autostop.replay_series(s, t_plate=T_PLATE, cfg=DEFAULTS, every_steps=100)
    assert r["t_startup_stop"] >= r["full_settle_t"]["Fx"]
    assert r["t_startup_stop"] >= 2 * T_PLATE
    assert r["t_sampling_stop"] >= r["t_startup_stop"] + 3 * T_PLATE
    assert abs(r["mean_vs_full"]["Fx"]) <= 0.005
    assert r["plate_transits_saved"] == pytest.approx((t[-1] - r["t_sampling_stop"]) / T_PLATE)


def test_replay_needs_consecutive_passes():
    n = _transits(10)
    t = DT * np.arange(1, n + 1)
    s = {"Fx": _series(1.0 + np.exp(-t / 2e-4) + _noise(n, 0.05))}
    one = autostop.replay_series(s, T_PLATE, autostop.Config(**{**DEFAULTS.__dict__, "consecutive": 1}), 100)
    two = autostop.replay_series(s, T_PLATE, DEFAULTS, 100)
    assert two["t_startup_stop"] > one["t_startup_stop"]


def test_replay_reports_no_stop_on_drift():
    n = _transits(6)
    t = DT * np.arange(1, n + 1)
    s = {"Fx": _series(1.0 + 50.0 * t + _noise(n, 0.01))}
    r = autostop.replay_series(s, T_PLATE, DEFAULTS, 100)
    assert r["t_startup_stop"] is None and r["t_sampling_stop"] is None
    assert r["plate_transits_saved"] == 0.0


def test_wall_seconds_sums_solver_segments(tmp_path):
    (tmp_path / "log.uniGasFoam").write_text(
        "ClockTime = 1 s\nExecutionTime = 1 s  ClockTime = 100 s\n"
        "// ===== Allrun: leg sampling =====\nClockTime = 2 s\nExecutionTime = 3 s  ClockTime = 50 s\n")
    assert autostop.wall_seconds(tmp_path) == 150.0


# ---- check / apply on a case (Task 2) ---------------------------------------------
import json  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

from plumetools.plateugf import diagio, workflow  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DIAG_CASES = ROOT / "cases" / "plate-diagnostics" / "Cases"
FOOTER = "\n// " + "*" * 73 + " //\n"
STEP = 1e-5


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """Kn100_zD25 with its generated dictionaries (as ./Allmesh --dict-only)."""
    from plumetools.cai2012ugf.settings import load_settings
    from plumetools.nozzleplume import workflow as npworkflow
    from plumetools.plateugf import dictionaries
    d = tmp_path_factory.mktemp("gen") / "Kn100_zD25"
    d.mkdir()
    for name in ("case.yaml", "unigas.yaml"):
        shutil.copy(DIAG_CASES / "Kn100_zD25" / name, d / name)
    dictionaries.write_case_dictionaries(npworkflow.load(d), load_settings(d))
    return d


def _write_history(case, n, settled=True):
    seg = case / "postProcessing" / "plateDiagnostics" / "0"
    seg.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    t = STEP * np.arange(1, n + 1)
    lines = ["# plateDiagnostics history v2", "# wallPatch plate",
             "# columns " + " ".join(diagio.HISTORY_COLUMNS_V2), "# kinds -", "# units -"]
    for i in range(n):
        row = dict.fromkeys(diagio.HISTORY_COLUMNS_V2, 0.0)
        level = 1.0 if settled else 1.0 + 30.0 * t[i]
        row.update(step=i + 1, t=t[i], dt=STEP, mInj=1e-9, nParcels=1e5)
        for name in ("Fx", "ShearAbsUp", "Q", "MHalfY"):
            row[name] = level + rng.normal(0.0, 0.002)
        lines.append(" ".join(f"{row[c]:.10g}" for c in diagio.HISTORY_COLUMNS_V2))
    (seg / "history.dat").write_text("\n".join(lines) + "\n")
    return t


def _complete_time(case, value, complete=True):
    """A time directory as scan() sees it: uniform/time and one field, the field
    cut off before its end divider when not ``complete``."""
    d = case / f"{value:g}"
    (d / "uniform").mkdir(parents=True, exist_ok=True)
    (d / "uniform" / "time").write_text("FoamFile {}\nvalue " + str(value) + ";\n" + FOOTER)
    (d / "rhoN_Ar").write_text("FoamFile {}\ninternalField uniform 1;\n" + (FOOTER if complete else ""))


@pytest.fixture
def case(generated, tmp_path):
    d = tmp_path / "Kn100_zD25"
    shutil.copytree(generated, d)
    return d


def test_plate_transit_is_standoff_over_exit_speed(case):
    from plumetools.plateugf.diagnostics import _exit
    assert autostop.plate_transit_s(case) == pytest.approx(5.0 / _exit(case)["speed"])


def test_check_needs_two_consecutive_passes(case):
    t_plate = autostop.plate_transit_s(case)
    _write_history(case, int(4 * t_plate / STEP))
    assert autostop.check_case(case, "startup").ok is False
    assert autostop.check_case(case, "startup").ok is True
    marker = json.loads((case / ".autostop-startup").read_text())
    assert marker["leg"] == "startup" and marker["t"] == pytest.approx(int(4 * t_plate / STEP) * STEP)


def test_failing_check_resets_count(case):
    t_plate = autostop.plate_transit_s(case)
    t = _write_history(case, int(4 * t_plate / STEP))
    assert not autostop.check_case(case, "startup").ok
    assert not autostop.check_case(case, "startup", now=1.0 * t_plate).ok    # before the minimum
    assert not autostop.check_case(case, "startup").ok
    assert not (case / ".autostop-startup").exists()


def test_apply_startup_rewrites_window(case):
    avg, end = workflow.run_window(case)
    _complete_time(case, 0.03)
    (case / ".autostop-startup").write_text(json.dumps({"leg": "startup", "t": 0.03, "reason": "r"}))
    assert autostop.apply_case(case)
    assert workflow.run_window(case) == pytest.approx((0.03, 0.03 + (end - avg)))
    text = (case / "system" / "fieldPropertiesDict").read_text()
    first = re.search(r"resetAtOutputUntilTime\s+([^;]+);", text).group(1)
    assert float(first) == pytest.approx(0.03)
    assert text.count("resetAtOutputUntilTime") == 2
    assert "leg=startup" in (case / "autostop.log").read_text()
    assert not list((case / "system").glob("*.autostop"))


def test_apply_sampling_makes_finished(case):
    _complete_time(case, 0.03)
    (case / ".autostop-startup").write_text(json.dumps({"leg": "startup", "t": 0.03}))
    autostop.apply_case(case)
    _complete_time(case, 0.05)
    assert not workflow.finished(case)
    (case / ".autostop-sampling").write_text(json.dumps({"leg": "sampling", "t": 0.05}))
    autostop.apply_case(case)
    assert workflow.finished(case)
    assert "leg=sampling" in (case / "autostop.log").read_text()


def test_apply_is_idempotent(case):
    _complete_time(case, 0.03)
    (case / ".autostop-startup").write_text(json.dumps({"leg": "startup", "t": 0.03}))
    autostop.apply_case(case)
    before = {p: p.read_bytes() for p in (case / "system").iterdir()}
    assert autostop.apply_case(case) is None
    assert {p: p.read_bytes() for p in (case / "system").iterdir()} == before


def test_apply_uses_newest_complete_time(case):
    """The stop is written at the first step at or after the decision."""
    _complete_time(case, 0.03)
    _complete_time(case, 0.0401)
    _complete_time(case, 0.0402, complete=False)
    (case / ".autostop-startup").write_text(json.dumps({"leg": "startup", "t": 0.04}))
    autostop.apply_case(case)
    assert workflow.run_window(case)[0] == pytest.approx(0.0401)


def test_incomplete_stop_write_is_not_applied(case):
    """The stop write never completed: the newest complete time predates the
    decision, so the loads were not shown settled there; the window stays."""
    window = workflow.run_window(case)
    _complete_time(case, 0.03)
    _complete_time(case, 0.04, complete=False)
    (case / ".autostop-startup").write_text(json.dumps({"leg": "startup", "t": 0.04}))
    line = autostop.apply_case(case)
    assert "stop_write_incomplete" in line
    assert workflow.run_window(case) == pytest.approx(window)
    assert not (case / ".autostop-startup").exists()
    assert (case / ".autostop-startup.stale").exists()
    assert "stop_write_incomplete" in (case / "autostop.log").read_text()


def test_apply_retry_after_partial_rewrite_completes_window(case):
    """A job killed after the first of the three rewrites: the retry recomputes
    from the window recorded in the marker and rewrites all three."""
    avg, end = workflow.run_window(case)
    _complete_time(case, 0.03)
    (case / ".autostop-startup").write_text(json.dumps(
        {"leg": "startup", "t": 0.03, "average_start": avg, "end": end}))
    autostop._set_first(case / "system" / "controlDict.startup", autostop._END_TIME, 0.03)
    line = autostop.apply_case(case)
    assert "none_reached_cap" not in line
    assert workflow.run_window(case) == pytest.approx((0.03, 0.03 + (end - avg)))
    text = (case / "system" / "fieldPropertiesDict").read_text()
    assert float(re.search(r"resetAtOutputUntilTime\s+([^;]+);", text).group(1)) == pytest.approx(0.03)


def test_stale_pass_count_resets_when_history_goes_back(case):
    """A resumed (or re-split, or cleaned) run drops rows past its restart time:
    a pass recorded on the dropped rows does not count."""
    t_plate = autostop.plate_transit_s(case)
    n = int(4 * t_plate / STEP)
    _write_history(case, n)
    assert not autostop.check_case(case, "startup").ok            # pass 1 at 4 t_plate
    _write_history(case, n - 200)                                  # resumed from an earlier write
    assert not autostop.check_case(case, "startup").ok            # pass 1 again, not 2
    assert autostop.check_case(case, "startup").ok


def test_marker_records_the_window(case):
    avg, end = workflow.run_window(case)
    t_plate = autostop.plate_transit_s(case)
    _write_history(case, int(4 * t_plate / STEP))
    autostop.check_case(case, "startup")
    autostop.check_case(case, "startup")
    marker = json.loads((case / ".autostop-startup").read_text())
    assert (marker["average_start"], marker["end"]) == pytest.approx((avg, end))


def test_apply_refuses_stop_at_time_zero(case):
    (case / ".autostop-startup").write_text(json.dumps({"leg": "startup", "t": 0.0}))
    with pytest.raises(autostop.AutostopError):
        autostop.apply_case(case)
    assert (case / ".autostop-startup").exists()


def test_cli_exit_codes(case):
    t_plate = autostop.plate_transit_s(case)
    _write_history(case, int(4 * t_plate / STEP))
    assert autostop.main(["check", str(case), "--leg", "startup"]) == 1
    assert autostop.main(["check", str(case), "--leg", "startup"]) == 0
    _complete_time(case, 0.02)
    assert autostop.main(["apply", str(case)]) == 0
    assert autostop.main(["status", str(case)]) == 0
    assert workflow.main(["autostop", "status", str(case)]) == 0


def test_cli_check_without_history_cannot_decide(case):
    assert autostop.main(["check", str(case), "--leg", "startup"]) == 2


def test_replay_respects_the_leg_caps():
    n = _transits(10)
    t = DT * np.arange(1, n + 1)
    s = {"Fx": _series(1.0 + 50.0 * t + _noise(n, 0.01))}          # never settles
    r = autostop.replay_series(s, T_PLATE, DEFAULTS, 100, caps=(4 * T_PLATE, 8 * T_PLATE))
    assert r["t_startup_stop"] == pytest.approx(4 * T_PLATE, abs=100 * DT)   # the old startup end
    assert r["startup_by"] == "cap"
    assert r["t_sampling_stop"] <= 8 * T_PLATE + 100 * DT                     # the old end, at worst
    assert r["plate_transits_saved"] == pytest.approx((t[-1] - r["t_sampling_stop"]) / T_PLATE)


def test_cli_config_prints_shell_settings(case, capsys):
    assert autostop.main(["config", str(case)]) == 0
    assert capsys.readouterr().out.split() == ["AUTOSTOP_ENABLED=1", "AUTOSTOP_EVERY_S=600"]
    (case / "NO_AUTOSTOP").touch()
    assert autostop.main(["config", str(case)]) == 0
    assert capsys.readouterr().out.split()[0] == "AUTOSTOP_ENABLED=0"
