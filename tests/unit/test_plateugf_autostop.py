"""Auto-stop of plate-diagnostics runs (plumetools.plateugf.autostop).

Spec: docs/superpowers/specs/2026-12-06-run-autostop-design.md
Plan: docs/superpowers/plans/2026-12-06-run-autostop.md

Synthetic series: one solver step per microsecond and a plate transit of 1 ms,
so a plate transit is 1000 steps.
"""
from __future__ import annotations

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
