"""Solver-test checks on plateDiagnostics output (plumetools.plateugf.diagcheck)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from plumetools.plateugf import diagcheck, diagio


def _history(n=20, q=2.0, dt=None, step0=1):
    dt = np.full(n, 0.5) if dt is None else np.asarray(dt, float)
    t = np.cumsum(dt)
    df = pd.DataFrame({c: np.zeros(n) for c in diagio.HISTORY_COLUMNS})
    df["step"], df["t"], df["dt"] = np.arange(step0, step0 + n), t, dt
    df["Q"] = q
    df["Ein"], df["Eout"] = q * dt + 1.0, 1.0
    df["Fx"], df["FxHalfY"], df["MHalfY"] = 3.0, 1.5, 4.5
    return df


FIELD = {"Q": 2.0, "Fx": 3.0, "FxHalfY": 1.5, "MHalfY": 4.5}


def _ok(results):
    return {name: ok for name, ok, _ in results}


def test_identity_heat_passes():
    h = _history(dt=np.linspace(0.1, 1.0, 20))
    res = _ok(diagcheck.identity(h, t_start=1.0, t_end=float(h["t"].iloc[-1]), field=FIELD))
    assert res == {"identity_Q": True, "identity_Fx": True, "identity_FxHalfY": True,
                   "identity_MHalfY": True}


def test_identity_heat_fails_on_mismatch():
    h = _history()
    results = diagcheck.identity(h, t_start=1.0, t_end=10.0, field={**FIELD, "Q": 2.002})
    bad = [r for r in results if r[0] == "identity_Q"][0]
    assert bad[1] is False and "2.002" in bad[2] and "2" in bad[2]


def test_identity_uses_dt_weighted_window():
    h = _history(n=4, dt=[1.0, 1.0, 1.0, 3.0])
    h["Q"] = [100.0, 1.0, 1.0, 5.0]                 # the first row is outside the window
    res = _ok(diagcheck.identity(h, t_start=1.0, t_end=6.0, field={**FIELD, "Q": 3.4}))   # (1*1 + 1*1 + 5*3) / 5
    assert res["identity_Q"]


def test_history_monotonic_t_and_step():
    assert all(ok for _, ok, _ in diagcheck.history_checks(_history()))
    h = _history()
    h.loc[5, "t"] = h.loc[4, "t"]
    assert not _ok(diagcheck.history_checks(h))["t_increasing"]
    h = _history()
    h.loc[5:, "step"] += 1
    assert not _ok(diagcheck.history_checks(h))["step_continuous"]


def test_row_energy_identity():
    h = _history()
    assert _ok(diagcheck.row_energy_identity(h))["row_energy_identity"]
    h.loc[3, "Eout"] = 0.0
    assert not _ok(diagcheck.row_energy_identity(h))["row_energy_identity"]
