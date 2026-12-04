"""Startup, binning and steady-mean uncertainty of the per-step load histories."""
from __future__ import annotations

import math

import numpy as np
import pytest

from plumetools.plateugf import diagstats


def _series(y, dt=1.0):
    y = np.asarray(y, float)
    dt = np.full(y.size, dt)
    return np.cumsum(dt), dt, y


def test_time_bin_variable_dt():
    t, dt, y = np.array([1.0, 4.0]), np.array([1.0, 3.0]), np.array([1.0, 5.0])
    b = diagstats.time_bin(t, dt, y, width=10.0)
    assert len(b) == 1
    assert b["mean"].iloc[0] == pytest.approx(4.0)
    assert b["sum_dt"].iloc[0] == pytest.approx(4.0)
    assert (b["t_start"].iloc[0], b["t_end"].iloc[0]) == (0.0, 10.0)


def test_time_bin_assigns_by_end_time():
    t, dt, y = np.array([1.0, 2.0, 3.0]), np.ones(3), np.array([1.0, 2.0, 3.0])
    b = diagstats.time_bin(t, dt, y, width=2.0)            # t = 2 ends bin [0, 2]
    assert b["mean"].tolist() == [1.5, 3.0]


def test_mser5_finds_transient():
    rng = np.random.default_rng(1)
    i = np.arange(2000)
    y = 5.0 * np.exp(-i / 50.0) + rng.normal(0, 0.1, i.size)
    d = diagstats.mser5(y)
    assert 50 <= d <= 300


def test_batch_sem_white_noise():
    rng = np.random.default_rng(2)
    t, dt, y = _series(rng.normal(3.0, 1.0, 100_000))
    b = diagstats.batch_means(t, dt, y, t0=0.0, n_batches=20)
    assert b["n"] == 20 and b["mean"] == pytest.approx(3.0, abs=0.02)
    assert b["sem"] == pytest.approx(1.0 / math.sqrt(1e5), rel=0.4)


def test_steady_on_settled_noise():
    rng = np.random.default_rng(3)
    i = np.arange(20_000)
    t, dt, y = _series(2.0 + 3.0 * np.exp(-i / 200.0) + rng.normal(0, 0.5, i.size))
    s = diagstats.steady(t, dt, y)
    assert s["flags"] == [] and s["settle_t"] < 3000
    assert s["mean"] == pytest.approx(2.0, abs=4 * s["sem"] + 1e-3)
    assert 0 <= s["sensitivity"] <= diagstats.MAX_SENSITIVITY


def test_short_series_flags_insufficient():
    t, dt, y = _series(np.random.default_rng(4).normal(1.0, 0.1, 30))
    s = diagstats.steady(t, dt, y)
    assert "few_batches" in s["flags"]
    assert math.isnan(s["sem"])
    assert math.isfinite(s["mean"])


def test_never_settles_flags():
    t, dt, y = _series(np.arange(5000.0))
    assert "no_settle" in diagstats.steady(t, dt, y)["flags"]
