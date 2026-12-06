"""Plate loads vs time: running mean, convergence time, figures."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from plumetools.plateugf import diagnostics, diagstats

T = 0.01 * np.arange(1, 1001)
DT = np.full(1000, 0.01)
Y = 1.0 + 0.1 * np.sin(T)


def test_running_mean_matches_batch_mean():
    from plumetools.plateugf import loadstime
    r = loadstime.running_mean(T, DT, Y, 2.0, [T[-1]])
    assert r[0] == pytest.approx(diagstats.batch_means(T, DT, Y, 2.0, 10)["mean"], rel=1e-12)


def test_running_mean_nan_before_t0():
    from plumetools.plateugf import loadstime
    r = loadstime.running_mean(T, DT, Y, 2.0, [1.0, 2.0, 2.5])
    assert math.isnan(r[0]) and math.isnan(r[1])
    keep = (T > 2.0 + 1e-12) & (T <= 2.5 + 1e-12)
    assert r[2] == pytest.approx(Y[keep].mean(), rel=1e-12)


def test_converged_t_step():
    from plumetools.plateugf import loadstime
    t_end = np.arange(1.0, 11.0)
    running = np.array([5, 4, 3, 1.05, 0.97, 1.01, 1, 1, 1, 1], float)
    assert loadstime.converged_t(t_end, running, 1.0, 0.025) == 4.0


def test_converged_t_nan_sem():
    from plumetools.plateugf import loadstime
    assert math.isnan(loadstime.converged_t(np.arange(3.0), np.ones(3), 1.0, float("nan")))


def _compare(tmp_path, figures=False):
    from tests.unit.test_plateugf_diagplots import _pair
    free, plate = _pair(tmp_path)
    out = tmp_path / "out"
    diagnostics.compare(free, plate, out, cai=False, fields=False, figures=figures)
    return out


def test_compare_writes_running_and_converged(tmp_path):
    out = _compare(tmp_path)
    summary = json.loads((out / "summary.json").read_text())
    binned = pd.read_csv(out / "history_binned.csv")
    assert "running_mean" in binned
    for load, d in binned.groupby("load"):
        last = d.sort_values("t_end")["running_mean"].dropna().iloc[-1]
        assert last == pytest.approx(summary["loads"][load]["mean"], rel=1e-9)
        assert "converged_t" in summary["loads"][load]
    assert "t_transit" in summary["window"]


def test_loads_vs_time_written(tmp_path):
    out = _compare(tmp_path, figures=True)
    for ext in ("png", "pdf"):
        assert (out / f"loads-vs-time.{ext}").stat().st_size > 0


def _figure(tmp_path, monkeypatch, edit=None):
    from plumetools.plateugf import diagplots
    out = _compare(tmp_path)
    summary = json.loads((out / "summary.json").read_text())
    if edit:
        edit(summary)
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, path: figs.append(fig) or path)
    path = diagplots.loads_vs_time(pd.read_csv(out / "history_binned.csv"), summary, tmp_path / "l.png")
    return path, figs[0]


def test_loads_vs_time_layout(tmp_path, monkeypatch):
    _, fig = _figure(tmp_path, monkeypatch)
    axes = [a for a in fig.axes if a.get_label() != "transits"]
    assert len(axes) == 8
    assert all(a.get_yscale() == "log" for a in axes[1::2])


def test_loads_vs_time_nan_sem(tmp_path, monkeypatch):
    def nan(summary):
        for v in summary["loads"].values():
            v["sem"], v["converged_t"] = None, None
    path, _ = _figure(tmp_path, monkeypatch, nan)
    assert path == tmp_path / "l.png"


def _family(tmp_path):
    import shutil
    out = _compare(tmp_path / "src")
    root = tmp_path / "res"
    for name, transit in (("Kn100", 0.5), ("Kn0p01", 0.4), ("Kn10", None)):
        shutil.copytree(out, root / name)
        s = json.loads((root / name / "summary.json").read_text())
        s["window"]["t_transit"] = transit
        (root / name / "summary.json").write_text(json.dumps(s))
    shutil.copytree(out, root / "Kn1")
    b = pd.read_csv(root / "Kn1" / "history_binned.csv").drop(columns="running_mean")
    b.to_csv(root / "Kn1" / "history_binned.csv", index=False)
    return root


def test_load_family_orders_and_skips(tmp_path, capsys):
    from plumetools.plateugf import loadstime
    cases = loadstime.load_family(_family(tmp_path))
    assert list(cases) == ["Kn0p01", "Kn100"]
    assert cases["Kn100"]["kn"] == 100.0
    printed = capsys.readouterr().out
    assert "Kn1:" in printed and "Kn10:" in printed


def test_loads_time_family_written(tmp_path, monkeypatch):
    from plumetools.plateugf import diagplots, loadstime
    cases = loadstime.load_family(_family(tmp_path))
    path = diagplots.loads_time_family(cases, tmp_path / "f" / "loads-time-family.png")
    assert path.stat().st_size > 0 and path.with_suffix(".pdf").stat().st_size > 0
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, p: figs.append(fig) or p)
    diagplots.loads_time_family(cases, tmp_path / "g.png")
    assert len(figs[0].axes) == 4


def test_loads_time_family_none(tmp_path):
    from plumetools.plateugf import diagplots
    assert diagplots.loads_time_family({}, tmp_path / "n.png") is None
