"""Task 11: the three figures, the one-command comparison and its CLI."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from plumetools.plateugf import diagnostics
from tests.unit.test_plateugf_diagnostics import _block, _case, _rows

ROOT = Path(__file__).resolve().parents[2]


def _pair(tmp: Path) -> tuple[Path, Path]:
    free_blocks = []
    plate_blocks = []
    for k in range(12):
        for j in range(90):
            free_blocks += [_block(k, "sphereOut", r, j, 1.0 + 0.01 * k) for r in (0, 1)]
            plate_blocks += [_block(k, "sphereOut", r, j, 0.9) for r in (0, 1)]
        free_blocks += [_block(k, "planeRectFwd", 0, 0, 3.0), _block(k, "planeRectBwd", 0, 0, 0.5),
                        _block(k, "mInj", 0, 0, 10.0)]
        for i in range(10):
            plate_blocks.append(_block(k, "wallYFx", i, 0, 1.0 + i))
        for i in range(5):
            plate_blocks.append(_block(k, "wallZFx", i, 0, 2.0 + i))
    rows = _rows(n=400, mInc=2e-3, Ein=0.5, Eout=0.2, Q=3.0, mIncUp=1e-3, QUp=2.0, mInj=1e-2,
                 Fx=5.0, ShearAbsUp=0.3, MHalfY=0.7)
    for r in rows:                                   # t up to 40 > 12 blocks of 0.5
        r["t"] *= 0.15
        r["dt"] *= 0.15
    free_rows = [dict(r, mIncUp=0.0, QUp=0.0, Q=0.0, mInc=0.0) for r in rows]
    free = _case(tmp, "Kn100_free", blocks=free_blocks, rows=free_rows)
    plate = _case(tmp, "Kn100_zD25", blocks=plate_blocks, rows=rows, planes=False)
    return free, plate


def test_three_figures_written(tmp_path):
    free, plate = _pair(tmp_path)
    out = tmp_path / "out"
    path = diagnostics.compare(free, plate, out, cai=False)
    assert path == out / "summary.json"
    for stem in ("angular-vs-radius", "spanwise-cumulative", "plate-budget"):
        assert (out / f"{stem}.png").stat().st_size > 0
        assert (out / f"{stem}.pdf").stat().st_size > 0
    summary = json.loads(path.read_text())
    assert {"angular", "capture", "heat_budget", "spanwise", "acceptance", "flags"} <= set(summary)
    assert "no_fields" in summary["flags"]          # unit fixtures carry no averaged fields
    assert summary["spanwise"]["y"]["source"] == "bands"


def test_compare_missing_diagnostics_exits_2(tmp_path):
    free = tmp_path / "Kn100_free"
    plate = tmp_path / "Kn100_zD25"
    for c in (free, plate):
        c.mkdir()
        (c / "case.yaml").write_text("domain: {symmetry_planes: [y, z]}\n")
    res = subprocess.run([sys.executable, "-m", "plumetools.plateugf", "diagnostics", "compare",
                          str(free), str(plate), "--out", str(tmp_path / "o")],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 2, res.stderr
    assert str(free) in res.stderr


def test_plate_budget_with_first_hits(tmp_path, monkeypatch):
    from plumetools.plateugf import diagplots
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    cap = {"f_cai": 0.99, "f_free_fwd": 0.99, "f_plate_inc": 1.3}
    heat = {"ln_ratio_mdot": 0.3, "ln_ratio_e": -0.6, "ln_ratio_Q": -0.3}
    diagplots.plate_budget(cap, heat, tmp_path / "a.png")
    first = {"f_first_up": 0.97, "f_first_up_sem": 0.01, "e_first": 2e5, "e_repeat": 5e4,
             "e_cai": 2.8e5}
    diagplots.plate_budget(cap, heat, tmp_path / "b.png", first=first)
    assert len(figs[0].axes) == 2 and len(figs[1].axes) == 3
    labels = [t.get_text() for t in figs[1].axes[0].get_xticklabels()]
    assert any("first hits" in label for label in labels)
