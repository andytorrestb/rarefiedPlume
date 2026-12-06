"""Task 11: the three figures, the one-command comparison and its CLI."""
from __future__ import annotations

import numpy as np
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


def _toy_fields():
    import numpy as np
    g = np.arange(0.25, 6.0, 0.5)
    c = np.array(np.meshgrid(g, g[:10], g[:10], indexing="ij")).reshape(3, -1).T
    r = np.linalg.norm(c, axis=1)
    return {"time": "1", "C": c, "V": np.full(len(c), 0.125),
            "fields": {"n": 1e20 / (1 + r ** 2), "U": c / np.maximum(r, 1e-9)[:, None] * 700.0,
                       "T": 300.0 / (1 + r), "Ma": 2.0 + r, "Kn": 0.01 * (1 + r ** 2)}}


def _toy_spheres():
    import numpy as np
    from plumetools.plateugf import spherefields as sf
    from tests.unit.test_plateugf_spherefields import _exit
    theta = sf.theta_centres(18)
    data = _toy_fields()
    prof = sf.sphere_profiles(None, [1.0, 2.0, 4.0], theta, exit_state=_exit(), data=data)
    smap = sf.sphere_map(None, 4.0, theta, np.arange(0.0, 91.0, 10.0), data=data)
    return data, prof, smap


def test_sphere_figures_written(tmp_path):
    from plumetools.plateugf import diagplots
    data, prof, smap = _toy_spheres()
    geom = {"radii": [1.0, 2.0, 4.0], "plate": (5.0, 5.25, 17.07, 5.94), "virtual": (5.0, 17.07, 5.94),
            "nozzle_radius": 0.1, "n0": 6.6e20}
    paths = [diagplots.geometry_density(data, data, geom, tmp_path / "geometry-density.png"),
             diagplots.sphere_profiles(prof, prof, tmp_path / "sphere-profiles.png"),
             diagplots.sphere4_maps(smap, smap, tmp_path / "sphere4-maps.png")]
    for p in paths:
        assert p.stat().st_size > 0 and p.with_suffix(".pdf").stat().st_size > 0


def test_angular_titles_show_de(tmp_path, monkeypatch):
    from plumetools.plateugf import diagplots
    free, plate = _pair(tmp_path)
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    df, scal = diagnostics.angular(free, t0=0.0, cai=False)
    diagplots.angular_vs_radius(df.assign(case="free"), {"free": {f"{R:g}": s for R, s in scal.items()},
                                                         "plate": {}}, tmp_path / "a.png", d_e=0.2)
    titles = [a.get_title() for a in figs[0].axes if a.get_title()]
    assert any("(5 $D_e$)" in t for t in titles), titles


def test_compare_writes_sphere_fields(tmp_path, monkeypatch):
    from plumetools.plateugf import spherefields
    from tests.unit.test_plateugf_spherefields import _exit
    free, plate = _pair(tmp_path)
    monkeypatch.setattr(spherefields, "read_fields", lambda case, time=None: _toy_fields())
    monkeypatch.setattr(spherefields, "exit_state_of", lambda case: _exit())
    out = tmp_path / "out"
    summary = json.loads(diagnostics.compare(free, plate, out, cai=False).read_text())
    assert summary["sphere_fields"] is not None and "no_sphere_fields" not in summary["flags"]
    assert {"1", "2"} <= set(summary["sphere_fields"]["free"])
    for stem in ("geometry-density", "sphere-profiles", "sphere4-maps", "cone-section",
                 "sphere-3d-n", "sphere-3d-Kn", "sphere-quarters-n", "sphere-quarters-Kn"):
        assert (out / f"{stem}.png").stat().st_size > 0
    assert (out / "sphere_profiles.csv").stat().st_size > 0
    assert (out / "cone_section.csv").stat().st_size > 0
    assert (out / "ray-profiles.png").stat().st_size > 0
    assert (out / "ray_profiles.csv").stat().st_size > 0


def test_compare_no_sphere_fields_flag(tmp_path):
    free, plate = _pair(tmp_path)
    summary = json.loads(diagnostics.compare(free, plate, tmp_path / "o", cai=False).read_text())
    assert summary["sphere_fields"] is None and "no_sphere_fields" in summary["flags"]


def test_cone_section_figure_written(tmp_path):
    import numpy as np
    from plumetools.plateugf import diagplots, spherefields as sf
    from tests.unit.test_plateugf_spherefields import _exit
    df = sf.cone_section(_toy_fields(), [1.0, 2.0, 4.0], 30.0, np.arange(0.0, 91.0, 10.0), exit_state=_exit())
    p = diagplots.cone_section(df, df, 30.0, tmp_path / "cone-section.png")
    assert p.stat().st_size > 0 and p.with_suffix(".pdf").stat().st_size > 0


def test_cli_cone_theta_refused(tmp_path):
    import pytest
    from plumetools.plateugf import workflow
    args = workflow.build_parser().parse_args(["diagnostics", "compare", "f", "p", "--cone-theta", "45"])
    assert args.cone_theta == 45.0
    assert workflow.build_parser().parse_args(["diagnostics", "compare", "f", "p"]).cone_theta == 30.0
    for bad in ("95", "0"):
        with pytest.raises(SystemExit):
            workflow.main(["diagnostics", "compare", str(tmp_path), str(tmp_path), "--cone-theta", bad])


def _toy_maps(nan_radius=None):
    import numpy as np
    from plumetools.plateugf import spherefields as sf
    data = _toy_fields()
    theta, phi = sf.theta_centres(18), np.arange(0.0, 91.0, 10.0)
    maps = {}
    for R in (1.0, 2.0, 4.0):
        m = sf.sphere_map(None, R, theta, phi, data=data)
        if R == nan_radius:
            m = {k: (np.full_like(v, np.nan) if k not in ("theta", "phi") else v) for k, v in m.items()}
        maps[R] = m
    return maps


def test_sphere_3d_and_quarters_written(tmp_path):
    from plumetools.plateugf import diagplots
    from plumetools.plateugf.spherefields import FIELDS
    maps = _toy_maps()
    geom = {"radii": [1.0, 2.0, 4.0], "plate": (5.0, 5.25, 17.07, 5.94)}
    for key, _, _ in FIELDS:
        for fn, stem in ((diagplots.sphere_3d, "sphere-3d"), (diagplots.sphere_quarters, "sphere-quarters")):
            p = fn(maps, maps, geom, key, tmp_path / f"{stem}-{key}.png")
            assert p.stat().st_size > 0 and p.with_suffix(".pdf").stat().st_size > 0


def test_sphere_3d_no_plate_and_all_nan(tmp_path):
    from plumetools.plateugf import diagplots
    maps = _toy_maps(nan_radius=4.0)
    geom = {"radii": [1.0, 2.0, 4.0], "plate": None}
    assert diagplots.sphere_3d(maps, maps, geom, "n", tmp_path / "a.png").stat().st_size > 0
    assert diagplots.sphere_quarters(maps, maps, geom, "U_r", tmp_path / "b.png").stat().st_size > 0


def test_ray_profiles_figure_written(tmp_path):
    from plumetools.plateugf import diagplots, spherefields as sf
    from tests.unit.test_plateugf_spherefields import _exit
    plate = (3.0, 3.25, 17.07, 5.94)
    df = sf.ray_profiles(_toy_fields(), (5.0, 40.0, 80.0), exit_state=_exit(), plate=plate, n_points=40)
    geom = {"radii": [1.0, 2.0, 4.0], "plate": plate}
    p = diagplots.ray_profiles(df, df, geom, tmp_path / "ray-profiles.png")
    assert p.stat().st_size > 0 and p.with_suffix(".pdf").stat().st_size > 0


def test_cli_ray_thetas():
    import pytest
    from plumetools.plateugf import workflow
    parse = workflow.build_parser().parse_args
    assert parse(["diagnostics", "compare", "f", "p", "--ray-thetas", "5,40"]).ray_thetas == (5.0, 40.0)
    assert parse(["diagnostics", "compare", "f", "p"]).ray_thetas == (5.0, 10.0, 20.0, 40.0, 60.0, 80.0)
    for bad in ("0,40", "5,90"):
        with pytest.raises(SystemExit):
            parse(["diagnostics", "compare", "f", "p", "--ray-thetas", bad])


def test_ray_axes_plain_ticks(tmp_path, monkeypatch):
    from matplotlib.ticker import NullFormatter
    from plumetools.plateugf import diagplots, spherefields as sf
    from tests.unit.test_plateugf_spherefields import _exit
    df = sf.ray_profiles(_toy_fields(), (5.0,), exit_state=_exit(), plate=(3.0, 3.25, 17.07, 5.94), n_points=20)
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    diagplots.ray_profiles(df, df, {"radii": [1.0], "plate": (3.0, 3.25, 17.07, 5.94)}, tmp_path / "r.png")
    ax = figs[0].axes[-1]
    assert isinstance(ax.xaxis.get_minor_formatter(), NullFormatter)
    assert 1.0 in list(ax.get_xticks())


def test_ray_rows_share_y(tmp_path, monkeypatch):
    from plumetools.plateugf import diagplots, spherefields as sf
    from tests.unit.test_plateugf_spherefields import _exit
    df = sf.ray_profiles(_toy_fields(), (5.0, 40.0, 80.0), exit_state=_exit(),
                         plate=(3.0, 3.25, 17.07, 5.94), n_points=20)
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    diagplots.ray_profiles(df, df, {"radii": [1.0], "plate": (3.0, 3.25, 17.07, 5.94)}, tmp_path / "r.png")
    axes = np.array(figs[0].axes).reshape(len(diagplots.RAY_ROWS), 3)
    for row in axes:
        assert all(ax.get_ylim() == row[0].get_ylim() for ax in row)


def test_summary_carries_autostop_decisions(tmp_path):
    free, plate = _pair(tmp_path)
    (plate / "autostop.log").write_text(
        "2026-12-06T10:00:00Z leg=startup t=0.0012 old_average_start=0.0015 new_end=0.0027 "
        "old_end=0.003 reason=settled\n"
        "2026-12-06T12:00:00Z leg=sampling t=0.0021 old_end=0.0027 reason=precise\n")
    summary = json.loads(diagnostics.compare(free, plate, tmp_path / "out", figures=False,
                                             cai=False).read_text())
    assert summary["autostop"]["free"] == []
    plate_log = summary["autostop"]["plate"]
    assert [d["leg"] for d in plate_log] == ["startup", "sampling"]
    assert plate_log[0]["time"] == "2026-12-06T10:00:00Z"
    assert plate_log[0]["t"] == 0.0012 and plate_log[0]["reason"] == "settled"
    assert plate_log[1]["old_end"] == 0.0027
