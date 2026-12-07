"""Sphere profiles compared across Kn cases, normalised by Cai."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

THETA = np.arange(90) + 0.5


def _write_case(root, name, *, free_factor=2.0, plate_jump=40.0, backflow=0.25, ur_ratio=0.5,
                nan_row=False, radii=(1.0, 2.0), alpha_shift=None, uniform=False):
    d = root / name
    d.mkdir(parents=True)
    rows, ang = [], []
    for R in radii:
        n_cai = 1e15 * np.cos(np.radians(THETA)) ** 2 + 1e10
        u_cai = np.full(90, 800.0)
        t_cai = np.full(90, 80.0)
        for case in ("free", "plate"):
            n = free_factor * n_cai
            u = u_cai.copy()
            if case == "plate":
                n = np.where(THETA < plate_jump, n, 3.0 * n)
                u = u * np.where(THETA < 1.0, ur_ratio, 1.0)
            for plane in ("y", "z"):
                f = pd.DataFrame({"radius": R, "plane": plane, "theta": THETA, "n": n, "U_r": u,
                                  "T": t_cai, "Ma": 3.0, "Kn": 1.0, "n_cai": n_cai, "U_r_cai": u_cai,
                                  "T_cai": t_cai, "Ma_cai": 3.0, "case": case})
                if nan_row and case == "free":
                    f.loc[10, "n"] = np.nan
                if alpha_shift is not None:
                    f["alpha_cai"], f["alpha"] = 1.0, 1.0 + alpha_shift
                    f["U_perp_cai"] = u_cai * np.sin(np.radians(THETA))
                    f["U_perp"] = 1.1 * f["U_perp_cai"]
                    f["U_theta_cai"], f["U_theta"] = 0.0, 5.0
                rows.append(f)
            out = np.full(90, 1e-7) if uniform else 1e-7 * np.cos(np.radians(THETA))
            ang.append(pd.DataFrame({"R_m": R, "theta_lo": THETA - 0.5, "theta_hi": THETA + 0.5,
                                     "dmdOmega_out": out,
                                     "dmdOmega_in": backflow * out if case == "plate" else 0.0,
                                     "dmdOmega_cai": out, "source": f"{name}_{case}", "case": case}))
    pd.concat(rows).to_csv(d / "sphere_profiles.csv", index=False)
    pd.concat(ang).to_csv(d / "angular.csv", index=False)
    return d


def test_kn_value():
    from plumetools.plateugf.spherefamily import kn_value
    assert kn_value("Kn0p01") == pytest.approx(0.01)
    assert kn_value("Kn100") == 100.0
    assert kn_value("Kn1") == 1.0


def test_metrics_exact(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    case = sfam.load(tmp_path)["Kn100"]
    m = sfam.metrics(case)
    assert list(m["radius"]) == [1.0, 2.0]
    assert np.allclose(m["rms_ln_free"], math.log(2.0))
    assert np.allclose(m["theta10"], 40.5)
    assert np.allclose(m["backflow"], 0.25)
    assert np.allclose(m["ur_axis_ratio"], 0.5)
    assert np.all(m["kn"] == 100.0)


def test_theta10_never_nan(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn1", plate_jump=999.0)
    m = sfam.metrics(sfam.load(tmp_path)["Kn1"])
    assert m["theta10"].isna().all()


def test_theta10_first_bin(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn1", plate_jump=0.0)
    assert np.allclose(sfam.metrics(sfam.load(tmp_path)["Kn1"])["theta10"], 0.5)


def test_nan_samples_ignored(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn1", nan_row=True)
    m = sfam.metrics(sfam.load(tmp_path)["Kn1"])
    assert np.allclose(m["rms_ln_free"], math.log(2.0))


def test_load_skips_incomplete(tmp_path, capsys):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    (tmp_path / "Kn0p01").mkdir()
    pd.DataFrame({"R_m": [1.0]}).to_csv(tmp_path / "Kn0p01" / "angular.csv", index=False)
    (tmp_path / "family").mkdir()
    cases = sfam.load(tmp_path)
    assert list(cases) == ["Kn100"]
    assert "Kn0p01" in capsys.readouterr().out


def test_family_figure_two_cases(tmp_path):
    from plumetools.plateugf import diagplots, spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    _write_case(tmp_path, "Kn0p01", free_factor=0.5)
    p = diagplots.sphere_family(sfam.load(tmp_path), tmp_path / "out" / "sphere-family.png")
    assert p.stat().st_size > 0 and p.with_suffix(".pdf").stat().st_size > 0


def test_family_figure_one_case(tmp_path):
    from plumetools.plateugf import diagplots, spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    p = diagplots.sphere_family(sfam.load(tmp_path), tmp_path / "f.png")
    assert p.stat().st_size > 0


def test_write_outputs(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    _write_case(tmp_path, "Kn0p01")
    csv = sfam.write(tmp_path)
    assert csv == tmp_path / "family" / "sphere_family.csv"
    df = pd.read_csv(csv)
    assert len(df) == 4 and list(df["kn"].unique()) == [0.01, 100.0]
    assert (tmp_path / "family" / "sphere-family-plate.png").stat().st_size > 0


def test_cli_family_empty_exits_2(tmp_path):
    from plumetools.plateugf import workflow
    assert workflow.main(["diagnostics", "family", str(tmp_path)]) == 2


def test_spread_uniform(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn1", uniform=True)
    ang = sfam.load(tmp_path)["Kn1"]["angular"]
    t50, t90 = sfam.spread(ang, 1.0, "dmdOmega_out", case="free")
    assert t50 == pytest.approx(60.0, abs=0.05)
    assert t90 == pytest.approx(math.degrees(math.acos(0.1)), abs=0.05)


def test_spread_zero_nan(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn1")
    ang = sfam.load(tmp_path)["Kn1"]["angular"]
    assert all(math.isnan(v) for v in sfam.spread(ang, 1.0, "dmdOmega_in", case="free"))


def test_alpha_free_weighted(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn1", alpha_shift=3.0)
    m = sfam.metrics(sfam.load(tmp_path)["Kn1"])
    assert np.allclose(m["alpha_free"], 3.0)
    for col in ("theta50_free", "theta90_free", "theta50_plate", "theta90_plate", "theta50_cai", "theta90_cai"):
        assert m[col].notna().all()


def test_family_old_csv(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    csv = sfam.write(tmp_path)
    df = pd.read_csv(csv)
    assert df["alpha_free"].isna().all()
    assert (tmp_path / "family" / "sphere-family-plate.png").stat().st_size > 0


def test_family_figure_rows(tmp_path, monkeypatch):
    from plumetools.plateugf import diagplots, spherefamily as sfam
    _write_case(tmp_path, "Kn100", alpha_shift=2.0)
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    diagplots.sphere_family(sfam.load(tmp_path), tmp_path / "f.png")
    rows = {round(a.get_position().y0, 3) for a in figs[0].axes}
    assert len(rows) == 6


def test_uperp_ratio_masked_near_axis():
    from plumetools.plateugf import diagplots
    d = pd.DataFrame({"theta": [0.5, 4.5, 5.5], "U_perp": [5.0, 50.0, 110.0],
                      "U_perp_cai": [1.0, 40.0, 100.0]})
    x, y = diagplots._family_row("U_perp", d, pd.DataFrame(), 1.0, "free")
    assert np.isnan(y[0]) and np.isnan(y[1]) and y[2] == pytest.approx(1.1)


def _write_rays(d, factor=1.0):
    rows = []
    r = np.geomspace(0.25, 5.0, 30)
    for case in ("free", "plate"):
        for theta in (5.0, 40.0):
            for plane in ("y", "z"):
                rows.append(pd.DataFrame({"theta": theta, "plane": plane, "R": r,
                                          "n": factor * 1e15 / r ** 2 * (1 + theta * r / 10),
                                          "U_r": 800.0, "U_theta": 1.0,
                                          "U_perp": 800.0 * np.sin(np.radians(theta)), "alpha": 0.5,
                                          "T": 80.0, "Ma": 3.0, "Kn": 1.0,
                                          "n_cai": 1e15 / r ** 2, "U_r_cai": 800.0, "U_theta_cai": 0.0,
                                          "U_perp_cai": 800.0 * np.sin(np.radians(theta)),
                                          "alpha_cai": 0.0, "T_cai": 80.0, "Ma_cai": 3.0, "case": case}))
    pd.concat(rows).to_csv(d / "ray_profiles.csv", index=False)


def test_ray_family_written(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_rays(_write_case(tmp_path, "Kn100"))
    _write_rays(_write_case(tmp_path, "Kn0p01"), factor=0.7)
    sfam.write(tmp_path)
    for kind in ("plate", "free"):
        assert (tmp_path / "family" / f"ray-family-{kind}.png").stat().st_size > 0
        assert (tmp_path / "family" / f"ray-family-{kind}.pdf").stat().st_size > 0
    assert not (tmp_path / "family" / "ray-family.png").exists()


def test_ray_family_skips_old(tmp_path, capsys):
    from plumetools.plateugf import spherefamily as sfam
    _write_rays(_write_case(tmp_path, "Kn100"))
    _write_case(tmp_path, "Kn0p01")
    sfam.write(tmp_path)
    assert (tmp_path / "family" / "ray-family-plate.png").stat().st_size > 0
    assert "ray_profiles.csv" in capsys.readouterr().out


def test_ray_family_none(tmp_path):
    from plumetools.plateugf import diagplots, spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    assert diagplots.ray_family(sfam.load(tmp_path), tmp_path / "r.png") is None
    sfam.write(tmp_path)
    assert (tmp_path / "family" / "sphere-family-plate.png").exists()
    assert not list((tmp_path / "family").glob("ray-family*.png"))


def test_ray_family_rows_share_y(tmp_path, monkeypatch):
    from plumetools.plateugf import diagplots, spherefamily as sfam
    _write_rays(_write_case(tmp_path, "Kn100"))
    _write_rays(_write_case(tmp_path, "Kn0p01"), factor=0.7)
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    diagplots.ray_family(sfam.load(tmp_path), tmp_path / "r.png")
    axes = np.array(figs[0].axes).reshape(-1, 2)
    for row in axes:
        assert row[0].get_ylim() == row[1].get_ylim()


def test_ray_family_one_kind_per_figure(tmp_path, monkeypatch):
    from plumetools.plateugf import diagplots, spherefamily as sfam
    _write_rays(_write_case(tmp_path, "Kn100"))
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    diagplots.ray_family(sfam.load(tmp_path), tmp_path / "r.png", kind="free")
    lines = [l for ax in figs[0].axes for l in ax.get_lines() if l.get_linestyle() != ":"]
    assert lines and {l.get_linestyle() for l in lines} == {"-"}
    assert len(lines) == len(figs[0].axes)            # one Kn case: one curve per panel


def test_ray_family_raw_plots_values_and_cai_in_units(tmp_path, monkeypatch):
    import pandas as pd
    from plumetools.plateugf import diagplots, spherefamily as sfam
    _write_rays(_write_case(tmp_path, "Kn100"))
    cases = sfam.load(tmp_path)
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    diagplots.ray_family(cases, tmp_path / "r.png", kind="plate", raw=True)
    ax = figs[0].axes[0]                                   # n, first ray
    solid = [l for l in ax.get_lines() if l.get_linestyle() == "-"]
    dotted = [l for l in ax.get_lines() if l.get_linestyle() == ":"]
    rays = cases["Kn100"]["rays"]
    theta = sorted(rays["theta"].unique())[0]
    d = rays[(rays["case"] == "plate") & (rays["theta"] == theta) & (rays["plane"] == "y")]
    assert np.allclose(solid[0].get_ydata(), d["n"]) and np.allclose(dotted[0].get_ydata(), d["n_cai"])
    assert "^{-3}" in ax.get_ylabel()


def test_ray_family_raw_files_written(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_rays(_write_case(tmp_path, "Kn100"))
    sfam.write(tmp_path)
    for kind in ("plate", "free"):
        assert (tmp_path / "family" / f"ray-family-{kind}-raw.png").stat().st_size > 0


def test_sphere_family_split_and_raw_files(tmp_path):
    from plumetools.plateugf import spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    sfam.write(tmp_path)
    for name in ("plate", "free", "plate-raw", "free-raw"):
        assert (tmp_path / "family" / f"sphere-family-{name}.png").stat().st_size > 0
    assert not (tmp_path / "family" / "sphere-family.png").exists()


def test_sphere_family_raw_one_kind(tmp_path, monkeypatch):
    from plumetools.plateugf import diagplots, spherefamily as sfam
    _write_case(tmp_path, "Kn100")
    cases = sfam.load(tmp_path)
    figs = []
    monkeypatch.setattr(diagplots, "_save", lambda fig, out: figs.append(fig) or out)
    diagplots.sphere_family(cases, tmp_path / "f.png", kind="free", raw=True)
    ax = figs[0].axes[0]
    solid = [l for l in ax.get_lines() if l.get_linestyle() == "-"]
    dotted = [l for l in ax.get_lines() if l.get_linestyle() == ":"]
    prof = cases["Kn100"]["profiles"]
    R = sorted(prof["radius"].unique())[0]
    d = prof[(prof["case"] == "free") & (prof["radius"] == R)].sort_values("theta")
    assert len(solid) == 1 and np.allclose(solid[0].get_ydata(), d["n"])
    assert np.allclose(dotted[0].get_ydata(), d["n_cai"])
    assert "^{-3}" in ax.get_ylabel()
