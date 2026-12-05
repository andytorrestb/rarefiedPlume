"""Sphere profiles compared across Kn cases, normalised by Cai."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

THETA = np.arange(90) + 0.5


def _write_case(root, name, *, free_factor=2.0, plate_jump=40.0, backflow=0.25, ur_ratio=0.5,
                nan_row=False, radii=(1.0, 2.0)):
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
                rows.append(f)
            out = 1e-7 * np.cos(np.radians(THETA))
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
