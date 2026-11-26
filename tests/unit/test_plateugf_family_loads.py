"""Plate family: mirrored integrated loads, moments, centres of pressure."""
from __future__ import annotations

import numpy as np
import pytest
import yaml
from plate_family_fixtures import write_case

from plumetools.plateugf import family


def test_mirror_quadruples_axial_and_cancels_lateral():
    p = np.array([[5.0, 1.0, 2.0]]); f = np.array([[3.0, 0.4, 0.7]])
    P, F = family.mirror(p, f)
    assert P.shape == (4, 3) and F.sum(axis=0) == pytest.approx([12.0, 0.0, 0.0])
    assert sorted(map(tuple, P[:, 1:])) == [(-1, -2), (-1, 2), (1, -2), (1, 2)]
    for pi, fi in zip(P, F):                      # force flips with its image
        assert np.sign(fi[1]) == np.sign(pi[1]) and np.sign(fi[2]) == np.sign(pi[2])


def test_integrated_matches_plate_summary(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))
    assert family.summary_check(case) < 1e-9
    t = family.integrated_table([case]).set_index(["quantity", "scope"])
    assert t.loc[("Fx_N", "upstream"), "ratio"] == pytest.approx(1.1)
    assert t.loc[("Q_W", "whole"), "ratio"] == pytest.approx(1.1)
    assert t.loc[("tau_int_N", "upstream"), "ratio"] == pytest.approx(1.1)
    fx = t.loc[("Fx_N", "whole"), "sim"]
    assert fx == pytest.approx(case.summary["force_on_plate_n"][0])


def test_cai_shear_points_radially_outward(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))
    P, F, _ = family.cai_forces(case)
    assert P.shape == F.shape == (144, 3) and (P[:, 0] == case.standoff_m).all()
    radial = P[:, 1] * F[:, 1] + P[:, 2] * F[:, 2]
    assert (radial >= 0).all() and (F[:, 0] > 0).all()


def test_moment_identity_for_symmetric_load(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))
    P, F, _ = family.sim_forces(case, "whole")
    total = family.mirror(P, F)[1].sum(axis=0)
    pivot = np.array([5.0, -8.0, 1.5])
    c = np.array([case.standoff_m, 0.0, 0.0])
    scale = abs(total[0]) * 10.0
    assert family.moment(P, F, pivot) == pytest.approx(np.cross(c - pivot, total), abs=1e-12 * scale)
    assert family.moment(P, F, c) == pytest.approx([0, 0, 0], abs=1e-12 * scale)


def test_half_plate_centre_of_pressure_of_uniform_load():
    pts = np.column_stack([np.full(2, 5.0), [0.5, 1.5], np.full(2, 0.5)])
    h = family.half_plate(pts, np.tile([1.0, 0, 0], (2, 1)), "y")
    assert h["F_half_N"] == 4.0 and h["s_cp_m"] == pytest.approx(1.0)
    assert h["M_half_Nm"] == pytest.approx(4.0)


def test_pivots_resolve_per_case(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))   # 12 x 12 m plate
    piv = family.load_pivots(tmp_path / "pivots.yaml")
    assert family.pivot_point(case, piv["wing_root"]) == pytest.approx([5.0, -6.0, 0.0])
    assert family.pivot_point(case, piv["station_cm"]) == pytest.approx([5.0, -36.0, 0.0])
    assert piv["station_cm"]["placeholder"] is True


def test_user_pivots_survive_rerun(tmp_path):
    path = tmp_path / "pivots.yaml"
    family.load_pivots(path)
    data = yaml.safe_load(path.read_text())
    data["station_cm"].update(extra_m=[0, -55, 3], placeholder=False)
    path.write_text(yaml.safe_dump(data))
    assert family.load_pivots(path)["station_cm"]["extra_m"] == [0, -55, 3]


def test_moment_table_rows(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))
    t = family.moment_table([case], family.load_pivots(tmp_path / "pivots.yaml"))
    assert set(t["item"]) == {"plate_centre", "wing_root", "station_cm", "half_y", "half_z"}
    assert set(t["source"]) == {"sim_whole", "sim_upstream", "cai"}
    root = t.query("item == 'wing_root'").set_index("source")
    assert root.loc["sim_upstream", "Mz"] / root.loc["cai", "Mz"] == pytest.approx(1.1)
    half = t.query("item == 'half_y' and source == 'cai'").iloc[0]
    assert 0 < half["s_cp_over_H"] < 6.0 / 5.0


@pytest.mark.parametrize("text", ["", "station_cm:\n  extra_m: [0, -30]\n",
                                  "wing_root:\n  offset_y_half_span: left\n"])
def test_malformed_pivots_raise_family_error(tmp_path, text):
    path = tmp_path / "pivots.yaml"
    path.write_text(text)
    with pytest.raises(family.FamilyError):
        family.load_pivots(path)


def test_main_reports_bad_pivots_without_traceback(tmp_path, capsys):
    write_case(tmp_path / "C", "Kn1_zD25", kn=1.0, zd=25)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "pivots.yaml").write_text("station_cm:\n  extra_m: [0, -30]\n")
    assert family.main([str(tmp_path / "C"), str(tmp_path / "out"), "--no-figures"]) == 1
    assert "station_cm" in capsys.readouterr().out
