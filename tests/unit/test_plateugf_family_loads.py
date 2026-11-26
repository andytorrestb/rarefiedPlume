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
