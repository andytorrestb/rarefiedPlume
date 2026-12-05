"""Sampling the averaged cell fields on the diagnostic spheres, beside Cai."""
from __future__ import annotations

import numpy as np
import pytest

from plumetools.nozzleplume.exitstate import ExitState
from plumetools.cai2012.gas import VhsSpecies


def _exit():
    ar = VhsSpecies(name="Ar", mass_kg=6.63e-26, diameter_m=4.17e-10, omega=0.74,
                    t_ref_K=273.0, internal_degrees_of_freedom=0)
    return ExitState(species=ar, temperature_K=300.0, speed_m_per_s=706.9529287292854,
                     number_density_per_m3=6.62e20, diameter_m=0.2)


def test_arc_points_geometry():
    from plumetools.plateugf import spherefields as sf
    p = sf.arc_points(2.0, np.array([0.0, 90.0]), "z")
    assert np.allclose(p, [[2.0, 0.0, 0.0], [0.0, 0.0, 2.0]], atol=1e-12)
    p = sf.arc_points(1.0, np.array([30.0]), "y")
    assert np.allclose(p, [[np.cos(np.pi / 6), 0.5, 0.0]])
    m = sf.map_points(4.0, np.array([90.0]), np.array([0.0, 90.0]))
    assert m.shape == (1, 2, 3)
    assert np.allclose(m[0], [[0.0, 4.0, 0.0], [0.0, 0.0, 4.0]], atol=1e-12)
    with pytest.raises(ValueError):
        sf.arc_points(1.0, np.array([0.0]), "x")


def test_sample_nearest_and_outside():
    from plumetools.plateugf import spherefields as sf
    g = np.arange(3) + 0.5                                   # unit cells, centres 0.5..2.5
    centres = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    volumes = np.ones(len(centres))
    values = centres @ np.array([1.0, 10.0, 100.0])
    got = sf.sample(centres, volumes, {"f": values}, np.array([[0.6, 1.4, 2.3], [8.0, 1.5, 1.5]]))
    assert got["f"][0] == 0.5 + 15.0 + 250.0
    assert np.isnan(got["f"][1])


def test_cai_axis_matches_centerline():
    from plumetools.cai2012 import analytical
    from plumetools.plateugf import spherefields as sf
    e = _exit()
    x = np.array([1.0, 2.0, 4.0])
    got = sf.cai_at(np.stack([x, 0 * x, 0 * x], axis=1), e)
    s0 = e.speed_m_per_s * np.sqrt(e.species.mass_kg / (2 * 1.380649e-23 * e.temperature_K))
    ref = analytical.centerline_profile(x, 0.1, s0)
    assert np.allclose(got["n"] / e.number_density_per_m3, ref["n_over_n0"], rtol=1e-6)
    assert np.allclose(got["T"] / e.temperature_K, ref["T_over_T0"], rtol=1e-6)
    assert np.all(got["U_r"] > 0) and np.all(got["Ma"] > 0)


def test_radial_velocity_projection():
    from plumetools.plateugf import spherefields as sf
    points = sf.arc_points(2.0, np.array([60.0]), "y")
    assert np.isclose(sf.radial(points, np.array([[1.0, 0.0, 0.0]]))[0], 0.5)


def test_sample_stretched_cell_inside():
    from plumetools.plateugf import spherefields as sf
    centres = np.array([[2.0, 0.5, 0.5]])                    # one 4 x 1 x 1 cell
    got = sf.sample(centres, np.array([4.0]), {"f": np.array([7.0])},
                    np.array([[3.9, 0.5, 0.5], [20.0, 0.5, 0.5]]))
    assert got["f"][0] == 7.0                                # inside the long cell
    assert np.isnan(got["f"][1])                             # far outside


def test_cold_cells_masked():
    from plumetools.plateugf import spherefields as sf
    data = {"C": np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]), "V": np.ones(2),
            "fields": {"n": np.array([1e20, 1e12]), "U": np.array([[700.0, 0, 0], [500.0, 0, 0]]),
                       "T": np.array([300.0, 0.0]), "Ma": np.array([5.0, 7e7]), "Kn": np.ones(2)}}
    got = sf._at(data, np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]))
    assert got["T"][0] == 300.0 and got["Ma"][0] == 5.0
    assert np.isnan(got["T"][1]) and np.isnan(got["Ma"][1])
    assert got["n"][1] == 1e12


def test_cone_section_points_on_circle():
    from plumetools.plateugf import spherefields as sf
    from tests.unit.test_plateugf_diagplots import _toy_fields
    phi = np.arange(0.0, 91.0, 2.0)
    df = sf.cone_section(_toy_fields(), [1.0, 2.0, 4.0], 30.0, phi, exit_state=_exit())
    assert len(df) == 3 * len(phi)
    assert {"radius", "phi", "n", "U_r", "T", "Ma", "Kn", "n_cai", "U_r_cai", "T_cai", "Ma_cai"} <= set(df)
    for R in (1.0, 2.0, 4.0):
        d = df[df["radius"] == R]
        assert np.isclose(d["n_cai"].iloc[0], d["n_cai"].iloc[-1], rtol=1e-12)


def test_decompose_radial_flow():
    from plumetools.plateugf import spherefields as sf
    p = sf.arc_points(2.0, np.array([30.0]), "z")
    got = sf.decompose(p, 500.0 * p / 2.0)
    assert np.isclose(got["U_r"][0], 500.0)
    assert np.isclose(got["U_theta"][0], 0.0, atol=1e-9)
    assert np.isclose(got["alpha"][0], 0.0, atol=1e-9)
    assert np.isclose(got["U_perp"][0], 500.0 * 0.5)


def test_decompose_tangential_flow():
    from plumetools.plateugf import spherefields as sf
    t = np.radians(30.0)
    p = sf.arc_points(1.0, np.array([30.0]), "y")
    e_theta = np.array([[-np.sin(t), np.cos(t), 0.0]])
    got = sf.decompose(p, 100.0 * e_theta)
    assert np.isclose(got["U_theta"][0], 100.0)
    assert np.isclose(got["alpha"][0], 90.0)
    assert np.isclose(got["U_r"][0], 0.0, atol=1e-9)


def test_decompose_on_axis_nan():
    from plumetools.plateugf import spherefields as sf
    got = sf.decompose(np.array([[1.0, 0.0, 0.0]]), np.array([[500.0, 10.0, 0.0]]))
    assert np.isnan(got["U_theta"][0]) and np.isnan(got["alpha"][0])
    assert np.isclose(got["U_perp"][0], 10.0) and np.isclose(got["U_r"][0], 500.0)


def test_cai_flow_nearly_radial():
    from plumetools.plateugf import spherefields as sf
    got = sf.cai_at(sf.arc_points(4.0, np.arange(1.0, 61.0, 5.0), "y"), _exit())
    assert np.all(np.abs(got["alpha"]) < 5.0)
    assert {"U_theta", "U_perp"} <= set(got)


def test_profiles_carry_new_fields():
    from plumetools.plateugf import spherefields as sf
    from tests.unit.test_plateugf_diagplots import _toy_fields
    df = sf.sphere_profiles(None, [1.0], sf.theta_centres(18), exit_state=_exit(), data=_toy_fields())
    assert {"U_theta", "U_perp", "alpha", "U_theta_cai", "U_perp_cai", "alpha_cai"} <= set(df)
    assert [k for k, _, _ in sf.FIELDS] == ["n", "U_r", "U_theta", "U_perp", "alpha", "T", "Ma", "Kn"]


PLATE = (5.0, 5.25, 17.07, 5.94)


def test_ray_end_hits_plate():
    from plumetools.plateugf import spherefields as sf
    assert sf.ray_end(40.0, "y", PLATE, 25.0) == pytest.approx(5.0 / np.cos(np.radians(40.0)))


def test_ray_end_misses_plate():
    from plumetools.plateugf import spherefields as sf
    assert sf.ray_end(60.0, "z", PLATE, 25.0) == 25.0          # 5 tan 60 = 8.7 > 5.94


def test_ray_end_no_plate():
    from plumetools.plateugf import spherefields as sf
    assert sf.ray_end(10.0, "y", None, 25.0) == 25.0


def test_ray_profiles_columns_and_cut():
    from plumetools.plateugf import spherefields as sf
    from tests.unit.test_plateugf_diagplots import _toy_fields
    df = sf.ray_profiles(_toy_fields(), (5.0, 40.0), exit_state=_exit(), plate=(3.0, 3.25, 17.07, 5.94),
                         r_max=25.0, n_points=50)
    assert {"theta", "plane", "R", "U_theta", "alpha", "n_cai", "alpha_cai"} <= set(df)
    for (theta, plane), d in df.groupby(["theta", "plane"]):
        assert np.all(np.diff(d["R"]) > 0)
        assert d["R"].max() <= sf.ray_end(theta, plane, (3.0, 3.25, 17.07, 5.94), 25.0) + 1e-9
        assert np.isfinite(d["n"].iloc[-1])                    # off-mesh tail dropped
        assert d["R"].min() == pytest.approx(0.25)


def test_ray_radial_flow_alpha_zero():
    from plumetools.plateugf import spherefields as sf
    from tests.unit.test_plateugf_diagplots import _toy_fields
    df = sf.ray_profiles(_toy_fields(), (20.0,), exit_state=_exit(), plate=None, r_max=25.0, n_points=60)
    far = df[df["R"] >= 3.0]
    assert len(far) and np.nanmax(np.abs(far["alpha"])) < 10.0
