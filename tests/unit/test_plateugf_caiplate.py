"""Collisionless plate loads from Cai's exit Maxwellian (spec §9)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from plumetools.cai2012 import analytical
from plumetools.plateugf import caiplate

K = 1.380649e-23
M = 6.63e-26
T0 = 300.0
S0 = 2.0
R = 0.1
N0 = 6.62e16
VP = math.sqrt(2 * K * T0 / M)           # most probable speed
U0 = S0 * VP


def _moments(points):
    return caiplate.moments(np.asarray(points, float), radius_m=R, number_density=N0,
                            speed=U0, temperature_K=T0, mass_kg=M)


def test_density_matches_cai_free_plume():
    pts = np.array([[1.0, 0.3, 0.0], [5.0, 2.0, 1.0], [2.0, 0.0, 0.0],
                    [10.0, 4.0, 3.0], [0.5, 0.2, 0.1], [20.0, 5.0, 0.0]])
    n = _moments(pts)["n"] / N0
    expected = analytical.density_ratio(pts[:, 0], pts[:, 1], pts[:, 2], R, S0)
    assert n == pytest.approx(expected, rel=2e-3)


def test_axial_speed_matches_cai_centreline():
    x = np.array([2.0, 5.0, 10.0])
    m = _moments(np.column_stack([x, np.zeros(3), np.zeros(3)]))
    speed_ratio = m["flux"] / m["n"] / VP
    assert speed_ratio == pytest.approx(analytical.centerline_axial_speed_ratio(x, R, S0), rel=2e-3)


def test_far_field_pressure_falls_as_inverse_square():
    loads = caiplate.plate_loads(np.array([[20.0, 0, 0], [40.0, 0, 0]]), radius_m=R,
                                 number_density=N0, speed=U0, temperature_K=T0,
                                 mass_kg=M, wall_temperature_K=300.0)
    assert loads.pressure[1] / loads.pressure[0] == pytest.approx(0.25, rel=0.03)
    assert np.all(loads.pressure > 0) and np.all(loads.heat_flux > 0)


def test_shear_is_zero_on_axis_and_points_outward():
    loads = caiplate.plate_loads(np.array([[5.0, 0, 0], [5.0, 1.0, 0], [5.0, 0, 2.0]]),
                                 radius_m=R, number_density=N0, speed=U0,
                                 temperature_K=T0, mass_kg=M, wall_temperature_K=300.0)
    assert abs(loads.shear[0]).max() < 1e-6 * loads.pressure[0]
    assert loads.shear[1, 0] > 0 and abs(loads.shear[1, 1]) < 1e-9 * loads.shear[1, 0]
    assert loads.shear[2, 1] > 0 and abs(loads.shear[2, 0]) < 1e-9 * loads.shear[2, 1]


def test_diffuse_reemission_adds_to_the_incident_pressure():
    loads = caiplate.plate_loads(np.array([[5.0, 0, 0]]), radius_m=R, number_density=N0,
                                 speed=U0, temperature_K=T0, mass_kg=M, wall_temperature_K=300.0)
    m = _moments([[5.0, 0, 0]])
    reemitted = M * m["flux"][0] * math.sqrt(math.pi * K * 300.0 / (2 * M))
    assert loads.pressure[0] == pytest.approx(m["pxx"][0] + reemitted, rel=1e-12)
    assert loads.heat_flux[0] == pytest.approx(m["energy"][0] - 2 * K * 300.0 * m["flux"][0], rel=1e-12)


# --- diagnostics extensions (plate-diagnostics spec §5) --------------------- #

EXIT = dict(radius_m=R, number_density=N0, speed=U0, temperature_K=T0, mass_kg=M)


def test_flux_vector_x_matches_moments():
    pts = np.array([[1.0, 0.3, 0.0], [5.0, 2.0, 1.0], [2.0, 0.0, 0.0], [0.4, 0.5, -0.2]])
    vec = caiplate.flux_vector(pts, **EXIT)
    assert vec.shape == (4, 3)
    assert np.allclose(vec[:, 0], _moments(pts)["flux"], rtol=1e-10)
    assert vec[2, 1] == pytest.approx(0.0, abs=1e-9 * vec[2, 0])      # on axis: no transverse flux
    assert vec[1, 1] > 0 and vec[1, 2] > 0 and vec[3, 2] < 0           # points away from the axis


def test_far_field_mass_conservation():
    theta = np.linspace(0.0, 90.0, 721)
    flux = caiplate.sphere_mass_flux(20.0, theta, **EXIT)
    t = np.radians(theta)
    total = np.trapezoid(flux * 2.0 * math.pi * 20.0 ** 2 * np.sin(t), t)
    assert total == pytest.approx(caiplate.injected_mass_rate(**EXIT), rel=5e-3)
    assert flux[-1] == 0.0                                              # theta = 90: the exit plane


def test_injected_mass_rate_closed_form():
    s = S0
    gamma = N0 * VP / (2 * math.sqrt(math.pi)) * (math.exp(-s * s) + math.sqrt(math.pi) * s * (1 + math.erf(s)))
    assert caiplate.injected_mass_rate(**EXIT) == pytest.approx(gamma * M * math.pi * R * R, rel=1e-12)


def test_plate_heat_matches_plate_loads():
    pts = np.column_stack([np.full(10, 5.0), np.linspace(0, 8, 10), np.linspace(0, 3, 10)])
    arrivals = caiplate.plate_arrivals(pts, wall_temperature_K=300.0, **EXIT)
    loads = caiplate.plate_loads(pts, wall_temperature_K=300.0, **EXIT)
    net = arrivals["incident_energy_flux"] - arrivals["reflected_energy_flux"]
    assert np.allclose(net, loads.heat_flux, rtol=1e-8)
    assert np.allclose(arrivals["mass_flux"], M * loads.flux, rtol=1e-12)
