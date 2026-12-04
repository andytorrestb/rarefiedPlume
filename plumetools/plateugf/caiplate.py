r"""Collisionless loads on a plate normal to Cai's plume (spec §9).

Cai's model: the exit disk ``r <= R`` at ``x = 0`` emits a uniform drifting
Maxwellian (``n0``, ``U0`` along +x, ``T0``) into vacuum, with no collisions. A
point ``P`` then sees, along each direction ``e`` that points back onto the disk,
the exit distribution itself, and nothing along any other direction. With
``beta = m / (2 k T0)`` and ``mu = e_x``,

.. math::

    \langle Q \rangle(P) = n_0 (\beta/\pi)^{3/2}
        \int_{disk} \frac{\mu\, dA}{r^2}\; Q(e)\, M_k(\mu),
    \qquad
    M_k(\mu) = \int_0^\infty c^k e^{-\beta (c^2 - 2 c U_0 \mu + U_0^2)}\, dc ,

so the density is ``k = 2`` with ``Q = 1``, the +x number flux ``k = 3`` with
``Q = mu``, the momentum fluxes ``k = 4`` with ``Q = m mu e_i``, and the energy
flux ``k = 5`` with ``Q = m mu / 2``. Every molecule that reaches a plate at
``x > 0`` moves in +x, so these are the INCIDENT fluxes on its upstream face.

A fully diffuse wall at ``T_w`` re-emits the incident number flux ``Gamma`` as
a half-range Maxwellian, which pushes back with ``m Gamma sqrt(pi k T_w/2m)``,
carries no tangential momentum and takes ``2 k T_w`` per molecule away::

    p   = Pi_xx + m Gamma sqrt(pi k T_w / (2 m))
    tau = (Pi_xy, Pi_xz)
    q   = E - 2 k T_w Gamma

This module integrates the disk numerically (Gauss-Legendre in radius, the
midpoint rule in angle) rather than transcribing Cai and He's closed forms; the
density it gives is held to :func:`plumetools.cai2012.analytical.density_ratio`
by the tests. Gas reflected off the plate never returns to it here: that is the
collisionless limit, which the simulation should approach at large Kn_e.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BOLTZMANN_J_PER_K = 1.380649e-23
_MU = np.linspace(0.0, 1.0, 4001)


def _radial_table(s: float) -> dict:
    """``M_k(mu) beta^{(k+1)/2}`` for k = 2..5, tabulated on ``_MU``; ``s = sqrt(beta) U0``."""
    t = np.linspace(0.0, s + 12.0, 6000)[None, :]
    mu = _MU[:, None]
    weight = np.exp(-(t * t - 2.0 * t * s * mu + s * s))
    return {k: np.trapezoid(t ** k * weight, t, axis=1) for k in (2, 3, 4, 5)}


def _disk(radius_m: float, n_radial: int, n_azimuthal: int):
    nodes, weights = np.polynomial.legendre.leggauss(int(n_radial))
    rho = 0.5 * radius_m * (nodes + 1.0)
    w_rho = 0.5 * radius_m * weights * rho
    phi = (np.arange(int(n_azimuthal)) + 0.5) * 2.0 * math.pi / n_azimuthal
    w_phi = np.full(int(n_azimuthal), 2.0 * math.pi / n_azimuthal)
    qy = (rho[:, None] * np.cos(phi)[None, :]).ravel()
    qz = (rho[:, None] * np.sin(phi)[None, :]).ravel()
    return qy, qz, (w_rho[:, None] * w_phi[None, :]).ravel()


def moments(points: np.ndarray, *, radius_m: float, number_density: float, speed: float,
            temperature_K: float, mass_kg: float, n_radial: int = 48,
            n_azimuthal: int = 96) -> dict:
    """``n``, ``flux`` (+x number flux), ``pxx``, ``pxy``, ``pxz`` (momentum
    fluxes, Pa) and ``energy`` (W/m^2) of the incident gas at ``points`` (n, 3)."""
    points = np.atleast_2d(np.asarray(points, float))
    if np.any(points[:, 0] <= 0.0):
        raise ValueError("every point must lie downstream of the exit plane (x > 0)")
    beta = mass_kg / (2.0 * BOLTZMANN_J_PER_K * temperature_K)
    table = _radial_table(math.sqrt(beta) * speed)
    pref = number_density * (beta / math.pi) ** 1.5
    qy, qz, w = _disk(radius_m, n_radial, n_azimuthal)
    out = {key: np.empty(len(points)) for key in ("n", "flux", "pxx", "pxy", "pxz", "energy")}
    chunk = max(1, 4_000_000 // w.size)
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        dx = p[:, 0:1]
        dy = p[:, 1:2] - qy[None, :]
        dz = p[:, 2:3] - qz[None, :]
        r2 = dx * dx + dy * dy + dz * dz
        r = np.sqrt(r2)
        mu, ey, ez = dx / r, dy / r, dz / r
        d_omega = mu * w[None, :] / r2
        m = {k: np.interp(mu, _MU, table[k]) * beta ** (-(k + 1) / 2.0) for k in table}
        sl = slice(start, start + len(p))
        out["n"][sl] = pref * (d_omega * m[2]).sum(axis=1)
        out["flux"][sl] = pref * (d_omega * mu * m[3]).sum(axis=1)
        out["pxx"][sl] = mass_kg * pref * (d_omega * mu * mu * m[4]).sum(axis=1)
        out["pxy"][sl] = mass_kg * pref * (d_omega * mu * ey * m[4]).sum(axis=1)
        out["pxz"][sl] = mass_kg * pref * (d_omega * mu * ez * m[4]).sum(axis=1)
        out["energy"][sl] = 0.5 * mass_kg * pref * (d_omega * mu * m[5]).sum(axis=1)
    return out


@dataclass(frozen=True)
class CaiPlate:
    """Collisionless loads on the upstream face of a diffuse plate, per point."""

    n: np.ndarray
    flux: np.ndarray
    pressure: np.ndarray
    shear: np.ndarray        # (n, 2): the y and z components [Pa]
    heat_flux: np.ndarray

    @property
    def shear_magnitude(self) -> np.ndarray:
        return np.hypot(self.shear[:, 0], self.shear[:, 1])


def plate_loads(points: np.ndarray, *, radius_m: float, number_density: float, speed: float,
                temperature_K: float, mass_kg: float, wall_temperature_K: float,
                n_radial: int = 48, n_azimuthal: int = 96) -> CaiPlate:
    """Collisionless pressure, shear and heat flux at plate points (x = stand-off)."""
    m = moments(points, radius_m=radius_m, number_density=number_density, speed=speed,
                temperature_K=temperature_K, mass_kg=mass_kg,
                n_radial=n_radial, n_azimuthal=n_azimuthal)
    kt = BOLTZMANN_J_PER_K * wall_temperature_K
    reemitted = mass_kg * m["flux"] * math.sqrt(math.pi * kt / (2.0 * mass_kg))
    return CaiPlate(
        n=m["n"], flux=m["flux"],
        pressure=m["pxx"] + reemitted,
        shear=np.column_stack([m["pxy"], m["pxz"]]),
        heat_flux=m["energy"] - 2.0 * kt * m["flux"],
    )


# --------------------------------------------------------------------------- #
# arrivals and the angular mass flux (plate-diagnostics spec §5)
# --------------------------------------------------------------------------- #

def flux_vector(points: np.ndarray, *, radius_m: float, number_density: float, speed: float,
                temperature_K: float, mass_kg: float, n_radial: int = 48,
                n_azimuthal: int = 96) -> np.ndarray:
    """The number-flux VECTOR [1/(m^2 s)] at ``points`` (n, 3), x > 0: the same disk
    integral as :func:`moments`' ``flux``, with ``Q = e`` instead of ``Q = e_x``."""
    points = np.atleast_2d(np.asarray(points, float))
    if np.any(points[:, 0] <= 0.0):
        raise ValueError("every point must lie downstream of the exit plane (x > 0)")
    beta = mass_kg / (2.0 * BOLTZMANN_J_PER_K * temperature_K)
    m3 = _radial_table(math.sqrt(beta) * speed)[3] * beta ** -2.0
    pref = number_density * (beta / math.pi) ** 1.5
    qy, qz, w = _disk(radius_m, n_radial, n_azimuthal)
    out = np.empty((len(points), 3))
    chunk = max(1, 4_000_000 // w.size)
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        dx = p[:, 0:1]
        dy = p[:, 1:2] - qy[None, :]
        dz = p[:, 2:3] - qz[None, :]
        r2 = dx * dx + dy * dy + dz * dz
        r = np.sqrt(r2)
        mu = dx / r
        weight = mu * w[None, :] / r2 * np.interp(mu, _MU, m3)
        out[start:start + len(p)] = pref * np.column_stack(
            [(weight * mu).sum(axis=1), (weight * dy / r).sum(axis=1), (weight * dz / r).sum(axis=1)])
    return out


def sphere_mass_flux(R_m: float, theta_deg, *, mass_kg: float, **exit) -> np.ndarray:
    """Outward radial MASS flux [kg/(m^2 s)] on the sphere of radius ``R_m`` about
    the exit centre, at polar angles ``theta_deg`` from +x (azimuthally symmetric).
    Zero at and beyond 90 degrees: nothing crosses the exit plane backwards."""
    theta = np.radians(np.atleast_1d(np.asarray(theta_deg, float)))
    out = np.zeros(theta.size)
    ahead = np.cos(theta) * R_m > 1e-12 * R_m
    if ahead.any():
        t = theta[ahead]
        normal = np.column_stack([np.cos(t), np.sin(t), np.zeros(t.size)])
        vec = flux_vector(R_m * normal, mass_kg=mass_kg, **exit)
        out[ahead] = mass_kg * np.einsum("ij,ij->i", vec, normal)
    return out


def plate_arrivals(points: np.ndarray, *, wall_temperature_K: float, radius_m: float,
                   number_density: float, speed: float, temperature_K: float,
                   mass_kg: float, n_radial: int = 48, n_azimuthal: int = 96) -> dict:
    """Per point of the upstream face (x = stand-off): the incident ``mass_flux``
    [kg/(m^2 s)], ``incident_energy_flux`` and ``reflected_energy_flux`` [W/m^2]
    (diffuse, full accommodation: ``2 k T_w`` per molecule). Each molecule arrives
    once: in the collisionless limit nothing returns to a flat plate."""
    m = moments(points, radius_m=radius_m, number_density=number_density, speed=speed,
                temperature_K=temperature_K, mass_kg=mass_kg,
                n_radial=n_radial, n_azimuthal=n_azimuthal)
    return {"mass_flux": mass_kg * m["flux"],
            "incident_energy_flux": m["energy"],
            "reflected_energy_flux": 2.0 * BOLTZMANN_J_PER_K * wall_temperature_K * m["flux"]}


def injected_mass_rate(*, radius_m: float, number_density: float, speed: float,
                       temperature_K: float, mass_kg: float) -> float:
    """Mass emitted per second by the exit disk [kg/s]: the one-sided flux of the
    drifting Maxwellian, ``n c_m/(2 sqrt(pi)) [exp(-s^2) + sqrt(pi) s (1 + erf s)]``."""
    c_m = math.sqrt(2.0 * BOLTZMANN_J_PER_K * temperature_K / mass_kg)
    s = speed / c_m
    gamma = number_density * c_m / (2.0 * math.sqrt(math.pi)) * (
        math.exp(-s * s) + math.sqrt(math.pi) * s * (1.0 + math.erf(s)))
    return gamma * mass_kg * math.pi * radius_m * radius_m
