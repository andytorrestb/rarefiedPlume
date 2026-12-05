"""The averaged flow fields on the plate-diagnostics spheres, beside Cai.

The angular tally (:func:`plumetools.plateugf.diagnostics.angular`) counts the mass
crossing spheres of radius R around the nozzle exit centre. This module reads what
the gas is doing on the same spheres: the sampling-window cell averages
(``rhoN``, ``UMean``, ``translationalT``, ``Ma`` of the mean field, and ``KnGLL``)
at points on each sphere, taken from the cell whose centre is nearest (no
interpolation, as :mod:`plumetools.plateugf.viz` draws them). A point farther from
that centre than the cell's size is outside the mesh (inside the plate, past a
boundary) and reads NaN.

Two layouts:

* arcs -- θ from the axis in one symmetry plane: ``"y"`` is the plane z = 0
  (points (R cos θ, R sin θ, 0)), ``"z"`` the plane y = 0;
* maps -- θ × azimuth φ over the modelled quarter, φ from +y (0°) to +z (90°).

Cai's collisionless solution at the same points comes from
:func:`plumetools.cai2012.analytical.moments`; it has no Knudsen number.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

K_B = 1.380649e-23

#: Fields drawn, in this order: key, label, log axis.
FIELDS = (("n", "n [m$^{-3}$]", True), ("U_r", "$U_r$ [m/s]", False),
          ("T", "$T_{tr}$ [K]", False), ("Ma", "Ma", False), ("Kn", "Kn$_{GLL}$", True))


class FieldsMissing(FileNotFoundError):
    """No time directory holds the cell centres and volumes (C, V)."""


def arc_points(radius: float, theta_deg: np.ndarray, plane: str) -> np.ndarray:
    """Points on the sphere at polar angles ``theta_deg`` in symmetry plane ``plane``."""
    t = np.radians(np.asarray(theta_deg, float))
    zero = np.zeros_like(t)
    if plane == "y":
        return radius * np.stack([np.cos(t), np.sin(t), zero], axis=1)
    if plane == "z":
        return radius * np.stack([np.cos(t), zero, np.sin(t)], axis=1)
    raise ValueError(f"plane must be 'y' or 'z', not {plane!r}")


def map_points(radius: float, theta_deg: np.ndarray, phi_deg: np.ndarray) -> np.ndarray:
    """Points on the sphere on a θ × φ grid, shape (nθ, nφ, 3)."""
    t = np.radians(np.asarray(theta_deg, float))[:, None]
    f = np.radians(np.asarray(phi_deg, float))[None, :]
    return radius * np.stack([np.cos(t) + 0 * f, np.sin(t) * np.cos(f), np.sin(t) * np.sin(f)],
                             axis=-1)


def radial(points: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Velocity component along the outward radius from the origin."""
    points = np.asarray(points, float)
    return np.einsum("...i,...i->...", velocity, points) / np.linalg.norm(points, axis=-1)


def sample(centres: np.ndarray, volumes: np.ndarray, fields: dict, points: np.ndarray) -> dict:
    """Each field's value in the cell whose centre is nearest each point (NaN when
    that centre is farther than the cell size cbrt(V): the point is off the mesh)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, float)
    flat = points.reshape(-1, 3)
    dist, cell = cKDTree(np.asarray(centres, float)).query(flat)
    off = dist > np.cbrt(np.asarray(volumes, float))[cell]
    out = {}
    for key, values in fields.items():
        values = np.asarray(values, float)
        got = values[cell].astype(float)
        got[off] = np.nan
        out[key] = got.reshape(points.shape[:-1] + values.shape[1:])
    return out


def cai_at(points: np.ndarray, exit_state) -> dict:
    """Cai's number density, radial velocity, temperature and Mach number at ``points``."""
    from plumetools.cai2012 import analytical
    points = np.asarray(points, float)
    sp = exit_state.species
    t0 = exit_state.temperature_K
    beta0 = sp.mass_kg / (2.0 * K_B * t0)
    s0 = exit_state.speed_m_per_s * np.sqrt(beta0)
    m = analytical.moments(points[..., 0], points[..., 1], points[..., 2],
                           0.5 * exit_state.diameter_m, s0)
    u = np.asarray(m["U_sqrt_beta0"]) / np.sqrt(beta0)
    temperature = np.asarray(m["T_over_T0"]) * t0
    zeta = sp.internal_degrees_of_freedom
    gamma = (5.0 + zeta) / (3.0 + zeta)
    sound = np.sqrt(gamma * K_B * np.maximum(temperature, 0.0) / sp.mass_kg)
    return {"n": np.asarray(m["n_over_n0"]) * exit_state.number_density_per_m3,
            "U_r": radial(points, u),
            "T": temperature,
            "Ma": np.linalg.norm(u, axis=-1) / np.where(sound > 0, sound, np.nan)}


def field_time(case_dir: Path) -> str:
    """The newest time directory holding the cell centres and volumes."""
    from plumetools.plateugf.post import _times
    case_dir = Path(case_dir)
    held = [name for _, name in _times(case_dir)
            if (case_dir / name / "C").is_file() and (case_dir / name / "V").is_file()]
    if not held:
        raise FieldsMissing(f"{case_dir}: no time with C and V: run 'postProcess -func "
                            f"writeCellCentres' and '-func writeCellVolumes' (runCompare.sh does)")
    return held[-1]


def read_fields(case_dir: Path, time: str | None = None) -> dict:
    """Cell centres, volumes and the sampled fields (cell values) at ``time``."""
    from plumetools.cai2012ugf.settings import load_settings
    from plumetools.foamio.volfield import read_internal_field
    case_dir = Path(case_dir)
    time = time or field_time(case_dir)
    t = case_dir / time
    mean = load_settings(case_dir).fields.mean_field

    def scalar(name):
        return np.asarray(read_internal_field(t / name), float).ravel()

    return {"time": time,
            "C": np.asarray(read_internal_field(t / "C"), float).reshape(-1, 3),
            "V": scalar("V"),
            "fields": {"n": scalar(f"rhoN_{mean}"),
                       "U": np.asarray(read_internal_field(t / f"UMean_{mean}"), float).reshape(-1, 3),
                       "T": scalar(f"translationalT_{mean}"),
                       "Ma": scalar(f"Ma_{mean}"),
                       "Kn": scalar("KnGLL")}}


def _at(data: dict, points: np.ndarray) -> dict:
    got = sample(data["C"], data["V"], data["fields"], points)
    got["U_r"] = radial(points, got.pop("U"))
    return got


def theta_centres(n_theta: int = 90, theta_max_deg: float = 90.0) -> np.ndarray:
    """The angular tally's bin centres."""
    return (np.arange(n_theta) + 0.5) * theta_max_deg / n_theta


def sphere_profiles(case_dir: Path, radii, theta_deg: np.ndarray, *, exit_state=None,
                    data: dict | None = None) -> pd.DataFrame:
    """Fields along the arcs of every radius in both symmetry planes, with Cai."""
    from plumetools.nozzleplume import exitstate
    from plumetools.nozzleplume.config import load_case_config
    data = data or read_fields(case_dir)
    exit_state = exit_state or exitstate.from_config(load_case_config(Path(case_dir)))
    rows = []
    for radius in radii:
        for plane in ("y", "z"):
            points = arc_points(float(radius), theta_deg, plane)
            sim, cai = _at(data, points), cai_at(points, exit_state)
            frame = pd.DataFrame({"radius": float(radius), "plane": plane, "theta": theta_deg,
                                  **{k: sim[k] for k in ("n", "U_r", "T", "Ma", "Kn")},
                                  **{f"{k}_cai": cai[k] for k in ("n", "U_r", "T", "Ma")}})
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def sphere_map(case_dir: Path, radius: float, theta_deg: np.ndarray, phi_deg: np.ndarray, *,
               data: dict | None = None) -> dict:
    """Fields on a θ × φ grid of one sphere: 2-D arrays (nθ, nφ) per field."""
    data = data or read_fields(case_dir)
    got = _at(data, map_points(float(radius), theta_deg, phi_deg))
    return {"theta": np.asarray(theta_deg, float), "phi": np.asarray(phi_deg, float), **got}
