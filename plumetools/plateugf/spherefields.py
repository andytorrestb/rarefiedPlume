"""The averaged flow fields on the plate-diagnostics spheres, beside Cai.

The angular tally (:func:`plumetools.plateugf.diagnostics.angular`) counts the mass
crossing spheres of radius R around the nozzle exit centre. This module reads what
the gas is doing on the same spheres: the sampling-window cell averages
(``rhoN``, ``UMean``, ``translationalT``, ``Ma`` of the mean field, and ``KnGLL``)
at points on each sphere, taken from the cell whose centre is nearest (no
interpolation, as :mod:`plumetools.plateugf.viz` draws them). A point farther from
that centre than √3 × the cell's size is outside the mesh (inside the plate, past a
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
          ("U_theta", r"$U_\theta$ [m/s]", False), ("U_perp", r"$U_\perp$ [m/s]", False),
          ("alpha", r"$\alpha$ [deg]", False),
          ("T", "$T_{tr}$ [K]", False), ("Ma", "Ma", False), ("Kn", "Kn$_{GLL}$", True))

#: Sampled keys written per point (sim) and with Cai (all but Kn).
SIM_KEYS = tuple(k for k, _, _ in FIELDS)
CAI_KEYS = tuple(k for k in SIM_KEYS if k != "Kn")


#: Below this translational temperature a cell held too few parcels for a
#: velocity variance: its T and Ma are noise (Ma ~ 1e8) and read NaN.
T_MIN_K = 1.0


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


def decompose(points: np.ndarray, velocity: np.ndarray) -> dict:
    """The velocity at points on a sphere about the origin, split into U_r (outward),
    U_theta (along the sphere, positive away from the x axis), U_perp (perpendicular
    to the x axis, sqrt(U_y^2 + U_z^2)) and the flow angle alpha = atan2(U_theta, U_r)
    in degrees: 0 for straight flight from the nozzle. On the axis U_theta and alpha
    are undefined (NaN)."""
    p = np.asarray(points, float)
    u = np.asarray(velocity, float)
    r = np.linalg.norm(p, axis=-1)
    rho = np.hypot(p[..., 1], p[..., 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        e_theta = np.stack([-rho / r, p[..., 0] * p[..., 1] / (r * rho),
                            p[..., 0] * p[..., 2] / (r * rho)], axis=-1)
        u_r = np.einsum("...i,...i->...", u, p) / r
        u_theta = np.where(rho > 0, np.einsum("...i,...i->...", u, e_theta), np.nan)
        alpha = np.degrees(np.arctan2(u_theta, u_r))
    return {"U_r": u_r, "U_theta": u_theta, "U_perp": np.hypot(u[..., 1], u[..., 2]), "alpha": alpha}


def sample(centres: np.ndarray, volumes: np.ndarray, fields: dict, points: np.ndarray) -> dict:
    """Each field's value in the cell whose centre is nearest each point (NaN when
    that centre is farther than sqrt(3) cbrt(V), a half-diagonal bound that also
    holds in stretched cells: the point is off the mesh)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, float)
    flat = points.reshape(-1, 3)
    dist, cell = cKDTree(np.asarray(centres, float)).query(flat)
    off = dist > np.sqrt(3.0) * np.cbrt(np.asarray(volumes, float))[cell]
    out = {}
    for key, values in fields.items():
        values = np.asarray(values, float)
        got = values[cell].astype(float)
        got[off] = np.nan
        out[key] = got.reshape(points.shape[:-1] + values.shape[1:])
    return out


def cai_at(points: np.ndarray, exit_state) -> dict:
    """Cai's number density, velocity (as :func:`decompose`), temperature and Mach number at ``points``."""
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
            **decompose(points, u),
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
    got.update(decompose(points, got.pop("U")))
    cold = ~(got["T"] >= T_MIN_K)
    got["T"] = np.where(cold, np.nan, got["T"])
    got["Ma"] = np.where(cold, np.nan, got["Ma"])
    return got


def theta_centres(n_theta: int = 90, theta_max_deg: float = 90.0) -> np.ndarray:
    """The angular tally's bin centres."""
    return (np.arange(n_theta) + 0.5) * theta_max_deg / n_theta


def exit_state_of(case_dir: Path):
    """The exit state Cai's solution starts from (case.yaml)."""
    from plumetools.nozzleplume import exitstate
    from plumetools.nozzleplume.config import load_case_config
    return exitstate.from_config(load_case_config(Path(case_dir)))


def sphere_profiles(case_dir: Path, radii, theta_deg: np.ndarray, *, exit_state=None,
                    data: dict | None = None) -> pd.DataFrame:
    """Fields along the arcs of every radius in both symmetry planes, with Cai."""
    data = data or read_fields(case_dir)
    exit_state = exit_state or exit_state_of(case_dir)
    rows = []
    for radius in radii:
        for plane in ("y", "z"):
            points = arc_points(float(radius), theta_deg, plane)
            sim, cai = _at(data, points), cai_at(points, exit_state)
            frame = pd.DataFrame({"radius": float(radius), "plane": plane, "theta": theta_deg,
                                  **{k: sim[k] for k in SIM_KEYS},
                                  **{f"{k}_cai": cai[k] for k in CAI_KEYS}})
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def sphere_map(case_dir: Path, radius: float, theta_deg: np.ndarray, phi_deg: np.ndarray, *,
               data: dict | None = None) -> dict:
    """Fields on a θ × φ grid of one sphere: 2-D arrays (nθ, nφ) per field."""
    data = data or read_fields(case_dir)
    got = _at(data, map_points(float(radius), theta_deg, phi_deg))
    return {"theta": np.asarray(theta_deg, float), "phi": np.asarray(phi_deg, float), **got}


def cone_section(data: dict, radii, theta_deg: float, phi_deg: np.ndarray, *,
                 exit_state) -> pd.DataFrame:
    """Fields on the circles a cone of half-angle ``theta_deg`` about the nozzle
    axis cuts on each sphere (radius R sin θ, at x = R cos θ), over azimuth φ of the
    modelled quarter, with Cai at the same points (constant in φ)."""
    phi_deg = np.asarray(phi_deg, float)
    rows = []
    for radius in radii:
        points = map_points(float(radius), np.array([float(theta_deg)]), phi_deg)[0]
        sim, cai = _at(data, points), cai_at(points, exit_state)
        rows.append(pd.DataFrame({"radius": float(radius), "phi": phi_deg,
                                  **{k: sim[k] for k in SIM_KEYS},
                                  **{f"{k}_cai": cai[k] for k in CAI_KEYS}}))
    return pd.concat(rows, ignore_index=True)


#: Default rays [deg from the nozzle axis].
RAY_THETAS = (5.0, 10.0, 20.0, 40.0, 60.0, 80.0)
#: Rays start here [m]: 2.5 nozzle radii, clear of the exit plane.
RAY_R0 = 0.25


def ray_direction(theta_deg: float, plane: str) -> np.ndarray:
    """Unit vector of a ray at ``theta_deg`` from the x axis in symmetry plane ``plane``."""
    return arc_points(1.0, np.array([float(theta_deg)]), plane)[0]


def ray_end(theta_deg: float, plane: str, plate: tuple | None, r_max: float) -> float:
    """Where the ray stops: the plate's upstream face if the ray meets it there
    (lateral position within the plate half-size of that plane), else ``r_max``.
    ``plate`` = (x_face, x_back, half_y, half_z)."""
    if not plate:
        return float(r_max)
    x_face, _, half_y, half_z = plate
    t = np.radians(float(theta_deg))
    if np.cos(t) <= 0:
        return float(r_max)
    lateral = x_face * np.tan(t)
    half = half_y if plane == "y" else half_z
    return float(min(x_face / np.cos(t), r_max)) if lateral <= half else float(r_max)


def ray_profiles(data: dict, thetas, *, exit_state, plate: tuple | None, r_max: float = 25.0,
                 n_points: int = 200) -> pd.DataFrame:
    """Fields along rays from the nozzle exit centre at each θ in both symmetry
    planes, log-spaced in R from :data:`RAY_R0` to :func:`ray_end`, with Cai at the
    same points. The off-mesh tail (past the domain) is dropped; NaN inside the
    mesh (cold cells) stays."""
    rows = []
    for theta in thetas:
        for plane in ("y", "z"):
            r = np.geomspace(RAY_R0, ray_end(theta, plane, plate, r_max), n_points)
            points = r[:, None] * ray_direction(theta, plane)[None, :]
            sim, cai = _at(data, points), cai_at(points, exit_state)
            frame = pd.DataFrame({"theta": float(theta), "plane": plane, "R": r,
                                  **{k: sim[k] for k in SIM_KEYS},
                                  **{f"{k}_cai": cai[k] for k in CAI_KEYS}})
            on = np.flatnonzero(np.isfinite(frame["n"].to_numpy()))
            rows.append(frame.iloc[: on[-1] + 1] if on.size else frame.iloc[:0])
    return pd.concat(rows, ignore_index=True)


def _at_theta(df: pd.DataFrame, theta: float, column: str) -> float:
    if not np.isfinite(theta) or df.empty:
        return float("nan")
    return float(np.interp(theta, df["theta"], df[column], left=np.nan, right=np.nan))


def collect(free_dir: Path, plate_dir: Path, radii, theta_deg: np.ndarray, *,
            angular_free: dict | None = None, map_radius: float | None = None,
            phi_deg: np.ndarray | None = None, cone_theta: float = 30.0,
            plate: tuple | None = None, ray_thetas=RAY_THETAS) -> dict:
    """Everything the sphere figures and ``summary.json["sphere_fields"]`` need, for
    the free twin and the plate case (same points, Cai from the free twin's exit)."""
    free_data, plate_data = read_fields(free_dir), read_fields(plate_dir)
    exit_state = exit_state_of(free_dir)
    profiles = {name: sphere_profiles(d, radii, theta_deg, exit_state=exit_state, data=data)
                for name, d, data in (("free", free_dir, free_data), ("plate", plate_dir, plate_data))}
    map_radius = float(max(radii)) if map_radius is None else float(map_radius)
    phi_deg = np.arange(0.0, 90.0 + 1e-9, 2.0) if phi_deg is None else phi_deg
    maps = {name: sphere_map(d, map_radius, theta_deg, phi_deg, data=data)
            for name, d, data in (("free", free_dir, free_data), ("plate", plate_dir, plate_data))}
    maps_all = {name: {float(R): sphere_map(d, float(R), theta_deg, phi_deg, data=data) for R in radii}
                for name, d, data in (("free", free_dir, free_data), ("plate", plate_dir, plate_data))}
    # both cases on the plate case's rays: the free twin is cut where the plate is
    rays = {name: ray_profiles(data, ray_thetas, exit_state=exit_state, plate=plate)
            for name, data in (("free", free_data), ("plate", plate_data))}
    cone = {"theta": float(cone_theta),
            **{name: cone_section(data, radii, cone_theta, phi_deg, exit_state=exit_state)
               for name, data in (("free", free_data), ("plate", plate_data))}}
    summary = {}
    for name, df in profiles.items():
        summary[name] = {}
        for radius in radii:
            key = f"{float(radius):g}"
            ang = (angular_free or {}).get(key) or {}
            per = {}
            for plane in ("y", "z"):
                d = df[(df["radius"] == float(radius)) & (df["plane"] == plane)]
                f = profiles["free"][(profiles["free"]["radius"] == float(radius))
                                     & (profiles["free"]["plane"] == plane)]
                t50, t90 = ang.get("theta50", np.nan), ang.get("theta90", np.nan)
                per[plane] = {
                    "axis": {k: float(d[k].iloc[0]) if len(d) else float("nan") for k in ("n", "T", "U_r")},
                    "theta50": {k: _at_theta(d, t50, k) for k in ("n", "T", "U_r")},
                    "n_over_free_theta90": _at_theta(d, t90, "n") / _at_theta(f, t90, "n")
                    if len(f) else float("nan")}
            summary[name][key] = per
    return {"profiles": profiles, "maps": maps, "map_radius": map_radius, "cone": cone,
            "maps_all": maps_all, "rays": rays,
            "data": {"free": free_data, "plate": plate_data},
            "n0": float(exit_state.number_density_per_m3),
            "nozzle_radius": 0.5 * float(exit_state.diameter_m), "summary": summary}
