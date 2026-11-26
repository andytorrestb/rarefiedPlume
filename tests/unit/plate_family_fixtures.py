"""Synthetic plate-unigas cases for the plate family comparison tests.

A quarter plate of ``n x n`` uniform upstream faces whose Cai loads come from
:func:`plumetools.plateugf.caiplate.plate_loads` and whose "simulated" loads are
Cai's times ``1 + 0.1 / kn``, so every relative error is known exactly. The lee
face (zero loads) and two edge faces are written too, as ``runPost.sh`` does.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from plumetools.plateugf import caiplate

D_M = 0.2
THICKNESS_M = 0.25
EXIT = dict(radius_m=0.1, number_density=1e18, speed=500.0, temperature_K=300.0,
            mass_kg=6.63e-26, wall_temperature_K=300.0)


def write_case(root: Path, name: str, *, kn: float, zd: float, leg: str = "sampling",
               n: int = 12, cell: float = 0.5, standoff_m: float | None = None,
               jitter: float = 0.0, zero_centre_shear: bool = False) -> Path:
    h = zd * D_M if standoff_m is None else standoff_m
    case = Path(root) / name
    (case / "results").mkdir(parents=True, exist_ok=True)
    c = cell * (np.arange(n) + 0.5)
    y, z = (a.ravel() for a in np.meshgrid(c, c, indexing="ij"))
    rng = np.random.default_rng(0)
    if jitter:
        y = y + rng.uniform(-jitter, jitter, y.size)
        z = z + rng.uniform(-jitter, jitter, z.size)
    area = np.full(y.size, cell * cell)
    cai = caiplate.plate_loads(np.column_stack([np.full(y.size, h), y, z]), **EXIT)
    tau_cai = cai.shear_magnitude.copy()
    if zero_centre_shear:
        tau_cai[np.argmin(np.hypot(y, z))] = 0.0
    f = 1.0 + 0.1 / kn
    p_sim, tau_sim, q_sim = cai.pressure * f, tau_cai * f, cai.heat_flux * f
    pd.DataFrame({"y_m": y, "z_m": z, "area_m2": area,
                  "p_sim_pa": p_sim, "p_cai_pa": cai.pressure,
                  "tau_sim_pa": tau_sim, "tau_cai_pa": tau_cai,
                  "q_sim_w_per_m2": q_sim, "q_cai_w_per_m2": cai.heat_flux}
                 ).to_csv(case / "results" / "cai_comparison.csv", index=False)
    r = np.hypot(y, z)
    up = pd.DataFrame({"x_m": h, "y_m": y, "z_m": z, "area_m2": area, "side": 1,
                       "pressure_pa": p_sim, "shear_pa": tau_sim, "heat_flux_w_per_m2": q_sim,
                       "fD_x_pa": p_sim, "fD_y_pa": tau_sim * y / r, "fD_z_pa": tau_sim * z / r})
    lee = up.assign(x_m=h + THICKNESS_M, side=-1, pressure_pa=0.0, shear_pa=0.0,
                    heat_flux_w_per_m2=0.0, fD_x_pa=0.0, fD_y_pa=0.0, fD_z_pa=0.0)
    edge = lee.iloc[:2].assign(x_m=h + 0.5 * THICKNESS_M, side=0)
    loads = pd.concat([lee, edge, up], ignore_index=True)
    loads.to_csv(case / "results" / "plate_loads.csv", index=False)
    (case / "results" / "plate_summary.yaml").write_text(yaml.safe_dump({
        "time": "1.0", "symmetry_multiplicity": 4,
        "force_on_plate_n": [float(4 * (loads.fD_x_pa * loads.area_m2).sum()), 0.0, 0.0],
        "heat_load_w": float(4 * (loads.heat_flux_w_per_m2 * loads.area_m2).sum())}))
    (case / "results" / "cai_comparison.yaml").write_text(
        yaml.safe_dump({"time": "1.0", "leg": leg, "faces": int(y.size)}))
    (case / "case.yaml").write_text(yaml.safe_dump({
        "meta": {"case_name": name, "knudsen": float(kn)},
        "nozzle": {"exit_diameter_m": D_M},
        "plate": {"standoff_m": float(h), "size_y_m": 2 * n * cell, "size_z_m": 2 * n * cell,
                  "temperature_K": 300.0, "thickness_m": THICKNESS_M}}))
    return case


def build_tables(root: Path, specs) -> tuple:
    """Synthetic cases for ``(kn, zd)`` pairs, discovered and tabled in
    ``familyplots.draw_all`` order: lines, faces, totals, integrated, moments."""
    from plumetools.plateugf import family
    cases_dir = Path(root) / "C"
    for kn, zd in specs:
        write_case(cases_dir, f"Kn{kn:g}_zD{zd:g}".replace(".", "p"), kn=kn, zd=zd,
                   leg="startup" if kn < 0.5 else "sampling")
    cases, _ = family.discover_cases(cases_dir)
    lines = pd.concat([family.line_table(c, ln) for c in cases for ln in family.LINES],
                      ignore_index=True)
    faces = pd.concat([family.face_table(c) for c in cases], ignore_index=True)
    pivots = family.load_pivots(Path(root) / "pivots.yaml")
    return (lines, faces, family.totals_table(cases), family.integrated_table(cases),
            family.moment_table(cases, pivots))
