"""Family-level comparison of the cai2012-unigas sweep with Cai's solution.

Plan: docs/superpowers/plans/2026-11-25-cai-ugf-family-comparison.md.
The fixtures write synthetic per-case results with the real column names:
simulation = 1.1 x Cai everywhere, so every valid relative error is +0.1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from plumetools.cai2012ext import comparison
from plumetools.cai2012ugf import family

RATIO = 1.1
PLANE_Q = {"n_over_n0": 1.0, "ux": 2.0, "ur": 0.5, "uphi": 0.0, "uR": 2.0,
           "T_over_T0": 0.5, "p_over_p0": 0.5}


def _cai_density(x, z):
    return 1.0 / (1.0 + x ** 2 + z ** 2)


def _plane_frame(x_centres, z_centres) -> pd.DataFrame:
    xx, zz = np.meshgrid(x_centres, z_centres, indexing="ij")
    x, z = xx.ravel(), zz.ravel()
    shape = _cai_density(x, z)
    frame = {"x_over_D": x, "z_over_D": z, "normal_m": 0.0,
             "nozzle_lip_zone": 0, "occupied": 1}
    for name, level in PLANE_Q.items():
        cai = level * shape if name != "uphi" else np.zeros_like(x)
        frame[f"{name}_analytical"] = cai
        frame[name] = RATIO * cai
    return pd.DataFrame(frame)


def uniform_plane(z_max: float = 5.0, dx: float = 0.1) -> pd.DataFrame:
    """0.1 D cells, x in (0, 10), z in (-z_max, z_max)."""
    x = np.arange(dx / 2, 10.0, dx)
    z = np.arange(-z_max + dx / 2, z_max, dx)
    return _plane_frame(x, z)


def graded_plane() -> pd.DataFrame:
    """Cells growing geometrically away from the exit, in x and in |z|."""
    edges = np.concatenate([[0.0], np.cumsum(0.02 * 1.15 ** np.arange(30))])
    centres = 0.5 * (edges[1:] + edges[:-1])
    z = np.concatenate([-centres[::-1], centres])
    return _plane_frame(centres, z)


def plane_extent_area(plane: pd.DataFrame) -> float:
    """The area the graded plane's cells tile: [0, X] x [-Z, Z] from its edges."""
    x = np.sort(plane["x_over_D"].unique())
    z = np.sort(plane["z_over_D"].unique())
    x_hi = x[-1] + 0.5 * (x[-1] - x[-2])
    z_hi = z[-1] + 0.5 * (z[-1] - z[-2])
    x_lo = max(0.0, x[0] - 0.5 * (x[1] - x[0]))
    return (x_hi - x_lo) * 2.0 * z_hi


def plane_cells_in_wedge(plane: pd.DataFrame, theta: float, half: float) -> pd.DataFrame:
    phi = np.degrees(np.arctan2(np.abs(plane["z_over_D"]), plane["x_over_D"]))
    return plane[np.abs(phi - theta) <= half]


def line() -> pd.DataFrame:
    """centerline_extended.csv: sim = 1.1 x the bin-matched Cai value; the
    *_analytical_axis columns are deliberately different (2 x) to catch misuse."""
    x = np.arange(0.05, 10.0, 0.1)
    shape = _cai_density(x, 0.0)
    frame = {"x_over_D": x, "n_cells": 12}
    for name, level in (("n_over_n0", 1.0), ("U_sqrt_beta0", 2.0),
                        ("T_over_T0", 0.5), ("p_over_p0", 0.5)):
        cai = level * shape
        frame[name] = RATIO * cai
        frame[f"{name}_analytical"] = cai
        frame[f"{name}_analytical_axis"] = 2.0 * cai
    return pd.DataFrame(frame)


def make_case_dir(root: Path, name: str, kn: float, *, plane: pd.DataFrame,
                  centreline: pd.DataFrame) -> Path:
    results = Path(root) / name / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "comparison.yaml").write_text(yaml.safe_dump({
        "case": {"name": name, "Kn": kn, "time": "0.06"},
        "production": {"status": "non-production"},
    }))
    centreline.to_csv(results / "centerline_extended.csv", index=False)
    plane.to_csv(results / "meridional_plane.csv", index=False)
    return Path(root) / name


def load_one(root: Path, *, name: str = "Kn1_np1x", kn: float = 1.0,
             plane: pd.DataFrame | None = None) -> "family.FamilyCase":
    make_case_dir(root, name, kn, plane=uniform_plane() if plane is None else plane,
                  centreline=line())
    cases, _ = family.discover_cases(root)
    return next(c for c in cases if c.name == name)


def kn_name(kn: float) -> str:
    return "Kn" + f"{kn:g}".replace(".", "p").replace("e-0", "em").replace("e+0", "e") + "_np1x"


def fake_family(root: Path, kns=(100.0, 1.0)) -> list:
    for kn in kns:
        make_case_dir(root, kn_name(kn), kn, plane=uniform_plane(), centreline=line())
    cases, _ = family.discover_cases(root)
    return cases


# --------------------------------------------------------------------------- #
# Task 1: discovery
# --------------------------------------------------------------------------- #

def test_discovers_complete_cases_sorted_by_kn(tmp_path):
    make_case_dir(tmp_path, "Kn1_np1x", 1.0, plane=uniform_plane(), centreline=line())
    make_case_dir(tmp_path, "Kn100_np1x", 100.0, plane=uniform_plane(), centreline=line())
    cases, skipped = family.discover_cases(tmp_path)
    assert [c.name for c in cases] == ["Kn100_np1x", "Kn1_np1x"]
    assert cases[0].kn == 100.0 and cases[0].status == "non-production" and skipped == {}
    assert cases[0].speed_ratio == 2.0


def test_incomplete_case_is_skipped_with_reason(tmp_path):
    make_case_dir(tmp_path, "Kn1_np1x", 1.0, plane=uniform_plane(), centreline=line())
    (tmp_path / "Kn0p001_np1x" / "results").mkdir(parents=True)
    cases, skipped = family.discover_cases(tmp_path)
    assert [c.name for c in cases] == ["Kn1_np1x"]
    assert "comparison.yaml" in skipped["Kn0p001_np1x"]


# --------------------------------------------------------------------------- #
# Task 2: line profiles
# --------------------------------------------------------------------------- #

def test_ray_pools_both_half_planes_and_bins_along_R(tmp_path):
    plane = uniform_plane()
    case = load_one(tmp_path, plane=plane)
    prof = family.line_profile(case, "theta20")
    sel = plane_cells_in_wedge(plane, 20.0, 1.25)
    assert prof["n_cells"].sum() == len(sel)
    assert (sel["z_over_D"] > 0).any() and (sel["z_over_D"] < 0).any()
    assert np.all(np.diff(prof["s"]) > 0) and prof["s"].max() <= np.hypot(10, 5)
    assert np.allclose(prof["n_sim"] / prof["n_cai"], RATIO)
    assert np.allclose(prof["u_sim"] / prof["u_cai"], RATIO)


def test_centreline_uses_bin_matched_cai_columns(tmp_path):
    case = load_one(tmp_path)
    prof = family.line_profile(case, "centreline")
    assert np.allclose(prof["u_cai"], case.centreline["U_sqrt_beta0_analytical"])
    assert np.allclose(prof["s"], case.centreline["x_over_D"])


def test_empty_ray_gives_empty_profile_not_error(tmp_path):
    case = load_one(tmp_path, plane=uniform_plane(z_max=0.05))
    prof = family.line_profile(case, "theta80")
    assert len(prof) == 0 and set(prof.columns) >= {"s", "n_sim", "n_cai", "n_valid"}


def test_plane_validity_excludes_lip_unoccupied_and_density_floor(tmp_path):
    plane = uniform_plane()
    plane.loc[0, "nozzle_lip_zone"] = 1
    plane.loc[1, "occupied"] = 0
    plane.loc[2, "n_over_n0_analytical"] = 5e-4
    v = family.plane_valid(load_one(tmp_path, plane=plane).plane)
    assert not v[0] and not v[1] and not v[2] and v[3:].all()
