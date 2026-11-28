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
    x_lo = x[0] - 0.5 * (x[1] - x[0])          # the end cell mirrors its inner half-spacing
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


# --------------------------------------------------------------------------- #
# Task 3: errors, totals, tables
# --------------------------------------------------------------------------- #

def test_error_stats_unweighted_matches_masked_metrics():
    rng = np.random.default_rng(1)
    cai = rng.uniform(0.1, 1, 50)
    sim = cai * rng.uniform(0.8, 1.2, 50)
    valid = rng.uniform(size=50) > 0.2
    ours = family.error_stats(sim, cai, valid=valid, scale=2.0)
    ref = comparison.masked_metrics(sim, cai, name="q", valid=valid, scale=2.0)
    assert ours["n_valid"] == ref["q_n_valid"]
    for k in ("rms", "mean", "max"):
        assert ours[f"{k}_rel"] == pytest.approx(ref[f"q_{k}_rel_error"])
        assert ours[f"{k}_abs"] == pytest.approx(ref[f"q_{k}_abs_error"])


def test_error_stats_weights_shift_the_mean():
    sim, cai = np.array([1.1, 2.0]), np.array([1.0, 1.0])
    s = family.error_stats(sim, cai, valid=np.array([True, True]), scale=1.0,
                           weights=np.array([3.0, 1.0]))
    assert s["mean_rel"] == pytest.approx((3 * 0.1 + 1 * 1.0) / 4)
    assert s["max_rel"] == pytest.approx(1.0)


def test_zero_cai_excluded_from_relative_only():
    s = family.error_stats(np.array([1.0, 0.5]), np.array([1.0, 0.0]),
                           valid=np.array([True, True]), scale=1.0)
    assert s["max_rel"] == 0.0 and s["max_abs"] == pytest.approx(0.5)


def test_nothing_valid_gives_nan_not_error():
    s = family.error_stats(np.ones(3), np.ones(3), valid=np.zeros(3, bool), scale=1.0)
    assert s["n_valid"] == 0 and np.isnan(s["rms_rel"]) and np.isnan(s["max_abs"])


def test_area_weighting_on_graded_grid():
    plane = graded_plane()
    a = family.plane_cell_areas(plane)
    assert a.shape == (len(plane),) and np.all(a > 0)
    assert a.sum() == pytest.approx(plane_extent_area(plane), rel=1e-6)
    near = plane["x_over_D"].idxmin()
    assert a[near] < a.max() / 10


def test_family_tables_have_every_region_quantity_and_signed_error(tmp_path):
    cases = [load_one(tmp_path, name="Kn1_np1x", kn=1.0)]
    lines, totals, plane = family.family_tables(cases)
    assert set(totals["region"]) == set(family.LINES) | {"plane"}
    assert set(totals.query("region == 'plane'")["weighting"]) == {"area", "cell"}
    assert set(totals["quantity"]) == set(family.QUANTITIES)
    for quantity in family.QUANTITIES:
        expected = 1 - RATIO
        assert np.allclose(lines.query("valid and quantity == @quantity")["rel"], expected)
        assert np.allclose(plane.query("valid and quantity == @quantity")["rel"], expected)
    assert np.allclose(totals["rms_rel"], RATIO - 1)
    assert set(plane.columns) >= {"case", "kn", "x", "z", "quantity", "rel", "valid"}


def test_family_tables_u_absolute_error_uses_speed_ratio(tmp_path):
    lines, totals, _ = family.family_tables([load_one(tmp_path)])
    row = totals.query("region == 'centreline' and quantity == 'u'").iloc[0]
    cl = line()
    expected = np.max(np.abs(cl["U_sqrt_beta0"] - cl["U_sqrt_beta0_analytical"])) / 2.0
    assert row["max_abs"] == pytest.approx(expected)


def test_empty_ray_gives_nan_totals(tmp_path):
    _, totals, _ = family.family_tables([load_one(tmp_path, plane=uniform_plane(z_max=0.05))])
    row = totals.query("region == 'theta80' and quantity == 'n'").iloc[0]
    assert row["n_valid"] == 0 and np.isnan(row["rms_rel"])


# --------------------------------------------------------------------------- #
# Task 5: command, metadata
# --------------------------------------------------------------------------- #

def test_main_writes_tables_metadata_and_figures(tmp_path):
    cases_dir = tmp_path / "Cases"
    fake_family(cases_dir, kns=(100.0, 1.0))
    (cases_dir / "Kn0p001_np1x" / "results").mkdir(parents=True)
    out = tmp_path / "family"
    assert family.main([str(cases_dir), str(out)]) == 0
    meta = yaml.safe_load((out / "metadata.yaml").read_text())
    assert {c["name"] for c in meta["cases"]} == {"Kn100_np1x", "Kn1_np1x"}
    assert "Kn0p001_np1x" in meta["skipped"]
    assert "u_R" in meta["definitions"]["plane_velocity"]
    assert set(meta["figures"]) >= {"profiles_centreline", "field_error", "total_n"}
    for name in ("lines.csv", "totals.csv", "plane_error.csv"):
        assert (out / name).is_file()
    assert len(list(out.glob("*.pdf"))) == 18 and len(list(out.glob("*.png"))) == 18


def test_rerun_overwrites_and_keeps_unrelated_files(tmp_path):
    cases_dir = tmp_path / "Cases"
    fake_family(cases_dir, kns=(1.0,))
    out = tmp_path / "family"
    out.mkdir()
    (out / "notes.txt").write_text("x")
    assert family.main([str(cases_dir), str(out)]) == 0
    assert family.main([str(cases_dir), str(out)]) == 0
    assert (out / "notes.txt").read_text() == "x" and len(list(out.glob("*.png"))) == 18


def test_no_finished_case_is_an_error_not_a_crash(tmp_path):
    (tmp_path / "Cases" / "Kn1_np1x" / "results").mkdir(parents=True)
    assert family.main([str(tmp_path / "Cases"), str(tmp_path / "out")]) == 1


# --------------------------------------------------------------------------- #
# Final review fix: centre coordinates jittered by ~1e-9 D (real Kn0p1/Kn0p01 planes)
# --------------------------------------------------------------------------- #

def jittered(plane: pd.DataFrame) -> pd.DataFrame:
    """Half the cells' coordinates nudged by 5e-9 D, as in the real CSVs, and
    every cell duplicated (the cells either side of the plane share x, z)."""
    out = plane.copy()
    out.loc[out.index[::2], "x_over_D"] += 5e-9
    out.loc[out.index[1::2], "z_over_D"] -= 1e-9
    return pd.concat([out, plane], ignore_index=True)


def test_snap_merges_jitter_but_not_real_spacing():
    v = np.array([1.0, 1.0 + 5e-9, 1.0267, 1.0267 - 1e-9, 2.0])
    s = family.snap_coordinates(v)
    assert len(np.unique(s)) == 3 and s[0] == s[1] and s[2] == s[3]


def test_area_weighting_survives_jitter():
    plane = jittered(graded_plane())
    a = family.plane_cell_areas(plane)
    assert a.sum() == pytest.approx(2 * plane_extent_area(graded_plane()), rel=1e-6)


# --------------------------------------------------------------------------- #
# Final review fixes
# --------------------------------------------------------------------------- #

def test_ray_floor_is_relative_to_the_on_axis_density(tmp_path):
    plane = uniform_plane()
    for col in ("n_over_n0_analytical", "n_over_n0"):
        plane[col] *= 1e-2            # below the absolute 1e-3 floor beyond R/D ~ 3
    prof = family.line_profile(load_one(tmp_path, plane=plane), "theta80")
    assert prof["s"].max() > 4.5 and prof["n_valid"].all()


def test_dense_cell_over_the_exit_does_not_empty_the_ray(tmp_path):
    plane = uniform_plane()
    for col in ("n_over_n0_analytical", "n_over_n0"):
        plane[col] *= 1e-2
    core = plane.iloc[[0]].copy()                          # a cell over the exit, on the 80 deg ray
    core["x_over_D"], core["z_over_D"] = 0.25 * np.cos(np.radians(80)), 0.25 * np.sin(np.radians(80))
    core["n_over_n0_analytical"], core["n_over_n0"] = 1.0, 1.1
    plane = pd.concat([plane, core], ignore_index=True)
    prof = family.line_profile(load_one(tmp_path, plane=plane), "theta80")
    assert prof["s"].max() > 4.5


def test_ray_relative_floor_still_drops_cells_far_below_the_peak(tmp_path):
    plane = uniform_plane()
    far = np.hypot(plane["x_over_D"], plane["z_over_D"]) > 4.0
    plane.loc[far, "n_over_n0_analytical"] *= 1e-6
    prof = family.line_profile(load_one(tmp_path, plane=plane), "theta40")
    assert prof["s"].max() < 4.1


def test_case_missing_a_column_is_skipped_not_fatal(tmp_path):
    make_case_dir(tmp_path, "Kn1_np1x", 1.0, plane=uniform_plane(), centreline=line())
    make_case_dir(tmp_path, "Kn10_np1x", 10.0, plane=uniform_plane().drop(columns=["uR"]),
                  centreline=line())
    cases, skipped = family.discover_cases(tmp_path)
    assert [c.name for c in cases] == ["Kn1_np1x"] and "uR" in skipped["Kn10_np1x"]


def test_comparison_yaml_not_a_mapping_is_skipped(tmp_path):
    make_case_dir(tmp_path, "Kn1_np1x", 1.0, plane=uniform_plane(), centreline=line())
    (tmp_path / "Kn1_np1x" / "results" / "comparison.yaml").write_text("- just a list\n")
    cases, skipped = family.discover_cases(tmp_path)
    assert cases == [] and "Kn1_np1x" in skipped


def test_ray_floor_option_reaches_the_far_80_degree_ray(tmp_path):
    cases_dir = tmp_path / "Cases"
    plane = uniform_plane()
    phi = np.degrees(np.arctan2(plane["z_over_D"].abs(), plane["x_over_D"]))
    off = phi > 60                                       # far off-axis: 1e-5 of the on-axis level
    plane.loc[off, ["n_over_n0_analytical", "n_over_n0"]] *= 1e-5
    make_case_dir(cases_dir, "Kn1_np1x", 1.0, plane=plane, centreline=line())
    for floor, far in (("1e-3", False), ("1e-7", True)):
        out = tmp_path / f"out{floor}"
        assert family.main([str(cases_dir), str(out), "--ray-floor", floor]) == 0
        lines = pd.read_csv(out / "lines.csv").query("line == 'theta80' and quantity == 'n'")
        assert (len(lines) > 20) is far
        meta = yaml.safe_load((out / "metadata.yaml").read_text())
        assert float(meta["exclusions"]["ray_floor_fraction"]) == float(floor)
