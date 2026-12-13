"""Mesh/time-step resolution of the hybrid USP-DSMC plate cases."""
from __future__ import annotations

import math

import numpy as np
import pytest

from plumetools.cai2012ugf.verdict import SENTINEL
from plumetools.plateugf import resolution as res

K_B = 1.380649e-23
M_AR = 6.63e-26

# A 1-D chain of five cells along x, 1 m apart, faces (0,1) (1,2) (2,3) (3,4).
CENTRES = np.column_stack([np.arange(5) + 0.5, np.zeros(5), np.zeros(5)])
OWNER = np.array([0, 1, 2, 3])
NEIGHBOUR = np.array([1, 2, 3, 4])


def _walk(doc):
    if isinstance(doc, dict):
        for v in doc.values():
            yield from _walk(v)
    elif isinstance(doc, (list, tuple)):
        for v in doc:
            yield from _walk(v)
    else:
        yield doc


def test_face_gradient_matches_linear_profile():
    values = 2.0 * CENTRES[:, 0] + 1.0
    grad = res.face_gradients(CENTRES, OWNER, NEIGHBOUR, values, np.ones(5, bool))
    np.testing.assert_allclose(grad, 2.0)


def test_empty_neighbour_does_not_create_gradient():
    values = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    valid = np.array([True, True, True, True, False])
    grad = res.face_gradients(CENTRES, OWNER, NEIGHBOUR, values, valid)
    assert grad[3] == 0.0


def test_velocity_gradient_uses_thermal_speed_floor():
    speed = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    velocity = np.column_stack([speed, np.zeros(5), np.zeros(5)])
    rel = res.relative_gradients(CENTRES, OWNER, NEIGHBOUR, rho_n=np.full(5, 1e20),
                                 temperature=np.full(5, 300.0), velocity=velocity,
                                 molecular_mass_kg=M_AR)
    u0 = math.sqrt(2.0 * K_B * 300.0 / M_AR)
    assert rel[1, 2] == pytest.approx(1.0 / u0, rel=1e-9)


def test_relative_gradients_nan_without_gas():
    rho = np.full(5, 1e20)
    rho[2] = 0.0
    rel = res.relative_gradients(CENTRES, OWNER, NEIGHBOUR, rho_n=rho,
                                 temperature=np.full(5, 300.0), velocity=np.zeros((5, 3)),
                                 molecular_mass_kg=M_AR)
    assert np.isnan(rel[2]).all()
    assert np.isfinite(np.delete(rel, 2, axis=0)).all()


def test_region_masks_split_along_axis():
    masks = res.region_masks(CENTRES, standoff_m=4.0, wall_cells=np.array([3]))
    assert masks["plume"].tolist() == [True, True, True, False, False]
    assert masks["wall"].tolist() == [False, False, False, True, False]
    assert not masks["impingement"].any()
    assert masks["downstream"].tolist() == [False, False, False, False, True]
    assert masks["all"].all()


def test_free_twin_regions_have_no_wall():
    masks = res.region_masks(CENTRES, standoff_m=4.0, wall_cells=np.array([], dtype=int))
    assert masks["wall"].sum() == 0
    assert masks["impingement"].tolist() == [False, False, False, True, False]


LIMITS = {"max_effective_spacing_over_mfp": 1.0, "dsmc_sub_cell_target": 0.5,
          "max_time_step_mct_ratio": 0.2, "min_particles_per_dsmc_cell": 5.0,
          "occupancy_floor_n_over_n0": 1e-3, "max_usp_gradient_number": 0.2,
          "breakdown_max": 0.05}


def _fields(**over):
    rel = np.zeros((5, 3))
    rel[2, 0], rel[3, 1], rel[4, 2] = 0.1, 0.5, 0.1
    fields = {
        "collision_model_id": np.array([1.0, 1.0, 0.0, 0.0, 0.0]),
        "particles": np.full(5, 50.0),
        "mfp": np.ones(5),
        "extents": np.ones((5, 3)),
        "sub_cell_levels": np.full((5, 3), 4.0),
        "time_step_mct_ratio": np.full(5, 0.1),
        "number_density": np.full(5, 1e20),
        "rel_grad": rel,
    }
    fields.update(over)
    return fields


def _regions(n=5):
    return res.region_masks(CENTRES[:n], standoff_m=4.0, wall_cells=np.array([], dtype=int))


def test_assess_dsmc_and_usp_metrics():
    doc = res.assess_arrays(_fields(), n0=1e20, limits=LIMITS, regions=_regions())
    usp = doc["regions"]["all"]["usp"]
    assert usp["cells"] == 3
    assert usp["gradient_number"]["max"] == pytest.approx(0.5)
    assert usp["gradient_number"]["fraction_over_limit"] == pytest.approx(1.0 / 3.0)
    assert usp["split_flagged"] == 3
    assert doc["regions"]["all"]["dsmc"]["cells"] == 2


def test_empty_and_sentinel_cells_are_excluded_and_counted():
    fields = _fields(
        number_density=np.array([0.0, 1e20, 1e20, 1e20, 1e20]),
        mfp=np.array([1.0, SENTINEL, 1.0, 1.0, 1.0]),
        collision_model_id=np.array([1.0, 1.0, 2.0, 0.0, 0.0]),
    )
    doc = res.assess_arrays(fields, n0=1e20, limits=LIMITS, regions=_regions())
    assert doc["regions"]["all"]["excluded"] == 3
    for value in _walk({k: v for k, v in doc.items() if k != "_cells"}):
        if isinstance(value, float):
            assert math.isfinite(value)


# --------------------------------------------------------------------------- #
# Task 2: reading a case
# --------------------------------------------------------------------------- #

def _time_dir(case, name, files):
    t = case / name
    t.mkdir(parents=True)
    for f in files:
        (t / f).write_text("x")


def test_picks_newest_complete_time(tmp_path):
    from plumetools.plateugf.post import PostError
    _time_dir(tmp_path, "0", ["C", "V", "uniGasCollisionModelId"])
    _time_dir(tmp_path, "0.1", ["C", "V", "uniGasCollisionModelId"])
    _time_dir(tmp_path, "0.2", ["V", "uniGasCollisionModelId"])
    assert res.judged_time(tmp_path) == "0.1"
    (tmp_path / "0.1" / "V").unlink()
    with pytest.raises(PostError, match="C"):
        res.judged_time(tmp_path)


def _cfg(plate, meta):
    from types import SimpleNamespace
    return SimpleNamespace(plate=plate, meta=meta,
                           nozzle=SimpleNamespace(exit_diameter_m=0.2),
                           mesh=SimpleNamespace(patch_names={"plate": "plate"}))


def test_free_twin_context():
    ctx = res.geometry_context(_cfg(None, {"standoff_over_D": 25, "case_name": "Kn0p01_free"}))
    assert ctx["standoff_m"] == pytest.approx(5.0)
    assert ctx["plate"] is None
    assert ctx["wall_patch"] is None
    assert ctx["label"] == "Kn0p01_free"


def test_plate_context():
    from types import SimpleNamespace
    plate = SimpleNamespace(standoff_m=5.0, thickness_m=0.25, size_y_m=34.14, size_z_m=11.88)
    ctx = res.geometry_context(_cfg(plate, {"case_name": "Kn0p01_zD25"}))
    assert ctx["standoff_m"] == 5.0
    assert ctx["plate"] == (5.0, 5.25, 17.07, 5.94)
    assert ctx["wall_patch"] == "plate"


# --------------------------------------------------------------------------- #
# Task 3: slice maps
# --------------------------------------------------------------------------- #

def _slice_cells(n=60):
    rng = np.random.default_rng(0)
    centres = np.column_stack([rng.uniform(0.01, 7, n), rng.uniform(0, 0.004, n),
                               rng.uniform(0.01, 8, n)])
    centres[n // 2:, [1, 2]] = centres[n // 2:, [2, 1]]
    model = np.where(np.arange(n) % 2 == 0, 0.0, 1.0)
    model[:4] = np.nan                                   # excluded cells
    cells = {"collision_model_id": model,
             "gradient_number": np.where(model == 0, rng.uniform(1e-3, 1, n), np.nan),
             "effective_spacing_over_mfp": np.where(model == 1, rng.uniform(0.01, 5, n), np.nan),
             "split_flagged": (model == 0) & (rng.uniform(size=n) > 0.5)}
    return centres, np.full(n, 1e-6), cells


def test_resolution_slices_written(tmp_path):
    centres, volumes, cells = _slice_cells()
    written = res.draw_maps(centres, volumes, cells, tmp_path, label="synthetic",
                            plate=(5.0, 5.25, 17.07, 5.94))
    names = sorted(p.name for p in written)
    assert names == sorted(f"resolution-{f}-{p}.png"
                           for f in ("model", "spacing", "gradient", "split") for p in ("y0", "z0"))


def test_resolution_slices_free_twin(tmp_path):
    centres, volumes, cells = _slice_cells()
    written = res.draw_maps(centres, volumes, cells, tmp_path, label="free", plate=None)
    assert len(written) == 8


# --------------------------------------------------------------------------- #
# Final review fixes
# --------------------------------------------------------------------------- #

def test_assess_reports_sampled_and_solver_kn_gll():
    fields = _fields(kn_gll=np.array([0.2, 0.2, 0.04, 0.05, 0.06]))
    usp = res.assess_arrays(fields, n0=1e20, limits=LIMITS, regions=_regions())["regions"]["all"]["usp"]
    assert usp["kn_gll_sampled"]["max"] == pytest.approx(0.5)      # mfp 1 x max rel 0.5
    assert usp["kn_gll_solver"]["max"] == pytest.approx(0.06)
    assert usp["kn_gll_solver"]["fraction_over_limit"] == pytest.approx(1.0 / 3.0)


def test_assess_without_solver_kn_gll_reports_none():
    usp = res.assess_arrays(_fields(), n0=1e20, limits=LIMITS, regions=_regions())["regions"]["all"]["usp"]
    assert usp["kn_gll_solver"] is None


def test_masked_triangulation_keeps_points_and_hides_nan_triangles():
    from plumetools.plateugf.viz import masked_triangulation
    rng = np.random.default_rng(1)
    x, w = rng.uniform(0, 1, 40), rng.uniform(0, 1, 40)
    values = np.where(x > 0.5, np.nan, 1.0)
    tri, filled = masked_triangulation(x, w, values, fill=0.5)
    assert tri.x.size == 40
    shown = tri.triangles[~tri.mask]
    assert np.isfinite(values[shown]).all()
    assert np.isfinite(filled).all()
