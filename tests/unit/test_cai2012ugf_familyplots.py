"""Figures of the cai2012-unigas family comparison (plan Task 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from test_cai2012ugf_family import fake_family  # shared fixture builder

from plumetools.cai2012ugf import family, familyplots


def test_draw_all_writes_17_figures_in_both_formats(tmp_path):
    lines, totals, plane = family.family_tables(fake_family(tmp_path, kns=(100.0, 1.0, 0.01)))
    paths = familyplots.draw_all(lines, totals, plane, tmp_path / "out")
    stems = {p.stem for p in paths}
    assert len(stems) == 17 and {p.suffix for p in paths} == {".png", ".pdf"}
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)
    assert {"profiles_centreline", "error_theta80", "total_T", "field_error"} <= stems


def test_single_case_and_out_of_range_kn_still_draw(tmp_path):
    lines, totals, plane = family.family_tables(fake_family(tmp_path, kns=(1e3,)))
    assert len(familyplots.draw_all(lines, totals, plane, tmp_path / "out")) == 34


def test_empty_ray_still_draws(tmp_path):
    from test_cai2012ugf_family import load_one, uniform_plane
    lines, totals, plane = family.family_tables([load_one(tmp_path, plane=uniform_plane(z_max=0.05))])
    assert len(familyplots.draw_all(lines, totals, plane, tmp_path / "out")) == 34


def test_kn_colour_is_fixed_and_clipped():
    assert familyplots.kn_colour(1e2) == familyplots.kn_colour(1e5)
    assert familyplots.kn_colour(1e-4) == familyplots.kn_colour(1e-9)
    assert familyplots.kn_colour(1.0) != familyplots.kn_colour(0.01)


def test_field_grid_has_no_holes_with_jittered_duplicated_cells():
    from test_cai2012ugf_family import jittered, uniform_plane
    plane = jittered(uniform_plane())
    d = pd.DataFrame({"x": plane["x_over_D"], "z": plane["z_over_D"],
                      "rel": 0.1, "valid": True})
    xs, zs, grid = familyplots.plane_grid(d)
    assert grid.shape == (100, 100) and np.isfinite(grid).all()
