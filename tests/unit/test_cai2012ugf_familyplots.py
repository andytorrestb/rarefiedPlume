"""Figures of the cai2012-unigas family comparison (plan Task 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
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


def test_profiles_draw_each_cases_own_cai_even_if_first_case_is_empty(tmp_path):
    from test_cai2012ugf_family import load_one, uniform_plane
    a = load_one(tmp_path, name="Kn100_np1x", kn=100.0, plane=uniform_plane(z_max=0.05))
    b = load_one(tmp_path, name="Kn1_np1x", kn=1.0)
    lines, _, _ = family.family_tables([a, b])
    curves = familyplots.profile_curves(lines[lines["line"] == "theta80"], "n")
    kinds = {(kn, kind) for kn, kind, s, y in curves if len(s)}
    assert (1.0, "cai") in kinds and (1.0, "sim") in kinds


def test_totals_with_too_few_points_are_not_plotted():
    totals = pd.DataFrame({"kn": [1.0, 1.0], "region": ["theta80", "theta20"], "quantity": "n",
                           "weighting": "bin", "n_valid": [1, 50], "rms_rel": [0.2, 0.01]})
    kept = familyplots.plottable_totals(totals)
    assert list(kept["region"]) == ["theta20"]


def test_field_limits_report_the_saturated_fraction():
    plane = pd.DataFrame({"kn": 1.0, "quantity": "n", "valid": True,
                          "rel": np.r_[np.linspace(-0.1, 0.1, 98), 5.0, -5.0]})
    lim = familyplots.field_limits(plane)["n"]
    assert lim["limit"] < 1.0 and lim["saturated_fraction"] == pytest.approx(0.02, abs=0.011)
