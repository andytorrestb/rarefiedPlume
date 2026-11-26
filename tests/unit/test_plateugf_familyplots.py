"""Plate family figures: by stand-off (coloured by Kn_e) and by Kn_e (by stand-off)."""
from __future__ import annotations

import matplotlib.colors as mcolors
from plate_family_fixtures import build_tables

from plumetools.plateugf import familyplots


def test_colour_sets_are_disjoint():
    kn_rgbs = {mcolors.to_hex(familyplots.kn_colour(k)) for k in (100, 10, 1, .1, .01, 1e-3, 1e-4)}
    assert not kn_rgbs & {c for c, _ in familyplots.STANDOFF_STYLE.values()}
    assert familyplots.standoff_style(25) == ("#0072B2", "o")
    assert familyplots.standoff_style(37) == ("#7f7f7f", "D")


def test_kn_tag_matches_case_names():
    assert [familyplots.kn_tag(k) for k in (100, 0.1, 0.01, 1e-4)] == [
        "Kn100", "Kn0p1", "Kn0p01", "Kn0p0001"]


def test_draw_all_counts(tmp_path):
    tables = build_tables(tmp_path, [(10.0, 25), (1.0, 25), (1.0, 50), (0.1, 100)])
    paths = familyplots.draw_all(*tables, tmp_path / "out")
    stems = {p.stem for p in paths}
    # set 1: 3 z/D x 5; set 2: 3 Kn x 4; family: 4
    assert len(stems) == 15 + 12 + 4 and {p.suffix for p in paths} == {".png", ".pdf"}
    assert {"zD25_face_error", "Kn1_profiles_along_y", "Kn0p1_error_along_z",
            "total_error_lines", "total_error_face", "integrated_ratio", "moments"} <= stems
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)


def test_single_case_still_draws(tmp_path):
    tables = build_tables(tmp_path, [(10.0, 25)])
    assert len(familyplots.draw_all(*tables, tmp_path / "out")) == 2 * (5 + 4 + 4)


def test_error_axis_never_hides_the_largest_error():
    import numpy as np
    values = np.r_[np.linspace(-0.05, 0.05, 500), 2.4, np.nan]
    assert familyplots.error_limit(values) >= 2.4
