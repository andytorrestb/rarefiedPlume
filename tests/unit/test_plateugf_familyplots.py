"""Plate family figures: by stand-off (coloured by Kn_e) and by Kn_e (by stand-off)."""
from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    # set 1: 3 z/D x 5; set 2: 3 Kn x 4; family: 6 (integrated error twice)
    assert len(stems) == 15 + 12 + 6 and {p.suffix for p in paths} == {".png", ".pdf"}
    assert {"zD25_face_error", "Kn1_profiles_along_y", "Kn0p1_error_along_z",
            "total_error_lines", "total_error_face", "integrated_ratio",
            "integrated_error_vs_standoff", "integrated_error_vs_standoff_pm100",
            "moments"} <= stems
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)


def test_single_case_still_draws(tmp_path):
    tables = build_tables(tmp_path, [(10.0, 25)])
    assert len(familyplots.draw_all(*tables, tmp_path / "out")) == 2 * (5 + 4 + 5)


def test_three_column_plots_have_bold_quantity_titles(monkeypatch, tmp_path):
    lines, faces, totals, integrated, moments = build_tables(
        tmp_path, [(10.0, 25), (1.0, 25), (1.0, 50)])
    figures = {}

    def capture(fig, out_dir, stem):
        figures[stem] = fig
        return []

    monkeypatch.setattr(familyplots, "_save", capture)
    line_data = lines[(lines["zd"] == 25) & (lines["line"] == "along_y")]
    familyplots._line_figure(line_data, "along_y", "kn", "profiles", "", tmp_path, "line")
    familyplots._face_error(faces, 25, tmp_path)
    familyplots._total_lines(totals, tmp_path)
    familyplots._total_face(totals, tmp_path)
    familyplots._integrated(integrated, tmp_path)
    familyplots._moments(moments, tmp_path)

    expected_titles = list(familyplots.QUANTITY_TITLE.values())
    try:
        for stem in ("line", "total_error_face"):
            assert len(figures[stem].axes) == 3
            for ax in figures[stem].axes:
                assert ax.get_title() in expected_titles
                assert ax.title.get_fontweight() == "bold"
                assert ax.title.get_fontsize() >= 11
        face_axes = figures["zD25_face_error"].axes[:len(faces[faces["zd"] == 25]["kn"].unique()) * 3]
        assert len(face_axes) == 6
        for ax in face_axes:
            assert ax.get_title() in expected_titles
            assert ax.title.get_fontweight() == "bold"
            assert ax.title.get_fontsize() >= 11
        total_line_axes = figures["total_error_lines"].axes
        assert len(total_line_axes) == 6
        for ax in total_line_axes:
            assert ax.get_title() in expected_titles
            assert ax.title.get_fontweight() == "bold"
            assert ax.title.get_fontsize() >= 11
        for ax, title in zip(figures["integrated_ratio"].axes,
                             familyplots.INTEGRATED_ERROR_TITLE.values()):
            assert ax.get_title() == title
            assert ax.title.get_fontweight() == "bold"
            assert ax.title.get_fontsize() >= 11
        assert [ax.get_title() for ax in figures["moments"].axes] == [
            "Wing-Root Moment", "Center-of-Mass Moment",
            "y Center of Pressure", "z Center of Pressure"]
        assert all(ax.title.get_fontweight() == "bold"
                   and ax.title.get_fontsize() >= 11
                   for ax in figures["moments"].axes)
    finally:
        for fig in figures.values():
            plt.close(fig)


def test_error_axis_never_hides_the_largest_error():
    import numpy as np
    values = np.r_[np.linspace(-0.05, 0.05, 500), 2.4, np.nan]
    assert familyplots.error_limit(values) >= 2.4


def test_integrated_error_filters_and_sorts_cases(monkeypatch, tmp_path):
    rows = []
    for q, errors in (("Fx_N", {1.0: {25: -5.0, 100: 10.0}, 10.0: {50: 2.0, 25: 1.0}}),
                      ("Q_W", {1.0: {25: -2.0, 100: 4.0}, 10.0: {50: 1.0, 25: 0.5}}),
                      ("tau_int_N", {1.0: {25: -1.0, 100: 3.0}, 10.0: {50: 0.8, 25: 0.2}})):
        for kn, points in errors.items():
            for zd, error in points.items():
                rows.append({"kn": kn, "zd": zd, "quantity": q, "scope": "whole",
                             "leg": "sampling", "ratio": 1.0 + error / 100.0})
        rows.append({"kn": 1.0, "zd": 50, "quantity": q, "scope": "whole",
                     "leg": "startup", "ratio": 5.0})
        rows.append({"kn": 1.0, "zd": 75, "quantity": q, "scope": "upstream",
                     "leg": "sampling", "ratio": 5.0})
    captured = {}

    def capture(fig, out_dir, stem):
        captured.update(fig=fig, stem=stem)
        return []

    monkeypatch.setattr(familyplots, "_save", capture)
    familyplots._integrated_error_vs_standoff(pd.DataFrame(rows), tmp_path)
    fig = captured["fig"]
    try:
        assert captured["stem"] == "integrated_error_vs_standoff"
        marker_styles = {}
        panel_limits = []
        for ax, q in zip(fig.axes, familyplots.INTEGRATED_LABEL):
            assert ax.get_title() == familyplots.INTEGRATED_ERROR_TITLE[q]
            assert ax.title.get_fontweight() == "bold"
            assert ax.title.get_fontsize() >= 11
            plotted = [line for line in ax.lines if line.get_marker() != "None"]
            assert len(plotted) == 2
            for line in plotted:
                kn = next(kn for kn in (1.0, 10.0)
                          if line.get_color() == familyplots.kn_colour(kn))
                style = (line.get_color(), line.get_marker())
                assert marker_styles.setdefault(kn, style) == style
                assert list(line.get_xdata()) == sorted(line.get_xdata())
                expected = {
                    "Fx_N": {1.0: [-5.0, 10.0], 10.0: [1.0, 2.0]},
                    "Q_W": {1.0: [-2.0, 4.0], 10.0: [0.5, 1.0]},
                    "tau_int_N": {1.0: [-1.0, 3.0], 10.0: [0.2, 0.8]},
                }[q][kn]
                np.testing.assert_allclose(line.get_ydata(), expected)
            panel_limits.append(ax.get_ylim())
            assert any(line.get_ydata()[0] == 0.0 and line.get_ydata()[-1] == 0.0
                       for line in ax.lines if line.get_marker() == "None")
        assert len(set(marker_styles.values())) == 2
        assert len(set(panel_limits)) == 1          # one scale for all panels
    finally:
        plt.close(fig)


def test_integrated_ratio_panels_share_one_range_about_one(monkeypatch, tmp_path):
    integrated = pd.DataFrame({
        "quantity": list(familyplots.INTEGRATED_LABEL) * 2,
        "zd": 25, "scope": "whole", "leg": "sampling", "kn": [1.0] * 3 + [10.0] * 3,
        "ratio": [0.8, 1.0, 1.41, 0.95, 1.0, 1.02]})
    captured = {}
    monkeypatch.setattr(familyplots, "_save",
                        lambda fig, out_dir, stem: captured.update(fig=fig) or [])
    familyplots._integrated(integrated, tmp_path)
    fig = captured["fig"]
    try:
        limits = {ax.get_ylim() for ax in fig.axes[:3]}
        assert limits == {(0.5, 1.5)}
    finally:
        plt.close(fig)
