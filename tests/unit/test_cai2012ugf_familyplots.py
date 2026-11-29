"""Figures of the cai2012-unigas family comparison (plan Task 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_cai2012ugf_family import fake_family  # shared fixture builder

from plumetools.cai2012ugf import family, familyplots


def test_draw_all_writes_18_figures_in_both_formats(tmp_path):
    lines, totals, plane = family.family_tables(fake_family(tmp_path, kns=(100.0, 1.0, 0.01)))
    paths = familyplots.draw_all(lines, totals, plane, tmp_path / "out")
    stems = {p.stem for p in paths}
    assert len(stems) == 18 and {p.suffix for p in paths} == {".png", ".pdf"}
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)
    assert {"profiles_centreline", "error_theta80", "total_T",
            "rms_disagreement_vs_kn", "field_error"} <= stems


def test_family_subplots_have_bold_quantity_titles(monkeypatch, tmp_path):
    lines, totals, plane = family.family_tables(
        fake_family(tmp_path, kns=(100.0, 1.0, 0.01)))
    figures = {}

    def capture(fig, out_dir, stem):
        figures[stem] = fig
        return []

    monkeypatch.setattr(familyplots, "_save", capture)
    familyplots.draw_all(lines, totals, plane, tmp_path / "out")
    try:
        for stem in ("profiles_centreline", "error_centreline"):
            for ax, quantity in zip(figures[stem].axes, familyplots.QUANTITIES):
                assert ax.get_title() == familyplots.QUANTITY_TITLE[quantity]
                assert ax.title.get_fontweight() == "bold"
                assert ax.title.get_fontsize() >= 11

        for quantity in familyplots.QUANTITIES:
            ax = figures[f"total_{quantity}"].axes[0]
            assert ax.get_title() == familyplots.QUANTITY_TITLE[quantity]
            assert ax.title.get_fontweight() == "bold"
            assert ax.title.get_fontsize() >= 11

        summary = figures["rms_disagreement_vs_kn"].axes[0]
        assert summary.get_title() == "RMS Relative Disagreement"
        assert summary.title.get_fontweight() == "bold"
        assert summary.get_xscale() == "log"
        assert summary.get_xlim()[0] > summary.get_xlim()[1]
        summary_data = totals[(totals["region"] == "plane")
                              & (totals["weighting"] == "area")]
        for line, quantity in zip(summary.lines, familyplots.QUANTITIES):
            expected = summary_data[summary_data["quantity"] == quantity].sort_values(
                "kn", ascending=False)
            assert line.get_label() == familyplots.TOTAL_SUMMARY_STYLE[quantity][0]
            np.testing.assert_allclose(line.get_xdata(), expected["kn"])
            np.testing.assert_allclose(line.get_ydata(), 100.0 * expected["rms_rel"])

        kns = familyplots._kns(plane)
        axes = figures["field_error"].axes[:len(familyplots.QUANTITIES) * len(kns)]
        for i, ax in enumerate(axes):
            quantity = familyplots.QUANTITIES[i // len(kns)]
            kn = kns[i % len(kns)]
            if i // len(kns) == 0:
                assert ax.get_title() == familyplots._field_kn_title(kn)
                assert ax.title.get_fontweight() == "bold"
                assert ax.title.get_fontsize() >= 11
            else:
                assert not ax.get_title()
            if i % len(kns) == 0:
                assert ax.get_ylabel() == familyplots.FIELD_ROW_LABEL[quantity]
                assert ax.yaxis.label.get_fontweight() == "bold"
                assert ax.yaxis.label.get_fontsize() >= 11
            else:
                assert not ax.get_ylabel()
        assert figures["field_error"]._supylabel.get_text() == r"$z/D$"
        colorbar_axes = figures["field_error"].axes[len(axes):]
        assert len(colorbar_axes) == len(familyplots.QUANTITIES)
        assert all(not ax.get_ylabel() for ax in colorbar_axes)
    finally:
        for fig in figures.values():
            familyplots.plt.close(fig)


def test_single_case_and_out_of_range_kn_still_draw(tmp_path):
    lines, totals, plane = family.family_tables(fake_family(tmp_path, kns=(1e3,)))
    assert len(familyplots.draw_all(lines, totals, plane, tmp_path / "out")) == 36


def test_empty_ray_still_draws(tmp_path):
    from test_cai2012ugf_family import load_one, uniform_plane
    lines, totals, plane = family.family_tables([load_one(tmp_path, plane=uniform_plane(z_max=0.05))])
    assert len(familyplots.draw_all(lines, totals, plane, tmp_path / "out")) == 36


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


def test_nice_limit_rounds_up_to_1_2_2p5_5():
    assert [familyplots.nice_limit(v) for v in (0.07, 0.3, 0.8, 1.0, 24.1, 41.0)] == \
        pytest.approx([0.1, 0.5, 1.0, 1.0, 25.0, 50.0])


def test_field_limits_are_shared_by_every_quantity():
    rows = [pd.DataFrame({"kn": 1.0, "quantity": q, "valid": True,
                          "rel": np.linspace(-a, a, 200)})
            for q, a in zip(familyplots.QUANTITIES, (0.05, 0.1, 0.3, 0.2))]
    limits = familyplots.field_limits(pd.concat(rows, ignore_index=True))
    assert {v["limit"] for v in limits.values()} == {0.5}
