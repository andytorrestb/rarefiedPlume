"""Plate family: collisional flow correction factors and quadrant centres of pressure."""
from __future__ import annotations

import math

import pytest
from plate_family_fixtures import build_tables, write_case

from plumetools.plateugf import corrections, family


def _study(tmp_path, kns=(10.0, 1.0, 0.1), zds=(25, 50)):
    path = tmp_path / "study.yaml"
    path.write_text("kn_cases:\n" + "".join(f"  - {{name: x, Kn: {k}}}\n" for k in kns)
                    + f"standoffs_over_D: [{', '.join(str(z) for z in zds)}]\n")
    return path


def test_study_grid_reads_matrix_and_tolerates_missing(tmp_path):
    assert corrections.study_grid(_study(tmp_path)) == ([10.0, 1.0, 0.1], [25.0, 50.0])
    assert corrections.study_grid(tmp_path / "nope.yaml") == ([], [])


def test_factors_match_family_tables_and_pending_fills_grid(tmp_path):
    _, _, _, integrated, moments = build_tables(tmp_path, [(10.0, 25), (1.0, 50)])
    corr = corrections.correction_table(integrated, moments, _study(tmp_path))
    assert set(corr["load"]) == set(corrections.LOADS)
    assert len(corr) == 4 * 3 * 2                       # loads x Kn_e x H/D of the study
    done = corr[~corr["pending"]]
    assert len(done) == 4 * 2 and corr[corr["pending"]]["factor"].isna().all()
    whole = integrated[integrated["scope"] == "whole"].set_index(["case", "quantity"])
    f = done.set_index(["load", "kn", "zd"])["factor"]
    assert f[("force", 10.0, 25.0)] == pytest.approx(whole.loc[("Kn10_zD25", "Fx_N"), "ratio"])
    assert f[("shear", 1.0, 50.0)] == pytest.approx(whole.loc[("Kn1_zD50", "tau_int_N"), "ratio"])
    assert f[("heat", 1.0, 50.0)] == pytest.approx(whole.loc[("Kn1_zD50", "Q_W"), "ratio"])
    m = moments[(moments["case"] == "Kn10_zD25") & (moments["item"] == "half_y")]
    m = m.set_index("source")["M_half_Nm"]
    assert f[("moment", 10.0, 25.0)] == pytest.approx(m["sim_whole"] / m["cai"])


def test_grid_without_study_comes_from_data(tmp_path):
    _, _, _, integrated, moments = build_tables(tmp_path, [(10.0, 25), (1.0, 50)])
    corr = corrections.correction_table(integrated, moments, study=None)
    assert len(corr) == 4 * 2 * 2 and corr["pending"].sum() == 4 * 2


def test_cop_has_cai_reference_row_per_standoff(tmp_path):
    _, _, _, _, moments = build_tables(tmp_path, [(10.0, 25), (1.0, 25)])
    cop = corrections.cop_table(moments, _study(tmp_path))
    cai = cop[cop["source"] == "cai"]
    assert len(cai) == 2 and cai["kn"].isna().all()
    assert not cai[cai["zd"] == 25]["pending"].iloc[0] and cai[cai["zd"] == 50]["pending"].iloc[0]
    row = cop[(cop["source"] == "dsmc") & (cop["kn"] == 10.0) & (cop["zd"] == 25)].iloc[0]
    half = moments[(moments["case"] == "Kn10_zD25") & (moments["source"] == "sim_whole")]
    half = half.set_index("item")["s_cp_m"]
    assert (row["y_cp_m"], row["z_cp_m"]) == pytest.approx((half["half_y"], half["half_z"]))
    assert math.isnan(cop[(cop["kn"] == 0.1) & (cop["zd"] == 25)]["y_cp_m"].iloc[0])


def test_write_tables_markdown_and_figure(tmp_path):
    _, _, _, integrated, moments = build_tables(tmp_path, [(10.0, 25), (0.1, 50)])
    paths = corrections.write(integrated, moments, tmp_path / "out", study=_study(tmp_path))
    names = {p.name for p in paths}
    assert names == {"correction_factors.csv", "centre_of_pressure.csv", "correction_factors.md",
                     "correction_factors.png", "correction_factors.pdf"}
    assert all(p.stat().st_size > 0 for p in paths)
    md = (tmp_path / "out" / "correction_factors.md").read_text()
    assert md.startswith(f"# {corrections.TITLE}") and "pending" in md
    assert "Cai (collisionless)" in md and "†" in md     # Kn 0.1 is a startup-leg fixture


def test_family_write_outputs_includes_corrections(tmp_path):
    for kn, zd in ((10.0, 25), (1.0, 50)):
        write_case(tmp_path / "C", f"Kn{kn:g}_zD{zd}", kn=kn, zd=zd)
    cases, skipped = family.discover_cases(tmp_path / "C")
    family.write_outputs(cases, skipped, tmp_path / "out", draw=False)
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"correction_factors.csv", "centre_of_pressure.csv", "correction_factors.md"} <= names
    assert "correction_factors.png" not in names
