"""Plate-unigas family comparison: discovery, lines, errors, outputs."""
from __future__ import annotations

import numpy as np
import pytest
import yaml
from plate_family_fixtures import write_case

from plumetools.plateugf import family


def test_discover_sorts_and_skips(tmp_path):
    write_case(tmp_path, "Kn1_zD50", kn=1.0, zd=50)
    write_case(tmp_path, "Kn10_zD25", kn=10.0, zd=25)
    (tmp_path / "Kn0p1_zD25").mkdir()                       # running, no results
    cases, skipped = family.discover_cases(tmp_path)
    assert [c.name for c in cases] == ["Kn10_zD25", "Kn1_zD50"]
    assert "Kn0p1_zD25" in skipped and "results" in skipped["Kn0p1_zD25"]


def test_malformed_yaml_is_skipped_not_raised(tmp_path):
    d = write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25)
    (d / "results" / "cai_comparison.yaml").write_text("{: bad")
    cases, skipped = family.discover_cases(tmp_path)
    assert cases == [] and "Kn1_zD25" in skipped


def test_missing_column_names_it(tmp_path):
    d = write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25)
    p = d / "results" / "plate_loads.csv"
    p.write_text(p.read_text().replace("fD_x_pa", "fDx"))
    _, skipped = family.discover_cases(tmp_path)
    assert "fD_x_pa" in skipped["Kn1_zD25"]


def test_startup_leg_is_loaded_and_marked(tmp_path):
    write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25, leg="startup")
    (case,), _ = family.discover_cases(tmp_path)
    assert case.leg == "startup" and case.zd == 25 and case.kn == 1.0
    assert case.standoff_m == pytest.approx(5.0) and len(case.faces) == 144


def test_line_rows_selected_once_despite_jitter(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25, n=12, jitter=5e-7))
    for line in ("along_y", "along_z"):
        t = family.line_table(case, line)
        assert len(t) == 12 and t["s_m"].is_monotonic_increasing


def test_known_error_and_normalisation(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))
    t = family.line_table(case, "along_y")
    assert np.nanmax(np.abs(t["p_rel"] - 0.1)) < 1e-12          # sim = 1.1 * Cai
    assert t["p_cai"].iloc[0] == pytest.approx(1.0)              # p/p_C0 at the centre face
    assert t["tau_cai"].max() == pytest.approx(1.0)
    assert t["s_over_H"].iloc[-1] == pytest.approx(5.75 / 5.0)
    assert t["p_abs"].iloc[0] == pytest.approx(0.1)


def test_floor_masks_zero_shear_without_nan_in_abs(tmp_path):
    case = family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25, zero_centre_shear=True))
    t = family.face_table(case)
    assert t["tau_rel"].isna().sum() >= 1 and t["tau_abs"].notna().all()
    assert np.isfinite(t["tau_rel"].dropna()).all()
    assert {"y_over_H", "z_over_H"} <= set(t.columns) and set(t["line"]) == {"face"}


def test_totals_regions_and_weighting(tmp_path):
    cases = [family.load_case(write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25))]
    tot = family.totals_table(cases)
    assert set(tot["region"]) == {"along_y", "along_z", "face"}
    assert len(tot) == 9
    assert tot.query("quantity == 'p'")["rms_rel"].to_numpy() == pytest.approx(0.1)


def test_write_outputs_files_and_metadata(tmp_path):
    for kn, zd in ((10.0, 25), (1.0, 25), (1.0, 50)):
        write_case(tmp_path / "C", f"Kn{kn:g}_zD{zd}", kn=kn, zd=zd)
    (tmp_path / "C" / "Kn0p1_zD25").mkdir()
    cases, skipped = family.discover_cases(tmp_path / "C")
    family.write_outputs(cases, skipped, tmp_path / "out", draw=False)
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"lines.csv", "face_error.csv", "totals.csv", "integrated.csv",
            "moments.csv", "pivots.yaml", "metadata.yaml"} <= names
    meta = yaml.safe_load((tmp_path / "out" / "metadata.yaml").read_text())
    assert {"p", "tau", "q", "s_over_H", "s_cp_over_H", "eps"} <= set(meta["nomenclature"])
    assert meta["pivots"]["station_cm"]["placeholder"] is True
    assert meta["skipped"] == {"Kn0p1_zD25": "no results/ (not post-processed yet)"}
    assert meta["cases"]["Kn1_zD50"]["summary_check"] < 1e-9
    assert "judged" in meta["note"]


def test_main_returns_1_when_nothing_loads(tmp_path):
    (tmp_path / "C").mkdir()
    assert family.main([str(tmp_path / "C"), str(tmp_path / "out"), "--no-figures"]) == 1


def test_main_runs_and_reports(tmp_path, capsys):
    write_case(tmp_path / "C", "Kn1_zD25", kn=1.0, zd=25)
    assert family.main([str(tmp_path / "C"), str(tmp_path / "out"), "--no-figures"]) == 0
    assert "Kn1_zD25" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["summary_keys", "time_mismatch", "truncated_csv", "face_count"])
def test_half_written_results_are_skipped(tmp_path, damage):
    d = write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25) / "results"
    if damage == "summary_keys":
        (d / "plate_summary.yaml").write_text("time: '1.0'\nsymmetry_multiplicity: 4\n")
    elif damage == "time_mismatch":
        (d / "cai_comparison.yaml").write_text("time: '2.0'\nleg: sampling\nfaces: 144\n")
    elif damage == "truncated_csv":
        text = (d / "cai_comparison.csv").read_text()
        (d / "cai_comparison.csv").write_text(text[: len(text) - 40])
    else:
        (d / "cai_comparison.yaml").write_text("time: '1.0'\nleg: sampling\nfaces: 150\n")
    cases, skipped = family.discover_cases(tmp_path)
    assert cases == [] and "Kn1_zD25" in skipped


def test_unreadable_bytes_are_skipped(tmp_path):
    d = write_case(tmp_path, "Kn1_zD25", kn=1.0, zd=25)
    (d / "case.yaml").write_bytes(b"\xff\xfe\x00bad")
    assert family.discover_cases(tmp_path)[0] == []
