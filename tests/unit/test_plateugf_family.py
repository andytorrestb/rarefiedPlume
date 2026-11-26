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
