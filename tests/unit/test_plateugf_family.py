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
