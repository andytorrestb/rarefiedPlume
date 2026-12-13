"""The resolution report across the plate-unigas-2 cases."""
from __future__ import annotations

import math

import pytest
import yaml

from plumetools.plateugf import resolutionfamily as fam

REGIONS = ("plume", "impingement", "wall", "downstream", "all")


def _stats(mx, frac=None):
    return {"n": 3, "max": mx, "p50": mx / 2, "p95": mx * 0.9, "p99": mx, "fraction_over_limit": frac}


def _report(case, g_max):
    region = {"cells": 10, "excluded": 1,
              "dsmc": {"cells": 6, "effective_spacing_over_mfp": _stats(0.8, 0.0),
                       "fraction_over_sub_cell_target": 0.5,
                       "time_step_mct_ratio": _stats(0.1, 0.0),
                       "particles_above_floor": _stats(40.0), "cells_below_particle_minimum": 0},
              "usp": {"cells": 3, "gradient_number": _stats(g_max, 1 / 3),
                      "split_flagged": 1, "split_flagged_fraction": 1 / 3}}
    regions = {name: dict(region) for name in REGIONS}
    regions["wall"] = dict(region, wall_normal_extent_over_mfp=_stats(2.0))
    return {"case": case, "time": "0.1", "standoff_m": 5.0, "limits": {}, "regions": regions}


def _write(root, case, g_max):
    path = root / case / "results" / "resolution.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(_report(case, g_max)))


def test_family_table_parses_names_and_regions(tmp_path):
    _write(tmp_path, "Kn0p01_zD25", 0.5)
    _write(tmp_path, "Kn0p01_free", 0.3)
    table = fam.family_table(tmp_path)
    assert len(table) == 10
    free = table[(table.case == "Kn0p01_free") & (table.region == "all")].iloc[0]
    assert math.isinf(free.zd) and free.kn == pytest.approx(0.01)
    plate = table[(table.case == "Kn0p01_zD25") & (table.region == "impingement")].iloc[0]
    assert plate.zd == 25.0
    assert plate.usp_G_max == pytest.approx(0.5)
    assert plate.dsmc_frac_over_sub_cell_target == pytest.approx(0.5)
    wall = table[(table.case == "Kn0p01_zD25") & (table.region == "wall")].iloc[0]
    assert wall.wall_extent_over_mfp_p95 == pytest.approx(1.8)


def test_case_without_report_is_skipped(tmp_path):
    _write(tmp_path, "Kn1_zD50", 0.1)
    (tmp_path / "Kn1_zD100").mkdir()
    table = fam.family_table(tmp_path)
    assert set(table.case) == {"Kn1_zD50"}


def test_heatmaps_written(tmp_path):
    _write(tmp_path / "Cases", "Kn0p01_zD25", 0.5)
    _write(tmp_path / "Cases", "Kn1_free", 0.3)
    written = fam.draw_heatmaps(fam.family_table(tmp_path / "Cases"), tmp_path / "out")
    assert len(written) == 9
    assert all(p.is_file() for p in written)
