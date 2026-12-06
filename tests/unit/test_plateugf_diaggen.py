"""The plate-diagnostics study: free-plume twins and the uniGasPlateDiagnostics entry."""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from plumetools.cai2012ugf.settings import load_settings
from plumetools.nozzleplume import workflow
from plumetools.nozzleplume.config import load_case_config
from plumetools.plateugf import collisionless, diagdict, dictionaries, generation

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "cases" / "plate-diagnostics"
PRODUCTION = ROOT / "cases" / "plate-unigas"


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    d = tmp_path_factory.mktemp("plate-diagnostics")
    shutil.copy(STUDY / "study.yaml", d / "study.yaml")
    shutil.copytree(STUDY / "baseCase", d / "baseCase")
    return d


@pytest.fixture(scope="module")
def generated(study):
    generation.generate(study, estimate=False)
    return study / "Cases"


def _raw(case_dir: Path) -> dict:
    return yaml.safe_load((case_dir / "case.yaml").read_text())


KNS = ["Kn100", "Kn10", "Kn1", "Kn0p1", "Kn0p01", "Kn0p001", "Kn0p0001"]


def test_generate_full_matrix_dry_run(study):
    names = [e.name for e in generation.generate(study, dry_run=True, estimate=False)]
    assert names == ([f"{kn}_zD{zd}" for kn in KNS for zd in (25, 50, 100)]
                     + [f"{kn}_free" for kn in KNS])


def test_entry_renders_all_keys(generated):
    text = diagdict.render_entry(_raw(generated / "Kn100_zD25"), sampling_leg_s=0.03)
    for needle in ("fieldModel              uniGasPlateDiagnostics;", "sphereRadii (1 2 4);",
                   "nThetaBins 90;", "thetaMaxDeg 90;", "bandsY (0 17.07 40);",
                   "bandsZ (0 5.94 20);", "nCosBins 18;", "blockInterval 0.0003;",
                   "flushRows 2000;", "surfaceClearanceFraction 0.5;", "wallPatch plate;",
                   "backflowPatch nozzle;", "origin (0 0 0);", "typeIds (Ar);"):
        assert needle in text, needle
    twin = diagdict.render_entry(_raw(generated / "Kn100_free"), sampling_leg_s=0.03)
    assert "wallPatch" not in twin
    assert "planes ( { x 5; halfY 17.07; halfZ 5.94; } );" in twin


def test_default_block_interval(generated):
    raw = _raw(generated / "Kn100_zD25")
    u0 = 2.0 * math.sqrt(2.0 * 1.380649e-23 * 300.0 / 6.63e-26)
    assert diagdict.default_block_interval(raw) == pytest.approx(3 * 7.0 / u0 / 100, rel=1e-9)
    assert diagdict.default_block_interval(raw, sampling_leg_s=0.05) == pytest.approx(5e-4)


def test_free_twin_config(generated):
    plate, twin = _raw(generated / "Kn100_zD25"), _raw(generated / "Kn100_free")
    assert twin["plate"] is None
    assert twin["domain"] == plate["domain"]
    assert twin["meta"]["case_name"] == "Kn100_free" and twin["meta"]["twin_of"] == "Kn100_zD25"
    box = [r for r in twin["mesh"]["refinement_regions"] if r["name"] == "virtualPlate"]
    assert box == [{"name": "virtualPlate", "level": plate["mesh"]["plate_refinement_level"],
                    "shape": "box", "x_min_m": 5.0, "x_max_m": 5.25, "y_min_m": 0.0,
                    "y_max_m": 17.07, "z_min_m": 0.0, "z_max_m": 5.94}]
    cones = [r for r in twin["mesh"]["refinement_regions"] if r["name"] != "virtualPlate"]
    assert cones == plate["mesh"]["refinement_regions"]
    diag = twin["plate_diagnostics"]
    assert diag["wall_patch"] is None
    assert diag["planes"] == [{"x_m": 5.0, "half_y_m": 17.07, "half_z_m": 5.94}]
    assert plate["plate_diagnostics"]["wall_patch"] == "plate"
    assert plate["plate_diagnostics"]["planes"] == []
    assert diag["bands_y"] == [0.0, 17.07, 40] and diag["bands_z"] == [0.0, 5.94, 20]
    load_case_config(generated / "Kn100_free" / "case.yaml")     # nozzleplume accepts it


@pytest.fixture(scope="module")
def written(generated):
    out = {}
    for name in ("Kn100_zD25", "Kn100_free"):
        case = workflow.load(generated / name)
        dictionaries.write_case_dictionaries(case, load_settings(generated / name))
        out[name] = generated / name
    return out


def test_boundaries_dict_without_plate(written):
    text = (written["Kn100_free"] / "system" / "boundariesDict").read_text()
    assert "plate" not in text and "uniGasDiffuseWallPatch" not in text
    assert "uniGasDiffuseWallPatch" in (written["Kn100_zD25"] / "system" / "boundariesDict").read_text()


def test_field_dict_keeps_existing_entries(written, tmp_path):
    from plumetools.cai2012ugf import dictionaries as ugf
    case_dir = written["Kn100_zD25"]
    case = workflow.load(case_dir)
    cfg_view, _, run_view = dictionaries.ugf_views(case)
    production = ugf.render_field_properties_dict(cfg_view, run_view, load_settings(case_dir))
    text = (case_dir / "system" / "fieldPropertiesDict").read_text()
    head, _, _ = production.rpartition("\n);")
    assert text.startswith(head)
    assert text.index("uniGasPlateDiagnostics") > text.rindex("uniGasVolFields")
    assert text.rstrip().endswith(production[len(head):].rstrip())


def test_collisionless_no_plate(generated):
    cfg = load_case_config(generated / "Kn100_free" / "case.yaml")
    model = collisionless.Model(cfg)
    pts = np.array([[1.0, 0.0, 0.0], [4.9, 0.3, 0.1], [5.1, 0.2, 0.2], [6.5, 3.0, 1.0], [2.0, 1.0, 1.0]])
    assert np.allclose(model.density(pts), model.plume(pts))
    assert np.all(model.plume(pts) > 0.0)            # no plate shadow behind x = 5


def test_autostop_block_copied_to_every_case(generated):
    cases = sorted(p for p in generated.iterdir() if p.is_dir())
    assert len(cases) == 28
    for case in cases:
        block = _raw(case)["autostop"]
        assert block["precision"] == 0.005
        assert block["min_sampling_plate_transits"] == 3.0
        assert block["enabled"] is True


def test_cube_domain_widens_y_and_z_only():
    from plumetools.plateugf import generation
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "cases" / "plate-diagnostics" / "baseCase"
    template = yaml.safe_load((root / "case.yaml").read_text())
    study = {"kn_cases": [{"name": "Kn1", "Kn": 1.0}], "standoffs_over_D": [25, 400],
             "domain_aspect": "cube"}
    near, far = [generation.case_config(template, p, {}) for p in generation.plan_cases(study, template)]
    d = {k: near["domain"][k] for k in ("x_max_m", "y_half_m", "z_half_m")}
    assert d == pytest.approx({"x_max_m": 7.0, "y_half_m": 19.07, "z_half_m": 19.07})
    d = {k: far["domain"][k] for k in ("x_max_m", "y_half_m", "z_half_m")}
    assert d == pytest.approx({"x_max_m": 82.0, "y_half_m": 82.0, "z_half_m": 82.0})
    del study["domain_aspect"]
    plain = generation.case_config(template, generation.plan_cases(study, template)[1], {})
    assert plain["domain"]["y_half_m"] == 19.07 and plain["domain"]["z_half_m"] == 7.94
