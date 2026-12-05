"""Matched Cai / free-twin / plate diagnostics (plumetools.plateugf.diagnostics)."""
from __future__ import annotations

import os

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from plumetools.plateugf import diagio, diagnostics

ROOT = Path(__file__).resolve().parents[2]
# The production case is gitignored: read (never written) from the main checkout
# when run in a worktree; PLATE_PRODUCTION_CASE overrides.
PRODUCTION = Path(os.environ.get(
    "PLATE_PRODUCTION_CASE",
    "/scratch/torresfa/OpenFOAM/rarefiedPlume/cases/plate-unigas/Cases/Kn100_zD25"))
TAU = 0.5


def _case(tmp: Path, name: str, *, blocks, rows=None, planes=True, version=1) -> Path:
    case = tmp / name
    case.mkdir(parents=True)
    (case / "case.yaml").write_text(yaml.safe_dump({"domain": {"symmetry_planes": ["y", "z"]}}))
    seg = case / "postProcessing" / "plateDiagnostics" / "0"
    seg.mkdir(parents=True)
    head = [f"# plateDiagnostics blocks v{version}", f"# blockInterval {TAU}", "# sphereRadii 1 2",
            "# theta 90 90", "# planes 5 17.07 5.94" if planes else "# planes",
            "# bandsY 0 10 10", "# bandsZ 0 5 5", "# cos 4"]
    if version == 2:
        head.append("# hits 8")
    head.append("# columns block tStart tEnd sumDt tally i j value")
    (seg / "blocks.dat").write_text("\n".join(head + [" ".join(map(str, b)) for b in blocks]) + "\n")
    rows = rows if rows is not None else []
    cols = diagio.HISTORY_COLUMNS if version == 1 else diagio.HISTORY_COLUMNS_V2
    hist = [f"# plateDiagnostics history v{version}", "# wallPatch plate", "# columns " + " ".join(cols),
            "# kinds " + " ".join(diagio.HISTORY_KINDS), "# units " + " ".join(diagio.HISTORY_UNITS)]
    body = [" ".join(f"{r.get(c, 0.0):.10g}" for c in cols) for r in rows]
    (seg / "history.dat").write_text("\n".join(hist + body) + "\n")
    return case


def _block(k, tally, i, j, value, sum_dt=TAU):
    return (k, k * TAU, (k + 1) * TAU, sum_dt, tally, i, j, value)


def test_solid_angle_applied_once(tmp_path):
    blocks = [_block(0, "sphereOut", 0, j, 1.0, sum_dt=1.0) for j in range(90)]
    case = _case(tmp_path, "free", blocks=blocks)
    df, scal = diagnostics.angular(case, t0=0.0, cai=False)
    r0 = df[df["R_m"] == 1.0]
    omega = 2 * math.pi * (np.cos(np.radians(r0["theta_lo"])) - np.cos(np.radians(r0["theta_hi"])))
    assert (r0["dmdOmega_out"] * omega).sum() == pytest.approx(360.0)
    assert r0["dmdOmega_out"].to_numpy() == pytest.approx(4.0 / omega.to_numpy())
    assert scal[1.0]["mdot_out"] == pytest.approx(360.0)


def test_theta50_isotropic(tmp_path):
    edges = np.radians(np.arange(91.0))
    omega = 2 * math.pi * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    blocks = [_block(0, "sphereOut", 0, j, float(omega[j])) for j in range(90)]
    case = _case(tmp_path, "free", blocks=blocks)
    _, scal = diagnostics.angular(case, t0=0.0, cai=False)
    assert scal[1.0]["theta50"] == pytest.approx(60.0, abs=0.05)
    assert scal[1.0]["theta90"] == pytest.approx(math.degrees(math.acos(0.1)), abs=0.05)


def test_angular_window_drops_startup_blocks(tmp_path):
    blocks = [_block(0, "sphereOut", 0, 0, 100.0), _block(1, "sphereOut", 0, 0, 1.0),
              _block(2, "sphereOut", 0, 0, 1.0)]
    case = _case(tmp_path, "free", blocks=blocks)
    _, scal = diagnostics.angular(case, t0=TAU, cai=False)
    assert scal[1.0]["mdot_out"] == pytest.approx(4 * 2.0 / (2 * TAU))


def _rows(n=40, **values):
    return [{"step": i + 1, "t": (i + 1) * 0.1, "dt": 0.1, **values} for i in range(n)]


def test_heat_budget_log_additive(tmp_path):
    rows = _rows(mInc=2e-3, Ein=0.5, Eout=0.2, Q=3.0, mIncUp=1e-3, QUp=2.0, mInj=1e-2)
    case = _case(tmp_path, "plate", blocks=[], rows=rows)
    h = diagnostics.heat_budget(case, t0=0.0, cai={"mdot_inc": 0.03, "Q": 50.0})
    assert h["mdot_inc"] == pytest.approx(4 * 1e-3 / 0.1)
    assert h["Q"] == pytest.approx(4 * 2.0)
    assert h["e_net"] == pytest.approx(h["Q"] / h["mdot_inc"])
    assert h["ln_ratio_Q"] == pytest.approx(h["ln_ratio_mdot"] + h["ln_ratio_e"], rel=1e-12)
    assert h["whole"]["Q"] == pytest.approx(4 * 3.0)
    assert h["whole"]["Edot_in"] - h["whole"]["Edot_out"] == pytest.approx(4 * 0.3 / 0.1)


def test_capture_normalised_by_own_injection(tmp_path):
    free_blocks = [_block(k, t, 0, 0, v) for k in range(4)
                   for t, v in (("planeRectFwd", 3.0), ("planeRectBwd", 1.0), ("mInj", 10.0))]
    free = _case(tmp_path, "free", blocks=free_blocks)
    plate = _case(tmp_path, "plate", blocks=[], rows=_rows(mIncUp=0.5, mInj=2.0))
    c = diagnostics.capture(free, plate, t0_free=0.0, t0_plate=0.0,
                            cai={"f": 0.25, "mdot_inj": 1.0})
    assert c["f_free_fwd"] == pytest.approx(0.3)
    assert c["f_free_net"] == pytest.approx(0.2)
    assert c["f_plate_inc"] == pytest.approx(0.25)
    assert c["plate_over_free"] == pytest.approx(0.25 / 0.3)
    assert c["plate_over_cai"] == pytest.approx(1.0)


@pytest.mark.skipif(not (PRODUCTION / "results" / "cai_comparison.yaml").is_file(),
                    reason="production plate case not present")
def test_reproduce_existing_on_production_case():
    r = diagnostics.reproduce_existing(PRODUCTION)
    assert r["ok"], r["items"]
    assert {"normal_force_sim_n", "heat_load_sim_w", "shear_sim_n", "heat_load_w"} <= set(r["items"])


@pytest.mark.skipif(not (PRODUCTION / "results" / "cai_comparison.yaml").is_file(),
                    reason="production plate case not present")
def test_spanwise_matches_half_plate():
    from plumetools.plateugf import family, post
    df, scal = diagnostics.spanwise(PRODUCTION, blocks=False)
    loads = post.read_plate(PRODUCTION)
    half = family.half_plate(loads.centres, loads.force_density * loads.areas[:, None], "y")
    assert scal["y"]["F_half"] == pytest.approx(half["F_half_N"], rel=1e-12)
    assert scal["y"]["arm"] == pytest.approx(half["M_half_Nm"] / half["F_half_N"], rel=1e-12)
    last = df[df["axis"] == "y"].iloc[-1]
    assert last["cumfrac_sim"] == pytest.approx(1.0) and last["cumfrac_cai"] == pytest.approx(1.0)
    assert np.all(np.diff(df[df["axis"] == "y"]["s_m"]) > 0)


def test_history_window_excludes_boundary_step_rounded_up(tmp_path):
    t0 = 0.0108635238470607
    rows = [{"step": 1, "t": 0.01086352385, "dt": 1e-5, "mIncUp": 1.0, "QUp": 100.0, "mInj": 1.0},
            {"step": 2, "t": 0.0108735, "dt": 1e-5, "mIncUp": 1.0, "QUp": 1.0, "mInj": 1.0}]
    case = _case(tmp_path, "plate", blocks=[], rows=rows)
    assert diagnostics.heat_budget(case, t0=t0, cai=False)["Q"] == pytest.approx(4.0)


def _first_case(tmp, **extra):
    rows = _rows(mInc=2e-3, mIncFirst=1.5e-3, mIncUp=1e-3, mIncUpFirst=0.8e-3, QUp=2.0,
                 QUpFirst=1.8, Ein=0.5, EinFirst=0.4, Eout=0.2, EoutFirst=0.15, mInj=1e-2, **extra)
    blocks = [_block(k, "wallHits", i, 0, v) for k in range(8) for i, v in ((0, 3.0), (1, 1.0))]
    return _case(tmp, "plate", blocks=blocks, rows=rows, version=2)


def test_first_hits_metrics(tmp_path):
    case = _first_case(tmp_path)
    f = diagnostics.first_hits(case, t0=0.0, inj_rate=4 * 1e-2 / 0.1,
                               cai={"mdot_inc": 0.03, "Q": 50.0})
    assert f["f_first"] == pytest.approx(0.15, rel=1e-12)
    assert f["f_first_up"] == pytest.approx(0.08, rel=1e-12)
    assert f["hits_per_molecule"] == pytest.approx(2.0 / 1.5, rel=1e-12)
    assert f["e_first"] == pytest.approx(1.8 / 0.8e-2, rel=1e-12)
    assert f["e_repeat"] == pytest.approx(0.2 / 0.2e-2, rel=1e-12)
    assert f["e_cai"] == pytest.approx(50.0 / 0.03)
    assert f["ln_ratio_mdot_first"] == pytest.approx(math.log(4 * 0.8e-2 / 0.03), rel=1e-12)
    assert f["hit_number_fraction"][:2] == pytest.approx([0.75, 0.25])
    assert len(f["hit_number_fraction"]) == 8 and f["flags"] == []


def test_first_hits_null_for_v1(tmp_path):
    case = _case(tmp_path, "plate", blocks=[], rows=_rows(mInc=2e-3, mIncUp=1e-3, mInj=1e-2))
    assert diagnostics.first_hits(case, t0=0.0, inj_rate=0.4, cai=False) is None


def test_first_hits_exceed_flag(tmp_path):
    case = _first_case(tmp_path)
    f = diagnostics.first_hits(case, t0=0.0, inj_rate=0.01, cai=False)
    assert "first_hits_exceed_injected" in f["flags"]
