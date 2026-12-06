"""The plate-diagnostics ``Allrun``'s auto-stop, with the stub OpenFOAM tools of
``test_allrun_rebalance`` and the real ``python -m plumetools.plateugf autostop``.

In ``stop`` mode the stub solver first runs ``STUB_HISTORY``: a settled
``history.dat`` from 0 to just before its stop time (start + ``STUB_STOP_STEP``,
0.7 of the startup cap here), as the real solver's history would be when the check
fires; so the real check says "stop" in both legs and every decision precedes
its stop write. ``AUTOSTOP_CHECK_S`` shortens the check cadence.

Spec: docs/superpowers/specs/2026-12-06-run-autostop-design.md (§4.2).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from test_allrun_rebalance import REPO, Family, _env, _make_case, foam_value, name

# named "plate": _make_case gives the plate families 0/decompositionWeight
DIAG = Family("plate", REPO / "cases" / "plate-diagnostics", "Kn100_zD25")
CHECK_S = "0.2"
STOP_FRACTION = 0.7                 # stop step, as a fraction of the startup cap (~1.5 plate transits)
MINIMA = dict(min_startup_plate_transits=0.5, settled_window_plate_transits=0.5,
              min_sampling_plate_transits=0.5)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="bash Allrun")


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """Tests/Kn100_zD25 of the diagnostics family, with its dictionaries (no mesh)."""
    import shutil
    root = tmp_path_factory.mktemp("family-diag")
    shutil.copy(DIAG.root / "study.yaml", root / "study.yaml")
    shutil.copytree(DIAG.root / "baseCase", root / "baseCase")
    env = _env(None)
    subprocess.run([sys.executable, "-c",
                    "import sys; from pathlib import Path; from plumetools.plateugf import generation;"
                    "generation.stage_tests(Path(sys.argv[1]))", str(root)],
                   check=True, env=env, timeout=60)
    case = root / "Tests" / DIAG.case
    subprocess.run([sys.executable, "-m", "plumetools.plateugf", "setup", "."], cwd=case,
                   check=True, env=env, timeout=60, capture_output=True)
    return DIAG, case


HISTORY_SCRIPT = """
import sys
from pathlib import Path
import numpy as np
from plumetools.plateugf import autostop, diagio
start, step_s = float(sys.argv[1]), float(sys.argv[2])
t_plate = autostop.plate_transit_s(Path("."))
step = t_plate / 1000.0
n = int(0.95 * (start + step_s) / step)
rng = np.random.default_rng(7)
seg = Path("postProcessing/plateDiagnostics/0")
seg.mkdir(parents=True, exist_ok=True)
lines = ["# plateDiagnostics history v2", "# wallPatch plate",
         "# columns " + " ".join(diagio.HISTORY_COLUMNS_V2), "# kinds -", "# units -"]
for i in range(n):
    row = dict.fromkeys(diagio.HISTORY_COLUMNS_V2, 0.0)
    row.update(step=i + 1, t=(i + 1) * step, dt=step, mInj=1e-9, nParcels=1e5)
    for col in ("Fx", "ShearAbsUp", "Q", "MHalfY"):
        row[col] = 1.0 + rng.normal(0.0, 0.002)
    lines.append(" ".join(f"{row[c]:.10g}" for c in diagio.HISTORY_COLUMNS_V2))
(seg / "history.dat").write_text("\\n".join(lines) + "\\n")
"""


def _autostop(case, **values) -> None:
    path = case.dir / "case.yaml"
    raw = yaml.safe_load(path.read_text())
    raw.setdefault("autostop", {}).update(values)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))


@pytest.fixture
def case(generated, tmp_path):
    family, source = generated
    c = _make_case((family, source), tmp_path)
    from plumetools.plateugf.workflow import run_window
    _autostop(c, **MINIMA)
    script = c.stub_dir / "history.py"
    script.write_text(HISTORY_SCRIPT)
    c.env["STUB_HISTORY"] = str(script)
    c.env["STUB_STOP_STEP"] = str(STOP_FRACTION * run_window(c.dir)[0])
    c.env["AUTOSTOP_CHECK_S"] = CHECK_S
    return c


def _window(case) -> tuple[float, float]:
    from plumetools.plateugf.workflow import run_window
    return run_window(case.dir)


def _solver_dicts(case) -> list[str]:
    n = int((case.stub_dir / "solver_calls").read_text())
    return [case.controldict(i) for i in range(n)]


def _log(case) -> str:
    p = case.dir / "autostop.log"
    return p.read_text() if p.exists() else ""


def test_startup_autostop_moves_window_and_runs_sampling(case):
    _autostop(case, min_sampling_plate_transits=1000.0)        # the sampling leg never auto-stops
    avg, end = _window(case)
    result = case.run(timeout=120, STUB_PLAN="stop:50,50 end:50,50")
    assert result.returncode == 0, result.stdout + result.stderr
    dicts = _solver_dicts(case)
    assert len(dicts) == 2
    assert "leg=startup" in _log(case) and "leg=sampling" not in _log(case)
    t_s = float(name(float(case.env["STUB_STOP_STEP"])))
    assert float(foam_value(dicts[1], "endTime")) == pytest.approx(t_s + (end - avg))
    assert _window(case)[0] == pytest.approx(t_s)


def test_sampling_autostop_finishes_run(case):
    result = case.run(timeout=120, STUB_PLAN="stop:50,50 stop:50,50")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "leg=startup" in _log(case) and "leg=sampling" in _log(case)
    from plumetools.plateugf.workflow import finished
    assert finished(case.dir)
    assert [c.split()[0] for c in case.tools()][-1] == "reconstructPar"


def test_no_autostop_file_disables(case):
    (case.dir / "NO_AUTOSTOP").touch()
    avg, end = _window(case)
    result = case.run(timeout=120, STUB_PLAN="end:50,50")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _log(case) == ""
    assert not (case.dir / ".autostop-state.json").exists()
    assert _window(case) == pytest.approx((avg, end))


def test_pending_stop_is_applied_on_resubmission(case):
    """A job killed after the stop write but before apply: the next Allrun applies
    the recorded stop first, then runs the sampling leg from t_s."""
    _autostop(case, min_sampling_plate_transits=1000.0)
    avg, end = _window(case)
    case.checkpoint("0.002", (50, 50))
    (case.dir / ".autostop-startup").write_text(json.dumps({"leg": "startup", "t": 0.002}))
    result = case.run(timeout=120, STUB_PLAN="end:50,50")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "leg=startup" in _log(case)
    dicts = _solver_dicts(case)
    assert len(dicts) == 1
    assert float(foam_value(dicts[0], "endTime")) == pytest.approx(0.002 + (end - avg))


def test_autostop_wins_over_rebalance(case):
    """Rebalancing on and an imbalanced split at the stop: no re-split before sampling."""
    _autostop(case, min_sampling_plate_transits=1000.0)
    case.checkpoint("0.002", (90, 10))
    (case.dir / ".autostop-startup").write_text(json.dumps({"leg": "startup", "t": 0.002}))
    result = case.run(timeout=120, REBALANCE_HOURS="0.01", STUB_PLAN="end:50,50")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "leg=startup" in _log(case)
    tools = [c.split()[0] for c in case.tools()]
    assert tools[0] == "mpirun"                                 # no reconstruct/decompose first
    rebalance = (case.dir / "rebalance.log").read_text() if (case.dir / "rebalance.log").exists() else ""
    assert "decision=go" not in rebalance


def test_check_error_never_stops_run(case):
    import shutil
    shutil.rmtree(case.dir / "postProcessing", ignore_errors=True)  # no history: check exits 2
    avg, end = _window(case)
    result = case.run(timeout=120, STUB_PLAN="end:50,50")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _log(case) == ""
    assert _window(case) == pytest.approx((avg, end))
    assert len(_solver_dicts(case)) == 2


def test_allclean_removes_autostop_files(case):
    names = ("autostop.log", "log.autostop", ".autostop-state.json", ".autostop-startup",
             ".autostop-startup.applied", ".autostop-sampling.stale")
    for n in names:
        (case.dir / n).write_text("x")
    subprocess.run(["bash", "./Allclean"], cwd=case.dir, check=True, capture_output=True, timeout=60)
    assert [n for n in names if (case.dir / n).exists()] == []
