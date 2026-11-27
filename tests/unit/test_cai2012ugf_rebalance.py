from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from plumetools.cai2012ugf.rebalance import (
    CLOUD,
    RebalanceError,
    cell_counts,
    clear_averages,
    decide,
    log,
    walltime_left,
    write_measured_weights,
    write_rebalance_dict,
    imbalance,
    lagrangian_count,
    rank_counts,
    unreset_averages,
)

HEADER = """FoamFile
{{
    version     2.0;
    format      {fmt};
    class       {cls};
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""


def write_rank_typeid(root, n, time, body, fmt="ascii"):
    d = root / f"processor{n}" / time / "lagrangian" / CLOUD
    d.mkdir(parents=True)
    (d / "typeId").write_text(
        HEADER.format(fmt=fmt, cls="labelField", obj="typeId") + body + "\n")
    return d / "typeId"


def write_vol_method(root, n, time, name, n_time_steps, time_counter):
    d = root / f"processor{n}" / time / "uniform"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"volFieldsMethod_{name}").write_text(
        HEADER.format(fmt="ascii", cls="dictionary", obj=f"volFieldsMethod_{name}")
        + f"nTimeSteps      {n_time_steps};\n\ntimeCounter     {time_counter};\n\n"
        "rhoNMean        16886 { 0 };\n")


def test_counts_read_every_list_form(tmp_path):
    for n, body in ((0, "264{0}"), (1, "0()"), (2, "3\n(\n1\n2\n3\n)")):
        write_rank_typeid(tmp_path, n, "0.1", body)
    (tmp_path / "processor3" / "0.1").mkdir(parents=True)
    assert rank_counts(tmp_path, "0.1").tolist() == [264, 0, 3, 0]


def test_processor_order_is_numeric(tmp_path):
    for n in range(11):
        write_rank_typeid(tmp_path, n, "0.1", f"{n}{{0}}")
    assert rank_counts(tmp_path, "0.1").tolist() == list(range(11))


def test_binary_header_is_refused(tmp_path):
    p = write_rank_typeid(tmp_path, 0, "0.1", "5{0}", fmt="binary")
    with pytest.raises(RebalanceError):
        lagrangian_count(p)


def test_imbalance_matches_unigas_log():
    assert imbalance(np.array([1, 1, 1, 5])) == pytest.approx(1.5)
    assert imbalance(np.zeros(4)) == 0.0


def test_zeroed_averages_pass_and_live_ones_are_named(tmp_path):
    write_vol_method(tmp_path, 0, "0.1", "Ar", 0, 0)
    write_vol_method(tmp_path, 1, "0.1", "Ar", 40, 40)
    write_vol_method(tmp_path, 1, "0.1", "ArWindow", 0, 0)
    bad = unreset_averages(tmp_path, "0.1")
    assert [p.relative_to(tmp_path).as_posix() for p in bad] == [
        "processor1/0.1/uniform/volFieldsMethod_Ar"]


def test_one_live_counter_is_enough(tmp_path):
    write_vol_method(tmp_path, 0, "0.1", "Ar", 0, 3)
    assert len(unreset_averages(tmp_path, "0.1")) == 1


def test_missing_counter_entry_is_not_reset(tmp_path):
    d = tmp_path / "processor0" / "0.1" / "uniform"
    d.mkdir(parents=True)
    (d / "volFieldsMethod_Ar").write_text(
        HEADER.format(fmt="ascii", cls="dictionary", obj="x") + "nTimeSteps      0;\n")
    assert len(unreset_averages(tmp_path, "0.1")) == 1


# ---- measured weights, dict, cleanup, decision, CLI -------------------------

def write_owner(root, n_cells):
    d = root / "constant" / "polyMesh"
    d.mkdir(parents=True, exist_ok=True)
    (d / "owner").write_text(
        HEADER.format(fmt="ascii", cls="labelList", obj="owner").replace(
            "    object", f'    note        "nPoints:123  nCells:{n_cells}  nFaces:9  nInternalFaces:5";\n    object')
        + "0\n(\n)\n")


def write_positions(root, time, cells):
    d = root / time / "lagrangian" / CLOUD
    d.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"(0.1 0.2 0.3) {c}" for c in cells)
    (d / "positions").write_text(
        HEADER.format(fmt="ascii", cls="Cloud<uniGasParcel>", obj="positions")
        + f"{len(cells)}\n(\n{body}\n)\n")


def make_case(root, per_rank, time="0.1", n_cells=5):
    """Balanced-or-not case: per_rank particles on each rank, averages reset."""
    write_owner(root, n_cells)
    write_positions(root, time, [0] * sum(per_rank))
    for n, c in enumerate(per_rank):
        write_rank_typeid(root, n, time, f"{c}{{0}}")
        write_vol_method(root, n, time, "Ar", 0, 0)


def test_cell_counts_from_positions(tmp_path):
    write_owner(tmp_path, n_cells=5)
    write_positions(tmp_path, "0.1", cells=[0, 3, 3, 4])
    assert cell_counts(tmp_path, "0.1").tolist() == [1, 0, 0, 2, 1]


def test_weights_are_counts_plus_cell_cost(tmp_path):
    from plumetools.foamio.volfield import read_internal_field
    write_owner(tmp_path, n_cells=5)
    write_positions(tmp_path, "0.1", cells=[0, 3, 3, 4])
    path = write_measured_weights(tmp_path, "0.1")
    assert path == tmp_path / "0.1" / "decompositionWeight"
    assert np.allclose(read_internal_field(path), [2, 1, 1, 3, 2])


def test_rebalance_dict_keeps_rank_count(tmp_path):
    src = tmp_path / "decomposeParDict"
    src.write_text("numberOfSubdomains 192;\nmethod simple;\ncoeffs { n (4 6 8); }\n")
    out = write_rebalance_dict(tmp_path, src)
    assert out == tmp_path / "system" / "decomposeParDict.rebalance"
    text = out.read_text()
    assert "numberOfSubdomains 192;" in text and "method scotch;" in text
    assert "weightField decompositionWeight;" in text and "simple" not in text


def test_clear_removes_only_averaging_state(tmp_path):
    for n in (0, 1):
        write_vol_method(tmp_path, n, "0.1", "Ar", 5, 5)
        write_vol_method(tmp_path, n, "0.1", "ArWindow", 5, 5)
        (tmp_path / f"processor{n}" / "0.1" / "uniform" / "time").write_text("t")
    write_vol_method(tmp_path, 0, "0.2", "Ar", 5, 5)  # other time untouched
    top = tmp_path / "0.1" / "uniform"
    top.mkdir(parents=True)
    (top / "volFieldsMethod_Ar").write_text("x")
    (top / "lagrangian").write_text("x")
    assert clear_averages(tmp_path, "0.1") == 5
    assert not list(tmp_path.glob("**/0.1/uniform/volFieldsMethod_*"))
    assert (tmp_path / "processor1" / "0.1" / "uniform" / "time").is_file()
    assert (top / "lagrangian").is_file()
    assert (tmp_path / "processor0" / "0.2" / "uniform" / "volFieldsMethod_Ar").is_file()


def test_decide_refuses_live_averages_first(tmp_path):
    make_case(tmp_path, [100, 1, 1, 1])
    write_vol_method(tmp_path, 1, "0.1", "Ar", 40, 40)
    d = decide(tmp_path, "0.1", walltime_left_s=10, min_walltime_s=7200)
    assert d.go is False and "volFieldsMethod_Ar" in d.reason


def test_decide_refuses_short_walltime(tmp_path):
    make_case(tmp_path, [100, 1, 1, 1])
    d = decide(tmp_path, "0.1", walltime_left_s=3600)
    assert d.go is False and "walltime" in d.reason.lower()


def test_decide_unlimited_walltime_outside_pbs(tmp_path, monkeypatch):
    monkeypatch.delenv("PBS_JOBID", raising=False)
    assert walltime_left() is None
    make_case(tmp_path, [100, 1, 1, 1])
    d = decide(tmp_path, "0.1", walltime_left_s=None)
    assert d.go is True and d.total == 103 and d.imbalance > 0.5


def test_decide_skips_balanced(tmp_path):
    make_case(tmp_path, [10, 10, 10, 12])  # imbalance ~0.09
    d = decide(tmp_path, "0.1", walltime_left_s=None)
    assert d.go is False and "imbalance" in d.reason


def test_decide_refuses_missing_time(tmp_path):
    make_case(tmp_path, [100, 1])
    d = decide(tmp_path, "9.9", walltime_left_s=None)
    assert d.go is False and "processor0/9.9" in d.reason


def test_decide_refuses_zero_particles(tmp_path):
    make_case(tmp_path, [0, 0])
    d = decide(tmp_path, "0.1", walltime_left_s=None)
    assert d.go is False and "no particles" in d.reason


def test_walltime_left_parses_qstat(tmp_path, monkeypatch):
    fake = tmp_path / "bin"
    fake.mkdir()
    q = fake / "qstat"
    q.write_text("#!/bin/sh\necho '    Walltime.Remaining = 330040'\n")
    q.chmod(0o755)
    monkeypatch.setenv("PBS_JOBID", "1.x")
    monkeypatch.setenv("PATH", f"{fake}:/usr/bin:/bin")
    assert walltime_left() == 330040
    q.write_text("#!/bin/sh\nexit 1\n")
    assert walltime_left() is None


def test_log_appends_key_values(tmp_path):
    log(tmp_path, event="rebalance", total=5)
    log(tmp_path, event="again")
    lines = (tmp_path / "rebalance.log").read_text().splitlines()
    assert len(lines) == 2 and "event=rebalance total=5" in lines[0]


def run_cli(*args):
    # Never let the surrounding PBS job's id reach `decide` (it would qstat the real walltime).
    env = {k: v for k, v in os.environ.items() if k != "PBS_JOBID"}
    return subprocess.run([sys.executable, "-m", "plumetools.cai2012ugf.rebalance", *args],
                          capture_output=True, text=True, env=env)


def test_cli_decide_prints_evalable_lines(tmp_path, monkeypatch):
    make_case(tmp_path, [100, 1, 1, 1])
    r = run_cli("decide", str(tmp_path), "--time", "0.1")
    assert r.returncode == 0
    kv = dict(line.split("=", 1) for line in r.stdout.splitlines())
    assert kv["REBALANCE"] == "1" and kv["REBALANCE_TOTAL"] == "103"
    assert float(kv["REBALANCE_IMBALANCE"]) > 0.5
    r = run_cli("total", str(tmp_path), "--time", "0.1")
    assert r.returncode == 0 and r.stdout.strip() == "103"


def test_cli_decide_no_go_has_reason_on_stderr(tmp_path):
    make_case(tmp_path, [10, 10])
    r = run_cli("decide", str(tmp_path), "--time", "0.1")
    assert r.returncode == 0 and "REBALANCE=0" in r.stdout and "imbalance" in r.stderr


def test_cli_other_steps(tmp_path):
    write_owner(tmp_path, 5)
    write_positions(tmp_path, "0.1", [0, 1])
    write_vol_method(tmp_path, 0, "0.1", "Ar", 1, 1)
    src = tmp_path / "d"
    src.write_text("numberOfSubdomains 4;\n")
    for args in (("weights",), ("dict", "--source", str(src)), ("clear",), ("log", "a=1", "b=2")):
        r = run_cli(args[0], str(tmp_path), "--time", "0.1", *args[1:])
        assert r.returncode == 0 and r.stdout.strip(), args
    assert (tmp_path / "0.1" / "decompositionWeight").is_file()
    assert "a=1 b=2" in (tmp_path / "rebalance.log").read_text()


def test_decide_notes_unknown_walltime_inside_pbs(tmp_path):
    """In a PBS job with no readable walltime the floor is skipped, and the reason says so."""
    make_case(tmp_path, [100, 1, 1, 1])
    d = decide(tmp_path, "0.1", walltime_left_s=None, pbs_job=True)
    assert d.go is True and "walltime unknown" in d.reason
    d = decide(tmp_path, "0.1", walltime_left_s=None, pbs_job=False)
    assert d.go is True and "walltime" not in d.reason
    d = decide(tmp_path, "0.1", walltime_left_s=None, pbs_job=True, min_walltime_s=0)
    assert "walltime" not in d.reason                   # no floor asked for: nothing skipped
    balanced = tmp_path / "balanced"
    make_case(balanced, [10, 10])
    d = decide(balanced, "0.1", walltime_left_s=None, pbs_job=True)
    assert d.go is False and "imbalance" in d.reason and "walltime unknown" in d.reason


def test_cli_decide_with_failing_qstat_logs_unknown_walltime(tmp_path):
    make_case(tmp_path, [100, 1, 1, 1])
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "qstat").write_text("#!/bin/sh\necho 'qstat: cannot connect' >&2\nexit 1\n")
    (bin_dir / "qstat").chmod(0o755)
    env = {**os.environ, "PBS_JOBID": "999.test",
           "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    r = subprocess.run([sys.executable, "-m", "plumetools.cai2012ugf.rebalance", "decide",
                        str(tmp_path), "--time", "0.1"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "REBALANCE=1" in r.stdout
    assert "walltime unknown" in r.stderr.strip().splitlines()[-1]
