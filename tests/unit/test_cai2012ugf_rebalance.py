from __future__ import annotations

import numpy as np
import pytest

from plumetools.cai2012ugf.rebalance import (
    CLOUD,
    RebalanceError,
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
