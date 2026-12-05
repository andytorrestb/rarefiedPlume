"""Reader of the uniGasPlateDiagnostics output (history.dat, blocks.dat)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from plumetools.plateugf import diagio

COLUMNS = diagio.HISTORY_COLUMNS


FIRST_KINDS = ["total", "total", "total", "rate", "total", "rate"]
FIRST_UNITS = ["kg", "J", "J", "N", "kg", "W"]


def _history_text(rows, version="v1") -> str:
    cols, kinds, units = COLUMNS, diagio.HISTORY_KINDS, diagio.HISTORY_UNITS
    if version == "v2":
        cols = cols + diagio.FIRST_COLUMNS
        kinds, units = kinds + FIRST_KINDS, units + FIRST_UNITS
    head = [f"# plateDiagnostics history {version}", "# wallPatch plate",
            "# columns " + " ".join(cols),
            "# kinds " + " ".join(kinds),
            "# units " + " ".join(units)]
    body = [" ".join(f"{v:.16g}" for v in row) for row in rows]
    return "\n".join(head + body) + "\n"


def _row(step, t, dt=1.0, **values):
    row = dict.fromkeys(COLUMNS, 0.0)
    row.update(step=step, t=t, dt=dt, **values)
    return [row[c] for c in COLUMNS]


def write_segment(case: Path, name: str, rows, *, blocks=None, version="v1",
                  blocks_version="v1") -> Path:
    seg = case / "postProcessing" / "plateDiagnostics" / name
    seg.mkdir(parents=True, exist_ok=True)
    (seg / "history.dat").write_text(_history_text(rows, version))
    if blocks is not None:
        head = [f"# plateDiagnostics blocks {blocks_version}", "# blockInterval 0.5",
                "# sphereRadii 1 2 4",
                "# theta 90 90", "# planes 5 17.07 5.94", "# bandsY 0 17.07 40",
                "# bandsZ 0 5.94 20", "# cos 18"]
        if blocks_version == "v2":
            head.append("# hits 8")
        head.append("# columns block tStart tEnd sumDt tally i j value")
        body = [" ".join(str(v) for v in b) for b in blocks]
        (seg / "blocks.dat").write_text("\n".join(head + body) + "\n")
    return seg


def write_case_yaml(case: Path, planes=("y", "z")) -> None:
    case.mkdir(parents=True, exist_ok=True)
    (case / "case.yaml").write_text(yaml.safe_dump({"domain": {"symmetry_planes": list(planes)}}))


def test_history_columns_and_kinds(tmp_path):
    write_segment(tmp_path, "0", [_row(1, 1.0, Q=2.5)])
    df = diagio.read_history(tmp_path)
    assert list(df.columns[: len(COLUMNS)]) == COLUMNS
    assert df["Q"].iloc[0] == 2.5
    write_segment(tmp_path / "old", "0", [_row(1, 1.0)], version="v0")
    with pytest.raises(ValueError, match="v1"):
        diagio.read_history(tmp_path / "old")


def test_segments_drop_rows_after_next_start(tmp_path):
    write_segment(tmp_path, "0", [_row(i, float(i)) for i in range(1, 11)])
    write_segment(tmp_path, "5", [_row(i, float(i)) for i in range(6, 9)])
    df = diagio.read_history(tmp_path)
    assert df["t"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert df["segment"].tolist() == ["0"] * 5 + ["5"] * 3


def test_same_start_suffix_supersedes(tmp_path):
    write_segment(tmp_path, "0", [_row(i, float(i)) for i in range(1, 6)])
    write_segment(tmp_path, "5", [_row(6, 6.0, Q=1.0), _row(7, 7.0, Q=1.0)])
    write_segment(tmp_path, "5_1", [_row(6, 6.0, Q=9.0)])
    df = diagio.read_history(tmp_path)
    assert df["t"].tolist() == [1, 2, 3, 4, 5, 6]
    assert df.loc[df["t"] == 6, "Q"].item() == 9.0
    assert [p.name for p in diagio.segments(tmp_path)] == ["0", "5", "5_1"]


def test_blocks_last_segment_wins(tmp_path):
    write_segment(tmp_path, "0", [_row(1, 1.0)],
                  blocks=[(2, 1.0, 1.5, 0.5, "mInj", 0, 0, 1.0), (3, 1.5, 2.0, 0.5, "mInj", 0, 0, 1.0)])
    write_segment(tmp_path, "1.7", [_row(2, 2.0)],
                  blocks=[(3, 1.5, 2.0, 0.5, "mInj", 0, 0, 7.0)])
    geometry, blocks = diagio.read_blocks(tmp_path)
    assert geometry.sphere_radii == [1.0, 2.0, 4.0]
    assert geometry.planes == [(5.0, 17.07, 5.94)]
    assert geometry.bands_y == (0.0, 17.07, 40) and geometry.n_cos == 18
    assert geometry.block_interval == 0.5 and geometry.n_theta == 90
    got = blocks.set_index("block")["value"]
    assert got[2] == 1.0 and got[3] == 7.0 and len(blocks) == 2


def test_missing_raises(tmp_path):
    with pytest.raises(diagio.DiagnosticsMissing, match=str(tmp_path)):
        diagio.read_history(tmp_path)


def test_multiplicity_from_case_yaml(tmp_path):
    write_case_yaml(tmp_path / "a", ("y", "z"))
    write_case_yaml(tmp_path / "b", ())
    assert diagio.symmetry_multiplicity(tmp_path / "a") == 4
    assert diagio.symmetry_multiplicity(tmp_path / "b") == 1


def test_segment_cut_ignores_rounded_directory_name(tmp_path):
    # OpenFOAM names the restart directory with writePrecision digits: here
    # 0.059749381 for a checkpoint at t = 0.05974938115883391 (pilot job 87289).
    # The last pre-restart row must survive; the cut is by step, not by the name.
    t = [0.0597449681006130, 0.05974938115883391, 0.059753796115077, 0.05975821123015401]
    write_segment(tmp_path, "0", [_row(13252, t[0]), _row(13253, t[1]), _row(13254, t[2])])
    write_segment(tmp_path, "0.059749381", [_row(13254, t[2], Q=5.0), _row(13255, t[3], Q=5.0)])
    df = diagio.read_history(tmp_path)
    assert df["step"].tolist() == [13252, 13253, 13254, 13255]
    assert df.loc[df["step"] == 13254, "Q"].item() == 5.0


def test_snap_time_to_row_named_by_rounded_directory():
    import pandas as pd
    h = pd.DataFrame({"t": [0.0597449681006130, 0.05974938115883391, 0.059753796115077]})
    assert diagio.snap_time(h, 0.059749381) == 0.05974938115883391
    assert diagio.snap_time(h, 0.0597475) == 0.0597475          # between rows: unchanged
    assert diagio.snap_time(h, 0.0) == 0.0


def _row2(step, t, dt=1.0, **values):
    cols = COLUMNS + diagio.FIRST_COLUMNS
    row = dict.fromkeys(cols, 0.0)
    row.update(step=step, t=t, dt=dt, **values)
    return [row[c] for c in cols]


def test_history_v2_columns(tmp_path):
    write_segment(tmp_path, "0", [_row2(1, 1.0, mInc=2.0, mIncFirst=1.5)], version="v2")
    df = diagio.read_history(tmp_path)
    assert diagio.HISTORY_COLUMNS_V2 == COLUMNS + diagio.FIRST_COLUMNS
    assert diagio.FIRST_COLUMNS == ["mIncFirst", "EinFirst", "EoutFirst", "FxFirst",
                                    "mIncUpFirst", "QUpFirst"]
    assert df["mIncFirst"].iloc[0] == 1.5 and df.attrs["version"] == 2


def test_v1_history_has_nan_first_columns(tmp_path):
    write_segment(tmp_path, "0", [_row(1, 1.0, mInc=2.0)])
    df = diagio.read_history(tmp_path)
    assert df.attrs["version"] == 1
    assert all(df[c].isna().all() for c in diagio.FIRST_COLUMNS)
    write_segment(tmp_path, "5", [_row2(6, 6.0)], version="v2")
    with pytest.raises(ValueError, match="v1.*v2|v2.*v1"):
        diagio.read_history(tmp_path)


def test_blocks_v2_hits_header(tmp_path):
    write_segment(tmp_path, "0", [_row2(1, 1.0)], version="v2", blocks_version="v2",
                  blocks=[(0, 0.0, 0.5, 0.5, "wallHits", 0, 0, 3.0),
                          (0, 0.0, 0.5, 0.5, "wallHits", 7, 0, 1.0)])
    geometry, blocks = diagio.read_blocks(tmp_path)
    assert geometry.n_hits == 8
    assert blocks.loc[blocks["tally"] == "wallHits", "value"].sum() == 4.0
    write_segment(tmp_path / "old", "0", [_row(1, 1.0)],
                  blocks=[(0, 0.0, 0.5, 0.5, "mInj", 0, 0, 1.0)])
    assert diagio.read_blocks(tmp_path / "old")[0].n_hits == 0
