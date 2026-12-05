"""Solver-test checks on plateDiagnostics output (plumetools.plateugf.diagcheck)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from plumetools.plateugf import diagcheck, diagio


def _history(n=20, q=2.0, dt=None, step0=1):
    dt = np.full(n, 0.5) if dt is None else np.asarray(dt, float)
    t = np.cumsum(dt)
    df = pd.DataFrame({c: np.zeros(n) for c in diagio.HISTORY_COLUMNS})
    df["step"], df["t"], df["dt"] = np.arange(step0, step0 + n), t, dt
    df["Q"] = q
    df["Ein"], df["Eout"] = q * dt + 1.0, 1.0
    df["Fx"], df["FxHalfY"], df["MHalfY"] = 3.0, 1.5, 4.5
    return df


FIELD = {"Q": 2.0, "Fx": 3.0, "FxHalfY": 1.5, "MHalfY": 4.5}


def _ok(results):
    return {name: ok for name, ok, _ in results}


def test_identity_heat_passes():
    h = _history(dt=np.linspace(0.1, 1.0, 20))
    res = _ok(diagcheck.identity(h, t_start=1.0, t_end=float(h["t"].iloc[-1]), field=FIELD))
    assert res == {"identity_Q": True, "identity_Fx": True, "identity_FxHalfY": True,
                   "identity_MHalfY": True}


def test_identity_heat_fails_on_mismatch():
    h = _history()
    results = diagcheck.identity(h, t_start=1.0, t_end=10.0, field={**FIELD, "Q": 2.002})
    bad = [r for r in results if r[0] == "identity_Q"][0]
    assert bad[1] is False and "2.002" in bad[2] and "2" in bad[2]


def test_identity_uses_dt_weighted_window():
    h = _history(n=4, dt=[1.0, 1.0, 1.0, 3.0])
    h["Q"] = [100.0, 1.0, 1.0, 5.0]                 # the first row is outside the window
    res = _ok(diagcheck.identity(h, t_start=1.0, t_end=6.0, field={**FIELD, "Q": 3.4}))   # (1*1 + 1*1 + 5*3) / 5
    assert res["identity_Q"]


def test_history_monotonic_t_and_step():
    assert all(ok for _, ok, _ in diagcheck.history_checks(_history()))
    h = _history()
    h.loc[5, "t"] = h.loc[4, "t"]
    assert not _ok(diagcheck.history_checks(h))["t_increasing"]
    h = _history()
    h.loc[5:, "step"] += 1
    assert not _ok(diagcheck.history_checks(h))["step_continuous"]


def test_row_energy_identity():
    h = _history()
    assert _ok(diagcheck.row_energy_identity(h))["row_energy_identity"]
    h.loc[3, "Eout"] = 0.0
    assert not _ok(diagcheck.row_energy_identity(h))["row_energy_identity"]


def test_row_energy_identity_scales_by_the_operands():
    """Near-full accommodation: Ein ~ Eout, so the net cancels; rounding of the
    operands (here 1e-11 of Ein) must not fail the identity, a real error must."""
    import pandas as pd
    from plumetools.plateugf import diagcheck
    ein, eout, dt = 1.0, 0.999, 1e-3
    ok = pd.DataFrame({"t": [dt], "dt": [dt], "Ein": [ein], "Eout": [eout],
                       "Q": [(ein - eout) / dt * (1 + 1e-8)]})   # 1e-11 of Ein, 1e-8 of the net
    assert diagcheck.row_energy_identity(ok)[0][1]
    bad = ok.assign(Q=(ein - eout) / dt * (1 + 1e-4))            # 1e-7 of Ein
    assert not diagcheck.row_energy_identity(bad)[0][1]


def test_window_excludes_a_boundary_step_printed_rounded_up():
    """The last startup step ends at average_start; at 10 printed digits its t can
    round to just above it, and it must still be outside the sampling window."""
    import pandas as pd
    from plumetools.plateugf import diagcheck
    start = 0.0108635238470607
    h = pd.DataFrame({"t": [0.01086352385, 0.0108735], "dt": [1e-5, 1e-5], "Q": [100.0, 1.0]})
    assert diagcheck.window_mean(h, "Q", start, 0.02) == 1.0


def test_window_includes_the_step_a_rounded_end_directory_names():
    """The averaging window ends at a field time directory, named with only
    writePrecision digits (0.059749381 for t = 0.05974938115883391): that step
    belongs to the window."""
    import pandas as pd
    from plumetools.plateugf import diagcheck
    h = pd.DataFrame({"t": [0.0597449681006130, 0.05974938115883391, 0.059753796115077],
                      "dt": [1e-5, 1e-5, 1e-5], "Q": [1.0, 3.0, 100.0]})
    assert diagcheck.window_mean(h, "Q", 0.05974, 0.059749381) == 2.0


def _label_field(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "FoamFile\n{\n    format ascii;\n    class labelField;\n    object wallHits;\n}\n"
    if len(set(values)) == 1:
        body = f"{len(values)}{{{values[0]}}}\n"
    else:
        body = f"{len(values)}\n(\n" + "\n".join(str(v) for v in values) + "\n)\n"
    path.write_text(head + body)


def test_read_label_field_both_forms(tmp_path):
    from plumetools.plateugf import diagio
    _label_field(tmp_path / "a", [0, 0, 0])
    _label_field(tmp_path / "b", [0, 2, 1])
    assert diagio.read_label_field(tmp_path / "a").tolist() == [0, 0, 0]
    assert diagio.read_label_field(tmp_path / "b").tolist() == [0, 2, 1]


def test_wallhits_field_check(tmp_path):
    from plumetools.plateugf import diagcheck
    for k, vals in enumerate(([0, 1, 3], [0, 0])):
        _label_field(tmp_path / f"processor{k}" / "0.5" / "lagrangian" / "uniGas" / "wallHits", vals)
    (tmp_path / "processor1" / "0.25").mkdir()
    ok = diagcheck.wallhits_field_checks(tmp_path, plate=True)
    assert [r[1] for r in ok] == [True, True]
    assert not diagcheck.wallhits_field_checks(tmp_path, plate=False)[1][1]   # free twin: all 0
    (tmp_path / "processor1" / "0.5" / "lagrangian" / "uniGas" / "wallHits").unlink()
    assert not diagcheck.wallhits_field_checks(tmp_path, plate=True)[0][1]    # missing on a rank


def _v2_history(n=200, seg_at=100, jump=0.0):
    import pandas as pd
    rng = np.random.default_rng(1)
    m = 1.0 + 0.1 * rng.random(n)
    frac = 0.75 + 0.02 * rng.standard_normal(n)
    frac[seg_at:] += jump
    return pd.DataFrame({
        "step": np.arange(1, n + 1), "t": np.arange(1, n + 1) * 1e-3, "dt": 1e-3,
        "mInc": m, "mIncFirst": m * frac, "mIncUp": 0.9 * m, "mIncUpFirst": 0.9 * m * frac,
        "Ein": 2 * m, "EinFirst": 2 * m * frac, "Eout": m, "EoutFirst": m * frac,
        "segment": np.where(np.arange(n) < seg_at, "0", "0.1")})


def _hits_blocks(total, off=0.0):
    import pandas as pd
    rows = [(0, 0.0, 0.2, 0.2, "wallYmInc", 0, 0, total),
            (0, 0.0, 0.2, 0.2, "wallHits", 0, 0, 0.75 * total),
            (0, 0.0, 0.2, 0.2, "wallHits", 1, 0, 0.25 * total * (1 + off))]
    return pd.DataFrame(rows, columns=["block", "tStart", "tEnd", "sumDt", "tally", "i", "j", "value"])


def test_first_hit_checks():
    from plumetools.plateugf import diagcheck
    h = _v2_history()
    total = float(h["mInc"].sum())
    ok = diagcheck.first_hit_checks(h, _hits_blocks(total))
    assert [r[0] for r in ok] == ["first_le_total", "first_energy_le_total", "hits_hist_sum",
                                  "segment_continuity"]
    assert all(r[1] for r in ok), ok
    bad = h.copy(); bad.loc[5, "mIncFirst"] = 2 * bad.loc[5, "mInc"]
    assert not diagcheck.first_hit_checks(bad, _hits_blocks(total))[0][1]
    assert not diagcheck.first_hit_checks(h, _hits_blocks(total, off=0.04))[2][1]   # 1 % of total
    assert not diagcheck.first_hit_checks(_v2_history(jump=0.2), _hits_blocks(total))[3][1]


def test_first_hit_checks_v1_history():
    from plumetools.plateugf import diagcheck
    h = _v2_history()
    h["mIncFirst"] = np.nan
    res = diagcheck.first_hit_checks(h, _hits_blocks(1.0))
    assert len(res) == 1 and not res[0][1] and "v1" in res[0][2]
