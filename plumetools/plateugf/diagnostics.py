r"""Why Cai and USP-DSMC give different plate loads: the matched comparison.

For one exit Knudsen number, three sources:

* **Cai** -- the collisionless solution (:mod:`plumetools.plateugf.caiplate`);
* **the free twin** -- the plate-free uniGasFoam run (``<Kn>_free``): hemispheres
  and a virtual plate rectangle at x = H;
* **the plate case** -- the uniGasFoam run with the plate (``<Kn>_zD25``):
  hemispheres and the wall.

Four diagnostics (spec ``2026-12-04-plate-diagnostics-design.md`` §5):

1. :func:`angular` -- outward mass flux per steradian vs polar angle on each
   hemisphere, total outward flow, and the angles enclosing 50 % and 90 % of it.
2. :func:`capture` -- the fraction of the injected mass that arrives: Cai's and
   the free twin's forward flow through the plate rectangle at x = H, and the
   plate's incident wall mass rate (every impact, repeats included).
3. :func:`heat_budget` -- arrival rate x energy per unit arriving mass = heat,
   and the log decomposition of the heat ratio against Cai.
4. :func:`spanwise` / :func:`shear` -- cumulative normal-force fraction across
   the span, the moment arm M_half / F_half, and the shear by band.

Factors are applied here and nowhere else: the symmetry multiplicity
(:func:`diagio.symmetry_multiplicity`) once on every solver total, the solid
angle once in :func:`angular`, and x2 from the modelled quarter to a half plate.
Uncertainties are batch means over post-settling blocks or steps
(:mod:`plumetools.plateugf.diagstats`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from plumetools.plateugf import autostop, diagio, diagstats

#: Cell edge of the quadrature of Cai's fluxes over the plate rectangle [m].
CAI_GRID_M = 0.125
#: Loads whose history is analysed: column -> (factor key, label).
LOADS = {"Fx": "mult", "ShearAbsUp": "mult", "Q": "mult", "MHalfY": "half"}
N_BATCHES = 20


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _exit(case_dir: Path) -> dict:
    """Cai's exit parameters of a case, as ``caiplate`` takes them."""
    from plumetools.nozzleplume import exitstate
    from plumetools.nozzleplume.config import load_case_config
    es = exitstate.from_config(load_case_config(Path(case_dir) / "case.yaml"))
    return {"radius_m": 0.5 * float(es.diameter_m), "number_density": float(es.number_density_per_m3),
            "speed": float(es.speed_m_per_s), "temperature_K": float(es.temperature_K),
            "mass_kg": float(es.species.mass_kg)}


def _raw(case_dir: Path) -> dict:
    return yaml.safe_load((Path(case_dir) / "case.yaml").read_text(encoding="utf-8")) or {}


def _plate_tuple(plate_dir: Path) -> tuple | None:
    """(x_face, x_back, half_y, half_z) of the plate from case.yaml, None without one."""
    raw = _raw(plate_dir).get("plate") or {}
    if not raw:
        return None
    x0 = float(raw["standoff_m"])
    return (x0, x0 + float(raw.get("thickness_m", 0.0)), 0.5 * float(raw["size_y_m"]), 0.5 * float(raw["size_z_m"]))


def _window_blocks(blocks: pd.DataFrame, t0: float) -> pd.DataFrame:
    t0 = diagio.snap_time(pd.DataFrame({"t": blocks["tStart"]}), t0)
    return blocks[blocks["tStart"] >= t0 * (1 - diagio.TIME_RTOL)]


def _block_time(blocks: pd.DataFrame) -> pd.DataFrame:
    """One row per block: its end time and ΣΔt."""
    return blocks.groupby("block")[["tEnd", "sumDt"]].first().sort_index()


def _block_series(blocks: pd.DataFrame, tallies, i=None) -> pd.Series:
    """Per block, the sum of ``tallies`` (optionally only index ``i``)."""
    sel = blocks[blocks["tally"].isin([tallies] if isinstance(tallies, str) else tallies)]
    if i is not None:
        sel = sel[sel["i"] == i]
    per = sel.groupby("block")["value"].sum()
    return per.reindex(_block_time(blocks).index, fill_value=0.0)


def _rate(values: pd.Series, times: pd.DataFrame, factor: float) -> dict:
    """Mean rate factor*Σvalue/ΣΔt and its batch-means standard error over blocks."""
    total_dt = float(times["sumDt"].sum())
    if total_dt <= 0:
        return {"mean": math.nan, "sem": math.nan}
    y = factor * values.to_numpy(float) / times["sumDt"].to_numpy(float)
    return {"mean": factor * float(values.sum()) / total_dt, "sem": _block_sem(y, times)}


def _block_sem(y: np.ndarray, times: pd.DataFrame) -> float:
    """Standard error of a ΣΔt-weighted mean of per-block rates: blocks are the
    batches (each spans blockInterval, at least MIN_STEPS_PER_BATCH steps: README);
    NaN below MIN_BATCHES blocks."""
    w = times["sumDt"].to_numpy(float)
    n = y.size
    if n < diagstats.MIN_BATCHES or w.sum() <= 0:
        return math.nan
    mean = float((w * y).sum() / w.sum())
    var = float((w * (y - mean) ** 2).sum() / w.sum()) * n / (n - 1)
    return math.sqrt(var / n)


def _history_window(case_dir: Path, t0: float) -> pd.DataFrame:
    h = diagio.read_history(case_dir)
    return h[h["t"] > diagio.snap_time(h, t0) * (1 + diagio.TIME_RTOL)]


def _hist_rate(h: pd.DataFrame, column: str, factor: float, *, total: bool) -> dict:
    """Mean of a history column over the window: a per-step TOTAL divided by its
    Δt, or a step-averaged RATE Δt-weighted; batch-means standard error."""
    t, dt = h["t"].to_numpy(float), h["dt"].to_numpy(float)
    v = h[column].to_numpy(float)
    y = factor * (v / dt if total else v)
    if t.size == 0:
        return {"mean": math.nan, "sem": math.nan}
    b = diagstats.batch_means(t, dt, y, t0=float(t[0] - dt[0]), n_batches=N_BATCHES)
    sem = b["sem"] if b["n"] >= diagstats.MIN_BATCHES else math.nan
    return {"mean": float((y * dt).sum() / dt.sum()), "sem": sem}


def _div(a: float, b: float) -> float:
    """a / b, NaN when b is zero or either is NaN (e.g. no wall hits in the window)."""
    return a / b if b and math.isfinite(a) and math.isfinite(b) else math.nan


def _log(x: float) -> float:
    return math.log(x) if math.isfinite(x) and x > 0 else math.nan


def _ratio_sem(a: float, sa: float, b: float, sb: float) -> float:
    if not (a and b) or math.isnan(sa) or math.isnan(sb):
        return math.nan
    return abs(a / b) * math.hypot(sa / a, sb / b)


def _interp_angle(edges_deg: np.ndarray, cumulative: np.ndarray, level: float) -> float:
    """The angle where the cumulative fraction (on the bin edges) reaches ``level``."""
    if cumulative[-1] <= 0:
        return math.nan
    frac = cumulative / cumulative[-1]
    return float(np.interp(level, frac, edges_deg))


def cai_rectangle(case_dir: Path, standoff_m: float, half_y_m: float, half_z_m: float,
                  wall_temperature_K: float = 300.0) -> dict:
    """Cai's arrivals over the full plate rectangle at x = ``standoff_m`` (a quarter
    grid of ``CAI_GRID_M`` cells, x4): mass rate, incident and reflected energy rates."""
    from plumetools.plateugf import caiplate
    ny = max(1, int(round(half_y_m / CAI_GRID_M)))
    nz = max(1, int(round(half_z_m / CAI_GRID_M)))
    yc = (np.arange(ny) + 0.5) * half_y_m / ny
    zc = (np.arange(nz) + 0.5) * half_z_m / nz
    Y, Z = np.meshgrid(yc, zc, indexing="ij")
    points = np.column_stack([np.full(Y.size, standoff_m), Y.ravel(), Z.ravel()])
    area = (half_y_m / ny) * (half_z_m / nz)
    arr = caiplate.plate_arrivals(points, wall_temperature_K=wall_temperature_K, **_exit(case_dir))
    mdot = 4.0 * area * float(arr["mass_flux"].sum())
    e_in = 4.0 * area * float(arr["incident_energy_flux"].sum())
    e_out = 4.0 * area * float(arr["reflected_energy_flux"].sum())
    inj = caiplate.injected_mass_rate(**_exit(case_dir))
    return {"mdot_inc": mdot, "Edot_in": e_in, "Edot_out": e_out, "Q": e_in - e_out,
            "mdot_inj": inj, "f": mdot / inj}


# --------------------------------------------------------------------------- #
# 1. angular redistribution
# --------------------------------------------------------------------------- #

def angular(case_dir: Path, *, t0: float, cai: bool = True) -> tuple[pd.DataFrame, dict]:
    """Outward/inward dm/dOmega [kg/(s sr)] per theta bin and radius, with Cai's."""
    case_dir = Path(case_dir)
    geom, blocks = diagio.read_blocks(case_dir)
    blocks = _window_blocks(blocks, t0)
    times = _block_time(blocks)
    total_dt = float(times["sumDt"].sum())
    mult = diagio.symmetry_multiplicity(case_dir)
    edges = np.linspace(0.0, geom.theta_max_deg, geom.n_theta + 1)
    omega = 2.0 * math.pi * (np.cos(np.radians(edges[:-1])) - np.cos(np.radians(edges[1:])))
    exit_params = _exit(case_dir) if cai else None
    rows, scalars = [], {}
    for r, R in enumerate(geom.sphere_radii):
        def per_bin(tally):
            sel = blocks[(blocks["tally"] == tally) & (blocks["i"] == r)]
            return sel.groupby("j")["value"].sum().reindex(range(geom.n_theta), fill_value=0.0).to_numpy()
        m_out, m_in = per_bin("sphereOut"), per_bin("sphereIn")
        out = mult * m_out / (total_dt * omega) if total_dt > 0 else np.full(geom.n_theta, math.nan)
        inn = mult * m_in / (total_dt * omega) if total_dt > 0 else np.full(geom.n_theta, math.nan)
        if cai:
            from plumetools.plateugf import caiplate
            mid = 0.5 * (edges[:-1] + edges[1:])
            cai_flux = caiplate.sphere_mass_flux(R, mid, **exit_params) * R * R
        else:
            cai_flux = np.full(geom.n_theta, math.nan)
        for j in range(geom.n_theta):
            rows.append({"R_m": R, "theta_lo": edges[j], "theta_hi": edges[j + 1],
                         "dmdOmega_out": out[j], "dmdOmega_in": inn[j], "dmdOmega_cai": cai_flux[j],
                         "source": case_dir.name})
        out_rate = _rate(_block_series(blocks, "sphereOut", r), times, mult)
        in_rate = _rate(_block_series(blocks, "sphereIn", r), times, mult)
        cum = np.concatenate([[0.0], np.cumsum(out * omega)])
        cum_cai = np.concatenate([[0.0], np.cumsum(cai_flux * omega)]) if cai else None
        scalars[R] = {
            "mdot_out": out_rate["mean"], "mdot_out_sem": out_rate["sem"],
            "mdot_in": in_rate["mean"], "mdot_in_sem": in_rate["sem"],
            "mdot_net": out_rate["mean"] - in_rate["mean"],
            "theta50": _interp_angle(edges, cum, 0.5), "theta90": _interp_angle(edges, cum, 0.9),
            "mdot_out_cai": float(cum_cai[-1]) if cai else math.nan,
            "theta50_cai": _interp_angle(edges, cum_cai, 0.5) if cai else math.nan,
            "theta90_cai": _interp_angle(edges, cum_cai, 0.9) if cai else math.nan,
        }
    return pd.DataFrame(rows), scalars


# --------------------------------------------------------------------------- #
# 2. plate capture
# --------------------------------------------------------------------------- #

def capture(free_dir: Path, plate_dir: Path, *, t0_free: float, t0_plate: float,
            cai: dict | bool = True) -> dict:
    """Arrival fractions, each normalised by that source's own injected mass rate."""
    free_dir, plate_dir = Path(free_dir), Path(plate_dir)
    _, blocks = diagio.read_blocks(free_dir)
    blocks = _window_blocks(blocks, t0_free)
    times = _block_time(blocks)
    mult_f = diagio.symmetry_multiplicity(free_dir)
    fwd = _rate(_block_series(blocks, "planeRectFwd", 0), times, mult_f)
    bwd = _rate(_block_series(blocks, "planeRectBwd", 0), times, mult_f)
    inj_f = _rate(_block_series(blocks, "mInj"), times, mult_f)

    h = _history_window(plate_dir, t0_plate)
    mult_p = diagio.symmetry_multiplicity(plate_dir)
    inc = _hist_rate(h, "mIncUp", mult_p, total=True)
    inj_p = _hist_rate(h, "mInj", mult_p, total=True)

    if cai is True:
        g, _ = diagio.read_blocks(free_dir)
        x, hy, hz = g.planes[0]
        cai = cai_rectangle(free_dir, x, hy, hz)
    f_cai = cai["f"] if cai else math.nan
    out = {
        "mdot_inj_free": inj_f["mean"], "mdot_inj_plate": inj_p["mean"],
        "mdot_inj_cai": cai["mdot_inj"] if cai else math.nan,
        "f_cai": f_cai,
        "f_free_fwd": _div(fwd["mean"], inj_f["mean"]),
        "f_free_fwd_sem": _ratio_sem(fwd["mean"], fwd["sem"], inj_f["mean"], inj_f["sem"]),
        "f_free_net": _div(fwd["mean"] - bwd["mean"], inj_f["mean"]),
        "f_plate_inc": _div(inc["mean"], inj_p["mean"]),
        "f_plate_inc_sem": _ratio_sem(inc["mean"], inc["sem"], inj_p["mean"], inj_p["sem"]),
    }
    out["plate_over_free"] = _div(out["f_plate_inc"], out["f_free_fwd"])
    out["plate_over_free_sem"] = _ratio_sem(out["f_plate_inc"], out["f_plate_inc_sem"],
                                            out["f_free_fwd"], out["f_free_fwd_sem"])
    out["plate_over_cai"] = _div(out["f_plate_inc"], f_cai)
    out["free_over_cai"] = _div(out["f_free_fwd"], f_cai)
    return out


# --------------------------------------------------------------------------- #
# 3. wall heat budget
# --------------------------------------------------------------------------- #

def heat_budget(plate_dir: Path, *, t0: float, cai: dict | bool = True) -> dict:
    """Upstream face: incident mass rate, net energy per unit incident mass, heat,
    and ln(Q/Q_cai) = ln(mdot/mdot_cai) + ln(e/e_cai). ``whole``: every plate face
    (plate_summary's heat_load_w faces), with incoming and reflected energy rates."""
    plate_dir = Path(plate_dir)
    h = _history_window(plate_dir, t0)
    mult = diagio.symmetry_multiplicity(plate_dir)
    mdot = _hist_rate(h, "mIncUp", mult, total=True)
    q = _hist_rate(h, "QUp", mult, total=False)
    out = {"mdot_inc": mdot["mean"], "mdot_inc_sem": mdot["sem"], "Q": q["mean"], "Q_sem": q["sem"],
           "e_net": _div(q["mean"], mdot["mean"]),
           "e_net_sem": _ratio_sem(q["mean"], q["sem"], mdot["mean"], mdot["sem"])}
    whole = {name: _hist_rate(h, col, mult, total=tot)
             for name, col, tot in (("mdot_inc", "mInc", True), ("Edot_in", "Ein", True),
                                    ("Edot_out", "Eout", True), ("Q", "Q", False))}
    out["whole"] = {k: v["mean"] for k, v in whole.items()} | {f"{k}_sem": v["sem"] for k, v in whole.items()}
    out["whole"]["e_net"] = _div(out["whole"]["Q"], out["whole"]["mdot_inc"])
    if cai is True:
        raw = _raw(plate_dir)
        p = raw["plate"]
        cai = cai_rectangle(plate_dir, float(p["standoff_m"]), 0.5 * float(p["size_y_m"]),
                            0.5 * float(p["size_z_m"]), float(p.get("temperature_K", 300.0)))
    if cai:
        e_cai = _div(cai["Q"], cai["mdot_inc"])
        out.update({"mdot_inc_cai": cai["mdot_inc"], "Q_cai": cai["Q"], "e_net_cai": e_cai,
                    "ln_ratio_mdot": _log(_div(out["mdot_inc"], cai["mdot_inc"])),
                    "ln_ratio_e": _log(_div(out["e_net"], e_cai))})
        out["ln_ratio_Q"] = out["ln_ratio_mdot"] + out["ln_ratio_e"]
        out["ln_ratio_Q_direct"] = _log(_div(out["Q"], cai["Q"]))
    return out


def first_hits(plate_dir: Path, *, t0: float, inj_rate: float, cai: dict | bool = False) -> dict | None:
    """Each molecule's arrival counted once (history v2): first-hit rates against the
    injected rate (whole plate: <= 1 by construction; upstream face: Cai's faces),
    hits per arriving molecule, and net energy per kg for first and repeat hits on
    the upstream face. ``None`` for a v1 history or a case without a wall."""
    plate_dir = Path(plate_dir)
    h = _history_window(plate_dir, t0)
    if h.attrs.get("version", 1) < 2 or h["mIncFirst"].isna().all() or not (h["mInc"] > 0).any():
        return None
    mult = diagio.symmetry_multiplicity(plate_dir)
    r = {col: _hist_rate(h, col, mult, total=tot) for col, tot in
         (("mInc", True), ("mIncFirst", True), ("mIncUp", True), ("mIncUpFirst", True),
          ("QUp", False), ("QUpFirst", False))}
    m = {k: v["mean"] for k, v in r.items()}
    e = {k: v["sem"] for k, v in r.items()}
    out = {
        "f_first": _div(m["mIncFirst"], inj_rate),
        "f_first_sem": _div(e["mIncFirst"], inj_rate),
        "f_first_up": _div(m["mIncUpFirst"], inj_rate),
        "f_first_up_sem": _div(e["mIncUpFirst"], inj_rate),
        "hits_per_molecule": _div(m["mInc"], m["mIncFirst"]),
        "hits_per_molecule_sem": _ratio_sem(m["mInc"], e["mInc"], m["mIncFirst"], e["mIncFirst"]),
        "e_first": _div(m["QUpFirst"], m["mIncUpFirst"]),
        "e_repeat": _div(m["QUp"] - m["QUpFirst"], m["mIncUp"] - m["mIncUpFirst"]),
    }
    _, blocks = diagio.read_blocks(plate_dir)
    hits = _window_blocks(blocks, t0)
    hits = hits[hits["tally"] == "wallHits"].groupby("i")["value"].sum()
    n_bins = max(diagio.read_blocks(plate_dir)[0].n_hits, 1)
    total = float(hits.sum())
    out["hit_number_fraction"] = [float(hits.get(i, 0.0)) / total if total > 0 else math.nan
                                  for i in range(n_bins)]
    if cai:
        e_cai = _div(cai["Q"], cai["mdot_inc"])
        out.update({"e_cai": e_cai,
                    "ln_ratio_mdot_first": _log(_div(m["mIncUpFirst"], cai["mdot_inc"])),
                    "ln_ratio_e_first": _log(_div(out["e_first"], e_cai))})
    sem = out["f_first_sem"] if math.isfinite(out["f_first_sem"]) else 0.0
    out["flags"] = ["first_hits_exceed_injected"] if out["f_first"] > 1.0 + 3.0 * sem else []
    return out


# --------------------------------------------------------------------------- #
# 4. spanwise redistribution and shear
# --------------------------------------------------------------------------- #

def _cumulative(s: np.ndarray, f: np.ndarray, grid: np.ndarray) -> np.ndarray:
    order = np.argsort(s)
    cum = np.cumsum(f[order])
    total = cum[-1] if cum.size else 0.0
    if total == 0:
        return np.full(grid.size, math.nan)
    return np.interp(grid, s[order], cum / total, left=0.0, right=1.0)


def spanwise(plate_dir: Path, *, time: str | None = None, blocks: bool = True,
             t0: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Cumulative normal-force fraction F(<s)/F_half vs s (s = y, z) from the
    averaged face loads, and the moment arm M_half/F_half (family.half_plate's
    half plate and centreline); Cai's on the upstream face. With ``blocks``, the
    standard errors of F_half and M_half come from the wall-band block tallies."""
    from plumetools.plateugf import family, post
    plate_dir = Path(plate_dir)
    result = post.compare(plate_dir, time)
    loads, cai = result["loads"], result["cai"]
    forces = loads.force_density * loads.areas[:, None]
    up = post.upstream(loads)
    cai_points = loads.centres[up]
    cai_forces = np.zeros((int(up.sum()), 3))
    cai_forces[:, 0] = cai.pressure * loads.areas[up]
    rows, scalars = [], {}
    for axis, col in (("y", 1), ("z", 2)):
        half = family.half_plate(loads.centres, forces, axis)
        half_cai = family.half_plate(cai_points, cai_forces, axis)
        p, f = family.mirror(loads.centres, forces)
        pc, fc = family.mirror(cai_points, cai_forces)
        keep, keep_c = p[:, col] > 0, pc[:, col] > 0
        grid = np.unique(np.concatenate([p[keep, col], pc[keep_c, col]]))
        sim = _cumulative(p[keep, col], f[keep, 0], grid)
        cum_c = _cumulative(pc[keep_c, col], fc[keep_c, 0], grid)
        for s, a, b in zip(grid, sim, cum_c):
            rows.append({"axis": axis, "s_m": float(s), "cumfrac_sim": float(a), "cumfrac_cai": float(b)})
        scalars[axis] = {"source": "fields", "F_half": half["F_half_N"], "M_half": half["M_half_Nm"],
                         "arm": half["s_cp_m"], "F_half_cai": half_cai["F_half_N"],
                         "M_half_cai": half_cai["M_half_Nm"], "arm_cai": half_cai["s_cp_m"],
                         "s50": float(np.interp(0.5, sim, grid)), "s50_cai": float(np.interp(0.5, cum_c, grid))}
    if blocks:
        geom, b = diagio.read_blocks(plate_dir)
        if t0 is not None:
            b = _window_blocks(b, t0)
        times = _block_time(b)
        for axis, (lo, hi, n) in (("y", geom.bands_y), ("z", geom.bands_z)):
            mids = lo + (np.arange(n) + 0.5) * (hi - lo) / n
            sel = b[b["tally"] == f"wall{axis.upper()}Fx"]
            per = sel.pivot_table(index="block", columns="i", values="value", aggfunc="sum")
            per = per.reindex(index=times.index, columns=range(n), fill_value=0.0).fillna(0.0)
            # quarter -> half plate: x2 (its mirror image across the other plane)
            F = _rate(per.sum(axis=1), times, 2.0)
            M = _rate(pd.Series(per.to_numpy() @ mids, index=per.index), times, 2.0)
            scalars[axis].update({"F_half_sem": F["sem"], "M_half_sem": M["sem"],
                                  "F_half_blocks": F["mean"], "M_half_blocks": M["mean"],
                                  "arm_sem": _ratio_sem(M["mean"], M["sem"], F["mean"], F["sem"])})
    return pd.DataFrame(rows), scalars


def spanwise_bands(plate_dir: Path, *, t0: float) -> tuple[pd.DataFrame, dict]:
    """Spanwise load from the wall-band block tallies alone (no averaged fields
    needed): cumulative F_x fraction at the band edges and the arm M_half/F_half,
    with band mid-points as lever arms (resolution: one band width)."""
    plate_dir = Path(plate_dir)
    geom, b = diagio.read_blocks(plate_dir)
    b = _window_blocks(b, t0)
    times = _block_time(b)
    rows, scalars = [], {}
    for axis, (lo, hi, n) in (("y", geom.bands_y), ("z", geom.bands_z)):
        n = int(n)
        edges = np.linspace(lo, hi, n + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        sel = b[b["tally"] == f"wall{axis.upper()}Fx"]
        per = sel.pivot_table(index="block", columns="i", values="value", aggfunc="sum")
        per = per.reindex(index=times.index, columns=range(n), fill_value=0.0).fillna(0.0)
        band = per.sum(axis=0).to_numpy(float)
        cum = np.concatenate([[0.0], np.cumsum(band)])
        frac = cum / cum[-1] if cum[-1] else np.full(cum.size, math.nan)
        for s_m, f in zip(edges, frac):
            rows.append({"axis": axis, "s_m": float(s_m), "cumfrac_sim": float(f), "cumfrac_cai": math.nan})
        F = _rate(per.sum(axis=1), times, 2.0)
        M = _rate(pd.Series(per.to_numpy() @ mids, index=per.index), times, 2.0)
        scalars[axis] = {"source": "bands", "F_half": F["mean"], "M_half": M["mean"],
                         "arm": M["mean"] / F["mean"] if F["mean"] else math.nan,
                         "F_half_sem": F["sem"], "M_half_sem": M["sem"],
                         "arm_sem": _ratio_sem(M["mean"], M["sem"], F["mean"], F["sem"]),
                         "F_half_cai": math.nan, "M_half_cai": math.nan, "arm_cai": math.nan,
                         "s50": float(np.interp(0.5, frac, edges)) if cum[-1] else math.nan,
                         "s50_cai": math.nan}
    return pd.DataFrame(rows), scalars


def shear(plate_dir: Path, *, t0: float, time: str | None = None) -> dict:
    """The steady shear metric ∫|<tau>| dA (post.compare, upstream face) against the
    band-resolved |<F_t>| (y bands) and the per-step ∫|tau| dA (noise-biased:
    startup only), plus the mean incidence cosine per y band."""
    from plumetools.plateugf import post
    plate_dir = Path(plate_dir)
    field = post.compare(plate_dir, time)["summary"]["shear_force"]
    mult = diagio.symmetry_multiplicity(plate_dir)
    geom, b = diagio.read_blocks(plate_dir)
    b = _window_blocks(b, t0)
    total_dt = float(_block_time(b)["sumDt"].sum())
    def band_sum(tally):
        sel = b[b["tally"] == tally]
        return sel.groupby("i")["value"].sum().reindex(range(geom.bands_y[2]), fill_value=0.0).to_numpy()
    fy, fz = band_sum("wallYFy"), band_sum("wallYFz")
    band_abs = mult * float(np.hypot(fy, fz).sum()) / total_dt if total_dt > 0 else math.nan
    cos_rows = b[b["tally"] == "wallYCos"]
    mids = (np.arange(geom.n_cos) + 0.5) / max(geom.n_cos, 1)
    mean_cos = []
    for i in range(geom.bands_y[2]):
        sel = cos_rows[cos_rows["i"] == i].groupby("j")["value"].sum().reindex(range(geom.n_cos), fill_value=0.0)
        w = sel.to_numpy()
        mean_cos.append(float((w * mids).sum() / w.sum()) if w.sum() > 0 else math.nan)
    h = _history_window(plate_dir, t0)
    step_mean = _hist_rate(h, "ShearAbsUp", mult, total=False)
    return {"shear_abs_field": field["sim_n"], "shear_abs_cai": field["cai_n"],
            "band_tangential_abs": band_abs, "shear_abs_step_mean": step_mean["mean"],
            "shear_abs_step_mean_sem": step_mean["sem"], "mean_cos_by_y_band": mean_cos}


# --------------------------------------------------------------------------- #
# histories, reproduction, the comparison
# --------------------------------------------------------------------------- #

def loads_history(case_dir: Path) -> dict:
    """Settling time, steady mean and its uncertainty of each load (full plate;
    ``MHalfY`` as the half plate)."""
    case_dir = Path(case_dir)
    h = diagio.read_history(case_dir)
    mult = diagio.symmetry_multiplicity(case_dir)
    out = {}
    for column, kind in LOADS.items():
        factor = mult if kind == "mult" else 2.0
        out[column] = diagstats.steady(h["t"].to_numpy(float), h["dt"].to_numpy(float),
                                       factor * h[column].to_numpy(float))
    return out


def reproduce_existing(case_dir: Path) -> dict:
    """Acceptance A0: the stored integrated loads, recomputed through this code path
    from the same saved fields and time."""
    from plumetools.plateugf import post
    case_dir = Path(case_dir)
    stored_c = _yaml(case_dir / "results" / "cai_comparison.yaml")
    stored_s = _yaml(case_dir / "results" / "plate_summary.yaml")
    time = str(stored_c["time"])
    result = post.compare(case_dir, time)
    s = result["summary"]
    loads = result["loads"]
    items = {
        "normal_force_sim_n": (stored_c["whole_plate"]["normal_force_sim_n"], s["whole_plate"]["normal_force_sim_n"]),
        "normal_force_cai_n": (stored_c["whole_plate"]["normal_force_cai_n"], s["whole_plate"]["normal_force_cai_n"]),
        "heat_load_sim_w": (stored_c["whole_plate"]["heat_load_sim_w"], s["whole_plate"]["heat_load_sim_w"]),
        "heat_load_cai_w": (stored_c["whole_plate"]["heat_load_cai_w"], s["whole_plate"]["heat_load_cai_w"]),
        "shear_sim_n": (stored_c["shear_force"]["sim_n"], s["shear_force"]["sim_n"]),
        "shear_cai_n": (stored_c["shear_force"]["cai_n"], s["shear_force"]["cai_n"]),
        "heat_load_w": (stored_s["heat_load_w"], loads.heat_load_w),
        "force_on_plate_x_n": (stored_s["force_on_plate_n"][0], float(loads.force_n[0])),
    }
    table = {k: (float(a), float(b), abs(a - b) / max(abs(a), abs(b), 1e-300)) for k, (a, b) in items.items()}
    return {"time": time, "ok": all(rel <= 1e-9 for _, _, rel in table.values()), "items": table}


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _within(a, b, sigma, k=2.0) -> bool | None:
    if a is None or b is None or sigma is None or any(map(lambda v: not math.isfinite(v), (a, b, sigma))):
        return None
    return bool(abs(a - b) <= k * sigma)


def _start(case_dir: Path, flags: list) -> float:
    """average_start_s of the run, or 0 (flag ``no_run_window``) without controlDicts."""
    from plumetools.plateugf.workflow import run_window
    try:
        return run_window(case_dir)[0]
    except Exception:                               # FoamDataError: not meshed here
        flags.append(f"no_run_window:{Path(case_dir).name}")
        return 0.0


def compare(free_dir: Path, plate_dir: Path, out_dir: Path, *, figures: bool = True,
            cai: bool = True, fields: bool = True, cone_theta: float = 30.0,
            ray_thetas=None) -> Path:
    """The matched comparison of one Kn_e: ``summary.json`` + CSVs (+ figures).
    ``cone_theta``: half-angle [deg] of the cone whose circles on the spheres
    ``cone-section`` draws. ``ray_thetas``: angles [deg] of the rays ``ray-profiles``
    draws (default :data:`plumetools.plateugf.spherefields.RAY_THETAS`)."""
    from plumetools.plateugf import diagcheck
    free_dir, plate_dir, out_dir = Path(free_dir), Path(plate_dir), Path(out_dir)
    for case in (free_dir, plate_dir):
        if not diagio.segments(case):
            raise diagio.DiagnosticsMissing(
                f"{case}: no postProcessing/plateDiagnostics -- was uniGasPlateDiagnostics enabled?")
    out_dir.mkdir(parents=True, exist_ok=True)

    flags: list[str] = []
    history = loads_history(plate_dir)
    avg_free = _start(free_dir, flags)
    avg_plate = _start(plate_dir, flags)
    settle = {k: v["settle_t"] for k, v in history.items()}
    t0_plate = max([avg_plate] + [v for v in settle.values() if math.isfinite(v)])
    t0_free = avg_free

    ang_free, ang_free_s = angular(free_dir, t0=t0_free, cai=cai)
    ang_plate, ang_plate_s = angular(plate_dir, t0=t0_plate, cai=False)
    if len(ang_plate) == len(ang_free):
        ang_plate["dmdOmega_cai"] = ang_free["dmdOmega_cai"].to_numpy()
    cap = capture(free_dir, plate_dir, t0_free=t0_free, t0_plate=t0_plate, cai=cai)
    heat = heat_budget(plate_dir, t0=t0_plate, cai=cai)
    first = first_hits(plate_dir, t0=t0_plate, inj_rate=cap["mdot_inj_plate"],
                       cai={"mdot_inc": heat["mdot_inc_cai"], "Q": heat["Q_cai"]}
                       if "Q_cai" in heat else False)
    if first is None:
        flags.append("no_first_hits")
    else:
        flags += first["flags"]
    try:
        span_df, span = spanwise(plate_dir, t0=t0_plate)
        sh = shear(plate_dir, t0=t0_plate)
    except Exception as exc:                        # no averaged fields (yet)
        flags.append("no_fields")
        span_df, span = spanwise_bands(plate_dir, t0=t0_plate)
        sh = {"shear_abs_field": None, "error": f"{type(exc).__name__}: {exc}"}

    spheres = None
    if fields:
        from plumetools.plateugf import spherefields
        geom_f, _ = diagio.read_blocks(free_dir)
        try:
            spheres = spherefields.collect(
                free_dir, plate_dir, geom_f.sphere_radii,
                spherefields.theta_centres(geom_f.n_theta, geom_f.theta_max_deg),
                angular_free={f"{R:g}": sc for R, sc in ang_free_s.items()}, cone_theta=cone_theta,
                plate=_plate_tuple(plate_dir),
                ray_thetas=tuple(ray_thetas) if ray_thetas else spherefields.RAY_THETAS)
        except (spherefields.FieldsMissing, FileNotFoundError, KeyError, ValueError) as exc:
            flags.append("no_sphere_fields")
            spheres = None
            print(f"    sphere fields skipped: {type(exc).__name__}: {exc}")
    else:
        flags.append("no_sphere_fields")
    flags += sorted({f"{k}:{f}" for k, v in history.items() for f in v["flags"]})
    h = diagio.read_history(plate_dir)
    hf = diagio.read_history(free_dir)
    guard = int(h["nGuardViolations"].sum() + hf["nGuardViolations"].sum())
    if guard:
        flags.append(f"guard_violations:{guard}")

    try:
        a1 = all(ok for _, ok, _ in diagcheck.check(plate_dir, "identity"))
    except Exception as exc:                      # no reconstructed fields yet
        a1 = f"not run: {exc}"
    try:
        a0 = reproduce_existing(plate_dir)["ok"]
    except FileNotFoundError:
        a0 = "not run: no results/cai_comparison.yaml (run Allpost)"
    mult_f = diagio.symmetry_multiplicity(free_dir)
    window = hf[hf["t"] > t0_free]
    window_dt = float(window["dt"].sum())
    feed = (mult_f * float((window["mInj"] - window["mBackflow"]).sum()) / window_dt
            if window_dt > 0 else math.nan)
    a5 = {f"{R:g}": {"mdot_inj_minus_backflow": feed, "mdot_net": s["mdot_net"],
                     "ok": _within(feed, s["mdot_net"], math.hypot(s["mdot_out_sem"], s["mdot_in_sem"]))}
          for R, s in ang_free_s.items()}
    a4 = {"capture": _within(cap["f_free_fwd"], cap["f_cai"], cap["f_free_fwd_sem"]) if cai else None,
          "theta50": {f"{R:g}": abs(s["theta50"] - s["theta50_cai"]) for R, s in ang_free_s.items()}}

    from plumetools.plateugf import loadstime
    geom, _ = diagio.read_blocks(plate_dir)
    mult = diagio.symmetry_multiplicity(plate_dir)
    binned, converged = [], {}
    for column, kind in LOADS.items():
        factor = mult if kind == "mult" else 2.0
        y = factor * h[column].to_numpy(float)
        b = diagstats.time_bin(h["t"], h["dt"], y, geom.block_interval)
        b["running_mean"] = loadstime.running_mean(h["t"], h["dt"], y, history[column]["settle_t"], b["t_end"])
        converged[column] = loadstime.converged_t(b["t_end"], b["running_mean"], history[column]["mean"],
                                                  history[column]["sem"])
        binned.append(b.assign(load=column))
    binned = pd.concat(binned, ignore_index=True)
    try:
        t_transit = _plate_tuple(plate_dir)[0] / _exit(free_dir)["speed"]
    except Exception:                               # unit fixtures carry no exit state / plate
        t_transit = None

    summary = {
        "free_case": str(free_dir), "plate_case": str(plate_dir),
        "window": {"t0_free": t0_free, "t0_plate": t0_plate, "average_start_free": avg_free,
                   "average_start_plate": avg_plate, "settle_t": settle, "t_transit": t_transit},
        "loads": {k: {**{kk: v[kk] for kk in ("mean", "sem", "settle_t", "n_batches", "sensitivity", "flags")},
                      "converged_t": converged[k]}
                  for k, v in history.items()},
        "angular": {"free": {f"{R:g}": s for R, s in ang_free_s.items()},
                    "plate": {f"{R:g}": s for R, s in ang_plate_s.items()}},
        "capture": cap, "heat_budget": heat, "first_hits": first, "spanwise": span, "shear": sh,
        "sphere_fields": spheres["summary"] if spheres else None,
        "acceptance": {"A0": a0, "A1": a1, "A4": a4, "A5": a5},
        "guard_violations": guard, "flags": flags,
        "autostop": {"free": autostop.read_log(free_dir), "plate": autostop.read_log(plate_dir)},
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(_clean(summary), indent=2), encoding="utf-8")

    pd.concat([ang_free.assign(case="free"), ang_plate.assign(case="plate")]).to_csv(out_dir / "angular.csv", index=False)
    pd.DataFrame([cap]).to_csv(out_dir / "capture.csv", index=False)
    pd.DataFrame([{k: v for k, v in heat.items() if k != "whole"}]).to_csv(out_dir / "heat_budget.csv", index=False)
    span_df.to_csv(out_dir / "spanwise.csv", index=False)
    if spheres:
        pd.concat([df.assign(case=name) for name, df in spheres["profiles"].items()]).to_csv(
            out_dir / "sphere_profiles.csv", index=False)
        pd.concat([spheres["cone"][name].assign(case=name, theta=spheres["cone"]["theta"])
                   for name in ("free", "plate")]).to_csv(out_dir / "cone_section.csv", index=False)
        pd.concat([spheres["rays"][name].assign(case=name) for name in ("free", "plate")]).to_csv(
            out_dir / "ray_profiles.csv", index=False)
    binned.to_csv(out_dir / "history_binned.csv", index=False)

    if figures:
        from plumetools.plateugf import diagplots
        try:
            d_e = 2.0 * _exit(free_dir)["radius_m"]
        except Exception:                           # unit fixtures carry no exit state
            d_e = None
        diagplots.angular_vs_radius(pd.concat([ang_free.assign(case="free"), ang_plate.assign(case="plate")]),
                                    summary["angular"], out_dir / "angular-vs-radius.png", d_e=d_e)
        if spheres:
            raw = _raw(plate_dir).get("plate") or {}
            geom_f, _ = diagio.read_blocks(free_dir)
            geom = {"radii": geom_f.sphere_radii, "n0": spheres["n0"],
                    "nozzle_radius": spheres["nozzle_radius"],
                    "virtual": geom_f.planes[0] if geom_f.planes else None,
                    "plate": (float(raw["standoff_m"]), float(raw["standoff_m"]) + float(raw.get("thickness_m", 0.0)),
                              0.5 * float(raw["size_y_m"]), 0.5 * float(raw["size_z_m"])) if raw else None}
            diagplots.geometry_density(spheres["data"]["free"], spheres["data"]["plate"], geom,
                                       out_dir / "geometry-density.png")
            diagplots.sphere_profiles(spheres["profiles"]["free"], spheres["profiles"]["plate"],
                                      out_dir / "sphere-profiles.png")
            diagplots.sphere4_maps(spheres["maps"]["free"], spheres["maps"]["plate"],
                                   out_dir / "sphere4-maps.png")
            diagplots.cone_section(spheres["cone"]["free"], spheres["cone"]["plate"],
                                   spheres["cone"]["theta"], out_dir / "cone-section.png")
            diagplots.ray_profiles(spheres["rays"]["free"], spheres["rays"]["plate"], geom,
                                   out_dir / "ray-profiles.png")
            from plumetools.plateugf.spherefields import FIELDS
            for key, _, _ in FIELDS:
                for draw, stem in ((diagplots.sphere_3d, "sphere-3d"),
                                   (diagplots.sphere_quarters, "sphere-quarters")):
                    draw(spheres["maps_all"]["free"], spheres["maps_all"]["plate"], geom, key,
                         out_dir / f"{stem}-{key}.png")
        diagplots.loads_vs_time(binned, _clean(summary), out_dir / "loads-vs-time.png")
        diagplots.spanwise_cumulative(span_df, span, out_dir / "spanwise-cumulative.png")
        diagplots.plate_budget(cap, heat, out_dir / "plate-budget.png", first=first)
    return path
