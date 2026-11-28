"""Family-level comparison of the cai2012-unigas sweep with Cai's solution.

    python -m plumetools.cai2012ugf.family [CASES_DIR] [OUT_DIR]

Reads every finished case's ``results/`` (written by ``Allcompare.py``):
``comparison.yaml``, ``centerline_extended.csv`` and ``meridional_plane.csv``.
Compares the simulation with Cai's collisionless solution (the bin-matched
``*_analytical`` columns) across the Kn_e sweep on the centreline, on rays from
the exit centre at 5, 10, 20, 40 and 80 degrees, and over the meridional plane.
Writes tables, ``metadata.yaml`` and the figures (``familyplots``). No
OpenFOAM data are read and nothing under ``Cases/`` is written.

Design: docs/superpowers/specs/2026-11-25-cai-ugf-family-comparison-design.md
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REQUIRED = ("comparison.yaml", "centerline_extended.csv", "meridional_plane.csv")
_Q_COLUMNS = ("n_over_n0", "T_over_T0", "p_over_p0")
CENTRELINE_REQUIRED = ("x_over_D", "n_cells",
                       *(c + s for c in (*_Q_COLUMNS, "U_sqrt_beta0") for s in ("", "_analytical")))
PLANE_REQUIRED = ("x_over_D", "z_over_D", "occupied", "nozzle_lip_zone",
                  *(c + s for c in (*_Q_COLUMNS, "uR") for s in ("", "_analytical")))
DEFAULT_SPEED_RATIO = 2.0


@dataclass(frozen=True)
class FamilyCase:
    name: str
    kn: float
    time: str
    status: str
    speed_ratio: float
    centreline: pd.DataFrame
    plane: pd.DataFrame


def _load_case(case_dir: Path) -> FamilyCase:
    results = case_dir / "results"
    doc = yaml.safe_load((results / "comparison.yaml").read_text(encoding="utf-8")) or {}
    if not isinstance(doc, dict):
        raise TypeError("comparison.yaml is not a mapping")
    case = doc.get("case") or {}
    centreline = pd.read_csv(results / "centerline_extended.csv")
    plane = pd.read_csv(results / "meridional_plane.csv")
    for label, frame, needed in (("centerline_extended.csv", centreline, CENTRELINE_REQUIRED),
                                 ("meridional_plane.csv", plane, PLANE_REQUIRED)):
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            raise KeyError(f"{label} lacks column(s) {', '.join(missing)}")
    return FamilyCase(
        name=str(case.get("name", case_dir.name)),
        kn=float(case["Kn"]),
        time=str(case.get("time", "")),
        status=str((doc.get("production") or {}).get("status", "unknown")),
        speed_ratio=float(case.get("S0", DEFAULT_SPEED_RATIO)),
        centreline=centreline,
        plane=plane,
    )


def discover_cases(cases_dir: Path) -> tuple[list[FamilyCase], dict[str, str]]:
    """Every case directory with complete comparison outputs, by Kn_e descending.

    The second item maps each case that was left out to the reason.
    """
    cases, skipped = [], {}
    for case_dir in sorted(p for p in Path(cases_dir).iterdir() if p.is_dir()):
        missing = [f for f in REQUIRED if not (case_dir / "results" / f).is_file()]
        if missing:
            skipped[case_dir.name] = "missing results/" + ", results/".join(missing)
            continue
        try:
            cases.append(_load_case(case_dir))
        except (KeyError, ValueError, TypeError, AttributeError, yaml.YAMLError,
                pd.errors.ParserError) as exc:
            skipped[case_dir.name] = f"unreadable results: {exc}"
    cases.sort(key=lambda c: -c.kn)
    return cases, skipped


# --------------------------------------------------------------------------- #
# line profiles: the centreline and rays from the exit centre
# --------------------------------------------------------------------------- #

QUANTITIES: tuple[str, ...] = ("n", "u", "T", "p")
LINES: dict[str, float | None] = {
    "centreline": None, "theta05": 5.0, "theta10": 10.0,
    "theta20": 20.0, "theta40": 40.0, "theta80": 80.0,
}
#: CSV column per quantity. Velocity: axial U sqrt(beta0) on the centreline,
#: u_R sqrt(beta0) (along the ray from the exit centre) on rays and the plane.
CENTRELINE_COLUMNS = {"n": "n_over_n0", "u": "U_sqrt_beta0", "T": "T_over_T0", "p": "p_over_p0"}
PLANE_COLUMNS = {"n": "n_over_n0", "u": "uR", "T": "T_over_T0", "p": "p_over_p0"}
DENSITY_FLOOR = 1e-3          # Cai n/n0 below this is not compared (comparison.yaml)
#: On a ray the floor is relative: Cai n/n0 at least this fraction of Cai's
#: on-axis n/n0 at the same distance R (the plume's own density scale there).
#: Beyond ~40 deg the whole ray lies below the absolute 1e-3 floor, and a peak
#: taken along the ray is set by cells over the exit on fine meshes.
RAY_FLOOR_FRACTION = 1e-3
WEDGE_HALF_WIDTH_DEG = 1.25   # 2.5 deg wedge, as the per-case angular bins
BIN_D = 0.1                   # ray bin width along R/D


def _profile_columns() -> list[str]:
    cols = ["s", "n_cells"]
    for q in QUANTITIES:
        cols += [f"{q}_sim", f"{q}_cai", f"{q}_valid"]
    return cols


def plane_valid(plane: pd.DataFrame) -> np.ndarray:
    """Centre-plane cells that enter the comparison: occupied, outside the
    nozzle-lip zone, Cai n/n0 at or above the density floor."""
    return ((plane["occupied"].to_numpy() == 1)
            & (plane["nozzle_lip_zone"].to_numpy() == 0)
            & (plane["n_over_n0_analytical"].to_numpy() >= DENSITY_FLOOR))


def _centreline_profile(case: FamilyCase) -> pd.DataFrame:
    c = case.centreline
    out = {"s": c["x_over_D"].to_numpy(), "n_cells": c["n_cells"].to_numpy()}
    floor_ok = c["n_over_n0_analytical"].to_numpy() >= DENSITY_FLOOR
    for q, col in CENTRELINE_COLUMNS.items():
        sim, cai = c[col].to_numpy(float), c[f"{col}_analytical"].to_numpy(float)
        out[f"{q}_sim"], out[f"{q}_cai"] = sim, cai
        out[f"{q}_valid"] = floor_ok & np.isfinite(sim) & np.isfinite(cai)
    return pd.DataFrame(out, columns=_profile_columns())


def _ray_profile(case: FamilyCase, theta: float, half_width_deg: float,
                 bin_D: float, ray_floor: float) -> pd.DataFrame:
    p = case.plane
    x, z = p["x_over_D"].to_numpy(float), p["z_over_D"].to_numpy(float)
    phi = np.degrees(np.arctan2(np.abs(z), x))      # |z|: both half-planes pooled
    take = ((p["occupied"].to_numpy() == 1) & (p["nozzle_lip_zone"].to_numpy() == 0)
            & (np.abs(phi - theta) <= half_width_deg))
    cai_n = p["n_over_n0_analytical"].to_numpy(float)
    axis = case.centreline.sort_values("x_over_D")
    on_axis = np.interp(np.hypot(x, z), axis["x_over_D"].to_numpy(float),
                        axis["n_over_n0_analytical"].to_numpy(float))
    take &= cai_n >= ray_floor * on_axis
    if not take.any():
        return pd.DataFrame(columns=_profile_columns())
    radius = np.hypot(x[take], z[take])
    index = np.floor(radius / bin_D).astype(int)
    frame = pd.DataFrame({"bin": index})
    for q, col in PLANE_COLUMNS.items():
        frame[f"{q}_sim"] = p[col].to_numpy(float)[take]
        frame[f"{q}_cai"] = p[f"{col}_analytical"].to_numpy(float)[take]
    grouped = frame.groupby("bin")
    out = grouped.mean()
    out.insert(0, "n_cells", grouped.size())
    out.insert(0, "s", (out.index.to_numpy() + 0.5) * bin_D)
    for q in QUANTITIES:
        out[f"{q}_valid"] = np.isfinite(out[f"{q}_sim"]) & np.isfinite(out[f"{q}_cai"])
    return out.reset_index(drop=True)[_profile_columns()]


def line_profile(case: FamilyCase, line: str, *, half_width_deg: float = WEDGE_HALF_WIDTH_DEG,
                 bin_D: float = BIN_D, ray_floor: float = RAY_FLOOR_FRACTION) -> pd.DataFrame:
    """Simulation and Cai along one line: ``s`` (x/D on the centreline, R/D on a
    ray), ``n_cells`` and ``{q}_sim``, ``{q}_cai``, ``{q}_valid`` per quantity.

    A ray takes the occupied, non-lip centre-plane cells within
    ``half_width_deg`` of its polar angle (both half-planes) whose Cai n/n0 is
    at least ``ray_floor`` of Cai's on-axis n/n0 at the same R, binned along R/D; a
    bin's value is the plain mean of its cells. Bins without cells are absent.
    """
    if line not in LINES:
        raise ValueError(f"unknown line {line!r}; one of {sorted(LINES)}")
    theta = LINES[line]
    if theta is None:
        return _centreline_profile(case)
    return _ray_profile(case, theta, half_width_deg, bin_D, ray_floor)


# --------------------------------------------------------------------------- #
# errors, totals and the tables behind every figure
# --------------------------------------------------------------------------- #

STAT_KEYS = ("n_valid", "rms_rel", "mean_rel", "max_rel", "rms_abs", "mean_abs", "max_abs")


def _weighted(values: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """RMS, mean and max of non-negative ``values`` with ``weights``."""
    total = float(weights.sum())
    return (float(np.sqrt((weights * values ** 2).sum() / total)),
            float((weights * values).sum() / total), float(values.max()))


def error_stats(sim, cai, *, valid, scale: float, weights=None) -> dict[str, float]:
    """RMS, mean and max of |sim - Cai| / |Cai| (``*_rel``) and of
    |sim - Cai| / scale (``*_abs``) over the valid, finite points -- fractions.

    Relative errors also need Cai != 0. Unweighted (``weights=None``) the
    numbers equal ``plumetools.cai2012ext.comparison.masked_metrics``. NaN (and
    ``n_valid`` 0) when nothing is valid.
    """
    sim = np.asarray(sim, dtype=float).ravel()
    cai = np.asarray(cai, dtype=float).ravel()
    valid = np.asarray(valid, dtype=bool).ravel()
    w = np.ones_like(sim) if weights is None else np.asarray(weights, dtype=float).ravel()
    use = valid & np.isfinite(sim) & np.isfinite(cai) & np.isfinite(w) & (w > 0)
    out = {k: float("nan") for k in STAT_KEYS}
    out["n_valid"] = int(np.count_nonzero(use))
    if not use.any():
        return out
    diff = np.abs(sim - cai)
    out["rms_abs"], out["mean_abs"], out["max_abs"] = _weighted(diff[use] / float(scale), w[use])
    rel = use & (cai != 0.0)
    if rel.any():
        out["rms_rel"], out["mean_rel"], out["max_rel"] = _weighted(
            diff[rel] / np.abs(cai[rel]), w[rel])
    return out


#: Centre coordinates closer than this (in D) are one grid line. The CSVs carry
#: ~5e-9 D of round-off jitter; real cell spacing is >= 0.027 D.
COORDINATE_TOLERANCE = 1e-6


def snap_coordinates(values, tol: float = COORDINATE_TOLERANCE) -> np.ndarray:
    """Each value replaced by the smallest value of its cluster, where sorted
    values closer than ``tol`` form one cluster (merges round-off jitter)."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts = np.concatenate([[True], np.diff(ordered) > tol])
    representative = ordered[starts][np.cumsum(starts) - 1]
    out = np.empty_like(values)
    out[order] = representative
    return out


def _cell_widths(centres: np.ndarray) -> np.ndarray:
    """Width per distinct centre coordinate: edges at the midpoints, the end
    cells mirroring their inner half-spacing."""
    c = np.sort(np.unique(centres))
    if c.size == 1:
        return np.ones(1)
    mid = 0.5 * (c[1:] + c[:-1])
    edges = np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])
    return np.diff(edges)


def plane_cell_areas(plane: pd.DataFrame) -> np.ndarray:
    """Area (in D^2) of each centre-plane cell from the neighbour spacing of the
    sorted distinct x and z centre coordinates (the plane grid is rectilinear;
    round-off jitter in the coordinates is merged first, ``snap_coordinates``)."""
    out = np.empty(len(plane))
    for axis, col in (("x", "x_over_D"), ("z", "z_over_D")):
        values = snap_coordinates(plane[col].to_numpy(float))
        uniq = np.sort(np.unique(values))
        width = _cell_widths(values)[np.searchsorted(uniq, values)]
        out = width if axis == "x" else out * width
    return out


def _signed_rel(sim: np.ndarray, cai: np.ndarray, valid: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (cai - sim) / cai
    return np.where(valid & (cai != 0.0), rel, np.nan)


def _scale(case: FamilyCase, q: str) -> float:
    return case.speed_ratio if q == "u" else 1.0


def family_tables(cases: list[FamilyCase], *, ray_floor: float = RAY_FLOOR_FRACTION
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The three tables every figure is drawn from.

    ``lines``: case, kn, line, s, quantity, sim, cai, rel (signed), abs, valid.
    ``totals``: case, kn, region (line or "plane"), quantity, weighting
    ("bin" on lines; "area" and "cell" on the plane), n_valid and the
    RMS/mean/max relative and absolute errors.
    ``plane``: case, kn, x, z, quantity, rel (signed), valid -- the field map.
    """
    line_rows, total_rows, plane_rows = [], [], []
    for case in cases:
        tag = {"case": case.name, "kn": case.kn}
        for line in LINES:
            prof = line_profile(case, line, ray_floor=ray_floor)
            for q in QUANTITIES:
                sim = prof[f"{q}_sim"].to_numpy(float)
                cai = prof[f"{q}_cai"].to_numpy(float)
                valid = prof[f"{q}_valid"].to_numpy(bool)
                line_rows.append(pd.DataFrame({
                    **tag, "line": line, "s": prof["s"].to_numpy(float), "quantity": q,
                    "sim": sim, "cai": cai, "rel": _signed_rel(sim, cai, valid),
                    "abs": np.abs(sim - cai) / _scale(case, q), "valid": valid}))
                total_rows.append({**tag, "region": line, "quantity": q, "weighting": "bin",
                                   **error_stats(sim, cai, valid=valid, scale=_scale(case, q))})
        p = case.plane
        valid = plane_valid(p)
        areas = plane_cell_areas(p)
        for q, col in PLANE_COLUMNS.items():
            sim, cai = p[col].to_numpy(float), p[f"{col}_analytical"].to_numpy(float)
            for weighting, w in (("area", areas), ("cell", None)):
                total_rows.append({**tag, "region": "plane", "quantity": q, "weighting": weighting,
                                   **error_stats(sim, cai, valid=valid, scale=_scale(case, q),
                                                 weights=w)})
            plane_rows.append(pd.DataFrame({
                **tag, "x": p["x_over_D"].to_numpy(float), "z": p["z_over_D"].to_numpy(float),
                "quantity": q, "rel": _signed_rel(sim, cai, valid), "valid": valid}))
    lines = pd.concat(line_rows, ignore_index=True) if line_rows else pd.DataFrame()
    planes = pd.concat(plane_rows, ignore_index=True) if plane_rows else pd.DataFrame()
    return lines, pd.DataFrame(total_rows), planes


# --------------------------------------------------------------------------- #
# outputs and the command
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "cases" / "cai2012-unigas" / "Cases"
DEFAULT_OUT = ROOT / "cases" / "cai2012-unigas" / "results" / "family"


def _metadata(cases: list[FamilyCase], skipped: dict[str, str], field_limits: dict,
              ray_floor: float = RAY_FLOOR_FRACTION) -> dict:
    figures = {}
    for line in LINES:
        where = "the centreline" if LINES[line] is None else f"the {LINES[line]:g} deg ray"
        figures[f"profiles_{line}"] = (f"n, u, T, p along {where}: USP-DSMC solid, Cai dashed "
                                       "(each case's own bin-matched Cai), colour = Kn_e")
        figures[f"error_{line}"] = f"signed relative error eps_q along {where}, colour = Kn_e"
    for q in QUANTITIES:
        figures[f"total_{q}"] = (f"RMS relative error of {q} vs Kn_e: one curve per line "
                                 "(bin-weighted) and the plane (area-weighted); points with "
                                 "fewer valid bins/cells than total_figures_min_points omitted "
                                 "(n_valid in totals.csv)")
    figures["rms_disagreement_vs_kn"] = (
        "Area-weighted meridional-plane RMS relative disagreement in percent vs exit Kn_e, "
        "one curve per quantity; epsilon_i = (sim_i - Cai_i) / Cai_i and RMS = "
        "100 sqrt(sum_i(A_i epsilon_i^2) / sum_i(A_i)) over valid cells")
    figures["field_error"] = ("signed relative error on the meridional plane; rows n, u, T, p; "
                              "all quantities use (Cai - sim)/Cai so Cai underprediction is blue "
                              "and overprediction is red; "
                              "columns Kn_e; symmetric colour scale per row, limit min(1, 98th "
                              "percentile |eps|), saturating beyond it (arrows; see "
                              "field_error_colour_limits); grey = excluded/no data")
    return {
        "generated_by": "python -m plumetools.cai2012ugf.family",
        "statement": ("NON-PRODUCTION: every case is non-production (comparison.yaml); "
                      "differences are reported, no tolerance is applied"),
        "reference": ("Cai's collisionless analytical solution: the bin-matched *_analytical "
                      "columns of each case's centerline_extended.csv and meridional_plane.csv "
                      "(written by Allcompare.py)"),
        "cases": [{"name": c.name, "Kn_e": c.kn, "time": c.time, "status": c.status,
                   "S0": c.speed_ratio} for c in cases],
        "skipped": dict(skipped),
        "symbols": {
            "n/n_0": "number density over the exit density",
            "u sqrt(beta_0)": ("velocity times sqrt(beta_0), beta_0 = 1/(2 R T_0): axial U on the "
                               "centreline, u_R (along the ray from the exit centre) on rays and plane"),
            "T/T_0": "translational temperature over the exit temperature",
            "p/p_0": "pressure n k T over the exit pressure",
            "x/D": "axial distance from the exit plane over the exit diameter",
            "R/D": "distance from the exit centre over the exit diameter",
            "z/D": "distance from the axis in the meridional plane over the exit diameter",
            "theta": "polar angle of a ray from the axis, at the exit centre",
            "Kn_e": "exit Knudsen number (on the diameter)",
            "eps_q": "signed relative error (Cai - sim)/Cai of quantity q",
            "<eps_q^2>^(1/2)": "RMS of |eps_q| over a line (per bin) or the plane (per area)",
        },
        "definitions": {
            "relative_error": "(Cai - sim)/Cai, where Cai != 0; error statistics use magnitudes",
            "absolute_error": "|sim - Cai| / scale; scale 1 for n, T, p and S0 for u",
            "plane_velocity": ("u_R sqrt(beta_0) on rays and plane (comparison.yaml's plane "
                               "velocity is the axial u_x, whose Cai value is small at large "
                               "angles); equals the axial U on the axis"),
            "rays": (f"valid centre-plane cells within +/-{WEDGE_HALF_WIDTH_DEG} deg of theta, "
                     f"both half-planes pooled, binned along R/D in {BIN_D} D bins; bin value = "
                     "plain mean of its cells"),
            "line_totals": "RMS, mean and max over the valid bins (equal weight per bin)",
            "plane_totals": ("area-weighted (cell area from neighbour spacing of the centre "
                             "coordinates) in the figures; per-cell also in totals.csv"),
        },
        "field_error_colour_limits": field_limits,
        "total_figures_min_points": __import__(
            "plumetools.cai2012ugf.familyplots", fromlist=["x"]).MIN_TOTAL_POINTS,
        "exclusions": {"density_floor_n_over_n0": f"{DENSITY_FLOOR} (centreline and plane)",
                       "ray_floor_fraction": ray_floor,
                       "ray_density_floor": (f"Cai n/n0 >= {ray_floor:g} x Cai's on-axis n/n0 at "
                                             "the same distance R (from the case's centreline, "
                                             "interpolated) -- the per-case angular profiles' "
                                             "convention; at the default 1e-3 the 80 deg ray "
                                             "lies below it beyond R/D ~ 1 (--ray-floor lowers it)"),
                       "nozzle_lip_zone": "cells within 0.1 D of the nozzle lip (Allcompare.py)",
                       "unoccupied": "cells with no particles"},
        "tables": {"lines.csv": "every line profile point: sim, Cai, signed rel and abs error",
                   "totals.csv": "RMS/mean/max rel and abs error per case, region, quantity, weighting",
                   "plane_error.csv": "signed relative error per centre-plane cell"},
        "figures": figures,
    }


def write_outputs(cases: list[FamilyCase], skipped: dict[str, str], out_dir: Path, *,
                  ray_floor: float = RAY_FLOOR_FRACTION) -> list[Path]:
    """Tables, metadata and figures into ``out_dir`` (files overwritten by name;
    nothing else in the directory is touched)."""
    from plumetools.cai2012ugf import familyplots

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines, totals, plane = family_tables(cases, ray_floor=ray_floor)
    paths = [out_dir / "lines.csv", out_dir / "totals.csv", out_dir / "plane_error.csv",
             out_dir / "metadata.yaml"]
    lines.to_csv(paths[0], index=False)
    totals.to_csv(paths[1], index=False)
    plane.to_csv(paths[2], index=False)
    meta = _metadata(cases, skipped, familyplots.field_limits(plane), ray_floor)
    paths[3].write_text("# GENERATED by python -m plumetools.cai2012ugf.family -- do not edit.\n"
                        + yaml.safe_dump(meta, sort_keys=False, width=100),
                        encoding="utf-8")
    return paths + familyplots.draw_all(lines, totals, plane, out_dir)


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases_dir", nargs="?", type=Path, default=DEFAULT_CASES)
    parser.add_argument("out_dir", nargs="?", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ray-floor", type=float, default=RAY_FLOOR_FRACTION,
                        help="rays compare cells with Cai n/n0 >= this x Cai's on-axis n/n0 at "
                             "the same R (default %(default)g, the per-case angular convention)")
    args = parser.parse_args(argv)
    cases, skipped = discover_cases(args.cases_dir)
    for name, reason in skipped.items():
        print(f"skip {name}: {reason}")
    if not cases:
        print(f"family: no finished case under {args.cases_dir}")
        return 1
    paths = write_outputs(cases, skipped, args.out_dir, ray_floor=args.ray_floor)
    print(f"compared {len(cases)} case(s) (Kn_e = "
          f"{', '.join(f'{c.kn:g}' for c in cases)}); wrote {len(paths)} files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
