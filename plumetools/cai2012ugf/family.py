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
    case = doc.get("case") or {}
    return FamilyCase(
        name=str(case.get("name", case_dir.name)),
        kn=float(case["Kn"]),
        time=str(case.get("time", "")),
        status=str((doc.get("production") or {}).get("status", "unknown")),
        speed_ratio=float(case.get("S0", DEFAULT_SPEED_RATIO)),
        centreline=pd.read_csv(results / "centerline_extended.csv"),
        plane=pd.read_csv(results / "meridional_plane.csv"),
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
        except (KeyError, ValueError, yaml.YAMLError, pd.errors.ParserError) as exc:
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
                 bin_D: float) -> pd.DataFrame:
    p = case.plane
    x, z = p["x_over_D"].to_numpy(float), p["z_over_D"].to_numpy(float)
    phi = np.degrees(np.arctan2(np.abs(z), x))      # |z|: both half-planes pooled
    take = plane_valid(p) & (np.abs(phi - theta) <= half_width_deg)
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
                 bin_D: float = BIN_D) -> pd.DataFrame:
    """Simulation and Cai along one line: ``s`` (x/D on the centreline, R/D on a
    ray), ``n_cells`` and ``{q}_sim``, ``{q}_cai``, ``{q}_valid`` per quantity.

    A ray takes the valid centre-plane cells within ``half_width_deg`` of its
    polar angle (both half-planes), binned along R/D; a bin's value is the
    plain mean of its cells. Bins without cells are absent.
    """
    if line not in LINES:
        raise ValueError(f"unknown line {line!r}; one of {sorted(LINES)}")
    theta = LINES[line]
    if theta is None:
        return _centreline_profile(case)
    return _ray_profile(case, theta, half_width_deg, bin_D)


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
    sorted distinct x and z centre coordinates (the plane grid is rectilinear)."""
    out = np.empty(len(plane))
    for axis, col in (("x", "x_over_D"), ("z", "z_over_D")):
        values = plane[col].to_numpy(float)
        uniq = np.sort(np.unique(values))
        width = _cell_widths(values)[np.searchsorted(uniq, values)]
        out = width if axis == "x" else out * width
    return out


def _signed_rel(sim: np.ndarray, cai: np.ndarray, valid: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (sim - cai) / cai
    return np.where(valid & (cai != 0.0), rel, np.nan)


def _scale(case: FamilyCase, q: str) -> float:
    return case.speed_ratio if q == "u" else 1.0


def family_tables(cases: list[FamilyCase]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
            prof = line_profile(case, line)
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
