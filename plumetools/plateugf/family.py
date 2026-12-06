r"""Family-level comparison of the plate-unigas sweep with Cai's impingement model.

Reads what each case's ``runPost.sh`` already wrote -- ``case.yaml`` and
``results/{cai_comparison.csv, cai_comparison.yaml, plate_loads.csv,
plate_summary.yaml}`` -- and compares pressure, shear and heat flux on the
plate's upstream face with Cai's collisionless plume on a fully diffuse plate
(:mod:`plumetools.plateugf.caiplate`): along the plate's two centrelines, over
the whole face, and as plate-integrated loads and moments of the full plate
(the quarter mirrored explicitly into its four images).

Differences are reported, never judged. Never writes inside a case.
Design: docs/superpowers/specs/2026-11-26-plate-ugf-family-comparison-design.md
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from plumetools.cai2012ugf.family import error_stats

FACE_COLUMNS = ("y_m", "z_m", "area_m2", "p_sim_pa", "p_cai_pa", "tau_sim_pa", "tau_cai_pa",
                "q_sim_w_per_m2", "q_cai_w_per_m2")
LOAD_COLUMNS = ("x_m", "y_m", "z_m", "area_m2", "side", "pressure_pa", "shear_pa",
                "heat_flux_w_per_m2", "fD_x_pa", "fD_y_pa", "fD_z_pa")
RESULT_FILES = ("cai_comparison.csv", "cai_comparison.yaml", "plate_loads.csv",
                "plate_summary.yaml")


class FamilyError(RuntimeError):
    """A case cannot enter the family comparison; the message is the reason."""


@dataclass(frozen=True)
class PlateCase:
    name: str
    kn: float
    zd: float
    standoff_m: float
    size_y_m: float
    size_z_m: float
    time: str
    leg: str
    faces: pd.DataFrame       # results/cai_comparison.csv: upstream faces, sim and Cai
    loads: pd.DataFrame       # results/plate_loads.csv: every plate face
    summary: dict             # results/plate_summary.yaml


def _yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError) as exc:
        raise FamilyError(f"{path.name} is not valid YAML ({exc.__class__.__name__})") from None
    if not isinstance(data, dict):
        raise FamilyError(f"{path.name} is not a mapping")
    return data


def _csv(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    try:
        table = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError,
            UnicodeDecodeError) as exc:
        raise FamilyError(f"{path.name} unreadable ({exc.__class__.__name__})") from None
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise FamilyError(f"{path.name} lacks column(s) {', '.join(missing)}")
    if table[list(required)].isna().to_numpy().any():
        raise FamilyError(f"{path.name} has empty or truncated values (being rewritten?)")
    return table


def _consistent(faces: pd.DataFrame, loads: pd.DataFrame, comparison: dict, summary: dict) -> None:
    """The four result files describe one post-processing run: ``runPost.sh``
    writes them one after another, so a case being re-post-processed can be
    caught half-way."""
    force = summary.get("force_on_plate_n")
    if not isinstance(force, list) or not force or "heat_load_w" not in summary:
        raise FamilyError("plate_summary.yaml lacks force_on_plate_n or heat_load_w")
    times = [summary.get("time"), comparison.get("time")]
    try:
        same = abs(float(times[0]) - float(times[1])) <= 1e-9 * max(abs(float(times[1])), 1e-30)
    except (TypeError, ValueError):
        same = False
    if not same:
        raise FamilyError(f"plate_summary.yaml (time {times[0]}) and cai_comparison.yaml "
                          f"(time {times[1]}) are from different runs")
    upstream = int((loads["side"] == 1).sum())
    if comparison.get("faces", len(faces)) != len(faces) or len(faces) != upstream:
        raise FamilyError(f"face counts disagree: cai_comparison.yaml {comparison.get('faces')}, "
                          f"cai_comparison.csv {len(faces)}, plate_loads.csv upstream {upstream}")


def load_case(case_dir: Path) -> PlateCase:
    case_dir = Path(case_dir)
    results = case_dir / "results"
    if not results.is_dir():
        raise FamilyError("no results/ (not post-processed yet)")
    absent = [f for f in RESULT_FILES if not (results / f).is_file()]
    if absent:
        raise FamilyError(f"results/ lacks {', '.join(absent)}")
    if not (case_dir / "case.yaml").is_file():
        raise FamilyError("no case.yaml")
    cfg = _yaml(case_dir / "case.yaml")
    comparison = _yaml(results / "cai_comparison.yaml")
    try:
        kn = float(cfg["meta"]["knudsen"])
        plate, diameter = cfg["plate"], float(cfg["nozzle"]["exit_diameter_m"])
        standoff = float(plate["standoff_m"])
        size_y, size_z = float(plate["size_y_m"]), float(plate["size_z_m"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FamilyError(f"case.yaml lacks {exc}") from None
    zd = standoff / diameter
    named = re.search(r"_zD(\d+(?:\.\d+)?)$", case_dir.name)
    if named and abs(float(named.group(1)) - zd) > 1e-6 * max(zd, 1.0):
        raise FamilyError(f"name says z/D {named.group(1)} but case.yaml gives {zd:g}")
    faces = _csv(results / "cai_comparison.csv", FACE_COLUMNS)
    loads = _csv(results / "plate_loads.csv", LOAD_COLUMNS)
    summary = _yaml(results / "plate_summary.yaml")
    _consistent(faces, loads, comparison, summary)
    return PlateCase(
        name=case_dir.name, kn=kn, zd=round(zd, 6), standoff_m=standoff,
        size_y_m=size_y, size_z_m=size_z, time=str(comparison.get("time", "?")),
        leg=str(comparison.get("leg", "?")), faces=faces, loads=loads, summary=summary)


def discover_cases(cases_dir: Path) -> tuple[list[PlateCase], dict[str, str]]:
    """Every loadable case under ``cases_dir`` sorted by (z/D, -Kn_e), and the
    skipped ones with the reason."""
    cases, skipped = [], {}
    for case_dir in sorted(p for p in Path(cases_dir).iterdir() if p.is_dir()):
        try:
            cases.append(load_case(case_dir))
        except FamilyError as exc:
            skipped[case_dir.name] = str(exc)
    return sorted(cases, key=lambda c: (c.zd, -c.kn)), skipped


# --------------------------------------------------------------------------- #
# lines, local errors, totals
# --------------------------------------------------------------------------- #

QUANTITIES = ("p", "tau", "q")
COLUMNS = {"p": ("p_sim_pa", "p_cai_pa"), "tau": ("tau_sim_pa", "tau_cai_pa"),
           "q": ("q_sim_w_per_m2", "q_cai_w_per_m2")}
LINES = ("along_y", "along_z")
REL_FLOOR = 1e-3       # relative error only where Cai >= this fraction of its peak
ROW_HALF_WIDTH = 0.51  # a face is on a centreline if its centre is within this x sqrt(area)


def centre_scales(case: PlateCase) -> dict[str, float]:
    """Cai's pressure and heat flux at the face nearest the plate centre, and
    Cai's peak shear over the face (Cai's shear vanishes at the centre)."""
    f = case.faces
    centre = int(np.argmin(np.hypot(f["y_m"].to_numpy(), f["z_m"].to_numpy())))
    return {"p": float(f["p_cai_pa"].iloc[centre]), "q": float(f["q_cai_w_per_m2"].iloc[centre]),
            "tau": float(f["tau_cai_pa"].max())}


def _errors(rows: pd.DataFrame, scales: dict[str, float]) -> dict[str, np.ndarray]:
    out = {}
    for q, (sim_col, cai_col) in COLUMNS.items():
        sim = rows[sim_col].to_numpy(float) / scales[q]
        cai = rows[cai_col].to_numpy(float) / scales[q]
        peak = np.nanmax(np.abs(cai)) if cai.size else 0.0
        floor = (np.abs(cai) >= REL_FLOOR * peak) & (cai != 0.0)
        rel = np.full(cai.shape, np.nan)
        rel[floor] = (sim[floor] - cai[floor]) / cai[floor]
        out.update({f"{q}_sim": sim, f"{q}_cai": cai, f"{q}_rel": rel, f"{q}_abs": sim - cai})
    return out


def _head(case: PlateCase, line: str, n: int) -> dict:
    return {"case": [case.name] * n, "kn": case.kn, "zd": case.zd, "leg": case.leg, "line": line}


def line_table(case: PlateCase, line: str) -> pd.DataFrame:
    """The upstream faces on one plate centreline (``along_y``: the row touching
    z = 0; ``along_z``: the column touching y = 0), sorted along it, normalised
    (p/p_C0, q/q_C0, tau/tau_C,max on this line) with signed relative and
    scaled-absolute errors."""
    if line not in LINES:
        raise ValueError(f"line must be one of {LINES}")
    f = case.faces
    along, across = ("y_m", "z_m") if line == "along_y" else ("z_m", "y_m")
    on = np.abs(f[across].to_numpy()) <= ROW_HALF_WIDTH * np.sqrt(f["area_m2"].to_numpy())
    rows = f[on].sort_values(along).reset_index(drop=True)
    scales = centre_scales(case)
    if len(rows):
        scales["tau"] = float(rows["tau_cai_pa"].max()) or scales["tau"]
    s = rows[along].to_numpy(float)
    return pd.DataFrame({**_head(case, line, len(rows)), "s_m": s,
                         "s_over_H": s / case.standoff_m,
                         "area_m2": rows["area_m2"].to_numpy(float), **_errors(rows, scales)})


def face_table(case: PlateCase) -> pd.DataFrame:
    """Every upstream face, normalised and with errors as :func:`line_table`."""
    f = case.faces
    return pd.DataFrame({**_head(case, "face", len(f)),
                         "y_over_H": f["y_m"].to_numpy(float) / case.standoff_m,
                         "z_over_H": f["z_m"].to_numpy(float) / case.standoff_m,
                         "area_m2": f["area_m2"].to_numpy(float),
                         **_errors(f, centre_scales(case))})


def region_stats(table: pd.DataFrame, q: str, weights=None) -> dict[str, float]:
    """``error_stats`` keys: absolute over every point, relative above the floor."""
    sim, cai = table[f"{q}_sim"].to_numpy(), table[f"{q}_cai"].to_numpy()
    every = np.ones(len(table), bool)
    out = error_stats(sim, cai, valid=every, scale=1.0, weights=weights)
    rel = error_stats(sim, cai, valid=table[f"{q}_rel"].notna().to_numpy(), scale=1.0,
                      weights=weights)
    out.update({k: v for k, v in rel.items() if k.endswith("_rel")})
    out["n_rel"] = rel["n_valid"]
    return out


def totals_table(cases: list[PlateCase]) -> pd.DataFrame:
    """Per case x region (both lines unweighted, the face area-weighted) x quantity."""
    rows = []
    for case in cases:
        regions = {line: (line_table(case, line), None) for line in LINES}
        face = face_table(case)
        regions["face"] = (face, face["area_m2"].to_numpy())
        for region, (table, weights) in regions.items():
            for q in QUANTITIES:
                rows.append({"case": case.name, "kn": case.kn, "zd": case.zd, "leg": case.leg,
                             "region": region, "quantity": q,
                             **region_stats(table, q, weights)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# the full plate: explicit mirroring, integrated loads
# --------------------------------------------------------------------------- #

SCOPES = ("whole", "upstream")
_IMAGES = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))


def mirror(points: np.ndarray, forces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The quarter's faces in their four images across the y = 0 and z = 0
    symmetry planes: (x, sy*y, sz*z) carrying (Fx, sy*Fy, sz*Fz)."""
    points, forces = np.atleast_2d(points).astype(float), np.atleast_2d(forces).astype(float)
    out_p, out_f = [], []
    for sy, sz in _IMAGES:
        flip = np.array([1.0, sy, sz])
        out_p.append(points * flip)
        out_f.append(forces * flip)
    return np.vstack(out_p), np.vstack(out_f)


def sim_forces(case: PlateCase, scope: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The quarter's simulated faces: centres (n, 3), forces fD*A (n, 3) [N] and
    heat q*A (n,) [W]; ``whole`` = every plate face, ``upstream`` = side +1."""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    d = case.loads if scope == "whole" else case.loads[case.loads["side"] == 1]
    a = d["area_m2"].to_numpy(float)
    points = d[["x_m", "y_m", "z_m"]].to_numpy(float)
    forces = d[["fD_x_pa", "fD_y_pa", "fD_z_pa"]].to_numpy(float) * a[:, None]
    return points, forces, d["heat_flux_w_per_m2"].to_numpy(float) * a


def cai_forces(case: PlateCase) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cai's loads on the quarter's upstream faces (at x = H): pressure along +x
    and shear along the outward radial direction -- exact for Cai's
    axisymmetric plume on a plate normal to it."""
    f = case.faces
    y, z, a = (f[c].to_numpy(float) for c in ("y_m", "z_m", "area_m2"))
    r = np.hypot(y, z)
    with np.errstate(invalid="ignore", divide="ignore"):
        ey, ez = np.where(r > 0, y / r, 0.0), np.where(r > 0, z / r, 0.0)
    tau = f["tau_cai_pa"].to_numpy(float) * a
    points = np.column_stack([np.full(y.size, case.standoff_m), y, z])
    forces = np.column_stack([f["p_cai_pa"].to_numpy(float) * a, tau * ey, tau * ez])
    return points, forces, f["q_cai_w_per_m2"].to_numpy(float) * a


def _shear_integral(case: PlateCase, scope: str | None) -> float:
    if scope is None:
        return float((case.faces["tau_cai_pa"] * case.faces["area_m2"]).sum()) * len(_IMAGES)
    d = case.loads if scope == "whole" else case.loads[case.loads["side"] == 1]
    return float((d["shear_pa"] * d["area_m2"]).sum()) * len(_IMAGES)


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def integrated_table(cases: list[PlateCase]) -> pd.DataFrame:
    """Full-plate (mirrored) Fx [N], heat load Q [W] and the shear integral
    int |tau| dA [N], simulation (whole plate and upstream face) vs Cai."""
    rows = []
    for case in cases:
        cp, cf, ch = cai_forces(case)
        cai = {"Fx_N": float(mirror(cp, cf)[1][:, 0].sum()), "Q_W": float(ch.sum()) * len(_IMAGES),
               "tau_int_N": _shear_integral(case, None)}
        for scope in SCOPES:
            sp, sf, sh = sim_forces(case, scope)
            sim = {"Fx_N": float(mirror(sp, sf)[1][:, 0].sum()),
                   "Q_W": float(sh.sum()) * len(_IMAGES), "tau_int_N": _shear_integral(case, scope)}
            for q in sim:
                rows.append({"case": case.name, "kn": case.kn, "zd": case.zd, "leg": case.leg,
                             "quantity": q, "scope": scope, "sim": sim[q], "cai": cai[q],
                             "ratio": _ratio(sim[q], cai[q])})
    return pd.DataFrame(rows)


def summary_check(case: PlateCase) -> float:
    """Largest relative difference between this family's whole-plate Fx and Q and
    the case's own ``plate_summary.yaml`` (the same estimators: should be ~0)."""
    sp, sf, sh = sim_forces(case, "whole")
    ours = (float(mirror(sp, sf)[1][:, 0].sum()), float(sh.sum()) * len(_IMAGES))
    theirs = (float(case.summary["force_on_plate_n"][0]), float(case.summary["heat_load_w"]))
    return max(abs(a - b) / abs(b) if b else abs(a) for a, b in zip(ours, theirs))


# --------------------------------------------------------------------------- #
# moments about ISS-relevant pivots, half-plate centres of pressure
# --------------------------------------------------------------------------- #

DEFAULT_PIVOTS = {
    "plate_centre": {
        "offset_m": [0.0, 0.0, 0.0],
        "note": "the plate centre on its upstream face; a check (zero for a centred plume)"},
    "wing_root": {
        "offset_y_half_span": -1.0,
        "note": "the wing root at the -y plate edge (ISS beta-gimbal end): root bending about z"},
    "station_cm": {
        "offset_y_half_span": -1.0, "extra_m": [0.0, -30.0, 0.0], "placeholder": True,
        "note": "the station centre of mass (attitude-disturbance torque). PLACEHOLDER: "
                "30 m inboard of the wing root; set extra_m to the real arm and placeholder: false"},
}
_PIVOTS_HEADER = ("# Moment pivots of the plate family comparison, relative to the plate centre\n"
                  "# (H, 0, 0): point = centre + offset_m + offset_y_half_span*(0, L_y/2, 0) + extra_m.\n"
                  "# Written once with defaults; edit freely, reruns keep your values.\n")


def load_pivots(path: Path) -> dict:
    """The pivots in ``path``; written with :data:`DEFAULT_PIVOTS` if absent."""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_PIVOTS_HEADER + yaml.safe_dump(DEFAULT_PIVOTS, sort_keys=False),
                        encoding="utf-8")
    pivots = _yaml(path)
    for name, spec in pivots.items():
        if not isinstance(spec, dict):
            raise FamilyError(f"{path.name}: pivot {name} is not a mapping")
        for key in ("offset_m", "extra_m"):
            value = spec.get(key, [0.0, 0.0, 0.0])
            if not (isinstance(value, list) and len(value) == 3
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)):
                raise FamilyError(f"{path.name}: pivot {name}: {key} must be 3 numbers [x, y, z] in m")
        half = spec.get("offset_y_half_span", 0.0)
        if not isinstance(half, (int, float)) or isinstance(half, bool):
            raise FamilyError(f"{path.name}: pivot {name}: offset_y_half_span must be a number")
    return pivots


def pivot_point(case: PlateCase, spec: dict) -> np.ndarray:
    point = np.array([case.standoff_m, 0.0, 0.0])
    point += np.asarray(spec.get("offset_m", [0.0, 0.0, 0.0]), float)
    point += float(spec.get("offset_y_half_span", 0.0)) * np.array([0.0, 0.5 * case.size_y_m, 0.0])
    point += np.asarray(spec.get("extra_m", [0.0, 0.0, 0.0]), float)
    return point


def moment(points: np.ndarray, forces: np.ndarray, pivot) -> np.ndarray:
    """Full-plate moment [N m] about ``pivot`` of the QUARTER's faces, mirrored
    into their four images: sum (r_i - P) x F_i."""
    p, f = mirror(points, forces)
    return np.cross(p - np.asarray(pivot, float), f).sum(axis=0)


def half_plate(points: np.ndarray, forces: np.ndarray, axis: str) -> dict:
    """The half of the full plate with y > 0 (``axis='y'``) or z > 0: its normal
    force, its bending moment about the plate centreline (sum s Fx) and its
    centre of pressure s_cp = M / F."""
    column = {"y": 1, "z": 2}[axis]
    p, f = mirror(points, forces)
    half = p[:, column] > 0.0
    force = float(f[half, 0].sum())
    bending = float((p[half, column] * f[half, 0]).sum())
    return {"F_half_N": force, "M_half_Nm": bending, "s_cp_m": _ratio(bending, force)}


def moment_table(cases: list[PlateCase], pivots: dict) -> pd.DataFrame:
    """Per case x item (each pivot, ``half_y``, ``half_z``) x source
    (``sim_whole``, ``sim_upstream``, ``cai``)."""
    rows = []
    for case in cases:
        sources = {"sim_whole": sim_forces(case, "whole")[:2],
                   "sim_upstream": sim_forces(case, "upstream")[:2], "cai": cai_forces(case)[:2]}
        head = {"case": case.name, "kn": case.kn, "zd": case.zd, "leg": case.leg}
        for source, (points, forces) in sources.items():
            for name, spec in pivots.items():
                pivot = pivot_point(case, spec)
                m = moment(points, forces, pivot)
                rows.append({**head, "item": name, "source": source,
                             "pivot_x_m": pivot[0], "pivot_y_m": pivot[1], "pivot_z_m": pivot[2],
                             "Mx": m[0], "My": m[1], "Mz": m[2],
                             "placeholder": bool(spec.get("placeholder", False))})
            for axis in ("y", "z"):
                h = half_plate(points, forces, axis)
                rows.append({**head, "item": f"half_{axis}", "source": source, **h,
                             "s_cp_over_H": h["s_cp_m"] / case.standoff_m, "placeholder": False})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# outputs, metadata, command line
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "cases" / "plate-unigas" / "Cases"
DEFAULT_OUT = ROOT / "cases" / "plate-unigas" / "results" / "family"

NOMENCLATURE = {
    "p": "pressure on the plate's upstream face [Pa]; plotted as p/p_C0",
    "tau": "shear magnitude |tau| on the upstream face [Pa]; plotted as tau/tau_C,max",
    "q": "heat flux into the plate [W/m^2]; plotted as q/q_C0",
    "C": "subscript: Cai's collisionless plume on a fully diffuse plate at T_w "
         "(plumetools.plateugf.caiplate)",
    "p_C0, q_C0": "Cai's pressure and heat flux at the face nearest the plate centre",
    "tau_C,max": "Cai's peak shear on that centreline (lines) or over the face (face maps)",
    "H": "stand-off: nozzle exit plane to the plate's upstream face [m]",
    "D": "nozzle exit diameter [m]; z/D = H/D",
    "Kn_e": "exit Knudsen number on the diameter",
    "s": "distance from the plate centre along a centreline (along_y: span, along_z: chord) [m]",
    "s_over_H": "s/H, the tangent of the angle off the plume axis seen from the exit centre",
    "eps": "signed relative error (sim - Cai)/Cai, only where Cai >= rel_floor x its peak",
    "abs": "signed scaled absolute error (sim - Cai)/scale, scale = p_C0, q_C0 or tau_C,max",
    "rms_rel, mean_rel, max_rel": "RMS / mean / max of |eps| over a region (face: area-weighted)",
    "rms_abs, mean_abs, max_abs": "the same for |abs|",
    "Fx_N": "full-plate normal force [N] (quarter mirrored into 4 images)",
    "Q_W": "full-plate heat load [W]",
    "tau_int_N": "full-plate integral of |tau| dA [N] (the vector sum cancels by symmetry)",
    "scope": "whole = every plate face (upstream, lee, edges); upstream = the upstream face only; "
             "Cai is always the upstream face (it predicts no load elsewhere)",
    "Mx, My, Mz": "full-plate moment about a pivot [N m], sum over mirrored faces of (r - P) x F",
    "F_half_N, M_half_Nm": "normal force and bending moment (sum s Fx) of the half plate s > 0",
    "s_cp_over_H": "centre of pressure of that half, s_cp/H",
    "leg": "the run leg whose averages were post-processed (sampling; startup is flagged)",
}


def _metadata(cases, skipped, pivots, out_dir: Path) -> dict:
    return {
        "generated_by": "python -m plumetools.plateugf.family",
        "design": "docs/superpowers/specs/2026-11-26-plate-ugf-family-comparison-design.md",
        "note": "Differences are reported, not judged; nothing here is validated.",
        "nomenclature": NOMENCLATURE,
        "rel_floor": REL_FLOOR,
        "line_rule": f"upstream faces whose centre lies within {ROW_HALF_WIDTH} x sqrt(area) "
                     "of the plane z = 0 (along_y) or y = 0 (along_z)",
        "normalisation": {"coordinate": "s/H", "p": "p_C0", "q": "q_C0", "tau": "tau_C,max"},
        "pivots": {name: {**spec, "placeholder": bool(spec.get("placeholder", False)),
                          "points_m": {c.name: [float(v) for v in pivot_point(c, spec)]
                                       for c in cases}}
                   for name, spec in pivots.items()},
        "pivots_file": str(out_dir / "pivots.yaml"),
        "cases": {c.name: {"kn": c.kn, "zd": c.zd, "time": c.time, "leg": c.leg,
                           "summary_check": float(summary_check(c))} for c in cases},
        "skipped": dict(skipped),
    }


def write_outputs(cases: list[PlateCase], skipped: dict[str, str], out_dir: Path, *,
                  draw: bool = True) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pivots = load_pivots(out_dir / "pivots.yaml")
    lines = pd.concat([line_table(c, line) for c in cases for line in LINES], ignore_index=True)
    faces = pd.concat([face_table(c) for c in cases], ignore_index=True)
    totals, integrated = totals_table(cases), integrated_table(cases)
    moments = moment_table(cases, pivots)
    written = []
    for name, table in (("lines", lines), ("face_error", faces), ("totals", totals),
                        ("integrated", integrated), ("moments", moments)):
        path = out_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        written.append(path)
    meta = out_dir / "metadata.yaml"
    meta.write_text("# GENERATED by python -m plumetools.plateugf.family -- do not edit.\n"
                    + yaml.safe_dump(_metadata(cases, skipped, pivots, out_dir), sort_keys=False),
                    encoding="utf-8")
    written += [meta, out_dir / "pivots.yaml"]
    from plumetools.plateugf import corrections
    written += corrections.write(integrated, moments, out_dir, draw_figure=draw)
    if draw:
        from plumetools.plateugf import familyplots
        written += familyplots.draw_all(lines, faces, totals, integrated, moments, out_dir)
    return written


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="python -m plumetools.plateugf.family",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="?", type=Path, default=DEFAULT_CASES)
    parser.add_argument("out", nargs="?", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    cases, skipped = discover_cases(args.cases)
    for name, reason in skipped.items():
        print(f"skipped {name}: {reason}")
    if not cases:
        print("no case could be loaded")
        return 1
    try:
        paths = write_outputs(cases, skipped, args.out, draw=not args.no_figures)
    except FamilyError as exc:
        print(f"stopped: {exc}")
        return 1
    integrated = integrated_table(cases).query("scope == 'whole'")
    print(f"{'case':<16}{'Kn_e':>8}{'z/D':>6}{'leg':>10}{'F/F_C':>8}{'Q/Q_C':>8}")
    for c in cases:
        r = integrated[integrated["case"] == c.name].set_index("quantity")["ratio"]
        print(f"{c.name:<16}{c.kn:>8g}{c.zd:>6g}{c.leg:>10}{r['Fx_N']:>8.3f}{r['Q_W']:>8.3f}")
    print(f"{len(paths)} files in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
