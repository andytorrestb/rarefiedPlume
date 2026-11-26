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

import pandas as pd
import yaml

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
    except yaml.YAMLError as exc:
        raise FamilyError(f"{path.name} is not valid YAML ({exc.__class__.__name__})") from None
    if not isinstance(data, dict):
        raise FamilyError(f"{path.name} is not a mapping")
    return data


def _csv(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    try:
        table = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise FamilyError(f"{path.name} unreadable ({exc.__class__.__name__})") from None
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise FamilyError(f"{path.name} lacks column(s) {', '.join(missing)}")
    return table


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
    return PlateCase(
        name=case_dir.name, kn=kn, zd=round(zd, 6), standoff_m=standoff,
        size_y_m=size_y, size_z_m=size_z, time=str(comparison.get("time", "?")),
        leg=str(comparison.get("leg", "?")),
        faces=_csv(results / "cai_comparison.csv", FACE_COLUMNS),
        loads=_csv(results / "plate_loads.csv", LOAD_COLUMNS),
        summary=_yaml(results / "plate_summary.yaml"))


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
