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
