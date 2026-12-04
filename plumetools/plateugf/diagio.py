r"""Read what uniGasFoam's ``uniGasPlateDiagnostics`` writes.

Each run segment (a solver start) writes ``postProcessing/plateDiagnostics/<startTime>[_<k>]/``
with ``history.dat`` (one globally reduced row per step) and ``blocks.dat`` (block sums
of the angular, plane and spanwise tallies). A segment that crashed or ran out of
walltime may have flushed rows past its last checkpoint; the next segment restarts
from that checkpoint. So segment ``s`` contributes only rows with
``t <= start(s+1)``, and for blocks the later segment wins: nothing is lost or
counted twice.

Everything here is for the **modelled quarter** as the solver wrote it;
:func:`symmetry_multiplicity` is the one place the symmetry factor comes from.
Format: spec ``docs/superpowers/specs/2026-12-04-plate-diagnostics-design.md`` §4.3
and the plan's "File formats" section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

#: Relative tolerance of every time boundary. Times may be printed to 10 digits, so
#: a step ending ON a boundary can read up to 5e-11 t past it; the next real step
#: is ~1e-3 t later.
TIME_RTOL = 1e-9

HISTORY_COLUMNS = ["step", "t", "dt", "mInj", "mBackflow", "mInc", "Ein", "Eout", "Q",
                   "Fx", "Fy", "Fz", "mIncUp", "QUp", "FxUp", "ShearAbsUp",
                   "FxHalfY", "MHalfY", "FxHalfZ", "MHalfZ", "nParcels", "nGuardViolations"]
HISTORY_KINDS = ["counter", "time", "step", "total", "total", "total", "total", "total",
                 "rate", "rate", "rate", "rate", "total", "rate", "rate", "rate",
                 "rate", "rate", "rate", "rate", "instant", "total"]
HISTORY_UNITS = ["-", "s", "s", "kg", "kg", "kg", "J", "J", "W", "N", "N", "N", "kg", "W",
                 "N", "N", "N", "Nm", "N", "Nm", "-", "-"]
BLOCK_COLUMNS = ["block", "tStart", "tEnd", "sumDt", "tally", "i", "j", "value"]
SUBDIR = Path("postProcessing") / "plateDiagnostics"
_SEGMENT = re.compile(r"^(?P<t>[-+0-9.eE]+)(?:_(?P<k>\d+))?$")


class DiagnosticsMissing(FileNotFoundError):
    """The case has no plateDiagnostics output (sampling was not enabled)."""


@dataclass
class BlockGeometry:
    block_interval: float
    sphere_radii: list[float]
    n_theta: int
    theta_max_deg: float
    planes: list[tuple[float, float, float]]
    bands_y: tuple[float, float, int]
    bands_z: tuple[float, float, int]
    n_cos: int


def _key(path: Path) -> tuple[float, int]:
    m = _SEGMENT.match(path.name)
    return float(m["t"]), int(m["k"] or 0)


def segments(case_dir: Path) -> list[Path]:
    """The segment directories, in run order: by start time, then by suffix."""
    root = Path(case_dir) / SUBDIR
    found = [p for p in root.iterdir() if p.is_dir() and _SEGMENT.match(p.name)] if root.is_dir() else []
    return sorted(found, key=_key)


def _need(case_dir: Path, name: str) -> list[Path]:
    segs = [s for s in segments(case_dir) if (s / name).is_file()]
    if not segs:
        raise DiagnosticsMissing(
            f"{Path(case_dir)}: no {SUBDIR}/<time>/{name} -- was uniGasPlateDiagnostics enabled "
            f"in system/fieldPropertiesDict?")
    return segs


def _header(path: Path) -> dict[str, list[str]]:
    head = {}
    with open(path) as stream:
        for line in stream:
            if not line.startswith("#"):
                break
            words = line[1:].split()
            if words:
                head[words[0]] = words[1:]
    return head


def _cutoffs(segs: list[Path]) -> list[float]:
    """Rows of segment s are kept up to the next segment's start (inf for the last)."""
    starts = [_key(s)[0] for s in segs]
    return [starts[i + 1] for i in range(len(segs) - 1)] + [np.inf]


def read_history(case_dir: Path) -> pd.DataFrame:
    """Every segment's rows, deduplicated across restarts, ordered by time."""
    segs = _need(case_dir, "history.dat")
    parts = []
    for seg, cut in zip(segs, _cutoffs(segs)):
        path = seg / "history.dat"
        head = _header(path)
        if head.get("plateDiagnostics") != ["history", "v1"]:
            raise ValueError(f"{path}: not a plateDiagnostics history v1 file "
                             f"(header {head.get('plateDiagnostics')})")
        if head.get("columns") != HISTORY_COLUMNS:
            raise ValueError(f"{path}: unexpected columns {head.get('columns')}")
        df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=HISTORY_COLUMNS)
        if np.isfinite(cut):
            df = df[df["t"] <= cut * (1 + TIME_RTOL)]
        parts.append(df.assign(segment=seg.name))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("t", kind="stable").reset_index(drop=True)


def _geometry(head: dict[str, list[str]], path: Path) -> BlockGeometry:
    if head.get("plateDiagnostics") != ["blocks", "v1"]:
        raise ValueError(f"{path}: not a plateDiagnostics blocks v1 file")
    planes = [float(v) for v in head.get("planes", [])]
    band = lambda key: (float(head[key][0]), float(head[key][1]), int(head[key][2]))  # noqa: E731
    return BlockGeometry(
        block_interval=float(head["blockInterval"][0]),
        sphere_radii=[float(v) for v in head.get("sphereRadii", [])],
        n_theta=int(head["theta"][0]), theta_max_deg=float(head["theta"][1]),
        planes=[tuple(planes[i:i + 3]) for i in range(0, len(planes), 3)],
        bands_y=band("bandsY"), bands_z=band("bandsZ"), n_cos=int(head["cos"][0]))


def read_blocks(case_dir: Path) -> tuple[BlockGeometry, pd.DataFrame]:
    """The block geometry (from the newest segment) and every block record; a block
    written by several segments is taken from the latest one."""
    segs = _need(case_dir, "blocks.dat")
    parts, geometry = [], None
    for order, seg in enumerate(segs):
        path = seg / "blocks.dat"
        geometry = _geometry(_header(path), path)
        df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=BLOCK_COLUMNS)
        parts.append(df.assign(order=order))
    blocks = pd.concat(parts, ignore_index=True)
    latest = blocks.groupby("block")["order"].transform("max")
    blocks = blocks[blocks["order"] == latest].drop(columns="order")
    return geometry, blocks.sort_values(["block", "tally", "i", "j"]).reset_index(drop=True)


def symmetry_multiplicity(case_dir: Path) -> int:
    """Copies of the modelled part in the full problem: 2 per symmetry plane."""
    cfg = yaml.safe_load((Path(case_dir) / "case.yaml").read_text()) or {}
    return 2 ** len((cfg.get("domain") or {}).get("symmetry_planes") or [])
