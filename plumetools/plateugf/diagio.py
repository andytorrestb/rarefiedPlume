r"""Read what uniGasFoam's ``uniGasPlateDiagnostics`` writes.

Each run segment (a solver start) writes ``postProcessing/plateDiagnostics/<startTime>[_<k>]/``
with ``history.dat`` (one globally reduced row per step) and ``blocks.dat`` (block sums
of the angular, plane and spanwise tallies). A segment that crashed or ran out of
walltime may have flushed rows past its last checkpoint; the next segment restarts
from that checkpoint. So segment ``s`` contributes only rows before the first step
of the next segment (steps are exact; directory names are rounded), and for blocks
the later segment wins: nothing is lost or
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
#: History v2 appends the first-hit step totals: impacts whose particle had not hit
#: the wall before (repeat = total - first).
FIRST_COLUMNS = ["mIncFirst", "EinFirst", "EoutFirst", "FxFirst", "mIncUpFirst", "QUpFirst"]
HISTORY_COLUMNS_V2 = HISTORY_COLUMNS + FIRST_COLUMNS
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
    n_hits: int = 0           # blocks v2: bins of the wallHits tally (0 for v1)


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


def snap_time(h: pd.DataFrame, t: float, rtol: float = 1e-6) -> float:
    """The history time a (possibly rounded) time names: the nearest row's exact t
    when it lies within ``rtol`` of ``t``, else ``t`` unchanged.

    Time directories carry only writePrecision digits (0.059749381 for a step at
    t = 0.05974938115883391); a step is >= 1e-5 of t here, so 1e-6 is unambiguous.
    """
    if t <= 0.0 or h.empty:
        return t
    times = h["t"].to_numpy(float)
    i = int(np.abs(times - t).argmin())
    return float(times[i]) if abs(times[i] - t) <= rtol * t else t


def read_history(case_dir: Path) -> pd.DataFrame:
    """Every segment's rows, deduplicated across restarts, ordered by time.

    Segment s keeps the rows before the first step of the next segment that has
    rows; the later segment wins.  Steps are exact, whereas the segment's directory
    name carries only writePrecision digits of its start time (pilot job 87289: a
    name 2.7e-9 below the true restart time dropped the last pre-restart row).
    """
    segs = _need(case_dir, "history.dat")
    frames, versions = [], {}
    for seg in segs:
        path = seg / "history.dat"
        head = _header(path)
        version = {("history", "v1"): 1, ("history", "v2"): 2}.get(tuple(head.get("plateDiagnostics", [])))
        if version is None:
            raise ValueError(f"{path}: not a plateDiagnostics history v1/v2 file "
                             f"(header {head.get('plateDiagnostics')})")
        columns = HISTORY_COLUMNS if version == 1 else HISTORY_COLUMNS_V2
        if head.get("columns") != columns:
            raise ValueError(f"{path}: unexpected columns {head.get('columns')}")
        versions[seg.name] = version
        df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=columns)
        for column in HISTORY_COLUMNS_V2[len(columns):]:
            df[column] = np.nan
        frames.append(df.assign(segment=seg.name))
    if len(set(versions.values())) > 1:
        raise ValueError(f"{Path(case_dir)}: segments mix history versions "
                         + ", ".join(f"{k}: v{v}" for k, v in versions.items()))
    parts, next_step, next_start = [], np.inf, np.inf
    for seg, df in zip(reversed(segs), reversed(frames)):
        if np.isfinite(next_step):
            df = df[df["step"] < next_step]
        elif np.isfinite(next_start):
            # Every later segment is empty: fall back to its (rounded) start time.
            df = df[df["t"] <= next_start * (1 + 1e-6)]
        parts.append(df)
        if len(df):
            next_step = min(next_step, df["step"].min())
        next_start = _key(seg)[0]
    out = pd.concat(parts[::-1], ignore_index=True)
    out = out.sort_values("t", kind="stable").reset_index(drop=True)
    out.attrs["version"] = next(iter(versions.values()))
    return out


def _geometry(head: dict[str, list[str]], path: Path) -> BlockGeometry:
    if head.get("plateDiagnostics") not in (["blocks", "v1"], ["blocks", "v2"]):
        raise ValueError(f"{path}: not a plateDiagnostics blocks v1/v2 file")
    planes = [float(v) for v in head.get("planes", [])]
    band = lambda key: (float(head[key][0]), float(head[key][1]), int(head[key][2]))  # noqa: E731
    return BlockGeometry(
        block_interval=float(head["blockInterval"][0]),
        sphere_radii=[float(v) for v in head.get("sphereRadii", [])],
        n_theta=int(head["theta"][0]), theta_max_deg=float(head["theta"][1]),
        planes=[tuple(planes[i:i + 3]) for i in range(0, len(planes), 3)],
        bands_y=band("bandsY"), bands_z=band("bandsZ"), n_cos=int(head["cos"][0]),
        n_hits=int(head["hits"][0]) if "hits" in head else 0)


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


def read_label_field(path: Path) -> np.ndarray:
    """An ASCII ``labelField`` (e.g. a lagrangian per-parcel field): ``N{v}`` or ``N ( ... )``."""
    text = Path(path).read_text()
    body = text[text.index("}", text.index("FoamFile")) + 1:]
    body = re.sub(r"//.*", "", body).strip()
    m = re.match(r"(\d+)\s*\{\s*(-?\d+)\s*\}", body)
    if m:
        return np.full(int(m[1]), int(m[2]), dtype=np.int64)
    m = re.match(r"(\d+)\s*\((.*?)\)", body, re.S)
    if not m:
        raise ValueError(f"{path}: not an ASCII labelField")
    values = np.array(m[2].split(), dtype=np.int64)
    if values.size != int(m[1]):
        raise ValueError(f"{path}: {values.size} values, header says {m[1]}")
    return values


def symmetry_multiplicity(case_dir: Path) -> int:
    """Copies of the modelled part in the full problem: 2 per symmetry plane."""
    cfg = yaml.safe_load((Path(case_dir) / "case.yaml").read_text()) or {}
    return 2 ** len((cfg.get("domain") or {}).get("symmetry_planes") or [])
