"""In-run load rebalancing for uniGasFoam: measure the imbalance, check the restart.

uniGasFoam keeps the decomposition it started with while the particles move, so
a run that begins balanced drifts until one rank holds most of them and sets
the pace. Rebalancing stops the run, ``reconstructPar`` + ``decomposePar`` at
the last written time, and restarts. This module holds the pieces that decide
whether that is worth doing and whether it is safe:

* the particles per rank, read from the head of each ``processorN`` cloud file
  (the list length is in the header, so no rank's positions are parsed);
* the imbalance, ``(max - mean) / mean``, the same figure uniGasFoam logs;
* a check that the time-averaged fields were reset at that time. Re-decomposing
  moves cells between ranks, and an average that is still accumulating cannot
  be moved with them, so the restart is only valid when every
  ``volFieldsMethod_*`` has ``nTimeSteps`` and ``timeCounter`` at 0.

Everything reads ASCII files only: a binary header raises ``RebalanceError``.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

CLOUD = "uniGas"

_HEAD_BYTES = 4096
_COUNT = re.compile(r"^\s*(\d+)\s*(?:[{(]|$)")
_COUNTER = re.compile(r"^\s*(nTimeSteps|timeCounter)\s+(\S+);")
_COUNTERS = ("nTimeSteps", "timeCounter")


class RebalanceError(RuntimeError):
    """A file this module cannot read safely (e.g. binary format)."""


def _head(path: Path) -> str:
    with open(path, "rb") as f:
        return f.read(_HEAD_BYTES).decode("ascii", errors="replace")


def lagrangian_count(path: Path) -> int:
    """List length from the header of a lagrangian field file (0 if empty)."""
    lines = _head(path).splitlines()
    in_header = False
    past_header = False
    for line in lines:
        s = line.strip()
        if not past_header:
            if re.match(r"format\s+binary\b", s):
                raise RebalanceError(f"{path}: binary format is not supported")
            if s == "{":
                in_header = True
            elif s == "}" and in_header:
                past_header = True
            continue
        m = _COUNT.match(line)
        if m:
            return int(m.group(1))
    raise RebalanceError(f"{path}: no list length found in the first {_HEAD_BYTES} bytes")


def _processor_dirs(case_dir: Path) -> list[Path]:
    dirs = [p for p in Path(case_dir).glob("processor*")
            if re.fullmatch(r"processor\d+", p.name)]
    return sorted(dirs, key=lambda p: int(p.name[len("processor"):]))


def rank_counts(case_dir: Path, time: str) -> np.ndarray:
    """Particles per ``processorN`` at ``time``, ordered by N; 0 if no cloud file."""
    counts = []
    for proc in _processor_dirs(case_dir):
        f = proc / time / "lagrangian" / CLOUD / "typeId"
        counts.append(lagrangian_count(f) if f.is_file() else 0)
    return np.array(counts, dtype=int)


def imbalance(counts: np.ndarray) -> float:
    """``(max - mean) / mean``; 0.0 when there are no particles."""
    counts = np.asarray(counts, dtype=float)
    mean = counts.mean() if counts.size else 0.0
    if mean == 0.0:
        return 0.0
    return float((counts.max() - mean) / mean)


def _is_reset(path: Path) -> bool:
    found: dict[str, str] = {}
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            for line in f:
                m = _COUNTER.match(line)
                if m:
                    found[m.group(1)] = m.group(2)
                    if len(found) == len(_COUNTERS):
                        break
                elif found and line.strip() and not line.lstrip().startswith("//"):
                    break  # first list entry: the counters are above it
    except OSError:
        return False
    if len(found) != len(_COUNTERS):
        return False
    try:
        return all(float(v) == 0 for v in found.values())
    except ValueError:
        return False


def unreset_averages(case_dir: Path, time: str) -> list[Path]:
    """Every ``volFieldsMethod_*`` at ``time`` whose counters are not both 0."""
    bad = []
    for proc in _processor_dirs(case_dir):
        for f in sorted((proc / time / "uniform").glob("volFieldsMethod_*")):
            if not _is_reset(f):
                bad.append(f)
    return bad
