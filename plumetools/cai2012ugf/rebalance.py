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

Beyond the checks, it writes what the restart needs: weights measured from the
reconstructed particle positions, a scotch ``decomposeParDict`` that uses them,
and the removal of the averaging state, plus a CLI for ``Allrun``.

Everything reads ASCII files only: a binary header raises ``RebalanceError``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from dataclasses import dataclass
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


_N_CELLS = re.compile(r"nCells:\s*(\d+)")
_CELL = re.compile(r"\)\s*(?:\d+\s+)*?(\d+)\s*$")
_REMAINING = re.compile(r"Walltime\.Remaining\s*=\s*(\d+)")


def _n_cells(case_dir: Path) -> int:
    owner = Path(case_dir) / "constant" / "polyMesh" / "owner"
    m = _N_CELLS.search(_head(owner))
    if not m:
        raise RebalanceError(f"{owner}: no 'nCells:' in the header note")
    return int(m.group(1))


def cell_counts(case_dir: Path, time: str) -> np.ndarray:
    """Particles per global cell from the reconstructed ``<time>`` cloud positions.

    The cell label is the last integer on each ``(x y z) celli`` line. The file
    is streamed, as a large case holds tens of millions of particles.
    """
    n_cells = _n_cells(case_dir)
    path = Path(case_dir) / time / "lagrangian" / CLOUD / "positions"
    if re.search(r"format\s+binary\b", _head(path)):
        raise RebalanceError(f"{path}: binary format is not supported")
    labels: list[int] = []
    chunks: list[np.ndarray] = []
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            if line.startswith("("):
                m = _CELL.search(line)
                if m:
                    labels.append(int(m.group(1)))
                    if len(labels) >= 1_000_000:
                        chunks.append(np.array(labels, dtype=np.int64))
                        labels = []
    chunks.append(np.array(labels, dtype=np.int64))
    all_labels = np.concatenate(chunks)
    if all_labels.size and all_labels.max() >= n_cells:
        raise RebalanceError(f"{path}: cell {all_labels.max()} >= nCells {n_cells}")
    return np.bincount(all_labels, minlength=n_cells)


def write_measured_weights(case_dir: Path, time: str) -> Path:
    """``<time>/decompositionWeight`` = particles per cell + ``CELL_COST``."""
    from plumetools.plateugf.weights import CELL_COST, write_field
    weights = cell_counts(case_dir, time) + CELL_COST
    return write_field(Path(case_dir) / time / "decompositionWeight", weights)


def write_rebalance_dict(case_dir: Path, source: Path) -> Path:
    """``system/decomposeParDict.rebalance``: scotch on the measured weights."""
    m = re.search(r"^\s*numberOfSubdomains\s+(\d+)\s*;", Path(source).read_text(), re.M)
    if not m:
        raise RebalanceError(f"{source}: no numberOfSubdomains")
    out = Path(case_dir) / "system" / "decomposeParDict.rebalance"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
        "    class       dictionary;\n    object      decomposeParDict;\n}\n\n"
        "// Written by python -m plumetools.cai2012ugf.rebalance dict\n\n"
        f"numberOfSubdomains {m.group(1)};\n\n"
        "method scotch;\n\n"
        "weightField decompositionWeight;\n")
    return out


def clear_averages(case_dir: Path, time: str) -> int:
    """Delete ``uniform/volFieldsMethod_*`` under every ``processor*/<time>`` and ``<time>``."""
    case_dir = Path(case_dir)
    n = 0
    for base in [*(p / time for p in _processor_dirs(case_dir)), case_dir / time]:
        for f in (base / "uniform").glob("volFieldsMethod_*"):
            f.unlink()
            n += 1
    return n


def walltime_left() -> float | None:
    """``Walltime.Remaining`` (s) of this PBS job, or None when it cannot be read."""
    jobid = os.environ.get("PBS_JOBID")
    if not jobid:
        return None
    try:
        r = subprocess.run(["qstat", "-f", jobid], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    m = _REMAINING.search(r.stdout)
    return float(m.group(1)) if m else None


@dataclass
class Decision:
    go: bool
    reason: str
    imbalance: float
    total: int


def decide(case_dir: Path, time: str, *, min_imbalance: float = 0.5,
           walltime_left_s: float | None, min_walltime_s: float = 7200,
           pbs_job: bool = False) -> Decision:
    """Whether to rebalance at ``time``; the first failing check is the reason.

    ``walltime_left_s`` None skips the walltime floor. Inside a PBS job
    (``pbs_job``) that means qstat could not tell, and the imbalance reasons
    then say ``walltime unknown`` so rebalance.log shows the floor was skipped.
    """
    case_dir = Path(case_dir)
    if not (case_dir / "processor0" / time).is_dir():
        return Decision(False, f"no processor0/{time} in {case_dir}", 0.0, 0)
    counts = rank_counts(case_dir, time)
    total = int(counts.sum())
    imb = imbalance(counts)
    if total == 0:
        return Decision(False, f"no particles at {time}", imb, 0)
    live = unreset_averages(case_dir, time)
    if live:
        names = ", ".join(p.relative_to(case_dir).as_posix() for p in live[:3])
        more = f" (+{len(live) - 3} more)" if len(live) > 3 else ""
        return Decision(False, f"averages still accumulating at {time}: {names}{more}", imb, total)
    if walltime_left_s is not None and walltime_left_s < min_walltime_s:
        return Decision(False, f"walltime left {walltime_left_s:.0f} s < {min_walltime_s:.0f} s",
                        imb, total)
    note = ""
    if walltime_left_s is None and pbs_job and min_walltime_s > 0:
        note = f" (walltime unknown: qstat gave none, {min_walltime_s:.0f} s floor not checked)"
    if imb < min_imbalance:
        return Decision(False, f"imbalance {imb:.3g} < {min_imbalance:.3g}{note}", imb, total)
    return Decision(True, f"imbalance {imb:.3g} >= {min_imbalance:.3g}{note}", imb, total)


def log(case_dir: Path, **fields) -> None:
    """Append one timestamped ``key=value`` line to ``rebalance.log``."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = " ".join([f"time={stamp}", *(f"{k}={v}" for k, v in fields.items())])
    with open(Path(case_dir) / "rebalance.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m plumetools.cai2012ugf.rebalance")
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("decide", "total", "weights", "dict", "clear", "log"):
        sp = steps.add_parser(name)
        sp.add_argument("case_dir", type=Path)
        sp.add_argument("--time", required=name != "log")
        if name == "decide":
            sp.add_argument("--min-imbalance", type=float, default=0.5)
            sp.add_argument("--min-walltime", type=float, default=7200)
        if name == "dict":
            sp.add_argument("--source", type=Path, required=True)
    args, extra = parser.parse_known_args(argv)
    if extra and args.step != "log":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")

    try:
        if args.step == "decide":
            d = decide(args.case_dir, args.time, min_imbalance=args.min_imbalance,
                       walltime_left_s=walltime_left(), min_walltime_s=args.min_walltime,
                       pbs_job=bool(os.environ.get("PBS_JOBID")))
            print(f"REBALANCE={1 if d.go else 0}")
            print(f"REBALANCE_TOTAL={d.total}")
            print(f"REBALANCE_IMBALANCE={d.imbalance:.4g}")
            print(d.reason, file=sys.stderr)
        elif args.step == "total":
            print(int(rank_counts(args.case_dir, args.time).sum()))
        elif args.step == "weights":
            print(write_measured_weights(args.case_dir, args.time))
        elif args.step == "dict":
            print(write_rebalance_dict(args.case_dir, args.source))
        elif args.step == "clear":
            print(f"cleared {clear_averages(args.case_dir, args.time)} averaging files at {args.time}")
        else:
            # the key=value pairs follow --time, which argparse cannot mix with a positional list
            fields = dict(f.split("=", 1) for f in extra)
            log(args.case_dir, **fields)
            print(f"logged {len(fields)} fields to {args.case_dir / 'rebalance.log'}")
    except (RebalanceError, OSError, ValueError) as exc:
        print(f"rebalance {args.step}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
