"""The plate and Cai ``Allrun``s' opt-in in-run rebalancing, with stub OpenFOAM tools.

Every test runs once per family (``[plate]``, ``[cai]``): the two ``Allrun``s
carry the same rebalancing block, with only the family's CLI names differing.

The stubs (one Python script behind every tool name) record their calls and
write the files the real tools would, just enough for the real
``plumetools`` steps ``Allrun`` calls (``resume-plan``, ``mark-restart``,
``rebalance decide/weights/dict/clear/total/log``) to read:

* ``mpirun``/``uniGasFoam`` write one checkpoint on every rank. ``STUB_PLAN``
  scripts the calls in order, one ``mode:a,b[:nTimeSteps]`` token per call
  (the last token repeats): ``end`` writes at the controlDict's ``endTime``;
  ``stop`` first polls ``system/controlDict`` until ``stopAt writeNow`` (the
  watcher's edit, made on ``system/controlDict.watcher`` and renamed over it) and writes at start + ``STOP_STEP``. ``a,b`` are the
  particles per rank; ``nTimeSteps`` (default 0) goes into
  ``uniform/volFieldsMethod_Ar``. Each call also keeps a copy of the
  controlDict it ran with.
* ``reconstructPar`` writes every processor time missing from the case
  directory, with the summed cloud (``positions`` and ``typeId``). With
  ``STUB_RECONSTRUCT_FAIL`` set it leaves an empty time directory and fails.
* ``decomposePar -force`` replaces ``processor*``; at ``-time T`` it writes
  ``T`` on every rank, with ``STUB_SPLIT="a b"`` particles (default: the
  reconstructed total, split evenly) and processor0's averaging files copied
  in, as the real tool copies ``uniform/``.
* ``foamDictionary -entry K -set V`` really edits the file.
* ``qstat`` is absent (and ``PBS_JOBID`` unset), so no walltime is known.
* ``python -m plumetools.cai2012ugf.convert`` and ``... hpc provenance`` (the
  Cai ``Allrun``'s field conversion and provenance record, which need real
  fields and a git checkout) are logged to ``python_calls`` and skipped.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FOOTER = "\n// " + "*" * 73 + " //\n"
N_CELLS = 10
STOP_STEP = 0.001
#: The commit before rebalancing reached either Allrun: the "off" test's reference.
PRE_REBALANCE = "7b0ab5b"


@dataclass(frozen=True)
class Family:
    name: str
    root: Path
    case: str                   # the generated case's directory name

    @property
    def allrun(self) -> Path:
        return self.root / "baseCase" / "Allrun"


FAMILIES = {
    "plate": Family("plate", REPO / "cases" / "plate-unigas", "Kn100_zD25"),
    "cai": Family("cai", REPO / "cases" / "cai2012-unigas", "Kn10_np1x"),
}

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="bash on native Windows is WSL's and cannot open a Windows path; "
           "the suite runs under WSL")

STUB = r'''
import os, re, shutil, sys, time
from pathlib import Path

FOOTER = "\n// " + "*" * 73 + " //\n"
HEAD = "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n    object %s;\n}\n"
STUB_DIR = Path(os.environ["STUB_DIR"])
tool, args = sys.argv[1], sys.argv[2:]
with open(STUB_DIR / "calls", "a") as f:
    f.write(" ".join([tool, *args]) + "\n")


def entry(path, key):
    m = re.search(r"^\s*%s\s+([^;]*);" % key, Path(path).read_text(), re.M)
    return m.group(1).strip() if m else None


def times(base):
    out = []
    for p in Path(base).iterdir() if Path(base).is_dir() else ():
        try:
            out.append((float(p.name), p.name))
        except ValueError:
            pass
    return [n for _, n in sorted(out)]


def name(t):
    return "%.8g" % t


def cloud(base, n, cells=10):
    d = base / "lagrangian" / "uniGas"
    d.mkdir(parents=True, exist_ok=True)
    (d / "typeId").write_text(HEAD % ("labelField", "typeId") + "%d{0}\n" % n + FOOTER)
    lines = "".join("(0.1 0.2 0.3) %d\n" % (i % cells) for i in range(n))
    (d / "positions").write_text(HEAD % ("Cloud<uniGasParcel>", "positions")
                                 + "%d\n(\n%s)\n" % (n, lines) + FOOTER)


def averages(base, nts):
    (base / "uniform").mkdir(parents=True, exist_ok=True)
    (base / "uniform" / "volFieldsMethod_Ar").write_text(
        "nTimeSteps      %d;\ntimeCounter     %d;\nrhoNMean        3 { 0 };\n" % (nts, nts) + FOOTER)


def checkpoint(base, t, n, nts=0):
    base = Path(base) / t
    (base / "uniform").mkdir(parents=True, exist_ok=True)
    (base / "uniform" / "time").write_text("value %s;\ndeltaT 2.74e-06;\n" % t + FOOTER)
    averages(base, nts)
    cloud(base, n)


def count(path):
    m = re.search(r"^(\d+)\s*[{(]?", Path(path).read_text().split("}", 1)[1].strip(), re.M)
    return int(m.group(1))


def procs():
    return sorted((p for p in Path(".").glob("processor*") if re.fullmatch(r"processor\d+", p.name)),
                  key=lambda p: int(p.name[9:]))


if tool in ("mpirun", "uniGasFoam"):
    counter = STUB_DIR / "solver_calls"
    n = int(counter.read_text()) if counter.is_file() else 0
    counter.write_text(str(n + 1))
    shutil.copy("system/controlDict", STUB_DIR / ("controlDict.%d" % n))
    plan = os.environ.get("STUB_PLAN", "end:50,50").split()
    mode, counts, *rest = plan[min(n, len(plan) - 1)].split(":")
    counts = [int(c) for c in counts.split(",")]
    nts = int(rest[0]) if rest else 0
    ranks = procs()
    previous = times(ranks[0]) if ranks else []
    start = float(previous[-1]) if previous else 0.0
    if mode == "stop":
        if os.environ.get("STUB_HISTORY"):          # the history the solver would write by now
            import subprocess
            subprocess.run([sys.executable, os.environ["STUB_HISTORY"], str(start),
                            os.environ["STUB_STOP_STEP"]], check=True)
        waited = 0.0
        while entry("system/controlDict", "stopAt") != "writeNow":
            time.sleep(0.05)
            waited += 0.05
            if waited > 30:
                sys.exit("stub solver: the watcher never set stopAt writeNow")
        t = name(start + float(os.environ["STUB_STOP_STEP"]))
    else:
        t = name(float(entry("system/controlDict", "endTime")))
    for rank, c in zip(ranks, counts):
        checkpoint(rank, t, c, nts)
elif tool == "reconstructPar":
    ranks = procs()
    if os.environ.get("STUB_RECONSTRUCT_FAIL"):
        Path(times(ranks[0])[-1]).mkdir(exist_ok=True)      # a partial reconstruction
        sys.exit("stub reconstructPar: failing as asked")
    for t in times(ranks[0]):
        if Path(t).exists() or t == "0":
            continue
        total = sum(count(r / t / "lagrangian" / "uniGas" / "typeId") for r in ranks)
        checkpoint(".", t, total)
        shutil.copy(ranks[0] / t / "uniform" / "volFieldsMethod_Ar", Path(t) / "uniform")
elif tool == "decomposePar":
    assert "-force" in args, args
    dict_path = args[args.index("-decomposeParDict") + 1] if "-decomposeParDict" in args \
        else "system/decomposeParDict"
    np_ = int(entry(dict_path, "numberOfSubdomains"))
    t = args[args.index("-time") + 1] if "-time" in args else None
    if "-latestTime" in args:
        t = times(".")[-1]
    old = procs()
    for p in old:
        shutil.rmtree(p)
    for rank in range(np_):
        Path("processor%d" % rank).mkdir()
    if t and t != "0":
        total = count(Path(t) / "lagrangian" / "uniGas" / "typeId")
        split = os.environ.get("STUB_SPLIT")
        counts = [int(c) for c in split.split()] if split else \
            [total // np_ + (r < total % np_) for r in range(np_)]
        if len(counts) != np_:
            sys.exit("stub decomposePar: STUB_SPLIT has %d counts for %d ranks" % (len(counts), np_))
        for rank, c in enumerate(counts):
            base = Path("processor%d" % rank) / t
            (base / "uniform").mkdir(parents=True)
            shutil.copy(Path(t) / "uniform" / "time", base / "uniform")
            for f in (Path(t) / "uniform").glob("volFieldsMethod_*"):
                shutil.copy(f, base / "uniform")
            cloud(base, c)
elif tool == "foamDictionary":
    path, key, value = args[0], args[args.index("-entry") + 1], args[args.index("-set") + 1]
    key = key.split("/")[-1]
    text = Path(path).read_text()
    new, n = re.subn(r"^(\s*%s\s+)[^;]*;" % re.escape(key), lambda m: m.group(1) + value + ";",
                     text, count=1, flags=re.M)
    if not n:
        sys.exit("stub foamDictionary: no %s in %s" % (key, path))
    tmp = Path(path + ".stub-tmp")
    tmp.write_text(new)
    os.replace(tmp, path)
elif tool == "postProcess":
    sys.exit("stub postProcess: 0/decompositionWeight should already exist")
'''


def _stub_source() -> str:
    return STUB


def _generate_plate(family: Family, root: Path) -> Path:
    """The Smoke ``Kn100_zD25`` case with its dictionaries (no mesh)."""
    shutil.copy(family.root / "study.yaml", root / "study.yaml")
    shutil.copytree(family.root / "baseCase", root / "baseCase")
    env = _env(None)
    subprocess.run([sys.executable, "-c",
                    "import sys; from pathlib import Path; from plumetools.plateugf import generation;"
                    "generation.stage_smoke(Path(sys.argv[1]))", str(root)],
                   check=True, env=env, timeout=60)
    case = root / "Smoke" / family.case
    subprocess.run([sys.executable, "-m", "plumetools.plateugf", "setup", "."], cwd=case,
                   check=True, env=env, timeout=60, capture_output=True)
    return case


def _generate_cai(family: Family, root: Path) -> Path:
    """The Cai ``baseCase`` (its own ``case.yaml``) with the dictionaries
    ``Allmesh --dict-only`` writes (no mesh)."""
    case = root / family.case
    shutil.copytree(family.root / "baseCase", case)
    env = _env(None)
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    subprocess.run(["bash", "./Allmesh", "--dict-only"], cwd=case, check=True, env=env,
                   timeout=60, capture_output=True)
    return case


@pytest.fixture(scope="module", params=sorted(FAMILIES))
def generated(request, tmp_path_factory):
    """One small case of the family, with its dictionaries (no mesh), once per module."""
    family = FAMILIES[request.param]
    root = tmp_path_factory.mktemp(f"family-{family.name}")
    make = _generate_plate if family.name == "plate" else _generate_cai
    return family, make(family, root)


def _env(bin_dir):
    env = dict(os.environ)
    if bin_dir is not None:
        env["PATH"] = f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    for key in ("FOAM_APPBIN", "FOAM_USER_LIBBIN", "FOAM_SITE_LIBBIN", "FOAM_LIBBIN",
                "PBS_JOBID", "REBALANCE_HOURS", "STUB_PLAN", "STUB_SPLIT",
                "STUB_RECONSTRUCT_FAIL", "STUB_HISTORY"):
        env.pop(key, None)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    return env


class Case:
    def __init__(self, family: Family, directory: Path, stub_dir: Path, env: dict):
        self.family, self.dir, self.stub_dir, self.env = family, directory, stub_dir, env

    def run(self, *args, timeout=50, **env):
        full = dict(self.env, **{k: str(v) for k, v in env.items()})
        result = subprocess.run(["bash", "./Allrun", "--skip-build-check", *args], cwd=self.dir,
                                capture_output=True, text=True, env=full, timeout=timeout)
        return result

    @property
    def calls(self) -> list[str]:
        path = self.stub_dir / "calls"
        return path.read_text().splitlines() if path.is_file() else []

    def tools(self, skip=("foamDictionary",)) -> list[str]:
        return [c for c in self.calls if c.split()[0] not in skip]

    @property
    def python_calls(self) -> list[str]:
        """The skipped Cai ``convert``/``provenance`` steps, in order."""
        path = self.stub_dir / "python_calls"
        return path.read_text().splitlines() if path.is_file() else []

    def controldict(self, n: int) -> str:
        return (self.stub_dir / f"controlDict.{n}").read_text()

    def checkpoint(self, t: str, counts, nts=0):
        """A complete write at ``t`` on every rank, as the stub solver writes it."""
        for rank, n in enumerate(counts):
            base = self.dir / f"processor{rank}" / t
            (base / "uniform").mkdir(parents=True)
            (base / "uniform" / "time").write_text(f"value {t};\ndeltaT 2.74e-06;\n" + FOOTER)
            (base / "uniform" / "volFieldsMethod_Ar").write_text(
                f"nTimeSteps      {nts};\ntimeCounter     {nts};\nrhoNMean        3 {{ 0 }};\n"
                + FOOTER)
            cloud = base / "lagrangian" / "uniGas"
            cloud.mkdir(parents=True)
            (cloud / "typeId").write_text(
                "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class labelField;\n"
                f"    object typeId;\n}}\n{n}{{0}}\n" + FOOTER)
            lines = "".join(f"(0.1 0.2 0.3) {i % N_CELLS}\n" for i in range(n))
            (cloud / "positions").write_text(
                "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class Cloud<uniGasParcel>;\n"
                f"    object positions;\n}}\n{n}\n(\n{lines})\n" + FOOTER)

    def log_lines(self) -> list[str]:
        path = self.dir / "rebalance.log"
        return path.read_text().splitlines() if path.is_file() else []


def foam_value(text: str, key: str) -> str:
    return re.search(rf"^\s*{key}\s+([^;]*);", text, re.M).group(1).strip()


def _make_case(generated: tuple[Family, Path], parent: Path, allrun: Path | None = None) -> Case:
    family, source = generated
    directory = parent / family.case
    shutil.copytree(source, directory)
    shutil.copy2(allrun or family.allrun, directory / "Allrun")
    dpd = directory / "system" / "decomposeParDict"
    dpd.write_text(re.sub(r"^numberOfSubdomains\s+\d+;", "numberOfSubdomains  2;",
                          dpd.read_text(), flags=re.M))
    poly = directory / "constant" / "polyMesh"
    poly.mkdir(parents=True, exist_ok=True)
    (poly / "owner").write_text(
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class labelList;\n"
        f'    note "nPoints:20  nCells:{N_CELLS}  nFaces:40  nInternalFaces:10";\n'
        "    object owner;\n}\n0()\n" + FOOTER)
    if family.name == "plate":
        # weights_for's field (the plate Allrun decomposes on expected weights)
        (directory / "0").mkdir(exist_ok=True)
        (directory / "0" / "decompositionWeight").write_text(
            "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class volScalarField;\n"
            "    object decompositionWeight;\n}\ninternalField uniform 1;\n" + FOOTER)

    stub_dir = parent / "stubs"
    bin_dir = stub_dir / "bin"
    bin_dir.mkdir(parents=True)
    (stub_dir / "stub.py").write_text(_stub_source())
    for tool in ("mpirun", "uniGasFoam", "decomposePar", "reconstructPar", "foamDictionary",
                 "postProcess"):
        stub = bin_dir / tool
        stub.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{stub_dir / "stub.py"}" {tool} "$@"\n')
        stub.chmod(0o755)
    python = bin_dir / "python"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = -m ]; then\n'
        '    case "$2 ${3:-}" in\n'
        '        "plumetools.cai2012ugf.convert "*|"plumetools.cai2012ugf.hpc provenance")\n'
        f'            echo "python $*" >> "{stub_dir / "python_calls"}"; exit 0 ;;\n'
        "    esac\n"
        "fi\n"
        f'exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    env = _env(bin_dir)
    env["STUB_DIR"] = str(stub_dir)
    env["STUB_STOP_STEP"] = str(STOP_STEP)
    return Case(family, directory, stub_dir, env)


@pytest.fixture
def case(generated, tmp_path):
    return _make_case(generated, tmp_path)


@pytest.fixture
def window(case):
    text = (case.dir / "system" / "controlDict.startup").read_text()
    sampling = (case.dir / "system" / "controlDict.sampling").read_text()
    return float(foam_value(text, "endTime")), float(foam_value(sampling, "endTime"))


def name(t: float) -> str:
    return "%.8g" % t


# --------------------------------------------------------------------------- #
# off by default
# --------------------------------------------------------------------------- #

def test_off_by_default_changes_nothing(case, generated, tmp_path):
    """Without the option or REBALANCE_HOURS, the run is the one the old Allrun makes."""
    allrun = case.family.allrun.relative_to(REPO).as_posix()
    shown = subprocess.run(["git", "show", f"{PRE_REBALANCE}:{allrun}"],
                           cwd=REPO, capture_output=True, text=True)
    if shown.returncode != 0:
        pytest.skip(f"the pre-rebalancing Allrun ({PRE_REBALANCE}) is not reachable here "
                    f"(shallow clone?): {shown.stderr.strip()}")
    old = shown.stdout
    (tmp_path / "Allrun.old").write_text(old)
    reference = _make_case(generated, tmp_path / "reference", tmp_path / "Allrun.old")
    for c in (case, reference):
        c.checkpoint("0.002", (90, 10))       # imbalanced: rebalancing would act on it

    result = case.run()
    expected = reference.run()
    assert expected.returncode == 0, expected.stderr
    assert result.returncode == 0, result.stderr
    assert case.calls == reference.calls
    assert case.python_calls == reference.python_calls
    if case.family.name == "cai":
        assert [c.split()[2] for c in case.python_calls] == ["plumetools.cai2012ugf.hpc",
                                                            "plumetools.cai2012ugf.convert"]
    assert (result.stdout.replace(str(case.stub_dir), "STUBS")
            == expected.stdout.replace(str(reference.stub_dir), "STUBS"))
    assert [c.split()[0] for c in case.calls] == ["mpirun", "mpirun", "reconstructPar"]
    assert case.controldict(0) == reference.controldict(0)     # no writeInterval refit
    assert not (case.dir / "rebalance.log").exists()
    assert not (case.dir / "system" / "decomposeParDict.rebalance").exists()


def test_no_rebalance_file_turns_it_off(case, generated, tmp_path):
    """NO_REBALANCE in the case directory beats REBALANCE_HOURS: the run is the off run."""
    reference = _make_case(generated, tmp_path / "reference")
    for c in (case, reference):
        c.checkpoint("0.002", (90, 10))       # imbalanced: rebalancing would act on it
    (case.dir / "NO_REBALANCE").touch()

    result = case.run(REBALANCE_HOURS="0.0005")
    expected = reference.run()
    assert expected.returncode == 0, expected.stderr
    assert result.returncode == 0, result.stdout + result.stderr
    assert case.calls == reference.calls
    assert [c.split()[0] for c in case.calls] == ["mpirun", "mpirun", "reconstructPar"]
    assert case.controldict(0) == reference.controldict(0)     # no writeInterval refit
    assert sum("NO_REBALANCE" in line for line in result.stdout.splitlines()) == 1
    assert "NO_REBALANCE" not in expected.stdout
    assert not (case.dir / "rebalance.log").exists()
    assert not (case.dir / "system" / "decomposeParDict.rebalance").exists()


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_hpc_env_rebalance_default(family, tmp_path):
    """hpc_env.sh: REBALANCE_HOURS unset -> 24; set empty -> stays empty (off)."""
    fam = FAMILIES[family]
    here = tmp_path / fam.root.name
    here.mkdir()
    shutil.copy(fam.root / "hpc_env.sh", here / "hpc_env.sh")
    shared = tmp_path / "cai2012-kn-extension"       # the cluster setup it sources: stubbed
    shared.mkdir()
    (shared / "hpc_env.sh").write_text("true\n")
    script = 'source "$1" >/dev/null || exit 9; printf "[%s]" "${REBALANCE_HOURS-UNSET}"'
    env = {k: v for k, v in os.environ.items() if k != "REBALANCE_HOURS"}
    for value, expected in ((None, "[24]"), ("", "[]"), ("6", "[6]")):
        run_env = dict(env) if value is None else dict(env, REBALANCE_HOURS=value)
        r = subprocess.run(["bash", "-c", script, "x", str(here / "hpc_env.sh")],
                           capture_output=True, text=True, env=run_env, timeout=20)
        assert r.returncode == 0, r.stderr
        assert r.stdout == expected, (value, r.stdout)
    text = (fam.root / "hpc_env.sh").read_text()
    assert "NO_REBALANCE" in text
    assert "#     REBALANCE_HOURS= msub runCase.sh" not in text     # the old, wrong opt-out


def test_help_documents_the_option(case):
    result = subprocess.run(["bash", "./Allrun", "--help"], cwd=case.dir, capture_output=True,
                            text=True, env=case.env, timeout=20)
    assert "--rebalance-every HOURS" in result.stdout
    assert "REBALANCE_HOURS" in result.stdout


def test_bad_period_is_refused(case):
    result = case.run(REBALANCE_HOURS="soon")
    assert result.returncode != 0
    assert "'soon'" in result.stderr and "hours" in result.stderr
    assert case.calls == []


# --------------------------------------------------------------------------- #
# the watcher and the re-split
# --------------------------------------------------------------------------- #

def test_watcher_stops_startup_leg_and_resplits(case, window):
    startup_end, _ = window
    result = case.run(REBALANCE_HOURS="0.0005",          # 1.8 s
                      STUB_PLAN="stop:90,10 end:50,50", STUB_SPLIT="50 50")
    assert result.returncode == 0, result.stdout + result.stderr
    t = name(STOP_STEP)
    tools = case.tools()
    assert tools == [
        "decomposePar -force",
        "mpirun -np 2 uniGasFoam -parallel",
        "reconstructPar -newTimes",
        f"decomposePar -force -time {t} -decomposeParDict system/decomposeParDict.rebalance",
        "mpirun -np 2 uniGasFoam -parallel",
        "mpirun -np 2 uniGasFoam -parallel",
        "reconstructPar -newTimes",
    ], "\n".join(case.calls)
    # the watcher's edit (on a copy, renamed over the live file), then the
    # per-leg copy put stopAt back
    assert "foamDictionary system/controlDict.watcher -entry stopAt -set writeNow" in case.calls
    assert not any(c.startswith("foamDictionary system/controlDict -entry stopAt")
                   for c in case.calls)
    assert not (case.dir / "system" / "controlDict.watcher").exists()
    assert foam_value(case.controldict(1), "stopAt") == "endTime"
    assert foam_value((case.dir / "system" / "controlDict").read_text(), "stopAt") == "endTime"
    assert not (case.dir / ".rebalance-stop").exists()

    lines = case.log_lines()
    go = [line for line in lines if "decision=go" in line]
    assert len(go) == 1, lines
    assert f"at={t}" in go[0]
    done = [line for line in lines if "result=ok" in line]
    assert len(done) == 1, lines
    assert "before=0.8" in done[0] and "after=0" in done[0]
    for step in ("reconstruct_s=", "weights_s=", "dict_s=", "decompose_s=", "clear_s=",
                 "total_s="):
        assert step in done[0]
    # the re-split cleared the copied averages and decomposed on measured weights
    assert not list(case.dir.glob(f"processor*/{t}/uniform/volFieldsMethod_*"))
    assert (case.dir / t / "decompositionWeight").is_file()
    rebalance = (case.dir / "system" / "decomposeParDict.rebalance").read_text()
    assert "numberOfSubdomains 2;" in rebalance and "scotch" in rebalance
    assert "rebalance" in result.stdout and "re-split" in result.stdout


def test_balanced_resume_skips_resplit(case):
    case.checkpoint("0.002", (50, 50))
    result = case.run(REBALANCE_HOURS="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert [c.split()[0] for c in case.tools()] == ["mpirun", "mpirun", "reconstructPar"]
    skips = [line for line in case.log_lines() if "decision=skip" in line]
    assert skips and "at=0.002" in skips[0] and "imbalance" in skips[0]
    assert "decision=go" not in "\n".join(case.log_lines())


def test_sampling_resume_with_live_averages_skips(case, window):
    startup_end, sampling_end = window
    t = name((startup_end + sampling_end) / 2)
    case.checkpoint(t, (90, 10), nts=40)
    result = case.run(REBALANCE_HOURS="1", STUB_PLAN="end:90,10:80")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not any(c.startswith("decomposePar") for c in case.calls)
    assert [c.split()[0] for c in case.tools()] == ["mpirun", "reconstructPar"]
    lines = case.log_lines()
    assert len(lines) == 1 and "decision=skip" in lines[0] and "averages" in lines[0], lines


def test_decide_failure_continues_on_the_old_split(case):
    """An unreadable cloud makes ``decide`` fail: warn, skip, keep running."""
    case.checkpoint("0.002", (90, 10))
    typeid = case.dir / "processor1" / "0.002" / "lagrangian" / "uniGas" / "typeId"
    typeid.write_text(typeid.read_text().replace("format ascii", "format binary"))
    result = case.run(REBALANCE_HOURS="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert [c.split()[0] for c in case.tools()] == ["mpirun", "mpirun", "reconstructPar"]
    assert "WARNING" in result.stdout
    assert any("decision=skip" in line and "binary" in line for line in case.log_lines())


def test_writeinterval_refit_on_startup_resume(case, window):
    startup_end, _ = window
    case.checkpoint("0.003", (50, 50))
    result = case.run(REBALANCE_HOURS="1")
    assert result.returncode == 0, result.stdout + result.stderr
    interval = float(foam_value(case.controldict(0), "writeInterval"))
    end = float(foam_value(case.controldict(0), "endTime"))
    assert end == pytest.approx(startup_end)
    k = (end - 0.003) / interval
    assert k == pytest.approx(round(k), abs=1e-6) and round(k) >= 1
    # the sampling leg is not refitted
    sampling = (case.dir / "system" / "controlDict.sampling").read_text()
    assert foam_value(case.controldict(1), "writeInterval") == foam_value(sampling, "writeInterval")


def test_watcher_cleaned_up_when_solver_ends_first(case):
    """A solver that ends before the period leaves no watcher, mark or edit behind."""
    hours = 0.0101                                     # 36.36 s: longer than the whole run
    t0 = time.monotonic()
    result = case.run(REBALANCE_HOURS=str(hours))
    elapsed = time.monotonic() - t0
    assert result.returncode == 0, result.stdout + result.stderr
    assert elapsed < 30, elapsed                       # Allrun did not wait for the sleep
    assert not (case.dir / ".rebalance-stop").exists()
    assert not any("stopAt" in c for c in case.calls)
    leftover = subprocess.run(["pgrep", "-f", "sleep 36.36"], capture_output=True, text=True)
    assert leftover.stdout.strip() == "", leftover.stdout


def test_watcher_stop_in_capped_leg_continues(case):
    """The capped leg's ``break`` is for the cap, not for a watcher stop."""
    result = case.run("--stop-at-transits", "0.5", REBALANCE_HOURS="0.0005",
                      STUB_PLAN="stop:50,50 end:50,50")
    assert result.returncode == 0, result.stdout + result.stderr
    assert [c.split()[0] for c in case.tools()] == ["decomposePar", "mpirun", "mpirun",
                                                    "reconstructPar"]
    assert "ran to the --stop-at-transits cap" in result.stdout
    assert not (case.dir / ".rebalance-stop").exists()


def test_lost_particles_write_marker_and_block_reruns(case):
    result = case.run(REBALANCE_HOURS="0.0005", STUB_PLAN="stop:90,10 end:50,50",
                      STUB_SPLIT="45 45")
    assert result.returncode != 0
    marker = case.dir / "REBALANCE_FAILED"
    assert marker.is_file()
    text = marker.read_text()
    t = name(STOP_STEP)
    assert "100" in text and "90" in text and t in text
    assert any("result=failed" in line for line in case.log_lines())
    assert sum(c.startswith("mpirun") for c in case.calls) == 1   # never ran on the bad split

    before = len(case.calls)
    again = case.run(REBALANCE_HOURS="0.0005")
    assert again.returncode != 0
    assert "remove it after checking" in again.stderr
    assert "100" in again.stderr
    assert len(case.calls) == before                                # no tool ran


def test_interrupted_resplit_writes_marker(case):
    """A step that fails mid-way leaves the processors in an unknown state: block reruns."""
    result = case.run(REBALANCE_HOURS="0.0005", STUB_PLAN="stop:90,10 end:50,50",
                      STUB_SPLIT="50")               # decomposePar stub crashes on a short split
    assert result.returncode != 0
    assert (case.dir / "REBALANCE_FAILED").is_file()
    assert "decompose" in (case.dir / "REBALANCE_FAILED").read_text()
    assert sum(c.startswith("mpirun") for c in case.calls) == 1


def test_second_resplit_prunes_the_first_reconstructed_cloud(case):
    """Only the newest re-split keeps its reconstructed cloud in the case directory."""
    result = case.run(REBALANCE_HOURS="0.0005",
                      STUB_PLAN="stop:90,10 stop:90,10 end:50,50")
    assert result.returncode == 0, result.stdout + result.stderr
    first, second = name(STOP_STEP), name(2 * STOP_STEP)
    ok = [line for line in case.log_lines() if "result=ok" in line]
    assert len(ok) == 2, case.log_lines()
    assert f"at={first}" in ok[0] and "pruned=" not in ok[0]
    assert f"at={second}" in ok[1] and f"pruned={first}/lagrangian" in ok[1]
    assert (case.dir / first).is_dir()                            # only the cloud went
    assert (case.dir / first / "uniform" / "time").is_file()
    assert not (case.dir / first / "lagrangian").exists()
    assert (case.dir / second / "lagrangian" / "uniGas" / "positions").is_file()
    for rank in (0, 1):                                           # processor dirs untouched
        assert (case.dir / f"processor{rank}" / second / "lagrangian" / "uniGas").is_dir()


def test_reconstruct_failure_marker_says_delete_the_partial_time(case):
    result = case.run(REBALANCE_HOURS="0.0005", STUB_PLAN="stop:90,10 end:50,50",
                      STUB_RECONSTRUCT_FAIL="1")
    assert result.returncode != 0
    t = name(STOP_STEP)
    text = (case.dir / "REBALANCE_FAILED").read_text()
    assert "'reconstruct' step" in text
    assert "intact" in text and f"rm -rf {case.dir}/{t}" in text
    assert "-newTimes" in text
    assert "partial split" not in text and "new split" not in text
    assert (case.dir / "processor0" / t / "lagrangian").is_dir()  # the old split is there
    assert any("result=failed" in line and "step=reconstruct" in line for line in case.log_lines())
    assert sum(c.startswith("mpirun") for c in case.calls) == 1


def test_decompose_latest_uses_measured_weights(case):
    """A -np change re-decomposes; with rebalancing on, on the measured particles."""
    case.checkpoint("0.002", (90, 10))
    result = case.run("-np", "3", REBALANCE_HOURS="1", STUB_PLAN="end:40,30,30")
    assert result.returncode == 0, result.stdout + result.stderr
    decomposes = [c for c in case.calls if c.startswith("decomposePar")]
    assert decomposes[0] == ("decomposePar -force -time 0.002 "
                             "-decomposeParDict system/decomposeParDict.rebalance")
    rebalance = (case.dir / "system" / "decomposeParDict.rebalance").read_text()
    assert "numberOfSubdomains 3;" in rebalance
    assert (case.dir / "0.002" / "decompositionWeight").is_file()
    assert not list(case.dir.glob("processor*/0.002/uniform/volFieldsMethod_*"))


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_runcase_promotes_allrun_next(family, tmp_path):
    """A staged Allrun.next replaces Allrun before the job runs it (running jobs hold the old file)."""
    fam = FAMILIES[family]
    case_dir = tmp_path / "Cases" / "c1"
    case_dir.mkdir(parents=True)
    (case_dir / "case.yaml").write_text("x: 1\n")
    (case_dir / "unigas.yaml").write_text("x: 1\n")
    (case_dir / "Allrun").write_text("echo OLD\n")
    (case_dir / "Allrun.next").write_text("echo NEW\n")
    shutil.copy(fam.root / "baseCase" / "runCase.sh", case_dir / "runCase.sh")
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    (stub_bin / "python").write_text("#!/bin/bash\nexit 0\n")      # `finished` -> already finished
    (stub_bin / "python").chmod(0o755)
    (tmp_path / "hpc_env.sh").write_text('export PATH="%s:$PATH"\n' % stub_bin)
    result = subprocess.run(
        ["bash", "runCase.sh"], cwd=case_dir, capture_output=True, text=True, timeout=30,
        env={**os.environ, "PBS_O_WORKDIR": str(case_dir)})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "promoted Allrun.next" in result.stdout
    assert "NEW" in (case_dir / "output.log").read_text()
    assert "OLD" not in (case_dir / "output.log").read_text()
    assert not (case_dir / "Allrun.next").exists()
