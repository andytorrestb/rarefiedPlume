#PBS -S /bin/bash
#PBS -q shortq
#PBS -l walltime=2:00:00
#PBS -l nodes=1:ppn=12
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N diag-solvertest
#
# Solver tests of uniGasPlateDiagnostics on the smoke mesh (Tests/, staged by
# `python generate_cases.py --smoke`), with the diagnostics build:
#
#     msub -v TEST=history,CASES="Kn100_zD25 Kn100_free" runSolverTest.sh
#     msub -v TEST=restart,CASES=Kn100_zD25 runSolverTest.sh     # the restart test
#
# Variables: CASES (default "Kn100_zD25 Kn100_free"), TEST (comma list of
# diag-check tests, default history), TRANSITS (default 2 = the whole smoke run).
# TEST=restart instead runs the restart sequence (plan Task 7): to 1 transit, on to
# 2, a forced re-split (reconstructPar + decomposePar), on to 3, then
# diag-check restart and identity. Exits non-zero on the first failure.
if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-diagnostics\n' >&2
    exit 1
fi
cd "$PBS_O_WORKDIR"
source ./hpc_env.sh || exit 1      # before set -u: Lmod and OpenFOAM read unset variables
set -uo pipefail
CASES=${CASES:-"Kn100_zD25 Kn100_free"}
TEST=${TEST:-history}
TRANSITS=${TRANSITS:-2}
STATUS=0

fail() { printf 'FAILED: %s\n' "$*" >&2; STATUS=1; }

run_to() {   # run_to <transits>
    printf '>>> Allrun to %s transit(s)\n' "$1"
    REBALANCE_HOURS=0 ./Allrun -np 12 --stop-at-transits "$1" >> output.log 2>> error.log \
        || { tail -20 error.log >&2; return 1; }
}

checks() {   # checks <comma list>
    local t
    for t in ${1//,/ }; do
        python -m plumetools.plateugf diag-check . --test "$t" || return 1
    done
}

for case in $CASES; do
    dir=Tests/$case
    [ -d "$dir" ] || { fail "no $dir: run python generate_cases.py --smoke"; break; }
    printf '\n### %s (%s)\n' "$case" "$TEST"
    (
        cd "$dir" || exit 1
        if [ ! -d constant/polyMesh ]; then
            ./Allmesh > log.Allmesh.test 2>&1 || { tail -30 log.Allmesh.test >&2; exit 1; }
        fi
        if [ "$TEST" = restart ]; then
            run_to 1 && run_to 2 || exit 1
            latest=$(ls -d processor0/[0-9]* | sed 's#processor0/##' | sort -g | tail -1)
            printf '>>> forced re-split at t = %s\n' "$latest"
            reconstructPar -latestTime > log.reconstructPar.test 2>&1 || exit 1
            decomposePar -force -latestTime > log.decomposePar.test 2>&1 || exit 1
            run_to 3 || exit 1
            checks restart,identity,wall-identity-raw
        else
            run_to "$TRANSITS" || exit 1
            checks "$TEST"
        fi
    ) || fail "$case: $TEST"
    [ "$STATUS" -eq 0 ] || break
done
[ "$STATUS" -eq 0 ] && printf '\n<<< Completed: solver tests %s on %s\n' "$TEST" "$CASES"
exit "$STATUS"
