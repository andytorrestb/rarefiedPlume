#PBS -S /bin/bash
#PBS -q normalq
#PBS -l walltime=24:00:00
#PBS -l nodes=1:ppn=192
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N diag-pilot
#
# One pilot job: mesh (if needed) and run each case of CASES in turn, on one node,
# with the diagnostics build. Submitted by runPilot.sh:
#
#     msub -N dp-Kn100 -v CASES="Kn100_zD25 Kn100_free" runPilotCase.sh
#
# Per case: Allmesh (skipped when constant/polyMesh exists), Allrun (resumes after
# a walltime stop: resubmit the same job), the wall clock, then the solver-output
# checks history+blocks+wall-identity-raw, and identity, wallhits-field and
# first-hits on a plate case.
if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-diagnostics\n' >&2
    exit 1
fi
cd "$PBS_O_WORKDIR"
source ./hpc_env.sh || exit 1      # before set -u: Lmod and OpenFOAM read unset variables
set -uo pipefail
CASES=${CASES:?CASES is required, e.g. CASES=\"Kn100_zD25 Kn100_free\"}
STATUS=0
fail() { printf 'FAILED: %s\n' "$*" >&2; STATUS=1; }

for case in $CASES; do
    dir=Cases/$case
    printf '\n### %s\n' "$case"
    [ -d "$dir" ] || { fail "no $dir: run python generate_cases.py"; continue; }
    (
        cd "$dir" || exit 1
        python -m plumetools.plateugf check-build . || exit 1
        if [ ! -d constant/polyMesh ]; then
            START=$(date +%s)
            bash ./Allmesh > log.Allmesh.pilot 2>&1 || { tail -30 log.Allmesh.pilot >&2; exit 1; }
            printf '    mesh wall clock: %d s\n' $(( $(date +%s) - START ))
        fi
        START=$(date +%s)
        bash ./Allrun >> output.log 2>> error.log || { tail -20 error.log >&2; exit 1; }
        printf '    run wall clock: %d s\n' $(( $(date +%s) - START ))
        python -m plumetools.plateugf finished . || { echo "    $case NOT finished: resubmit" >&2; exit 1; }
        checks=history+blocks+wall-identity-raw
        [ "${case%_free}" = "$case" ] && checks=$checks+identity+wallhits-field+first-hits
        for t in ${checks//+/ }; do
            python -m plumetools.plateugf diag-check . --test "$t" || exit 1
        done
    ) || fail "$case"
done
[ "$STATUS" -eq 0 ] && printf '\n<<< Completed: pilot %s\n' "$CASES"
exit "$STATUS"
