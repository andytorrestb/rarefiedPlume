#PBS -S /bin/bash
#PBS -q normalq
#PBS -l walltime=4:00:00
#PBS -l nodes=1:ppn=4
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N diag-compare
#
# The matched Cai / free-twin / plate comparison of each Kn_e pair:
#
#     cd cases/plate-diagnostics && msub runCompare.sh
#     msub -v PAIRS="Kn100" runCompare.sh
#     msub -W depend=afterok:<plate>:<free> runCompare.sh     # after the runs
#
# Per pair: python -m plumetools.plateugf diagnostics compare Cases/<Kn>_free
# Cases/<Kn>_zD25, writing results/diagnostics/<Kn>/summary.json, the CSVs and
# the three figures; prints the summary path and its flags. Exit 2 = a case has
# no postProcessing/plateDiagnostics (sampling was not enabled).
if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-diagnostics\n' >&2
    exit 1
fi
cd "$PBS_O_WORKDIR"
source ./hpc_env.sh || exit 1      # before set -u: Lmod and OpenFOAM read unset variables
set -uo pipefail
PAIRS=${PAIRS:-"Kn100 Kn0p01"}
ROOT=${ROOT:-Cases}
STATUS=0
cell_geometry() {   # cell_geometry <case>: C and V at the latest time (the sphere fields need them)
    local t
    t=$(cd "$1" && foamListTimes -latestTime 2>/dev/null | tail -1)
    [ -n "$t" ] || return 0
    if [ ! -f "$1/$t/C" ] || [ ! -f "$1/$t/V" ]; then
        printf '    writing cell centres and volumes at t = %s in %s\n' "$t" "$1"
        (cd "$1" && postProcess -func writeCellCentres -time "$t" > log.writeCellCentres.diag 2>&1 \
                 && postProcess -func writeCellVolumes -time "$t" > log.writeCellVolumes.diag 2>&1) \
            || printf '    (could not write C/V in %s: sphere fields skipped)\n' "$1"
    fi
}
for kn in $PAIRS; do
    printf '\n### %s\n' "$kn"
    cell_geometry "$ROOT/${kn}_free"
    cell_geometry "$ROOT/${kn}_zD25"
    python -m plumetools.plateugf diagnostics compare "$ROOT/${kn}_free" "$ROOT/${kn}_zD25" \
        || { rc=$?; printf 'FAILED: %s (exit %d)\n' "$kn" "$rc" >&2; STATUS=$rc; }
done
# every compared Kn side by side (results/diagnostics/family/), not only this run's PAIRS
printf '\n### family\n'
python -m plumetools.plateugf diagnostics family results/diagnostics \
    || { printf 'FAILED: diagnostics family\n' >&2; STATUS=1; }
[ "$STATUS" -eq 0 ] && printf '\n<<< Completed: diagnostics compare %s\n' "$PAIRS"
exit "$STATUS"
