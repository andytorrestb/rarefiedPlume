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
for kn in $PAIRS; do
    printf '\n### %s\n' "$kn"
    python -m plumetools.plateugf diagnostics compare "$ROOT/${kn}_free" "$ROOT/${kn}_zD25" \
        || { rc=$?; printf 'FAILED: %s (exit %d)\n' "$kn" "$rc" >&2; STATUS=$rc; }
done
[ "$STATUS" -eq 0 ] && printf '\n<<< Completed: diagnostics compare %s\n' "$PAIRS"
exit "$STATUS"
