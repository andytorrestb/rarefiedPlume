#!/bin/bash
#PBS -q longq
#PBS -l walltime=120:00:00
#PBS -l nodes=2:ppn=192
#PBS -N pr-Kn0p001_zD25
#PBS -S /bin/bash
#
# One-off (2026-11-27): put Kn0p001_zD25 back on its original predicted-weight
# split. The measured-particle re-split left it ~6x slower (cells piled on a few
# ranks). NO_REBALANCE in this directory keeps Allrun from re-splitting again.
#   1. reconstruct the newest complete processor time into the case directory
#   2. check the reconstructed cloud holds every particle
#   3. delete the per-rank averaging state (zero in the startup leg; it cannot
#      be re-split) and the processor directories
#   4. run Allrun as runCase.sh would: it re-decomposes the time on
#      0/decompositionWeight (the predicted weights) and continues the run.
set -eo pipefail
trap 'status=$?; printf "FAILED: exit=%d line=%d command=%s\n" "$status" "$LINENO" "$BASH_COMMAND" >&2; exit "$status"' ERR
cd "$PBS_O_WORKDIR"
[ -f NO_REBALANCE ] || { echo "FAILED: NO_REBALANCE missing" >&2; exit 1; }
source ../../hpc_env.sh

eval "$(python -m plumetools.plateugf resume-plan . --np 384)"
[ "${REFUSAL:-1}" = 0 ] && [ -n "$PROC_TIME" ] || { echo "FAILED: no clean processor time (REFUSAL=$REFUSAL)" >&2; exit 1; }
T=$PROC_TIME
printf '>>> revert: newest complete processor time t = %s\n' "$T"

TOTAL=$(python -m plumetools.cai2012ugf.rebalance total . --time "$T" | tail -1 | tr -dc '0-9')
printf '    processor particle total: %s\n' "$TOTAL"
[ -n "$TOTAL" ] && [ "$TOTAL" -gt 0 ]

"$FOAM_APPBIN/reconstructPar" -time "$T" > log.reconstructPar.revert 2>&1
CASE_TOTAL=$(python -c "from plumetools.cai2012ugf.rebalance import cell_counts; print(int(cell_counts('.', '$T').sum()))")
printf '    reconstructed particle total: %s\n' "$CASE_TOTAL"
[ "$CASE_TOTAL" = "$TOTAL" ] || { echo "FAILED: reconstructed $CASE_TOTAL != processors $TOTAL; processor dirs left in place" >&2; exit 1; }

python -m plumetools.cai2012ugf.rebalance clear . --time "$T"
rm -rf processor*
printf '<<< revert done; running Allrun on the predicted weights\n'

bash ./Allrun >> output.log 2>> error.log
printf '<<< Completed: Allrun\n'
