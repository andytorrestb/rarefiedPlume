#!/bin/bash
#PBS -q normalq
#PBS -l nodes=1:ppn=48
#PBS -l walltime=02:30:00
#PBS -N ugf-rebaltest
#PBS -S /bin/bash
#
# One-node validation of uniGasFoam's in-run load rebalancing (Task 6).
# Case: cases/plate-unigas/RebalanceTest (throwaway copy of Kn0p01_zD25, 48 ranks
# on a deliberately poor `simple (4 4 3)` split so the re-splits have work to do).
# Allrun runs under timeout 105m, which leaves ~45 min of the 2.5 h walltime for
# the unit suite, so it still runs if Allrun is cut short.

WORKTREE=/scratch/torresfa/OpenFOAM/rarefiedPlume/.claude/worktrees/unigas-rebalancing
CASE=$WORKTREE/cases/plate-unigas/RebalanceTest

cd "$CASE" || exit 1
source /scratch/torresfa/OpenFOAM/rarefiedPlume/cases/plate-unigas/hpc_env.sh || exit 1
export PYTHONPATH=$WORKTREE${PYTHONPATH:+:$PYTHONPATH}
python -c 'import plumetools;print(plumetools.__file__)'

echo PROBE=original
echo "START_EPOCH=$(date +%s)"

REBALANCE_HOURS=0.1 timeout 105m bash ./Allrun > output.log 2> error.log || echo "Allrun exit $?"

echo "ALLRUN_END_EPOCH=$(date +%s)"
cd "$WORKTREE" || exit 1
python -m pytest -q tests/unit -m "not needs_openfoam" > "$CASE/pytest-unit.log" 2>&1
echo "pytest exit $?"
echo DONE
