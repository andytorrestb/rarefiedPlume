#PBS -S /bin/bash
#PBS -q shortq
#PBS -l walltime=1:00:00
#PBS -l nodes=1:ppn=4
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N diag-pytest
#
# The repository's unit tests, off the login node:
#
#     cd cases/plate-diagnostics && msub runPytest.sh
#     msub -v CMD="python -m pytest tests/unit/test_plateugf_diagnostics.py -q" runPytest.sh
#
# Runs from the repository root this study belongs to (hpc_env.sh pins PYTHONPATH).
if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-diagnostics\n' >&2
    exit 1
fi
cd "$PBS_O_WORKDIR"
source ./hpc_env.sh || exit 1
set -uo pipefail
cd ../.. || exit 1
CMD=${CMD:-"python -m pytest tests/unit -q -p no:cacheprovider"}
printf '>>> %s (in %s)\n' "$CMD" "$PWD"
eval "$CMD"
