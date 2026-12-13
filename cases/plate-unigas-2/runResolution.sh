#PBS -S /bin/bash
#PBS -q shortq
#PBS -l walltime=2:00:00
#PBS -l nodes=1:ppn=4
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N resolution
#
# The mesh/time-step resolution report of every case (read-only on the runs):
#
#     cd cases/plate-unigas-2 && msub runResolution.sh
#     msub -v CASES="Kn0p01_zD25 Kn0p01_free" runResolution.sh
#
# Writes Cases/<case>/results/resolution.yaml + resolution-*.png, then
# results/resolution/ (resolution_family.csv and heatmaps). Four cases at a
# time; a failing case is logged and the rest go on; exits 1 if any failed.
# Plan: docs/superpowers/plans/2026-12-13-plate-resolution-check.md
if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-unigas-2\n' >&2
    exit 1
fi
cd "$PBS_O_WORKDIR"
source ./hpc_env.sh || exit 1
set -uo pipefail
study=$PWD
if [ -z "${CASES:-}" ]; then
    CASES=$(cd Cases && ls -d */ | tr -d /)
fi
printf '>>> resolution check: %s\n' "$(echo $CASES | wc -w) cases"
cd ../.. || exit 1
status=0
printf '%s\n' $CASES | xargs -P 4 -I{} sh -c \
    'python -m plumetools.plateugf resolution check "$0/Cases/{}" > "$0/Cases/{}/log.resolution" 2>&1 \
     && echo "ok     {}" || { echo "FAILED {} (see Cases/{}/log.resolution)"; exit 1; }' "$study" \
    || status=1
python -m plumetools.plateugf resolution family "$study/Cases" --output "$study/results/resolution" \
    || status=1
exit $status
