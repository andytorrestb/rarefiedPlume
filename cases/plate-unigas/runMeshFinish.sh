#PBS -S /bin/bash
#PBS -q normalq
#PBS -l nodes=1:ppn=192,walltime=12:00:00
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N plate-meshfinish
#
# Finish cases whose snappyHexMesh mesh is built but whose Allmesh stopped at
# the verification (e.g. the old 5 % plate-position tolerance): re-run only
# Allmesh's last two steps -- verify (with this family's tolerance, hpc_env.sh)
# and the decomposition weights. Never re-meshes. Submit from here:
#
#     cd cases/plate-unigas
#     msub -v MESH_CASES=Kn0p0001_zD25:Kn0p0001_zD50 runMeshFinish.sh
#
# Colon-separated: msub -v splits its argument at commas. The sweep submitter
# tracks it like runMesh.sh: set sweep/plate/<case>.state to
# 'meshing <this job id> 0 <epoch>'.
set -o pipefail
if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-unigas\n' >&2; exit 1
fi
cd "$PBS_O_WORKDIR"
[ -n "${MESH_CASES:-}" ] || { printf 'FAILED: MESH_CASES is empty (msub -v MESH_CASES=a:b)\n' >&2; exit 1; }
source ./hpc_env.sh
PYTHON=${PYTHON:-python}
status=0
for c in $(tr ':,' '  ' <<< "$MESH_CASES"); do
    dir=Cases/$c
    printf '>>> Starting: finish the mesh of %s (tolerance %s of a plate cell)\n' "$c" "${NOZZLEPLUME_POSITION_TOLERANCE:-default}"
    if [ ! -f "$dir/constant/polyMesh/owner" ]; then
        printf 'FAILED: %s has no mesh to finish (constant/polyMesh/owner)\n' "$c" >&2; status=1; continue
    fi
    if ! (cd "$dir" && $PYTHON -m plumetools.nozzleplume verify . \
            && mkdir -p 0 \
            && postProcess -func writeCellCentres -time 0 > log.writeCellCentres 2>&1 \
            && postProcess -func writeCellVolumes -time 0 > log.writeCellVolumes 2>&1 \
            && $PYTHON -m plumetools.plateugf weights . --time 0 \
            && rm -f 0/C 0/Cx 0/Cy 0/Cz 0/V); then
        printf 'FAILED: %s (verify or weights; see above)\n' "$c" >&2; status=1; continue
    fi
    printf '<<< Completed: %s meshed (verified, weights written)\n' "$c"
done
exit "$status"
