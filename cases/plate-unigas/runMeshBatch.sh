#PBS -S /bin/bash
#PBS -q normalq
#PBS -l nodes=1:ppn=192,walltime=24:00:00
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N plate-meshbatch
#
# Mesh several plate-unigas cases in ONE job, in parallel (each Allmesh is a
# serial snappyHexMesh, so a 192-core node holds many at once). Submit from here:
#
#     cd cases/plate-unigas
#     msub -v MESH_CASES=Kn10_zD50:Kn10_zD100:... runMeshBatch.sh
#
# Separate the cases with colons: msub -v splits its argument at commas.
#
# Per case: ./Allmesh > Cases/<case>/log.meshBatch 2>&1. A case that fails is
# listed on stderr as 'FAILED: <case>' and the job exits non-zero at the end;
# the others are unaffected. The sweep submitter (cai2012-unigas/runSweep.sh)
# can track the batch: set each case's sweep/plate/<case>.state to
# 'meshing <this job id> 0 <epoch>'; when the job ends it checks every case's
# constant/polyMesh/owner and 0/decompositionWeight, as for runMesh.sh.
set -o pipefail
if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-unigas\n' >&2; exit 1
fi
cd "$PBS_O_WORKDIR"
[ -n "${MESH_CASES:-}" ] || { printf 'FAILED: MESH_CASES is empty (msub -v MESH_CASES=a:b:...)\n' >&2; exit 1; }
source ./hpc_env.sh
PARALLEL=${MESH_PARALLEL:-16}

mesh_one() {
    local c=$1 t0=$SECONDS
    [ -f "Cases/$c/case.yaml" ] || { printf 'FAILED: %s (no Cases/%s/case.yaml)\n' "$c" "$c" >&2; return 1; }
    if (cd "Cases/$c" && bash ./Allmesh > log.meshBatch 2>&1); then
        printf '%s meshed in %d s\n' "$c" $((SECONDS - t0))
    else
        printf 'FAILED: %s (see Cases/%s/log.meshBatch)\n' "$c" "$c" >&2; return 1
    fi
}
export -f mesh_one

printf '>>> Starting: mesh %s (%d at a time)\n' "$MESH_CASES" "$PARALLEL"
tr ':,' '\n\n' <<< "$MESH_CASES" | xargs -P "$PARALLEL" -I{} bash -c 'mesh_one {}'
status=$?
printf '<<< Completed: mesh batch (xargs exit %d)\n' "$status"
exit "$status"
