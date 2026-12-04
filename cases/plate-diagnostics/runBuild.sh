#PBS -S /bin/bash
#PBS -q shortq
#PBS -l walltime=2:00:00
#PBS -l nodes=1:ppn=32
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N diag-build
#
# Build the DIAGNOSTICS uniGasFoam (branch feat/plate-diagnostics, worktree
# $UNIGAS_DIAG_DIR) into the separate user install of hpc_env.sh
# (/home2/torresfa/OpenFOAM/torresfa-v2512-diag). The production install is never
# written: running production jobs keep their libraries (NFS, SIGBUS).
#
#     cd cases/plate-diagnostics && msub runBuild.sh
#
#   1. refuse unless $FOAM_USER_LIBBIN is the diagnostics install, and unless the
#      worktree is clean (the recorded commit must be what was built)
#   2. ./Allwmake with this job's cores
#   3. write $FOAM_USER_APPBIN/uniGasFoam.commit and set meta.unigas_commit in
#      baseCase/case.yaml (commit that change), so check-build stays meaningful
set -eo pipefail
trap 'status=$?; printf "FAILED: exit=%d line=%d command=%s\n" "$status" "$LINENO" "$BASH_COMMAND" >&2; exit "$status"' ERR

if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-diagnostics\n' >&2
    exit 1
fi
cd "$PBS_O_WORKDIR"
[ -f study.yaml ] && [ -f hpc_env.sh ] || { printf 'FAILED: %s is not cases/plate-diagnostics\n' "$PWD" >&2; exit 1; }
STUDY=$PWD
source ./hpc_env.sh

case "$FOAM_USER_LIBBIN:$FOAM_USER_APPBIN:$WM_PROJECT_USER_DIR" in
    *torresfa-v2512-diag*torresfa-v2512-diag*torresfa-v2512-diag*) ;;
    *) printf 'FAILED: not the diagnostics install (%s); refusing to build\n' "$FOAM_USER_LIBBIN" >&2; exit 1 ;;
esac

UNIGAS_DIR=${UNIGAS_DIR:-$UNIGAS_DIAG_DIR}
[ -d "$UNIGAS_DIR" ] || { printf 'FAILED: no uniGasFoam worktree at %s\n' "$UNIGAS_DIR" >&2; exit 1; }
cd "$UNIGAS_DIR"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    printf 'FAILED: %s has uncommitted changes; commit before building\n' "$UNIGAS_DIR" >&2
    exit 1
fi
BUILT=$(git rev-parse HEAD)

printf '>>> Starting: build %s (./Allwmake %s) into %s\n' "$BUILT" "${PBS_NP:-8}" "$WM_PROJECT_USER_DIR"
./Allwmake "${PBS_NP:-8}" > "$STUDY/log.Allwmake" 2>&1 || { tail -40 "$STUDY/log.Allwmake" >&2; exit 1; }
[ -x "$FOAM_USER_APPBIN/uniGasFoam" ] || { printf 'FAILED: no %s/uniGasFoam after the build\n' "$FOAM_USER_APPBIN" >&2; exit 1; }
[ "$(command -v uniGasFoam)" = "$FOAM_USER_APPBIN/uniGasFoam" ] \
    || { printf 'FAILED: uniGasFoam on PATH is %s\n' "$(command -v uniGasFoam)" >&2; exit 1; }
printf '%s\n' "$BUILT" > "$FOAM_USER_APPBIN/uniGasFoam.commit"
sed -i "s/^\(  unigas_commit: \)[^ #]*/\1$BUILT/" "$STUDY/baseCase/case.yaml"
grep -q "unigas_commit: $BUILT" "$STUDY/baseCase/case.yaml"
printf '<<< Completed: build; %s/uniGasFoam.commit = %s (baseCase/case.yaml updated)\n' "$FOAM_USER_APPBIN" "$BUILT"
