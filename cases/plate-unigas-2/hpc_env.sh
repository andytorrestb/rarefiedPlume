# cases/plate-diagnostics/hpc_env.sh -- the plate study's cluster environment, with
# the DIAGNOSTICS uniGasFoam build first.
#
# SOURCED by every job script of this study. Everything (Spack, OpenMPI, OpenFOAM
# v2512, the venv, multi-node settings, REBALANCE_HOURS) comes from
# ../plate-unigas/hpc_env.sh; this file then swaps the user install:
#
#     production  /home2/torresfa/OpenFOAM/torresfa-v2512        (never written here)
#     diagnostics /home2/torresfa/OpenFOAM/torresfa-v2512-diag   (runBuild.sh)
#
# so uniGasFoam, libUniGas and uniGasFoam.commit all come from the diagnostics
# build, and a build in this study can never replace a library a production job
# has open (NFS: SIGBUS). Spec: docs/superpowers/specs/2026-12-04-plate-diagnostics-design.md §4.4.

diag_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$diag_here/../plate-unigas/hpc_env.sh" || return 1
# The venv is an editable install of the MAIN checkout; import plumetools from the
# repository this study lives in (a worktree during development) instead.
export PYTHONPATH="$(cd "$diag_here/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
unset diag_here

DIAG_USER_DIR=/home2/torresfa/OpenFOAM/torresfa-v2512-diag
diag_old_bin=${FOAM_USER_APPBIN:-}
diag_old_lib=${FOAM_USER_LIBBIN:-}
export WM_PROJECT_USER_DIR=$DIAG_USER_DIR
export FOAM_USER_APPBIN=$WM_PROJECT_USER_DIR/platforms/$WM_OPTIONS/bin
export FOAM_USER_LIBBIN=$WM_PROJECT_USER_DIR/platforms/$WM_OPTIONS/lib

# Drop the production user dirs from the search paths, put the diagnostics ones first.
diag_strip() {    # diag_strip <path-list> <entry>
    printf '%s' "$1" | tr ':' '\n' | grep -vxF -- "$2" | paste -sd:
}
[ -n "$diag_old_bin" ] && PATH=$(diag_strip "$PATH" "$diag_old_bin")
[ -n "$diag_old_lib" ] && LD_LIBRARY_PATH=$(diag_strip "${LD_LIBRARY_PATH:-}" "$diag_old_lib")
export PATH="$FOAM_USER_APPBIN:$PATH"
export LD_LIBRARY_PATH="$FOAM_USER_LIBBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset diag_old_bin diag_old_lib
unset -f diag_strip

# The plate study's hpc_env.sh built this list before the swap; the names are the
# same, and the values are read at launch, so it stays valid. Rebuilt anyway in
# case a WM_/FOAM_ variable was added above.
OMPI_MCA_mca_base_env_list="PATH;LD_LIBRARY_PATH;$(env | sed -n 's/^\(WM_[A-Za-z0-9_]*\|FOAM_[A-Za-z0-9_]*\|MPI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u | paste -sd';')"
export OMPI_MCA_mca_base_env_list

# The worktree of the uniGasFoam branch this study builds (runBuild.sh).
export UNIGAS_DIAG_DIR=/scratch/torresfa/OpenFOAM/uniGasFoam-diag
