# cases/cai2012-unigas/hpc_env.sh -- the cluster environment, shared.
#
# SOURCED by every job script of this family. The settings live in ONE place,
# the kn-extension's hpc_env.sh (Spack, Lmod, OpenMPI, OpenFOAM v2512, the
# repository venv, ParaView): this family runs on the same machine.

hpc_env_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$hpc_env_here/../cai2012-kn-extension/hpc_env.sh" || return 1
unset hpc_env_here

# In-run load rebalancing period in hours (see Allrun --help). msub does not pass
# the submitter's environment to the job, so `REBALANCE_HOURS= msub ...` does
# NOT turn it off. To run a case without rebalancing, either
#     touch <case>/NO_REBALANCE          (Allrun then ignores REBALANCE_HOURS)
# or set REBALANCE_HOURS (empty or 0) inside the job, after this file is sourced.
export REBALANCE_HOURS=${REBALANCE_HOURS-24}
