# cases/plate-unigas/hpc_env.sh -- the cluster environment, shared (a copy of cai2012-unigas's).
#
# SOURCED by every job script of this family. The settings live in ONE place,
# the kn-extension's hpc_env.sh (Spack, Lmod, OpenMPI, OpenFOAM v2512, the
# repository venv, ParaView): this family runs on the same machine.

hpc_env_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$hpc_env_here/../cai2012-kn-extension/hpc_env.sh" || return 1
unset hpc_env_here

# Multi-node runs (Kn0p001/Kn0p0001, 2 x 192 ranks): this OpenMPI 5.0.2 is built
# without Torque/tm, so prterun starts the second node's daemon over ssh, and ssh
# refused the compute nodes' unknown host keys ("Host key verification failed",
# probe job 84130). Accept a compute node's key the first time it is seen
# (user-approved 2026-11-25); keys that later change are still refused.
export PRTE_MCA_plm_ssh_args="-o StrictHostKeyChecking=accept-new"

# Mesh verification: snapped plate faces land up to ~7.5 mm off on the 0.08 m
# plate cells when the plume cells around the plate are much finer (Kn0p0001,
# job 84343: upstream face at 4.99249 m for 5 m). Allow 15 % of a plate cell
# (12 mm, 0.24 % of the 5 m stand-off) instead of nozzleplume's 5 %.
# User-approved 2026-11-26.
export NOZZLEPLUME_POSITION_TOLERANCE=0.15
