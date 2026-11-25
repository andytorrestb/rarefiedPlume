#PBS -S /bin/bash
#PBS -q shortq
#PBS -l nodes=2:ppn=192,walltime=00:10:00
#PBS -N plate-2node-probe
#
# Does `mpirun -np 384` (as Allrun launches uniGasFoam) spread over both nodes
# of a 2-node job? Expect two hostnames, 192 ranks each.
#
#     cd cases/plate-unigas && msub runTwoNodeProbe.sh
set -eo pipefail
cd "$PBS_O_WORKDIR"
source ./hpc_env.sh
echo "PBS_NODEFILE: $(sort "$PBS_NODEFILE" | uniq -c | tr '\n' ' ')"
mpirun -np 384 hostname | sort | uniq -c
