#PBS -S /bin/bash
#PBS -q shortq
#PBS -l nodes=2:ppn=192,walltime=00:20:00
#PBS -N plate-2node-solver
#
# Does a 2-node, 384-rank launch of the REAL solver work (the hostname probe
# did not test the OpenFOAM environment on the second node)?
#   A. what each node sees (PATH, LD_LIBRARY_PATH, the binary, its libraries)
#   B. mpirun -np 384 uniGasFoam -help, as Allrun launches it
#   C. the same with the OpenFOAM environment forwarded (mca_base_env_list)
#
#     cd cases/plate-unigas && msub runTwoNodeSolverProbe.sh
set -o pipefail
cd "$PBS_O_WORKDIR"
source ./hpc_env.sh > /dev/null 2>&1
BIN=$(command -v uniGasFoam)
echo "binary: $BIN"
echo "=== A: per-node environment"
mpirun -np 2 --map-by ppr:1:node bash -c '
  echo "$(hostname): PATH has OpenFOAM bin: $(echo "$PATH" | tr ":" "\n" | grep -c torresfa-v2512)";
  echo "$(hostname): LD_LIBRARY_PATH entries: $(echo "$LD_LIBRARY_PATH" | tr ":" "\n" | grep -c .)";
  echo "$(hostname): WM_PROJECT_DIR=${WM_PROJECT_DIR:-unset}";
  test -x '"$BIN"' && echo "$(hostname): binary executable" || echo "$(hostname): binary NOT executable";
  echo "$(hostname): missing libs: $(ldd '"$BIN"' 2>&1 | grep -c "not found")"'
echo "=== B: plain launch"
mpirun -np 384 uniGasFoam -help > B.log 2>&1; echo "B exit=$?"; grep -m3 -i "unable\|error\|not found" B.log
LIST="PATH;LD_LIBRARY_PATH;$(env | sed -n 's/^\(WM_[A-Za-z_]*\|FOAM_[A-Za-z_]*\|MPI_[A-Za-z_]*\)=.*/\1/p' | sort -u | paste -sd';')"
echo "forward list: $(echo "$LIST" | tr ';' '\n' | wc -l) variables"
echo "=== C: environment forwarded"
OMPI_MCA_mca_base_env_list="$LIST" mpirun -np 384 uniGasFoam -help > C.log 2>&1; echo "C exit=$?"; grep -m3 -i "unable\|error\|not found" C.log
echo "C ranks printing usage: $(grep -c '^Usage' C.log)"
