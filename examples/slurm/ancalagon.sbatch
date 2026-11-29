#!/bin/bash
#SBATCH --job-name=arda-ancalagon
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the Arda source directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
arda="${ARDA_BIN:-$PWD/arda}"
shared="${ARDA_SHARED_WORK:-$PWD}"
mpi_type="${SLURM_MPI_TYPE:-pmix}"

for mode in strong weak; do
    for ranks in 1 2 4; do
        nodes="$SLURM_JOB_NUM_NODES"
        if (( ranks < nodes )); then
            nodes="$ranks"
        fi
        python3 benchmarks/ancalagon.py cluster --arda "$arda" --mpiexec srun \
            --mpi-flags="--nodes=$nodes --mpi=$mpi_type --cpu-bind=cores --distribution=cyclic" \
            --work-dir "$shared" --scaling "$mode" --ranks "$ranks" --min-nodes "$nodes" --grid 256
    done
done
