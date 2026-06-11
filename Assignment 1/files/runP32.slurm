#!/bin/bash
#SBATCH --job-name=mpi_P8
#SBATCH -N 2                      # 8 processes / 4 per node
#SBATCH --ntasks-per-node=16
#SBATCH --partition=cpu
#SBATCH --time=00:10:00
#SBATCH --output=P32_%j.out
#SBATCH --error=P32_%j.err


module load compiler/oneapi-2024/mpi
export I_MPI_PMI_LIBRARY=/usr/lib64/libpmi2.so

EXEC=./src
P=32
D1=2
D2=4
T=10
SEED=1000

for M in 262144 1048576
do
  for RUN in {1..5}
  do
    echo "Running P=$P M=$M Run=$RUN"
    OUTPUT=$(srun --mpi=pmi2 -n $P $EXEC $M $D1 $D2 $T $SEED)
    echo "$OUTPUT"
    TIME=$(echo $OUTPUT | awk '{print $3}')
    echo "$P $M $RUN $TIME">> timing_data.txt
   
  done
done


