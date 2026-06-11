#!/bin/bash
#SBATCH --job-name=a2_P48_N120
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --time=00:10:00
#SBATCH --output=slurm_out/P48_N120_%j.out
#SBATCH --error=slurm_out/P48_N120_%j.err

P=48; PPN=48; PX=6; PY=4; PZ=2
NX=120; NY=120; NZ=120
D=7; T=5; SEED=1000; F=2; ISO=500

for run in 1 2 3 4 5; do
    echo "Run $run"
    mpirun -n $P ./hello $D $PPN $PX $PY $PZ $NX $NY $NZ $T $SEED $F $ISO
done
