#!/bin/bash
#SBATCH --job-name=a2_P64_N240
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --time=00:10:00
#SBATCH --output=slurm_out/P64_N240_%j.out
#SBATCH --error=slurm_out/P64_N240_%j.err

P=64; PPN=32; PX=4; PY=4; PZ=4
NX=240; NY=240; NZ=240
D=7; T=5; SEED=1000; F=2; ISO=500

for run in 1 2 3 4 5; do
    echo "Run $run"
    mpirun -n $P ./hello $D $PPN $PX $PY $PZ $NX $NY $NZ $T $SEED $F $ISO
done
