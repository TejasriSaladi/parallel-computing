# Parallel Computing

MPI-based parallel computing assignments exploring point-to-point communication and 3D domain decomposition with stencil computation.

---

## Assignment 1: MPI Point-to-Point Data Exchange

### Overview

Implements iterative data exchange between MPI processes separated by fixed communication distances `D1` and `D2`. A sender process transmits `M` double values to two receiver processes located `D1` and `D2` ranks away, each receiver applies a computation, and returns the results. This repeats for `T` iterations.

### Communication Model

- Blocking `MPI_Send` / `MPI_Recv` for all communications
- Separate message tags distinguish `D1` and `D2` transfers
- A process is a valid sender only if `rank + D1 < P`
- Receiver at distance `D1` squares each received element
- Receiver at distance `D2` applies `log()` to each element
- After `T` iterations, rank 0 collects and prints the final maximum values and elapsed time

### Building

```bash
mpicc -O2 -o src src.c -lm
```

### Running

```bash
mpirun -n <P> ./src <M> <D1> <D2> <T> <seed>
```

| Argument | Description |
|----------|-------------|
| `M`      | Number of double values exchanged per message |
| `D1`     | First communication distance |
| `D2`     | Second communication distance (`D2 > D1`) |
| `T`      | Number of iterations |
| `seed`   | Random seed for data initialization |

**Example:**
```bash
mpirun -n 8 ./src 262144 2 4 10 1000
```

### SLURM Job Scripts

The `files/` directory contains SLURM scripts for P = 8, 16, and 32 processes on a cluster using the Intel MPI module:

```
files/runP8.slurm
files/runP16.slurm
files/runP32.slurm
```

### Performance Results

Benchmarks run with `D1=2`, `D2=4`, `T=10`, 5 runs each:

| Processes | M = 262,144 | M = 1,048,576 |
|-----------|-------------|---------------|
| 8         | ~0.51 s     | ~2.03 s       |
| 16        | ~1.02 s     | ~4.03 s       |
| 32        | ~1.61 s     | ~6.34 s       |

Performance analysis plots are in `box_plot.pdf` and `report.pdf`.

---

## Assignment 2: 3D Domain Decomposition with Stencil Computation

### Overview

Implements a 3D structured-grid stencil over `F` scalar fields, distributed across a `px × py × pz` process grid. Each timestep consists of three phases:

1. **Halo Exchange** : Pack interior layers, exchange with neighbours via non-blocking `MPI_Isend` / `MPI_Irecv`, then unpack into halo regions. All `F` fields are batched into a single message per face, reducing MPI calls from `12×F` to `12` per timestep. A single `MPI_Waitall` lets all 6 face exchanges proceed concurrently.

2. **Stencil Update** : For each interior point, average the point and its axis-aligned neighbours at distances `1..d`. Boundary points use fewer neighbours (`m` is smaller). Results are written to a separate buffer to avoid read-write conflicts, then pointer-swapped.

3. **Isovalue Count** : Count axis-aligned unit-step edges where the isovalue lies strictly between the two endpoint values. Each process checks only `+X`, `+Y`, `+Z` edges from each point (counting every interior edge exactly once). Local counts are reduced to rank 0 via `MPI_Reduce`.

### Building

```bash
mpicc -O2 -o src src.c
```

### Running

```bash
mpirun -n <P> ./src <d> <ppn> <px> <py> <pz> <nx> <ny> <nz> <T> <seed> <F> <isovalue>
```

| Argument   | Description |
|------------|-------------|
| `d`        | Stencil depth (halo width) |
| `ppn`      | Processes per node (for SLURM scripts) |
| `px py pz` | Process grid dimensions (`px*py*pz` must equal total MPI ranks) |
| `nx ny nz` | Local subdomain size per process |
| `T`        | Number of timesteps |
| `seed`     | Random seed |
| `F`        | Number of scalar fields |
| `isovalue` | Isovalue threshold for edge counting |

**Example:**
```bash
mpirun -n 32 ./src 1 32 4 4 2 120 120 120 10 42 3 0.5
```

### SLURM Job Scripts

The `files/` directory contains scripts for 4 process counts × 2 domain sizes = 8 configurations:

```
files/job_P32_N120.sh   files/job_P32_N240.sh
files/job_P48_N120.sh   files/job_P48_N240.sh
files/job_P64_N120.sh   files/job_P64_N240.sh
files/job_P96_N120.sh   files/job_P96_N240.sh
```

### Performance Results

Each configuration run 5 times; timings are averages:

| Processes | N = 120³  | N = 240³  |
|-----------|-----------|-----------|
| 32        | ~0.569 s  | ~4.839 s  |
| 48        | ~0.655 s  | ~5.633 s  |
| 64        | ~1.373 s  | ~11.259 s |
| 96        | ~1.381 s  | ~11.309 s |

Scaling analysis plots are available in `plot.png`, `plot_avg.png`, and `report.pdf`.

---

## Repository Structure

```
parallel computing/
├── Assignment 1/
│   ├── src.c               # MPI point-to-point data exchange
│   ├── plot.py             # Timing analysis and box plot generation
│   ├── timing_data.txt     # Raw benchmark results
│   ├── box_plot.pdf        # Performance box plot
│   ├── report.pdf          # Written report
│   └── files/
│       ├── runP8.slurm     # SLURM script for 8 processes
│       ├── runP16.slurm    # SLURM script for 16 processes
│       ├── runP32.slurm    # SLURM script for 32 processes
│       ├── P8_*.out        # Output logs for P=8
│       ├── P16_*.out       # Output logs for P=16
│       └── P32_*.out       # Output logs for P=32
└── Assignment 2/
    ├── src.c               # 3D domain decomposition stencil
    ├── plot.py             # Timing analysis plots
    ├── timing_data.txt     # Raw benchmark results
    ├── plot.png            # Performance box plot
    ├── plot_avg.png        # Averaged performance plot
    ├── report.pdf          # Written report
    └── files/
        ├── job_P{32,48,64,96}_N{120,240}.sh   # SLURM job scripts
        └── P{32,48,64,96}_N{120,240}.out       # Output logs
```

## Requirements

- MPI implementation (Intel MPI or OpenMPI)
- C compiler with MPI support (`mpicc`)
- Python 3 with `matplotlib`, `pandas`, `numpy` (for plotting scripts)
- SLURM workload manager (for HPC cluster execution)
