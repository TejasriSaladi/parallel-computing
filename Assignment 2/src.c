/*
  Assignment 2
  
  We split the 3D domain across px*py*pz processes. Each process owns
  a local nx*ny*nz subdomain for F fields. We store the data with a halo
  of 'depth' layers on each face so that stencil neighbours from adjacent
  processes are accessible locally after the halo exchange.
 
  Each timestep has three phases:
    1. Halo exchange: we pack the innermost 'depth' interior layers of
       each face into a send buffer, send them to the neighbour, receive
       the neighbour's layers into our halo region, and unpack.
       We combine all F fields into one message per face to reduce the
       total number of MPI messages from 12*F to 12 per timestep.
       Non-blocking Isend/Irecv with a single Waitall lets all 6 face
       exchanges proceed concurrently.
 
    2. Stencil: for each interior point we sum its value and the values
       of its axis-aligned neighbours at distances 1..depth, then divide
       by the count of valid neighbours (m). Points on the global domain
       boundary have fewer valid neighbours so m is smaller there.
       Result goes into a separate newdata buffer to avoid read-write
      conflicts, then we pointer-swap data and newdata.
 
    3. Isovalue count: we count axis-aligned unit-step edges where the
       isovalue lies strictly between the two endpoint values (one below,
       one above). We check only +X, +Y, +Z edges from each point, which
       counts every interior edge exactly once. Boundary edges that cross
       into a neighbour's halo are also checked (the halo holds fresh data
       from the exchange), so each such edge is counted once by the process
       whose +X/+Y/+Z direction points across the boundary.
       Local counts are reduced to rank 0 with MPI_Reduce.
 
    Input:  d ppn px py pz nx ny nz T seed F isovalue
    Output (rank 0): T lines each with F counts, then elapsed time.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

/* Returns the MPI rank of process at grid coordinates (ix, iy, iz).
   Returns MPI_PROC_NULL if the coordinates are outside the process grid, which lets us use it directly in Isend/Irecv as a no-op destination. */
static int coords_to_rank(int ix, int iy, int iz, int px, int py, int pz) {
    if (ix < 0 || ix >= px) return MPI_PROC_NULL;
    if (iy < 0 || iy >= py) return MPI_PROC_NULL;
    if (iz < 0 || iz >= pz) return MPI_PROC_NULL;
    return ix * py * pz + iy * pz + iz;
}

#define IDX(i, j, k, ey, ez) ((i) * (ey) * (ez) + (j) * (ez) + (k))

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int myrank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc != 13) {
        if (myrank == 0)
            fprintf(stderr, "Usage: %s d ppn px py pz nx ny nz T seed F isovalue\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    int d = atoi(argv[1]);
    int ppn = atoi(argv[2]);
    int px = atoi(argv[3]);
    int py = atoi(argv[4]);
    int pz = atoi(argv[5]);
    int nx = atoi(argv[6]);
    int ny = atoi(argv[7]);
    int nz = atoi(argv[8]);
    int T = atoi(argv[9]);
    int seed = atoi(argv[10]);
    int F = atoi(argv[11]);
    double isovalue = atof(argv[12]);
    (void)ppn;

    if (nprocs != px * py * pz) {
        if (myrank == 0)
            fprintf(stderr, "Error: nprocs (%d) != px*py*pz (%d)\n", nprocs, px*py*pz);
        MPI_Finalize();
        return 1;
    }

    /* depth = number of halo layers needed on each face for a d-point stencil */
    int depth = (d - 1) / 6;
    assert((d - 1) % 6 == 0);

    /* Map this rank to its (ix, iy, iz) position */
    int ix = myrank / (py * pz);
    int iy = (myrank % (py * pz)) / pz;
    int iz = myrank % pz;

    /* Six face neighbours */
    int nbr_xm = coords_to_rank(ix-1, iy, iz, px, py, pz);
    int nbr_xp = coords_to_rank(ix+1, iy, iz, px, py, pz);
    int nbr_ym = coords_to_rank(ix, iy-1, iz, px, py, pz);
    int nbr_yp = coords_to_rank(ix, iy+1, iz, px, py, pz);
    int nbr_zm = coords_to_rank(ix, iy, iz-1, px, py, pz);
    int nbr_zp = coords_to_rank(ix, iy, iz+1, px, py, pz);

    /* Extended array dimensions including halo on all six faces. */
    int enx = nx + 2*depth;
    int eny = ny + 2*depth;
    int enz = nz + 2*depth;
   size_t extSize = (size_t)enx * eny * enz;
   size_t arrSize = (size_t)nx * ny * nz;  
   //
   
    /* data = current timestep, newdata = next timestep */
    double **data = (double **)malloc(F * sizeof(double *));
    double **newdata = (double **)malloc(F * sizeof(double *));
    if (!data || !newdata) {
    fprintf(stderr, "Rank %d: malloc failed for pointer arrays\n", myrank);
        MPI_Finalize();
        return 1;
    }
    for (int f = 0; f < F; f++) {
        data[f] = (double *)calloc(extSize, sizeof(double));
        newdata[f] = (double *)calloc(extSize, sizeof(double));
        if (!data[f] || !newdata[f]) {
           fprintf(stderr, "Rank %d: calloc failed for field %d\n", myrank, f);
            MPI_Finalize();
         return 1;
        }
    }

     
    /* Initialise interior cells exactly as specified in the assignment.
       The flat index j maps back to local (li, lj, lk) which are then
       offset by depth to land in the interior of the extended array. */
    srand(seed);
    for (int f = 0; f < F; f++) {
        for (size_t j = 0; j < arrSize; j++) {
            double val = (double)rand() * (myrank + 1) / (110426.0 + f + j);
            size_t li = j / (ny * nz);
            size_t lj = (j % (ny * nz)) / nz;
            size_t lk = j % nz;
            data[f][IDX(li+depth, lj+depth, lk+depth, eny, enz)] = val;
        }
    }

 
    /* Face buffer sizes: each face holds depth layers worth of data for one field.
       We allocate F times this so all fields fit in one message per face. */
    size_t fXsz = (size_t)depth * ny * nz;
    size_t fYsz = (size_t)nx * depth * nz;
    size_t fZsz = (size_t)nx * ny * depth;

  
    /* Send and receive buffers for all 6 faces, all F fields combined */
    double *sbuf_xm_all = (double *)malloc(F * fXsz * sizeof(double));
    double *sbuf_xp_all = (double *)malloc(F * fXsz * sizeof(double));
    double *rbuf_xm_all  = (double *)malloc(F * fXsz * sizeof(double));
    double *rbuf_xp_all = (double *)malloc(F * fXsz * sizeof(double));
    double *sbuf_ym_all = (double *)malloc(F * fYsz * sizeof(double));
    double *sbuf_yp_all = (double *)malloc(F * fYsz * sizeof(double));
    double *rbuf_ym_all  = (double *)malloc(F * fYsz * sizeof(double));
    double *rbuf_yp_all = (double *)malloc(F * fYsz * sizeof(double));
    double *sbuf_zm_all = (double *)malloc(F * fZsz * sizeof(double));
    double *sbuf_zp_all = (double *)malloc(F * fZsz * sizeof(double));
    double *rbuf_zm_all = (double *)malloc(F * fZsz * sizeof(double));
    double *rbuf_zp_all =  (double *)malloc(F * fZsz * sizeof(double));

    if (!sbuf_xm_all || !sbuf_xp_all || !rbuf_xm_all || !rbuf_xp_all ||
        !sbuf_ym_all || !sbuf_yp_all || !rbuf_ym_all || !rbuf_yp_all ||
        !sbuf_zm_all || !sbuf_zp_all || !rbuf_zm_all || !rbuf_zp_all) {
        fprintf(stderr,  "Rank %d: malloc failed for communication buffers\n", myrank);
        MPI_Finalize();
        return 1;
    }

    // 

    /* Build the stencil offset table once. Centre point first, then distances s=1..depth in all six axis-aligned directions. */
    int max_off = 1+6 * depth;
    typedef struct { int di, dj, dk; } Offset;
    Offset *offsets = (Offset *)malloc(max_off * sizeof(Offset));
    if (!offsets) {
        fprintf(stderr, "Rank %d: malloc failed for offsets\n", myrank);
        MPI_Finalize();
        return 1;
    }
    int noff =0;
    offsets[noff++] = (Offset){0, 0, 0};
    for (int s = 1; s <= depth; s++) {
        offsets[noff++] = (Offset){-s,  0,  0};
        offsets[noff++] = (Offset){ s,  0,  0};
        offsets[noff++] = (Offset){ 0, -s,  0};
        offsets[noff++] = (Offset){ 0,  s,  0};
        offsets[noff++] = (Offset){ 0,  0, -s};
        offsets[noff++] = (Offset){ 0,  0,  s};
    }

    long long *local_count  = (long long *)malloc(F * sizeof(long long));
    long long *global_count = (long long *)malloc(F * sizeof(long long));
    if (!local_count || !global_count) {
        fprintf(stderr, "Rank %d: malloc failed for count arrays\n", myrank);
        MPI_Finalize();
        return 1;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    for (int t = 0; t < T; t++) {

        /* HALO EXCHANGE */

        /* Pack X faces: innermost depth interior layers in X direction.
           xm face = layers at local x = 0..depth-1 (extended: depth..2*depth-1)
           xp face = layers at local x = nx-depth..nx-1 (extended: nx..nx+depth-1) */
        for (int f = 0; f < F; f++) {
            double *D = data[f];
            size_t f_offset = f * fXsz;
            for (int di = 0; di < depth; di++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k < nz; k++) {
                        sbuf_xm_all[f_offset + di*ny*nz + j*nz + k] =
                            D[IDX(depth+di, j+depth, k+depth, eny, enz)];
                        sbuf_xp_all[f_offset + di*ny*nz + j*nz + k] =
                            D[IDX(nx-depth+di, j+depth, k+depth, eny, enz)];
                    }
        }

        /* Pack Y faces. */
        for (int f = 0; f < F; f++) {
            double *D = data[f];
            size_t f_offset = f * fYsz;
            for (int i = 0; i < nx; i++)
                for (int dj = 0; dj < depth; dj++)
                    for (int k = 0; k < nz; k++) {
                        sbuf_ym_all[f_offset + i*depth*nz + dj*nz + k] =
                            D[IDX(i+depth, depth+dj, k+depth, eny, enz)];
                        sbuf_yp_all[f_offset + i*depth*nz + dj*nz + k] =
                            D[IDX(i+depth, ny-depth+dj, k+depth, eny, enz)];
                    }
        }

        /* Pack Z faces. */
        for (int f = 0; f < F; f++) {
            double *D = data[f];
            size_t f_offset = f * fZsz;
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int dk = 0; dk < depth; dk++) {
                        sbuf_zm_all[f_offset + i*ny*depth + j*depth + dk] =
                            D[IDX(i+depth, j+depth, depth+dk, eny, enz)];
                        sbuf_zp_all[f_offset + i*ny*depth + j*depth + dk] =
                            D[IDX(i+depth, j+depth, nz-depth+dk, eny, enz)];
                    }
        }

    //

        /* Launch all 12 non-blocking transfers simultaneously.
          Tag convention: xm/xp use tags 0/1, ym/yp use 2/3, zm/zp use 4/5.
          Sending xm data with tag 0 to the xm neighbour; that neighbour
          receives it as its xp data, also with tag 0 - consistent on both sides. */
        MPI_Request reqs[12];
        int nr = 0;
        MPI_Isend(sbuf_xm_all, F*fXsz, MPI_DOUBLE, nbr_xm, 0, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(rbuf_xp_all, F*fXsz, MPI_DOUBLE, nbr_xp, 0, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Isend(sbuf_xp_all, F*fXsz, MPI_DOUBLE, nbr_xp, 1, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(rbuf_xm_all, F*fXsz, MPI_DOUBLE, nbr_xm, 1, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Isend(sbuf_ym_all, F*fYsz, MPI_DOUBLE, nbr_ym, 2, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(rbuf_yp_all, F*fYsz, MPI_DOUBLE, nbr_yp, 2, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Isend(sbuf_yp_all, F*fYsz, MPI_DOUBLE, nbr_yp, 3, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(rbuf_ym_all, F*fYsz, MPI_DOUBLE, nbr_ym, 3, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Isend(sbuf_zm_all, F*fZsz, MPI_DOUBLE, nbr_zm, 4, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(rbuf_zp_all, F*fZsz, MPI_DOUBLE, nbr_zp, 4, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Isend(sbuf_zp_all, F*fZsz, MPI_DOUBLE, nbr_zp, 5, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(rbuf_zm_all, F*fZsz, MPI_DOUBLE, nbr_zm, 5, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Waitall(nr, reqs, MPI_STATUSES_IGNORE);

        /* Unpack received data into halo cells.
           rbuf_xm holds data from our xm neighbour -> goes into our x- halo (x=0..depth-1).
           rbuf_xp holds data from our xp neighbour -> goes into our x+ halo (x=nx+depth..enx-1). */
        for (int f = 0; f < F; f++) {
            double *D = data[f];
            size_t f_offset = f * fXsz;
            for (int di = 0; di < depth; di++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k < nz; k++) {
                        D[IDX(di, j+depth, k+depth, eny, enz)] =
                            rbuf_xm_all[f_offset + di*ny*nz + j*nz + k];
                        D[IDX(nx+depth+di, j+depth, k+depth, eny, enz)] =
                            rbuf_xp_all[f_offset + di*ny*nz + j*nz + k];
                    }
        }
        for (int f = 0; f < F; f++) {
            double *D = data[f];
            size_t f_offset = f * fYsz;
            for (int i = 0; i < nx; i++)
                for (int dj = 0; dj < depth; dj++)
                    for (int k = 0; k < nz; k++) {
                        D[IDX(i+depth, dj, k+depth, eny, enz)] =
                            rbuf_ym_all[f_offset + i*depth*nz + dj*nz + k];
                        D[IDX(i+depth, ny+depth+dj, k+depth, eny, enz)] =
                            rbuf_yp_all[f_offset + i*depth*nz + dj*nz + k];
                    }
        }
        for (int f = 0; f < F; f++) {
            double *D = data[f];
            size_t f_offset = f * fZsz;
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int dk = 0; dk < depth; dk++) {
                        D[IDX(i+depth, j+depth, dk, eny, enz)] =
                            rbuf_zm_all[f_offset + i*ny*depth + j*depth + dk];
                        D[IDX(i+depth, j+depth, nz+depth+dk, eny, enz)] =
                            rbuf_zp_all[f_offset + i*ny*depth + j*depth + dk];
                    }
        }

        /* STENCIL COMPUTATION */
        /* For each interior point, sum over the stencil offsets.
          A neighbour is only included if it exists - either it falls inside our local domain, or it falls in the halo.
          Points on the global domain boundary naturally get a smaller m, so we divide by the actual count rather than always by d. 
        */
        for (int f = 0; f < F; f++) {
            double *D = data[f];
            double *Dnew = newdata[f];
        for (int li = 0; li < nx; li++) {
                for (int lj = 0; lj < ny; lj++) {
                    for (int lk = 0; lk < nz; lk++) {
                        double sum = 0.0;
                        int cnt = 0;
                        for (int o = 0; o < noff; o++) {
                            int ni = li + offsets[o].di;
                            int nj = lj + offsets[o].dj;
                            int nk = lk + offsets[o].dk;
                            int valid = 1;
                            if (ni < 0 && nbr_xm == MPI_PROC_NULL) valid = 0;
                            if (ni >= nx && nbr_xp == MPI_PROC_NULL) valid = 0;
                            if (nj < 0 && nbr_ym == MPI_PROC_NULL) valid = 0;
                            if (nj >= ny && nbr_yp == MPI_PROC_NULL) valid = 0;
                            if (nk < 0 && nbr_zm == MPI_PROC_NULL) valid = 0;
                            if (nk >= nz && nbr_zp == MPI_PROC_NULL) valid = 0;
                        if (valid) {
                                sum += D[IDX(ni+depth, nj+depth, nk+depth, eny, enz)];
                                cnt++;
                            }
                        }
                        Dnew[IDX(li+depth, lj+depth, lk+depth, eny, enz)] = sum / cnt;
                    }
                }
            }
        }

        /* Swap data and newdata pointers */
        for (int f = 0; f < F; f++) {
            double *tmp = data[f];
            data[f] = newdata[f];
            newdata[f] = tmp;
        }

        /**/ 


        /* ISOVALUE COUNT */
        /* We count unit-step axis-aligned edges where the isovalue lies
          strictly between the two endpoint values. Checking only +X, +Y, +Z
          from each point means every edge is visited exactly once.
          The condition (vA < iso && vB > iso) || (vA > iso && vB < iso) handles all crossing cases */
        for (int f = 0; f < F; f++) {
           local_count[f] = 0LL;
            double *D = data[f];
            for (int li = 0; li < nx; li++) {
                for (int lj = 0; lj < ny; lj++) {
                   for (int lk = 0; lk < nz; lk++) {
                        double vA = D[IDX(li+depth, lj+depth, lk+depth, eny, enz)];


                        /* +X edge: exists if next point is interior or halo from a neighbour. */
                        if (li+1 < nx || nbr_xp != MPI_PROC_NULL) {
                            double vB = D[IDX(li+1+depth, lj+depth, lk+depth, eny, enz)];
                            if ((vA < isovalue && vB > isovalue) ||(vA > isovalue && vB < isovalue))
                                local_count[f]++;
                        }
                        /* +Y edge. */
                        if (lj+1 < ny || nbr_yp != MPI_PROC_NULL) {
                            double vB = D[IDX(li+depth, lj+1+depth, lk+depth, eny, enz)];
                            if ((vA < isovalue && vB > isovalue) ||  (vA > isovalue && vB < isovalue))
                                 local_count[f]++;
                        }
                        /* +Z edge. */
                        if (lk+1 < nz || nbr_zp != MPI_PROC_NULL) {
                            double vB = D[IDX(li+depth, lj+depth, lk+1+depth, eny, enz)];
                            if ((vA < isovalue && vB > isovalue) ||   (vA > isovalue && vB < isovalue))
                                 local_count[f]++;
                        }
                    }
                }
            }
        }

        /* Sum counts across all processes; rank 0 prints the F counts for this step. */
        MPI_Reduce(local_count, global_count, F, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if (myrank ==0) {
            for (int f = 0; f < F; f++) {
                printf("%lld", global_count[f]);
                if(f < F-1) printf(" ");
            }
            printf("\n");
        }
    }
 //


    /* Barrier so the timer reflects the slowest rank finishing. */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();
    if (myrank == 0)  printf("%f\n", t_end - t_start);

    for (int f = 0; f < F; f++) { 
        free(data[f]); 
         free(newdata[f]); 
    }
    free(data);
    free(newdata);
    free(sbuf_xm_all); free(sbuf_xp_all); free(rbuf_xm_all); free(rbuf_xp_all);
    free(sbuf_ym_all); free(sbuf_yp_all); free(rbuf_ym_all); free(rbuf_yp_all);
    free(sbuf_zm_all); free(sbuf_zp_all); free(rbuf_zm_all); free(rbuf_zp_all);
    free(offsets);
    free(local_count);
    free(global_count);

    MPI_Finalize();
    return 0;
}