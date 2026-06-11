/*
 * MPI Data Exchange Program
 *
 * Description:
 * This program performs iterative data exchange between MPI processes
 * separated by fixed communication distances D1 and D2. A sender process
 * transmits M double values to receiver processes located D1 and D2 ranks
 * away. The receivers perform computations on the received data and return
 * the results to the sender. The sender then updates its buffers and the
 * process repeats for T iterations.
 *
 * Communication Model:
 * - Blocking MPI_Send and MPI_Recv are used for all communications.
 * - Separate message tags are used to distinguish D1 and D2 transfers.
 * - A process is a valid sender only if (rank + D1 < P).
 *
 * Computation:
 * - Receiver at distance D1 squares each received element.
 * - Receiver at distance D2 applies logarithm to each element.
 *
 * Output:
 * After T iterations, valid senders send their final results to rank 0.
 * Rank 0 prints:
 *   <maximumD1> <maximumD2> <time>
 *
 * Inputs:
 *   M     : number of double values exchanged
 *   D1    : first communication distance
 *   D2    : second communication distance (D2 > D1)
 *   T     : number of iterations
 *   seed  : random seed for initialization
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

#define TAG_SEND_D1 100
#define TAG_SEND_D2 200
#define TAG_RET_D1 300
#define TAG_RET_D2 400
#define TAG_FINAL 500

int main(int argc, char *argv[])
{
    int rank, P;
    int M, D1, D2, T, seed;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    /* Validate input arguments */
    if (argc != 6)
    {
        if (rank == 0)
            printf("Usage: %s M D1 D2 T seed\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    M = atoi(argv[1]);
    D1 = atoi(argv[2]);
    D2 = atoi(argv[3]);
    T = atoi(argv[4]);
    seed = atoi(argv[5]);

    assert(M > 0);
    assert(D1 > 0 && D2 > D1);

    /* Buffers for sending and receiving data for D1 and D2 paths */
    double *send_D1 = malloc(M * sizeof(double));
    double *send_D2 = malloc(M * sizeof(double));
    double *recv_D1 = malloc(M * sizeof(double));
    double *recv_D2 = malloc(M * sizeof(double));

    assert(send_D1 && send_D2 && recv_D1 && recv_D2);

    /* Initialize data using the given seed.
       Initial data is identical for both D1 and D2 sends. */
    srand(seed);
    for (int i = 0; i < M; i++)
    {
        double val = (double)rand() * (rank + 1) / 10000.0;
        send_D1[i] = val;
        send_D2[i] = val;
    }

    /* Synchronize processes before timing */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    /* Main iteration loop:
       sender → receiver computation → return → sender update */
    for (int iter = 0; iter < T; iter++)
    {
        /* Determine whether current rank is a valid sender */
        int has_D1 = (rank + D1 < P);
        int has_D2 = (rank + D2 < P);

        /* -------- SEND PHASE --------
           Valid senders send data to receivers at D1 and/or D2 distance */
        if (has_D1)
            MPI_Send(send_D1, M, MPI_DOUBLE, rank + D1,
                     TAG_SEND_D1, MPI_COMM_WORLD);

        if (has_D2)
            MPI_Send(send_D2, M, MPI_DOUBLE, rank + D2,
                     TAG_SEND_D2, MPI_COMM_WORLD);

        /* -------- RECEIVE & COMPUTE -------- */

        /* Receiver at distance D1 performs squaring operation */
        if (rank - D1 >= 0)
        {
            MPI_Recv(recv_D1, M, MPI_DOUBLE,
                     rank - D1, TAG_SEND_D1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            for (int i = 0; i < M; i++)
                recv_D1[i] = recv_D1[i] * recv_D1[i];

            MPI_Send(recv_D1, M, MPI_DOUBLE,
                     rank - D1, TAG_RET_D1, MPI_COMM_WORLD);
        }

        /* Receiver at distance D2 performs logarithmic operation */
        if (rank - D2 >= 0)
        {
            MPI_Recv(recv_D2, M, MPI_DOUBLE,
                     rank - D2, TAG_SEND_D2,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            for (int i = 0; i < M; i++)
                recv_D2[i] = log(recv_D2[i]);

            MPI_Send(recv_D2, M, MPI_DOUBLE,
                     rank - D2, TAG_RET_D2, MPI_COMM_WORLD);
        }

        /* -------- RESULT COLLECTION --------
           Sender receives processed data from receivers */
        if (has_D1)
            MPI_Recv(recv_D1, M, MPI_DOUBLE,
                     rank + D1, TAG_RET_D1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (has_D2)
            MPI_Recv(recv_D2, M, MPI_DOUBLE,
                     rank + D2, TAG_RET_D2,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        /* -------- UPDATE FOR NEXT ITERATION --------
           Sender updates buffers based on received results */
        if (has_D1)
        {
            for (int i = 0; i < M; i++)
                send_D1[i] = (unsigned long long)(recv_D1[i]) % 100000;
        }

        if (has_D2)
        {
            for (int i = 0; i < M; i++)
                send_D2[i] = recv_D2[i] * 100000;
        }
    }

    /* Synchronize and measure total execution time */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    double local_time = t_end - t_start;
    double max_time;

    /* Maximum time across all ranks represents total runtime */
    MPI_Reduce(&local_time, &max_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* -------- FINAL MAX COLLECTION --------
       Only valid senders contribute final results */
    int is_valid_sender = (rank + D1 < P);

    if (rank == 0)
    {
        double global_max_D1 = -1e308;
        double global_max_D2 = -1e308;

        if (is_valid_sender)
        {
            for (int i = 0; i < M; i++)
            {
                if (send_D1[i] > global_max_D1)
                    global_max_D1 = send_D1[i];
                if (send_D2[i] > global_max_D2)
                    global_max_D2 = send_D2[i];
            }
        }

        for (int src = 1; src < P; src++)
        {
            if (src + D1 < P)
            {
                MPI_Recv(recv_D1, M, MPI_DOUBLE,
                         src, TAG_FINAL,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                MPI_Recv(recv_D2, M, MPI_DOUBLE,
                         src, TAG_FINAL + 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                for (int i = 0; i < M; i++)
                {
                    if (recv_D1[i] > global_max_D1)
                        global_max_D1 = recv_D1[i];
                    if (recv_D2[i] > global_max_D2)
                        global_max_D2 = recv_D2[i];
                }
            }
        }

        printf("%.6lf %.6lf %.6lf\n",
               global_max_D1, global_max_D2, max_time);
    }
    else
    {
        if (is_valid_sender)
        {
            MPI_Send(send_D1, M, MPI_DOUBLE,
                     0, TAG_FINAL, MPI_COMM_WORLD);

            MPI_Send(send_D2, M, MPI_DOUBLE,
                     0, TAG_FINAL + 1, MPI_COMM_WORLD);
        }
    }

    free(send_D1);
    free(send_D2);
    free(recv_D1);
    free(recv_D2);

    MPI_Finalize();
    return 0;
}
