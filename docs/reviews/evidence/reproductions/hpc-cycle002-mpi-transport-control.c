/* Standalone two-rank MPI transport oracle for triangular CSR halo exchange. */
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) {
        MPI_Finalize();
        return 2;
    }
    const bool separate_buffers = argc == 1;
    double outgoing = -2.0;
    double incoming = 0.0;
    const int send_counts[2] = {rank == 1, 0};
    const int receive_counts[2] = {0, rank == 0};
    const int displacement[2] = {0, 0};
    double *receive_pointer = !separate_buffers && rank == 1 ? &outgoing : &incoming;
    MPI_Request request;
    printf("%d alias=%d send=%d receive=%d\n", rank, receive_pointer == &outgoing,
           send_counts[0], receive_counts[1]);
    fflush(stdout);
    MPI_Ialltoallv(&outgoing, send_counts, displacement, MPI_DOUBLE, receive_pointer,
                   receive_counts, displacement, MPI_DOUBLE, MPI_COMM_WORLD, &request);
    MPI_Wait(&request, MPI_STATUS_IGNORE);
    double product = rank ? 4.0 * outgoing : 2.0 * 3.0 - incoming;
    printf("%d product=%.0f\n", rank, product);
    fflush(stdout);
    bool exact = product == (rank ? -8.0 : 8.0);
    MPI_Finalize();
    return exact ? 0 : 1;
}
