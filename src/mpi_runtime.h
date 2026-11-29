#ifndef ARDA_MPI_RUNTIME_H
#define ARDA_MPI_RUNTIME_H

#include "arda.h"

#define MPI_BASE 3000
Obj *mpi_module(VM *v);
Val mpi_call(VM *v, int id, int argc, Val *args);
void mpi_mark_roots(VM *v);
void mpi_trace(VM *v, Obj *object);
bool mpi_profile_world(const VM *v, int *rank, int *ranks);
int mpi_shutdown(VM *v, int status);

#ifdef ARDA_MPI
#include <mpi.h>
typedef struct {
    Obj *object;
    MPI_Comm comm;
    int rank, size;
} MpiView;
enum {
    MPI_ARDA_VALID,
    MPI_ARDA_ARGUMENT,
    MPI_ARDA_BUDGET,
    MPI_ARDA_STATE,
    MPI_ARDA_OVERFLOW,
    MPI_ARDA_MISMATCH
};
MpiView mpi_view(VM *v, Val value);
int64_t mpi_next_plan(VM *v, MpiView view);
void mpi_checked(VM *v, int status, const char *operation);
int mpi_preflight(VM *v, MpiView view, int method, int64_t a, int64_t b, int64_t c, int64_t d,
                  int error);
void mpi_validate(VM *v, int error);
void mpi_agree(VM *v, MpiView view, int method, int64_t a, int64_t b, int64_t c, int64_t d,
               int error);
#endif

#endif
