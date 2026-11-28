#ifndef ARDA_MPI_RUNTIME_H
#define ARDA_MPI_RUNTIME_H

#include "arda.h"

#define MPI_BASE 3000
Obj *mpi_module(VM *v);
Val mpi_call(VM *v, int id, int argc, Val *args);
void mpi_mark_roots(VM *v);
void mpi_trace(VM *v, Obj *object);
int mpi_shutdown(VM *v, int status);

#endif
