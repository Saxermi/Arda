#ifndef ARDA_DIST_CHECKPOINT_H
#define ARDA_DIST_CHECKPOINT_H

#include "mpi_runtime.h"

#ifdef ARDA_MPI
typedef struct {
    int64_t total, start, length;
} Partition;

Partition dist_partition(int64_t total, int rank, int ranks);
uint64_t dist_checkpoint(VM *v, MpiView comm, int method, Val path, Val budget, Partition rows,
                         const TypedTensor *tensor);
Obj *dist_restart(VM *v, MpiView comm, int method, Val path, Val budget, Partition *rows);
#endif

#endif
