#include "dist.h"
#include "dist_checkpoint.h"
#include "compute_topology.h"
#include "typed_tensor.h"
#include "verification.h"
#include "residual.h"
#include <fenv.h>

enum {
    AVAILABLE,
    PARTITION,
    VECTOR,
    DENSE,
    CSR,
    POISSON,
    LOCAL,
    INFO,
    SUM,
    NORM,
    SPMV,
    PCG,
    TENSOR,
    CHECKPOINT,
    RESTART,
    TOPOLOGY,
    COMMUNICATION,
    GET_PARTITION,
    SCALING,
    EFFICIENCY,
    PLAN_SPMV,
    RUN_SPMV,
    PROFILE,
    VERIFY,
    TENSOR_SHAPE,
    HALO_STORAGE,
    HALO_COUNTS,
    HALO_VALIDATE,
    PCG_OPTIONS,
    PCG_STORAGE,
    VERIFY_OPTIONS,
    VERIFY_STORAGE
};
static const char *const names[] = {"available",
                                    "partition",
                                    "vector",
                                    "dense",
                                    "csr",
                                    "poisson",
                                    "local",
                                    "info",
                                    "sum",
                                    "norm",
                                    "spmv",
                                    "pcg",
                                    "tensor",
                                    "checkpoint",
                                    "restart",
                                    "getTopology",
                                    "getCommunication",
                                    "getPartition",
                                    "getScaling",
                                    "getEfficiency",
                                    "plan_spmv",
                                    "run_spmv",
                                    "profile",
                                    "verify"};

const char *dist_name(int id) {
    int method = id - DIST_BASE;
    return method >= 0 && (size_t)method < sizeof names / sizeof *names ? names[method] : NULL;
}

Obj *dist_module(VM *v) {
    return named_native_module(v, "dist", names, sizeof names / sizeof *names, DIST_BASE);
}

static void field(VM *v, Obj *map, const char *name, Val value) {
    tableset(v, map, &map->as.map.tab, name, value);
}

static Val scaling(VM *v, int op, Val *a, Val mode) {
    double baseline = asnum(v, a[0]), parallel = asnum(v, a[1]);
    const char *kind = mode.t == V_NIL ? "strong" : asstr(v, mode);
    bool weak = !strcmp(kind, "weak");
    if (a[2].t != V_INT || a[2].i < 1 || !isfinite(baseline) || baseline <= 0 ||
        !isfinite(parallel) || parallel <= 0 || (!weak && strcmp(kind, "strong")))
        vmerror_kind(v, "domain",
                     "scaling requires positive times and ranks, and strong or weak mode");
    double ratio = baseline / parallel;
    double speedup = weak ? ratio * a[2].i : ratio;
    double efficiency = weak ? ratio : ratio / a[2].i;
    if (!isfinite(speedup))
        vmerror_kind(v, "overflow", "scaling speedup exceeds Float64 range");
    Obj *report = newobj(v, O_MAP);
    field(v, report, "source", objval(string(v, "derived_from_timings")));
    field(v, report, "mode", objval(string(v, kind)));
    field(v, report, "ranks", a[2]);
    if (op == SCALING)
        field(v, report, "speedup", number(speedup));
    field(v, report, "efficiency", number(efficiency));
    return objval(report);
}

#ifdef ARDA_MPI
typedef struct {
    Obj *comm, *local;
    Partition rows;
    int64_t columns;
} Shard;
typedef struct {
    Obj *comm, *storage, *halo;
    Partition rows, domain;
    int64_t id;
    int nnz, ghosts, sends;
    double *values;
    int *offsets, *columns, *send_index;
    int *want, *want_offset, *give, *give_offset;
} Matrix;

static void agree(VM *v, MpiView comm, int op, int64_t a, int64_t b, int64_t c, int64_t d,
                  int error) {
    mpi_agree(v, comm, DIST_BASE + op, a, b, c, d, error);
}

static int64_t dimension(Val value) {
    return value.t == V_INT && value.i >= 0 ? value.i : -1;
}

Partition dist_partition(int64_t total, int rank, int ranks) {
    if (total < 0)
        return (Partition){.total = -1};
    int64_t each = total / ranks, extra = total % ranks;
    return (Partition){.total = total,
                       .start = each * rank + (rank < extra ? rank : extra),
                       .length = each + (rank < extra)};
}

static int owner(int64_t index, int64_t total, int ranks) {
    int64_t width = total / ranks, extra = total % ranks, boundary = width * extra + extra;
    return (int)(index < boundary ? index / (width + 1) : extra + (index - boundary) / width);
}

static bool local_size(Partition p) {
    return p.total >= 0 && (uint64_t)p.length <= ARDA_MAX_ELEMENTS;
}

static void partition_fields(VM *v, Obj *map, Partition p) {
    field(v, map, "global_rows", integer(p.total));
    field(v, map, "start", integer(p.start));
    field(v, map, "stop", integer(p.start + p.length));
    field(v, map, "local_rows", integer(p.length));
}

static Obj *shard(VM *v, MpiView comm, Partition p, int64_t columns, Obj *tensor) {
    Obj *object = newobj_extra(v, O_DIST_SHARD, sizeof(Shard));
    *(Shard *)(object + 1) = (Shard){comm.object, tensor, p, columns};
    barrier(v, object, objval(comm.object));
    barrier(v, object, objval(tensor));
    return object;
}

static bool real_tensor(Val arg, Partition p, int64_t columns) {
    if (!isobj(arg, O_TYPED_TENSOR))
        return false;
    const TypedTensor *t = &arg.o->as.tensor;
    return t->dtype == DT_F64 && t->rank == (columns < 0 ? 1 : 2) && t->shape[0] == p.length &&
           (columns < 0 || t->shape[1] == columns) && typed_contiguous(t) &&
           !t->buffer->as.buffer.mapped;
}

static Val make_shard(VM *v, MpiView comm, int op, Val *a) {
    Partition p = dist_partition(dimension(a[1]), comm.rank, comm.size);
    int64_t columns = op == DENSE ? dimension(a[2]) : -1;
    Val tile = a[op == DENSE ? 3 : 2];
    bool valid = local_size(p) && (op != DENSE || columns >= 0) && real_tensor(tile, p, columns);
    agree(v, comm, op, p.total, columns, 0, 0, valid ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
    return objval(shard(v, comm, p, columns, tile.o));
}

static void agree_axes(VM *v, MpiView comm, const TypedTensor *local) {
    for (int axis = 2; axis < local->rank; axis++)
        agree(v, comm, TENSOR_SHAPE, axis, local->shape[axis], 0, 0, MPI_ARDA_VALID);
}

static Val make_tensor_shard(VM *v, MpiView comm, Val shape, Val tile) {
    int rank = isobj(shape, O_LIST) ? shape.o->as.list.n : 0;
    const TypedTensor *local = isobj(tile, O_TYPED_TENSOR) ? &tile.o->as.tensor : NULL;
    Partition rows = {.total = -1};
    bool valid = rank >= 1 && rank <= 8 && local && local->rank == rank && local->dtype == DT_F64 &&
                 typed_contiguous(local) && !local->buffer->as.buffer.mapped;
    if (valid) {
        const Val *dims = shape.o->as.list.a;
        rows = dist_partition(dimension(dims[0]), comm.rank, comm.size);
        valid = local_size(rows) && rows.length == local->shape[0];
        for (int i = 1; i < rank && valid; i++)
            valid = dimension(dims[i]) == local->shape[i];
    }
    int64_t columns = valid && rank > 1 ? local->shape[1] : -1;
    agree(v, comm, TENSOR, rows.total, rank, columns, 0,
          valid ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
    agree_axes(v, comm, local);
    return objval(shard(v, comm, rows, columns, tile.o));
}

static const Shard *get_shard(Val v, MpiView comm) {
    if (!isobj(v, O_DIST_SHARD))
        return NULL;
    const Shard *s = (const Shard *)(v.o + 1);
    return s->comm == comm.object ? s : NULL;
}

static const Matrix *get_matrix(Val v, MpiView comm) {
    if (!isobj(v, O_DIST_MATRIX))
        return NULL;
    const Matrix *a = (const Matrix *)(v.o + 1);
    return a->comm == comm.object ? a : NULL;
}

static double *data(Obj *o) {
    const TypedTensor *t = &o->as.tensor;
    return (double *)typed_element(t, (ptrdiff_t)t->offset);
}

static int fit(VM *v, uint64_t bytes) {
    return bytes <= PTRDIFF_MAX && bytes <= tensor_memory_available(v) ? MPI_ARDA_VALID
                                                                       : MPI_ARDA_BUDGET;
}

static int compare_index(const void *left, const void *right) {
    int64_t a = *(const int64_t *)left, b = *(const int64_t *)right;
    return (a > b) - (a < b);
}

static int find_index(const int64_t *keys, int count, int64_t value) {
    int lo = 0, hi = count;
    while (lo < hi) {
        int middle = lo + (hi - lo) / 2;
        if (keys[middle] < value)
            lo = middle + 1;
        else
            hi = middle;
    }
    return lo;
}

static void halo_agree(VM *v, MpiView comm, int phase, Matrix *a, Obj *temp, int condition) {
    int error =
        mpi_preflight(v, comm, DIST_BASE + phase, a->rows.total, a->domain.total, 0, 0, condition);
    if (error) {
        tensor_buffer_discard(v, temp);
        tensor_buffer_discard(v, a->storage);
        if (a->halo)
            tensor_buffer_discard(v, a->halo);
    }
    mpi_validate(v, error);
}

static void halo_plan(VM *v, MpiView comm, Matrix *a, Obj *temp) {
    const int64_t *indices = (const int64_t *)temp->as.buffer.data;
    int64_t *unique = (int64_t *)temp->as.buffer.data + a->nnz;
    int ghosts = 0;
    int64_t first = a->domain.start, last = first + a->domain.length;
    for (int i = 0; i < a->nnz; i++)
        if (indices[i] < first || indices[i] >= last)
            unique[ghosts++] = indices[i];
    qsort(unique, (size_t)ghosts, sizeof *unique, compare_index);
    int count = 0;
    for (int i = 0; i < ghosts; i++)
        if (!i || unique[i] != unique[i - 1])
            unique[count++] = unique[i];
    a->ghosts = count;
    for (int i = 0; i < a->nnz; i++) {
        int64_t global = indices[i];
        a->columns[i] = global >= first && global < last
                            ? (int)(global - first)
                            : (int)a->domain.length + find_index(unique, count, global);
    }
    for (int i = 0; i < count; i++)
        a->want[owner(unique[i], a->domain.total, comm.size)]++;
    mpi_checked(v, MPI_Alltoall(a->want, 1, MPI_INT, a->give, 1, MPI_INT, comm.comm),
                "MPI halo request counts");
    int64_t sends = 0, wants = 0;
    for (int peer = 0; peer < comm.size; peer++) {
        if (sends <= INT_MAX)
            a->give_offset[peer] = (int)sends;
        a->want_offset[peer] = (int)wants;
        sends += a->give[peer];
        wants += a->want[peer];
    }
    int error = sends <= INT_MAX ? fit(v, (uint64_t)sends * (sizeof(int) + sizeof(int64_t)))
                                 : MPI_ARDA_BUDGET;
    halo_agree(v, comm, HALO_COUNTS, a, temp, error);
    a->sends = (int)sends;
    a->halo = buffer_new(v, (size_t)sends * sizeof(int));
    a->send_index = (int *)a->halo->as.buffer.data;
    Obj *requests = buffer_new(v, (size_t)sends * sizeof(int64_t));
    int64_t *requested = (int64_t *)requests->as.buffer.data;
    mpi_checked(v,
                MPI_Alltoallv(unique, a->want, a->want_offset, MPI_INT64_T, requested, a->give,
                              a->give_offset, MPI_INT64_T, comm.comm),
                "MPI halo indices");
    error = MPI_ARDA_VALID;
    for (int i = 0; i < a->sends; i++) {
        if (requested[i] < first || requested[i] >= last)
            error = MPI_ARDA_ARGUMENT;
        else
            a->send_index[i] = (int)(requested[i] - first);
    }
    tensor_buffer_discard(v, requests);
    halo_agree(v, comm, HALO_VALIDATE, a, temp, error);
}

static int poisson_row(int64_t global, int64_t nx, int64_t ny, int64_t *index, double *values) {
    int n = 0;
    int64_t x = global % nx, y = global / nx;
    if (y != 0)
        index[n++] = global - nx;
    if (x != 0)
        index[n++] = global - 1;
    index[n++] = global;
    if (x + 1 < nx)
        index[n++] = global + 1;
    if (y + 1 < ny)
        index[n++] = global + nx;
    for (int i = 0; i < n; i++)
        values[i] = index[i] == global ? 4 : -1;
    return n;
}

typedef struct {
    const Obj *offsets, *indices, *values;
    const int64_t *packed_offsets, *packed_indices;
    const double *packed_values;
} CsrInput;

static bool packed_csr_array(Val input, DType dtype) {
    if (!isobj(input, O_TYPED_TENSOR))
        return false;
    const TypedTensor *t = &input.o->as.tensor;
    return t->rank == 1 && t->dtype == dtype && typed_contiguous(t) && !t->buffer->as.buffer.mapped;
}

static int64_t csr_offset(const CsrInput *input, int row) {
    return input->packed_offsets ? input->packed_offsets[row]
                                 : dimension(input->offsets->as.list.a[row]);
}

static int64_t csr_index(const CsrInput *input, int pos) {
    return input->packed_indices ? input->packed_indices[pos]
                                 : dimension(input->indices->as.list.a[pos]);
}

static double csr_value(const CsrInput *input, int pos) {
    if (input->packed_values)
        return input->packed_values[pos];
    Val entry = input->values->as.list.a[pos];
    return entry.t == V_INT ? (double)entry.i : entry.t == V_NUM ? entry.n : NAN;
}

static bool csr_input(Partition rows, int64_t columns, const Val *a, CsrInput *input, int *count) {
    size_t offsets, indices, values;
    if (isobj(a[3], O_LIST) && isobj(a[4], O_LIST) && isobj(a[5], O_LIST)) {
        *input = (CsrInput){.offsets = a[3].o, .indices = a[4].o, .values = a[5].o};
        offsets = (size_t)input->offsets->as.list.n;
        indices = (size_t)input->indices->as.list.n;
        values = (size_t)input->values->as.list.n;
    } else if (packed_csr_array(a[3], DT_I64) && packed_csr_array(a[4], DT_I64) &&
               packed_csr_array(a[5], DT_F64)) {
        const TypedTensor *ptr = &a[3].o->as.tensor, *col = &a[4].o->as.tensor;
        const TypedTensor *val = &a[5].o->as.tensor;
        *input = (CsrInput){
            .packed_offsets = (const int64_t *)typed_element(ptr, (ptrdiff_t)ptr->offset),
            .packed_indices = (const int64_t *)typed_element(col, (ptrdiff_t)col->offset),
            .packed_values = (const double *)typed_element(val, (ptrdiff_t)val->offset)};
        offsets = ptr->n;
        indices = col->n;
        values = val->n;
    } else {
        return false;
    }
    if (offsets != (size_t)rows.length + 1 || indices != values || indices > ARDA_MAX_ELEMENTS)
        return false;
    int nnz = (int)indices;
    int64_t start = csr_offset(input, 0);
    if (start != 0)
        return false;
    for (int row = 0; row < rows.length; row++) {
        int64_t end = csr_offset(input, row + 1), previous = -1;
        if (end < start || end > nnz)
            return false;
        for (int i = (int)start; i < end; i++) {
            int64_t column = csr_index(input, i);
            if (column <= previous || column >= columns || !isfinite(csr_value(input, i)))
                return false;
            previous = column;
        }
        start = end;
    }
    *count = nnz;
    return start == nnz;
}

static Val make_matrix(VM *v, MpiView comm, int method, Val *a) {
    bool poisson = method == POISSON;
    int64_t first = dimension(a[1]), second = dimension(a[2]);
    bool grid = first > 0 && second > 0 && first <= INT64_MAX / second;
    int64_t rows = poisson ? (grid ? first * second : -1) : first;
    int64_t columns = poisson ? rows : second;
    Matrix matrix = {.comm = comm.object,
                     .rows = dist_partition(rows, comm.rank, comm.size),
                     .domain = dist_partition(columns, comm.rank, comm.size)};
    CsrInput input = {0};
    int error = MPI_ARDA_ARGUMENT;
    if (local_size(matrix.rows) && local_size(matrix.domain)) {
        if (poisson) {
            int64_t count = 0;
            for (int i = 0; i < matrix.rows.length; i++) {
                int64_t tmp[5];
                double values[5];
                count += poisson_row(matrix.rows.start + i, first, second, tmp, values);
            }
            if ((uint64_t)count <= ARDA_MAX_ELEMENTS) {
                matrix.nnz = (int)count;
                error = MPI_ARDA_VALID;
            }
        } else if (csr_input(matrix.rows, columns, a, &input, &matrix.nnz))
            error = MPI_ARDA_VALID;
    }
    agree(v, comm, method, first, second, 0, 0, error);
    uint64_t bytes = (uint64_t)matrix.nnz * (sizeof(double) + sizeof(int)) +
                     ((uint64_t)matrix.rows.length + 1 + 4 * (uint64_t)comm.size) * sizeof(int);
    uint64_t temp = 2 * (uint64_t)matrix.nnz * sizeof(int64_t);
    agree(v, comm, HALO_STORAGE, rows, columns, 0, 0, fit(v, bytes + temp));
    matrix.storage = buffer_new(v, (size_t)bytes);
    Obj *scratch = buffer_new(v, (size_t)temp);
    int64_t *indices = (int64_t *)scratch->as.buffer.data;
    matrix.values = (double *)matrix.storage->as.buffer.data;
    matrix.offsets = (int *)(matrix.values + matrix.nnz);
    matrix.columns = matrix.offsets + matrix.rows.length + 1;
    matrix.want = matrix.columns + matrix.nnz;
    matrix.want_offset = matrix.want + comm.size;
    matrix.give = matrix.want_offset + comm.size;
    matrix.give_offset = matrix.give + comm.size;
    memset(matrix.want, 0, (size_t)comm.size * sizeof(int));
    if (poisson) {
        int cursor = 0;
        for (int row = 0; row < matrix.rows.length; row++) {
            matrix.offsets[row] = cursor;
            cursor += poisson_row(matrix.rows.start + row, first, second, indices + cursor,
                                  matrix.values + cursor);
        }
        matrix.offsets[matrix.rows.length] = cursor;
    } else {
        for (int i = 0; i <= matrix.rows.length; i++)
            matrix.offsets[i] = (int)csr_offset(&input, i);
        for (int i = 0; i < matrix.nnz; i++) {
            indices[i] = csr_index(&input, i);
            matrix.values[i] = csr_value(&input, i);
        }
    }
    halo_plan(v, comm, &matrix, scratch);
    tensor_buffer_discard(v, scratch);
    matrix.id = mpi_next_plan(v, comm);
    Obj *object = newobj_extra(v, O_DIST_MATRIX, sizeof(Matrix));
    *(Matrix *)(object + 1) = matrix;
    barrier(v, object, objval(matrix.comm));
    barrier(v, object, objval(matrix.storage));
    barrier(v, object, objval(matrix.halo));
    return objval(object);
}

typedef struct {
    MPI_Request request;
    double empty_send, empty_receive;
} HaloExchange;

static void start_halo(VM *v, MpiView comm, const Matrix *a, const double *x, double *halo,
                       HaloExchange *exchange) {
    /* Even a zero-count buffer must have a distinct address here.
     * On send-only ranks the packed send region otherwise starts at the
     * receive address, which some transports treat as an in-place exchange. */
    double *send = a->sends ? halo + a->ghosts : &exchange->empty_send;
    double *receive = a->ghosts ? halo : &exchange->empty_receive;
    for (int i = 0; i < a->sends; i++)
        send[i] = x[a->send_index[i]];
    exchange->request = MPI_REQUEST_NULL;
    int status = MPI_Ialltoallv(send, a->give, a->give_offset, MPI_DOUBLE, receive, a->want,
                                a->want_offset, MPI_DOUBLE, comm.comm, &exchange->request);
    if (status != MPI_SUCCESS && exchange->request != MPI_REQUEST_NULL) {
        MPI_Abort(comm.comm, status);
        _Exit(1);
    }
    mpi_checked(v, status, "MPI halo values");
}

static void finish_halo(VM *v, MpiView comm, MPI_Request request, double *wait) {
    double before_wait = wait ? MPI_Wtime() : 0;
    int status = MPI_Wait(&request, MPI_STATUS_IGNORE);
    if (wait)
        *wait = MPI_Wtime() - before_wait;
    if (status != MPI_SUCCESS && request != MPI_REQUEST_NULL) {
        // A live collective cannot be cancelled or have its scratch freed.
        MPI_Abort(comm.comm, status);
        _Exit(1);
    }
    mpi_checked(v, status, "MPI halo completion");
}

static void multiply(VM *v, MpiView comm, const Matrix *a, const double *x, double *y, double *halo,
                     double *wait) {
    HaloExchange exchange = {0};
    start_halo(v, comm, a, x, halo, &exchange);
    int local = (int)a->domain.length;
    for (int i = 0; i < a->rows.length; i++) {
        long double value = 0;
        bool remote = false;
        for (int j = a->offsets[i]; j < a->offsets[i + 1]; j++) {
            int column = a->columns[j];
            if (column >= local) {
                remote = true;
                break;
            }
            value += (long double)a->values[j] * x[column];
        }
        y[i] = remote ? NAN : (double)value;
    }
    finish_halo(v, comm, exchange.request, wait);
    for (int i = 0; i < a->rows.length; i++) {
        if (!isnan(y[i]))
            continue;
        long double value = 0;
        for (int j = a->offsets[i]; j < a->offsets[i + 1]; j++) {
            int column = a->columns[j];
            value +=
                (long double)a->values[j] * (column < local ? x[column] : halo[column - local]);
        }
        y[i] = (double)value;
    }
}

static bool vector_matches(const Shard *x, int64_t length) {
    return x && x->columns < 0 && x->rows.total == length;
}

static uint64_t halo_bytes(const Matrix *a) {
    return ((uint64_t)a->ghosts + a->sends) * sizeof(double);
}

static Val spmv(VM *v, MpiView comm, const Matrix *a, const Shard *x) {
    int error = MPI_ARDA_ARGUMENT;
    uint64_t scratch = 0;
    if (a && vector_matches(x, a->domain.total)) {
        scratch = halo_bytes(a);
        error = fit(v, scratch + (uint64_t)a->rows.length * sizeof(double));
    }
    agree(v, comm, SPMV, a ? a->id : 0, 0, 0, 0, error);
    int n = (int)a->rows.length;
    Obj *out = typed_new(v, DT_F64, 1, &n), *temp = buffer_new(v, (size_t)scratch);
    multiply(v, comm, a, data(x->local), data(out), (double *)temp->as.buffer.data, NULL);
    tensor_buffer_discard(v, temp);
    return objval(shard(v, comm, a->rows, -1, out));
}

static long double reduce(VM *v, MpiView comm, long double local, MPI_Op operation) {
    long double global;
    mpi_checked(v, MPI_Allreduce(&local, &global, 1, MPI_LONG_DOUBLE, operation, comm.comm),
                "MPI distributed reduction");
    return global;
}

static bool any(VM *v, MpiView comm, bool local) {
    int flag = local, global;
    mpi_checked(v, MPI_Allreduce(&flag, &global, 1, MPI_INT, MPI_MAX, comm.comm),
                "MPI distributed status");
    return global != 0;
}

static long double norm(VM *v, MpiView comm, const double *x, size_t n) {
    long double maximum = 0;
    for (size_t i = 0; i < n; i++)
        maximum = isfinite(x[i]) ? fmaxl(maximum, fabsl(x[i])) : INFINITY;
    maximum = reduce(v, comm, maximum, MPI_MAX);
    if (!isfinite(maximum) || maximum == 0)
        return maximum;
    long double sum = 0;
    for (size_t i = 0; i < n; i++) {
        long double term = (long double)x[i] / maximum;
        sum += term * term;
    }
    return maximum * sqrtl(reduce(v, comm, sum, MPI_SUM));
}

static Val reduce_shard(VM *v, MpiView comm, int op, const Shard *s) {
    const TypedTensor *local_tensor = s ? &s->local->as.tensor : NULL;
    agree(v, comm, op, s ? s->rows.total : 0, s ? s->columns : 0,
          local_tensor ? local_tensor->rank : 0, 0, s ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
    agree_axes(v, comm, local_tensor);
    const double *x = data(s->local);
    size_t count = s->local->as.tensor.n;
    if (op == NORM)
        return number((double)norm(v, comm, x, count));
    long double local = 0;
    for (size_t i = 0; i < count; i++)
        local += x[i];
    return number((double)reduce(v, comm, local, MPI_SUM));
}

typedef struct {
    double rtol, atol;
    int maxiter, block;
} SolverOptions;

static bool solver_options(Val val, SolverOptions *options) {
    *options = (SolverOptions){.rtol = 1e-10, .maxiter = 1000, .block = 32};
    if (val.t == V_NIL)
        return true;
    if (!isobj(val, O_MAP))
        return false;
    const Table *table = &val.o->as.map.tab;
    for (int i = 0; i < table->cap; i++) {
        const Entry *e = table->a + i;
        if (!e->key)
            continue;
        if (!strcmp(e->key, "block") || !strcmp(e->key, "maxiter")) {
            bool block = !strcmp(e->key, "block");
            int64_t value = dimension(e->val);
            if (value < 0 || value > (block ? 64 : 1000000))
                return false;
            *(block ? &options->block : &options->maxiter) = (int)value;
        } else if (!strcmp(e->key, "rtol") || !strcmp(e->key, "atol")) {
            bool relative = !strcmp(e->key, "rtol");
            double value = e->val.t == V_INT   ? (double)e->val.i
                           : e->val.t == V_NUM ? e->val.n
                                               : NAN;
            if (!isfinite(value) || value < 0 || (relative && value > 1))
                return false;
            *(relative ? &options->rtol : &options->atol) = value == 0 ? 0 : value;
        } else
            return false;
    }
    return true;
}

typedef struct {
    double relative, absolute;
    bool has_absolute;
} VerifyOptions;

static bool verify_options(Val config, VerifyOptions *options) {
    *options = (VerifyOptions){.relative = 1e-10};
    if (config.t == V_NIL)
        return true;
    if (!isobj(config, O_MAP))
        return false;
    const Table *table = &config.o->as.map.tab;
    for (int i = 0; i < table->cap; i++) {
        const Entry *entry = table->a + i;
        if (!entry->key)
            continue;
        bool relative = !strcmp(entry->key, "rtol");
        if (!relative && strcmp(entry->key, "atol"))
            return false;
        double value = entry->val.t == V_INT   ? (double)entry->val.i
                       : entry->val.t == V_NUM ? entry->val.n
                                               : NAN;
        if (!isfinite(value) || value < 0 || (relative && value > 1))
            return false;
        if (relative)
            options->relative = value == 0 ? 0 : value;
        else {
            options->absolute = value == 0 ? 0 : value;
            options->has_absolute = true;
        }
    }
    return true;
}

static int64_t tolerance_bits(double value) {
    int64_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

static bool factor_blocks(const Matrix *a, double *blocks, int width) {
    int n = (int)a->rows.length;
    memset(blocks, 0, (size_t)n * (unsigned)width * sizeof *blocks);
    for (int i = 0; i < n; i++) {
        int first = i - i % width;
        double *row = blocks + (size_t)i * width;
        for (int j = a->offsets[i]; j < a->offsets[i + 1]; j++) {
            int col = a->columns[j];
            if (col >= first && col <= i)
                row[col - first] = a->values[j];
        }
        for (int j = first; j <= i; j++) {
            const double *previous = blocks + (size_t)j * width;
            long double value = row[j - first];
            for (int k = 0; k < j - first; k++)
                value -= (long double)row[k] * previous[k];
            if (i == j) {
                if (!(value > 0) || !isfinite(value))
                    return false;
                row[j - first] = (double)sqrtl(value);
            } else
                row[j - first] = (double)(value / previous[j - first]);
            if (!isfinite(row[j - first]) || (i == j && row[j - first] == 0))
                return false;
        }
    }
    return true;
}

static void precondition(const double *blocks, int width, const double *r, double *z, int n) {
    if (!width) {
        memcpy(z, r, (size_t)n * sizeof(double));
        return;
    }
    for (int i = 0; i < n; i++) {
        int first = i - i % width;
        const double *row = blocks + (size_t)i * width;
        long double value = r[i];
        for (int j = first; j < i; j++)
            value -= (long double)row[j - first] * z[j];
        z[i] = (double)(value / row[i - first]);
    }
    for (int i = n - 1; i >= 0; i--) {
        int first = i - i % width;
        int last = n - first < width ? n : first + width;
        long double value = z[i];
        for (int j = i + 1; j < last; j++)
            value -= (long double)blocks[(size_t)j * width + i - first] * z[j];
        z[i] = (double)(value / blocks[(size_t)i * width + i - first]);
    }
}

static long double dot(VM *v, MpiView comm, const double *a, const double *b, int n) {
    long double local = 0;
    for (int i = 0; i < n; i++)
        local += (long double)a[i] * b[i];
    return reduce(v, comm, local, MPI_SUM);
}

static ResidualSum checked_row(const Matrix *a, int row, const double *x, const double *halo,
                               double rhs, long double allowance) {
    int local = (int)a->domain.length;
    int first = a->offsets[row], end = a->offsets[row + 1];
    if (allowance > 0) {
        long double value = -rhs, magnitude = fabsl(rhs);
        for (int j = first; j < end; j++) {
            int column = a->columns[j];
            long double term =
                (long double)a->values[j] * (column < local ? x[column] : halo[column - local]);
            value += term;
            magnitude += fabsl(term);
        }
        long double terms = (long double)(end - first) + 2;
        long double error = 2 * terms * LDBL_EPSILON * magnitude + 4 * terms * LDBL_MIN;
        if (isfinite(value) && error <= allowance && error <= fabsl(value) / 64)
            return (ResidualSum){.high = value, .error = error};
    }
    ResidualSum defect = {.high = -rhs};
    for (int j = first; j < end; j++) {
        int column = a->columns[j];
        residual_product(&defect, a->values[j], column < local ? x[column] : halo[column - local],
                         true);
    }
    return defect;
}

static ResidualNorm checked_residual(VM *v, MpiView comm, const Matrix *a, const double *x,
                                     const double *b, double *r, double *halo,
                                     long double allowance) {
    HaloExchange exchange = {0};
    start_halo(v, comm, a, x, halo, &exchange);
    finish_halo(v, comm, exchange.request, NULL);
    ResidualL2 measured = {0}, bounded = {0};
    int local = (int)a->domain.length;
    bool invalid = fegetround() != FE_TONEAREST;
    for (int i = 0; i < local; i++)
        invalid |= !isfinite(x[i]);
    for (int i = 0; i < a->rows.length; i++) {
        ResidualSum row = checked_row(a, i, x, halo, b[i], invalid ? 0 : allowance);
        long double sum = row.high + row.low;
        long double magnitude = fabsl(sum);
        // The final ratio margin also encloses these nonnegative additions.
        long double rounding = row.low ? fabsl(residual_sum_error(row.high, row.low, sum)) : 0;
        residual_l2_add(&measured, magnitude);
        residual_l2_add(&bounded, magnitude + (2 * row.error + rounding));
        if (r)
            r[i] = (double)-sum;
    }
    long double local_norms[] = {residual_l2_value(measured),
                                 invalid ? INFINITY : residual_l2_value(bounded)};
    long double maxima[2];
    mpi_checked(v, MPI_Allreduce(local_norms, maxima, 2, MPI_LONG_DOUBLE, MPI_MAX, comm.comm),
                "MPI residual maxima");
    long double squares[2] = {0}, sums[2];
    for (int i = 0; i < 2; i++)
        if (maxima[i] && isfinite(maxima[i])) {
            long double scaled = local_norms[i] / maxima[i];
            squares[i] = scaled * scaled;
        }
    mpi_checked(v, MPI_Allreduce(squares, sums, 2, MPI_LONG_DOUBLE, MPI_SUM, comm.comm),
                "MPI residual sums");
    for (int i = 0; i < 2; i++)
        if (isfinite(maxima[i]))
            maxima[i] *= sqrtl(sums[i]);
    return (ResidualNorm){.value = maxima[0], .upper = maxima[1]};
}

static bool absolute_residual(long double bnorm, double relative, double absolute,
                              bool has_absolute) {
    return !bnorm || (has_absolute && absolute > (long double)relative * bnorm);
}

static Val verify(VM *v, MpiView comm, const Matrix *a, const Shard *rhs, const Shard *solution,
                  Val config) {
    VerifyOptions options;
    bool valid = verify_options(config, &options) && a && vector_matches(rhs, a->rows.total) &&
                 vector_matches(solution, a->domain.total);
    agree(v, comm, VERIFY, a ? a->id : 0, 0, 0, 0, valid ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
    agree(v, comm, VERIFY_OPTIONS, tolerance_bits(options.relative),
          tolerance_bits(options.absolute), options.has_absolute, 0, MPI_ARDA_VALID);

    const double *b = data(rhs->local);
    size_t n = (size_t)a->rows.length;
    long double bnorm = norm(v, comm, b, n);
    if (!bnorm && !options.has_absolute)
        vmerror_kind(v, "verification", "zero right-hand side requires explicit atol");

    uint64_t scratch = halo_bytes(a);
    agree(v, comm, VERIFY_STORAGE, 0, 0, 0, 0, fit(v, scratch));
    Obj *work = buffer_new(v, (size_t)scratch);
    ResidualNorm error = checked_residual(v, comm, a, data(solution->local), b, NULL,
                                          (double *)work->as.buffer.data, 0);
    tensor_buffer_discard(v, work);

    bool absolute =
        absolute_residual(bnorm, options.relative, options.absolute, options.has_absolute);
    long double denominator = absolute ? 1 : bnorm;
    long double measurement = isfinite(bnorm) ? error.value / denominator : INFINITY;
    long double upper =
        residual_ratio_bound(error.upper, denominator, (size_t)a->rows.total + comm.size);
    return verification_receipt(v, absolute ? VERIFY_ABSOLUTE_L2 : VERIFY_RELATIVE_L2, measurement,
                                upper, absolute ? options.absolute : options.relative, "mpi",
                                comm.size);
}

static bool pcg_certified(VM *v, MpiView comm, const Matrix *a, const double *x, const double *b,
                          double *r, double *halo, long double scale, double tolerance,
                          long double *error) {
    long double allowance = scale * tolerance / (128 * sqrtl((long double)a->rows.total + 1));
    ResidualNorm measured = checked_residual(v, comm, a, x, b, r, halo, allowance);
    *error = measured.value;
    return isfinite(measured.value) && measured.value / scale <= tolerance &&
           residual_ratio_bound(measured.upper, scale, (size_t)a->rows.total + comm.size) <=
               tolerance;
}

static Val solve(VM *v, MpiView comm, const Matrix *a, const Shard *rhs, Val config) {
    SolverOptions options;
    bool valid = solver_options(config, &options) && a && a->rows.total == a->domain.total &&
                 vector_matches(rhs, a->rows.total);
    agree(v, comm, PCG, a ? a->id : 0, 0, 0, 0, valid ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
    agree(v, comm, PCG_OPTIONS, tolerance_bits(options.rtol), tolerance_bits(options.atol),
          options.maxiter, options.block, MPI_ARDA_VALID);
    int n = (int)a->rows.length;
    uint64_t scratch = ((uint64_t)n * (4 + options.block) + a->ghosts + a->sends) * sizeof(double);
    agree(v, comm, PCG_STORAGE, 0, 0, 0, 0, fit(v, scratch + (uint64_t)n * sizeof(double)));
    const double *b = data(rhs->local);
    Obj *out = typed_new(v, DT_F64, 1, &n);
    Obj *work = buffer_new(v, (size_t)scratch);
    double *x = data(out), *r = (double *)work->as.buffer.data;
    double *z = r + n, *p = z + n, *ap = p + n, *halo = ap + n;
    double *blocks = halo + a->ghosts + a->sends;
    memcpy(r, b, (size_t)n * sizeof(double));
    long double bnorm = norm(v, comm, b, (size_t)n), error = bnorm;
    bool absolute = absolute_residual(bnorm, options.rtol, options.atol, true);
    long double scale = absolute ? 1 : bnorm;
    double tolerance = absolute ? options.atol : options.rtol;
    long double target = scale * tolerance;
    const char *reason = "iteration_limit";
    int iterations = 0;
    bool measured = isfinite(bnorm) && error <= target, fresh = true;
    bool converged = measured && pcg_certified(v, comm, a, x, b, r, halo, scale, tolerance, &error);
    long double previous = 0;
    if (!isfinite(bnorm))
        reason = "nonfinite";
    else if (converged)
        reason = "converged";
    else if (!bnorm)
        reason = "stagnation";
    else if (options.block && any(v, comm, !factor_blocks(a, blocks, options.block)))
        reason = "preconditioner_not_spd";
    else {
        for (; iterations < options.maxiter;) {
            bool restarted = fresh;
            precondition(blocks, options.block, r, z, n);
            long double rho = dot(v, comm, r, z, n);
            if (!(rho > 0) || !isfinite(rho)) {
                reason = isfinite(rho) ? "nonpositive_preconditioner" : "nonfinite";
                break;
            }
            long double beta = fresh ? 0 : rho / previous;
            for (int i = 0; i < n; i++)
                p[i] = fresh ? z[i] : (double)(z[i] + beta * p[i]);
            fresh = false;
            multiply(v, comm, a, p, ap, halo, NULL);
            long double curvature = dot(v, comm, p, ap, n);
            if (!(curvature > 0) || !isfinite(curvature)) {
                reason = isfinite(curvature) ? "nonpositive_curvature" : "nonfinite";
                break;
            }
            long double alpha = rho / curvature;
            bool changed = false;
            for (int i = 0; i < n; i++) {
                double next = (double)(x[i] + alpha * p[i]);
                changed |= next != x[i];
                x[i] = next;
                r[i] = (double)(r[i] - alpha * ap[i]);
            }
            iterations++;
            previous = rho;
            measured = false;
            error = norm(v, comm, r, (size_t)n);
            if (!isfinite(error)) {
                reason = "nonfinite";
                break;
            }
            if (error <= target) {
                measured = true;
                converged = pcg_certified(v, comm, a, x, b, r, halo, scale, tolerance, &error);
                if (converged) {
                    reason = "converged";
                    break;
                }
                if (restarted && !any(v, comm, changed)) {
                    reason = "stagnation";
                    break;
                }
                fresh = true;
            }
        }
        if (!measured)
            converged = pcg_certified(v, comm, a, x, b, r, halo, scale, tolerance, &error);
        if (converged)
            reason = "converged";
        else if (!isfinite(error))
            reason = "nonfinite";
        else if (error <= target) {
            reason = "stagnation";
        }
    }
    tensor_buffer_discard(v, work);
    Obj *report = newobj(v, O_MAP);
    field(v, report, "x", objval(shard(v, comm, a->rows, -1, out)));
    field(v, report, "converged", boolean(converged));
    field(v, report, "reason", objval(string(v, reason)));
    field(v, report, "iterations", integer(iterations));
    field(v, report, "residual_norm", number((double)error));
    field(v, report, "relative_residual", bnorm > 0 ? number((double)(error / bnorm)) : nil());
    return objval(report);
}

typedef struct {
    int rank, size, leader, nodes;
    int64_t workspace;
} NodeLayout;

static NodeLayout node_layout(VM *v, MpiView comm, int64_t workspace) {
    MPI_Comm shared;
    mpi_checked(
        v, MPI_Comm_split_type(comm.comm, MPI_COMM_TYPE_SHARED, comm.rank, MPI_INFO_NULL, &shared),
        "MPI shared-memory grouping");
    NodeLayout layout;
    mpi_checked(v, MPI_Comm_rank(shared, &layout.rank), "MPI node rank");
    mpi_checked(v, MPI_Comm_size(shared, &layout.size), "MPI ranks on node");
    mpi_checked(v, MPI_Allreduce(&comm.rank, &layout.leader, 1, MPI_INT, MPI_MIN, shared),
                "MPI node leader");
    mpi_checked(v, MPI_Allreduce(&workspace, &layout.workspace, 1, MPI_INT64_T, MPI_SUM, shared),
                "MPI node workspace");
    mpi_checked(v, MPI_Comm_free(&shared), "MPI shared-memory communicator release");
    int leader = layout.rank == 0;
    mpi_checked(v, MPI_Allreduce(&leader, &layout.nodes, 1, MPI_INT, MPI_SUM, comm.comm),
                "MPI shared-memory groups");
    return layout;
}

static Val topology(VM *v, MpiView comm) {
    agree(v, comm, TOPOLOGY, 0, 0, 0, 0, MPI_ARDA_VALID);
    NodeLayout node = node_layout(v, comm, 0);
    Obj *report = newobj(v, O_MAP);
    field(v, report, "source", objval(string(v, "observed")));
    field(v, report, "rank", integer(comm.rank));
    field(v, report, "ranks", integer(comm.size));
    field(v, report, "node_rank", integer(node.rank));
    field(v, report, "ranks_on_node", integer(node.size));
    field(v, report, "node_leader", integer(node.leader));
    field(v, report, "nodes", integer(node.nodes));
    field(v, report, "threads_per_rank", integer(1));
    field(v, report, "cpu", compute_topology(v));
    return objval(report);
}

typedef struct {
    int64_t global_send, global_nnz, peak_nnz;
    int send_peers, receive_peers;
} Traffic;

static Traffic traffic(VM *v, MpiView comm, const Matrix *a) {
    int64_t local[] = {(int64_t)a->sends * sizeof(double), a->nnz}, global[2];
    mpi_checked(v, MPI_Allreduce(local, global, 2, MPI_INT64_T, MPI_SUM, comm.comm),
                "MPI planned halo totals");
    Traffic t = {.global_send = global[0], .global_nnz = global[1]};
    mpi_checked(v, MPI_Allreduce(&local[1], &t.peak_nnz, 1, MPI_INT64_T, MPI_MAX, comm.comm),
                "MPI largest CSR shard");
    for (int peer = 0; peer < comm.size; peer++) {
        t.send_peers += a->give[peer] != 0;
        t.receive_peers += a->want[peer] != 0;
    }
    return t;
}

static Val communication(VM *v, MpiView comm, const Matrix *a, Traffic t) {
    Obj *report = newobj(v, O_MAP);
    field(v, report, "source", objval(string(v, "planned_payload")));
    field(v, report, "send_bytes", integer((int64_t)a->sends * sizeof(double)));
    field(v, report, "receive_bytes", integer((int64_t)a->ghosts * sizeof(double)));
    field(v, report, "global_send_bytes", integer(t.global_send));
    field(v, report, "send_peers", integer(t.send_peers));
    field(v, report, "receive_peers", integer(t.receive_peers));
    field(v, report, "local_nnz", integer(a->nnz));
    field(v, report, "global_nnz", integer(t.global_nnz));
    field(v, report, "peak_nnz", integer(t.peak_nnz));
    field(v, report, "nnz_balance",
          t.peak_nnz ? number((double)t.global_nnz / comm.size / t.peak_nnz) : nil());
    return objval(report);
}

static bool budget_limits(Val config, int64_t *rank, int64_t *node) {
    *rank = *node = INT64_MAX;
    if (config.t == V_NIL)
        return true;
    if (!isobj(config, O_MAP))
        return false;
    const Table *table = &config.o->as.map.tab;
    for (int i = 0; i < table->cap; i++) {
        const Entry *entry = &table->a[i];
        if (!entry->key)
            continue;
        if (entry->val.t != V_INT || entry->val.i < 0)
            return false;
        if (!strcmp(entry->key, "rank_bytes"))
            *rank = entry->val.i;
        else if (!strcmp(entry->key, "node_bytes"))
            *node = entry->val.i;
        else
            return false;
    }
    return true;
}

static void local_spmv(const Matrix *a, const double *x, double *y) {
    for (int row = 0; row < a->rows.length; row++) {
        long double sum = 0;
        for (int i = a->offsets[row]; i < a->offsets[row + 1]; i++)
            sum += (long double)a->values[i] * x[a->columns[i]];
        y[row] = (double)sum;
    }
}

static Val planned_spmv(VM *v, MpiView comm, int op, const Matrix *a, const Shard *x, Val config) {
    int64_t rank_limit, node_limit;
    bool valid = budget_limits(config, &rank_limit, &node_limit) && a &&
                 (op == PLAN_SPMV || vector_matches(x, a->domain.total));
    agree(v, comm, op, a ? a->id : 0, rank_limit, node_limit, 0,
          valid ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
    uint64_t scratch = halo_bytes(a),
             required = scratch + (uint64_t)a->rows.length * sizeof(double);
    NodeLayout node = node_layout(v, comm, (int64_t)required);
    bool fits = fit(v, required) == MPI_ARDA_VALID && required <= (uint64_t)rank_limit &&
                node.workspace <= node_limit;
    int error =
        mpi_preflight(v, comm, DIST_BASE + op, 0, 0, 0, 0, fits ? MPI_ARDA_VALID : MPI_ARDA_BUDGET);
    if (op == RUN_SPMV)
        mpi_validate(v, error);
    Traffic t = traffic(v, comm, a);
    Obj *report = newobj(v, O_MAP);
    field(v, report, "source", objval(string(v, op == PLAN_SPMV ? "estimated" : "measured")));
    field(v, report, "path", objval(string(v, t.global_send ? "distributed" : "local")));
    field(v, report, "fits", boolean(!error));
    field(v, report, "rank_workspace_bytes", integer((int64_t)required));
    field(v, report, "node_workspace_bytes", integer(node.workspace));
    field(v, report, "ranks_on_node", integer(node.size));
    field(v, report, "nodes", integer(node.nodes));
    field(v, report, "threads_per_rank", integer(1));
    field(v, report, "communication", communication(v, comm, a, t));
    if (op == RUN_SPMV) {
        int n = (int)a->rows.length;
        Obj *out = typed_new(v, DT_F64, 1, &n);
        double begin = MPI_Wtime(), wait = 0;
        if (t.global_send) {
            Obj *temp = buffer_new(v, (size_t)scratch);
            multiply(v, comm, a, data(x->local), data(out), (double *)temp->as.buffer.data, &wait);
            tensor_buffer_discard(v, temp);
        } else
            local_spmv(a, data(x->local), data(out));
        double durations[] = {MPI_Wtime() - begin, wait}, maximum[2];
        mpi_checked(v, MPI_Allreduce(durations, maximum, 2, MPI_DOUBLE, MPI_MAX, comm.comm),
                    "MPI SpMV run timings");
        field(v, report, "seconds", number(maximum[0]));
        field(v, report, "halo_wait_seconds", number(maximum[1]));
        field(v, report, "x", objval(shard(v, comm, a->rows, -1, out)));
    }
    return objval(report);
}

static double ring_time(VM *v, MpiView comm, MPI_Comm channel, int bytes, int repeats) {
    unsigned char send[4096] = {0}, receive[4096];
    int next = (comm.rank + 1) % comm.size, prev = comm.rank ? comm.rank - 1 : comm.size - 1;
    mpi_checked(v, MPI_Barrier(channel), "MPI profile start");
    double begin = MPI_Wtime();
    for (int i = 0; i < repeats; i++)
        mpi_checked(v,
                    MPI_Sendrecv(send, bytes, MPI_BYTE, next, 0, receive, bytes, MPI_BYTE, prev, 0,
                                 channel, MPI_STATUS_IGNORE),
                    "MPI profile ring");
    double local = (MPI_Wtime() - begin) / repeats, peak;
    mpi_checked(v, MPI_Allreduce(&local, &peak, 1, MPI_DOUBLE, MPI_MAX, channel),
                "MPI profile timings");
    return peak;
}

static Val profile(VM *v, MpiView comm, Val requested) {
    int64_t repeats = requested.t == V_NIL ? 64 : dimension(requested);
    agree(v, comm, PROFILE, repeats, 0, 0, 0,
          repeats >= 1 && repeats <= 10000 ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
    Obj *result = newobj(v, O_MAP);
    field(v, result, "source", objval(string(v, comm.size > 1 ? "measured" : "unavailable")));
    field(v, result, "ranks", integer(comm.size));
    if (comm.size > 1) {
        MPI_Comm channel;
        mpi_checked(v, MPI_Comm_dup(comm.comm, &channel), "MPI profile channel");
        ring_time(v, comm, channel, 4096, 4);
        double empty = ring_time(v, comm, channel, 0, (int)repeats);
        double full = ring_time(v, comm, channel, 4096, (int)repeats);
        mpi_checked(v, MPI_Comm_free(&channel), "MPI profile channel release");
        field(v, result, "repeats", integer(repeats));
        field(v, result, "payload_bytes", integer(4096));
        field(v, result, "empty_seconds", number(empty));
        field(v, result, "payload_seconds", number(full));
        field(v, result, "estimated_bytes_per_second",
              full > empty ? number(4096.0 / (full - empty)) : nil());
    }
    return objval(result);
}

static Val describe(VM *v, Val object) {
    Obj *map = newobj(v, O_MAP);
    if (isobj(object, O_DIST_SHARD)) {
        const Shard *s = (const Shard *)(object.o + 1);
        partition_fields(v, map, s->rows);
        field(v, map, "global_columns", s->columns < 0 ? nil() : integer(s->columns));
        Obj *shape = list(v);
        append(v, shape, integer(s->rows.total));
        for (int axis = 1; axis < s->local->as.tensor.rank; axis++)
            append(v, shape, integer(s->local->as.tensor.shape[axis]));
        field(v, map, "global_shape", objval(shape));
    } else if (isobj(object, O_DIST_MATRIX)) {
        const Matrix *a = (const Matrix *)(object.o + 1);
        partition_fields(v, map, a->rows);
        field(v, map, "global_columns", integer(a->domain.total));
        field(v, map, "nnz", integer(a->nnz));
        field(v, map, "ghosts", integer(a->ghosts));
        field(v, map, "sent_values", integer(a->sends));
    } else
        vmerror_kind(v, "type", "expected a distributed object");
    return objval(map);
}

void dist_trace(VM *v, Obj *object) {
    if (object->type == O_DIST_SHARD) {
        const Shard *s = (const Shard *)(object + 1);
        markobj(v, s->comm);
        markobj(v, s->local);
    } else {
        const Matrix *a = (const Matrix *)(object + 1);
        markobj(v, a->comm);
        markobj(v, a->storage);
        markobj(v, a->halo);
    }
}
#else
void dist_trace(VM *v, Obj *object) {
    (void)v;
    (void)object;
}
#endif

Val dist_call(VM *v, int id, int argc, Val *a) {
    static const int arities[] = {0, 2, 3, 4, 6, 3, 1, 1, 2, 2, 3, 3,
                                  3, 3, 2, 1, 2, 1, 3, 3, 2, 3, 1, 4};
    _Static_assert(sizeof arities / sizeof *arities == sizeof names / sizeof *names,
                   "dist arities");
    int op = id - DIST_BASE;
    bool optional = op == PCG || op == CHECKPOINT || op == RESTART || op == SCALING ||
                    op == EFFICIENCY || op == PLAN_SPMV || op == RUN_SPMV || op == PROFILE ||
                    op == VERIFY;
    if (op < AVAILABLE || op > VERIFY || argc < arities[op] || argc > arities[op] + optional)
        vmerror_kind(v, "arity", "invalid dist argument count");
    Val config = optional && argc > arities[op] ? a[argc - 1] : nil();
    if (op == SCALING || op == EFFICIENCY)
        return scaling(v, op, a, config);
#ifdef ARDA_MPI
    if (op == AVAILABLE)
        return boolean(true);
    if (op == INFO || op == GET_PARTITION)
        return describe(v, a[0]);
    if (op == LOCAL) {
        if (!isobj(a[0], O_DIST_SHARD))
            vmerror_kind(v, "type", "expected a distributed dense shard");
        return objval(((const Shard *)(a[0].o + 1))->local);
    }
    MpiView comm = mpi_view(v, a[0]);
    switch (op) {
    case PARTITION: {
        Partition p = dist_partition(dimension(a[1]), comm.rank, comm.size);
        if (p.total < 0)
            vmerror_kind(v, "domain", "global row count must be nonnegative Int64");
        Obj *map = newobj(v, O_MAP);
        partition_fields(v, map, p);
        return objval(map);
    }
    case TENSOR:
        return make_tensor_shard(v, comm, a[1], a[2]);
    case VECTOR:
    case DENSE:
        return make_shard(v, comm, op, a);
    case CSR:
    case POISSON:
        return make_matrix(v, comm, op, a);
    case SUM:
    case NORM:
        return reduce_shard(v, comm, op, get_shard(a[1], comm));
    case SPMV:
        return spmv(v, comm, get_matrix(a[1], comm), get_shard(a[2], comm));
    case PCG:
        return solve(v, comm, get_matrix(a[1], comm), get_shard(a[2], comm), config);
    case VERIFY:
        return verify(v, comm, get_matrix(a[1], comm), get_shard(a[2], comm), get_shard(a[3], comm),
                      config);
    case CHECKPOINT: {
        const Shard *s = get_shard(a[2], comm);
        uint64_t bytes = dist_checkpoint(v, comm, id, a[1], config, s ? s->rows : (Partition){0},
                                         s ? &s->local->as.tensor : NULL);
        return integer((int64_t)bytes);
    }
    case RESTART: {
        Partition rows;
        Obj *tile = dist_restart(v, comm, id, a[1], config, &rows);
        const TypedTensor *t = &tile->as.tensor;
        return objval(shard(v, comm, rows, t->rank > 1 ? t->shape[1] : -1, tile));
    }
    case TOPOLOGY:
        return topology(v, comm);
    case COMMUNICATION: {
        const Matrix *matrix = get_matrix(a[1], comm);
        agree(v, comm, op, matrix ? matrix->id : 0, 0, 0, 0,
              matrix ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
        return communication(v, comm, matrix, traffic(v, comm, matrix));
    }
    case PLAN_SPMV:
    case RUN_SPMV:
        return planned_spmv(v, comm, op, get_matrix(a[1], comm),
                            op == RUN_SPMV ? get_shard(a[2], comm) : NULL, config);
    case PROFILE:
        return profile(v, comm, config);
    default:
        break;
    }
#else
    (void)a;
    if (op == AVAILABLE)
        return boolean(false);
#endif
    vmerror_kind(v, "backend", "distributed operations require MPI=1");
}
