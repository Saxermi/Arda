#include "dist.h"
#include "mpi_runtime.h"
#include "typed_tensor.h"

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
    TENSOR_SHAPE,
    HALO_STORAGE,
    HALO_COUNTS,
    HALO_VALIDATE,
    PCG_OPTIONS,
    PCG_STORAGE
};
static const char *const names[] = {"available", "partition", "vector", "dense", "csr",
                                    "poisson",   "local",     "info",   "sum",   "norm",
                                    "spmv",      "pcg",       "tensor"};

const char *dist_name(int id) {
    int method = id - DIST_BASE;
    return method >= 0 && (size_t)method < sizeof names / sizeof *names ? names[method] : NULL;
}

Obj *dist_module(VM *v) {
    return named_native_module(v, "dist", names, sizeof names / sizeof *names, DIST_BASE);
}

#ifdef ARDA_MPI
typedef struct {
    int64_t total, start;
    int64_t length;
} Partition;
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

static void field(VM *v, Obj *map, const char *name, Val value) {
    tableset(v, map, &map->as.map.tab, name, value);
}

static void agree(VM *v, MpiView comm, int op, int64_t a, int64_t b, int64_t c, int64_t d,
                  int error) {
    mpi_agree(v, comm, DIST_BASE + op, a, b, c, d, error);
}

static int64_t dimension(Val value) {
    return value.t == V_INT && value.i >= 0 ? value.i : -1;
}

static Partition divide(int64_t total, int rank, int ranks) {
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
    Partition p = divide(dimension(a[1]), comm.rank, comm.size);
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
        rows = divide(dimension(dims[0]), comm.rank, comm.size);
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

static bool csr_input(Partition rows, int64_t columns, const Val *a, int *count) {
    if (!isobj(a[3], O_LIST) || !isobj(a[4], O_LIST) || !isobj(a[5], O_LIST))
        return false;
    const Obj *offsets = a[3].o, *indices = a[4].o, *values = a[5].o;
    int nnz = indices->as.list.n;
    if (values->as.list.n != nnz || offsets->as.list.n != rows.length + 1 ||
        (unsigned)nnz > ARDA_MAX_ELEMENTS)
        return false;
    int64_t start = dimension(offsets->as.list.a[0]);
    if (start != 0)
        return false;
    for (int row = 0; row < rows.length; row++) {
        int64_t end = dimension(offsets->as.list.a[row + 1]), previous = -1;
        if (end < start || end > nnz)
            return false;
        for (int64_t i = start; i < end; i++) {
            int64_t column = dimension(indices->as.list.a[i]);
            Val value = values->as.list.a[i];
            if (column <= previous || column >= columns ||
                (value.t != V_INT && (value.t != V_NUM || !isfinite(value.n))))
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
                     .rows = divide(rows, comm.rank, comm.size),
                     .domain = divide(columns, comm.rank, comm.size)};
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
        } else if (csr_input(matrix.rows, columns, a, &matrix.nnz))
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
            matrix.offsets[i] = (int)a[3].o->as.list.a[i].i;
        for (int i = 0; i < matrix.nnz; i++) {
            indices[i] = a[4].o->as.list.a[i].i;
            matrix.values[i] = asnum(v, a[5].o->as.list.a[i]);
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

static void multiply(VM *v, MpiView comm, const Matrix *a, const double *x, double *y,
                     double *halo) {
    double *send = halo + a->ghosts;
    for (int i = 0; i < a->sends; i++)
        send[i] = x[a->send_index[i]];
    // The scratch arrays survive until the request completes. Local rows can
    // be computed in flight when they have no ghost dependencies.
    MPI_Request request = MPI_REQUEST_NULL;
    int status = MPI_Ialltoallv(send, a->give, a->give_offset, MPI_DOUBLE, halo, a->want,
                                a->want_offset, MPI_DOUBLE, comm.comm, &request);
    if (status != MPI_SUCCESS && request != MPI_REQUEST_NULL) {
        MPI_Abort(comm.comm, status);
        _Exit(1);
    }
    mpi_checked(v, status, "MPI halo values");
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
    status = MPI_Wait(&request, MPI_STATUS_IGNORE);
    if (status != MPI_SUCCESS && request != MPI_REQUEST_NULL) {
        // A live collective cannot be cancelled or have its scratch freed.
        MPI_Abort(comm.comm, status);
        _Exit(1);
    }
    mpi_checked(v, status, "MPI halo completion");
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

static Val spmv(VM *v, MpiView comm, const Matrix *a, const Shard *x) {
    int error = MPI_ARDA_ARGUMENT;
    uint64_t scratch = 0;
    if (a && vector_matches(x, a->domain.total)) {
        scratch = ((uint64_t)a->ghosts + a->sends) * sizeof(double);
        error = fit(v, scratch + (uint64_t)a->rows.length * sizeof(double));
    }
    agree(v, comm, SPMV, a ? a->id : 0, 0, 0, 0, error);
    int n = (int)a->rows.length;
    Obj *out = typed_new(v, DT_F64, 1, &n), *temp = buffer_new(v, (size_t)scratch);
    multiply(v, comm, a, data(x->local), data(out), (double *)temp->as.buffer.data);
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

static long double residual(VM *v, MpiView comm, const Matrix *a, const double *x, const double *b,
                            double *r, double *halo) {
    multiply(v, comm, a, x, r, halo);
    for (int i = 0; i < a->rows.length; i++)
        r[i] = b[i] - r[i];
    return norm(v, comm, r, (size_t)a->rows.length);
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
    long double target = fmaxl(options.atol, (long double)options.rtol * bnorm);
    const char *reason = "iteration_limit";
    int iterations = 0;
    bool converged = false, fresh = true;
    long double previous = 0;
    if (!isfinite(bnorm))
        reason = "nonfinite";
    else if (error <= target) {
        converged = true;
        reason = "converged";
    } else if (options.block && any(v, comm, !factor_blocks(a, blocks, options.block)))
        reason = "preconditioner_not_spd";
    else {
        for (; iterations < options.maxiter;) {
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
            multiply(v, comm, a, p, ap, halo);
            long double curvature = dot(v, comm, p, ap, n);
            if (!(curvature > 0) || !isfinite(curvature)) {
                reason = isfinite(curvature) ? "nonpositive_curvature" : "nonfinite";
                break;
            }
            long double alpha = rho / curvature;
            for (int i = 0; i < n; i++) {
                x[i] = (double)(x[i] + alpha * p[i]);
                r[i] = (double)(r[i] - alpha * ap[i]);
            }
            iterations++;
            previous = rho;
            error = norm(v, comm, r, (size_t)n);
            if (!isfinite(error)) {
                reason = "nonfinite";
                break;
            }
            if (error <= target) {
                error = residual(v, comm, a, x, b, r, halo);
                if (error <= target) {
                    converged = true;
                    reason = "converged";
                    break;
                }
                fresh = true;
            }
        }
        if (!converged) {
            error = residual(v, comm, a, x, b, r, halo);
            if (error <= target) {
                converged = true;
                reason = "converged";
            }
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
    static const int arities[] = {0, 2, 3, 4, 6, 3, 1, 1, 2, 2, 3, 3, 3};
    _Static_assert(sizeof arities / sizeof *arities == sizeof names / sizeof *names,
                   "dist arities");
    int op = id - DIST_BASE;
    if (op < AVAILABLE || op > TENSOR || argc < arities[op] || argc > arities[op] + (op == PCG))
        vmerror_kind(v, "arity", "invalid dist argument count");
#ifdef ARDA_MPI
    if (op == AVAILABLE)
        return boolean(true);
    if (op == INFO)
        return describe(v, a[0]);
    if (op == LOCAL) {
        if (!isobj(a[0], O_DIST_SHARD))
            vmerror_kind(v, "type", "expected a distributed dense shard");
        return objval(((const Shard *)(a[0].o + 1))->local);
    }
    MpiView comm = mpi_view(v, a[0]);
    switch (op) {
    case PARTITION: {
        Partition p = divide(dimension(a[1]), comm.rank, comm.size);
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
        return solve(v, comm, get_matrix(a[1], comm), get_shard(a[2], comm),
                     argc == 4 ? a[3] : nil());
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
