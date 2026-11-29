#include "mpi_runtime.h"
#include "typed_tensor.h"

enum {
    AVAILABLE,
    INIT,
    RANK,
    SIZE,
    SEND,
    RECV,
    ISEND,
    IRECV,
    WAIT,
    BROADCAST,
    SCATTER,
    GATHER,
    REDUCE,
    ALLREDUCE,
    BARRIER,
    SPLIT,
    CLOSE,
    TEST,
    DUPLICATE,
    GROUP,
    MPI_CALL_COUNT
};
static const char *const names[] = {"available", "init",   "rank",   "size",      "send",
                                    "recv",      "isend",  "irecv",  "wait",      "broadcast",
                                    "scatter",   "gather", "reduce", "allreduce", "barrier",
                                    "split",     "close",  "test",   "duplicate", "group"};
_Static_assert(sizeof names / sizeof *names == MPI_CALL_COUNT, "MPI dispatch count");

Obj *mpi_module(VM *v) {
    return named_native_module(v, "mpi", names, MPI_CALL_COUNT, MPI_BASE);
}

#ifdef ARDA_MPI
#include <mpi.h>

enum { MAX_COMMS = 128, MAX_REQUESTS = 1024 };
enum { SCALAR_I64, SCALAR_F64, VECTOR_F64 };
enum { OP_SUM, OP_MIN, OP_MAX };
enum {
    VALID = MPI_ARDA_VALID,
    BAD_ARGUMENT = MPI_ARDA_ARGUMENT,
    BUDGET = MPI_ARDA_BUDGET,
    PENDING = MPI_ARDA_STATE,
    OVERFLOW = MPI_ARDA_OVERFLOW
};

typedef struct {
    MPI_Comm handle;
    Obj *next;
    int rank, size, pending;
    int64_t plans;
} Communicator;

typedef struct {
    MPI_Request handle;
    Obj *next, *prev, *comm, *vector;
    int count;
    bool receive, active, failed;
} Request;

struct ArdaMPI {
    Obj *world, *comms, *requests;
    int comm_count, request_count, tag_bound;
};

typedef struct {
    TypedTensor tensor;
    int count, kind;
    union {
        int64_t integer;
        double number;
    } scalar;
} Payload;

static Communicator *comm_data(Obj *o) {
    return (Communicator *)(o + 1);
}

static Request *req_data(Obj *o) {
    return (Request *)(o + 1);
}

void mpi_checked(VM *v, int status, const char *operation) {
    if (status != MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING];
        int length;
        if (MPI_Error_string(status, message, &length) == MPI_SUCCESS)
            vmerror_kind(v, "mpi", "%s: %.*s", operation, length, message);
        vmerror_kind(v, "mpi", "%s failed (%d)", operation, status);
    }
}

static struct ArdaMPI *session(VM *v) {
    if (!v->mpi)
        vmerror_kind(v, "mpi_state", "call mpi.init in a standalone script first");
    return v->mpi;
}

static Obj *comm_object(VM *v, Val value) {
    session(v);
    if (!isobj(value, O_MPI_COMM))
        vmerror_kind(v, "type", "expected an MPI communicator");
    if (comm_data(value.o)->handle == MPI_COMM_NULL)
        vmerror_kind(v, "mpi_state", "MPI communicator is closed");
    return value.o;
}

MpiView mpi_view(VM *v, Val value) {
    Obj *object = comm_object(v, value);
    Communicator *c = comm_data(object);
    return (MpiView){object, c->handle, c->rank, c->size};
}

int64_t mpi_next_plan(VM *v, MpiView view) {
    Communicator *c = comm_data(view.object);
    if (c->plans == INT64_MAX)
        vmerror_kind(v, "limit", "MPI plan identifiers exhausted");
    return ++c->plans;
}

static Obj *new_comm(VM *v, MPI_Comm handle) {
    mpi_checked(v, MPI_Comm_set_errhandler(handle, MPI_ERRORS_RETURN),
                "MPI communicator error handler");
    Obj *object = newobj_extra(v, O_MPI_COMM, sizeof(Communicator));
    Communicator *c = comm_data(object);
    *c = (Communicator){.handle = handle};
    mpi_checked(v, MPI_Comm_rank(handle, &c->rank), "MPI_Comm_rank");
    mpi_checked(v, MPI_Comm_size(handle, &c->size), "MPI_Comm_size");
    c->next = v->mpi->comms;
    v->mpi->comms = object;
    v->mpi->comm_count++;
    barrier(v, NULL, objval(object));
    return object;
}

static Val init(VM *v) {
    if (v->mpi && !v->mpi->world)
        vmerror_kind(v, "mpi_state", "MPI initialization did not complete");
    if (v->mpi)
        return objval(v->mpi->world);
    if (!v->mpi_allowed)
        vmerror_kind(v, "mpi_state",
                     "MPI initialization is available in standalone file execution");
    int initialized, finalized, provided;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized || finalized)
        vmerror_kind(v, "mpi_state", "MPI is already owned or finalized");
    struct ArdaMPI *state = calloc(1, sizeof *state);
    if (!state)
        vmerror_kind(v, "allocation", "cannot allocate MPI state");
    int status = MPI_Init_thread(NULL, NULL, MPI_THREAD_FUNNELED, &provided);
    if (status != MPI_SUCCESS) {
        free(state);
        vmerror_kind(v, "mpi", "MPI_Init_thread failed (%d)", status);
    }
    v->mpi = state;
    if (provided < MPI_THREAD_FUNNELED)
        vmerror_kind(v, "backend", "MPI_THREAD_FUNNELED unavailable");
    mpi_checked(v, MPI_Comm_set_errhandler(MPI_COMM_SELF, MPI_ERRORS_RETURN),
                "MPI self error handler");
    int *bound, found;
    mpi_checked(v, MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &bound, &found), "MPI tag bound");
    state->tag_bound = found ? *bound : 32767;
    state->world = new_comm(v, MPI_COMM_WORLD);
    return objval(state->world);
}

static bool bounded(Val arg, int low, int high, int *out) {
    if (arg.t != V_INT || arg.i < low || arg.i > high)
        return false;
    *out = (int)arg.i;
    return true;
}

static bool vector(VM *v, Val value, Payload *out) {
    if (!isobj(value, O_TYPED_TENSOR) && !isobj(value, O_ARRAY))
        return false;
    TypedTensor t = typed_tensor(v, value);
    if (t.dtype != DT_F64 || t.rank != 1 || t.n > ARDA_MAX_ELEMENTS || !typed_contiguous(&t))
        return false;
    *out = (Payload){.tensor = t, .count = (int)t.n, .kind = VECTOR_F64};
    return true;
}

static bool payload(VM *v, Val arg, Payload *out) {
    if (arg.t == V_INT) {
        *out = (Payload){.count = 1, .kind = SCALAR_I64, .scalar.integer = arg.i};
        return true;
    }
    if (arg.t == V_NUM) {
        *out = (Payload){.count = 1, .kind = SCALAR_F64, .scalar.number = arg.n};
        return true;
    }
    return vector(v, arg, out);
}

static void *data(const TypedTensor *t) {
    return typed_element(t, (ptrdiff_t)t->offset);
}

static bool space(VM *v, int count) {
    return (size_t)count * sizeof(double) <= tensor_memory_available(v);
}

static Obj *allocate(VM *v, int count) {
    return typed_new(v, DT_F64, 1, &count);
}

static bool count_matches(MPI_Status *status, int expected) {
    int count;
    return MPI_Get_count(status, MPI_DOUBLE, &count) == MPI_SUCCESS && count == expected;
}

static void link_request(VM *v, Obj *o) {
    Request *r = req_data(o);
    Obj *next = v->mpi->requests;
    r->next = next;
    if (next)
        req_data(next)->prev = o;
    v->mpi->requests = o;
    v->mpi->request_count++;
    comm_data(r->comm)->pending++;
    r->active = true;
    barrier(v, NULL, objval(o));
}

static void unlink_request(VM *v, Request *r) {
    if (r->prev)
        req_data(r->prev)->next = r->next;
    else
        v->mpi->requests = r->next;
    if (r->next)
        req_data(r->next)->prev = r->prev;
    v->mpi->request_count--;
    comm_data(r->comm)->pending--;
    r->next = r->prev = r->comm = NULL;
    r->active = false;
}

static Val message(VM *v, int method, Obj *comm, int argc, Val *a) {
    Communicator *c = comm_data(comm);
    bool receiving = method == RECV || method == IRECV;
    bool async = method == ISEND || method == IRECV;
    Payload p = {0};
    int peer, tag = 0;
    if (!bounded(a[2], 0, c->size - 1, &peer) ||
        (argc == 4 && !bounded(a[3], 0, v->mpi->tag_bound, &tag)) ||
        (receiving ? !bounded(a[1], 0, ARDA_MAX_ELEMENTS, &p.count) : !vector(v, a[1], &p)))
        vmerror_kind(v, "mpi_argument", "invalid MPI peer, tag or Float64 vector/count");
    if (async && v->mpi->request_count == MAX_REQUESTS)
        vmerror_kind(v, "limit", "too many pending MPI requests");
    if (method == SEND) {
        mpi_checked(v, MPI_Send(data(&p.tensor), p.count, MPI_DOUBLE, peer, tag, c->handle),
                    "MPI_Send");
        return nil();
    }
    if (!space(v, p.count))
        vmerror_kind(v, "memory_budget", "MPI message exceeds the local tensor budget");
    Obj *buf = allocate(v, p.count);
    void *storage = data(&buf->as.tensor);
    if (method == RECV) {
        MPI_Status status;
        int result = MPI_Recv(storage, p.count, MPI_DOUBLE, peer, tag, c->handle, &status);
        bool valid = result == MPI_SUCCESS && count_matches(&status, p.count);
        if (!valid)
            tensor_buffer_discard(v, buf->as.tensor.buffer);
        mpi_checked(v, result, "MPI_Recv");
        if (!valid)
            vmerror_kind(v, "mpi_count", "received element count differs from the requested count");
        return objval(buf);
    }
    if (!receiving && p.count)
        memcpy(storage, data(&p.tensor), (size_t)p.count * sizeof(double));
    Obj *object = newobj_extra(v, O_MPI_REQUEST, sizeof(Request));
    Request *r = req_data(object);
    *r = (Request){.handle = MPI_REQUEST_NULL,
                   .comm = comm,
                   .vector = buf,
                   .count = p.count,
                   .receive = receiving};
    barrier(v, object, objval(comm));
    barrier(v, object, objval(buf));
    int result = receiving
                     ? MPI_Irecv(storage, p.count, MPI_DOUBLE, peer, tag, c->handle, &r->handle)
                     : MPI_Isend(storage, p.count, MPI_DOUBLE, peer, tag, c->handle, &r->handle);
    if (result == MPI_SUCCESS || r->handle != MPI_REQUEST_NULL)
        link_request(v, object);
    else
        tensor_buffer_discard(v, buf->as.tensor.buffer);
    mpi_checked(v, result, receiving ? "MPI_Irecv" : "MPI_Isend");
    return objval(object);
}

static Val finish_request(VM *v, Val value, bool poll) {
    session(v);
    if (!isobj(value, O_MPI_REQUEST))
        vmerror_kind(v, "type", "expected an MPI request");
    Request *r = req_data(value.o);
    if (r->active) {
        MPI_Status status;
        int complete;
        int result =
            poll ? MPI_Test(&r->handle, &complete, &status) : MPI_Wait(&r->handle, &status);
        if (r->handle == MPI_REQUEST_NULL) {
            unlink_request(v, r);
            r->failed = result != MPI_SUCCESS || (r->receive && !count_matches(&status, r->count));
            if (!r->receive || r->failed) {
                tensor_buffer_discard(v, r->vector->as.tensor.buffer);
                r->vector = NULL;
            }
        }
        mpi_checked(v, result, poll ? "MPI_Test" : "MPI_Wait");
    }
    if (r->failed)
        vmerror_kind(v, "mpi_count", "MPI receive failed or returned a different element count");
    Val result = r->vector && !r->active ? objval(r->vector) : nil();
    if (!poll)
        return result;
    Obj *report = newobj(v, O_MAP);
    tableset(v, report, &report->as.map.tab, "complete", boolean(!r->active));
    tableset(v, report, &report->as.map.tab, "value", result);
    return objval(report);
}

/* All language collectives share one fixed preflight signature on a given
 * communicator. Peers see validation errors before any payload collective. */
int mpi_preflight(VM *v, MpiView view, int method, int64_t kind, int64_t count, int64_t root,
                  int64_t op, int error) {
    int64_t args[] = {method, kind, count, root, op, ~method, ~kind, ~count, ~root, ~op, error};
    int64_t result[sizeof args / sizeof *args];
    mpi_checked(v,
                MPI_Allreduce(args, result, (int)(sizeof args / sizeof *args), MPI_INT64_T, MPI_MAX,
                              view.comm),
                "MPI collective preflight");
    if (result[10])
        return (int)result[10];
    for (int i = 0; i < 5; i++)
        if (result[i] != ~result[i + 5])
            return MPI_ARDA_MISMATCH;
    return VALID;
}

void mpi_validate(VM *v, int error) {
    if (error == OVERFLOW)
        vmerror_kind(v, "overflow", "MPI Int64 sum is out of range");
    if (error == PENDING)
        vmerror_kind(v, "mpi_state", "invalid communicator state for collective");
    if (error == BUDGET)
        vmerror_kind(v, "memory_budget", "at least one rank cannot allocate its collective result");
    if (error == BAD_ARGUMENT)
        vmerror_kind(v, "mpi_argument", "at least one rank supplied invalid collective arguments");
    if (error == MPI_ARDA_MISMATCH)
        vmerror_kind(v, "mpi_mismatch", "collective arguments differ across ranks");
}

void mpi_agree(VM *v, MpiView view, int method, int64_t kind, int64_t count, int64_t root,
               int64_t op, int error) {
    mpi_validate(v, mpi_preflight(v, view, method, kind, count, root, op, error));
}

static void agree(VM *v, Communicator *c, int method, int kind, int count, int root, int op,
                  int error) {
    mpi_agree(v, (MpiView){.comm = c->handle}, method, kind, count, root, op, error);
}

static int operation(Val value) {
    if (!isobj(value, O_STRING))
        return -1;
    const char *name = value.o->as.str.s;
    return !strcmp(name, "sum")   ? OP_SUM
           : !strcmp(name, "min") ? OP_MIN
           : !strcmp(name, "max") ? OP_MAX
                                  : -1;
}

static Val sum_integer(VM *v, Communicator *c, int64_t value, int root, bool every) {
    /* Each limb sum fits signed 64 bits for an MPI int-sized communicator. */
    const int64_t base = INT64_C(1) << 32;
    int64_t parts[] = {value / base, value % base}, total[2] = {0};
    int status = every ? MPI_Allreduce(parts, total, 2, MPI_INT64_T, MPI_SUM, c->handle)
                       : MPI_Reduce(parts, total, 2, MPI_INT64_T, MPI_SUM, root, c->handle);
    mpi_checked(v, status, "MPI Int64 sum");
    int64_t hi = total[0] + total[1] / base, lo = total[1] % base;
    if (lo < 0) {
        hi--;
        lo += base;
    }
    bool overflow = hi < INT32_MIN || hi > INT32_MAX;
    /* For reduce, only the root sees the sum before reporting its status. */
    if (!every)
        agree(v, c, REDUCE, SCALAR_I64, 1, root, OP_SUM, overflow ? OVERFLOW : VALID);
    if (overflow)
        vmerror_kind(v, "overflow", "MPI Int64 sum is out of range");
    return every || c->rank == root ? integer(hi * base + lo) : nil();
}

static Val numeric_collective(VM *v, int method, Communicator *c, Val *a) {
    Payload p = {0}, result = {0};
    int root = 0, reducer = 0, error = VALID;
    bool bcast = method == BROADCAST, every = method != REDUCE;
    if (!payload(v, a[1], &p) ||
        (method != ALLREDUCE && !bounded(a[bcast ? 2 : 3], 0, c->size - 1, &root)) ||
        (!bcast && (reducer = operation(a[2])) < 0))
        error = BAD_ARGUMENT;
    if (!error && p.kind == VECTOR_F64 && (every || c->rank == root) && !space(v, p.count))
        error = BUDGET;
    agree(v, c, method, p.kind, p.count, root, reducer, error);
    if (!bcast && p.kind == SCALAR_I64 && reducer == OP_SUM)
        return sum_integer(v, c, p.scalar.integer, root, every);
    MPI_Datatype type = p.kind == SCALAR_I64 ? MPI_INT64_T : MPI_DOUBLE;
    Obj *out = p.kind == VECTOR_F64 && (every || c->rank == root) ? allocate(v, p.count) : NULL;
    void *input = p.kind == VECTOR_F64 ? data(&p.tensor) : (void *)&p.scalar;
    void *output = out ? data(&out->as.tensor) : (void *)&result.scalar;
    int status;
    if (bcast) {
        if (c->rank == root && p.count)
            memcpy(output, input,
                   (size_t)p.count * (p.kind == SCALAR_I64 ? sizeof(int64_t) : sizeof(double)));
        status = MPI_Bcast(output, p.count, type, root, c->handle);
    } else {
        MPI_Op op = reducer == OP_SUM ? MPI_SUM : reducer == OP_MIN ? MPI_MIN : MPI_MAX;
        status = every ? MPI_Allreduce(input, output, p.count, type, op, c->handle)
                       : MPI_Reduce(input, output, p.count, type, op, root, c->handle);
    }
    if (status != MPI_SUCCESS && out)
        tensor_buffer_discard(v, out->as.tensor.buffer);
    mpi_checked(v, status, names[method]);
    if (!every && c->rank != root)
        return nil();
    if (out)
        return objval(out);
    return p.kind == SCALAR_I64 ? integer(result.scalar.integer) : number(result.scalar.number);
}

static Val distribute(VM *v, int method, Communicator *c, Val *a) {
    int root = 0, count = 0, error = VALID;
    bool scatter = method == SCATTER;
    Payload p = {0};
    if (!bounded(a[scatter ? 3 : 2], 0, c->size - 1, &root) ||
        (scatter ? !bounded(a[2], 0, ARDA_MAX_ELEMENTS, &count) : !vector(v, a[1], &p)))
        error = BAD_ARGUMENT;
    if (!scatter)
        count = p.count;
    int64_t total = (int64_t)count * c->size;
    if (total > ARDA_MAX_ELEMENTS)
        error = BAD_ARGUMENT;
    if (scatter && !error &&
        (c->rank == root ? (!vector(v, a[1], &p) || p.count != total) : a[1].t != V_NIL))
        error = BAD_ARGUMENT;
    int output = scatter ? count : error ? 0 : (int)total;
    if (!error && (scatter || c->rank == root) && !space(v, output))
        error = BUDGET;
    agree(v, c, method, VECTOR_F64, count, root, 0, error);
    Obj *out = scatter || c->rank == root ? allocate(v, output) : NULL;
    void *input = !scatter || c->rank == root ? data(&p.tensor) : NULL;
    void *target = out ? data(&out->as.tensor) : NULL;
    int status =
        scatter ? MPI_Scatter(input, count, MPI_DOUBLE, target, count, MPI_DOUBLE, root, c->handle)
                : MPI_Gather(input, count, MPI_DOUBLE, target, count, MPI_DOUBLE, root, c->handle);
    if (status != MPI_SUCCESS && out)
        tensor_buffer_discard(v, out->as.tensor.buffer);
    mpi_checked(v, status, names[method]);
    return out ? objval(out) : nil();
}

static Val split(VM *v, Communicator *c, Val color_value, Val key_value) {
    int color = MPI_UNDEFINED, key = 0, error = VALID;
    if ((color_value.t != V_NIL && !bounded(color_value, 0, INT_MAX, &color)) ||
        !bounded(key_value, INT_MIN, INT_MAX, &key))
        error = BAD_ARGUMENT;
    if (!error && color != MPI_UNDEFINED && v->mpi->comm_count == MAX_COMMS)
        error = PENDING;
    agree(v, c, SPLIT, 0, 0, 0, 0, error);
    MPI_Comm next;
    mpi_checked(v, MPI_Comm_split(c->handle, color, key, &next), "MPI_Comm_split");
    return next == MPI_COMM_NULL ? nil() : objval(new_comm(v, next));
}

static Val subgroup(VM *v, Communicator *c, Val ranks) {
    int count = isobj(ranks, O_LIST) ? ranks.o->as.list.n : -1;
    int error = count < 0 || count > c->size ? BAD_ARGUMENT : VALID;
    int key = MPI_UNDEFINED;
    for (int i = 0; !error && i < count; i++) {
        int rank;
        if (!bounded(ranks.o->as.list.a[i], 0, c->size - 1, &rank))
            error = BAD_ARGUMENT;
        else if (rank == c->rank) {
            if (key != MPI_UNDEFINED)
                error = BAD_ARGUMENT;
            else
                key = i;
        }
    }
    if (!error && key != MPI_UNDEFINED && v->mpi->comm_count == MAX_COMMS)
        error = PENDING;
    agree(v, c, GROUP, 0, count, 0, 0, error);
    // Prove that all ranks supplied the same ordered list in bounded chunks.
    for (int start = 0; start < count;) {
        int amount = count - start < 64 ? count - start : 64;
        int local[128], global[128];
        for (int j = 0; j < amount; j++) {
            local[j] = (int)ranks.o->as.list.a[start + j].i;
            local[amount + j] = -local[j];
        }
        mpi_checked(v, MPI_Allreduce(local, global, 2 * amount, MPI_INT, MPI_MAX, c->handle),
                    "MPI group agreement");
        for (int j = 0; j < amount; j++)
            if (global[j] != -global[j + amount])
                vmerror_kind(v, "mpi_mismatch", "MPI group rank lists differ");
        start += amount;
    }
    MPI_Comm child;
    mpi_checked(v,
                MPI_Comm_split(c->handle, key == MPI_UNDEFINED ? MPI_UNDEFINED : 0,
                               key == MPI_UNDEFINED ? 0 : key, &child),
                "MPI group split");
    return child == MPI_COMM_NULL ? nil() : objval(new_comm(v, child));
}

static Val close_comm(VM *v, Obj *object, Communicator *c) {
    int error = object == v->mpi->world || c->pending ? PENDING : VALID;
    agree(v, c, CLOSE, 0, 0, 0, 0, error);
    mpi_checked(v, MPI_Comm_free(&c->handle), "MPI_Comm_free");
    Obj **link = &v->mpi->comms;
    while (*link != object)
        link = &comm_data(*link)->next;
    *link = c->next;
    c->next = NULL;
    v->mpi->comm_count--;
    return nil();
}

void mpi_mark_roots(VM *v) {
    if (!v->mpi)
        return;
    for (Obj *o = v->mpi->comms; o; o = comm_data(o)->next)
        markobj(v, o);
    for (Obj *o = v->mpi->requests; o; o = req_data(o)->next)
        markobj(v, o);
}

void mpi_trace(VM *v, Obj *object) {
    Request *r = req_data(object);
    markobj(v, r->comm);
    markobj(v, r->vector);
}

bool mpi_profile_world(const VM *v, int *rank, int *ranks) {
    if (!v->mpi || !v->mpi->world)
        return false;
    const Communicator *world = comm_data(v->mpi->world);
    *rank = world->rank;
    *ranks = world->size;
    return true;
}

int mpi_shutdown(VM *v, int status) {
    if (!v->mpi)
        return status;
    if (v->mpi->requests) {
        fputs("Arda MPI: wait is required for every pending request\n", stderr);
        status = 1;
    }
    if (status) {
        MPI_Abort(MPI_COMM_WORLD, status);
        _Exit(status);
    }
    if (MPI_Finalize() != MPI_SUCCESS)
        status = 1;
    free(v->mpi);
    v->mpi = NULL;
    return status;
}
#else
void mpi_mark_roots(VM *v) {
    (void)v;
}
void mpi_trace(VM *v, Obj *o) {
    (void)v;
    (void)o;
}
bool mpi_profile_world(const VM *v, int *rank, int *ranks) {
    (void)v;
    (void)rank;
    (void)ranks;
    return false;
}

int mpi_shutdown(VM *v, int status) {
    (void)v;
    return status;
}
#endif

Val mpi_call(VM *v, int id, int argc, Val *a) {
    int method = id - MPI_BASE;
    static const int minimum[] = {0, 0, 1, 1, 3, 3, 3, 3, 1, 3, 4, 3, 4, 3, 1, 3, 1, 1, 1, 2};
    _Static_assert(sizeof minimum / sizeof *minimum == MPI_CALL_COUNT, "MPI arity table");
    if (method < 0 || method >= MPI_CALL_COUNT || argc < minimum[method] ||
        argc > minimum[method] + (method >= SEND && method <= IRECV))
        vmerror_kind(v, "arity", "incorrect MPI argument count");
#ifdef ARDA_MPI
    if (method == AVAILABLE)
        return boolean(true);
    if (method == INIT)
        return init(v);
    if (method == WAIT || method == TEST)
        return finish_request(v, a[0], method == TEST);
    Obj *object = comm_object(v, a[0]);
    Communicator *c = comm_data(object);
    switch (method) {
    case RANK:
        return integer(c->rank);
    case SIZE:
        return integer(c->size);
    case SEND:
    case RECV:
    case ISEND:
    case IRECV:
        return message(v, method, object, argc, a);
    case BROADCAST:
    case REDUCE:
    case ALLREDUCE:
        return numeric_collective(v, method, c, a);
    case SCATTER:
    case GATHER:
        return distribute(v, method, c, a);
    case BARRIER:
        agree(v, c, BARRIER, 0, 0, 0, 0, VALID);
        mpi_checked(v, MPI_Barrier(c->handle), "MPI_Barrier");
        return nil();
    case SPLIT:
        return split(v, c, a[1], a[2]);
    case DUPLICATE: {
        agree(v, c, DUPLICATE, 0, 0, 0, 0, v->mpi->comm_count == MAX_COMMS ? PENDING : VALID);
        MPI_Comm next;
        mpi_checked(v, MPI_Comm_dup(c->handle, &next), "MPI_Comm_dup");
        return objval(new_comm(v, next));
    }
    case GROUP:
        return subgroup(v, c, a[1]);
    case CLOSE:
        return close_comm(v, object, c);
    default:
        vmerror_kind(v, "type", "unknown MPI method");
    }
#else
    (void)a;
    if (method == AVAILABLE)
        return boolean(false);
    vmerror_kind(v, "backend", "MPI support requires MPI=1");
#endif
}
