#include "device.h"
#include "device_kernels.h"
#include "typed_tensor.h"
#include <float.h>
#include <time.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#ifdef ARDA_OPENCL
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#endif

enum { CPU, OPENCL, OPENCL_CPU, BACKENDS };
enum { ADD, AXPY, SUM, MATMUL, SPMV, KERNELS };
enum { AVAILABLE, INFO, BUDGET, ALLOC, UPLOAD, DOWNLOAD, CSR, ENQUEUE, WAIT, POLL, SYNC, HYBRID };
static const char *const backends[] = {"cpu", "opencl", "opencl_cpu"};
static const char *const kernels[] = {"add", "axpy", "sum", "matmul", "spmv"};
static const char *const names[] = {"available", "info",     "budget",      "alloc",
                                    "upload",    "download", "csr",         "enqueue",
                                    "wait",      "poll",     "synchronize", "hybrid_axpy"};

typedef struct {
    TypedTensor layout;
    size_t bytes, allocation;
    Obj *host;
    int backend;
    bool initialized;
#ifdef ARDA_OPENCL
    cl_mem storage;
    cl_event writer;
#endif
} DeviceBuffer;

typedef struct {
    Obj *matrix;
    int backend;
    DType dtype;
    size_t bytes;
#ifdef ARDA_OPENCL
    cl_mem row, col, values;
#endif
} DeviceCSR;

typedef struct {
    Obj *next, *result, *stage, *refs[3];
    int backend;
    size_t transfer, staging;
#ifdef ARDA_OPENCL
    cl_event handle;
#endif
} Event;

typedef struct {
    size_t bytes, limit, physical, max_allocation, group;
    bool probed, available, fp64;
    int async_error;
    char name[256];
#ifdef ARDA_OPENCL
    cl_device_id id;
    cl_context context;
    cl_command_queue queue;
    cl_program program[2];
#endif
} Backend;

struct ArdaDevices {
    Obj *pending;
    unsigned pending_count;
    Backend backend[BACKENDS];
};

static void field(VM *v, Obj *map, const char *key, Val value) {
    tableset(v, map, &map->as.map.tab, key, value);
}

static Val word(VM *v, const char *text) {
    return objval(string(v, text));
}

static int backend_id(VM *v, Val arg) {
    const char *name = asstr(v, arg);
    for (int i = 0; i < BACKENDS; i++)
        if (!strcmp(name, backends[i]))
            return i;
    vmerror_kind(v, "domain", "expected cpu, opencl or opencl_cpu");
}

static struct ArdaDevices *devices(VM *v) {
    if (!v->devices) {
        v->devices = mem(sizeof *v->devices);
        *v->devices = (struct ArdaDevices){0};
    }
    return v->devices;
}

#ifdef ARDA_OPENCL
static void require_cl(VM *v, cl_int status, const char *operation) {
    if (status != CL_SUCCESS)
        vmerror_kind(v, "device_backend", "%s failed (OpenCL %d)", operation, status);
}

static void probe_cl(Backend *b, int backend) {
    cl_platform_id platforms[32];
    cl_uint count = 0;
    if (clGetPlatformIDs(32, platforms, &count) != CL_SUCCESS)
        return;
    cl_device_type type = backend == OPENCL ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_CPU;
    for (cl_uint i = 0; i < count && i < 32; i++) {
        cl_device_id id;
        cl_bool available = CL_FALSE, compiler = CL_FALSE;
        if (clGetDeviceIDs(platforms[i], type, 1, &id, NULL) != CL_SUCCESS ||
            clGetDeviceInfo(id, CL_DEVICE_AVAILABLE, sizeof available, &available, NULL) !=
                CL_SUCCESS ||
            clGetDeviceInfo(id, CL_DEVICE_COMPILER_AVAILABLE, sizeof compiler, &compiler, NULL) !=
                CL_SUCCESS ||
            !available || !compiler)
            continue;
        cl_bool little_endian;
        const uint16_t marker = 1;
        bool host_little = *(const unsigned char *)&marker == 1;
        if (clGetDeviceInfo(id, CL_DEVICE_ENDIAN_LITTLE, sizeof little_endian, &little_endian,
                            NULL) != CL_SUCCESS ||
            (little_endian != CL_FALSE) != host_little)
            continue;
        cl_ulong physical = 0, allocation = 0;
        if (clGetDeviceInfo(id, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof physical, &physical, NULL) !=
                CL_SUCCESS ||
            clGetDeviceInfo(id, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof allocation, &allocation,
                            NULL) != CL_SUCCESS ||
            !physical || !allocation)
            continue;
        cl_int status;
        cl_context context = clCreateContext(NULL, 1, &id, NULL, NULL, &status);
        if (status != CL_SUCCESS)
            continue;
        cl_command_queue queue = clCreateCommandQueue(context, id, 0, &status);
        if (status != CL_SUCCESS) {
            clReleaseContext(context);
            continue;
        }
        cl_device_fp_config fp64 = 0;
        clGetDeviceInfo(id, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof fp64, &fp64, NULL);
        b->id = id;
        b->context = context;
        b->queue = queue;
        b->max_allocation = allocation > PTRDIFF_MAX ? PTRDIFF_MAX : (size_t)allocation;
        b->physical = physical > PTRDIFF_MAX ? PTRDIFF_MAX : (size_t)physical;
        // Leave room for other clients, driver state and kernel allocations.
        b->limit = b->physical / 4;
        b->fp64 = fp64 != 0;
        b->available = true;
        clGetDeviceInfo(id, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof b->group, &b->group, NULL);
        clGetDeviceInfo(id, CL_DEVICE_NAME, sizeof b->name - 1, b->name, NULL);
        return;
    }
}
#endif

static Backend *get_backend(VM *v, int backend) {
    Backend *b = devices(v)->backend + backend;
    if (!b->probed) {
        b->probed = true;
        if (backend == CPU) {
            b->available = b->fp64 = true;
            b->limit = tensor_memory_unlimited();
            b->max_allocation = PTRDIFF_MAX;
            strcpy(b->name, "Arda CPU");
        }
#ifdef ARDA_OPENCL
        else
            probe_cl(b, backend);
#endif
    }
    return b;
}

static Backend *require_backend(VM *v, int backend) {
    Backend *b = get_backend(v, backend);
    if (!b->available)
        vmerror_kind(v, "device_unavailable", "device backend %s is unavailable",
                     backends[backend]);
    return b;
}

static DeviceBuffer *buffer(VM *v, Val value) {
    if (!isobj(value, O_DEVICE_BUFFER))
        vmerror_kind(v, "type", "expected a device buffer");
    return (DeviceBuffer *)(value.o + 1);
}

static bool same_shape(const TypedTensor *a, const TypedTensor *b) {
    return a->dtype == b->dtype && a->rank == b->rank &&
           !memcmp(a->shape, b->shape, (size_t)a->rank * sizeof(int));
}

static void supported(VM *v, Backend *b, DType dtype) {
    if (dtype != DT_F32 && dtype != DT_F64)
        vmerror_kind(v, "dtype", "devices support float32 and float64 data");
    if (dtype == DT_F64 && !b->fp64)
        vmerror_kind(v, "dtype", "selected device does not support Float64");
}

static void budget(VM *v, Backend *b, size_t bytes) {
    if (bytes > b->limit - b->bytes)
        vmerror_kind(v, "memory_budget", "device allocation exceeds its memory budget");
}

static Obj *new_buffer(VM *v, int backend, TypedTensor layout) {
    Backend *b = require_backend(v, backend);
    supported(v, b, layout.dtype);
    if (!typed_materializable(&layout))
        vmerror_kind(v, "shape", "device buffer exceeds the tensor limit");
    size_t bytes = layout.n * dtype_info[layout.dtype].size;
    size_t allocation = backend != CPU && !bytes ? 1 : bytes;
    budget(v, b, allocation);
    if (allocation > b->max_allocation)
        vmerror_kind(v, "memory_budget", "device allocation exceeds its single-buffer limit");
    Obj *o = newobj_extra(v, O_DEVICE_BUFFER, sizeof(DeviceBuffer));
    DeviceBuffer *buf = (DeviceBuffer *)(o + 1);
    *buf =
        (DeviceBuffer){.layout = layout, .bytes = bytes, .backend = backend, .initialized = !bytes};
    if (backend == CPU) {
        buf->host = buffer_new(v, bytes);
        barrier(v, o, objval(buf->host));
    }
#ifdef ARDA_OPENCL
    else {
        cl_int status;
        buf->storage = clCreateBuffer(b->context, CL_MEM_READ_WRITE, allocation, NULL, &status);
        require_cl(v, status, "device allocation");
    }
#endif
    b->bytes += allocation;
    buf->allocation = allocation;
    return o;
}

static Obj *event(VM *v, int backend, Obj *out, Obj *a, Obj *b) {
    if (backend != CPU && v->devices->pending_count == 1024)
        vmerror_kind(v, "limit", "too many pending device events");
    Obj *o = newobj_extra(v, O_DEVICE_EVENT, sizeof(Event));
    *(Event *)(o + 1) = (Event){.backend = backend};
    if (backend != CPU) {
        Event *e = (Event *)(o + 1);
        e->refs[0] = out;
        e->refs[1] = a;
        e->refs[2] = b;
    }
    for (int i = 0; i < 3; i++)
        barrier(v, o, objval(((Event *)(o + 1))->refs[i]));
    return o;
}

#ifdef ARDA_OPENCL
static void launch(VM *v, Obj *o, DeviceBuffer *output) {
    Event *e = (Event *)(o + 1);
    struct ArdaDevices *d = v->devices;
    e->next = d->pending;
    d->pending = o;
    d->pending_count++;
    barrier(v, NULL, objval(o));
    if (output) {
        if (output->writer)
            clReleaseEvent(output->writer);
        output->writer = e->handle;
        clRetainEvent(e->handle);
    }
    require_cl(v, clFlush(d->backend[e->backend].queue), "device queue flush");
}

static void reap(VM *v) {
    Obj **link = &v->devices->pending;
    while (*link) {
        Event *e = (Event *)((*link) + 1);
        cl_int status;
        cl_int query = clGetEventInfo(e->handle, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof status,
                                      &status, NULL);
        if (query != CL_SUCCESS || status > CL_COMPLETE) {
            link = &e->next;
            continue;
        }
        if (status < 0)
            v->devices->backend[e->backend].async_error = status;
        if (e->refs[0] && e->refs[0]->type == O_DEVICE_BUFFER && status < 0) {
            DeviceBuffer *destination = (DeviceBuffer *)(e->refs[0] + 1);
            if (destination->writer == e->handle)
                destination->initialized = false;
        }
        if (e->stage)
            tensor_buffer_discard(v, e->stage);
        e->stage = NULL;
        memset(e->refs, 0, sizeof e->refs);
        *link = e->next;
        e->next = NULL;
        v->devices->pending_count--;
    }
}
#endif

static void copy_host(const TypedTensor *src, unsigned char *out) {
    size_t width = dtype_info[src->dtype].size;
    if (typed_contiguous(src))
        memcpy(out, typed_element(src, (ptrdiff_t)src->offset), src->n * width);
    else
        for (size_t i = 0; i < src->n; i++)
            memcpy(out + i * width, typed_element(src, typed_offset(src, i)), width);
}

static Val upload(VM *v, Val dest, Val source) {
    DeviceBuffer *dst = buffer(v, dest);
    TypedTensor t = typed_tensor(v, source);
    if (!same_shape(&dst->layout, &t))
        vmerror_kind(v, "shape", "upload requires the device buffer shape and dtype");
    if (t.buffer->as.buffer.mapped)
        vm_require_file_access(v);
    Obj *o = event(v, dst->backend, dest.o, NULL, NULL);
    Event *e = (Event *)(o + 1);
    e->transfer = dst->bytes;
    if (dst->bytes && dst->backend == CPU)
        copy_host(&t, dst->host->as.buffer.data);
#ifdef ARDA_OPENCL
    else if (dst->bytes) {
        e->stage = buffer_new(v, dst->bytes);
        barrier(v, o, objval(e->stage));
        copy_host(&t, e->stage->as.buffer.data);
        cl_int status =
            clEnqueueWriteBuffer(v->devices->backend[dst->backend].queue, dst->storage, CL_FALSE, 0,
                                 dst->bytes, e->stage->as.buffer.data, 0, NULL, &e->handle);
        if (status != CL_SUCCESS) {
            tensor_buffer_discard(v, e->stage);
            e->stage = NULL;
        }
        require_cl(v, status, "device upload");
        e->staging = dst->bytes;
        launch(v, o, dst);
    }
#endif
    dst->initialized = true;
    return objval(o);
}

static Val download(VM *v, Val source) {
    const DeviceBuffer *src = buffer(v, source);
    if (!src->initialized)
        vmerror_kind(v, "device_state", "cannot download an unwritten device buffer");
    Obj *out = typed_new(v, src->layout.dtype, src->layout.rank, src->layout.shape);
    Obj *o = event(v, src->backend, NULL, source.o, NULL);
    Event *e = (Event *)(o + 1);
    e->result = out;
    e->transfer = src->bytes;
    barrier(v, o, objval(out));
    if (src->bytes && src->backend == CPU)
        memcpy(typed_element(&out->as.tensor, 0), src->host->as.buffer.data, src->bytes);
#ifdef ARDA_OPENCL
    else if (src->bytes) {
        cl_int status =
            clEnqueueReadBuffer(v->devices->backend[src->backend].queue, src->storage, CL_FALSE, 0,
                                src->bytes, typed_element(&out->as.tensor, 0), src->writer != NULL,
                                src->writer ? &src->writer : NULL, &e->handle);
        if (status != CL_SUCCESS)
            tensor_buffer_discard(v, out->as.tensor.buffer);
        require_cl(v, status, "device download");
        launch(v, o, NULL);
    }
#endif
    return objval(o);
}

#ifdef ARDA_OPENCL
static cl_mem copy_cl(Backend *b, size_t size, void *src, cl_int *status) {
    return clCreateBuffer(b->context,
                          size ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_READ_ONLY,
                          size ? size : 1, size ? src : NULL, status);
}
#endif

static Val make_csr(VM *v, int backend, Val matrix, DType dtype) {
    Backend *b = require_backend(v, backend);
    supported(v, b, dtype);
    if (!isobj(matrix, O_SPARSE) || !matrix.o->as.sparse.csr)
        vmerror_kind(v, "type", "expected a canonical CSR matrix");
    const Sparse *s = &matrix.o->as.sparse;
    if (s->rows > ARDA_MAX_ELEMENTS || s->cols > ARDA_MAX_ELEMENTS || s->nnz > ARDA_MAX_ELEMENTS)
        vmerror_kind(v, "shape", "device CSR exceeds local index limits");
    if (dtype == DT_F32)
        for (size_t i = 0; i < s->nnz; i++)
            if (!isfinite(s->values[i]) || fabs(s->values[i]) > FLT_MAX)
                vmerror_kind(v, "dtype", "CSR value is out of Float32 range");
    Obj *o = newobj_extra(v, O_DEVICE_CSR, sizeof(DeviceCSR));
    DeviceCSR *c = (DeviceCSR *)(o + 1);
    *c = (DeviceCSR){.backend = backend, .dtype = dtype, .matrix = matrix.o};
    barrier(v, o, matrix);
#ifdef ARDA_OPENCL
    if (backend != CPU) {
        size_t row_bytes = ((size_t)s->rows + 1) * sizeof(cl_uint);
        size_t col_bytes = s->nnz * sizeof(cl_uint), values_bytes = s->nnz * dtype_info[dtype].size;
        size_t bytes = row_bytes + (col_bytes ? col_bytes : 1) + (values_bytes ? values_bytes : 1);
        budget(v, b, bytes);
        if (row_bytes > b->max_allocation || col_bytes > b->max_allocation ||
            values_bytes > b->max_allocation)
            vmerror_kind(v, "memory_budget", "device CSR exceeds its single-buffer limit");
        Obj *stage = buffer_new(v, row_bytes + (dtype == DT_F32 ? values_bytes : 0));
        cl_uint *rows = (cl_uint *)stage->as.buffer.data;
        for (size_t i = 0; i <= s->rows; i++)
            rows[i] = (cl_uint)s->offset[i];
        float *floats = (float *)(rows + s->rows + 1);
        if (dtype == DT_F32)
            for (size_t i = 0; i < s->nnz; i++)
                floats[i] = (float)s->values[i];
        _Static_assert(sizeof(uint32_t) == sizeof(cl_uint), "CSR column layout");
        cl_int status;
        c->row = copy_cl(b, row_bytes, rows, &status);
        if (status == CL_SUCCESS)
            c->col = copy_cl(b, col_bytes, s->col, &status);
        if (status == CL_SUCCESS)
            c->values = copy_cl(b, values_bytes,
                                dtype == DT_F32 ? (void *)floats : (void *)s->values, &status);
        tensor_buffer_discard(v, stage);
        if (status != CL_SUCCESS) {
            if (c->row)
                clReleaseMemObject(c->row);
            if (c->col)
                clReleaseMemObject(c->col);
            if (c->values)
                clReleaseMemObject(c->values);
            c->row = c->col = c->values = NULL;
        }
        require_cl(v, status, "device CSR upload");
        c->bytes = bytes;
        b->bytes += bytes;
    }
#endif
    return objval(o);
}

static void axpy_host(DType dtype, void *out, const void *left, const void *right, size_t n,
                      double alpha) {
    if (dtype == DT_F64) {
        double *dst = out;
        const double *a = left, *b = right;
        for (size_t i = 0; i < n; i++)
            dst[i] = b[i] + alpha * a[i];
    } else {
        float *dst = out, scalar = (float)alpha;
        const float *a = left, *b = right;
        for (size_t i = 0; i < n; i++)
            dst[i] = b[i] + scalar * a[i];
    }
}

#define CPU_MATH(type)                                                                             \
    do {                                                                                           \
        type *result = (type *)out->host->as.buffer.data;                                          \
        const type *x = (const type *)a->host->as.buffer.data;                                     \
        const type *y = b ? (const type *)b->host->as.buffer.data : NULL;                          \
        if (operation == ADD) {                                                                    \
            for (size_t i = 0; i < out->layout.n; i++)                                             \
                result[i] = x[i] + y[i];                                                           \
        } else if (operation == SUM) {                                                             \
            long double sum = 0;                                                                   \
            for (size_t i = 0; i < a->layout.n; i++)                                               \
                sum += x[i];                                                                       \
            result[0] = (type)sum;                                                                 \
        } else if (operation == MATMUL) {                                                          \
            int m = a->layout.shape[0], k = a->layout.shape[1], n = b->layout.shape[1];            \
            for (int row = 0; row < m; row++)                                                      \
                for (int col = 0; col < n; col++) {                                                \
                    type value = 0;                                                                \
                    for (int q = 0; q < k; q++)                                                    \
                        value += x[(size_t)row * k + q] * y[(size_t)q * n + col];                  \
                    result[(size_t)row * n + col] = value;                                         \
                }                                                                                  \
        } else if (operation == SPMV) {                                                            \
            const Sparse *csr = &sparse->matrix->as.sparse;                                        \
            for (uint32_t row = 0; row < csr->rows; row++) {                                       \
                type value = 0;                                                                    \
                for (size_t j = csr->offset[row]; j < csr->offset[row + 1]; j++)                   \
                    value += (type)csr->values[j] * x[csr->col[j]];                                \
                result[row] = value;                                                               \
            }                                                                                      \
        }                                                                                          \
    } while (0)

static void cpu_run(VM *v, int operation, DeviceBuffer *out, const DeviceBuffer *a,
                    const DeviceBuffer *b, const DeviceCSR *sparse, double alpha) {
    if (operation == AXPY)
        axpy_host(out->layout.dtype, out->host->as.buffer.data, a->host->as.buffer.data,
                  b->host->as.buffer.data, out->layout.n, alpha);
    else if (operation == MATMUL && out->layout.dtype == DT_F64) {
        // Native tiled kernels accumulate into an initially zero result.
        memset(out->host->as.buffer.data, 0, out->bytes);
        dense_matmul_into(v, a->layout.shape[0], a->layout.shape[1], b->layout.shape[1],
                          (const double *)a->host->as.buffer.data,
                          (const double *)b->host->as.buffer.data,
                          (double *)out->host->as.buffer.data);
    } else if (out->layout.dtype == DT_F64)
        CPU_MATH(double);
    else
        CPU_MATH(float);
}
#undef CPU_MATH

#ifdef ARDA_OPENCL
static cl_kernel get_kernel(VM *v, Backend *backend, DType dtype, int operation) {
    cl_program *program = &backend->program[dtype == DT_F64];
    cl_int status;
    if (!*program) {
        const char *source = device_kernels;
        cl_program next = clCreateProgramWithSource(backend->context, 1, &source, NULL, &status);
        require_cl(v, status, "device program creation");
        const char *flags = dtype == DT_F64 ? "-cl-std=CL1.2 -DDOUBLE" : "-cl-std=CL1.2";
        status = clBuildProgram(next, 1, &backend->id, flags, NULL, NULL);
        if (status != CL_SUCCESS) {
            char log[768] = {0};
            clGetProgramBuildInfo(next, backend->id, CL_PROGRAM_BUILD_LOG, sizeof log - 1, log,
                                  NULL);
            clReleaseProgram(next);
            vmerror_kind(v, "device_kernel", "OpenCL kernel build failed (%d) %.700s", status, log);
        }
        *program = next;
    }
    cl_kernel kernel = clCreateKernel(*program, kernels[operation], &status);
    require_cl(v, status, "device kernel creation");
    return kernel;
}

static cl_int bind_axpy(cl_kernel kernel, cl_mem out, cl_mem a, cl_mem b, DType dtype,
                        double alpha) {
    cl_int status = clSetKernelArg(kernel, 0, sizeof out, &out);
    if (status == CL_SUCCESS)
        status = clSetKernelArg(kernel, 1, sizeof a, &a);
    if (status == CL_SUCCESS)
        status = clSetKernelArg(kernel, 2, sizeof b, &b);
    float scalar = (float)alpha;
    if (status == CL_SUCCESS)
        status = dtype == DT_F64 ? clSetKernelArg(kernel, 3, sizeof alpha, &alpha)
                                 : clSetKernelArg(kernel, 3, sizeof scalar, &scalar);
    return status;
}

static cl_int bind_kernel(cl_kernel kernel, int op, const DeviceBuffer *out, const DeviceBuffer *a,
                          const DeviceBuffer *b, const DeviceCSR *csr, size_t group, double alpha) {
    if (op == AXPY)
        return bind_axpy(kernel, out->storage, a->storage, b->storage, out->layout.dtype, alpha);
    cl_int status = clSetKernelArg(kernel, 0, sizeof(cl_mem), &out->storage);
    if (status == CL_SUCCESS)
        status = clSetKernelArg(kernel, 1, sizeof(cl_mem), &a->storage);
    if (status != CL_SUCCESS)
        return status;
    if (op == SUM) {
        cl_uint n = (cl_uint)a->layout.n;
        status = clSetKernelArg(kernel, 2, sizeof n, &n);
        if (status == CL_SUCCESS)
            status = clSetKernelArg(kernel, 3, group * dtype_info[a->layout.dtype].size, NULL);
    } else if (op == SPMV) {
        status = clSetKernelArg(kernel, 2, sizeof(cl_mem), &csr->row);
        if (status == CL_SUCCESS)
            status = clSetKernelArg(kernel, 3, sizeof(cl_mem), &csr->col);
        if (status == CL_SUCCESS)
            status = clSetKernelArg(kernel, 4, sizeof(cl_mem), &csr->values);
    } else {
        status = clSetKernelArg(kernel, 2, sizeof(cl_mem), &b->storage);
        if (status == CL_SUCCESS && op == MATMUL) {
            cl_uint k = (cl_uint)a->layout.shape[1], n = (cl_uint)b->layout.shape[1];
            status = clSetKernelArg(kernel, 3, sizeof k, &k);
            if (status == CL_SUCCESS)
                status = clSetKernelArg(kernel, 4, sizeof n, &n);
        }
    }
    return status;
}

static void cl_run(VM *v, int op, Obj *o, DeviceBuffer *out, const DeviceBuffer *a,
                   const DeviceBuffer *b, const DeviceCSR *csr, double alpha) {
    Backend *backend = &v->devices->backend[out->backend];
    cl_kernel kernel = get_kernel(v, backend, out->layout.dtype, op);
    size_t group = 1, max = backend->group;
    if (op == SUM) {
        size_t kernel_group;
        if (clGetKernelWorkGroupInfo(kernel, backend->id, CL_KERNEL_WORK_GROUP_SIZE,
                                     sizeof kernel_group, &kernel_group, NULL) == CL_SUCCESS &&
            kernel_group < max)
            max = kernel_group;
        while (group < 64 && group <= max / 2)
            group *= 2;
    }
    cl_int status = bind_kernel(kernel, op, out, a, b, csr, group, alpha);
    if (status == CL_SUCCESS) {
        cl_event wait[2];
        cl_uint count = 0;
        if (a->writer)
            wait[count++] = a->writer;
        if (b && b->writer && b->writer != a->writer)
            wait[count++] = b->writer;
        size_t global = op == SUM ? group : out->layout.n;
        Event *e = (Event *)(o + 1);
        status = clEnqueueNDRangeKernel(backend->queue, kernel, 1, NULL, &global,
                                        op == SUM ? &group : NULL, count, count ? wait : NULL,
                                        &e->handle);
    }
    clReleaseKernel(kernel);
    require_cl(v, status, "device kernel submission");
    launch(v, o, out);
}
#endif

static void check_operand(VM *v, const DeviceBuffer *out, const DeviceBuffer *in) {
    if (out == in || out->backend != in->backend || out->layout.dtype != in->layout.dtype)
        vmerror_kind(v, "device_argument",
                     "kernel requires distinct output and matching device/dtype");
    if (!in->initialized)
        vmerror_kind(v, "device_state", "kernel input is unwritten");
}

static double scalar(VM *v, Val value, DType dtype) {
    double x = asnum(v, value);
    if (!isfinite(x) || (dtype == DT_F32 && fabs(x) > FLT_MAX))
        vmerror_kind(v, "domain", "device scale must be finite and fit the operand dtype");
    return x;
}

static Val enqueue(VM *v, int argc, Val *args) {
    const char *name = asstr(v, args[0]);
    int op = KERNELS;
    for (int i = 0; i < KERNELS; i++)
        if (!strcmp(name, kernels[i]))
            op = i;
    if (op == KERNELS || argc != (op == SUM ? 3 : op == AXPY ? 5 : 4))
        vmerror_kind(v, "arity", "unknown device kernel or wrong argument count");
    DeviceBuffer *out = buffer(v, args[1]);
    const DeviceBuffer *a = buffer(v, args[2]), *b = NULL;
    const DeviceCSR *csr = NULL;
    check_operand(v, out, a);
    double alpha = op == AXPY ? scalar(v, args[4], out->layout.dtype) : 0;
    bool shape = false;
    if (op == SUM) {
        shape = out->layout.rank == 1 && out->layout.shape[0] == 1;
    } else if (op == SPMV) {
        if (!isobj(args[3], O_DEVICE_CSR))
            vmerror_kind(v, "type", "spmv expects device CSR as its final argument");
        csr = (const DeviceCSR *)(args[3].o + 1);
        const Sparse *s = &csr->matrix->as.sparse;
        shape = csr->backend == out->backend && csr->dtype == out->layout.dtype &&
                a->layout.rank == 1 && (uint32_t)a->layout.shape[0] == s->cols &&
                out->layout.rank == 1 && (uint32_t)out->layout.shape[0] == s->rows;
    } else {
        b = buffer(v, args[3]);
        check_operand(v, out, b);
        shape = op != MATMUL
                    ? same_shape(&out->layout, &a->layout) && same_shape(&out->layout, &b->layout)
                    : a->layout.rank == 2 && b->layout.rank == 2 && out->layout.rank == 2 &&
                          out->layout.shape[0] == a->layout.shape[0] &&
                          out->layout.shape[1] == b->layout.shape[1] &&
                          a->layout.shape[1] == b->layout.shape[0];
    }
    if (!shape)
        vmerror_kind(v, "shape", "device kernel operand layouts do not match");
    Obj *o = event(v, out->backend, args[1].o, args[2].o, argc > 3 ? args[3].o : NULL);
    if (out->layout.n && out->backend == CPU)
        cpu_run(v, op, out, a, b, csr, alpha);
#ifdef ARDA_OPENCL
    else if (out->layout.n)
        cl_run(v, op, o, out, a, b, csr, alpha);
#endif
    out->initialized = true;
    return objval(o);
}

#ifdef ARDA_OPENCL
static double seconds(void) {
    struct timespec ts;
    return clock_gettime(CLOCK_MONOTONIC, &ts) ? 0 : ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void move_event(cl_int status, cl_event next, cl_event *last) {
    if (status == CL_SUCCESS) {
        if (*last)
            clReleaseEvent(*last);
        *last = next;
    }
}

static cl_int submit_tile(Backend *backend, cl_kernel kernel, DeviceBuffer **buffers,
                          const unsigned char *x, const unsigned char *y, unsigned char *out,
                          size_t n, size_t width, double alpha, cl_event *finished) {
    cl_command_queue queue = backend->queue;
    cl_mem a = buffers[0]->storage, b = buffers[1]->storage, dst = buffers[2]->storage;
    size_t bytes = n * width;
    cl_int status = bind_axpy(kernel, dst, a, b, buffers[0]->layout.dtype, alpha);
    if (status != CL_SUCCESS)
        return status;
    // Retain the last successful submission even if a later command fails.
    // The in-order queue then supplies a fence for the earlier host accesses.
    cl_event next = NULL;
    status = clEnqueueWriteBuffer(queue, a, CL_FALSE, 0, bytes, x, 0, NULL, &next);
    move_event(status, next, finished);
    if (status != CL_SUCCESS)
        return status;
    status = clEnqueueWriteBuffer(queue, b, CL_FALSE, 0, bytes, y, 0, NULL, &next);
    move_event(status, next, finished);
    if (status != CL_SUCCESS)
        return status;
    status = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &n, NULL, 0, NULL, &next);
    move_event(status, next, finished);
    if (status != CL_SUCCESS)
        return status;
    status = clEnqueueReadBuffer(queue, dst, CL_FALSE, 0, bytes, out, 0, NULL, &next);
    move_event(status, next, finished);
    return status == CL_SUCCESS ? clFlush(queue) : status;
}

#endif

static Val hybrid(VM *v, Val *a) {
    TypedTensor x = typed_tensor(v, a[0]), y = typed_tensor(v, a[1]);
    double alpha = scalar(v, a[2], x.dtype);
    int target = backend_id(v, a[3]);
    Backend *b = require_backend(v, target);
    supported(v, b, x.dtype);
    if (x.rank != 1 || !same_shape(&x, &y) || !typed_contiguous(&x) || !typed_contiguous(&y))
        vmerror_kind(v, "shape", "hybrid_axpy requires matching packed vectors");
    if (x.buffer->as.buffer.mapped || y.buffer->as.buffer.mapped)
        vm_require_file_access(v);
    if (a[4].t != V_INT || a[4].i < 0 || (uint64_t)a[4].i > x.n || a[5].t != V_INT || a[5].i < 1 ||
        (uint64_t)a[5].i > ARDA_MAX_ELEMENTS || (target == CPU && a[4].i != 0))
        vmerror_kind(v, "domain", "invalid offload count or tile size");
    size_t offload = (size_t)a[4].i, tile = (size_t)a[5].i;
    size_t width = dtype_info[x.dtype].size;
    size_t tiles = offload / tile + (offload % tile != 0);
    size_t capacity = tile < offload ? tile : offload;
    size_t slots = tiles > 1 ? 2 : tiles;
    size_t device_bytes = 3 * slots * capacity * width;
    budget(v, b, device_bytes);
    Obj *out = typed_new(v, x.dtype, x.rank, x.shape);
    const unsigned char *left = typed_element(&x, (ptrdiff_t)x.offset);
    const unsigned char *right = typed_element(&y, (ptrdiff_t)y.offset);
    unsigned char *output = typed_element(&out->as.tensor, 0);
    size_t host = offload;
    double waiting = 0;
    int waits = 0;
#ifdef ARDA_OPENCL
    if (offload) {
        Obj *objects[2][3] = {{NULL}};
        DeviceBuffer *work[2][3] = {{NULL}};
        cl_event finished[2] = {0};
        int extent = (int)capacity;
        TypedTensor layout = typed_layout(v, x.dtype, 1, &extent);
        for (size_t slot = 0; slot < slots; slot++)
            for (int i = 0; i < 3; i++) {
                objects[slot][i] = new_buffer(v, target, layout);
                work[slot][i] = (DeviceBuffer *)(objects[slot][i] + 1);
            }
        cl_kernel kernel = get_kernel(v, b, x.dtype, AXPY);
        cl_int status = CL_SUCCESS;
        size_t chunk = (x.n - offload) / tiles + ((x.n - offload) % tiles != 0);
        for (size_t i = 0; i < tiles && status == CL_SUCCESS; i++) {
            size_t slot = i % slots, start = i * tile;
            if (finished[slot]) {
                double time = seconds();
                status = clWaitForEvents(1, &finished[slot]);
                waiting += seconds() - time;
                waits++;
                clReleaseEvent(finished[slot]);
                finished[slot] = NULL;
            }
            size_t n = offload - start < tile ? offload - start : tile;
            if (status == CL_SUCCESS)
                status =
                    submit_tile(b, kernel, work[slot], left + start * width, right + start * width,
                                output + start * width, n, width, alpha, &finished[slot]);
            size_t cpu = x.n - host < chunk ? x.n - host : chunk;
            if (cpu) {
                axpy_host(x.dtype, output + host * width, left + host * width, right + host * width,
                          cpu, alpha);
                host += cpu;
            }
        }
        double time = seconds();
        cl_int done = clFinish(b->queue);
        waiting += seconds() - time;
        waits++;
        if (status == CL_SUCCESS)
            status = done;
        for (size_t slot = 0; slot < slots; slot++) {
            if (finished[slot]) {
                cl_int finished_status = clWaitForEvents(1, &finished[slot]);
                if (status == CL_SUCCESS)
                    status = finished_status;
                clReleaseEvent(finished[slot]);
            }
            for (int i = 0; i < 3; i++)
                device_release(v, objects[slot][i]);
        }
        clReleaseKernel(kernel);
        if (status != CL_SUCCESS)
            tensor_buffer_discard(v, out->as.tensor.buffer);
        require_cl(v, status, "hybrid device pipeline");
    }
#endif
    if (host < x.n)
        axpy_host(x.dtype, output + host * width, left + host * width, right + host * width,
                  x.n - host, alpha);
    Obj *report = newobj(v, O_MAP);
    field(v, report, "value", objval(out));
    field(v, report, "backend", word(v, backends[target]));
    field(v, report, "device_elements", integer((int64_t)offload));
    field(v, report, "cpu_elements", integer((int64_t)(x.n - offload)));
    field(v, report, "tiles", integer((int64_t)tiles));
    field(v, report, "slots", integer((int64_t)slots));
    field(v, report, "upload_bytes", integer((int64_t)(2 * offload * width)));
    field(v, report, "download_bytes", integer((int64_t)(offload * width)));
    field(v, report, "device_workspace_bytes", integer((int64_t)device_bytes));
    field(v, report, "synchronizations", integer(waits));
    field(v, report, "wait_seconds", number(waiting));
    return objval(report);
}

static Val complete(VM *v, Val arg, bool poll) {
    if (!isobj(arg, O_DEVICE_EVENT))
        vmerror_kind(v, "type", "expected a device event");
    Event *e = (Event *)(arg.o + 1);
    bool done = true;
#ifdef ARDA_OPENCL
    if (e->handle) {
        cl_int status = poll ? CL_SUCCESS : clWaitForEvents(1, &e->handle);
        reap(v);
        require_cl(v, status, "device event wait");
        cl_int command_status;
        require_cl(v,
                   clGetEventInfo(e->handle, CL_EVENT_COMMAND_EXECUTION_STATUS,
                                  sizeof command_status, &command_status, NULL),
                   "device event status");
        done = command_status <= CL_COMPLETE;
        if (command_status < 0)
            require_cl(v, command_status, "device command");
    }
#endif
    if (!poll)
        return e->result ? objval(e->result) : nil();
    Obj *map = newobj(v, O_MAP);
    field(v, map, "complete", boolean(done));
    field(v, map, "transfer_bytes", integer((int64_t)e->transfer));
    field(v, map, "staging_bytes", integer((int64_t)e->staging));
    return objval(map);
}

static Val describe(VM *v, int backend) {
    const Backend *b = get_backend(v, backend);
    Obj *map = newobj(v, O_MAP);
    Obj *ops = list(v);
    if (b->available)
        for (int i = 0; i < KERNELS; i++)
            append(v, ops, word(v, kernels[i]));
    field(v, map, "available", boolean(b->available));
    field(v, map, "name", word(v, b->name));
    field(v, map, "backend", word(v, backends[backend]));
    field(v, map, "float32", boolean(b->available));
    field(v, map, "float64", boolean(b->fp64));
    field(v, map, "asynchronous", boolean(backend != CPU && b->available));
    field(v, map, "kernels", objval(ops));
    field(v, map, "global_bytes", b->physical ? integer((int64_t)b->physical) : nil());
    field(v, map, "max_allocation_bytes", integer((int64_t)b->max_allocation));
    field(v, map, "budget_bytes", integer((int64_t)b->limit));
    field(v, map, "allocated_bytes", integer((int64_t)b->bytes));
    return objval(map);
}

void device_mark_roots(VM *v) {
    for (Obj *o = v->devices ? v->devices->pending : NULL; o; o = ((Event *)(o + 1))->next)
        markobj(v, o);
}

void device_trace(VM *v, Obj *object) {
    if (object->type == O_DEVICE_BUFFER) {
        markobj(v, ((DeviceBuffer *)(object + 1))->host);
    } else if (object->type == O_DEVICE_CSR) {
        markobj(v, ((DeviceCSR *)(object + 1))->matrix);
    } else {
        const Event *e = (const Event *)(object + 1);
        markobj(v, e->result);
        markobj(v, e->stage);
        for (int i = 0; i < 3; i++)
            markobj(v, e->refs[i]);
    }
}

void device_release(VM *v, Obj *object) {
    if (object->type == O_DEVICE_BUFFER) {
        DeviceBuffer *b = (DeviceBuffer *)(object + 1);
#ifdef ARDA_OPENCL
        if (b->writer)
            clReleaseEvent(b->writer);
        if (b->storage)
            clReleaseMemObject(b->storage);
        b->writer = NULL;
        b->storage = NULL;
#endif
        v->devices->backend[b->backend].bytes -= b->allocation;
        b->allocation = 0;
    } else if (object->type == O_DEVICE_CSR) {
        DeviceCSR *c = (DeviceCSR *)(object + 1);
#ifdef ARDA_OPENCL
        if (c->row)
            clReleaseMemObject(c->row);
        if (c->col)
            clReleaseMemObject(c->col);
        if (c->values)
            clReleaseMemObject(c->values);
#endif
        v->devices->backend[c->backend].bytes -= c->bytes;
    }
#ifdef ARDA_OPENCL
    else {
        Event *e = (Event *)(object + 1);
        if (e->handle)
            clReleaseEvent(e->handle);
    }
#endif
}

void device_drain(VM *v) {
#ifdef ARDA_OPENCL
    if (!v->devices)
        return;
    for (int i = OPENCL; i < BACKENDS; i++)
        if (v->devices->backend[i].queue)
            clFinish(v->devices->backend[i].queue);
    for (Obj *o = v->devices->pending; o; o = ((Event *)(o + 1))->next)
        clWaitForEvents(1, &((Event *)(o + 1))->handle);
    reap(v);
#else
    (void)v;
#endif
}

void device_destroy(VM *v) {
#ifdef ARDA_OPENCL
    if (v->devices)
        for (int i = OPENCL; i < BACKENDS; i++) {
            Backend *b = v->devices->backend + i;
            for (int j = 0; j < 2; j++)
                if (b->program[j])
                    clReleaseProgram(b->program[j]);
            if (b->queue)
                clReleaseCommandQueue(b->queue);
            if (b->context)
                clReleaseContext(b->context);
        }
#endif
    free(v->devices);
    v->devices = NULL;
}

const char *device_name(int id) {
    int method = id - DEVICE_BASE;
    return method >= 0 && (size_t)method < sizeof names / sizeof *names ? names[method] : NULL;
}

Obj *device_module(VM *v) {
    return named_native_module(v, "device", names, sizeof names / sizeof *names, DEVICE_BASE);
}

Val device_call(VM *v, int id, int argc, Val *a) {
    static const int min[] = {1, 1, 1, 3, 2, 1, 2, 3, 1, 1, 1, 6};
    static const int max[] = {1, 1, 2, 3, 2, 1, 3, 5, 1, 1, 1, 6};
    _Static_assert(sizeof min / sizeof *min == sizeof names / sizeof *names, "device arities");
    _Static_assert(sizeof max / sizeof *max == sizeof names / sizeof *names, "device arities");
    int op = id - DEVICE_BASE;
    if (op < AVAILABLE || op > HYBRID || argc < min[op] || argc > max[op])
        vmerror_kind(v, "arity", "invalid device argument count");
#ifdef ARDA_OPENCL
    if (v->devices)
        reap(v);
#endif
    if (op == UPLOAD)
        return upload(v, a[0], a[1]);
    if (op == DOWNLOAD)
        return download(v, a[0]);
    if (op == ENQUEUE)
        return enqueue(v, argc, a);
    if (op == WAIT || op == POLL)
        return complete(v, a[0], op == POLL);
    if (op == HYBRID)
        return hybrid(v, a);
    int target = backend_id(v, a[0]);
    if (op == AVAILABLE)
        return boolean(get_backend(v, target)->available);
    if (op == INFO)
        return describe(v, target);
    Backend *b = require_backend(v, target);
    if (op == BUDGET) {
        if (argc == 2) {
            if (a[1].t != V_INT || a[1].i < 0 || (uint64_t)a[1].i > PTRDIFF_MAX ||
                (uint64_t)a[1].i < b->bytes || (b->physical && (uint64_t)a[1].i > b->physical))
                vmerror_kind(v, "memory_budget", "invalid device budget for live allocations");
            b->limit = (size_t)a[1].i;
        }
        return integer((int64_t)b->limit);
    }
    if (op == ALLOC) {
        int dims[8];
        int rank = typed_dimensions(v, a[1], dims);
        DType dtype = dtype_parse(v, a[2]);
        return objval(new_buffer(v, target, typed_layout(v, dtype, rank, dims)));
    }
    if (op == CSR)
        return make_csr(v, target, a[1], argc == 3 ? dtype_parse(v, a[2]) : DT_F64);
#ifdef ARDA_OPENCL
    if (target != CPU) {
        int status = clFinish(b->queue);
        reap(v);
        if (status == CL_SUCCESS)
            status = b->async_error;
        b->async_error = 0;
        require_cl(v, status, "device synchronization");
    }
#endif
    return nil();
}
