#include "host_internal.h"
#include "sparse_internal.h"
#include "typed_tensor.h"
#include "../include/arda.h"

struct ArdaVM {
    VM core;
    ArdaError error;
    bool busy;
};

struct ArdaValue {
    HostRoot root;
    ArdaVM *owner;
    size_t references;
};

struct ArdaPin {
    ArdaValue *value;
};

_Static_assert(ARDA_DTYPE_F64 == DT_F64 + 1 && ARDA_DTYPE_C128 == DT_C128 + 1,
               "public dtype numbering");

static int error(ArdaVM *vm, int status, const char *code, const char *message, int line) {
    vm->error.status = status;
    vm->error.line = line;
    snprintf(vm->error.code, sizeof vm->error.code, "%s", code);
    snprintf(vm->error.message, sizeof vm->error.message, "%s", message);
    return status;
}

static int available(ArdaVM *vm) {
    return !vm ? ARDA_ARGUMENT : vm->busy ? ARDA_BUSY : ARDA_OK;
}

static int failure(ArdaVM *vm) {
    return error(vm, ARDA_RUNTIME, vm->core.host_error_code, vm->core.error, vm->core.line);
}

static int new_handle(ArdaVM *vm, ArdaValue **out) {
    if (out)
        *out = NULL;
    int status = available(vm);
    if (status || !out)
        return status ? status : ARDA_ARGUMENT;
    *out = malloc(sizeof **out);
    if (!*out)
        return error(vm, ARDA_NOMEM, "allocation", "cannot allocate host handle", 0);
    return ARDA_OK;
}

static void root_handle(ArdaVM *vm, ArdaValue *handle, Val value) {
    HostRoot *first = vm->core.host_roots;
    *handle = (ArdaValue){.root = {.next = first, .value = value}, .owner = vm, .references = 1};
    if (first)
        first->prev = &handle->root;
    vm->core.host_roots = &handle->root;
    barrier(&vm->core, NULL, value);
}

static int wrap(ArdaVM *vm, Val value, ArdaValue **out) {
    int status = new_handle(vm, out);
    if (!status)
        root_handle(vm, *out, value);
    return status;
}

uint32_t arda_abi_version(void) {
    return ARDA_ABI_VERSION;
}

const char *arda_version(void) {
    return ARDA_VERSION;
}

int arda_vm_new(uint32_t abi, uint32_t flags, ArdaVM **out) {
    if (!out)
        return ARDA_ARGUMENT;
    *out = NULL;
    if (abi != ARDA_ABI_VERSION)
        return ARDA_ABI;
    if (flags & ~(ARDA_VM_FILE_IO | ARDA_VM_GC_STRESS))
        return ARDA_ARGUMENT;
    ArdaVM *vm = calloc(1, sizeof *vm);
    if (!vm)
        return ARDA_NOMEM;
    vm_init(&vm->core, (flags & ARDA_VM_GC_STRESS) != 0);
    vm->core.embedded = true;
    vm->core.no_file_io = !(flags & ARDA_VM_FILE_IO);
    *out = vm;
    return ARDA_OK;
}

int arda_vm_free(ArdaVM *vm) {
    int status = available(vm);
    if (status)
        return status;
    if (vm->core.host_roots)
        return ARDA_BUSY;
    vm->busy = true;
    vm_destroy(&vm->core);
    free(vm);
    return ARDA_OK;
}

const ArdaError *arda_last_error(const ArdaVM *vm) {
    return vm ? &vm->error : NULL;
}

int arda_collect(ArdaVM *vm) {
    int status = available(vm);
    if (status)
        return status;
    vm->busy = true;
    gcfull(&vm->core);
    vm->busy = false;
    return ARDA_OK;
}

int arda_vm_limits(ArdaVM *vm, uint64_t instructions, size_t managed_bytes) {
    int status = available(vm);
    if (status)
        return status;
    vm->core.instruction_limit = instructions;
    vm->core.vm_byte_limit = managed_bytes ? managed_bytes : SIZE_MAX;
    return ARDA_OK;
}

int arda_retain(ArdaValue *value) {
    if (!value)
        return ARDA_ARGUMENT;
    if (value->references == SIZE_MAX)
        return ARDA_LIMIT;
    value->references++;
    return ARDA_OK;
}

void arda_release(ArdaValue *value) {
    if (!value || --value->references)
        return;
    HostRoot *root = &value->root;
    if (root->prev)
        root->prev->next = root->next;
    else
        value->owner->core.host_roots = root->next;
    if (root->next)
        root->next->prev = root->prev;
    free(value);
}

int arda_eval(ArdaVM *vm, const char *source, const char *path) {
    int status = available(vm);
    if (status || !source)
        return status ? status : ARDA_ARGUMENT;
    Proto *p;
    char message[sizeof vm->error.message];
    FrontLocation location;
    if (prepare_source_at(source, path ? path : "<host>", FRONT_COMPILE, &p, message,
                          sizeof message, &location))
        return error(vm, ARDA_COMPILE, "compile_error", message, location.line);
    vm->busy = true;
    remember_proto(&vm->core, p);
    status = vm_run(&vm->core, p);
    vm->core.host_result = nil();
    vm->busy = false;
    return status ? failure(vm) : ARDA_OK;
}

int arda_get(ArdaVM *vm, const char *name, ArdaValue **out) {
    if (out)
        *out = NULL;
    int status = available(vm);
    if (status || !name || !*name || !out)
        return status ? status : ARDA_ARGUMENT;
    Entry *entry = tablefind(&vm->core.global->as.env.tab, name);
    if (!entry)
        entry = tablefind(&vm->core.builtins->as.env.tab, name);
    return entry ? wrap(vm, entry->val, out) : ARDA_NOT_FOUND;
}

int arda_set(ArdaVM *vm, const char *name, const ArdaValue *value) {
    int status = available(vm);
    if (status || !name || !*name || !value || value->owner != vm)
        return status ? status : ARDA_ARGUMENT;
    Obj *global = vm->core.global;
    tableset(&vm->core, global, &global->as.env.tab, name, value->root.value);
    return ARDA_OK;
}

int arda_call(ArdaVM *vm, const ArdaValue *function, size_t argc, const ArdaValue *const *args,
              ArdaValue **out) {
    if (out)
        *out = NULL;
    int status = available(vm);
    if (status || !function || function->owner != vm || argc >= ARDA_MAX_STACK || (argc && !args) ||
        !out)
        return status ? status : ARDA_ARGUMENT;
    for (size_t i = 0; i < argc; i++)
        if (!args[i] || args[i]->owner != vm)
            return ARDA_ARGUMENT;
    Val *values = malloc((argc + 1) * sizeof *values);
    if (!values)
        return error(vm, ARDA_NOMEM, "allocation", "cannot allocate host arguments", 0);
    values[0] = function->root.value;
    for (size_t i = 0; i < argc; i++)
        values[i + 1] = args[i]->root.value;
    vm->busy = true;
    status = vm_run_call(&vm->core, values, (int)argc + 1);
    vm->busy = false;
    free(values);
    status = status ? failure(vm) : wrap(vm, vm->core.host_result, out);
    vm->core.host_result = nil();
    return status;
}

int arda_value_type(const ArdaValue *value) {
    if (!value)
        return ARDA_OTHER;
    Val x = value->root.value;
    switch (x.t) {
    case V_NIL:
        return ARDA_NIL;
    case V_BOOL:
        return ARDA_BOOL;
    case V_INT:
        return ARDA_INT;
    case V_NUM:
        return ARDA_REAL;
    case V_OBJ:
        switch (x.o->type) {
        case O_STRING:
            return ARDA_STRING;
        case O_ARRAY:
        case O_TYPED_TENSOR:
            return ARDA_TENSOR;
        case O_SPARSE:
            return x.o->as.sparse.csr ? ARDA_CSR : ARDA_OTHER;
        default:
            break;
        }
        break;
    default:
        break;
    }
    return ARDA_OTHER;
}

int arda_make_nil(ArdaVM *vm, ArdaValue **out) {
    return wrap(vm, nil(), out);
}

int arda_make_bool(ArdaVM *vm, int value, ArdaValue **out) {
    return wrap(vm, boolean(value), out);
}

int arda_make_int(ArdaVM *vm, int64_t value, ArdaValue **out) {
    return wrap(vm, integer(value), out);
}

int arda_make_real(ArdaVM *vm, double value, ArdaValue **out) {
    return wrap(vm, number(value), out);
}

int arda_make_string(ArdaVM *vm, const char *value, ArdaValue **out) {
    if (out)
        *out = NULL;
    if (!value || !utf8valid(value))
        return ARDA_ARGUMENT;
    int status = new_handle(vm, out);
    if (!status)
        root_handle(vm, *out, objval(string(&vm->core, value)));
    return status;
}

int arda_read_bool(const ArdaValue *value, int *out) {
    if (!value || !out)
        return ARDA_ARGUMENT;
    if (value->root.value.t != V_BOOL)
        return ARDA_TYPE;
    *out = value->root.value.n != 0;
    return ARDA_OK;
}

int arda_read_int(const ArdaValue *value, int64_t *out) {
    if (!value || !out)
        return ARDA_ARGUMENT;
    if (value->root.value.t != V_INT)
        return ARDA_TYPE;
    *out = value->root.value.i;
    return ARDA_OK;
}

int arda_read_real(const ArdaValue *value, double *out) {
    if (!value || !out)
        return ARDA_ARGUMENT;
    if (value->root.value.t != V_NUM)
        return ARDA_TYPE;
    *out = value->root.value.n;
    return ARDA_OK;
}

int arda_read_string(const ArdaValue *value, const char **out) {
    if (!value || !out)
        return ARDA_ARGUMENT;
    if (!isobj(value->root.value, O_STRING))
        return ARDA_TYPE;
    *out = value->root.value.o->as.str.s;
    return ARDA_OK;
}

static size_t alignment(DType dtype) {
    switch (dtype) {
    case DT_F64:
    case DT_C128:
        return _Alignof(double);
    case DT_I64:
        return _Alignof(int64_t);
    case DT_F32:
    case DT_C64:
        return _Alignof(float);
    case DT_I32:
        return _Alignof(int32_t);
    case DT_F16:
    case DT_BF16:
        return _Alignof(uint16_t);
    default:
        return 1;
    }
}

/* Complete all fallible work before linking any object or accepting callbacks. */
static int host_tensor_new(ArdaVM *vm, TypedTensor layout, size_t bytes, const void *borrowed,
                           ArdaRelease release, void *context, ArdaValue **out) {
    VM *v = &vm->core;
    if (bytes > tensor_memory_available(v) || v->bytes > SIZE_MAX - 2 * sizeof(Obj) ||
        (!release && bytes > SIZE_MAX - 2 * sizeof(Obj) - v->bytes))
        return error(vm, ARDA_LIMIT, "memory_budget", "tensor memory budget exceeded", 0);
    ArdaValue *handle;
    int status = new_handle(vm, &handle);
    if (status)
        return status;
    Obj *tensor = calloc(1, sizeof *tensor);
    Obj *buffer = tensor ? calloc(1, sizeof *buffer) : NULL;
    void *memory = NULL;
    bool ready = buffer && (!v->marking || gc_reserve_gray(v, 2));
    if (ready) {
        tensor_heap_prepare(v, bytes);
        if (!release) {
            memory = calloc(1, bytes ? bytes : 1);
            ready = memory != NULL;
        }
    }
    if (!ready) {
        free(buffer);
        free(tensor);
        free(handle);
        return error(vm, ARDA_NOMEM, "allocation", "cannot allocate tensor", 0);
    }
    gc_adopt_object(v, buffer, O_BUFFER, 0);
    if (release)
        buffer_init_borrowed(v, buffer, borrowed, bytes, release, context);
    else
        buffer_init_owned(v, buffer, memory, bytes);
    gc_adopt_object(v, tensor, O_TYPED_TENSOR, 0);
    layout.buffer = buffer;
    layout.readonly = release != NULL;
    tensor->as.tensor = layout;
    root_handle(vm, handle, objval(tensor));
    *out = handle;
    return ARDA_OK;
}

static int import_tensor(ArdaVM *vm, const ArdaTensor *src, ArdaRelease release, void *context,
                         ArdaValue **out) {
    if (out)
        *out = NULL;
    int status = available(vm);
    if (status || !src || !out || src->rank < 1 || src->rank > ARDA_MAX_RANK || src->dtype < 1 ||
        src->dtype > DT_COUNT || (src->bytes && !src->data))
        return status ? status : ARDA_ARGUMENT;
    int shape[ARDA_MAX_RANK];
    for (unsigned i = 0; i < src->rank; i++)
        shape[i] = src->shape[i];
    TypedTensor layout;
    DType dtype = (DType)(src->dtype - 1);
    if (!typed_layout_checked(dtype, (int)src->rank, shape, &layout) ||
        (!release && !typed_materializable(&layout)) ||
        src->bytes != layout.n * dtype_info[dtype].size)
        return ARDA_ARGUMENT;
    if (release && (uintptr_t)src->data % alignment(dtype))
        return ARDA_ARGUMENT;
    static const max_align_t empty = {0};
    const void *borrowed = src->data ? src->data : &empty;
    status = host_tensor_new(vm, layout, src->bytes, borrowed, release, context, out);
    if (status == ARDA_OK && !release && src->bytes)
        memcpy((*out)->root.value.o->as.tensor.buffer->as.buffer.data, src->data, src->bytes);
    return status;
}

int arda_tensor_copy(ArdaVM *vm, const ArdaTensor *tensor, ArdaValue **out) {
    return import_tensor(vm, tensor, NULL, NULL, out);
}

int arda_tensor_borrow(ArdaVM *vm, const ArdaTensor *tensor, ArdaRelease release, void *context,
                       ArdaValue **out) {
    if (!release) {
        if (out)
            *out = NULL;
        return ARDA_ARGUMENT;
    }
    return import_tensor(vm, tensor, release, context, out);
}

static int make_pin(ArdaValue *value, ArdaPin **out) {
    ArdaPin *pin = malloc(sizeof *pin);
    if (!pin)
        return ARDA_NOMEM;
    int status = arda_retain(value);
    if (status) {
        free(pin);
        return status;
    }
    pin->value = value;
    *out = pin;
    return ARDA_OK;
}

int arda_tensor_pin(ArdaValue *value, ArdaTensor *out, ArdaPin **pin) {
    if (pin)
        *pin = NULL;
    if (!value || !out || !pin)
        return ARDA_ARGUMENT;
    if (arda_value_type(value) != ARDA_TENSOR)
        return ARDA_TYPE;
    TypedTensor t = typed_tensor(&value->owner->core, value->root.value);
    if (!typed_contiguous(&t))
        return ARDA_UNAVAILABLE;
    int status = make_pin(value, pin);
    if (status)
        return status;
    *out = (ArdaTensor){.data = typed_element(&t, (ptrdiff_t)t.offset),
                        .bytes = t.n * dtype_info[t.dtype].size,
                        .dtype = (uint32_t)t.dtype + 1,
                        .rank = (uint32_t)t.rank};
    for (int i = 0; i < t.rank; i++)
        out->shape[i] = t.shape[i];
    return ARDA_OK;
}

int arda_tensor_clone(const ArdaValue *value, ArdaValue **out) {
    if (out)
        *out = NULL;
    if (!value || !out)
        return ARDA_ARGUMENT;
    if (arda_value_type(value) != ARDA_TENSOR)
        return ARDA_TYPE;
    ArdaVM *vm = value->owner;
    VM *v = &vm->core;
    TypedTensor t = typed_tensor(v, value->root.value);
    size_t width = dtype_info[t.dtype].size, bytes = t.n * width;
    if (!typed_materializable(&t) || bytes > tensor_memory_available(v))
        return error(vm, ARDA_LIMIT, "memory_budget", "tensor copy exceeds heap or budget", 0);
    TypedTensor packed;
    if (!typed_layout_checked(t.dtype, t.rank, t.shape, &packed))
        return ARDA_ARGUMENT;
    int status = host_tensor_new(vm, packed, bytes, NULL, NULL, NULL, out);
    if (status)
        return status;
    unsigned char *data = (*out)->root.value.o->as.tensor.buffer->as.buffer.data;
    if (t.n && typed_contiguous(&t))
        memcpy(data, typed_element(&t, (ptrdiff_t)t.offset), bytes);
    else
        for (size_t i = 0; i < t.n; i++)
            memcpy(data + i * width, typed_element(&t, typed_offset(&t, i)), width);
    return ARDA_OK;
}

int arda_csr_copy(ArdaVM *vm, const ArdaCSR *csr, ArdaValue **out) {
    if (out)
        *out = NULL;
    int status = available(vm);
    if (status || !csr || !out || !csr->offsets || (csr->nnz && (!csr->columns || !csr->values)))
        return status ? status : ARDA_ARGUMENT;
    if ((uint64_t)csr->rows + 1 > SIZE_MAX / sizeof(size_t) ||
        csr->nnz > SIZE_MAX / (sizeof(uint32_t) + sizeof(double)))
        return ARDA_LIMIT;
    size_t rows = (size_t)csr->rows + 1, offsets = rows * sizeof(size_t);
    size_t entries = csr->nnz * (sizeof(uint32_t) + sizeof(double));
    VM *v = &vm->core;
    if (entries > SIZE_MAX - offsets || v->bytes > SIZE_MAX - sizeof(Obj) ||
        offsets + entries > SIZE_MAX - sizeof(Obj) - v->bytes ||
        offsets + entries > v->sparse_limit - v->sparse_bytes ||
        offsets + entries > (uintmax_t)INT64_MAX - v->sparse_bytes)
        return error(vm, ARDA_LIMIT, "memory_budget", "sparse memory budget exceeded", 0);
    if (csr->offsets[0] || csr->offsets[rows - 1] != csr->nnz)
        return ARDA_ARGUMENT;
    for (size_t r = 0; r + 1 < rows; r++) {
        size_t begin = csr->offsets[r], end = csr->offsets[r + 1];
        if (end < begin || end > csr->nnz)
            return ARDA_ARGUMENT;
        for (size_t i = begin; i < end; i++) {
            if (csr->columns[i] >= csr->cols ||
                (i > begin && csr->columns[i] <= csr->columns[i - 1]) ||
                !isfinite(csr->values[i]) || csr->values[i] == 0.0)
                return ARDA_ARGUMENT;
        }
    }
    ArdaValue *handle;
    status = new_handle(vm, &handle);
    if (status)
        return status;
    Obj *obj = calloc(1, sizeof *obj);
    size_t *row_offsets = obj ? malloc(offsets) : NULL;
    uint32_t *columns = row_offsets && csr->nnz ? malloc(csr->nnz * sizeof *columns) : NULL;
    double *values = columns ? malloc(csr->nnz * sizeof *values) : NULL;
    if (!row_offsets || (csr->nnz && !values) || (v->marking && !gc_reserve_gray(v, 1))) {
        free(values);
        free(columns);
        free(row_offsets);
        free(obj);
        free(handle);
        return error(vm, ARDA_NOMEM, "allocation", "cannot allocate CSR matrix", 0);
    }
    memcpy(row_offsets, csr->offsets, offsets);
    if (csr->nnz) {
        memcpy(columns, csr->columns, csr->nnz * sizeof *columns);
        memcpy(values, csr->values, csr->nnz * sizeof *values);
    }
    gc_adopt_object(v, obj, O_SPARSE, 0);
    obj->as.sparse = (Sparse){.rows = csr->rows,
                              .cols = csr->cols,
                              .csr = true,
                              .nnz = csr->nnz,
                              .offset = row_offsets,
                              .col = columns,
                              .values = values};
    account(v, obj, 0, offsets + entries);
    root_handle(vm, handle, objval(obj));
    *out = handle;
    return ARDA_OK;
}

int arda_csr_pin(ArdaValue *value, ArdaCSR *out, ArdaPin **pin) {
    if (pin)
        *pin = NULL;
    if (!value || !out || !pin)
        return ARDA_ARGUMENT;
    if (arda_value_type(value) != ARDA_CSR)
        return ARDA_TYPE;
    int status = make_pin(value, pin);
    if (status)
        return status;
    const Sparse *s = &value->root.value.o->as.sparse;
    *out = (ArdaCSR){s->nnz, s->rows, s->cols, s->offset, s->col, s->values};
    return ARDA_OK;
}

void arda_unpin(ArdaPin *pin) {
    if (pin) {
        arda_release(pin->value);
        free(pin);
    }
}

int arda_bind_foreign(ArdaVM *vm, const char *name, ArdaForeign target, uint32_t result,
                      size_t argc, const uint32_t *parameters) {
    int status = available(vm);
    if (status || !name || !*name || !target)
        return status ? status : ARDA_ARGUMENT;
    return host_register_foreign(&vm->core, name, target, result, argc, parameters);
}

int arda_describe_foreign(ArdaVM *vm, const ArdaValue *function, const ArdaDescriptor *descriptor) {
    int status = available(vm);
    if (status || !function || function->owner != vm || !descriptor)
        return status ? status : ARDA_ARGUMENT;
    if (descriptor->version != ARDA_DESCRIPTOR_VERSION)
        return ARDA_ABI;
    Val target = function->root.value;
    if (!isobj(target, O_HOST_FOREIGN))
        return ARDA_TYPE;
    if (!descriptor->provider || !*descriptor->provider)
        return ARDA_ARGUMENT;
    const char *const keys[] = {"provider",    "provider_version", "algorithm",
                                "assumptions", "complexity",       "reference"};
    const char *const texts[] = {descriptor->provider,   descriptor->provider_version,
                                 descriptor->algorithm,  descriptor->assumptions,
                                 descriptor->complexity, descriptor->reference};
    for (size_t i = 0; i < sizeof texts / sizeof *texts; i++)
        if (texts[i] && (strnlen(texts[i], 2049) > 2048 || !utf8valid(texts[i])))
            return ARDA_ARGUMENT;
    VM *v = &vm->core;
    Obj *map = newobj(v, O_MAP);
    for (size_t i = 0; i < sizeof texts / sizeof *texts; i++)
        if (texts[i])
            tableset(v, map, &map->as.map.tab, keys[i], objval(string(v, texts[i])));
    host_set_foreign_descriptor(v, target.o, map);
    return ARDA_OK;
}
