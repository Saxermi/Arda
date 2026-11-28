#include "model_internal.h"
#include "tensor_file.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

bool model_problem(Model *file, const char *code, const char *message) {
    if (!file->error) {
        file->error_code = code;
        file->error = message;
    }
    return false;
}

bool model_read(const Model *file, uint64_t offset, void *dest, size_t bytes) {
    if (offset > file->bytes || bytes > file->bytes - offset)
        return false;
    unsigned char *out = dest;
    while (bytes) {
        size_t request = bytes > 1048576 ? 1048576 : bytes;
        ssize_t n = pread(file->fd, out, request, (off_t)offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        out += n;
        offset += (uint64_t)n;
        bytes -= (size_t)n;
    }
    return true;
}

bool model_allocate(Model *file, uint64_t count) {
    if (count > MODEL_MAX_ENTRIES)
        return model_problem(file, "limit", "model tensor count exceeds the supported limit");
    ModelTensor *items = calloc((size_t)count + 1, sizeof *items);
    if (!items)
        return model_problem(file, "allocation", "cannot allocate model metadata");
    file->items = items;
    file->count = (size_t)count;
    return true;
}

bool model_layout(Model *file, ModelTensor *item, DType type, unsigned rank, const int *shape) {
    if (rank < 1 || rank > 8 || !typed_layout_checked(type, (int)rank, shape, &item->tensor))
        return model_problem(file, "shape", "model tensor shape exceeds supported dimensions");
    return true;
}

static int by_name(const void *a, const void *b) {
    return strcmp(((const ModelTensor *)a)->name, ((const ModelTensor *)b)->name);
}

static int by_extent(const void *a, const void *b) {
    const ModelTensor *x = a, *y = b;
    if (x->start != y->start)
        return x->start < y->start ? -1 : 1;
    return (x->end > y->end) - (x->end < y->end);
}

static bool layout_valid(Model *file, bool gguf) {
    qsort(file->items, file->count, sizeof *file->items, by_name);
    for (size_t i = 1; i < file->count; i++)
        if (!strcmp(file->items[i - 1].name, file->items[i].name))
            return model_problem(file, "file_format", "duplicate model tensor name");
    qsort(file->items, file->count, sizeof *file->items, by_extent);
    uint64_t end = 0, payload = file->bytes - file->data;
    for (size_t i = 0; i < file->count; i++) {
        const ModelTensor *item = file->items + i;
        if (item->start < end || item->end < item->start || item->end > payload ||
            (gguf ? item->start % file->alignment != 0 : item->start != end))
            return model_problem(file, "file_format",
                                 "invalid, overlapping or noncontiguous model extents");
        end = item->end;
    }
    if (!gguf && end != payload)
        return model_problem(file, "file_format", "SafeTensors data do not cover the payload");
    return true;
}

static void close_model(Model *file) {
    for (size_t i = 0; i < file->count; i++)
        free(file->items[i].name);
    free(file->items);
    close(file->fd);
}

static _Noreturn void reject(VM *v, Model *file) {
    close_model(file);
    vmerror_kind(v, file->error_code ? file->error_code : "file_format", "%s",
                 file->error ? file->error : "invalid model header");
}

static void field(VM *v, Obj *m, const char *key, Val value) {
    tableset(v, m, &m->as.map.tab, key, value);
}

static Val info(VM *v, const Model *file, bool gguf) {
    Obj *out = newobj(v, O_MAP), *tensors = newobj(v, O_MAP);
    field(v, out, "format", objval(string(v, gguf ? "gguf" : "safetensors")));
    field(v, out, "metadata_keys", integer((int64_t)file->metadata));
    field(v, out, "data_offset", integer((int64_t)file->data));
    field(v, out, "tensors", objval(tensors));
    for (size_t i = 0; i < file->count; i++) {
        const ModelTensor *item = file->items + i;
        Obj *meta = newobj(v, O_MAP), *shape = list(v);
        for (int axis = 0; axis < item->tensor.rank; axis++)
            append(v, shape, integer(item->tensor.shape[axis]));
        field(v, meta, "dtype", objval(string(v, dtype_info[item->tensor.dtype].name)));
        field(v, meta, "shape", objval(shape));
        field(v, meta, "offset", integer((int64_t)item->start));
        field(v, meta, "bytes", integer((int64_t)(item->end - item->start)));
        field(v, tensors, item->name, objval(meta));
    }
    return objval(out);
}

static bool same_file(Model *file, const struct stat *initial) {
    struct stat current;
    return !fstat(file->fd, &current) && initial->st_size == current.st_size &&
           initial->st_mtim.tv_sec == current.st_mtim.tv_sec &&
           initial->st_mtim.tv_nsec == current.st_mtim.tv_nsec;
}

static Val import_model(VM *v, const char *path, const char *name) {
    vm_require_file_access(v);
    tensor_file_require_little_endian(v);
    Model file = {.fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    if (file.fd < 0)
        vmerror_kind(v, "io", "cannot open model file");
    struct stat initial;
    if (fstat(file.fd, &initial) || !S_ISREG(initial.st_mode) || initial.st_size < 8) {
        model_problem(&file, "file_format", "expected a regular GGUF or SafeTensors file");
        reject(v, &file);
    }
    file.bytes = (uint64_t)initial.st_size;
    unsigned char magic[4];
    if (!model_read(&file, 0, magic, sizeof magic))
        reject(v, &file);
    bool gguf = !memcmp(magic, "GGUF", 4);
    if (!(gguf ? model_gguf(&file) : model_safetensors(&file)) || !layout_valid(&file, gguf))
        reject(v, &file);
    if (!same_file(&file, &initial)) {
        model_problem(&file, "mutation", "model file changed during header read");
        reject(v, &file);
    }
    if (!name) {
        Val result = info(v, &file, gguf);
        close_model(&file);
        return result;
    }
    size_t i = 0;
    while (i < file.count && strcmp(name, file.items[i].name))
        i++;
    if (i == file.count) {
        model_problem(&file, "not_found", "model tensor name is absent");
        reject(v, &file);
    }
    const ModelTensor *item = file.items + i;
    size_t bytes = (size_t)(item->end - item->start);
    if (!typed_materializable(&item->tensor) || bytes > tensor_memory_available(v)) {
        model_problem(&file, "memory_budget",
                      "model tensor exceeds the heap tensor limit or budget");
        reject(v, &file);
    }
    TypedTensor tensor = item->tensor;
    tensor.buffer = buffer_new(v, bytes);
    bool read = model_read(&file, file.data + item->start, tensor.buffer->as.buffer.data, bytes);
    bool unchanged = same_file(&file, &initial);
    close_model(&file);
    if (!read || !unchanged) {
        tensor_buffer_discard(v, tensor.buffer);
        vmerror_kind(v, !unchanged ? "mutation" : "io", "model tensor read did not complete");
    }
    return objval(typed_wrap(v, tensor));
}

Obj *model_module(VM *v) {
    const char *const names[] = {"inspect", "load"};
    return named_native_module(v, "model", names, sizeof names / sizeof *names, MODEL_BASE);
}

Val model_call(VM *v, int id, int argc, Val *args) {
    if (id == MODEL_BASE && argc == 1)
        return import_model(v, asstr(v, args[0]), NULL);
    if (id == MODEL_BASE + 1 && argc == 2)
        return import_model(v, asstr(v, args[0]), asstr(v, args[1]));
    vmerror_kind(v, "arity", "model.inspect takes a path and model.load takes a path and name");
}
