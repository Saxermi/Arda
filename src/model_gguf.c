#include "model_internal.h"
#include "record_io.h"

typedef struct {
    Model *file;
    uint64_t pos, limit, buffer_at;
    size_t buffered;
    unsigned char buffer[8192];
} Reader;

static bool read_next(Reader *r, void *data, uint64_t bytes) {
    if (bytes > r->limit - r->pos) {
        if (bytes <= r->file->bytes - r->pos)
            model_problem(r->file, "limit", "GGUF header exceeds 16 MiB");
        return false;
    }
    if (!data) {
        r->pos += bytes;
        return true;
    }
    unsigned char *dest = data;
    while (bytes) {
        if (!r->buffered || r->pos < r->buffer_at || r->pos - r->buffer_at >= r->buffered) {
            uint64_t remain = r->limit - r->pos;
            r->buffered = remain < sizeof r->buffer ? (size_t)remain : sizeof r->buffer;
            r->buffer_at = r->pos;
            if (!model_read(r->file, r->pos, r->buffer, r->buffered))
                return false;
        }
        size_t offset = (size_t)(r->pos - r->buffer_at), count = r->buffered - offset;
        if (bytes < count)
            count = (size_t)bytes;
        memcpy(dest, r->buffer + offset, count);
        dest += count;
        r->pos += count;
        bytes -= count;
    }
    return true;
}

static bool read64(Reader *r, uint64_t *value) {
    unsigned char bytes[8];
    if (!read_next(r, bytes, sizeof bytes))
        return false;
    *value = record_u64(bytes);
    return true;
}

static bool read32(Reader *r, uint32_t *value) {
    unsigned char bytes[8] = {0};
    if (!read_next(r, bytes, 4))
        return false;
    *value = (uint32_t)record_u64(bytes);
    return true;
}

static char *read_string(Reader *r, size_t cap) {
    uint64_t bytes;
    if (!read64(r, &bytes) || bytes > cap || bytes > r->limit - r->pos)
        return NULL;
    char *text = malloc((size_t)bytes + 1);
    if (!text) {
        model_problem(r->file, "allocation", "cannot allocate GGUF string");
        return NULL;
    }
    text[bytes] = 0;
    if (!read_next(r, text, bytes) || memchr(text, 0, (size_t)bytes) || !utf8valid(text)) {
        free(text);
        return NULL;
    }
    return text;
}

static bool read_values(Reader *r, uint32_t type, uint64_t count) {
    static const unsigned sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type >= sizeof sizes / sizeof *sizes || type == GGUF_ARRAY)
        return model_problem(r->file, "encoding", "unsupported GGUF metadata encoding");
    unsigned width = type == GGUF_STRING ? 8 : sizes[type];
    if (count > (r->limit - r->pos) / width)
        return false;
    if (type == GGUF_STRING) {
        for (uint64_t i = 0; i < count; i++) {
            char *value = read_string(r, MODEL_HEADER_BYTES);
            if (!value)
                return false;
            free(value);
        }
    } else if (type == GGUF_BOOL) {
        unsigned char values[512];
        while (count) {
            size_t chunk = count < sizeof values ? (size_t)count : sizeof values;
            if (!read_next(r, values, chunk))
                return false;
            for (size_t i = 0; i < chunk; i++)
                if (values[i] > 1)
                    return false;
            count -= chunk;
        }
    } else {
        return read_next(r, NULL, width * count);
    }
    return true;
}

static bool read_value(Reader *r, ModelMeta *entry, uint32_t type) {
    entry->array = type == GGUF_ARRAY;
    entry->count = 1;
    if (entry->array && (!read32(r, &type) || !read64(r, &entry->count)))
        return false;
    entry->type = type;
    entry->start = r->pos;
    bool ok;
    if (!strcmp(entry->name, "general.alignment")) {
        uint32_t align;
        if (entry->array || type != GGUF_UINT32 || !read32(r, &align) || align < 8 ||
            align > 4096 || (align & (align - 1)))
            return false;
        r->file->alignment = align;
        ok = true;
    } else
        ok = read_values(r, type, entry->count);
    entry->end = r->pos;
    return ok;
}

static int compare_keys(const void *a, const void *b) {
    return strcmp(((const ModelMeta *)a)->name, ((const ModelMeta *)b)->name);
}

static bool metadata(Reader *r, uint64_t count) {
    if (count > MODEL_MAX_ENTRIES)
        return model_problem(r->file, "limit", "GGUF metadata count exceeds the supported limit");
    ModelMeta *keys = calloc((size_t)count + 1, sizeof *keys);
    if (!keys)
        return model_problem(r->file, "allocation", "cannot allocate GGUF metadata keys");
    bool ok = true;
    for (size_t i = 0; i < count && ok; i++) {
        uint32_t type;
        keys[i].name = read_string(r, MODEL_MAX_NAME);
        ok = keys[i].name && *keys[i].name && read32(r, &type) && read_value(r, keys + i, type);
    }
    if (ok) {
        qsort(keys, (size_t)count, sizeof *keys, compare_keys);
        for (size_t i = 1; i < count && ok; i++)
            ok = strcmp(keys[i - 1].name, keys[i].name) != 0;
    }
    if (ok && r->file->inference) {
        r->file->entries = keys;
        return true;
    }
    for (size_t i = 0; i < count; i++)
        free(keys[i].name);
    free(keys);
    return ok;
}

static DType scalar(uint32_t type) {
    switch (type) {
    case 0:
        return DT_F32;
    case 1:
        return DT_F16;
    case 26:
        return DT_I32;
    case 27:
        return DT_I64;
    case 28:
        return DT_F64;
    case 30:
        return DT_BF16;
    default:
        return DT_COUNT;
    }
}

int model_quant_block(uint32_t encoding, int *bytes) {
    switch (encoding) {
    case GGUF_Q4_0:
        *bytes = 18;
        return 32;
    case GGUF_Q8_0:
        *bytes = 34;
        return 32;
    case GGUF_Q6_K:
        *bytes = 210;
        return 256;
    default:
        *bytes = 0;
        return 0;
    }
}

static bool tensor(Reader *r, ModelTensor *item) {
    item->name = read_string(r, MODEL_MAX_NAME);
    uint32_t rank, encoding;
    if (!item->name || !*item->name || !read32(r, &rank))
        return false;
    if (!rank || rank > 4)
        return model_problem(r->file, "shape", "unsupported GGUF tensor rank");
    int shape[4];
    for (unsigned i = 0; i < rank; i++) {
        uint64_t extent;
        if (!read64(r, &extent) || !extent || extent > INT_MAX)
            return model_problem(r->file, "shape", "unsupported GGUF tensor extent");
        shape[rank - 1 - i] = (int)extent;
    }
    if (!read32(r, &encoding) || !read64(r, &item->start))
        return false;
    DType type = scalar(encoding);
    int block_bytes, block = model_quant_block(encoding, &block_bytes);
    bool blocked = r->file->inference && block;
    if (type == DT_COUNT && !blocked)
        return model_problem(r->file, "encoding", "unsupported GGUF tensor encoding");
    if (blocked && (rank != 2 || shape[rank - 1] % block))
        return model_problem(r->file, "shape", "GGUF block-quantized row is misaligned");
    if (!model_layout(r->file, item, blocked ? DT_F32 : type, rank, shape))
        return false;
    uint64_t bytes =
        blocked ? item->tensor.n / block * block_bytes : item->tensor.n * dtype_info[type].size;
    if (bytes > UINT64_MAX - item->start)
        return false;
    item->end = item->start + bytes;
    item->encoding = encoding;
    return true;
}

bool model_gguf(Model *file) {
    Reader r = {.file = file,
                .pos = 4,
                .limit = file->bytes < MODEL_HEADER_BYTES ? file->bytes : MODEL_HEADER_BYTES};
    uint32_t version;
    if (!read32(&r, &version))
        return false;
    if (version != 3)
        return model_problem(file, "encoding", "expected little-endian GGUF v3");
    uint64_t tensors, keys;
    file->alignment = 32;
    if (!read64(&r, &tensors) || !read64(&r, &keys) || !model_allocate(file, tensors) ||
        !metadata(&r, keys))
        return false;
    file->metadata = (size_t)keys;
    for (size_t i = 0; i < file->count; i++)
        if (!tensor(&r, file->items + i))
            return false;
    uint64_t mask = file->alignment - 1;
    file->data = (r.pos + mask) & ~mask;
    return file->data <= file->bytes;
}
