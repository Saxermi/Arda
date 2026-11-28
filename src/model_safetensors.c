#include "model_internal.h"
#include "record_io.h"

typedef struct {
    Model *file;
    unsigned char *next, *end;
} Json;

static void spaces(Json *json) {
    while (json->next < json->end && strchr(" \t\r\n", *json->next) && *json->next)
        json->next++;
}

static bool take(Json *json, unsigned char token) {
    spaces(json);
    if (json->next == json->end || *json->next != token)
        return false;
    json->next++;
    return true;
}

static bool hex4(Json *json, unsigned *value) {
    unsigned code = 0;
    if (json->end - json->next < 4)
        return false;
    for (int i = 0; i < 4; i++) {
        unsigned c = *json->next++;
        if (c >= '0' && c <= '9')
            c -= '0';
        else if (c >= 'a' && c <= 'f')
            c -= 'a' - 10;
        else if (c >= 'A' && c <= 'F')
            c -= 'A' - 10;
        else
            return false;
        code = (code << 4) | c;
    }
    *value = code;
    return true;
}

static unsigned char *encode(unsigned char *out, unsigned code) {
    if (code < 0x80) {
        *out++ = (unsigned char)code;
    } else if (code < 0x800) {
        *out++ = (unsigned char)(0xc0 | (code >> 6));
        *out++ = (unsigned char)(0x80 | (code & 63));
    } else if (code < 0x10000) {
        *out++ = (unsigned char)(0xe0 | (code >> 12));
        *out++ = (unsigned char)(0x80 | ((code >> 6) & 63));
        *out++ = (unsigned char)(0x80 | (code & 63));
    } else {
        *out++ = (unsigned char)(0xf0 | (code >> 18));
        *out++ = (unsigned char)(0x80 | ((code >> 12) & 63));
        *out++ = (unsigned char)(0x80 | ((code >> 6) & 63));
        *out++ = (unsigned char)(0x80 | (code & 63));
    }
    return out;
}

static bool unicode(Json *json, unsigned *code) {
    if (!hex4(json, code) || !*code)
        return false;
    if (*code >= 0xd800 && *code <= 0xdbff) {
        unsigned low;
        if (json->end - json->next < 6 || json->next[0] != '\\' || json->next[1] != 'u')
            return false;
        json->next += 2;
        if (!hex4(json, &low) || low < 0xdc00 || low > 0xdfff)
            return false;
        *code = 0x10000 + ((*code - 0xd800) << 10) + low - 0xdc00;
    }
    return *code < 0xdc00 || *code > 0xdfff;
}

/* Decode in place. Escapes always consume at least as many bytes as they emit. */
static char *text(Json *json) {
    if (!take(json, '"'))
        return NULL;
    unsigned char *first = json->next, *out = first;
    while (json->next < json->end) {
        unsigned char c = *json->next++;
        if (c == '"') {
            *out = 0;
            return utf8valid((const char *)first) ? (char *)first : NULL;
        }
        if (c < 32)
            return NULL;
        if (c != '\\') {
            *out++ = c;
            continue;
        }
        if (json->next == json->end)
            return NULL;
        c = *json->next++;
        if (c == 'u') {
            unsigned code;
            if (!unicode(json, &code))
                return NULL;
            out = encode(out, code);
        } else {
            static const char escapes[] = "\"\\/bfnrt";
            static const unsigned char decoded[] = "\"\\/\b\f\n\r\t";
            const char *p = c ? strchr(escapes, c) : NULL;
            if (!p)
                return NULL;
            *out++ = decoded[p - escapes];
        }
    }
    return NULL;
}

static bool integer_json(Json *json, uint64_t *value) {
    spaces(json);
    if (json->next == json->end || *json->next < '0' || *json->next > '9')
        return false;
    uint64_t n = *json->next++ - '0';
    if (n)
        while (json->next < json->end && *json->next >= '0' && *json->next <= '9') {
            unsigned d = *json->next++ - '0';
            if (n > (UINT64_MAX - d) / 10)
                return false;
            n = n * 10 + d;
        }
    *value = n;
    return true;
}

static bool dimensions(Json *json, unsigned *rank, int *shape) {
    if (!take(json, '['))
        return false;
    if (take(json, ']'))
        return true;
    do {
        uint64_t x;
        if (*rank == 8 || !integer_json(json, &x) || x > INT_MAX)
            return false;
        shape[(*rank)++] = (int)x;
    } while (take(json, ','));
    return take(json, ']');
}

static DType dtype(const char *name) {
    static const char *const names[DT_COUNT] = {
        "BOOL", "U8", "I32", "I64", "F16", "BF16", "F32", "F64", NULL, NULL,
    };
    for (int i = 0; i < DT_COUNT; i++)
        if (names[i] && !strcmp(name, names[i]))
            return (DType)i;
    return DT_COUNT;
}

static bool tensor(Json *json, ModelTensor *item) {
    if (!take(json, '{'))
        return false;
    DType type = DT_COUNT;
    int shape[8];
    unsigned rank = 0, seen = 0;
    do {
        char *key = text(json);
        if (!key || !take(json, ':'))
            return false;
        if (!(seen & 1) && !strcmp(key, "dtype")) {
            char *name = text(json);
            if (!name)
                return false;
            type = dtype(name);
            if (type == DT_COUNT)
                return model_problem(json->file, "encoding", "unsupported SafeTensors dtype");
            seen |= 1;
        } else if (!(seen & 2) && !strcmp(key, "shape")) {
            if (!dimensions(json, &rank, shape))
                return false;
            seen |= 2;
        } else if (!(seen & 4) && !strcmp(key, "data_offsets")) {
            if (!take(json, '[') || !integer_json(json, &item->start) || !take(json, ',') ||
                !integer_json(json, &item->end) || !take(json, ']'))
                return false;
            seen |= 4;
        } else {
            return false;
        }
    } while (take(json, ','));
    if (seen != 7 || !take(json, '}') || !model_layout(json->file, item, type, rank, shape))
        return false;
    return item->end >= item->start &&
           item->end - item->start == item->tensor.n * dtype_info[type].size;
}

static int key_order(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static bool metadata(Json *json) {
    if (!take(json, '{'))
        return false;
    if (take(json, '}'))
        return true;
    char **keys = NULL;
    size_t count = 0, capacity = 0;
    bool ok = false;
    do {
        char *key = text(json);
        if (!key || !take(json, ':') || !text(json) || count == MODEL_MAX_ENTRIES)
            goto done;
        if (count == capacity) {
            capacity = capacity ? capacity * 2 : 16;
            char **next = realloc(keys, capacity * sizeof *keys);
            if (!next) {
                model_problem(json->file, "allocation", "cannot allocate model metadata keys");
                goto done;
            }
            keys = next;
        }
        keys[count++] = key;
    } while (take(json, ','));
    if (!take(json, '}'))
        goto done;
    qsort(keys, count, sizeof *keys, key_order);
    for (size_t i = 1; i < count; i++)
        if (!strcmp(keys[i - 1], keys[i]))
            goto done;
    json->file->metadata = count;
    ok = true;
done:
    free(keys);
    return ok;
}

static bool parse_header(Json *json) {
    Model *file = json->file;
    if (!take(json, '{') || !model_allocate(file, 0))
        return false;
    if (take(json, '}'))
        return true;
    size_t capacity = 1;
    bool seen_metadata = false;
    do {
        char *key = text(json);
        if (!key || !*key || strlen(key) > MODEL_MAX_NAME || !take(json, ':'))
            return false;
        if (!strcmp(key, "__metadata__")) {
            if (seen_metadata || !metadata(json))
                return false;
            seen_metadata = true;
        } else {
            if (file->count == MODEL_MAX_ENTRIES)
                return model_problem(file, "limit",
                                     "model tensor count exceeds the supported limit");
            if (file->count == capacity) {
                capacity *= 2;
                ModelTensor *next = realloc(file->items, capacity * sizeof *next);
                if (!next)
                    return model_problem(file, "allocation", "cannot allocate model index");
                file->items = next;
            }
            ModelTensor *item = file->items + file->count++;
            *item = (ModelTensor){.name = strdup(key)};
            if (!item->name)
                return model_problem(file, "allocation", "cannot allocate tensor name");
            if (!tensor(json, item))
                return false;
        }
    } while (take(json, ','));
    return take(json, '}');
}

bool model_safetensors(Model *file) {
    unsigned char size[8];
    if (!model_read(file, 0, size, sizeof size))
        return false;
    uint64_t length = record_u64(size);
    if (length < 2 || length > file->bytes - sizeof size)
        return false;
    if (length > MODEL_HEADER_BYTES)
        return model_problem(file, "limit", "SafeTensors header exceeds 16 MiB");
    unsigned char *header = malloc((size_t)length);
    if (!header)
        return model_problem(file, "allocation", "cannot allocate SafeTensors header");
    file->data = sizeof size + length;
    Json json = {.file = file, .next = header, .end = header + length};
    bool ok = model_read(file, sizeof size, header, (size_t)length) && *header == '{' &&
              parse_header(&json);
    spaces(&json);
    ok = ok && json.next == json.end;
    free(header);
    return ok;
}
