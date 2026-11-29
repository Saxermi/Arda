#include "llm.h"
#include "quant_kernels.h"
#include "tensor_file.h"

#include <fcntl.h>
#include <float.h>
#include <sys/mman.h>
#ifdef __linux__
#include <sys/resource.h>
#endif
#include <time.h>

enum { ATT_NORM, Q, K, V, OUT, FF_NORM, GATE, UP, DOWN, WEIGHTS_PER_LAYER };
enum { RESIDENT, MAPPED, STREAM };
enum { ATTENTION_TILE = 32 };
static const char *const weight_modes[] = {"resident", "mapped", "stream"};
static const char *const suffixes[] = {"attn_norm", "attn_q",   "attn_k", "attn_v",  "attn_output",
                                       "ffn_norm",  "ffn_gate", "ffn_up", "ffn_down"};

typedef struct {
    const ModelTensor *w[WEIGHTS_PER_LAYER];
} Layer;

typedef struct {
    int mode, context, batch;
    size_t kv_limit, window, cache;
    bool prefetch;
} Config;

typedef struct {
    Model file;
    LlmTokenizer tokenizer;
    Layer *layers;
    const ModelTensor *embedding, *norm, *output;
    const QuantKernels *simd;
    Config config;
    int dim, ff, heads, kv_heads, layer_count, head, kv_width, rope, capacity, position;
    double epsilon, base;
    size_t kv_bytes, scratch_bytes, cache_used, *cache_offset, owned_bytes;
    uint64_t parameters, logical_bytes, pread_bytes, read_calls, cache_hits, prefetch_bytes;
    double read_seconds;
    Obj *kv, *scratch, *weights, *cache, *window;
    const unsigned char *mapping;
} Llm;

static Llm *session(Obj *o) {
    return (Llm *)(o + 1);
}

void llm_trace(VM *v, Obj *object) {
    Llm *s = session(object);
    markobj(v, s->kv);
    markobj(v, s->scratch);
    markobj(v, s->weights);
    markobj(v, s->cache);
    markobj(v, s->window);
}

void llm_release(VM *v, Obj *object) {
    Llm *s = session(object);
    if (s->mapping) {
        munmap((void *)s->mapping, (size_t)s->file.bytes);
        v->tensor_memory.mapped -= (size_t)s->file.bytes;
        s->mapping = NULL;
    }
    free(s->layers);
    s->layers = NULL;
    free(s->cache_offset);
    s->cache_offset = NULL;
    llm_tokenizer_close(&s->tokenizer);
    model_close_file(&s->file);
    s->kv = s->scratch = s->weights = s->cache = s->window = NULL;
}

static _Noreturn void reject(VM *v, Obj *obj, const char *code, const char *message) {
    Llm *s = session(obj);
    if (s->file.error) {
        code = s->file.error_code;
        message = s->file.error;
    }
    llm_release(v, obj);
    vmerror_kind(v, code, "%s", message);
}

static void field(VM *v, Obj *map, const char *key, Val value) {
    tableset(v, map, &map->as.map.tab, key, value);
}

static size_t bytes_option(VM *v, Val val) {
    if (val.t != V_INT || val.i < 0 || (uint64_t)val.i > PTRDIFF_MAX)
        vmerror_kind(v, "domain", "LLM byte limits must be nonnegative integers");
    return (size_t)val.i;
}

static Config options(VM *v, Val value) {
    Config result = {.mode = MAPPED,
                     .batch = 16,
                     .kv_limit = 64 * 1024 * 1024,
                     .window = 256 * 1024,
                     .prefetch = true};
    if (value.t == V_NIL)
        return result;
    if (!isobj(value, O_MAP))
        vmerror_kind(v, "type", "llm.open options must be a map");
    Table *map = &value.o->as.map.tab;
    for (int i = 0; i < map->cap; i++) {
        Entry *e = map->a + i;
        const char *key = e->key;
        if (!key)
            continue;
        if (!strcmp(key, "context") || !strcmp(key, "batch_tokens")) {
            size_t n = bytes_option(v, e->val);
            if (!n || n > INT_MAX || (!strcmp(key, "batch_tokens") && n > LLM_BATCH_MAX))
                vmerror_kind(v, "domain", "invalid LLM context or batch size");
            if (!strcmp(key, "context"))
                result.context = (int)n;
            else
                result.batch = (int)n;
        } else if (!strcmp(key, "kv_bytes"))
            result.kv_limit = bytes_option(v, e->val);
        else if (!strcmp(key, "io_bytes"))
            result.window = bytes_option(v, e->val);
        else if (!strcmp(key, "cache_bytes"))
            result.cache = bytes_option(v, e->val);
        else if (!strcmp(key, "prefetch")) {
            if (e->val.t != V_BOOL)
                vmerror_kind(v, "type", "prefetch must be Boolean");
            result.prefetch = e->val.n != 0;
        } else if (!strcmp(key, "weights")) {
            const char *name = asstr(v, e->val);
            for (result.mode = RESIDENT; result.mode <= STREAM; result.mode++)
                if (!strcmp(name, weight_modes[result.mode]))
                    break;
            if (result.mode > STREAM)
                vmerror_kind(v, "domain", "weights must be resident, mapped or stream");
        } else
            vmerror_kind(v, "domain", "unknown LLM option '%s'", key);
    }
    return result;
}

static bool geometry(Llm *s) {
    Model *m = &s->file;
    double scale;
    if (!llm_literal(m, "general.architecture", "llama") ||
        !llm_integer(m, "llama.embedding_length", 0, &s->dim) ||
        !llm_integer(m, "llama.feed_forward_length", 0, &s->ff) ||
        !llm_integer(m, "llama.attention.head_count", 0, &s->heads) ||
        !llm_integer(m, "llama.attention.head_count_kv", s->heads, &s->kv_heads) ||
        !llm_integer(m, "llama.context_length", 0, &s->capacity) ||
        !llm_integer(m, "llama.block_count", 0, &s->layer_count) ||
        !llm_real(m, "llama.attention.layer_norm_rms_epsilon", 1e-5, &s->epsilon) ||
        !llm_real(m, "llama.rope.freq_base", 10000, &s->base) ||
        !llm_real(m, "llama.rope.scaling.factor", 1, &scale))
        return false;
    if (s->dim < 2 || s->dim > 32768 || !s->heads || !s->kv_heads || s->dim % s->heads ||
        s->heads % s->kv_heads || s->ff < 1 || s->ff > 131072 || s->layer_count < 1 ||
        s->layer_count > 256 || s->capacity < 1 || s->epsilon <= 0 || s->base <= 0 || scale != 1)
        return false;
    if (model_meta(m, "llama.rope.scaling.type") &&
        !llm_literal(m, "llama.rope.scaling.type", "none"))
        return false;
    s->head = s->dim / s->heads;
    s->kv_width = s->head * s->kv_heads;
    if (!llm_integer(m, "llama.rope.dimension_count", s->head, &s->rope))
        return false;
    return s->rope >= 2 && s->rope <= s->head && s->rope % 2 == 0;
}

static bool is_quant(const ModelTensor *w) {
    int bytes;
    return model_quant_block(w->encoding, &bytes) != 0;
}

static bool dimensions(const ModelTensor *t, int rows, int columns) {
    return t && t->tensor.rank == (columns ? 2 : 1) && t->tensor.shape[0] == rows &&
           (!columns || t->tensor.shape[1] == columns) &&
           (is_quant(t) || t->tensor.dtype == DT_F32 || t->tensor.dtype == DT_F16 ||
            t->tensor.dtype == DT_BF16 || t->tensor.dtype == DT_F64);
}

static bool bind_weights(Llm *s) {
    Model *file = &s->file;
    int vocab = s->tokenizer.count, d = s->dim, f = s->ff, k = s->kv_width;
    s->embedding = model_find(file, "token_embd.weight");
    s->norm = model_find(file, "output_norm.weight");
    s->output = model_find(file, "output.weight");
    if (!s->output)
        s->output = s->embedding;
    if (!dimensions(s->embedding, vocab, d) || !dimensions(s->norm, d, 0) ||
        !dimensions(s->output, vocab, d))
        return false;
    int rows[] = {d, d, k, k, d, d, f, f, d};
    int cols[] = {0, d, d, d, d, 0, d, d, f};
    s->layers = calloc((size_t)s->layer_count, sizeof *s->layers);
    if (!s->layers)
        return model_problem(file, "allocation", "cannot allocate model layers");
    for (int i = 0; i < s->layer_count; i++) {
        for (int j = 0; j < WEIGHTS_PER_LAYER; j++) {
            char name[80];
            snprintf(name, sizeof name, "blk.%d.%s.weight", i, suffixes[j]);
            const ModelTensor *w = model_find(file, name);
            if (!dimensions(w, rows[j], cols[j]))
                return false;
            s->layers[i].w[j] = w;
        }
    }
    // This path covers the bias-free Llama decoder. Refuse variants that add
    // operations or tensors outside the checked layout.
    size_t count = 2 + (s->output != s->embedding) + (size_t)s->layer_count * WEIGHTS_PER_LAYER;
    if (file->count != count)
        return false;
    for (size_t i = 0; i < count; i++) {
        size_t n = file->items[i].tensor.n;
        if (n > INT64_MAX - s->parameters)
            return false;
        s->parameters += n;
    }
    return true;
}

static uint64_t row_bytes(const ModelTensor *w) {
    return (w->end - w->start) / (w->tensor.rank == 2 ? (unsigned)w->tensor.shape[0] : 1u);
}

static bool room(size_t *available, uint64_t n) {
    if (n > PTRDIFF_MAX || n > *available)
        return false;
    *available -= (size_t)n;
    return true;
}

static Obj *open_session(VM *v, Val path, Val opts) {
    vm_require_file_access(v);
    tensor_file_require_little_endian(v);
    const char *name = asstr(v, path);
    Config config = options(v, opts);
    Obj *obj = newobj_extra(v, O_LLM, sizeof(Llm));
    Llm *s = session(obj);
    s->config = config;
    if (!model_open_file(&s->file, name, true))
        reject(v, obj, "file_format", "invalid Llama GGUF file");
    if (!geometry(s))
        reject(v, obj, "encoding", "unsupported Llama architecture or RoPE geometry");
    if (!llm_tokenizer_open(&s->file, &s->tokenizer))
        reject(v, obj, "file_format", "invalid Llama vocabulary");
    if (!bind_weights(s))
        reject(v, obj, "shape", "unsupported Llama tensor layout");
    if (!config.context)
        config.context = s->capacity < 512 ? s->capacity : 512;
    if (config.context > s->capacity || config.context > 1048576)
        reject(v, obj, "context", "context exceeds the model limit");
    if (config.batch > config.context)
        config.batch = config.context;
    uint64_t kv = (uint64_t)s->layer_count * config.context * s->kv_width * 2 * sizeof(float);
    if (kv > config.kv_limit)
        reject(v, obj, "memory_budget", "requested Llama KV cache exceeds its byte limit");
    uint64_t scratch =
        (uint64_t)config.batch * (4 * s->dim + 2 * s->ff + s->kv_width) * sizeof(double);
    uint64_t payload = s->file.bytes - s->file.data;
    size_t available = tensor_memory_available(v);
    if (!room(&available, kv) || !room(&available, scratch))
        reject(v, obj, "memory_budget",
               "Llama KV cache and batch workspace exceed the tensor budget");
    if (config.mode == RESIDENT && !room(&available, payload))
        reject(v, obj, "memory_budget", "resident Llama weights exceed the tensor budget");
    if (config.mode == STREAM) {
        for (size_t i = 0; i < s->file.count; i++)
            if (row_bytes(s->file.items + i) > config.window)
                reject(v, obj, "memory_budget",
                       "stream window cannot hold one complete weight row");
        if (!room(&available, config.window) || !room(&available, config.cache))
            reject(v, obj, "memory_budget", "Llama I/O window and cache exceed the tensor budget");
        s->cache_offset = mem(s->file.count * sizeof *s->cache_offset);
        for (size_t i = 0; i < s->file.count; i++)
            s->cache_offset[i] = SIZE_MAX;
    } else
        config.window = config.cache = 0;
    s->config = config;
    if (config.mode == MAPPED) {
        if (s->file.bytes > PTRDIFF_MAX ||
            s->file.bytes > tensor_memory_unlimited() - v->tensor_memory.mapped)
            reject(v, obj, "memory_budget", "Llama mapped weight size exceeds addressable storage");
        void *p = mmap(NULL, (size_t)s->file.bytes, PROT_READ, MAP_PRIVATE, s->file.fd, 0);
        if (p == MAP_FAILED)
            reject(v, obj, "io", "cannot map Llama weights");
        s->mapping = p;
        v->tensor_memory.mapped += (size_t)s->file.bytes;
    }
    s->kv_bytes = (size_t)kv;
    s->scratch_bytes = (size_t)scratch;
    s->kv = buffer_new(v, s->kv_bytes);
    s->scratch = buffer_new(v, s->scratch_bytes);
    if (config.mode == RESIDENT) {
        s->weights = buffer_new(v, (size_t)payload);
        if (!model_read(&s->file, s->file.data, s->weights->as.buffer.data, (size_t)payload)) {
            tensor_buffer_discard(v, s->weights);
            tensor_buffer_discard(v, s->scratch);
            tensor_buffer_discard(v, s->kv);
            reject(v, obj, "io", "cannot load resident Llama weights");
        }
    } else if (config.mode == STREAM) {
        s->window = buffer_new(v, config.window);
        if (config.cache)
            s->cache = buffer_new(v, config.cache);
    }
    s->simd = quant_simd_kernels(v->cpu_features);
    size_t owned = s->tokenizer.allocated + (size_t)s->layer_count * sizeof(Layer) +
                   s->file.count * sizeof(ModelTensor) + s->file.metadata * sizeof(ModelMeta);
    for (size_t i = 0; i < s->file.count; i++)
        owned += strlen(s->file.items[i].name) + 1;
    for (size_t i = 0; i < s->file.metadata; i++)
        owned += strlen(s->file.entries[i].name) + 1;
    if (s->cache_offset)
        owned += s->file.count * sizeof *s->cache_offset;
    s->owned_bytes = owned;
    account(v, obj, 0, owned);
    return obj;
}

static double seconds(void) {
    struct timespec ts;
    return clock_gettime(CLOCK_MONOTONIC, &ts) ? 0 : ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static bool timed_read(Llm *s, uint64_t offset, void *out, size_t bytes) {
    double start = seconds();
    bool ok = model_read(&s->file, offset, out, bytes);
    s->read_seconds += seconds() - start;
    s->read_calls++;
    if (ok)
        s->pread_bytes += bytes;
    return ok;
}

static const unsigned char *weight_bytes(VM *v, Llm *s, const ModelTensor *w, uint64_t at,
                                         size_t bytes) {
    s->logical_bytes += bytes;
    if (s->weights)
        return s->weights->as.buffer.data + w->start + at;
    uint64_t file_at = s->file.data + w->start;
    if (s->mapping)
        return s->mapping + file_at + at;
    size_t slot = (size_t)(w - s->file.items);
    size_t cached = s->cache_offset[slot];
    if (cached != SIZE_MAX) {
        s->cache_hits++;
        return s->cache->as.buffer.data + cached + at;
    }
    uint64_t full = w->end - w->start;
    if (full <= s->config.cache - s->cache_used) {
        unsigned char *out = s->cache->as.buffer.data + s->cache_used;
        if (!timed_read(s, file_at, out, (size_t)full))
            vmerror_kind(v, "io", "cannot cache Llama weights");
        s->cache_offset[slot] = s->cache_used;
        s->cache_used += (size_t)full;
        return out + at;
    }
    unsigned char *out = s->window->as.buffer.data;
    if (!timed_read(s, file_at + at, out, bytes))
        vmerror_kind(v, "io", "cannot read Llama weight tile");
    return out;
}

static void prefetch(Llm *s, const Layer *layer) {
#if defined(POSIX_FADV_WILLNEED)
    if (!s->config.prefetch || s->config.mode != STREAM)
        return;
    for (int i = 0; i < WEIGHTS_PER_LAYER; i++) {
        const ModelTensor *w = layer->w[i];
        if (s->cache_offset[w - s->file.items] != SIZE_MAX)
            continue;
        uint64_t n = w->end - w->start;
        if (n > s->config.window)
            n = s->config.window;
        if (!posix_fadvise(s->file.fd, (off_t)(s->file.data + w->start), (off_t)n,
                           POSIX_FADV_WILLNEED))
            s->prefetch_bytes += n;
    }
#else
    (void)s;
    (void)layer;
#endif
}

static double scalar_value(DType type, const unsigned char *p) {
    return dtype_load(type, p).re;
}

static int signed_byte(unsigned byte) {
    return byte < 128 ? (int)byte : (int)byte - 256;
}

static void unpack_q6(const unsigned char *p, double *out) {
    double d = scalar_value(DT_F16, p + 208);
    for (int half = 0; half < 2; half++)
        for (int group = 0; group < 4; group++)
            for (int i = 0; i < 32; i++) {
                int low = p[half * 64 + (group % 2) * 32 + i] >> (4 * (group / 2));
                int high = p[128 + half * 32 + i] >> (2 * group);
                int value = ((low & 15) | ((high & 3) << 4)) - 32;
                int scale = signed_byte(p[192 + half * 8 + group * 2 + i / 16]);
                out[half * 128 + group * 32 + i] = d * scale * value;
            }
}

static void unpack_block(const unsigned char *p, uint32_t encoding, double *out) {
    if (encoding == GGUF_Q6_K) {
        unpack_q6(p, out);
        return;
    }
    bool q4 = encoding == GGUF_Q4_0;
    double scale = scalar_value(DT_F16, p);
    p += 2;
    for (int i = 0; i < QUANT_BLOCK; i++) {
        int x = q4 ? ((i < 16 ? p[i] & 15 : p[i - 16] >> 4) - 8) : signed_byte(p[i]);
        out[i] = scale * x;
    }
}

static void embedding(VM *v, Llm *s, int id, double *x) {
    const ModelTensor *w = s->embedding;
    size_t bytes = (size_t)row_bytes(w);
    const unsigned char *p = weight_bytes(v, s, w, (uint64_t)id * bytes, bytes);
    if (is_quant(w)) {
        int width, block = model_quant_block(w->encoding, &width);
        for (int j = 0; j < s->dim; j += block, p += width)
            unpack_block(p, w->encoding, x + j);
    } else {
        size_t width = dtype_info[w->tensor.dtype].size;
        for (int j = 0; j < s->dim; j++, p += width)
            x[j] = scalar_value(w->tensor.dtype, p);
    }
}

static double scalar_dot(DType dtype, const unsigned char *raw, const double *x, int n) {
    double sum = 0;
    if (dtype == DT_F32) {
        for (int i = 0; i < n; i++) {
            float value;
            memcpy(&value, raw + (size_t)i * 4, 4);
            sum += value * x[i];
        }
    } else {
        size_t width = dtype_info[dtype].size;
        for (int i = 0; i < n; i++)
            sum += scalar_value(dtype, raw + (size_t)i * width) * x[i];
    }
    return sum;
}

static void project_row(const Llm *s, const ModelTensor *w, const unsigned char *raw,
                        const double *x, double *dst, int batch, int columns, int rows) {
    if (!is_quant(w)) {
        for (int b = 0; b < batch; b++)
            dst[(size_t)b * rows] =
                scalar_dot(w->tensor.dtype, raw, x + (size_t)b * columns, columns);
        return;
    }
    int bytes, block = model_quant_block(w->encoding, &bytes);
    QuantDot dot = s->simd ? s->simd->dot : quant_reference_dot;
    double sums[LLM_BATCH_MAX] = {0}, values[256];
    for (int j = 0; j < columns; j += block, raw += bytes) {
        unpack_block(raw, w->encoding, values);
        for (int b = 0; b < batch; b++)
            sums[b] += dot(values, x + (size_t)b * columns + j, (size_t)block);
    }
    for (int b = 0; b < batch; b++)
        dst[(size_t)b * rows] = sums[b];
}

static void project(VM *v, Llm *s, const ModelTensor *w, const double *x, double *out, int batch) {
    int rows = w->tensor.shape[0], columns = w->tensor.shape[1];
    size_t bytes = (size_t)row_bytes(w);
    size_t step = s->config.mode == STREAM ? s->config.window / bytes : (size_t)rows;
    for (size_t start = 0; start < (size_t)rows;) {
        size_t count = (size_t)rows - start;
        if (count > step)
            count = step;
        const unsigned char *raw = weight_bytes(v, s, w, start * bytes, count * bytes);
        for (size_t i = 0; i < count; i++)
            project_row(s, w, raw + i * bytes, x, out + start + i, batch, columns, rows);
        start += count;
    }
}

static void norm(VM *v, Llm *s, const ModelTensor *w, const double *x, double *out, int batch) {
    size_t width = dtype_info[w->tensor.dtype].size, d = (size_t)s->dim;
    const unsigned char *raw = weight_bytes(v, s, w, 0, d * width);
    for (int b = 0; b < batch; b++, x += d, out += d) {
        double square = 0;
        for (size_t i = 0; i < d; i++)
            square += x[i] * x[i];
        double inv = 1 / sqrt(square / d + s->epsilon);
        for (size_t i = 0; i < d; i++)
            out[i] = x[i] * inv * scalar_value(w->tensor.dtype, raw + i * width);
    }
}

static void rotate(const Llm *s, double *x, int heads, int pos) {
    for (int i = 0; i < s->rope; i += 2) {
        double angle = pos * pow(s->base, -(double)i / s->rope);
        double c = cos(angle), si = sin(angle);
        for (int h = 0; h < heads; h++) {
            double *pair = x + (size_t)h * s->head + i;
            double even = pair[0], odd = pair[1];
            pair[0] = c * even - si * odd;
            pair[1] = si * even + c * odd;
        }
    }
}

static void cache_kv(VM *v, const Llm *s, float *cache, double *x, int first, int batch, bool key) {
    for (int b = 0; b < batch; b++, x += s->kv_width) {
        if (key)
            rotate(s, x, s->kv_heads, first + b);
        float *row = cache + (size_t)(first + b) * s->kv_width;
        for (int i = 0; i < s->kv_width; i++) {
            if (!isfinite(x[i]) || fabs(x[i]) > FLT_MAX)
                vmerror_kind(v, "nonfinite", "Llama key/value exceeds Float32");
            row[i] = (float)x[i];
        }
    }
}

static void attend(const Llm *s, const double *q, const float *keys, const float *values,
                   double *out, int position) {
    int group = s->heads / s->kv_heads, h = s->head, stride = s->kv_width;
    double scale = 1 / sqrt((double)h);
    for (int head = 0; head < s->heads; head++, q += h, out += h) {
        const float *k = keys + (size_t)(head / group) * h,
                    *val = values + (size_t)(head / group) * h;
        double maximum = -INFINITY, denom = 0;
        memset(out, 0, (size_t)h * sizeof(double));
        for (int start = 0; start <= position; start += ATTENTION_TILE) {
            int n = position + 1 - start;
            if (n > ATTENTION_TILE)
                n = ATTENTION_TILE;
            double tile_max = maximum, score[ATTENTION_TILE];
            for (int i = 0; i < n; i++) {
                const float *row = k + (size_t)(start + i) * stride;
                double sum = 0;
                for (int j = 0; j < h; j++)
                    sum += q[j] * row[j];
                score[i] = sum * scale;
                tile_max = fmax(tile_max, score[i]);
            }
            double change = exp(maximum - tile_max);
            denom *= change;
            for (int j = 0; j < h; j++)
                out[j] *= change;
            for (int i = 0; i < n; i++) {
                const float *row = val + (size_t)(start + i) * stride;
                double weight = exp(score[i] - tile_max);
                denom += weight;
                for (int j = 0; j < h; j++)
                    out[j] += row[j] * weight;
            }
            maximum = tile_max;
        }
        for (int j = 0; j < h; j++)
            out[j] /= denom;
    }
}

static void layer_batch(VM *v, Llm *s, int index, int first, int batch) {
    const ModelTensor *const *w = s->layers[index].w;
    size_t d = (size_t)s->dim * batch, f = (size_t)s->ff * batch;
    double *x = (double *)s->scratch->as.buffer.data, *n = x + d, *q = n + d, *a = q + d;
    double *g = a + d, *u = g + f, *temp = u + f;
    size_t capacity = (size_t)s->config.context * s->kv_width;
    float *keys = (float *)s->kv->as.buffer.data + 2 * (size_t)index * capacity;
    float *values = keys + capacity;
    if (index + 1 < s->layer_count)
        prefetch(s, s->layers + index + 1);
    norm(v, s, w[ATT_NORM], x, n, batch);
    project(v, s, w[Q], n, q, batch);
    project(v, s, w[K], n, temp, batch);
    cache_kv(v, s, keys, temp, first, batch, true);
    project(v, s, w[V], n, temp, batch);
    cache_kv(v, s, values, temp, first, batch, false);
    for (int b = 0; b < batch; b++) {
        size_t at = (size_t)b * s->dim;
        rotate(s, q + at, s->heads, first + b);
        attend(s, q + at, keys, values, a + at, first + b);
    }
    project(v, s, w[OUT], a, n, batch);
    for (size_t i = 0; i < d; i++)
        x[i] += n[i];
    norm(v, s, w[FF_NORM], x, n, batch);
    project(v, s, w[GATE], n, g, batch);
    project(v, s, w[UP], n, u, batch);
    for (size_t i = 0; i < f; i++)
        g[i] = (g[i] / (1 + exp(-g[i]))) * u[i];
    project(v, s, w[DOWN], g, n, batch);
    for (size_t i = 0; i < d; i++)
        x[i] += n[i];
}

static int token(VM *v, Llm *s, Val value) {
    if (value.t != V_INT || value.i < 0 || value.i >= s->tokenizer.count)
        vmerror_kind(v, "tokenizer", "token ID outside Llama vocabulary");
    return (int)value.i;
}

static Val evaluate(VM *v, Llm *s, Val *ids, int count) {
    if (!count || count > s->config.context - s->position)
        vmerror_kind(v, "context", "requested tokens exceed remaining context or are empty");
    for (int i = 0; i < count; i++)
        (void)token(v, s, ids[i]);
    if (!model_unchanged(&s->file))
        vmerror_kind(v, "mutation", "Llama model changed on disk");
    if ((size_t)s->tokenizer.count * sizeof(double) > tensor_memory_available(v))
        vmerror_kind(v, "memory_budget", "Llama logits exceed tensor budget");
    double *x = (double *)s->scratch->as.buffer.data;
    for (int start = 0; start < count;) {
        int batch = count - start < s->config.batch ? count - start : s->config.batch;
        for (int i = 0; i < batch; i++)
            embedding(v, s, (int)ids[start + i].i, x + (size_t)i * s->dim);
        for (int i = 0; i < s->layer_count; i++)
            layer_batch(v, s, i, s->position + start, batch);
        start += batch;
        if (start == count)
            memmove(x, x + (size_t)(batch - 1) * s->dim, (size_t)s->dim * sizeof(double));
    }
    norm(v, s, s->norm, x, x + s->dim, 1);
    Obj *out = typed_new(v, DT_F64, 1, &s->tokenizer.count);
    double *logits = (double *)typed_element(&out->as.tensor, 0);
    project(v, s, s->output, x + s->dim, logits, 1);
    bool finite = true;
    for (int i = 0; i < s->tokenizer.count; i++)
        finite &= isfinite(logits[i]);
    bool unchanged = model_unchanged(&s->file);
    if (!finite || !unchanged) {
        tensor_buffer_discard(v, out->as.tensor.buffer);
        vmerror_kind(v, unchanged ? "nonfinite" : "mutation", "invalid Llama evaluation output");
    }
    s->position += count;
    return objval(out);
}

static Val stats(VM *v, Llm *s) {
    Obj *out = newobj(v, O_MAP);
    field(v, out, "weights", objval(string(v, weight_modes[s->config.mode])));
    field(v, out, "parameters", integer((int64_t)s->parameters));
    field(v, out, "context", integer(s->config.context));
    field(v, out, "position", integer(s->position));
    field(v, out, "batch_tokens", integer(s->config.batch));
    field(v, out, "vocab", integer(s->tokenizer.count));
    field(v, out, "bos", integer(s->tokenizer.bos));
    field(v, out, "eos", integer(s->tokenizer.eos));
    field(v, out, "kv_bytes", integer((int64_t)s->kv_bytes));
    field(v, out, "scratch_bytes", integer((int64_t)s->scratch_bytes));
    field(v, out, "resident_weight_bytes",
          integer(s->weights ? (int64_t)s->weights->as.buffer.bytes : 0));
    field(v, out, "mapped_bytes", integer(s->mapping ? (int64_t)s->file.bytes : 0));
    field(v, out, "window_bytes", integer((int64_t)s->config.window));
    field(v, out, "cache_bytes", integer((int64_t)s->config.cache));
    field(v, out, "cache_used_bytes", integer((int64_t)s->cache_used));
    field(v, out, "logical_weight_bytes", number((double)s->logical_bytes));
    field(v, out, "pread_bytes", number((double)s->pread_bytes));
    field(v, out, "read_calls", number((double)s->read_calls));
    field(v, out, "cache_hits", number((double)s->cache_hits));
    field(v, out, "prefetch_hint_bytes", number((double)s->prefetch_bytes));
    field(v, out, "read_seconds", number(s->read_seconds));
#ifdef __linux__
    struct rusage rusage;
    if (!getrusage(RUSAGE_SELF, &rusage))
        field(v, out, "process_peak_rss_kib", integer(rusage.ru_maxrss));
#endif
    return objval(out);
}

static double logit(const TypedTensor *t, int i) {
    return scalar_value(t->dtype, typed_element(t, (ptrdiff_t)t->offset + i * t->stride[0]));
}

static Val sample(VM *v, Val *a, int argc) {
    TypedTensor t = typed_tensor(v, a[0]);
    if (t.dtype != DT_F64 || t.rank != 1 || !t.n)
        vmerror_kind(v, "shape", "llm.sample requires a nonempty Float64 logit vector");
    double temperature = argc > 1 ? asnum(v, a[1]) : 0;
    Val seed = argc > 2 ? a[2] : integer(0);
    if (!isfinite(temperature) || temperature < 0 || seed.t != V_INT)
        vmerror_kind(v, "domain",
                     "sample needs finite nonnegative temperature and an integer seed");
    int best = 0;
    double maximum = -INFINITY;
    for (int i = 0; i < t.shape[0]; i++) {
        double x = logit(&t, i);
        if (!isfinite(x))
            vmerror_kind(v, "nonfinite", "sample logits must be finite");
        if (x > maximum) {
            maximum = x;
            best = i;
        }
    }
    if (!temperature)
        return integer(best);
    uint64_t key = (uint64_t)seed.i + UINT64_C(0x9e3779b97f4a7c15);
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    key ^= key >> 31;
    double total = 0;
    for (int i = 0; i < t.shape[0]; i++)
        total += exp((logit(&t, i) - maximum) / temperature);
    double target = (key >> 11) * 0x1p-53 * total;
    for (int i = 0; i < t.shape[0]; i++) {
        target -= exp((logit(&t, i) - maximum) / temperature);
        if (target < 0)
            return integer(i);
    }
    return integer(best);
}

enum { OPEN, ENCODE, DECODE, PREFILL, STEP, STATS, RESET, SAMPLE, CLOSE };
static const char *const names[] = {"open",  "encode", "decode", "prefill", "step",
                                    "stats", "reset",  "sample", "close"};

Obj *llm_module(VM *v) {
    return named_native_module(v, "llm", names, sizeof names / sizeof *names, LLM_BASE);
}

Val llm_call(VM *v, int id, int argc, Val *a) {
    static const int minimum[] = {1, 2, 2, 2, 2, 1, 1, 1, 1},
                     maximum[] = {2, 3, 2, 2, 2, 1, 1, 3, 1};
    int op = id - LLM_BASE;
    if (op < OPEN || op > CLOSE || argc < minimum[op] || argc > maximum[op])
        vmerror_kind(v, "arity", "invalid llm argument count");
    if (op == OPEN)
        return objval(open_session(v, a[0], argc > 1 ? a[1] : nil()));
    if (op == SAMPLE)
        return sample(v, a, argc);
    if (!isobj(a[0], O_LLM) || session(a[0].o)->file.fd < 0)
        vmerror_kind(v, "type", "expected an open Llama session");
    Llm *s = session(a[0].o);
    switch (op) {
    case ENCODE:
        return llm_encode(v, &s->tokenizer, a[1], argc > 2 ? a[2] : nil());
    case DECODE:
        return llm_decode(v, &s->tokenizer, a[1]);
    case PREFILL:
        if (!isobj(a[1], O_LIST))
            vmerror_kind(v, "type", "llm.prefill expects a list of token IDs");
        return evaluate(v, s, a[1].o->as.list.a, a[1].o->as.list.n);
    case STEP:
        return evaluate(v, s, a + 1, 1);
    case STATS:
        return stats(v, s);
    case RESET:
        s->position = 0;
        break;
    case CLOSE:
        if (s->weights)
            tensor_buffer_discard(v, s->weights);
        if (s->cache)
            tensor_buffer_discard(v, s->cache);
        if (s->window)
            tensor_buffer_discard(v, s->window);
        tensor_buffer_discard(v, s->scratch);
        tensor_buffer_discard(v, s->kv);
        account(v, a[0].o, s->owned_bytes, 0);
        s->owned_bytes = 0;
        llm_release(v, a[0].o);
        break;
    default:
        break;
    }
    return nil();
}
