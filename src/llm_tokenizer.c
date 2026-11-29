#include "llm.h"
#include "record_io.h"

enum { TOKEN_NORMAL = 1, TOKEN_CONTROL = 3, TOKEN_USER = 4, TOKEN_UNUSED = 5, TOKEN_BYTE = 6 };
enum { PROMPT_BYTES = 8192, OUTPUT_BYTES = 1024 * 1024 };
static const char space_marker[] = "\xe2\x96\x81";

static bool scalar(Model *file, const char *key, unsigned type, unsigned char *data, size_t n,
                   bool *present) {
    const ModelMeta *meta = model_meta(file, key);
    *present = meta != NULL;
    return !meta ||
           (!meta->array && meta->type == type && meta->end - meta->start == n &&
            model_read(file, meta->start, data, n)) ||
           model_problem(file, "file_format", "invalid Llama metadata type");
}

bool llm_integer(Model *file, const char *key, int fallback, int *result) {
    unsigned char word[8] = {0};
    bool present;
    if (!scalar(file, key, GGUF_UINT32, word, 4, &present))
        return false;
    if (!present) {
        *result = fallback;
        return true;
    }
    uint64_t n = record_u64(word);
    if (n > INT_MAX)
        return model_problem(file, "shape", "Llama metadata integer exceeds Int32");
    *result = (int)n;
    return true;
}

bool llm_real(Model *file, const char *key, double fallback, double *result) {
    float value;
    bool present;
    if (!scalar(file, key, GGUF_FLOAT32, (unsigned char *)&value, sizeof value, &present))
        return false;
    *result = present ? value : fallback;
    return isfinite(*result) || model_problem(file, "file_format", "nonfinite Llama metadata");
}

bool llm_flag(Model *file, const char *key, bool fallback, bool *result) {
    unsigned char value;
    bool present;
    if (!scalar(file, key, GGUF_BOOL, &value, 1, &present))
        return false;
    *result = present ? value != 0 : fallback;
    return true;
}

bool llm_literal(Model *file, const char *key, const char *expected) {
    const ModelMeta *meta = model_meta(file, key);
    unsigned char data[64];
    size_t size = strlen(expected);
    return meta && !meta->array && meta->type == GGUF_STRING && size <= sizeof data &&
           meta->end - meta->start == 8 + size && model_read(file, meta->start + 8, data, size) &&
           !memcmp(data, expected, size);
}

static const ModelMeta *array(Model *file, const char *key, unsigned type) {
    const ModelMeta *entry = model_meta(file, key);
    return entry && entry->array && entry->type == type ? entry : NULL;
}

static int order(const void *left, const void *right) {
    const LlmTokenKey *a = left, *b = right;
    size_t length = a->length < b->length ? a->length : b->length;
    int cmp = memcmp(a->text, b->text, length);
    return cmp ? cmp : (a->length > b->length) - (a->length < b->length);
}

static int find(const LlmTokenizer *t, const char *text, size_t length) {
    LlmTokenKey key = {.text = text, .length = length};
    const LlmTokenKey *item = bsearch(&key, t->index, (size_t)t->normal_count, sizeof key, order);
    return item ? item->id : -1;
}

static int hex(char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

static bool token_bytes(LlmTokenizer *t, LlmToken *token, size_t length, int id) {
    int x, y;
    if (length != 6 || memcmp(token->text, "<0x", 3) || token->text[5] != '>' ||
        (x = hex(token->text[3])) < 0 || (y = hex(token->text[4])) < 0)
        return false;
    int byte = 16 * x + y;
    if (t->bytes[byte] >= 0)
        return false;
    token->byte = (unsigned char)byte;
    t->bytes[byte] = id;
    return true;
}

void llm_tokenizer_close(LlmTokenizer *t) {
    free(t->text);
    free(t->tokens);
    free(t->index);
    *t = (LlmTokenizer){0};
}

bool llm_tokenizer_open(Model *file, LlmTokenizer *t) {
    const ModelMeta *text = array(file, "tokenizer.ggml.tokens", GGUF_STRING);
    const ModelMeta *scores = array(file, "tokenizer.ggml.scores", GGUF_FLOAT32);
    const ModelMeta *kinds = array(file, "tokenizer.ggml.token_type", GGUF_INT32);
    bool clean_space;
    if (!llm_literal(file, "tokenizer.ggml.model", "llama"))
        return model_problem(file, "encoding",
                             "the Llama path requires a SentencePiece GGUF vocabulary");
    if (!text || !scores || !kinds || text->count < 3 || text->count > MODEL_MAX_ENTRIES ||
        scores->count != text->count || kinds->count != text->count ||
        !llm_integer(file, "tokenizer.ggml.bos_token_id", 1, &t->bos) ||
        !llm_integer(file, "tokenizer.ggml.eos_token_id", 2, &t->eos) ||
        !llm_integer(file, "tokenizer.ggml.unknown_token_id", 0, &t->unknown) ||
        !llm_flag(file, "tokenizer.ggml.add_bos_token", true, &t->add_bos) ||
        !llm_flag(file, "tokenizer.ggml.add_eos_token", false, &t->add_eos) ||
        !llm_flag(file, "tokenizer.ggml.add_space_prefix", true, &t->space_prefix) ||
        !llm_flag(file, "tokenizer.ggml.remove_extra_whitespaces", false, &clean_space) ||
        clean_space)
        return model_problem(file, "encoding",
                             "unsupported Llama tokenizer metadata or whitespace rules");
    t->count = (int)text->count;
    if (t->bos >= t->count || t->eos >= t->count || t->unknown >= t->count)
        return model_problem(file, "file_format", "Llama special token is out of bounds");
    for (int i = 0; i < 256; i++)
        t->bytes[i] = -1;
    size_t text_bytes = (size_t)(text->end - text->start);
    t->text = malloc(text_bytes);
    t->tokens = calloc((size_t)t->count, sizeof *t->tokens);
    t->index = calloc((size_t)t->count, sizeof *t->index);
    if (!t->text || !t->tokens || !t->index)
        return model_problem(file, "allocation", "cannot allocate model vocabulary");
    t->allocated = text_bytes + (size_t)t->count * (sizeof *t->tokens + sizeof *t->index);
    uint64_t at = text->start;
    char *dest = t->text;
    for (int i = 0; i < t->count; i++) {
        unsigned char length[8];
        int32_t kind;
        float score;
        if (at > text->end || text->end - at < sizeof length ||
            !model_read(file, at, length, sizeof length) ||
            !model_read(file, kinds->start + (uint64_t)i * 4, &kind, 4) ||
            !model_read(file, scores->start + (uint64_t)i * 4, &score, 4))
            return model_problem(file, "io", "cannot read model vocabulary");
        at += sizeof length;
        uint64_t n = record_u64(length);
        if (n > MODEL_MAX_NAME || n > text->end - at || !isfinite(score) || kind < 0 || kind > 6 ||
            !model_read(file, at, dest, (size_t)n))
            return model_problem(file, "file_format", "invalid model token data");
        at += n;
        dest[n] = 0;
        if (memchr(dest, 0, (size_t)n) || !utf8valid(dest))
            return model_problem(file, "file_format", "invalid UTF-8 model token");
        LlmToken *token = t->tokens + i;
        *token = (LlmToken){dest, score, (unsigned char)kind, 0};
        if (n && (kind == TOKEN_NORMAL || kind == TOKEN_USER))
            t->index[t->normal_count++] = (LlmTokenKey){dest, (size_t)n, i};
        if (kind == TOKEN_BYTE && !token_bytes(t, token, (size_t)n, i))
            return model_problem(file, "file_format", "invalid Llama byte fallback token");
        dest += n + 1;
    }
    qsort(t->index, (size_t)t->normal_count, sizeof *t->index, order);
    for (int i = 1; i < t->normal_count; i++)
        if (!order(t->index + i - 1, t->index + i))
            return model_problem(file, "file_format", "duplicate normal token in model vocabulary");
    return true;
}

static size_t token_width(unsigned char byte) {
    return byte < 0x80 ? 1 : byte < 0xe0 ? 2 : byte < 0xf0 ? 3 : 4;
}

Val llm_encode(VM *v, const LlmTokenizer *t, Val arg, Val bos) {
    const char *text = asstr(v, arg);
    size_t bytes = strlen(text);
    if (bytes > PROMPT_BYTES || bytes != arg.o->as.str.len || !utf8valid(text))
        vmerror_kind(v, "tokenizer",
                     "Llama prompt requires valid UTF-8 within the 8192-byte limit");
    if (bos.t != V_NIL && bos.t != V_BOOL)
        vmerror_kind(v, "type", "add_bos must be boolean or nil");
    char *normalized = mem(3 * (bytes + 1) + 1), *write = normalized;
    if (bytes && t->space_prefix) {
        memcpy(write, space_marker, 3);
        write += 3;
    }
    for (size_t i = 0; i < bytes; i++) {
        if (text[i] == ' ') {
            memcpy(write, space_marker, 3);
            write += 3;
        } else
            *write++ = text[i];
    }
    size_t length = (size_t)(write - normalized);
    size_t *next = mem((length + 1) * sizeof *next);
    for (size_t i = 0; i < length; i = next[i])
        next[i] = i + token_width((unsigned char)normalized[i]);
    for (;;) {
        size_t best = length;
        float score = -INFINITY;
        for (size_t i = 0; i < length && next[i] < length; i = next[i]) {
            size_t end = next[next[i]];
            int token = find(t, normalized + i, end - i);
            if (token >= 0 && t->tokens[token].score > score) {
                score = t->tokens[token].score;
                best = i;
            }
        }
        if (best == length)
            break;
        next[best] = next[next[best]];
    }
    Obj *out = list(v);
    if (bos.t == V_NIL ? t->add_bos : bos.n != 0)
        append(v, out, integer(t->bos));
    for (size_t i = 0; i < length; i = next[i]) {
        int id = find(t, normalized + i, next[i] - i);
        if (id >= 0)
            append(v, out, integer(id));
        else
            for (size_t j = i; j < next[i]; j++) {
                id = t->bytes[(unsigned char)normalized[j]];
                append(v, out, integer(id >= 0 ? id : t->unknown));
            }
    }
    if (t->add_eos)
        append(v, out, integer(t->eos));
    free(next);
    free(normalized);
    return objval(out);
}

Val llm_decode(VM *v, const LlmTokenizer *t, Val ids) {
    if (!isobj(ids, O_LIST))
        vmerror_kind(v, "type", "decode expects a list of token IDs");
    size_t bytes = 0;
    for (int i = 0; i < ids.o->as.list.n; i++) {
        Val id = ids.o->as.list.a[i];
        if (id.t != V_INT || id.i < 0 || id.i >= t->count)
            vmerror_kind(v, "tokenizer", "Llama token ID is outside the vocabulary");
        const LlmToken *token = t->tokens + id.i;
        bytes += token->kind == TOKEN_BYTE ? 1 : strlen(token->text);
        if (bytes > OUTPUT_BYTES)
            vmerror_kind(v, "tokenizer", "decoded text exceeds the one MiB limit");
    }
    char *text = mem(bytes + 1), *out = text;
    bool prefix = t->space_prefix;
    for (int i = 0; i < ids.o->as.list.n; i++) {
        int id = (int)ids.o->as.list.a[i].i;
        LlmToken token = t->tokens[id];
        if (id == t->bos || id == t->eos || token.kind == TOKEN_CONTROL ||
            token.kind == TOKEN_UNUSED)
            continue;
        if (token.kind == TOKEN_BYTE) {
            *out++ = (char)token.byte;
            prefix = false;
            continue;
        }
        for (const char *piece = token.text; *piece;) {
            if (!strncmp(piece, space_marker, 3)) {
                if (!prefix)
                    *out++ = ' ';
                piece += 3;
            } else
                *out++ = *piece++;
            prefix = false;
        }
    }
    if (memchr(text, 0, (size_t)(out - text)) || !utf8valid(text)) {
        free(text);
        vmerror_kind(v, "tokenizer", "token sequence does not decode to complete UTF-8");
    }
    Obj *result = string(v, text);
    free(text);
    return objval(result);
}
