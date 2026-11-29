#ifndef ARDA_MODEL_INTERNAL_H
#define ARDA_MODEL_INTERNAL_H

#include "typed_tensor.h"
#include <sys/stat.h>

#define MODEL_BASE 2900
#define MODEL_HEADER_BYTES (16u * 1024u * 1024u)
#define MODEL_MAX_ENTRIES 65536u
#define MODEL_MAX_NAME 4096u

typedef struct {
    char *name;
    TypedTensor tensor;
    uint64_t start, end;
    uint32_t encoding;
} ModelTensor;

enum {
    GGUF_UINT32 = 4,
    GGUF_INT32 = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL = 7,
    GGUF_STRING = 8,
    GGUF_ARRAY = 9,
    GGUF_Q4_0 = 2,
    GGUF_Q8_0 = 8,
    GGUF_Q6_K = 14
};

typedef struct {
    char *name;
    uint64_t start, end, count;
    uint32_t type;
    bool array;
} ModelMeta;

typedef struct {
    int fd;
    uint64_t bytes, data;
    size_t count, metadata;
    unsigned alignment;
    ModelTensor *items;
    ModelMeta *entries;
    struct stat identity;
    bool inference, gguf;
    const char *error_code, *error;
} Model;

int model_quant_block(uint32_t encoding, int *bytes);

bool model_read(const Model *file, uint64_t offset, void *dest, size_t bytes);
bool model_problem(Model *file, const char *code, const char *message);
bool model_allocate(Model *file, uint64_t count);
bool model_layout(Model *file, ModelTensor *item, DType type, unsigned rank, const int *shape);
bool model_gguf(Model *file);
bool model_safetensors(Model *file);
bool model_open_file(Model *file, const char *path, bool inference);
void model_close_file(Model *file);
bool model_unchanged(Model *file);
const ModelMeta *model_meta(const Model *file, const char *name);
const ModelTensor *model_find(const Model *file, const char *name);
Obj *model_module(VM *v);
Val model_call(VM *v, int id, int argc, Val *args);

#endif
