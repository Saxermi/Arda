#ifndef ARDA_MODEL_INTERNAL_H
#define ARDA_MODEL_INTERNAL_H

#include "typed_tensor.h"

#define MODEL_BASE 2900
#define MODEL_HEADER_BYTES (16u * 1024u * 1024u)
#define MODEL_MAX_ENTRIES 65536u
#define MODEL_MAX_NAME 4096u

typedef struct {
    char *name;
    TypedTensor tensor;
    uint64_t start, end;
} ModelTensor;

typedef struct {
    int fd;
    uint64_t bytes, data;
    size_t count, metadata;
    unsigned alignment;
    ModelTensor *items;
    const char *error_code, *error;
} Model;

bool model_read(const Model *file, uint64_t offset, void *dest, size_t bytes);
bool model_problem(Model *file, const char *code, const char *message);
bool model_allocate(Model *file, uint64_t count);
bool model_layout(Model *file, ModelTensor *item, DType type, unsigned rank, const int *shape);
bool model_gguf(Model *file);
bool model_safetensors(Model *file);
Obj *model_module(VM *v);
Val model_call(VM *v, int id, int argc, Val *args);

#endif
