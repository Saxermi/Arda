#ifndef ARDA_LLM_H
#define ARDA_LLM_H

#include "model_internal.h"

#define LLM_BASE 3600
enum { LLM_BATCH_MAX = 64 };

typedef struct {
    const char *text;
    float score;
    unsigned char kind, byte;
} LlmToken;

typedef struct {
    const char *text;
    size_t length;
    int id;
} LlmTokenKey;

typedef struct {
    int count, normal_count, bos, eos, unknown;
    bool add_bos, add_eos, space_prefix;
    int bytes[256];
    char *text;
    LlmToken *tokens;
    LlmTokenKey *index;
    size_t allocated;
} LlmTokenizer;

bool llm_integer(Model *file, const char *key, int fallback, int *result);
bool llm_real(Model *file, const char *key, double fallback, double *result);
bool llm_flag(Model *file, const char *key, bool fallback, bool *result);
bool llm_literal(Model *file, const char *key, const char *expected);
bool llm_tokenizer_open(Model *file, LlmTokenizer *tokenizer);
void llm_tokenizer_close(LlmTokenizer *t);
Val llm_encode(VM *v, const LlmTokenizer *t, Val text, Val bos);
Val llm_decode(VM *v, const LlmTokenizer *t, Val ids);

Obj *llm_module(VM *v);
Val llm_call(VM *v, int id, int argc, Val *args);
void llm_trace(VM *v, Obj *object);
void llm_release(VM *v, Obj *object);

#endif
