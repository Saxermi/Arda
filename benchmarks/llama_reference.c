/* Optional independent GGUF comparison helper. Build against llama.cpp b6000. */
#define _POSIX_C_SOURCE 200809L
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static void quiet(enum ggml_log_level level, const char *text, void *context) {
    (void)level;
    (void)text;
    (void)context;
}

static double now(void) {
    struct timespec stamp;
    clock_gettime(CLOCK_MONOTONIC, &stamp);
    return stamp.tv_sec + stamp.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: llama_reference MODEL CONTEXT STEPS PROMPT\n");
        return 2;
    }
    int context = atoi(argv[2]), steps = atoi(argv[3]);
    if (context < 1 || context > 8192 || steps < 1 || steps > context)
        return 2;
    llama_log_set(quiet, NULL);
    const char *backends = getenv("ARDA_LLAMA_BACKENDS");
    if (backends)
        ggml_backend_load_all_from_path(backends);
    else
        ggml_backend_load_all();
    llama_backend_init();
    struct llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        fprintf(stderr, "cannot load reference model or CPU backend\n");
        return 1;
    }
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx = (unsigned)context;
    params.n_batch = params.n_ubatch = (unsigned)context;
    params.n_threads = params.n_threads_batch = 1;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.flash_attn = false;
    struct llama_context *ctx = llama_init_from_model(model, params);
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int count = llama_vocab_n_tokens(vocab);
    llama_token ids[8192];
    double encode_start = now();
    int prompt = llama_tokenize(vocab, argv[4], (int)strlen(argv[4]), ids, context, true, false);
    double encode_seconds = now() - encode_start;
    int status = 1;
    if (!ctx || prompt < 1 || prompt + steps - 1 > context) {
        fprintf(stderr, "invalid prompt or context\n");
        goto done;
    }
    for (int i = 0; i < prompt; i++)
        printf("%s%d", i ? " " : "", ids[i]);
    printf("\n%.12g\n", encode_seconds);
    llama_token next = 0;
    for (int i = 0; i < steps; i++) {
        double start = now();
        struct llama_batch batch =
            i ? llama_batch_get_one(&next, 1) : llama_batch_get_one(ids, prompt);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "reference decode failed\n");
            goto done;
        }
        double elapsed = now() - start;
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits)
            goto done;
        double sample_start = now();
        next = 0;
        for (int t = 1; t < count; t++)
            if (logits[t] > logits[next])
                next = t;
        printf("%d %.12g %.12g\n", next, elapsed, now() - sample_start);
        char output[64];
        snprintf(output, sizeof output, "reference-%d.bin", i);
        FILE *file = fopen(output, "wb");
        if (!file)
            goto done;
        bool ok = fwrite(logits, sizeof *logits, (size_t)count, file) == (size_t)count;
        if (fclose(file) || !ok)
            goto done;
    }
    struct rusage resources;
    if (getrusage(RUSAGE_SELF, &resources))
        goto done;
    printf("%ld\n", resources.ru_maxrss);
    status = 0;
done:
    if (ctx)
        llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return status;
}
