#include "arda.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

enum { ELEMENTS = 65536, BYTE_LIMIT = ELEMENTS * sizeof(double) };

static bool watch_workspace;
static bool watch_payload;
static void *workspace;
static size_t peak_observed_payload;

void *__real_malloc(size_t bytes);
void *__real_calloc(size_t count, size_t width);
void __real_free(void *memory);

void *__wrap_malloc(size_t bytes) {
    void *allocation = __real_malloc(bytes);
    if (watch_workspace && bytes == BYTE_LIMIT) {
        assert(!workspace);
        workspace = allocation;
    }
    return allocation;
}

void *__wrap_calloc(size_t count, size_t width) {
    void *allocation = __real_calloc(count, width);
    if (watch_payload && allocation && count == 1 && width == BYTE_LIMIT)
        peak_observed_payload = BYTE_LIMIT + (workspace ? BYTE_LIMIT : 0);
    return allocation;
}

void __wrap_free(void *pointer) {
    if (pointer && pointer == workspace)
        workspace = NULL;
    __real_free(pointer);
}

static void eval(ArdaVM *vm, const char *source) {
    int status = arda_eval(vm, source, "tensor-cache-order.arda");
    if (status != ARDA_OK)
        fprintf(stderr, "%d %s\n", status, arda_last_error(vm)->message);
    assert(status == ARDA_OK);
}

static void prepare_cache(ArdaVM *vm) {
    eval(vm,
         "import compute as c\nimport tensor as t\nimport numc as n\n"
         "t.save(\"runtime-observations.atn\",n.ones(65536))\n"
         "collect()\ncollect()\nc.memory_budget(524288)");
    watch_workspace = true;
    eval(vm, "let summary=c.stream_stats(\"runtime-observations.atn\",65536)");
    watch_workspace = false;
    assert(workspace);
    eval(vm, "let before=c.memory_stats()\n"
             "print(\"before\",before[\"tensor_heap_bytes\"],"
             "before[\"workspace_cached_bytes\"],before[\"budget_bytes\"])");
}

static void verify(bool host) {
    static const double observations[ELEMENTS] = {1.25, 2.5};
    const ArdaTensor input = {observations, sizeof observations, ARDA_DTYPE_F64, 1, {ELEMENTS}};
    ArdaVM *vm;
    assert(arda_vm_new(ARDA_ABI_VERSION, ARDA_VM_FILE_IO, &vm) == ARDA_OK);
    prepare_cache(vm);
    peak_observed_payload = 0;
    watch_payload = true;
    if (host) {
        ArdaValue *measurement;
        int status = arda_tensor_copy(vm, &input, &measurement);
        watch_payload = false;
        assert(status == ARDA_OK);
        assert(arda_set(vm, "measurement", measurement) == ARDA_OK);
        arda_release(measurement);
    } else {
        eval(vm, "let measurement=n.ones(65536)");
        watch_payload = false;
    }
    assert(!workspace && peak_observed_payload);
    printf("%s payload plus idle workspace on allocation %zu bytes\n",
           host ? "C copy" : "Arda NumC", peak_observed_payload);
    eval(vm, "let after=c.memory_stats()\n"
             "print(\"after\",after[\"tensor_heap_bytes\"],"
             "after[\"workspace_cached_bytes\"],after[\"peak_budgeted_bytes\"])");
    assert(arda_vm_free(vm) == ARDA_OK);
}

int main(void) {
    verify(true);
    verify(false);
    return 0;
}
