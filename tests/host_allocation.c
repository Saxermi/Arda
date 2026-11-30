#include "arda.h"

#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Static tests use GNU ld wrapping. Shared tests use glibc interposition. */
#ifdef ARDA_SHARED_FAULT_TEST
#define HOOK(name) name
#define ACTUAL(name) __libc_##name
#else
#define HOOK(name) __wrap_##name
#define ACTUAL(name) __real_##name
#endif

void *ACTUAL(malloc)(size_t);
void *ACTUAL(calloc)(size_t, size_t);
void *ACTUAL(realloc)(void *, size_t);

static int remaining = -1;

static int inject(void) {
    if (remaining < 0 || remaining--)
        return 0;
    errno = ENOMEM;
    return 1;
}

void *HOOK(malloc)(size_t size) {
    return inject() ? NULL : ACTUAL(malloc)(size);
}

void *HOOK(calloc)(size_t count, size_t size) {
    return inject() ? NULL : ACTUAL(calloc)(count, size);
}

void *HOOK(realloc)(void *pointer, size_t size) {
    return inject() ? NULL : ACTUAL(realloc)(pointer, size);
}

static void released(void *context) {
    (*(int *)context)++;
}

static void test_vm(unsigned flags) {
    static const double samples[1024] = {1.25, 2.5};
    static const size_t offsets[] = {0, 1, 2};
    static const uint32_t columns[] = {0, 1};
    const ArdaTensor dense = {samples, sizeof samples, ARDA_DTYPE_F64, 1, {1024}};
    const ArdaCSR csr = {2, 2, 2, offsets, columns, samples};
    ArdaVM *vm;
    assert(arda_vm_new(ARDA_ABI_VERSION, flags, &vm) == ARDA_OK);
    ArdaValue *source;
    assert(arda_tensor_copy(vm, &dense, &source) == ARDA_OK);
    assert(arda_eval(vm,
                     "import compute as c\nimport sparse as sp\n"
                     "let t0=c.memory_stats()[\"tensor_heap_bytes\"]\n"
                     "let s0=sp.memory()[\"used\"]",
                     "allocations.arda") == ARDA_OK);

    const int allocations[] = {4, 4, 3, 5};
    int callbacks = 0;
    for (int op = 0; op < 4; op++) {
        for (int position = 0; position < allocations[op]; position++) {
            ArdaValue *result = source;
            remaining = position;
            int status;
            switch (op) {
            case 0:
                status = arda_tensor_copy(vm, &dense, &result);
                break;
            case 1:
                status = arda_tensor_clone(source, &result);
                break;
            case 2:
                status = arda_tensor_borrow(vm, &dense, released, &callbacks, &result);
                break;
            default:
                status = arda_csr_copy(vm, &csr, &result);
                break;
            }
            assert(remaining == -1);
            assert(status == ARDA_NOMEM && !result && callbacks == 0);
            assert(!strcmp(arda_last_error(vm)->code, "allocation"));
            assert(arda_eval(vm,
                             "if c.memory_stats()[\"tensor_heap_bytes\"] != t0 or "
                             "sp.memory()[\"used\"] != s0:\n"
                             "    raise {\"code\":\"accounting\",\"message\":\"bytes retained\"}\n"
                             "let control = 40+2",
                             "after-fault.arda") == ARDA_OK);
            assert(arda_get(vm, "control", &result) == ARDA_OK);
            int64_t control;
            assert(arda_read_int(result, &control) == ARDA_OK && control == 42);
            arda_release(result);
        }
    }
    ArdaValue *borrow, *sparse;
    assert(arda_tensor_borrow(vm, &dense, released, &callbacks, &borrow) == ARDA_OK);
    assert(arda_csr_copy(vm, &csr, &sparse) == ARDA_OK);
    arda_release(sparse);
    arda_release(borrow);
    arda_release(source);
    assert(arda_collect(vm) == ARDA_OK);
    assert(arda_collect(vm) == ARDA_OK);
    assert(callbacks == 1);
    assert(arda_vm_free(vm) == ARDA_OK);
}

int main(void) {
    test_vm(0);
    test_vm(ARDA_VM_GC_STRESS);
    puts("copy, clone, borrow and CSR allocation faults passed");
}
