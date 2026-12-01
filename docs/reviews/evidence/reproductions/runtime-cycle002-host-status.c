#include "arda.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void released(void *context) {
    (*(int *)context)++;
}

static void rejected(ArdaVM *vm, int status, const ArdaValue *result) {
    assert(status == ARDA_LIMIT && !result);
    assert(!strcmp(arda_last_error(vm)->code, "memory_budget"));
}

int main(void) {
    static const double data[] = {1, 2, 3, 4, 5};
    static const size_t offsets[] = {0, 1};
    static const uint32_t columns[] = {0};
    const ArdaTensor input = {data, sizeof data, ARDA_DTYPE_F64, 1, {5}};
    const ArdaTensor empty = {NULL, 0, ARDA_DTYPE_F64, 1, {0}};
    const ArdaCSR csr = {1, 1, 1, offsets, columns, data};
    ArdaVM *vm;
    assert(arda_vm_new(ARDA_ABI_VERSION, ARDA_VM_GC_STRESS, &vm) == ARDA_OK);

    int callbacks = 0;
    ArdaValue *source;
    assert(arda_tensor_borrow(vm, &input, released, &callbacks, &source) == ARDA_OK);
    assert(arda_set(vm, "data", source) == ARDA_OK);
    assert(arda_eval(vm,
                     "import compute as c\nimport sparse as sp\nimport tensor as t\n"
                     "let reversed=t.view(data,[3],[-2],4)\n"
                     "c.memory_budget(40)\nsp.set_budget(0)",
                     "host-status.arda") == ARDA_OK);
    ArdaValue *view;
    assert(arda_get(vm, "reversed", &view) == ARDA_OK);

    ArdaValue *result = source;
    int status = arda_tensor_copy(vm, &input, &result);
    rejected(vm, status, result);
    result = source;
    status = arda_tensor_borrow(vm, &input, released, &callbacks, &result);
    rejected(vm, status, result);
    result = source;
    status = arda_tensor_clone(view, &result);
    rejected(vm, status, result);
    result = source;
    status = arda_csr_copy(vm, &csr, &result);
    rejected(vm, status, result);
    assert(callbacks == 0);

    assert(arda_tensor_copy(vm, &empty, &result) == ARDA_OK);
    ArdaTensor packed;
    ArdaPin *pin;
    assert(arda_tensor_pin(result, &packed, &pin) == ARDA_OK);
    assert(packed.bytes == 0 && packed.rank == 1 && packed.shape[0] == 0);
    arda_unpin(pin);
    arda_release(result);

    assert(arda_eval(vm, "c.memory_budget(64)\nsp.set_budget(nil)\nlet control=40+2",
                     "host-status.arda") == ARDA_OK);
    assert(arda_tensor_clone(view, &result) == ARDA_OK);
    assert(arda_tensor_pin(result, &packed, &pin) == ARDA_OK);
    const double *values = packed.data;
    assert(packed.bytes == 3 * sizeof *values && values[0] == 5 && values[1] == 3 && values[2] == 1);
    arda_unpin(pin);
    arda_release(result);
    assert(arda_csr_copy(vm, &csr, &result) == ARDA_OK);
    arda_release(result);
    arda_release(source);
    arda_release(view);
    assert(arda_eval(vm, "data=nil\nreversed=nil", "host-status.arda") == ARDA_OK);
    assert(arda_collect(vm) == ARDA_OK && arda_collect(vm) == ARDA_OK);
    assert(callbacks == 1);
    assert(arda_vm_free(vm) == ARDA_OK);
    puts("budget statuses, zero-byte copy, strided clone and borrow ownership passed");
}
