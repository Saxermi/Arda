#include "arda.h"

#include <stdio.h>

static void show(ArdaVM *vm, const char *label, int status) {
    const ArdaError *error = arda_last_error(vm);
    printf("%s: %d", label, status);
    if (status != ARDA_OK)
        printf(" (%s: %s)", error->code, error->message);
    putchar('\n');
}

int main(void) {
    ArdaVM *vm = NULL;
    if (arda_vm_new(ARDA_ABI_VERSION, ARDA_VM_FILE_IO, &vm) != ARDA_OK)
        return 1;
    const char *source = "import runtime_measurements\nlet total = runtime_measurements.count\n";
    arda_vm_limits(vm, 20, 0);
    show(vm, "limited import", arda_eval(vm, source, "review.arda"));
    arda_vm_limits(vm, 0, 0);
    show(vm, "same VM retry", arda_eval(vm, source, "review.arda"));
    show(vm, "same VM unrelated evaluation", arda_eval(vm, "let unrelated = 42", "review.arda"));
    if (arda_vm_free(vm) != ARDA_OK ||
        arda_vm_new(ARDA_ABI_VERSION, ARDA_VM_FILE_IO, &vm) != ARDA_OK)
        return 1;
    show(vm, "fresh VM import", arda_eval(vm, source, "review.arda"));
    ArdaValue *value = NULL;
    int64_t count;
    if (arda_get(vm, "total", &value) == ARDA_OK && arda_read_int(value, &count) == ARDA_OK)
        printf("fresh VM total: %lld\n", (long long)count);
    arda_release(value);
    return arda_vm_free(vm) == ARDA_OK ? 0 : 1;
}
