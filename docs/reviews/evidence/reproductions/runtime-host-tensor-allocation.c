#include "arda.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ELEMENTS = 1024 };
static bool fail_payload;
static const double samples[ELEMENTS] = {1.25, 2.5, 5.0};

void *__real_calloc(size_t count, size_t width);

void *__wrap_calloc(size_t count, size_t width) {
    if (fail_payload && count == 1 && width == sizeof samples) {
        fail_payload = false;
        errno = ENOMEM;
        return NULL;
    }
    return __real_calloc(count, width);
}

int main(int argc, char **argv) {
    ArdaVM *vm = NULL;
    if (arda_vm_new(ARDA_ABI_VERSION, 0, &vm) != ARDA_OK)
        return 2;
    const ArdaTensor measurement = {samples, sizeof samples, ARDA_DTYPE_F64, 1, {ELEMENTS}};
    fail_payload = argc == 2 && !strcmp(argv[1], "fail-copy");
    puts("calling arda_tensor_copy");
    fflush(stdout);
    ArdaValue *result = NULL;
    int status = arda_tensor_copy(vm, &measurement, &result);
    printf("arda_tensor_copy returned %d\n", status);
    arda_release(result);
    printf("follow-up eval returned %d\n", arda_eval(vm, "let control = 42", "review.arda"));
    return arda_vm_free(vm) == ARDA_OK ? 0 : 2;
}
