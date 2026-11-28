#include <arda.h>
#include <inttypes.h>
#include <stdio.h>

int main(void) {
    ArdaVM *vm = NULL;
    ArdaValue *function = NULL, *argument = NULL, *result = NULL;
    int64_t answer = 0;
    int status = arda_vm_new(ARDA_ABI_VERSION, 0, &vm);
    if (!status)
        status = arda_eval(vm, "def twice(x):\n    return 2*x", "example.arda");
    if (!status)
        status = arda_get(vm, "twice", &function);
    if (!status)
        status = arda_make_int(vm, 21, &argument);
    const ArdaValue *args[] = {argument};
    if (!status)
        status = arda_call(vm, function, 1, args, &result);
    if (!status)
        status = arda_read_int(result, &answer);
    if (!status)
        printf("%" PRId64 "\n", answer);
    else if (vm && arda_last_error(vm)->status == status)
        fprintf(stderr, "%s\n", arda_last_error(vm)->message);
    else
        fprintf(stderr, "Arda status %d\n", status);
    arda_release(result);
    arda_release(argument);
    arda_release(function);
    if (vm)
        arda_vm_free(vm);
    return status != ARDA_OK;
}
