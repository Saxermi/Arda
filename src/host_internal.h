#ifndef ARDA_HOST_INTERNAL_H
#define ARDA_HOST_INTERNAL_H

#include "arda.h"

typedef struct HostRoot {
    struct HostRoot *next, *prev;
    Val value;
} HostRoot;

int vm_run_call(VM *v, const Val *values, int count);
Val host_foreign_call(VM *v, Obj *function, int argc, const Val *args);
int host_register_foreign(VM *v, const char *name, void (*target)(void), uint32_t result,
                          size_t argc, const uint32_t *parameters);

Obj *host_foreign_descriptor(const Obj *function);
void host_set_foreign_descriptor(VM *v, Obj *function, Obj *descriptor);

#endif
