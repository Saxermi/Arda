#include "host_internal.h"
#include "../include/arda.h"

#ifdef ARDA_FFI
#include <ffi.h>

enum { FFI_MAX_ARGUMENTS = 16 };

typedef struct {
    ffi_cif cif;
    ffi_type *types[FFI_MAX_ARGUMENTS];
    ArdaForeign target;
    Obj *descriptor;
    size_t count;
    uint32_t result;
    uint32_t parameters[FFI_MAX_ARGUMENTS];
} Foreign;

Obj *host_foreign_descriptor(const Obj *function) {
    return ((const Foreign *)(function + 1))->descriptor;
}

void host_set_foreign_descriptor(VM *v, Obj *function, Obj *descriptor) {
    ((Foreign *)(function + 1))->descriptor = descriptor;
    barrier(v, function, objval(descriptor));
}

static ffi_type *scalar_type(uint32_t kind) {
    switch (kind) {
    case ARDA_FFI_VOID:
        return &ffi_type_void;
    case ARDA_FFI_I64:
        return &ffi_type_sint64;
    case ARDA_FFI_F64:
        return &ffi_type_double;
    default:
        return NULL;
    }
}

int host_register_foreign(VM *v, const char *name, ArdaForeign target, uint32_t result, size_t argc,
                          const uint32_t *parameters) {
    ffi_type *rtype = scalar_type(result);
    if (!rtype || argc > FFI_MAX_ARGUMENTS || (argc && !parameters))
        return ARDA_ARGUMENT;
    for (size_t i = 0; i < argc; i++)
        if (!scalar_type(parameters[i]) || parameters[i] == ARDA_FFI_VOID)
            return ARDA_ARGUMENT;
    Obj *object = newobj_extra(v, O_HOST_FOREIGN, sizeof(Foreign));
    Foreign *f = (Foreign *)(object + 1);
    *f = (Foreign){.target = target, .count = argc, .result = result};
    for (size_t i = 0; i < argc; i++) {
        f->parameters[i] = parameters[i];
        f->types[i] = scalar_type(parameters[i]);
    }
    if (ffi_prep_cif(&f->cif, FFI_DEFAULT_ABI, (unsigned int)argc, rtype, f->types) != FFI_OK)
        return ARDA_UNAVAILABLE;
    tableset(v, v->global, &v->global->as.env.tab, name, objval(object));
    return ARDA_OK;
}

Val host_foreign_call(VM *v, Obj *function, int argc, const Val *args) {
    Foreign *f = (Foreign *)(function + 1);
    if ((size_t)argc != f->count)
        vmerror_kind(v, "arity", "foreign call argument count differs from binding");
    union Scalar {
        double real;
        int64_t integer;
        ffi_arg word;
    };
    union Scalar inputs[FFI_MAX_ARGUMENTS], result = {0};
    void *pointers[FFI_MAX_ARGUMENTS];
    for (size_t i = 0; i < f->count; i++) {
        if (f->parameters[i] == ARDA_FFI_I64 && args[i].t == V_INT)
            inputs[i].integer = args[i].i;
        else if (f->parameters[i] == ARDA_FFI_F64 && args[i].t == V_NUM)
            inputs[i].real = args[i].n;
        else
            vmerror_kind(v, "type", "foreign argument %zu does not match its scalar type", i + 1);
        pointers[i] = &inputs[i];
    }
    ffi_call(&f->cif, f->target, f->result == ARDA_FFI_VOID ? NULL : &result, pointers);
    switch (f->result) {
    case ARDA_FFI_I64:
        return integer(result.integer);
    case ARDA_FFI_F64:
        return number(result.real);
    default:
        return nil();
    }
}
#else
Obj *host_foreign_descriptor(const Obj *function) {
    (void)function;
    return NULL;
}

void host_set_foreign_descriptor(VM *v, Obj *function, Obj *descriptor) {
    (void)v;
    (void)function;
    (void)descriptor;
}

int host_register_foreign(VM *v, const char *name, ArdaForeign target, uint32_t result, size_t argc,
                          const uint32_t *parameters) {
    (void)v;
    (void)name;
    (void)target;
    (void)result;
    (void)argc;
    (void)parameters;
    return ARDA_UNAVAILABLE;
}

Val host_foreign_call(VM *v, Obj *function, int argc, const Val *args) {
    (void)function;
    (void)argc;
    (void)args;
    vmerror_kind(v, "backend", "foreign calls require FFI=1");
}
#endif
