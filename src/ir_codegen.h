#ifndef ARDA_IR_CODEGEN_H
#define ARDA_IR_CODEGEN_H

#include "numeric_ir.h"

typedef struct {
    IrOp op;
    int a, b;
    double literal;
    bool tensor_negation;
} IrKernelOp;

typedef struct {
    int count, arity;
    IrKernelOp ops[IR_MAX_VALUES];
} IrKernel;

typedef void (*IrKernelEntry)(size_t n, const double *const *input, double *output);

bool ir_codegen_available(void);
IrKernelEntry ir_codegen_get(VM *v, const IrKernel *kernel);
Val ir_codegen_cache(VM *v, Val limit);
Val ir_codegen_export(VM *v, const IrKernel *kernel, Val path);
void ir_codegen_destroy(VM *v);

#endif
