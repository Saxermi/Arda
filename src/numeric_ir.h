#ifndef ARDA_NUMERIC_IR_H
#define ARDA_NUMERIC_IR_H

#include "arda.h"

#define IR_BASE 3100
#define SYM_BASE 3200
#define IR_EXECUTE_ID (IR_BASE + 1)
enum { IR_MAX_VALUES = 128, IR_MAX_ARGS = 32 };
typedef enum {
    IR_ARG,
    IR_LITERAL,
    IR_ALIAS,
    IR_ADD,
    IR_SUB,
    IR_MUL,
    IR_DIV,
    IR_NEG,
    IR_MATMUL,
    IR_QUALIFIER
} IrOp;
typedef struct {
    IrOp op;
    int a, b;
    Val literal;
} IrInstruction;
typedef struct {
    int count, root, arity;
    const char *qualifier;
    IrInstruction values[IR_MAX_VALUES];
} IrSource;

bool mathir_numeric(const Obj *fn, IrSource *source);
bool vm_native_member(Obj *env, const char *qualifier, const char *member, int id);
int typed_matmul_id(void);
Obj *ir_module(VM *v);
Val ir_call(VM *v, int id, int argc, Val *args);
void ir_trace(VM *v, Obj *obj);
int ir_bytecode_fallback(VM *v, Val program, Val *values);

Obj *sym_module(VM *v);
Val sym_call(VM *v, int id, int argc, Val *args);
void sym_trace(VM *v, Obj *object);

#endif
