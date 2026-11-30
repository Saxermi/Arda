#ifndef ARDA_LINEAR_OPERATOR_H
#define ARDA_LINEAR_OPERATOR_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>

enum {
    LINOP_LOWRANK,
    LINOP_DIAGONAL,
    LINOP_BANDED,
    LINOP_TOEPLITZ,
    LINOP_KRON,
    LINOP_POISSON,
    LINOP_CARTESIAN
};

/* Callers supply disjoint vectors of the specified logical sizes. */
typedef void (*LinearApply)(const void *context, const double *x, ptrdiff_t xs, double *y,
                            size_t ys);

typedef struct {
    size_t rows, cols, workspace_bytes;
    const void *context;
    LinearApply apply, apply_transpose;
} LinearOperator;

typedef struct {
    long double sum, correction;
} LinearSum;

/* Neumaier accumulation preserves small terms across large cancellations,
 * including on targets where long double has Float64 precision. */
static inline void linear_sum_add(LinearSum *state, long double x) {
    long double total = state->sum + x;
    state->correction +=
        fabsl(state->sum) >= fabsl(x) ? (state->sum - total) + x : (x - total) + state->sum;
    state->sum = total;
}

struct Obj;
struct VM;
typedef struct {
    const struct Obj *op;
    struct Obj *csr, *scratch_array, *adjoint_buffer;
    double *scratch;
} LinopContext;

LinearOperator dense_operator(struct Obj *matrix);
void linop_shape(struct VM *v, struct Obj *input, size_t *rows, size_t *cols);
double linop_dense_at(const struct Obj *input, size_t row, size_t col);
bool linop_zero_product_in_range(const LinopContext *context, const LinearOperator *op,
                                 const double *x, const double *y, bool transpose);
size_t linop_workspace(struct VM *v, struct Obj *input, bool adjoint);
LinearOperator linop_open(struct VM *v, struct Obj *input, LinopContext *context, bool adjoint);
void linop_close(struct VM *v, LinopContext *context);
void linop_apply_into(struct VM *v, const LinearOperator *op, struct Obj *x, struct Obj *y,
                      int transpose);

long double linear_norm(size_t n, const double *x, size_t stride);
long double linear_dot(size_t n, const double *a, const double *b);

#endif
