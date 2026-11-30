#include "solver.h"
#include <fenv.h>
#include <float.h>

/* Keep b-Ax in two pieces through the multiplication by A^T. The bound tracks
 * terms lost from the second piece and any uncertainty propagated from a row. */
typedef struct {
    long double high, low, error;
} ResidualSum;

typedef struct {
    long double value, lower, upper;
} ResidualNorm;

static long double upward_add(long double a, long double b) {
    return b ? nextafterl(a + b, INFINITY) : a;
}

static long double sum_error(long double a, long double b, long double sum) {
    return fabsl(a) >= fabsl(b) ? (a - sum) + b : (b - sum) + a;
}

static void accumulate(ResidualSum *s, long double term) {
    long double high = s->high + term;
    long double carry = sum_error(s->high, term, high);
    long double low = s->low + carry;
    s->error += fabsl(sum_error(s->low, carry, low));
    s->high = high;
    s->low = low;
}

static void product(ResidualSum *s, long double a, long double b, bool precise) {
    if (!a || !b)
        return;
    long double rounded = a * b;
    accumulate(s, rounded);
    if (fabsl(a) == 1 || fabsl(b) == 1)
        return;
    if (precise)
        accumulate(s, fmal(a, b, -rounded));
    else
        s->error += fabsl(rounded) * LDBL_EPSILON;
    if (fabsl(rounded) < LDBL_MIN / LDBL_EPSILON)
        s->error += LDBL_MIN;
}

static void include(ResidualNorm *norm, ResidualSum s) {
    long double rounded = s.high + s.low;
    /* The nonnegative error sum has at most a fixed number of additions
     * per term and at most ARDA_MAX_ELEMENTS terms. Doubling bounds the
     * accumulated rounding in that sum, including binary64 long double. */
    long double error = upward_add(2 * s.error, fabsl(sum_error(s.high, s.low, rounded)));
    if (!isfinite(rounded) || !isfinite(error)) {
        *norm = (ResidualNorm){INFINITY, 0, INFINITY};
        return;
    }
    long double abs_value = fabsl(rounded);
    long double low = error ? fmaxl(0, nextafterl(abs_value - error, 0)) : abs_value;
    norm->value = hypotl(norm->value, abs_value);
    norm->lower = hypotl(norm->lower, low);
    norm->upper = hypotl(norm->upper, upward_add(abs_value, error));
}

static long double margin(size_t count) {
    return 8 * ((long double)count + 2) * LDBL_EPSILON;
}

static double coefficient(const LinopContext *ctx, size_t row, size_t index) {
    return ctx->csr ? ctx->csr->as.sparse.values[index] : linop_dense_at(ctx->op, row, index);
}

static void residual_row(const LinopContext *ctx, size_t i, size_t n, const double *x, double b,
                         ResidualNorm *primal, ResidualSum *normal, bool precise) {
    const Sparse *s = ctx->csr ? &ctx->csr->as.sparse : NULL;
    size_t first = s ? s->offset[i] : 0, end = s ? s->offset[i + 1] : n;
    ResidualSum row = {.high = b};
    if (x)
        for (size_t j = first; j < end; j++)
            product(&row, -coefficient(ctx, i, j), x[s ? s->col[j] : j], precise);
    if (primal)
        include(primal, row);
    for (size_t j = first; j < end; j++) {
        ResidualSum *column = &normal[s ? s->col[j] : j];
        long double a = coefficient(ctx, i, j);
        product(column, a, row.high, precise);
        product(column, a, row.low, precise);
        if (row.error && a)
            column->error += fmaxl(fabsl(a) * row.error * 4, LDBL_MIN);
    }
}

size_t least_squares_workspace(const Obj *matrix, size_t cols) {
    if (matrix->type == O_LINOP)
        return 0;
    return cols * sizeof(ResidualSum);
}

static long double ratio(long double numerator, long double denominator) {
    return denominator ? numerator / denominator : numerator;
}

static bool within(long double upper, long double lower, double tolerance) {
    if (!isfinite(upper) || !isfinite(lower))
        return false;
    if (!upper)
        return true;
    if (upper < LDBL_MIN / LDBL_EPSILON || (lower && lower < LDBL_MIN / LDBL_EPSILON))
        return false;
    long double relative = lower ? upper / lower : upper;
    return nextafterl(relative, INFINITY) <= tolerance;
}

static ResidualNorm evaluate(SolverProblem *p, bool initial, bool precise, ResidualNorm *r) {
    size_t m = p->op.rows, n = p->op.cols;
    ResidualSum *columns = p->least_columns;
    memset(columns, 0, n * sizeof(*columns));
    ResidualNorm g = {0};
    *r = (ResidualNorm){0};
    for (size_t i = 0; i < m; i++)
        residual_row(p->least_context, i, n, initial ? NULL : p->x, p->b[i], initial ? NULL : r,
                     columns, precise);
    for (size_t j = 0; j < n; j++) {
        include(&g, columns[j]);
        if (initial)
            p->normal[j] = (double)(columns[j].high + columns[j].low);
    }
    return g;
}

static bool checked_stop(SolverProblem *p, ResidualNorm r, ResidualNorm g) {
    double tolerance = p->options.tolerance;
    if (within(r.upper * (1 + margin(p->op.rows)), p->rhs_norm * (1 - margin(p->op.rows)),
               tolerance)) {
        p->stop = STOP_CONVERGED;
        return true;
    }
    if (isfinite(r.value) && (p->normal_rhs_lower > 0 || p->normal_rhs_zero || g.upper == 0) &&
        within(g.upper * (1 + margin(p->op.cols)), p->normal_rhs_lower, tolerance)) {
        p->stop = STOP_LEAST_SQUARES;
        return true;
    }
    return false;
}

bool solver_least_check(SolverProblem *p, bool initial, long double *residual,
                        long double *normal) {
    size_t m = p->op.rows, n = p->op.cols;
    if (!p->least_columns || fegetround() != FE_TONEAREST) {
        if (initial) {
            p->op.apply_transpose(p->op.context, p->b, 1, p->normal, 1);
            p->normal_rhs_norm = linear_norm(n, p->normal, 1);
            return false;
        }
        *residual = solver_residual(p);
        p->op.apply_transpose(p->op.context, p->residual, 1, p->normal, 1);
        *normal = ratio(linear_norm(n, p->normal, 1), p->normal_rhs_norm);
        /* Keep the structured operator primal criterion. Rounded operator
         * products cannot establish the normal-residual criterion. */
        if (!p->least_columns && *residual <= p->options.tolerance) {
            p->stop = STOP_CONVERGED;
            return true;
        }
        return false;
    }

    ResidualNorm r, g = evaluate(p, initial, false, &r);
    if (initial) {
        if (g.upper - g.lower > g.value * (p->options.tolerance / 16))
            g = evaluate(p, true, true, &r);
        p->normal_rhs_norm = g.value;
        p->normal_rhs_lower = g.lower * (1 - margin(n));
        p->normal_rhs_upper = g.upper * (1 + margin(n));
        p->normal_rhs_zero = g.upper == 0;
        return false;
    }

    bool established = checked_stop(p, r, g);
    double tolerance = p->options.tolerance;
    /* Most candidates admit a certificate using ordinary rounded products.
     * Recover the product errors with FMA when the bounds straddle a stop. */
    if (!established &&
        (within(r.lower * (1 - margin(m)), p->rhs_norm * (1 + margin(m)), tolerance) ||
         within(g.lower * (1 - margin(n)), p->normal_rhs_upper, tolerance))) {
        g = evaluate(p, false, true, &r);
        established = checked_stop(p, r, g);
    }
    *residual = ratio(r.value, p->rhs_norm);
    *normal = ratio(g.value, p->normal_rhs_norm);
    return established;
}
