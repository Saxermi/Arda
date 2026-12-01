#include "solver.h"
#include "residual.h"
#include <fenv.h>
#include <float.h>

/* Keep b-Ax in two pieces through the multiplication by A^T. The bound tracks
 * terms lost from the second piece and any uncertainty propagated from a row. */
static double coefficient(const LinopContext *ctx, size_t row, size_t index) {
    return ctx->csr ? ctx->csr->as.sparse.values[index] : linop_dense_at(ctx->op, row, index);
}

static void residual_row(const LinopContext *ctx, size_t i, size_t n, const double *x,
                         long double b, ResidualNorm *primal, ResidualSum *normal, bool precise) {
    const Sparse *s = ctx->csr ? &ctx->csr->as.sparse : NULL;
    size_t first = s ? s->offset[i] : 0, end = s ? s->offset[i + 1] : n;
    ResidualSum row = {.high = b};
    if (x)
        for (size_t j = first; j < end; j++)
            residual_product(&row, -coefficient(ctx, i, j), x[s ? s->col[j] : j], precise);
    if (primal)
        residual_norm_add(primal, row);
    for (size_t j = first; j < end; j++) {
        ResidualSum *column = &normal[s ? s->col[j] : j];
        long double a = coefficient(ctx, i, j);
        residual_product(column, a, row.high, precise);
        residual_product(column, a, row.low, precise);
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

static ResidualNorm evaluate(SolverProblem *p, bool initial, bool precise, int shift,
                             ResidualNorm *r) {
    size_t m = p->op.rows, n = p->op.cols;
    ResidualSum *columns = p->least_columns;
    memset(columns, 0, n * sizeof(*columns));
    ResidualNorm g = {0};
    *r = (ResidualNorm){0};
    for (size_t i = 0; i < m; i++) {
        long double rhs = shift ? scalbnl(p->b[i], shift) : p->b[i];
        residual_row(p->least_context, i, n, initial ? NULL : p->x, rhs, initial ? NULL : r,
                     columns, precise);
    }
    for (size_t j = 0; j < n; j++)
        residual_norm_add(&g, columns[j]);
    return g;
}

static bool checked_stop(SolverProblem *p, ResidualNorm r, ResidualNorm g) {
    double tolerance = p->options.tolerance;
    if (within(r.upper * (1 + residual_norm_margin(p->op.rows)),
               p->rhs_norm * (1 - residual_norm_margin(p->op.rows)), tolerance)) {
        p->stop = STOP_CONVERGED;
        return true;
    }
    if (isfinite(r.value) && (p->normal_rhs_lower > 0 || p->normal_rhs_zero || g.upper == 0) &&
        within(g.upper * (1 + residual_norm_margin(p->op.cols)), p->normal_rhs_lower, tolerance)) {
        p->stop = STOP_LEAST_SQUARES;
        return true;
    }
    return false;
}

static ResidualNorm enclose_norm(long double value, long double error) {
    long double lower = fmaxl(0, nextafterl(value - error, 0));
    return (ResidualNorm){value, lower, residual_upward_add(value, error)};
}

/* Try a cheaper certificate for well-resolved packed input. A standard
 * dot-product error bound encloses each row, and the transpose propagates
 * that uncertainty. A wide interval or a failed check falls through to
 * the two-term accumulator. */
static bool packed_stop(SolverProblem *p, long double *residual, long double *normal) {
    const Obj *matrix = p->least_context->op;
    size_t m = p->op.rows, n = p->op.cols;
    if (LDBL_MANT_DIG <= DBL_MANT_DIG || p->trace || matrix->type != O_ARRAY ||
        matrix->as.array.stride[1] != 1 || m < 16 || n < 8 || !(p->rhs_norm > 0) ||
        !(p->normal_rhs_lower > 0) || !isfinite(p->normal_rhs_lower))
        return false;

    const double *data = matrix->as.array.data;
    size_t stride = matrix->as.array.stride[0];
    double amax = 0, xmax = 0;
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++)
            amax = fmax(amax, fabs(data[i * stride + j]));
    for (size_t j = 0; j < n; j++)
        xmax = fmax(xmax, fabs(p->x[j]));

    long double r_limit = p->rhs_norm * p->options.tolerance / 64;
    long double g_limit = p->normal_rhs_lower * p->options.tolerance / 64;
    long double m_root = sqrtl(m), n_root = sqrtl(n);
    long double rhs_upper = p->rhs_norm * (1 + residual_norm_margin(m));
    long double row_scale = rhs_upper + (long double)n * amax * xmax;
    long double row_error = 2 * (n + 2) * LDBL_EPSILON * row_scale + 4 * (n + 2) * LDBL_MIN;
    long double propagated = (long double)m * amax * row_error;
    if (!(row_error * m_root <= r_limit) || !(propagated * n_root <= g_limit))
        return false;

    ResidualSum *columns = p->least_columns;
    memset(columns, 0, n * sizeof(*columns));
    long double rnorm = 0, rmax = 0;
    for (size_t i = 0; i < m; i++) {
        const double *row = data + i * stride;
        long double value = p->b[i];
        for (size_t j = 0; j < n; j++)
            value -= (long double)row[j] * p->x[j];
        if (!isfinite(value))
            return false;
        long double magnitude = fabsl(value);
        rnorm = hypotl(rnorm, magnitude);
        rmax = fmaxl(rmax, magnitude);
        for (size_t j = 0; j < n; j++)
            columns[j].high += (long double)row[j] * value;
    }
    long double gnorm = 0;
    for (size_t j = 0; j < n; j++)
        gnorm = hypotl(gnorm, columns[j].high);
    long double column_scale = (long double)m * amax * rmax;
    long double column_error =
        propagated + 2 * (m + 2) * LDBL_EPSILON * column_scale + 4 * (m + 2) * LDBL_MIN;
    long double r_error = row_error * m_root, g_error = column_error * n_root;
    if (!isfinite(rnorm) || !isfinite(gnorm) || !(r_error <= rnorm / 64) ||
        !(g_error <= fminl(g_limit, gnorm / 64)))
        return false;
    ResidualNorm r = enclose_norm(rnorm, r_error);
    ResidualNorm g = enclose_norm(gnorm, g_error);
    double tolerance = p->options.tolerance;
    /* Resolve the primal criterion first when the interval crosses its
     * threshold. Keep the same preference for the converged reason. */
    if (!within(r.upper * (1 + residual_norm_margin(m)),
                p->rhs_norm * (1 - residual_norm_margin(m)), tolerance) &&
        within(r.lower * (1 - residual_norm_margin(m)), rhs_upper, tolerance))
        return false;
    if (!checked_stop(p, r, g))
        return false;
    *residual = ratio(r.value, p->rhs_norm);
    *normal = ratio(g.value, p->normal_rhs_norm);
    return true;
}

/* Keep the direction in the scale of the compensated product until it
 * is normalized. Retry with an exactly scaled RHS when its raw product
 * falls outside the range of the accumulator. */
static void initialize_direction(SolverProblem *p, ResidualNorm g) {
    p->least_alpha = 0;
    if (!p->rhs_norm || (!g.upper && isfinite(g.value)))
        return;

    int shift = 0;
    if (!(g.value > 0) || !isfinite(g.value)) {
        shift = -ilogbl(p->rhs_norm);
        for (size_t i = 0; i < p->op.rows; i++)
            if (scalbnl(scalbnl(p->b[i], shift), -shift) != p->b[i]) {
                p->least_alpha = INFINITY;
                return;
            }
        ResidualNorm unused;
        g = evaluate(p, true, true, shift, &unused);
    }
    long double scale = scalbnl(p->rhs_norm, shift);
    if (!(g.value > 0) || !isfinite(g.value) || !isfinite(scale)) {
        p->least_alpha = INFINITY;
        return;
    }
    p->least_alpha = g.value / scale;
    if (!p->least_alpha)
        p->least_alpha = INFINITY;
    const ResidualSum *columns = p->least_columns;
    for (size_t j = 0; j < p->op.cols; j++)
        p->normal[j] = (double)((columns[j].high + columns[j].low) / g.value);
}

bool solver_least_check(SolverProblem *p, bool initial, long double *residual,
                        long double *normal) {
    size_t m = p->op.rows, n = p->op.cols;
    if (!p->least_columns || fegetround() != FE_TONEAREST) {
        if (initial) {
            p->op.apply_transpose(p->op.context, p->b, 1, p->normal, 1);
            p->normal_rhs_norm = linear_norm(n, p->normal, 1);
            p->least_alpha = NAN;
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

    if (!initial && packed_stop(p, residual, normal))
        return true;

    ResidualNorm r, g = evaluate(p, initial, false, 0, &r);
    if (initial) {
        if (g.upper - g.lower > g.value * (p->options.tolerance / 16))
            g = evaluate(p, true, true, 0, &r);
        p->normal_rhs_norm = g.value;
        p->normal_rhs_lower = g.lower * (1 - residual_norm_margin(n));
        p->normal_rhs_upper = g.upper * (1 + residual_norm_margin(n));
        p->normal_rhs_zero = g.upper == 0;
        initialize_direction(p, g);
        return false;
    }

    bool established = checked_stop(p, r, g);
    double tolerance = p->options.tolerance;
    /* Most candidates admit a certificate using ordinary rounded products.
     * Recover the product errors with FMA when the bounds straddle a stop. */
    if (!established &&
        (within(r.lower * (1 - residual_norm_margin(m)),
                p->rhs_norm * (1 + residual_norm_margin(m)), tolerance) ||
         within(g.lower * (1 - residual_norm_margin(n)), p->normal_rhs_upper, tolerance))) {
        g = evaluate(p, false, true, 0, &r);
        established = checked_stop(p, r, g);
    }
    *residual = ratio(r.value, p->rhs_norm);
    *normal = ratio(g.value, p->normal_rhs_norm);
    return established;
}
