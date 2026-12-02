#include "solver.h"
#include "record_io.h"
#include "poisson.h"
#include "pde.h"
#include "verification.h"
#include "residual.h"
#include "typed_tensor.h"
#include <fenv.h>
#include <float.h>
#include <limits.h>

#define A(o) ((o)->as.array)

static long double max_abs(size_t n, const double *x) {
    long double largest = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(x[i]))
            return INFINITY;
        largest = fmaxl(largest, fabs(x[i]));
    }
    return largest;
}

static long double infinity_norm(const Obj *op, const LinopContext *context, size_t m, size_t n) {
    long double largest = 0;
    if (context->csr) {
        const Sparse *s = &context->csr->as.sparse;
        for (size_t i = 0; i < m; i++) {
            long double rowsum = 0;
            for (size_t j = s->offset[i]; j < s->offset[i + 1]; j++)
                rowsum += fabs(s->values[j]);
            largest = fmaxl(largest, rowsum);
        }
    } else if (op->type == O_ARRAY || op->type == O_TYPED_TENSOR) {
        for (size_t i = 0; i < m; i++) {
            long double rowsum = 0;
            for (size_t j = 0; j < n; j++)
                rowsum += fabs(linop_dense_at(op, i, j));
            largest = fmaxl(largest, rowsum);
        }
    } else if (op->as.linop.kind == LINOP_DIAGONAL) {
        largest = max_abs(n, A(op->as.linop.first).data);
    } else if (op->as.linop.kind == LINOP_CARTESIAN) {
        largest = pde_operator_norm(op);
    } else if (op->as.linop.kind == LINOP_POISSON) {
        largest = poisson_diagonal(op);
        for (int i = 0; i < op->as.linop.grid_rank; i++) {
            int length = op->as.linop.extent[i];
            int neighbors = length < 3 ? length - 1 : 2;
            largest += neighbors * (long double)op->as.linop.weights[i];
        }
    } else
        return NAN;
    return largest;
}

static long double relative(long double difference, long double scale) {
    return !isfinite(scale) || !isfinite(difference) ? INFINITY
           : scale == 0                              ? difference
                                                     : difference / scale;
}

static void metric(VM *v, Obj *out, const char *key, long double value) {
    Val encoded = isnan(value) ? nil() : number(value > DBL_MAX ? INFINITY : (double)value);
    sparse_result_field(v, out, key, encoded);
}

static Val requirements(VM *v, Val method) {
    const char *name = asstr(v, method);
    bool cg = !strcmp(name, "cg"), minres = !strcmp(name, "minres");
    bool least = !strcmp(name, "lsqr") || !strcmp(name, "lsmr");
    bool general = !strcmp(name, "gmres") || !strcmp(name, "bicgstab");
    bool multigrid = !strcmp(name, "multigrid"), refine = !strcmp(name, "refine");
    bool lanczos = !strcmp(name, "lanczos"), arnoldi = !strcmp(name, "arnoldi");
    if (!(cg || minres || least || general || multigrid || refine || lanczos || arnoldi))
        vmerror_kind(v, "domain", "unknown solver method");
    Obj *map = newobj(v, O_MAP);
    sparse_result_field(v, map, "symmetric", boolean(cg || minres || multigrid || lanczos));
    sparse_result_field(v, map, "positive_definite", boolean(cg || multigrid));
    sparse_result_field(v, map, "square", boolean(!least));
    sparse_result_field(v, map, "apply_transpose", boolean(least));
    sparse_result_field(v, map, "storage",
                        objval(string(v, multigrid ? "poisson_grid"
                                         : refine  ? "dense"
                                                   : "operator")));
    sparse_result_field(v, map, "reduction", objval(string(v, "local")));
    return objval(map);
}

static void check_options(VM *v, Val settings, SolverOptions opts, int which) {
    if (solver_has_options(settings, "restart") || solver_has_options(settings, "basis") ||
        solver_has_options(settings, "trace") || solver_has_options(settings, "preconditioner") ||
        solver_has_options(settings, "assume") || solver_has_options(settings, "maxiter") ||
        (which != 0 && opts.condition))
        vmerror_kind(v, "domain", "unsupported verification option");
}

/* Frobenius is a computable upper bound on the spectral norm. For the
 * symmetric stencil operators the maximum row sum is a bound as well. */
static long double spectral_scale(const LinopContext *ctx, size_t m, size_t n, const char **kind) {
    const Obj *object = ctx->op;
    if (object->type == O_LINOP) {
        *kind = object->as.linop.kind == LINOP_DIAGONAL ? "spectral" : "symmetric_row_sum";
        return infinity_norm(object, ctx, m, n);
    }
    *kind = "frobenius";
    ResidualL2 coefficients = {0};
    if (ctx->csr) {
        const Sparse *s = &ctx->csr->as.sparse;
        for (size_t i = 0; i < s->nnz; i++)
            residual_l2_add(&coefficients, fabs(s->values[i]));
    } else {
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++)
                residual_l2_add(&coefficients, fabs(linop_dense_at(object, i, j)));
    }
    return residual_l2_value(coefficients);
}

/* Evaluate (d * 2^de) / ((||A|| + |lambda|) * x * 2^xe). */
static long double normwise_ratio(long double d, int de, long double x, int xe, long double scale,
                                  double re, double im) {
    long double lambda = fmax(fabs(re), fabs(im));
    long double magnitude = fmaxl(scale, lambda);
    if (!magnitude)
        return d ? INFINITY : 0;
    int e = ilogbl(magnitude);
    long double denominator = x * (scalbnl(scale, -e) + hypotl(scalbnl(re, -e), scalbnl(im, -e)));
    return scalbnl(d / denominator, de - xe - e);
}

/* Compute r*scale/(a*x+b) without forming an overflowing denominator or
 * residual. The common power-of-two scaling also works with binary64 long double. */
static long double backward_error(long double r, long double scale, long double a, long double x,
                                  long double b) {
    if (!isfinite(a))
        return NAN;
    int ea, ex, eb, es;
    long double ma = frexpl(a, &ea), mx = frexpl(x, &ex);
    long double mb = frexpl(b, &eb), ms = frexpl(scale, &es);
    if (!ma || !mx) {
        if (!mb)
            return r * scale;
        return ldexpl(r * ms / mb, es - eb);
    }
    int product = ea + ex, exponent = mb && eb > product ? eb : product;
    long double denom = ldexpl(ma * mx, product - exponent) + ldexpl(mb, eb - exponent);
    return ldexpl(r * ms / denom, es - exponent);
}

static double diagonal_condition(Obj *op) {
    const Obj *diag = op->as.linop.first;
    double largest = 0, smallest = INFINITY;
    for (size_t i = 0; i < A(diag).n; i++) {
        double entry = fabs(A(diag).data[i]);
        largest = fmax(largest, entry);
        smallest = fmin(smallest, entry);
    }
    return smallest ? largest / smallest : INFINITY;
}

/* The explicit products feed the residual expansion before any narrowing to
 * Float64. Other structured kernels retain their arithmetic. Bound their
 * rounding from absolute coefficient scales, including intermediate stores. */
typedef struct {
    const LinopContext *ctx;
    LinearOperator op;
    const double *input, *rounded;
    ResidualSum *columns;
    long double error;
    bool transpose;
} CheckedProduct;

static long double structured_error(const LinopContext *ctx, LinearOperator op, const double *x,
                                    bool transpose) {
    size_t count = transpose ? op.rows : op.cols;
    long double xmax = max_abs(count, x);
    const Obj *object = ctx->op;
    const Obj *first = object->as.linop.first, *second = object->as.linop.second;
    long double inner, outer = 1;
    size_t operations;
    switch (object->as.linop.kind) {
    case LINOP_LOWRANK:
        if (!A(first).cols)
            return 0;
        if (transpose) {
            const Obj *swap = first;
            first = second;
            second = swap;
        }
        inner = count * max_abs(A(second).n, A(second).data);
        outer = (size_t)A(first).cols * max_abs(A(first).n, A(first).data);
        operations = count + (size_t)A(first).cols;
        break;
    case LINOP_KRON: {
        size_t ca = transpose ? A(first).rows : A(first).cols;
        size_t cb = transpose ? A(second).rows : A(second).cols;
        long double a = ca * max_abs(A(first).n, A(first).data);
        long double b = cb * max_abs(A(second).n, A(second).data);
        inner = fminl(a, b);
        outer = fmaxl(a, b); // Bounds either order of the two contractions.
        operations = ca + cb;
        break;
    }
    default:
        inner = infinity_norm(object, ctx, op.rows, op.cols);
        operations = (size_t)object->as.linop.grid_rank * 8;
        break;
    }
    if (!inner || !outer || !xmax)
        return 0;
    long double steps = 32 * ((long double)operations + 2);
    return steps * DBL_EPSILON * inner * outer * xmax + steps * DBL_TRUE_MIN * (1 + outer);
}

static CheckedProduct checked_product(const LinopContext *ctx, LinearOperator op, const double *x,
                                      double *rounded, ResidualSum *columns, bool transpose) {
    CheckedProduct p = {.ctx = ctx, .op = op, .input = x, .transpose = transpose};
    const Obj *object = ctx->op;
    int kind = object->type == O_LINOP ? object->as.linop.kind : -1;
    if (kind == LINOP_KRON || kind == LINOP_LOWRANK || kind == LINOP_POISSON ||
        kind == LINOP_CARTESIAN) {
        LinearApply apply = transpose ? op.apply_transpose : op.apply;
        apply(op.context, x, 1, rounded, 1);
        p.rounded = rounded;
        p.error = structured_error(ctx, op, x, transpose);
    } else if (transpose && ctx->csr) {
        const Sparse *s = &ctx->csr->as.sparse;
        memset(columns, 0, s->cols * sizeof(*columns));
        for (size_t i = 0; i < s->rows; i++)
            for (size_t j = s->offset[i]; j < s->offset[i + 1]; j++)
                residual_product(&columns[s->col[j]], s->values[j], x[i], true);
        p.columns = columns;
    }
    return p;
}

static ResidualSum product_row(const CheckedProduct *p, size_t i) {
    if (p->rounded)
        return (ResidualSum){.high = p->rounded[i], .error = p->error};
    if (p->columns)
        return p->columns[i];
    ResidualSum row = {0};
    if (p->ctx->csr) {
        const Sparse *s = &p->ctx->csr->as.sparse;
        for (size_t j = s->offset[i]; j < s->offset[i + 1]; j++)
            residual_product(&row, s->values[j], p->input[s->col[j]], true);
        return row;
    }
    const Obj *a = p->ctx->op;
    size_t n = p->transpose ? p->op.rows : p->op.cols;
    if (a->type != O_LINOP) {
        for (size_t j = 0; j < n; j++) {
            double element = p->transpose ? linop_dense_at(a, j, i) : linop_dense_at(a, i, j);
            residual_product(&row, element, p->input[j], true);
        }
        return row;
    }
    const Obj *first = a->as.linop.first, *second = a->as.linop.second;
    if (a->as.linop.kind == LINOP_DIAGONAL) {
        residual_product(&row, A(first).data[i], p->input[i], true);
    } else if (a->as.linop.kind == LINOP_BANDED) {
        int lower = p->transpose ? a->as.linop.upper : a->as.linop.lower;
        int upper = p->transpose ? a->as.linop.lower : a->as.linop.upper;
        size_t start = i > (size_t)lower ? i - (size_t)lower : 0;
        for (size_t j = start; j < n && j <= i + (size_t)upper; j++) {
            size_t r = p->transpose ? j : i, c = p->transpose ? i : j;
            size_t band = (size_t)a->as.linop.upper + r - c;
            residual_product(&row, linop_dense_at(first, band, c), p->input[j], true);
        }
    } else if (a->as.linop.kind == LINOP_TOEPLITZ) {
        const Obj *col = p->transpose ? second : first, *line = p->transpose ? first : second;
        for (size_t j = 0; j < n; j++)
            residual_product(&row, i >= j ? A(col).data[i - j] : A(line).data[j - i], p->input[j],
                             true);
    } else {
        row.error = INFINITY;
    }
    return row;
}

typedef struct {
    long double value, upper;
} Check;

static Check defect_ratio(ResidualNorm error, long double scale, long double lower, size_t count) {
    long double value =
        !scale && error.upper && !error.value ? INFINITY : relative(error.value, scale);
    return (Check){value, residual_ratio_bound(error.upper, lower, count)};
}

static ResidualNorm primal_defect(const LinopContext *ctx, LinearOperator op, const double *x,
                                  const double *b, double *r, long double *maximum) {
    CheckedProduct product = checked_product(ctx, op, x, r, NULL, false);
    ResidualNorm error = {0};
    for (size_t i = 0; i < op.rows; i++) {
        ResidualSum row = product_row(&product, i);
        residual_accumulate(&row, -b[i]);
        residual_norm_add(&error, row);
        long double value = row.high + row.low;
        r[i] = (double)-value;
        if (maximum)
            *maximum = fmaxl(*maximum, fabsl(value));
    }
    return error;
}

/* Enclose an ordinary explicit product first. This costs one operator apply
 * and avoids per-entry FMA for resolved checks. The full residual still
 * handles cancellation, narrow thresholds, and structured operators. */
static bool inexpensive_primal(SolverProblem *p, Check *check) {
    const Obj *matrix = p->context->op;
    const Obj *csr = p->context->csr;
    size_t m = p->op.rows, n = p->op.cols;
    if (m < 16 || fegetround() != FE_TONEAREST || matrix->type == O_LINOP)
        return false;

    if (!p->primal_row_terms) {
        const double *values = NULL;
        if (csr) {
            values = csr->as.sparse.values;
        } else if (matrix->type == O_ARRAY && A(matrix).stride[1] == 1 &&
                   A(matrix).stride[0] == n) {
            values = A(matrix).data;
        } else if (matrix->type == O_TYPED_TENSOR && typed_contiguous(&matrix->as.tensor)) {
            const TypedTensor *tensor = &matrix->as.tensor;
            values = (const double *)typed_element(tensor, (ptrdiff_t)tensor->offset);
        }
        double largest = 0;
        p->primal_row_terms = csr ? 1 : n;
        for (size_t i = 0; i < m; i++) {
            double sum = 0;
            if (values || csr) {
                size_t first = csr ? csr->as.sparse.offset[i] : i * n;
                size_t count = csr ? csr->as.sparse.offset[i + 1] - first : n;
                if (count > p->primal_row_terms)
                    p->primal_row_terms = count;
                for (size_t j = 0; j < count; j++)
                    sum += fabs(values[first + j]);
            } else {
                for (size_t j = 0; j < n; j++)
                    sum += fabs(linop_dense_at(matrix, i, j));
            }
            if (sum > largest)
                largest = sum;
        }
        p->primal_row_scale = largest;
    }

    long double scale = p->rhs_norm ? p->rhs_norm : 1;
    long double terms = p->primal_row_terms + 8;
    // The factor two encloses the positive Float64 row-scale reduction.
    long double product = 2 * (long double)p->primal_row_scale * max_abs(n, p->x);
    /* Allow for the products, additions, Float64 store and subtraction.
     * The absolute floor also covers gradual underflow in either format. */
    long double error = 2 * terms * LDBL_EPSILON * product + 4 * terms * LDBL_MIN +
                        4 * DBL_EPSILON * (product + p->rhs_norm) + 8 * DBL_MIN;
    long double delta = residual_ratio_bound(error * sqrtl(m), scale, m);
    if (!isfinite(delta))
        return false;
    long double value = solver_residual(p);
    double tolerance = p->options.tolerance;
    if (!isfinite(value) || !(delta <= value / 64))
        return false;
    long double upper = residual_ratio_bound(residual_upward_add(value, delta), 1, m);
    if ((delta <= tolerance / 64 && upper <= tolerance) ||
        nextafterl(value - delta, 0) * (1 - residual_norm_margin(m)) >
            tolerance * (1 + residual_norm_margin(m))) {
        *check = (Check){value, upper};
        return true;
    }
    return false;
}

long double solver_check_primal(SolverProblem *p) {
    Check check;
    if (!inexpensive_primal(p, &check)) {
        ResidualNorm error = primal_defect(p->context, p->op, p->x, p->b, p->residual, NULL);
        long double scale = p->rhs_norm ? p->rhs_norm : 1;
        check = defect_ratio(error, scale, scale, p->op.rows);
    }
    if (fegetround() == FE_TONEAREST && isfinite(check.value) &&
        check.value <= p->options.tolerance && check.upper <= p->options.tolerance) {
        p->stop = STOP_CONVERGED;
        p->checked_residual = check.value;
    }
    return check.value;
}

static Check linear_check(VM *v, Obj *object, const LinopContext *ctx, LinearOperator op, double *b,
                          double *x, double *r, Val rhs, Val solution, SolverOptions opts,
                          Obj *result, bool *zero_rhs) {
    size_t m = op.rows, n = op.cols;
    solver_read_vector(v, rhs, m, b);
    solver_read_vector(v, solution, n, x);
    long double inf_error = 0;
    ResidualNorm error = primal_defect(ctx, op, x, b, r, &inf_error);
    long double bnorm = linear_norm(m, b, 1), bmax = max_abs(m, b);
    *zero_rhs = bmax == 0;
    long double norm = infinity_norm(object, ctx, m, n);
    long double backward = backward_error(inf_error, 1, norm, max_abs(n, x), bmax);
    metric(v, result, "absolute_residual", error.value);
    metric(v, result, "backward_error_inf", backward);
    metric(v, result, "operator_norm_inf", norm);
    double condition = NAN;
    if (opts.condition) {
        if (object->type == O_LINOP)
            condition = diagonal_condition(object);
        else {
            Obj *checkpoint = v->objects;
            condition = dense_condition_inf(v, object);
            discard_unpublished_buffers(v, checkpoint);
        }
    }
    metric(v, result, "condition_inf", condition);
    return defect_ratio(error, *zero_rhs ? 1 : bnorm, *zero_rhs ? 1 : bnorm, m);
}

static void eigenvector(VM *v, Val value, size_t n, double *real, double *imaginary, bool complex) {
    if (isobj(value, O_MAP)) {
        Table *table = &value.o->as.map.tab;
        Entry *re = tablefind(table, "real"), *im = tablefind(table, "imag");
        if (table->n != 2 || !re || !im)
            vmerror_kind(v, "type", "complex eigenvector needs real and imag vectors");
        solver_read_vector(v, re->val, n, real);
        solver_read_vector(v, im->val, n, imaginary);
    } else {
        solver_read_vector(v, value, n, real);
        if (complex)
            memset(imaginary, 0, n * sizeof(double));
    }
}

static long double eigen_residual(LinearOperator op, double re, double im, const double *x,
                                  const double *y, double *ax, double *ay,
                                  long double operator_scale, long double *normwise) {
    if (normwise)
        *normwise = INFINITY;
    size_t n = op.cols;
    op.apply(op.context, x, 1, ax, 1);
    if (y)
        op.apply(op.context, y, 1, ay, 1);
    long double axmax = max_abs(n, ax);
    long double xmax = max_abs(n, x);
    if (y) {
        axmax = fmaxl(axmax, max_abs(n, ay));
        xmax = fmaxl(xmax, max_abs(n, y));
    }
    if (!isfinite(axmax) || !isfinite(xmax) || !xmax)
        return INFINITY;

    /* Scale both sides by the same power of two. Compute lambda times the
     * vector in that scale, without forming a range-limited product first. */
    int x_exp = ilogbl(xmax), a_exp = axmax ? ilogbl(axmax) : INT_MIN;
    double lambda = fmax(fabs(re), fabs(im));
    int l_exp = lambda ? x_exp + ilogb(lambda) : INT_MIN;
    int scale = a_exp > l_exp ? a_exp : l_exp;
    if (scale == INT_MIN) {
        if (normwise)
            *normwise = 0;
        return 0;
    }
    long double lr = scalbnl(re, x_exp - scale), li = scalbnl(im, x_exp - scale);
    ResidualL2 original = {0}, applied = {0}, difference = {0};
    for (size_t i = 0; i < n; i++) {
        long double u = scalbnl(x[i], -x_exp), au = scalbnl(ax[i], -scale);
        residual_l2_add(&original, fabsl(u));
        residual_l2_add(&applied, fabsl(au));
        if (y) {
            long double z = scalbnl(y[i], -x_exp), az = scalbnl(ay[i], -scale);
            residual_l2_add(&original, fabsl(z));
            residual_l2_add(&applied, fabsl(az));
            residual_l2_add(&difference, fabsl((au - lr * u) + li * z));
            residual_l2_add(&difference, fabsl((az - lr * z) - li * u));
        } else
            residual_l2_add(&difference, fabsl(au - lr * u));
    }
    long double delta = residual_l2_value(difference), vector = residual_l2_value(original);
    if (normwise)
        *normwise = normwise_ratio(delta, scale, vector, x_exp, operator_scale, re, im);
    return relative(delta, residual_l2_value(applied) + hypotl(lr, li) * vector);
}

long double solver_eigen_residual(LinearOperator op, double re, double im, const double *x,
                                  const double *y, double *ax, double *ay) {
    return eigen_residual(op, re, im, x, y, ax, ay, 0, NULL);
}

static bool exact_scale(size_t n, double *x, double *y, int shift) {
    for (size_t i = 0; i < n; i++) {
        double a = scalbn(x[i], shift), b = y ? scalbn(y[i], shift) : 0;
        if (!isfinite(a) || scalbn(a, -shift) != x[i] ||
            (y && (!isfinite(b) || scalbn(b, -shift) != y[i])))
            return false;
    }
    for (size_t i = 0; i < n; i++) {
        x[i] = scalbn(x[i], shift);
        if (y)
            y[i] = scalbn(y[i], shift);
    }
    return true;
}

static Check normwise_defect(ResidualNorm error, long double vector_norm, int shift,
                             long double scale, double real, double imaginary, size_t count) {
    long double value = normwise_ratio(error.value, -shift, vector_norm, 0, scale, real, imaginary);
    long double upper = normwise_ratio(error.upper, -shift, vector_norm, 0, scale, real, imaginary);
    if (!isfinite(error.upper) || !isfinite(upper))
        return (Check){value, INFINITY};
    if (error.upper)
        upper = residual_ratio_bound(upper, 1, count);
    return (Check){value, upper};
}

static Check eigen_check(VM *v, const LinopContext *ctx, LinearOperator op, Val eigenvalue,
                         Val vector, double *w, bool complex, Obj *out, long double operator_scale,
                         Check *normwise) {
    size_t n = op.cols;
    double *x = w, *ax = w + n, *y = complex ? ax + n : NULL, *ay = complex ? y + n : NULL;
    double re = isobj(eigenvalue, O_COMPLEX) ? eigenvalue.o->as.cplx.re : asnum(v, eigenvalue);
    double im = isobj(eigenvalue, O_COMPLEX) ? eigenvalue.o->as.cplx.im : 0;
    if (!isfinite(re) || !isfinite(im))
        vmerror_kind(v, "domain", "eigenvalue must be finite");
    eigenvector(v, vector, n, x, y, complex);
    long double xmax = max_abs(n, x);
    if (y)
        xmax = fmaxl(xmax, max_abs(n, y));
    if (!(xmax > 0) || !isfinite(xmax))
        vmerror_kind(v, "domain", "eigenvector must be finite and nonzero");
    long double xnorm = hypotl(linear_norm(n, x, 1), y ? linear_norm(n, y, 1) : 0);
    metric(v, out, "vector_norm", xnorm);

    int exponent = ilogbl(xmax);
    double magnitude = fmax(fabs(re), fabs(im));
    int target = !magnitude ? 900 : magnitude < 0x1p-500 ? 512 : 0;
    const int scales[] = {target, 0, -64};
    for (size_t s = 0; s < sizeof scales / sizeof *scales; s++) {
        if (s == 1 && target == 0)
            continue;
        if (!exact_scale(n, x, y, scales[s] - exponent))
            continue;
        exponent = scales[s];
        CheckedProduct real = checked_product(ctx, op, x, ax, NULL, false);
        CheckedProduct imag =
            y ? checked_product(ctx, op, y, ay, NULL, false) : (CheckedProduct){0};
        ResidualNorm applied = {0}, error = {0};
        for (size_t i = 0; i < n; i++) {
            ResidualSum row = product_row(&real, i);
            residual_norm_add(&applied, row);
            residual_product(&row, -re, x[i], true);
            if (y)
                residual_product(&row, im, y[i], true);
            residual_norm_add(&error, row);
            if (y) {
                row = product_row(&imag, i);
                residual_norm_add(&applied, row);
                residual_product(&row, -re, y[i], true);
                residual_product(&row, -im, x[i], true);
                residual_norm_add(&error, row);
            }
        }
        long double input = hypotl(linear_norm(n, x, 1), y ? linear_norm(n, y, 1) : 0);
        long double lambda_norm = hypotl(re, im) * input;
        Check legacy =
            defect_ratio(error, applied.value + lambda_norm, applied.lower + lambda_norm, 2 * n);
        if (normwise)
            *normwise = normwise_defect(error, input, 0, operator_scale, re, im, 2 * n);
        if (isfinite(legacy.upper) || (normwise && isfinite(normwise->upper)))
            return legacy;
    }
    if (normwise)
        *normwise = (Check){INFINITY, INFINITY};
    return (Check){INFINITY, INFINITY};
}

static Check singular_defect(CheckedProduct product, const double *target, size_t n, double sigma,
                             long double scale, long double both_norm, Check *bound) {
    ResidualNorm applied = {0}, error = {0};
    for (size_t i = 0; i < n; i++) {
        ResidualSum row = product_row(&product, i);
        residual_norm_add(&applied, row);
        residual_product(&row, -sigma, target[i], true);
        residual_norm_add(&error, row);
    }
    if (bound)
        *bound = normwise_defect(error, both_norm, 0, scale, sigma, 0, n);
    long double target_norm = sigma * linear_norm(n, target, 1);
    return defect_ratio(error, applied.value + target_norm, applied.lower + target_norm, n);
}

static Check svd_check(VM *v, const LinopContext *ctx, LinearOperator op, Val sigma, Val left,
                       Val right, double *w, ResidualSum *columns, Obj *out,
                       long double operator_scale, Check *normwise) {
    size_t m = op.rows, n = op.cols;
    double *u = w, *x = u + m, *av = x + n, *atu = av + m;
    double s = asnum(v, sigma);
    if (!(s >= 0) || !isfinite(s))
        vmerror_kind(v, "domain", "singular value must be finite and nonnegative");
    solver_read_vector(v, left, m, u);
    solver_read_vector(v, right, n, x);
    long double unorm = linear_norm(m, u, 1), xnorm = linear_norm(n, x, 1);
    if (!(unorm > 0 && xnorm > 0) || !isfinite(unorm) || !isfinite(xnorm))
        vmerror_kind(v, "domain", "singular vectors must have finite nonzero norms");
    long double norm_error = fmaxl(fabsl(unorm - 1), fabsl(xnorm - 1));
    long double norm_upper =
        residual_upward_add(norm_error, residual_norm_margin(m + n) * fmaxl(unorm, xnorm));
    metric(v, out, "normalization_error", norm_error);

    int headroom = !s ? 900 : s < 0x1p-500 ? 512 : 0;
    const int shifts[] = {headroom, 0, -64};
    int shift = 0;
    Check lhs = {INFINITY, INFINITY}, rhs = lhs, upper_left = lhs, upper_right = lhs;
    for (size_t i = 0; i < sizeof shifts / sizeof *shifts; i++) {
        if (i != 0 && shifts[i] == shift)
            continue;
        if (!exact_scale(m + n, u, NULL, shifts[i] - shift))
            continue;
        shift = shifts[i];
        long double both = scalbnl(fmaxl(unorm, xnorm), shift);
        CheckedProduct forward = checked_product(ctx, op, x, av, NULL, false);
        lhs =
            singular_defect(forward, u, m, s, operator_scale, both, normwise ? &upper_left : NULL);
        CheckedProduct transpose = checked_product(ctx, op, u, atu, columns, true);
        rhs = singular_defect(transpose, x, n, s, operator_scale, both,
                              normwise ? &upper_right : NULL);
        if (normwise ? isfinite(upper_left.upper) && isfinite(upper_right.upper)
                     : isfinite(lhs.upper) && isfinite(rhs.upper))
            break;
    }
    metric(v, out, "left_residual", lhs.value);
    metric(v, out, "right_residual", rhs.value);
    if (normwise) {
        metric(v, out, "normwise_left_residual", upper_left.value);
        metric(v, out, "normwise_right_residual", upper_right.value);
        *normwise = (Check){fmaxl(norm_error, fmaxl(upper_left.value, upper_right.value)),
                            fmaxl(norm_upper, fmaxl(upper_left.upper, upper_right.upper))};
    }
    return (Check){fmaxl(norm_error, fmaxl(lhs.value, rhs.value)),
                   fmaxl(norm_upper, fmaxl(lhs.upper, rhs.upper))};
}

/* Schema 2 encodes logical Float64 values in a fixed byte order. Dense
 * storage strides are irrelevant. CSR hashes its canonical sparse layout. */
static void hash_word(Sha256 *hash, uint64_t word) {
    unsigned char bytes[8];
    record_put_u64(bytes, word);
    sha256_add(hash, bytes, sizeof bytes);
}

static uint64_t float_bits(double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

static Val problem_digest(VM *v, const LinopContext *ctx, size_t m, size_t n, const double *rhs) {
    Sha256 hash = sha256_begin();
    hash_word(&hash, ctx->csr ? 2 : 1);
    hash_word(&hash, m);
    hash_word(&hash, n);
    if (ctx->csr) {
        const Sparse *csr = &ctx->csr->as.sparse;
        for (size_t i = 0; i <= m; i++)
            hash_word(&hash, csr->offset[i]);
        for (size_t i = 0; i < csr->nnz; i++) {
            hash_word(&hash, csr->col[i]);
            hash_word(&hash, float_bits(csr->values[i]));
        }
    } else {
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++)
                hash_word(&hash, float_bits(linop_dense_at(ctx->op, i, j)));
    }
    for (size_t i = 0; i < m; i++)
        hash_word(&hash, float_bits(rhs[i]));
    unsigned char digest[SHA256_BYTES];
    char text[SHA256_BYTES * 2 + 1];
    sha256_finish(&hash, digest);
    for (size_t i = 0; i < sizeof digest; i++)
        snprintf(text + 2 * i, 3, "%02x", (unsigned)digest[i]);
    return objval(string(v, text));
}

/* Immutable scalar snapshot survives serialization and cannot alias x. */
static Val result_snapshot(VM *v, size_t n, const double *x) {
    Obj *buf = buffer_new(v, 16 * n + 1);
    char *text = (char *)buf->as.buffer.data;
    const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        uint64_t bits = float_bits(x[i]);
        for (int j = 15; j >= 0; j--) {
            text[16 * i + j] = digits[bits & 15];
            bits >>= 4;
        }
    }
    text[16 * n] = 0;
    Val result = objval(string(v, text));
    solver_workspace_done(v, buf);
    return result;
}

Val solver_verify(VM *v, int which, int argc, Val *args) {
    if (which == 3)
        return requirements(v, args[0]);
    Obj *object = solver_operator(v, args[0]);
    if (object->type == O_LINOP) {
        switch (object->as.linop.kind) {
        case LINOP_DIAGONAL:
        case LINOP_BANDED:
        case LINOP_TOEPLITZ:
        case LINOP_KRON:
        case LINOP_LOWRANK:
        case LINOP_POISSON:
        case LINOP_CARTESIAN:
            break;
        default:
            vmerror_kind(v, "unavailable", "unsupported verification operator");
        }
    }
    int needed = which == 2 ? 4 : 3;
    Val settings = argc > needed ? args[needed] : nil();
    Entry *criterion = NULL, *absolute = NULL, *binding = NULL;
    if (isobj(settings, O_MAP)) {
        Table *table = &settings.o->as.map.tab;
        if (which == 0) {
            absolute = tablefind(table, "atol");
            binding = tablefind(table, "bind_problem");
        } else
            criterion = tablefind(table, "normwise");
    }
    if (criterion && criterion->val.t != V_BOOL)
        vmerror_kind(v, "type", "normwise verification option must be Boolean");
    if (binding && binding->val.t != V_BOOL)
        vmerror_kind(v, "type", "bind_problem must be Boolean");
    bool bound = binding && binding->val.n;
    if (bound && object->type == O_LINOP)
        vmerror_kind(v, "unavailable", "bound verification requires an explicit matrix");
    bool normwise = criterion && criterion->val.n;
    double atol = absolute ? asnum(v, absolute->val) : 0;
    if (!isfinite(atol) || atol < 0)
        vmerror_kind(v, "domain", "verification atol must be finite and nonnegative");
    SolverOptions opts =
        solver_options_with_extra(v, settings, !!criterion + !!absolute + !!binding);
    check_options(v, settings, opts, which);
    size_t m, n;
    linop_shape(v, object, &m, &n);
    if (!m || !n || m > ARDA_MAX_ELEMENTS || n > ARDA_MAX_ELEMENTS || (which == 1 && m != n))
        vmerror_kind(v, "shape", "invalid verification operator dimensions");
    if (bound && n > 32768)
        vmerror_kind(v, "memory_budget", "bound verification supports up to 32768 result values");
    bool complex = which == 1 && (isobj(args[1], O_COMPLEX) || isobj(args[2], O_MAP));
    size_t count = which == 0 ? 2 * m + n : which == 2 ? 2 * (m + n) : (complex ? 4 : 2) * n;
    size_t column_bytes = which == 2 && object->type == O_SPARSE ? n * sizeof(ResidualSum) : 0;
    size_t bytes = count * sizeof(double), extra = 0;
    size_t op_bytes = column_bytes ? 0 : linop_workspace(v, object, which == 2);
    if (opts.condition) {
        bool diagonal = object->type == O_LINOP && object->as.linop.kind == LINOP_DIAGONAL;
        if (!diagonal && (object->type != O_ARRAY || m != n || n > 128))
            vmerror_kind(v, "domain",
                         "condition estimation requires a diagonal operator or a square numc "
                         "matrix of size at most 128");
        if (!diagonal)
            extra =
                n * n * sizeof(double) + n * (sizeof(double) + sizeof(long double) + sizeof(int));
    }
    if (bound)
        extra += 16 * n + 1;
    if (extra > opts.workspace_limit || bytes > opts.workspace_limit - extra ||
        op_bytes > opts.workspace_limit - extra - bytes)
        vmerror_kind(v, "memory_budget", "condition estimation exceeds solver workspace_bytes");
    Obj *buf = solver_workspace(v, bytes, op_bytes + column_bytes, extra, &opts);
    Obj *columns = column_bytes ? buffer_new(v, column_bytes) : NULL;
    double *work = (double *)buf->as.buffer.data;
    LinopContext context;
    LinearOperator op = linop_open(v, object, &context, which == 2 && !column_bytes);
    Obj *out = newobj(v, O_MAP);
    Check residual, alternative;
    long double a_scale = 0;
    bool zero_rhs = false;
    if (normwise) {
        const char *scale_kind;
        a_scale = spectral_scale(&context, m, n, &scale_kind);
        if (!isfinite(a_scale))
            vmerror_kind(v, "unavailable",
                         "normwise verification needs a supported operator scale");
        metric(v, out, "operator_scale", a_scale);
        sparse_result_field(v, out, "operator_scale_kind", objval(string(v, scale_kind)));
    }
    if (which == 0)
        residual = linear_check(v, object, &context, op, work, work + m, work + m + n, args[1],
                                args[2], opts, out, &zero_rhs);
    else if (which == 1)
        residual = eigen_check(v, &context, op, args[1], args[2], work, complex, out, a_scale,
                               normwise ? &alternative : NULL);
    else
        residual = svd_check(v, &context, op, args[1], args[2], args[3], work,
                             columns ? (ResidualSum *)columns->as.buffer.data : NULL, out, a_scale,
                             normwise ? &alternative : NULL);
    Val problem = nil(), snapshot = nil();
    if (bound && (!zero_rhs || absolute)) {
        problem = problem_digest(v, &context, m, n, work);
        snapshot = result_snapshot(v, n, work + m);
    }
    linop_close(v, &context);
    if (columns)
        solver_workspace_done(v, columns);
    solver_workspace_done(v, buf);
    metric(v, out, "residual", residual.value);
    if (normwise)
        metric(v, out, "normwise_residual", alternative.value);
    long double threshold = zero_rhs && absolute ? atol : opts.tolerance;
    Check measured = normwise ? alternative : residual;
    if (fegetround() != FE_TONEAREST)
        measured.upper = INFINITY;
    VerificationCriterion checked = which == 0 ? zero_rhs ? VERIFY_ABSOLUTE_L2 : VERIFY_RELATIVE_L2
                                    : which == 1
                                        ? normwise ? VERIFY_EIGEN_NORMWISE : VERIFY_EIGEN_PRODUCT
                                    : normwise ? VERIFY_SVD_NORMWISE
                                               : VERIFY_SVD_PRODUCT;
    sparse_result_field(v, out, "verified",
                        boolean(isfinite(measured.value) && measured.value <= threshold &&
                                measured.upper <= threshold));
    /* The default zero-RHS result retains its legacy verdict. Exportable
     * verification of an absolute residual requires an explicit atol. */
    Val receipt = zero_rhs && !absolute
                      ? nil()
                      : verification_receipt(v, checked, measured.value, measured.upper, threshold,
                                             "portable", 1);
    if (receipt.t != V_NIL && bound) {
        sparse_result_field(v, receipt.o, "schema", integer(2));
        sparse_result_field(v, receipt.o, "problem_sha256", problem);
        sparse_result_field(v, receipt.o, "result_f64", snapshot);
    }
    sparse_result_field(v, out, "verification", receipt);
    return objval(out);
}
