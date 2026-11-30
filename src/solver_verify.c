#include "solver.h"
#include "poisson.h"
#include "pde.h"
#include "verification.h"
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

typedef struct {
    long double max, squares;
} Norm;

static void add_norm(Norm *norm, long double x) {
    if (x > norm->max) {
        long double ratio = norm->max / x;
        norm->squares = 1 + norm->squares * ratio * ratio;
        norm->max = x;
    } else if (x) {
        long double ratio = x / norm->max;
        norm->squares += ratio * ratio;
    }
}

static long double norm_value(Norm norm) {
    return norm.max * sqrtl(norm.squares);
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
    Norm coefficients = {0};
    if (ctx->csr) {
        const Sparse *s = &ctx->csr->as.sparse;
        for (size_t i = 0; i < s->nnz; i++)
            add_norm(&coefficients, fabs(s->values[i]));
    } else {
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++)
                add_norm(&coefficients, fabs(linop_dense_at(object, i, j)));
    }
    return norm_value(coefficients);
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

static long double linear_check(VM *v, Obj *object, const LinopContext *ctx, LinearOperator op,
                                double *b, double *x, double *r, Val rhs, Val solution,
                                SolverOptions opts, Obj *result, bool *zero_rhs) {
    size_t m = op.rows, n = op.cols;
    solver_read_vector(v, rhs, m, b);
    solver_read_vector(v, solution, n, x);
    op.apply(op.context, x, 1, r, 1);
    long double bmax = max_abs(m, b), axmax = max_abs(m, r);
    *zero_rhs = bmax == 0;
    long double scale = fmaxl(bmax, axmax);
    long double residual = INFINITY, absolute = INFINITY, backward = NAN;
    long double norm = infinity_norm(object, ctx, m, n);
    if (isfinite(scale)) {
        Norm delta = {0}, right = {0};
        if (!scale)
            scale = 1;
        for (size_t i = 0; i < m; i++) {
            long double lhs = b[i], ax = r[i], difference = lhs - ax;
            long double scaled =
                isfinite(difference) ? difference / scale : lhs / scale - ax / scale;
            add_norm(&delta, fabsl(scaled));
            add_norm(&right, fabsl(lhs / scale));
        }
        long double rnorm = norm_value(delta);
        absolute = rnorm * scale;
        long double bnorm = norm_value(right);
        residual = bmax ? (bnorm ? rnorm / bnorm : INFINITY) : absolute;
        backward = backward_error(delta.max, scale, norm, max_abs(n, x), bmax);
    }
    metric(v, result, "absolute_residual", absolute);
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
    return residual;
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
    Norm original = {0}, applied = {0}, difference = {0};
    for (size_t i = 0; i < n; i++) {
        long double u = scalbnl(x[i], -x_exp), au = scalbnl(ax[i], -scale);
        add_norm(&original, fabsl(u));
        add_norm(&applied, fabsl(au));
        if (y) {
            long double z = scalbnl(y[i], -x_exp), az = scalbnl(ay[i], -scale);
            add_norm(&original, fabsl(z));
            add_norm(&applied, fabsl(az));
            add_norm(&difference, fabsl((au - lr * u) + li * z));
            add_norm(&difference, fabsl((az - lr * z) - li * u));
        } else
            add_norm(&difference, fabsl(au - lr * u));
    }
    long double delta = norm_value(difference), vector = norm_value(original);
    if (normwise)
        *normwise = normwise_ratio(delta, scale, vector, x_exp, operator_scale, re, im);
    return relative(delta, norm_value(applied) + hypotl(lr, li) * vector);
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

static long double eigen_check(VM *v, const LinopContext *ctx, LinearOperator op, Val eigenvalue,
                               Val vector, double *w, bool complex, Obj *out,
                               long double operator_scale, long double *normwise) {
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
    long double xnorm = linear_norm(n, x, 1);
    if (complex)
        xnorm = hypotl(xnorm, linear_norm(n, y, 1));
    metric(v, out, "vector_norm", xnorm);

    int exponent = ilogbl(xmax);
    double lambda = fmax(fabs(re), fabs(im));
    int target = !lambda ? 900 : lambda < 0x1p-500 ? 512 : 0;
    /* Prefer headroom for tiny eigenvalues. Retry a smaller exact scale
     * when the operator product exceeds Float64 range. */
    const int scales[] = {target, 0, -64};
    for (size_t i = 0; i < sizeof scales / sizeof *scales; i++) {
        if (i == 1 && target == 0)
            continue;
        if (!exact_scale(n, x, y, scales[i] - exponent))
            continue;
        exponent = scales[i];
        long double residual = eigen_residual(op, re, im, x, y, ax, ay, operator_scale, normwise);
        if (isfinite(residual) &&
            (lambda || residual || linop_zero_product_in_range(ctx, &op, x, y, false)))
            return residual;
    }
    if (normwise)
        *normwise = INFINITY;
    return INFINITY;
}

typedef struct {
    long double norm, relative;
    int exponent;
} SingularDefect;

static SingularDefect singular_defect(size_t n, const double *ax, const double *u, double sigma,
                                      long double axmax) {
    long double umax = max_abs(n, u);
    int a_exp = axmax ? ilogbl(axmax) : INT_MIN;
    int s_exp = sigma ? ilogbl(umax) + ilogb(sigma) : INT_MIN;
    int e = a_exp > s_exp ? a_exp : s_exp;
    if (e == INT_MIN)
        return (SingularDefect){0};
    int x_exp = ilogbl(umax);
    long double factor = scalbnl(sigma, x_exp - e);
    Norm diff = {0}, applied = {0}, input = {0};
    for (size_t i = 0; i < n; i++) {
        long double product = scalbnl(ax[i], -e), component = scalbnl(u[i], -x_exp);
        add_norm(&diff, fabsl(product - factor * component));
        add_norm(&applied, fabsl(product));
        add_norm(&input, fabsl(component));
    }
    long double defect = norm_value(diff);
    return (SingularDefect){defect,
                            relative(defect, norm_value(applied) + factor * norm_value(input)), e};
}

static long double svd_check(VM *v, const LinopContext *ctx, LinearOperator op, Val sigma, Val left,
                             Val right, double *w, Obj *out, long double operator_scale,
                             long double *normwise) {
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
    metric(v, out, "normalization_error", norm_error);

    /* Use a common exact rescaling so underflow in the Float64 products
     * cannot make a displayed zero certify an incorrect singular triplet. */
    int headroom = !s ? 900 : s < 0x1p-500 ? 512 : 0;
    const int shifts[] = {headroom, 0, -64};
    int shift = 0;
    SingularDefect lhs = {.relative = INFINITY}, rhs = {.relative = INFINITY};
    bool measured = false;
    for (size_t i = 0; i < sizeof shifts / sizeof *shifts; i++) {
        if (i != 0 && shifts[i] == shift)
            continue;
        if (!exact_scale(m + n, u, NULL, shifts[i] - shift))
            continue;
        shift = shifts[i];
        op.apply(op.context, x, 1, av, 1);
        op.apply_transpose(op.context, u, 1, atu, 1);
        long double amax = max_abs(m, av), tmax = max_abs(n, atu);
        if (!isfinite(amax) || !isfinite(tmax))
            continue;
        if (!s && ((!amax && !linop_zero_product_in_range(ctx, &op, x, NULL, false)) ||
                   (!tmax && !linop_zero_product_in_range(ctx, &op, u, NULL, true))))
            continue;
        lhs = singular_defect(m, av, u, s, amax);
        rhs = singular_defect(n, atu, x, s, tmax);
        measured = true;
        break;
    }
    metric(v, out, "left_residual", lhs.relative);
    metric(v, out, "right_residual", rhs.relative);
    if (normwise) {
        long double scale = fmaxl(unorm, xnorm);
        long double lres = measured ? normwise_ratio(lhs.norm, lhs.exponent - shift, scale, 0,
                                                     operator_scale, s, 0)
                                    : INFINITY;
        long double rres = measured ? normwise_ratio(rhs.norm, rhs.exponent - shift, scale, 0,
                                                     operator_scale, s, 0)
                                    : INFINITY;
        metric(v, out, "normwise_left_residual", lres);
        metric(v, out, "normwise_right_residual", rres);
        *normwise = fmaxl(norm_error, fmaxl(lres, rres));
    }
    return fmaxl(norm_error, fmaxl(lhs.relative, rhs.relative));
}

Val solver_verify(VM *v, int which, int argc, Val *args) {
    if (which == 3)
        return requirements(v, args[0]);
    Obj *object = solver_operator(v, args[0]);
    int needed = which == 2 ? 4 : 3;
    Val settings = argc > needed ? args[needed] : nil();
    Entry *criterion = NULL, *absolute = NULL;
    if (isobj(settings, O_MAP)) {
        Table *table = &settings.o->as.map.tab;
        if (which == 0)
            absolute = tablefind(table, "atol");
        else
            criterion = tablefind(table, "normwise");
    }
    if (criterion && criterion->val.t != V_BOOL)
        vmerror_kind(v, "type", "normwise verification option must be Boolean");
    bool normwise = criterion && criterion->val.n;
    double atol = absolute ? asnum(v, absolute->val) : 0;
    if (!isfinite(atol) || atol < 0)
        vmerror_kind(v, "domain", "verification atol must be finite and nonnegative");
    SolverOptions opts = solver_options_with_extra(v, settings, !!criterion + !!absolute);
    check_options(v, settings, opts, which);
    size_t m, n;
    linop_shape(v, object, &m, &n);
    if (!m || !n || m > ARDA_MAX_ELEMENTS || n > ARDA_MAX_ELEMENTS || (which == 1 && m != n))
        vmerror_kind(v, "shape", "invalid verification operator dimensions");
    bool complex = which == 1 && (isobj(args[1], O_COMPLEX) || isobj(args[2], O_MAP));
    size_t count = which == 0 ? 2 * m + n : which == 2 ? 2 * (m + n) : (complex ? 4 : 2) * n;
    size_t bytes = count * sizeof(double), extra = 0,
           op_bytes = linop_workspace(v, object, which == 2);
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
    if (extra > opts.workspace_limit || bytes > opts.workspace_limit - extra ||
        op_bytes > opts.workspace_limit - extra - bytes)
        vmerror_kind(v, "memory_budget", "condition estimation exceeds solver workspace_bytes");
    Obj *buf = solver_workspace(v, bytes, op_bytes, extra, &opts);
    double *work = (double *)buf->as.buffer.data;
    LinopContext context;
    LinearOperator op = linop_open(v, object, &context, which == 2);
    Obj *out = newobj(v, O_MAP);
    long double residual, alternative, a_scale = 0;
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
        residual = svd_check(v, &context, op, args[1], args[2], args[3], work, out, a_scale,
                             normwise ? &alternative : NULL);
    linop_close(v, &context);
    solver_workspace_done(v, buf);
    metric(v, out, "residual", residual);
    if (normwise)
        metric(v, out, "normwise_residual", alternative);
    long double threshold = zero_rhs && absolute ? atol : opts.tolerance;
    long double measured = normwise ? alternative : residual;
    VerificationCriterion checked = which == 0 ? zero_rhs ? VERIFY_ABSOLUTE_L2 : VERIFY_RELATIVE_L2
                                    : which == 1
                                        ? normwise ? VERIFY_EIGEN_NORMWISE : VERIFY_EIGEN_PRODUCT
                                    : normwise ? VERIFY_SVD_NORMWISE
                                               : VERIFY_SVD_PRODUCT;
    sparse_result_field(v, out, "verified", boolean(isfinite(measured) && measured <= threshold));
    /* The default zero-RHS result retains its legacy verdict. Exportable
     * verification of an absolute residual requires an explicit atol. */
    sparse_result_field(v, out, "verification",
                        zero_rhs && !absolute
                            ? nil()
                            : verification_receipt(v, checked, measured, threshold, "portable", 1));
    return objval(out);
}
