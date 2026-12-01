#include "solver.h"
#include "residual.h"
#include <fenv.h>
#include <float.h>

size_t krylov_elements(SolverMethod method, size_t m, size_t n, int restart, bool preconditioned) {
    size_t k = (size_t)restart;
    switch (method) {
    case SOLVER_CG:
        return (preconditioned ? 4 : 3) * n;
    case SOLVER_MINRES:
        return 7 * n;
    case SOLVER_GMRES:
        return (k + 3) * n + (k + 1) * k + 3 * k + 1;
    case SOLVER_BICGSTAB:
        return 8 * n;
    case SOLVER_LSQR:
        return 2 * m + 3 * n;
    case SOLVER_LSMR:
        return 2 * m + 4 * n;
    }
    return 0;
}

static void apply(const SolverProblem *p, const double *x, double *out) {
    p->op.apply(p->op.context, x, 1, out, 1);
}

static void transpose(const SolverProblem *p, const double *x, double *out) {
    p->op.apply_transpose(p->op.context, x, 1, out, 1);
}

static void scale_copy(size_t n, const double *x, long double divisor, double *out) {
    for (size_t i = 0; i < n; i++)
        out[i] = (double)(x[i] / divisor);
}

static void plus(size_t n, double *x, double factor, const double *y) {
    for (size_t i = 0; i < n; i++)
        x[i] += factor * y[i];
}

static bool cg_iteration(SolverProblem *p, double *r, double *z, double *d, double *q,
                         long double *old, bool restart) {
    size_t n = p->op.cols;
    if (z != r)
        preconditioner_apply(&p->preconditioner, r, z);
    long double rho = linear_dot(n, r, z);
    if (!(rho > 0) || !isfinite(rho))
        return false;
    if (restart)
        memcpy(d, z, n * sizeof(double));
    else {
        double beta = (double)(rho / *old);
        for (size_t i = 0; i < n; i++)
            d[i] = z[i] + beta * d[i];
    }
    apply(p, d, q);
    long double curvature = linear_dot(n, d, q);
    if (!(curvature > 0) || !isfinite(curvature)) {
        if (isfinite(curvature))
            p->stop = STOP_CURVATURE;
        return false;
    }
    double alpha = (double)(rho / curvature);
    if (!alpha || !solver_update(n, p->x, alpha, d))
        return false;
    plus(n, r, -alpha, q);
    *old = rho;
    return true;
}

static void cg(SolverProblem *p, double *r) {
    size_t n = p->op.cols;
    double *d = r + n, *q = p->residual;
    double *z = p->options.preconditioner == PC_NONE ? r : d + n;
    memcpy(r, p->b, n * sizeof(double));
    long double old = 0;
    bool restart = true;
    while (p->iterations < p->options.max_iterations) {
        if (!cg_iteration(p, r, z, d, q, &old, restart)) {
            if (p->stop != STOP_CURVATURE)
                p->stop = STOP_BREAKDOWN;
            return;
        }
        p->iterations++;
        long double estimate = linear_norm(n, r, 1) / p->rhs_norm;
        solver_trace(p, estimate);
        if (!isfinite(estimate)) {
            p->stop = STOP_BREAKDOWN;
            return;
        }
        restart = estimate <= p->options.tolerance;
        if (restart) {
            solver_check_primal(p);
            if (p->stop == STOP_CONVERGED)
                return;
            memcpy(r, p->residual, n * sizeof(double));
        }
    }
}

static void minres(SolverProblem *p, double *r1) {
    size_t n = p->op.cols;
    double *r2 = r1 + n, *y = r2 + n, *v = y + n;
    double *w = v + n, *w1 = w + n, *w2 = w1 + n;
    memcpy(r2, p->b, n * sizeof(double));
    long double old_beta = 0, beta = p->rhs_norm;
    long double cs = -1, sn = 0, dbar = 0, eps = 0, phi_bar = beta;
    while (p->iterations < p->options.max_iterations && beta > 0) {
        scale_copy(n, r2, beta, v);
        apply(p, v, y);
        if (p->iterations)
            plus(n, y, (double)(-beta / old_beta), r1);
        long double alpha = linear_dot(n, v, y);
        plus(n, y, (double)(-alpha / beta), r2);
        double *old = r1;
        r1 = r2;
        r2 = y;
        y = old;
        old_beta = beta;
        beta = linear_norm(n, r2, 1);
        long double old_eps = eps, delta = cs * dbar + sn * alpha;
        long double gbar = sn * dbar - cs * alpha;
        eps = sn * beta;
        dbar = -cs * beta;
        long double gamma = hypotl(gbar, beta);
        if (!(gamma > 0) || !isfinite(gamma))
            break;
        cs = gbar / gamma;
        sn = beta / gamma;
        long double phi = cs * phi_bar;
        phi_bar *= sn;
        for (size_t i = 0; i < n; i++)
            w[i] = (double)((v[i] - old_eps * w1[i] - delta * w2[i]) / gamma);
        if (!solver_update(n, p->x, (double)phi, w))
            break;
        old = w1;
        w1 = w2;
        w2 = w;
        w = old;
        p->iterations++;
        long double estimate = fabsl(phi_bar) / p->rhs_norm;
        solver_trace(p, estimate);
        if (estimate <= p->options.tolerance) {
            solver_check_primal(p);
            if (p->stop == STOP_CONVERGED)
                return;
        }
    }
    if (p->iterations < p->options.max_iterations)
        p->stop = STOP_BREAKDOWN;
}

/* Modified Gram-Schmidt twice for a column of the Arnoldi projection. */
long double krylov_orthogonalize(size_t n, const double *basis, int columns, double *vector,
                                 double *coefficients) {
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < columns; i++) {
            const double *v = basis + (size_t)i * n;
            double dot = (double)linear_dot(n, v, vector);
            if (coefficients)
                coefficients[i] += dot;
            plus(n, vector, -dot, v);
        }
    return linear_norm(n, vector, 1);
}

static double arnoldi(SolverProblem *p, double *basis, double *q, double *tmp, double *column,
                      int j) {
    size_t n = p->op.cols;
    apply(p, basis + (size_t)j * n, tmp);
    preconditioner_apply(&p->preconditioner, tmp, q);
    return (double)krylov_orthogonalize(n, basis, j + 1, q, column);
}

static bool gmres_update(SolverProblem *p, double *basis, double *h, double *g, double *delta,
                         int taken, int columns) {
    size_t n = p->op.cols, pitch = (size_t)columns + 1;
    for (int i = taken; i-- > 0;) {
        long double value = g[i];
        for (int j = i + 1; j < taken; j++)
            value -= (long double)h[(size_t)j * pitch + i] * g[j];
        g[i] = (double)(value / h[(size_t)i * pitch + i]);
        if (!isfinite(g[i]))
            return false;
    }
    memset(delta, 0, n * sizeof(double));
    for (int i = 0; i < taken; i++)
        plus(n, delta, g[i], basis + (size_t)i * n);
    return solver_update(n, p->x, 1, delta);
}

static void gmres(SolverProblem *p, double *basis) {
    size_t n = p->op.cols;
    int restart = p->options.restart;
    size_t pitch = (size_t)restart + 1;
    double *q = basis + pitch * n, *tmp = q + n, *h = tmp + n;
    double *cs = h + pitch * restart, *sn = cs + restart, *g = sn + restart;
    preconditioner_apply(&p->preconditioner, p->b, tmp);
    long double scale = linear_norm(n, tmp, 1);
    if (!(scale > 0) || !isfinite(scale)) {
        p->stop = STOP_BREAKDOWN;
        return;
    }
    memcpy(p->residual, p->b, n * sizeof(double));
    long double actual = 1;
    while (p->iterations < p->options.max_iterations && isfinite(actual)) {
        preconditioner_apply(&p->preconditioner, p->residual, q);
        long double beta = linear_norm(n, q, 1);
        if (!(beta > 0) || !isfinite(beta) || beta > DBL_MAX)
            break;
        scale_copy(n, q, beta, basis);
        memset(g, 0, pitch * sizeof(double));
        memset(h, 0, pitch * restart * sizeof(double));
        g[0] = (double)beta;
        int taken = 0;
        bool invariant = false, breakdown = false;
        for (int j = 0; j < restart && p->iterations < p->options.max_iterations; j++) {
            double *c = h + (size_t)j * pitch;
            double length = arnoldi(p, basis, q, tmp, c, j);
            if (!isfinite(length)) {
                breakdown = true;
                break;
            }
            for (int i = 0; i < j; i++) {
                double next = cs[i] * c[i] + sn[i] * c[i + 1];
                c[i + 1] = -sn[i] * c[i] + cs[i] * c[i + 1];
                c[i] = next;
            }
            double rho = hypot(c[j], length);
            if (!(rho > 0) || !isfinite(rho)) {
                breakdown = true;
                break;
            }
            cs[j] = c[j] / rho;
            sn[j] = length / rho;
            c[j] = rho;
            g[j + 1] = -sn[j] * g[j];
            g[j] *= cs[j];
            taken++;
            p->iterations++;
            long double estimate = fabs(g[j + 1]) / scale;
            solver_trace(p, estimate);
            invariant = length <= DBL_EPSILON * rho;
            if (invariant || estimate <= p->options.tolerance)
                break;
            scale_copy(n, q, length, basis + ((size_t)j + 1) * n);
        }
        if (!taken || !gmres_update(p, basis, h, g, tmp, taken, restart))
            break;
        if (breakdown)
            break;
        if (p->iterations == p->options.max_iterations)
            return;
        // In finite precision the updated residual can point outside the
        // nearly invariant basis. Restart only when the update made progress.
        long double next = solver_check_primal(p);
        if (p->stop == STOP_CONVERGED)
            return;
        if (invariant && isfinite(next) && next >= actual * (1 - 8 * DBL_EPSILON)) {
            p->stop = STOP_STAGNATION;
            return;
        }
        actual = next;
    }
    p->stop = STOP_BREAKDOWN;
}

static void bicgstab(SolverProblem *p, double *r) {
    size_t n = p->op.cols;
    double *r0 = r + n, *d = r0 + n, *v = d + n, *s = v + n;
    double *t = s + n, *phat = t + n, *shat = phat + n;
    memcpy(r, p->b, n * sizeof(double));
    memcpy(r0, r, n * sizeof(double));
    long double prev = 1, alpha = 1, omega = 1;
    while (p->iterations < p->options.max_iterations) {
        long double rho = linear_dot(n, r0, r);
        if (!rho || !isfinite(rho))
            break;
        double beta = (double)((rho / prev) * (alpha / omega));
        for (size_t i = 0; i < n; i++)
            d[i] = r[i] + beta * (d[i] - (double)omega * v[i]);
        preconditioner_apply(&p->preconditioner, d, phat);
        apply(p, phat, v);
        long double denom = linear_dot(n, r0, v);
        if (!denom || !isfinite(denom))
            break;
        alpha = rho / denom;
        for (size_t i = 0; i < n; i++)
            s[i] = r[i] - (double)alpha * v[i];
        long double estimate = linear_norm(n, s, 1) / p->rhs_norm;
        if (estimate <= p->options.tolerance) {
            if (!solver_update(n, p->x, (double)alpha, phat))
                break;
            p->iterations++;
            solver_trace(p, estimate);
            solver_check_primal(p);
            if (p->stop == STOP_CONVERGED)
                return;
            // Restart from the recomputed residual when the recursive estimate drifts.
            memcpy(r, p->residual, n * sizeof(double));
            memcpy(r0, r, n * sizeof(double));
            memset(d, 0, 2 * n * sizeof(double));
            prev = alpha = omega = 1;
            continue;
        }
        preconditioner_apply(&p->preconditioner, s, shat);
        apply(p, shat, t);
        long double tt = linear_dot(n, t, t);
        if (!(tt > 0) || !isfinite(tt))
            break;
        omega = linear_dot(n, t, s) / tt;
        if (!omega || !isfinite(omega))
            break;
        for (size_t i = 0; i < n; i++) {
            phat[i] = (double)alpha * phat[i] + (double)omega * shat[i];
            r[i] = s[i] - (double)omega * t[i];
        }
        if (!solver_update(n, p->x, 1, phat))
            break;
        p->iterations++;
        estimate = linear_norm(n, r, 1) / p->rhs_norm;
        solver_trace(p, estimate);
        if (estimate <= p->options.tolerance) {
            solver_check_primal(p);
            if (p->stop == STOP_CONVERGED)
                return;
            memcpy(r, p->residual, n * sizeof(double));
            memcpy(r0, r, n * sizeof(double));
            memset(d, 0, 2 * n * sizeof(double));
            prev = alpha = omega = 1;
            continue;
        }
        prev = rho;
    }
    if (p->iterations < p->options.max_iterations)
        p->stop = STOP_BREAKDOWN;
}

typedef struct {
    long double alpha, beta;
    double *u, *v, *work_m, *work_n;
    const double *packed;
    double *magnitudes;
    long double transpose_roundoff, transpose_tolerance;
    double coefficient_max;
} Bidiagonal;

static void packed_transpose(const SolverProblem *p, const Bidiagonal *s, const double *input) {
    size_t m = p->op.rows, n = p->op.cols;
    double *sums = s->work_n, *magnitudes = s->magnitudes;
    memset(sums, 0, n * sizeof(*sums));
    memset(magnitudes, 0, n * sizeof(*magnitudes));
    for (size_t i = 0; i < m; i++) {
        const double *row = s->packed + i * n;
        double weight = input[i];
        for (size_t j = 0; j < n; j++) {
            double term = row[j] * weight;
            sums[j] += term;
            magnitudes[j] += fabs(term);
        }
    }
}

static bool recurrence_transpose(const SolverProblem *p, const Bidiagonal *s) {
    if (!s->packed)
        return false;
    packed_transpose(p, s, s->u);

    /* Enclose Float64 product and summation error componentwise, using
     * headroom for rounding of the absolute sum itself and underflow.
     * Only the recurrence uses this product. The exact-scale initial
     * transpose and both stopping certificates remain compensated. */
    size_t m = p->op.rows, n = p->op.cols;
    long double scale = linear_norm(n, s->magnitudes, 1);
    long double uncertainty =
        s->transpose_roundoff * scale + (4 * (long double)m * DBL_MIN) * sqrtl(n);
    long double actual = linear_norm(n, s->work_n, 1);
    return isfinite(actual) && uncertainty <= s->transpose_tolerance * actual;
}

static void bidiagonal_step(const SolverProblem *p, Bidiagonal *s) {
    size_t m = p->op.rows, n = p->op.cols;
    apply(p, s->v, s->work_m);
    plus(m, s->work_m, (double)-s->alpha, s->u);
    s->beta = linear_norm(m, s->work_m, 1);
    if (s->beta)
        scale_copy(m, s->work_m, s->beta, s->u);
    else
        memset(s->u, 0, m * sizeof(double));
    if (!recurrence_transpose(p, s))
        transpose(p, s->u, s->work_n);
    plus(n, s->work_n, (double)-s->beta, s->v);
    s->alpha = linear_norm(n, s->work_n, 1);
    if (s->alpha)
        scale_copy(n, s->work_n, s->alpha, s->v);
    else
        memset(s->v, 0, n * sizeof(double));
}

typedef struct {
    long double rho, c, s;
} Rotation;

static Rotation rotate(long double a, long double b) {
    long double rho = hypotl(a, b);
    return rho ? (Rotation){rho, a / rho, b / rho} : (Rotation){0, 1, 0};
}

/* A single residual component can rule out its L2 stopping test.
 * Use generous rounding bounds here. Every accepted candidate and each
 * returned measurement still use the full compensated checks. */
static bool outside_tolerance(SolverProblem *p, const Bidiagonal *s) {
    if (!s->packed || p->trace || !isfinite(p->normal_rhs_upper))
        return false;

    size_t m = p->op.rows, n = p->op.cols;
    double xmax = 0, rmax = 0;
    for (size_t j = 0; j < n; j++)
        xmax = fmax(xmax, fabs(p->x[j]));
    apply(p, p->x, p->residual);
    for (size_t i = 0; i < m; i++) {
        double r = p->b[i] - p->residual[i];
        if (!isfinite(r))
            return false;
        p->residual[i] = r;
        rmax = fmax(rmax, fabs(r));
    }

    long double amax = s->coefficient_max, tolerance = p->options.tolerance;
    long double rhs = p->rhs_norm * (1 + residual_norm_margin(m));
    /* The forward product uses four partial sums, then rounds the result
     * to Float64 before subtraction. Bound each exact residual component
     * by a termwise rounding allowance and a subnormal floor. */
    long double forward_scale = rhs + (long double)n * amax * xmax;
    long double forward_error =
        2 * (n + 8) * (long double)DBL_EPSILON * forward_scale + 4 * (n + 8) * (long double)DBL_MIN;
    if (!(rmax > 2 * (forward_error + tolerance * rhs)))
        return false;

    packed_transpose(p, s, p->residual);
    double gmax = 0, scale = 0;
    for (size_t j = 0; j < n; j++) {
        if (!isfinite(s->work_n[j]) || !isfinite(s->magnitudes[j]))
            return false;
        gmax = fmax(gmax, fabs(s->work_n[j]));
        scale = fmax(scale, s->magnitudes[j]);
    }
    /* The transpose adds its own roundoff and propagates at most
     * m*amax times the forward uncertainty into each component. */
    long double normal_error =
        s->transpose_roundoff * scale + 4 * (long double)m * DBL_MIN + m * amax * forward_error;
    long double normal_rhs = p->normal_rhs_upper ? p->normal_rhs_upper : 1;
    return gmax > 2 * (normal_error + tolerance * normal_rhs);
}

static bool least_stop(SolverProblem *p, const Bidiagonal *b, long double residual,
                       long double normal_estimate) {
    long double normal;
    if (p->normal_rhs_norm)
        normal_estimate /= p->normal_rhs_norm;
    /* Recurrence estimates select candidates. Check periodically as well,
     * and check the first step when the initial transposed RHS is small. */
    bool first = p->iterations == 1 && p->normal_rhs_norm / p->rhs_norm < 1e-8L;
    bool candidate =
        first || residual <= p->options.tolerance || normal_estimate <= p->options.tolerance;
    if (!candidate && p->iterations % 16 == 0)
        candidate = !outside_tolerance(p, b);
    bool done = candidate && solver_least_check(p, false, &residual, &normal);
    if (done) {
        p->checked_residual = residual;
        p->checked_normal = normal;
    }
    solver_trace(p, residual);
    return done;
}

static void lsqr(SolverProblem *p, Bidiagonal *b, double *w) {
    size_t n = p->op.cols;
    memcpy(w, b->v, n * sizeof(double));
    long double rho_bar = b->alpha, phi_bar = b->beta;
    while (p->iterations < p->options.max_iterations) {
        bidiagonal_step(p, b);
        Rotation q = rotate(rho_bar, b->beta);
        if (!(q.rho > 0) || !isfinite(q.rho) || !isfinite(b->alpha))
            break;
        long double theta = q.s * b->alpha, phi = q.c * phi_bar;
        rho_bar = -q.c * b->alpha;
        phi_bar *= q.s;
        if (!solver_update(n, p->x, (double)(phi / q.rho), w))
            break;
        for (size_t i = 0; i < n; i++)
            w[i] = b->v[i] - (double)(theta / q.rho) * w[i];
        p->iterations++;
        if (least_stop(p, b, fabsl(phi_bar) / p->rhs_norm, fabsl(b->alpha * q.s * phi)))
            return;
    }
    if (p->iterations < p->options.max_iterations)
        p->stop = STOP_BREAKDOWN;
}

static void lsmr(SolverProblem *p, Bidiagonal *b, double *h) {
    size_t n = p->op.cols;
    double *hbar = h + n;
    memcpy(h, b->v, n * sizeof(double));
    long double zeta_bar = b->alpha * b->beta, alpha_bar = b->alpha;
    Rotation q = {1, 1, 0}, qbar = {1, 1, 0};
    while (p->iterations < p->options.max_iterations) {
        bidiagonal_step(p, b);
        long double old_rho = q.rho, old_bar = qbar.rho;
        q = rotate(alpha_bar, b->beta);
        long double theta = q.s * b->alpha, theta_bar = qbar.s * q.rho;
        alpha_bar = q.c * b->alpha;
        qbar = rotate(qbar.c * q.rho, theta);
        if (!(q.rho > 0 && qbar.rho > 0) || !isfinite(q.rho) || !isfinite(qbar.rho))
            break;
        long double zeta = qbar.c * zeta_bar;
        zeta_bar *= -qbar.s;
        double hscale = (double)((theta_bar / old_bar) * (q.rho / old_rho));
        for (size_t i = 0; i < n; i++)
            hbar[i] = h[i] - hscale * hbar[i];
        if (!solver_update(n, p->x, (double)((zeta / qbar.rho) / q.rho), hbar))
            break;
        for (size_t i = 0; i < n; i++)
            h[i] = b->v[i] - (double)(theta / q.rho) * h[i];
        p->iterations++;
        if (least_stop(p, b, solver_residual(p), fabsl(zeta_bar)))
            return;
    }
    if (p->iterations < p->options.max_iterations)
        p->stop = STOP_BREAKDOWN;
}

void krylov_run(SolverProblem *p, SolverMethod method, double *w) {
    switch (method) {
    case SOLVER_CG:
        cg(p, w);
        return;
    case SOLVER_MINRES:
        minres(p, w);
        return;
    case SOLVER_GMRES:
        gmres(p, w);
        return;
    case SOLVER_BICGSTAB:
        bicgstab(p, w);
        return;
    case SOLVER_LSQR:
    case SOLVER_LSMR: {
        size_t m = p->op.rows, n = p->op.cols;
        Bidiagonal b = {.u = w, .v = w + m, .work_m = w + m + n, .work_n = w + 2 * m + n};
        b.beta = p->rhs_norm;
        scale_copy(m, p->b, b.beta, b.u);
        b.alpha = p->least_alpha;
        if (isnan(b.alpha)) {
            transpose(p, b.u, b.work_n);
            b.alpha = linear_norm(n, b.work_n, 1);
            if (b.alpha > 0 && isfinite(b.alpha))
                scale_copy(n, b.work_n, b.alpha, b.v);
        } else {
            memcpy(b.v, p->normal, n * sizeof(double));
        }
        if (!isfinite(b.alpha)) {
            p->stop = STOP_BREAKDOWN;
            return;
        }
        if (!b.alpha)
            return;
        const Obj *matrix = p->context->op;
        b.transpose_roundoff = 2 * (m + 2) * (long double)DBL_EPSILON;
        b.transpose_tolerance = fminl(p->options.tolerance, 1e-10L) / 4;
        if (m >= 16 && n >= 8 && b.transpose_roundoff < b.transpose_tolerance &&
            matrix->type == O_ARRAY && tensor_contiguous((Obj *)matrix) &&
            fegetround() == FE_TONEAREST) {
            b.packed = matrix->as.array.data;
            b.magnitudes = p->normal; // Startup direction has already been copied.
            if (!p->trace)
                for (size_t i = 0; i < m * n; i++)
                    b.coefficient_max = fmax(b.coefficient_max, fabs(b.packed[i]));
        }
        if (method == SOLVER_LSQR)
            lsqr(p, &b, b.work_n + n);
        else
            lsmr(p, &b, b.work_n + n);
        return;
    }
    }
}
