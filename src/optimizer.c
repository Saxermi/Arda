#include "optimizer.h"

#define A(x) ((x)->as.array)

static Obj *vec(VM *v, Val x) {
    if (!isobj(x, O_ARRAY) || A(x.o).rank != 1)
        vmerror(v, "optimizer expects vectors");
    return tensor_contiguous(x.o) ? x.o : tensor_copy(v, x.o);
}

static double rate(VM *v, Val a) {
    double x = asnum(v, a);
    if (!isfinite(x) || x <= 0)
        vmerror(v, "learning rate must be positive and finite");
    return x;
}

bool optimizer_sgd_element(double p, double g, double lr, double *out) {
    *out = p - lr * g;
    return isfinite(p) && isfinite(g) && isfinite(*out);
}

AdamRule optimizer_adam_rule(double lr, double beta1, double beta2, double epsilon, double decay,
                             int64_t step) {
    return (AdamRule){lr,
                      beta1,
                      beta2,
                      epsilon,
                      decay,
                      -expm1((double)step * log(beta1)),
                      -expm1((double)step * log(beta2))};
}

bool optimizer_adam_element(AdamRule rule, double p, double g, double m, double s, double *out,
                            double *first, double *second) {
    if (!isfinite(p) || !isfinite(g) || !isfinite(m) || !isfinite(s) || s < 0)
        return false;
    *first = rule.beta1 * m + (1 - rule.beta1) * g;
    *second = rule.beta2 * s + (1 - rule.beta2) * g * g;
    *out = (1 - rule.lr * rule.decay) * p -
           rule.lr * (*first / rule.correct1) / (sqrt(*second / rule.correct2) + rule.epsilon);
    return isfinite(*first) && isfinite(*second) && isfinite(*out);
}

Val optimizer_call(VM *v, int id, int argc, Val *a) {
    int k = id - OPTIMIZER_BASE;
    if ((k != 0 && k != 1) || argc != (k == 0 ? 3 : 6))
        vmerror(v, "invalid optimizer function arity");
    Obj *p = vec(v, a[0]), *g = vec(v, a[1]);
    int n = A(p).rows;
    if (A(g).rows != n)
        vmerror(v, "optimizer shape mismatch");
    double lr = rate(v, a[k == 0 ? 2 : 5]);
    Obj *out = array_new(v, 1, n, 1);
    if (k == 0) {
        for (int i = 0; i < n; i++)
            if (!optimizer_sgd_element(A(p).data[i], A(g).data[i], lr, A(out).data + i))
                vmerror(v, "nonfinite SGD step");
        return objval(out);
    }
    Obj *m = vec(v, a[2]), *s = vec(v, a[3]);
    if (A(m).rows != n || A(s).rows != n)
        vmerror(v, "optimizer state shape mismatch");
    if (a[4].t != V_INT || a[4].i < 1)
        vmerror(v, "Adam step must start at 1");
    AdamRule rule = optimizer_adam_rule(lr, .9, .999, 1e-8, 0, a[4].i);
    Obj *nm = array_new(v, 1, n, 1), *ns = array_new(v, 1, n, 1);
    for (int i = 0; i < n; i++)
        if (!optimizer_adam_element(rule, A(p).data[i], A(g).data[i], A(m).data[i], A(s).data[i],
                                    A(out).data + i, A(nm).data + i, A(ns).data + i))
            vmerror(v, "nonfinite or invalid Adam step");
    Obj *report = newobj(v, O_MAP);
    Table *tab = &report->as.map.tab;
    tableset(v, report, tab, "parameters", objval(out));
    tableset(v, report, tab, "first_moment", objval(nm));
    tableset(v, report, tab, "second_moment", objval(ns));
    return objval(report);
}

Obj *optimizer_module(VM *v) {
    static const char *const names[] = {"sgd", "adam"};
    return named_native_module(v, "_optimizer", names, 2, OPTIMIZER_BASE);
}
