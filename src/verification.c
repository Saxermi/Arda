#include "verification.h"
#include <float.h>

static void field(VM *v, Obj *map, const char *key, Val value) {
    tableset(v, map, &map->as.map.tab, key, value);
}

static Val finite_measurement(long double value) {
    return isfinite(value) && value >= 0 && value <= DBL_MAX ? number((double)value) : nil();
}

Val verification_receipt(VM *v, VerificationCriterion criterion, long double residual,
                         long double upper, long double tolerance, const char *backend, int ranks) {
    static const char *const criteria[] = {
        "relative_l2",    "absolute_l2",          "eigen_product_relative",
        "eigen_normwise", "svd_product_relative", "svd_normwise"};
    Obj *map = newobj(v, O_MAP);
    Val measured = finite_measurement(residual), threshold = finite_measurement(tolerance);
    field(v, map, "kind", objval(string(v, "arda.verification")));
    field(v, map, "schema", integer(1));
    field(v, map, "criterion", objval(string(v, criteria[criterion])));
    field(v, map, "units", objval(string(v, criterion == VERIFY_ABSOLUTE_L2 ? "rhs" : "1")));
    field(v, map, "residual", measured);
    Val bound = finite_measurement(upper);
    if (bound.t == V_NUM && bound.n < upper)
        bound.n = nextafter(bound.n, INFINITY);
    field(v, map, "residual_upper_bound", bound);
    field(v, map, "tolerance", threshold);
    field(v, map, "source", objval(string(v, "recomputed_residual")));
    field(v, map, "backend", objval(string(v, backend)));
    field(v, map, "precision", objval(string(v, "float64")));
    field(v, map, "ranks", integer(ranks));
    field(v, map, "verified",
          boolean(measured.t != V_NIL && threshold.t != V_NIL && upper <= tolerance &&
                  residual <= tolerance));
    map->as.map.verification_receipt = true;
    return objval(map);
}

bool verification_is_native(Val value) {
    return isobj(value, O_MAP) && value.o->as.map.verification_receipt;
}
