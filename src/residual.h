#ifndef ARDA_RESIDUAL_H
#define ARDA_RESIDUAL_H

#include <float.h>
#include <math.h>
#include <stddef.h>

/* Two-term expansion with an absolute uncertainty for unrepresented terms. */
typedef struct {
    long double high, low, error;
} ResidualSum;

static inline long double residual_upward_add(long double a, long double b) {
    return b ? nextafterl(a + b, INFINITY) : a;
}

static inline long double residual_sum_error(long double a, long double b, long double sum) {
    return fabsl(a) >= fabsl(b) ? (a - sum) + b : (b - sum) + a;
}

static inline void residual_accumulate(ResidualSum *s, long double term) {
    long double high = s->high + term;
    long double carry = residual_sum_error(s->high, term, high);
    long double low = s->low + carry;
    s->error += fabsl(residual_sum_error(s->low, carry, low));
    s->high = high;
    s->low = low;
}

static inline void residual_product(ResidualSum *s, long double a, long double b, bool precise) {
    if (!a || !b)
        return;
    long double rounded = a * b;
    residual_accumulate(s, rounded);
    if (fabsl(a) == 1 || fabsl(b) == 1)
        return;
    if (precise)
        residual_accumulate(s, fmal(a, b, -rounded));
    else
        s->error += fabsl(rounded) * LDBL_EPSILON;
    if (fabsl(rounded) < LDBL_MIN / LDBL_EPSILON)
        s->error += LDBL_MIN;
}

/* The uncertainty sum has a bounded number of nonnegative additions
 * per term and no more than ARDA_MAX_ELEMENTS terms in a checked product.
 * The factor two also covers rounding of that sum on binary64 long double. */
static inline long double residual_error(ResidualSum sum, long double value) {
    return residual_upward_add(2 * sum.error, fabsl(residual_sum_error(sum.high, sum.low, value)));
}

typedef struct {
    long double value, lower, upper;
} ResidualNorm;

typedef struct {
    long double scale, squares;
} ResidualL2;

/* Accumulate nonnegative magnitudes without squaring outside their range. */
static inline void residual_l2_add(ResidualL2 *norm, long double magnitude) {
    if (!isfinite(magnitude)) {
        *norm = (ResidualL2){INFINITY, 1};
    } else if (magnitude > norm->scale) {
        long double ratio = norm->scale / magnitude;
        norm->squares = 1 + norm->squares * ratio * ratio;
        norm->scale = magnitude;
    } else if (magnitude) {
        long double ratio = magnitude / norm->scale;
        norm->squares += ratio * ratio;
    }
}

static inline long double residual_l2_value(ResidualL2 norm) {
    return norm.scale * sqrtl(norm.squares);
}

static inline void residual_norm_add(ResidualNorm *norm, ResidualSum sum) {
    long double value = sum.high + sum.low;
    long double error = residual_error(sum, value);
    if (!isfinite(value) || !isfinite(error)) {
        *norm = (ResidualNorm){INFINITY, 0, INFINITY};
        return;
    }
    long double magnitude = fabsl(value);
    long double lower = error ? fmaxl(0, nextafterl(magnitude - error, 0)) : magnitude;
    norm->value = hypotl(norm->value, magnitude);
    norm->lower = hypotl(norm->lower, lower);
    norm->upper = hypotl(norm->upper, residual_upward_add(magnitude, error));
}

static inline long double residual_norm_margin(size_t count) {
    return 8 * ((long double)count + 2) * LDBL_EPSILON;
}

/* A zero numerator is certified only if its uncertainty was also zero. */
static inline long double residual_ratio_bound(long double upper, long double lower, size_t count) {
    if (!isfinite(upper) || !isfinite(lower))
        return INFINITY;
    if (upper == 0)
        return 0;
    long double margin = residual_norm_margin(count);
    if (!(lower > 0) || margin >= 1)
        return INFINITY;
    long double bound = (upper / lower) * (1 + margin) / (1 - margin);
    return nextafterl(bound, INFINITY);
}

#endif
