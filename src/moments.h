#ifndef ARDA_MOMENTS_H
#define ARDA_MOMENTS_H

#include <math.h>
#include <stdint.h>

/* Welford's recurrence, applied to samples centered at a fixed origin. */
static inline void moments_update(uint64_t count, long double value, long double *mean,
                                  long double *squares) {
    long double delta = value - *mean;
    *mean += delta / count;
    *squares += delta * (value - *mean);
}

typedef struct {
    uint64_t count;
    double origin, magnitude;
    int exponent;
    long double mean, squares;
} ScaledMoments;

/* Keep the fixed origin for nearby samples. Expand the power-of-two scale
 * when a larger exponent arrives, so the state is bounded even for streams. */
static inline void scaled_moments_update(ScaledMoments *state, double value) {
    if (!state->count)
        state->origin = value;
    double magnitude = fabs(value);
    if (magnitude > state->magnitude) {
        int exponent = ilogb(magnitude);
        if (state->magnitude && exponent != state->exponent) {
            int shift = state->exponent - exponent;
            state->mean = scalbnl(state->mean, shift);
            state->squares = scalbnl(state->squares, 2 * shift);
        }
        state->magnitude = magnitude;
        state->exponent = exponent;
    }
    int shift = -state->exponent;
    long double delta = (long double)value - state->origin;
    long double centered = isfinite(delta) ? scalbnl(delta, shift)
                                           : scalbnl(value, shift) - scalbnl(state->origin, shift);
    moments_update(++state->count, centered, &state->mean, &state->squares);
}

static inline long double scaled_moments_mean(const ScaledMoments *state) {
    return scalbnl(scalbnl(state->origin, -state->exponent) + state->mean, state->exponent);
}

static inline long double scaled_moments_spread(const ScaledMoments *state, uint64_t ddof,
                                                int standard_deviation) {
    long double scaled = state->squares / (state->count - ddof);
    return standard_deviation ? scalbnl(sqrtl(scaled), state->exponent)
                              : scalbnl(scaled, 2 * state->exponent);
}

#endif
