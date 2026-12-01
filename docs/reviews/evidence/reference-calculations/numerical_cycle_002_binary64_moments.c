/* Build from the repository root with GCC on an x86-64 target.
 * -mlong-double-64 selects binary64 compiler arithmetic. The aliases keep calls
 * ABI-compatible with a glibc built for the usual x86-64 long double. */
#include <assert.h>
#include <float.h>
#include <math.h>

_Static_assert(LDBL_MANT_DIG == DBL_MANT_DIG && LDBL_MAX_EXP == DBL_MAX_EXP,
               "This harness requires binary64 long double arithmetic");

#define scalbnl scalbn
#define sqrtl sqrt
#include "moments.h"

int main(void) {
    ScaledMoments wide = {0}, narrow = {0}, offset = {0};
    scaled_moments_update(&wide, -DBL_MAX);
    scaled_moments_update(&wide, DBL_MAX);
    scaled_moments_update(&narrow, -DBL_TRUE_MIN);
    scaled_moments_update(&narrow, DBL_TRUE_MIN);
    scaled_moments_update(&offset, 0x1p53);
    scaled_moments_update(&offset, 0x1p53 + 2);
    scaled_moments_update(&offset, 0x1p53 + 2);
    assert(scaled_moments_spread(&wide, 0, 1) == DBL_MAX);
    assert(isinf(scaled_moments_spread(&wide, 0, 0)));
    assert(scaled_moments_spread(&narrow, 0, 1) == DBL_TRUE_MIN);
    assert(fabs((double)scaled_moments_spread(&offset, 0, 0) - 8.0 / 9) < 1e-15);
    return 0;
}
