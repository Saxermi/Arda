#ifndef ARDA_VERIFICATION_H
#define ARDA_VERIFICATION_H

#include "arda.h"

typedef enum {
    VERIFY_RELATIVE_L2,
    VERIFY_ABSOLUTE_L2,
    VERIFY_EIGEN_PRODUCT,
    VERIFY_EIGEN_NORMWISE,
    VERIFY_SVD_PRODUCT,
    VERIFY_SVD_NORMWISE
} VerificationCriterion;

Val verification_receipt(VM *v, VerificationCriterion criterion, long double residual,
                         long double upper, long double tolerance, const char *backend, int ranks);
bool verification_is_native(Val value);

#endif
