#ifndef ARDA_OPTIMIZER_H
#define ARDA_OPTIMIZER_H

#include "arda.h"

typedef struct {
    double lr, beta1, beta2, epsilon, decay, correct1, correct2;
} AdamRule;

AdamRule optimizer_adam_rule(double lr, double beta1, double beta2, double epsilon, double decay,
                             int64_t step);
bool optimizer_adam_element(AdamRule rule, double p, double g, double m, double s, double *out,
                            double *first, double *second);
bool optimizer_sgd_element(double p, double g, double lr, double *out);

#endif
