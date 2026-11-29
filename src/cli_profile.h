#ifndef ARDA_CLI_PROFILE_H
#define ARDA_CLI_PROFILE_H

#include "arda.h"

#include <sys/resource.h>
#include <time.h>

typedef struct {
    int fd;
    struct timespec start;
    struct rusage usage;
    uint64_t io[4];
    bool io_available, usage_available;
} CliProfile;

void cli_profile_start(CliProfile *profile);
bool cli_profile_finish(const CliProfile *profile, const VM *v, const GCProfile *gc, int status,
                        int rank, int ranks, double finalize_seconds);

#endif
