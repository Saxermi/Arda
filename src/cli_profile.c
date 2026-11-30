#include "cli_profile.h"

#include "../include/arda.h"
#include <unistd.h>

static const char *const io_names[] = {"rchar", "wchar", "read_bytes", "write_bytes"};

static bool io_snapshot(uint64_t counters[4]) {
    FILE *file = fopen("/proc/self/io", "r");
    if (!file)
        return false;
    char line[128], name[32];
    unsigned found = 0;
    uint64_t value;
    while (fgets(line, sizeof line, file)) {
        if (sscanf(line, "%31[^:]: %" SCNu64, name, &value) != 2)
            continue;
        for (size_t i = 0; i < sizeof io_names / sizeof *io_names; i++)
            if (!strcmp(name, io_names[i])) {
                counters[i] = value;
                found |= 1u << i;
            }
    }
    fclose(file);
    return found == 15;
}

static void numa_snapshot(FILE *output) {
    FILE *file = fopen("/proc/self/numa_maps", "r");
    if (!file) {
        fputs("null", output);
        return;
    }
    enum { MAX_NODES = 1024 };
    uint64_t pages[MAX_NODES] = {0};
    bool valid = true;
    char *line = NULL;
    size_t capacity = 0;
    while (getline(&line, &capacity, file) >= 0) {
        char *token = NULL;
        for (char *part = strtok_r(line, " \n", &token); part;
             part = strtok_r(NULL, " \n", &token)) {
            unsigned node;
            uint64_t count;
            if (*part != 'N' || sscanf(part, "N%u=%" SCNu64, &node, &count) != 2)
                continue;
            if (node >= MAX_NODES || UINT64_MAX - pages[node] < count) {
                valid = false;
                break;
            }
            pages[node] += count;
        }
        if (!valid)
            break;
    }
    valid = valid && !ferror(file);
    fclose(file);
    free(line);
    if (!valid) {
        fputs("null", output);
        return;
    }
    fputc('{', output);
    const char *separator = "";
    for (unsigned node = 0; node < MAX_NODES; node++)
        if (pages[node]) {
            numeric_fprintf(output, "%s\"%u\":%" PRIu64, separator, node, pages[node]);
            separator = ",";
        }
    fputc('}', output);
}

static uint64_t process_peak_rss(const struct rusage *usage) {
#ifdef __linux__
    (void)usage;
    // On Linux getrusage can retain the parent's pre-exec high-water mark.
    // VmHWM starts with the address space of this executable.
    FILE *file = fopen("/proc/self/status", "r");
    if (!file)
        return 0;
    char line[256];
    uint64_t kib = 0;
    while (fgets(line, sizeof line, file))
        if (sscanf(line, "VmHWM: %" SCNu64 " kB", &kib) == 1)
            break;
    fclose(file);
    return kib <= UINT64_MAX / 1024 ? kib * 1024 : 0;
#elif defined(__APPLE__)
    return (uint64_t)usage->ru_maxrss;
#else
    (void)usage;
    return 0;
#endif
}

void cli_profile_start(CliProfile *profile) {
    profile->io_available = io_snapshot(profile->io);
    profile->usage_available = !getrusage(RUSAGE_SELF, &profile->usage);
    clock_gettime(CLOCK_MONOTONIC, &profile->start);
}

static double time_value(struct timeval time) {
    return (double)time.tv_sec + (double)time.tv_usec * 1e-6;
}

bool cli_profile_finish(const CliProfile *profile, const VM *v, const GCProfile *gc, int status,
                        int rank, int ranks, double finalize_seconds) {
    struct timespec end = {0};
    struct rusage usage = {0};
    fflush(stdout);
    fflush(stderr);
    clock_gettime(CLOCK_MONOTONIC, &end);
    bool usage_available = profile->usage_available && !getrusage(RUSAGE_SELF, &usage);
    uint64_t io[4];
    bool io_available = profile->io_available && io_snapshot(io);
    FILE *output = fdopen(profile->fd, "w");
    if (!output)
        return false;
    double elapsed = (double)(end.tv_sec - profile->start.tv_sec) +
                     (double)(end.tv_nsec - profile->start.tv_nsec) * 1e-9;
    numeric_fprintf(output,
                    "{\"schema\":1,\"kind\":\"arda_profile\",\"arda_version\":\"%s\","
                    "\"exit_status\":%d,\"wall_seconds\":%.9f,",
                    ARDA_VERSION, status, elapsed);
    if (usage_available) {
        numeric_fprintf(output,
                        "\"user_cpu_seconds\":%.6f,\"system_cpu_seconds\":%.6f,"
                        "\"minor_faults\":%ld,\"major_faults\":%ld,",
                        time_value(usage.ru_utime) - time_value(profile->usage.ru_utime),
                        time_value(usage.ru_stime) - time_value(profile->usage.ru_stime),
                        usage.ru_minflt - profile->usage.ru_minflt,
                        usage.ru_majflt - profile->usage.ru_majflt);
    } else {
        fputs("\"user_cpu_seconds\":null,\"system_cpu_seconds\":null,\"minor_faults\":null,"
              "\"major_faults\":null,",
              output);
    }
    uint64_t rss = process_peak_rss(&usage);
    if (rss)
        numeric_fprintf(output, "\"peak_rss_bytes\":%" PRIu64 ",", rss);
    else
        fputs("\"peak_rss_bytes\":null,", output);
    numeric_fprintf(output,
                    "\"gc\":{\"sweeps\":%zu,\"total_sweep_ns\":%" PRIu64
                    ",\"max_sweep_ns\":%" PRIu64 ",\"peak_managed_bytes\":%zu},"
                    "\"peak_tensor_budgeted_bytes\":%zu,\"io\":",
                    gc->sweeps, gc->total_ns, gc->max_ns, gc->peak_bytes, v->tensor_memory.peak);
    if (io_available) {
        const char *separator = "{";
        for (size_t i = 0; i < sizeof io_names / sizeof *io_names; i++) {
            numeric_fprintf(output, "%s\"%s\":%" PRIu64, separator, io_names[i],
                            io[i] >= profile->io[i] ? io[i] - profile->io[i] : 0);
            separator = ",";
        }
        fputc('}', output);
    } else {
        fputs("null", output);
    }
    fputs(",\"numa_resident_mapping_pages\":", output);
    numa_snapshot(output);
    fputs(",\"mpi\":", output);
    if (ranks > 0)
        numeric_fprintf(output,
                        "{\"rank\":%d,\"ranks\":%d,\"finalize_seconds\":%.9f,"
                        "\"api_calls\":%" PRIu64 ",\"api_seconds\":%.9f}",
                        rank, ranks, finalize_seconds, v->mpi_profile->calls,
                        v->mpi_profile->seconds);
    else
        fputs("null", output);
    fputs(",\"error_code\":", output);
    if (status && *v->host_error_code)
        json_string(output, v->host_error_code);
    else
        fputs("null", output);
    fputs(",\"error_message\":", output);
    if (status && *v->error)
        json_string(output, v->error);
    else
        fputs("null", output);
    fputs("}\n", output);
    bool ok = !ferror(output);
    return fclose(output) == 0 && ok;
}
