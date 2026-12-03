#include "experiment.h"
#include "cpu_kernels.h"
#include "metadata.h"
#include "verification.h"
#include "../include/arda.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

enum { MANIFEST_HEADER = 16 };
static const unsigned char manifest_magic[8] = "ARDAEXP1";

typedef struct {
    Val manifest;
    size_t payload, limit;
} WriteManifest;

static bool write_manifest(int fd, const void *context) {
    const WriteManifest *job = context;
    unsigned char header[MANIFEST_HEADER], digest[SHA256_BYTES];
    memcpy(header, manifest_magic, sizeof manifest_magic);
    record_put_u64(header + 8, job->payload);
    RecordOutput out = {.fd = fd, .limit = job->limit, .hash = sha256_begin(), .checksummed = true};
    if (!record_emit(&out, header, sizeof header) || !metadata_binary(&out, job->manifest))
        return false;
    sha256_finish(&out.hash, digest);
    out.checksummed = false;
    return record_emit(&out, digest, sizeof digest) && record_flush(&out);
}

static Val save(VM *v, Val path, Val value, Val options) {
    const char *file = asstr(v, path);
    if (!isobj(value, O_MAP))
        vmerror_kind(v, "type", "experiment manifest must be a map");
    size_t limit = record_budget(v, options, METADATA_BYTES);
    const size_t framing = MANIFEST_HEADER + SHA256_BYTES;
    RecordOutput count = {.fd = -1, .limit = limit};
    if (!record_emit(&count, NULL, framing) || !metadata_binary(&count, value))
        record_error(v, "experiment manifest", errno);
    WriteManifest job = {.manifest = value, .payload = count.size - framing, .limit = limit};
    int cause = tensor_publish_file(file, write_manifest, &job);
    if (cause)
        record_error(v, "experiment manifest publication", cause);
    return integer((int64_t)count.size);
}

static int input_file(VM *v, Val path, uint64_t limit, uint64_t *size) {
    const char *file = asstr(v, path);
    int fd = open(file, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0)
        vmerror_kind(v, "io", "cannot open experiment input: %s", strerror(errno));
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        vmerror_kind(v, "io", "experiment input must be a regular file");
    }
    if ((uintmax_t)st.st_size > limit) {
        close(fd);
        vmerror_kind(v, "disk_budget", "experiment input exceeds the byte limit");
    }
    *size = (uint64_t)st.st_size;
    return fd;
}

static bool read_bytes(int fd, unsigned char *out, size_t bytes) {
    while (bytes) {
        ssize_t read_count = read(fd, out, bytes);
        if (read_count < 0 && errno == EINTR)
            continue;
        if (read_count <= 0)
            return false;
        bytes -= (size_t)read_count;
        out += read_count;
    }
    return true;
}

static bool at_end(int fd) {
    unsigned char extra;
    ssize_t read_count;
    do {
        read_count = read(fd, &extra, 1);
    } while (read_count < 0 && errno == EINTR);
    return read_count == 0;
}

static Val load(VM *v, Val filename, Val budget) {
    size_t limit = record_budget(v, budget, METADATA_BYTES);
    uint64_t bytes;
    int fd = input_file(v, filename, limit, &bytes);
    size_t size = (size_t)bytes, framing = MANIFEST_HEADER + SHA256_BYTES;
    if (size <= framing || size > tensor_memory_available(v)) {
        close(fd);
        if (size <= framing)
            vmerror_kind(v, "manifest_format", "experiment manifest is truncated");
        vmerror_kind(v, "memory_budget", "experiment manifest exceeds the tensor budget");
    }
    Obj *scratch = buffer_new(v, size);
    const unsigned char *data = scratch->as.buffer.data;
    bool ok = read_bytes(fd, scratch->as.buffer.data, size) && at_end(fd);
    close(fd);
    Val result;
    if (ok && !memcmp(data, manifest_magic, sizeof manifest_magic) &&
        record_u64(data + 8) == size - framing) {
        Sha256 hash = sha256_begin();
        unsigned char digest[SHA256_BYTES];
        sha256_add(&hash, data, size - SHA256_BYTES);
        sha256_finish(&hash, digest);
        ok = !memcmp(digest, data + size - SHA256_BYTES, SHA256_BYTES) &&
             metadata_decode(v, data + MANIFEST_HEADER, size - framing, &result) &&
             isobj(result, O_MAP);
    } else {
        ok = false;
    }
    tensor_buffer_discard(v, scratch);
    if (!ok)
        vmerror_kind(v, "manifest_format", "invalid manifest version, checksum or metadata");
    return result;
}

static bool file_digest(int fd, uint64_t size, char hex[2 * SHA256_BYTES + 1]) {
    Sha256 hash = sha256_begin();
    unsigned char block[8192], digest[SHA256_BYTES];
    for (uint64_t remaining = size; remaining;) {
        size_t length = remaining < sizeof block ? (size_t)remaining : sizeof block;
        if (!read_bytes(fd, block, length))
            return false;
        sha256_add(&hash, block, length);
        remaining -= length;
    }
    if (!at_end(fd))
        return false;
    sha256_finish(&hash, digest);
    for (int i = 0; i < SHA256_BYTES; i++)
        snprintf(hex + 2 * i, 3, "%02x", (unsigned)digest[i]);
    return true;
}

static Val fingerprint(VM *v, Val path, Val budget) {
    if (budget.t != V_INT || budget.i < 0 || (uint64_t)budget.i > UINT64_MAX / 8)
        vmerror_kind(v, "disk_budget", "fingerprint needs a nonnegative explicit byte limit");
    uint64_t size;
    int fd = input_file(v, path, (uint64_t)budget.i, &size);
    char hex[2 * SHA256_BYTES + 1];
    bool ok = file_digest(fd, size, hex);
    close(fd);
    if (!ok)
        vmerror_kind(v, "io", "experiment input changed size or became unreadable");
    return objval(string(v, hex));
}

static Val executable_digest(VM *v) {
#ifdef __linux__
    /* procfs identifies the running image even after renaming the CLI.
     * In an embedded VM this would identify the host executable. */
    if (!v->embedded) {
        int fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd >= 0) {
            struct stat st;
            char hex[2 * SHA256_BYTES + 1];
            bool ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
                      st.st_size <= 256 * 1024 * 1024 && file_digest(fd, (uint64_t)st.st_size, hex);
            close(fd);
            if (ok)
                return objval(string(v, hex));
        }
    }
#else
    (void)v;
#endif
    return nil();
}

static Val field(Val value, const char *key) {
    Entry *entry = isobj(value, O_MAP) ? tablefind(&value.o->as.map.tab, key) : NULL;
    return entry ? entry->val : nil();
}

static void put(VM *v, Obj *object, const char *key, Val value) {
    tableset(v, object, &object->as.map.tab, key, value);
}

static bool sha256_hex(Val value) {
    if (!isobj(value, O_STRING))
        return false;
    const char *text = value.o->as.str.s;
    return strlen(text) == 2 * SHA256_BYTES && strspn(text, "0123456789abcdef") == 2 * SHA256_BYTES;
}

static Table *inputs_table(VM *v, Val value) {
    if (!isobj(value, O_MAP) || value.o->as.map.tab.n < 1 || value.o->as.map.tab.n > 128)
        vmerror_kind(v, "manifest_format", "expected 1 to 128 named inputs");
    return &value.o->as.map.tab;
}

Val experiment_manifest(VM *v, Val inputs) {
    vm_require_file_access(v);
    Table *table = inputs_table(v, inputs);
    Obj *record = newobj(v, O_MAP), *files = newobj(v, O_MAP);
    put(v, record, "schema", integer(1));
    put(v, record, "arda_version", objval(string(v, ARDA_VERSION)));
    put(v, record, "inputs", objval(files));
    for (int i = 0; i < table->cap; i++) {
        Entry *entry = &table->a[i];
        if (!entry->key)
            continue;
        Val path = field(entry->val, "path"), limit = field(entry->val, "max_bytes");
        Obj *file = newobj(v, O_MAP);
        put(v, file, "sha256", fingerprint(v, path, limit));
        put(v, file, "max_bytes", limit);
        put(v, files, entry->key, objval(file));
    }
    return objval(record);
}

Val experiment_reproduce(VM *v, Val manifest, Val paths) {
    vm_require_file_access(v);
    Val schema = field(manifest, "schema"), version = field(manifest, "arda_version");
    if (schema.t != V_INT || schema.i != 1 || !isobj(version, O_STRING))
        vmerror_kind(v, "manifest_format", "unsupported reproduction manifest");
    if (strcmp(version.o->as.str.s, ARDA_VERSION))
        vmerror_kind(v, "version_mismatch", "reproduction requires Arda %s", version.o->as.str.s);
    Table *expected = inputs_table(v, field(manifest, "inputs"));
    Table *approved = inputs_table(v, paths);
    if (expected->n != approved->n)
        vmerror_kind(v, "manifest_format",
                     "supply one local path and byte limit per manifest input");

    // Check the entire schema and approval map before opening any input.
    for (int i = 0; i < expected->cap; i++) {
        Entry *entry = &expected->a[i];
        if (!entry->key)
            continue;
        Entry *spec = tablefind(approved, entry->key);
        Val limit = field(entry->val, "max_bytes");
        Val cap = spec ? field(spec->val, "max_bytes") : nil();
        if (!spec || !isobj(field(spec->val, "path"), O_STRING) ||
            !sha256_hex(field(entry->val, "sha256")) || limit.t != V_INT || limit.i < 0 ||
            cap.t != V_INT || cap.i < 0)
            vmerror_kind(v, "manifest_format", "invalid input or approved path for '%s'",
                         entry->key);
    }
    for (int i = 0; i < expected->cap; i++) {
        Entry *entry = &expected->a[i];
        if (!entry->key)
            continue;
        Val spec = tablefind(approved, entry->key)->val;
        Val recorded = field(entry->val, "max_bytes"), cap = field(spec, "max_bytes");
        Val actual = fingerprint(v, field(spec, "path"), recorded.i < cap.i ? recorded : cap);
        if (strcmp(actual.o->as.str.s, field(entry->val, "sha256").o->as.str.s))
            vmerror_kind(v, "input_mismatch", "reproduction hash differs for '%s'", entry->key);
    }
    Obj *out = newobj(v, O_MAP);
    put(v, out, "verified", boolean(true));
    put(v, out, "arda_version", version);
    put(v, out, "inputs_checked", integer(expected->n));
    return objval(out);
}

static bool named(Val value, const char *text) {
    return isobj(value, O_STRING) && !strcmp(value.o->as.str.s, text);
}

static bool text_fields(Val value) {
    return value.t == V_NIL || value.t == V_BOOL || value.t == V_INT ||
           (value.t == V_NUM && isfinite(value.n)) || isobj(value, O_STRING);
}

static Obj *snapshot_options(VM *v, Val options) {
    Obj *copy = newobj(v, O_MAP);
    if (options.t == V_NIL)
        return copy;
    if (!isobj(options, O_MAP) || options.o->as.map.tab.n > 64)
        vmerror_kind(v, "replay_format", "backend_options must contain at most 64 named scalars");
    const Table *table = &options.o->as.map.tab;
    for (int i = 0; i < table->cap; i++) {
        const Entry *entry = table->a + i;
        if (entry->key) {
            if (!text_fields(entry->val))
                vmerror_kind(v, "replay_format", "backend options must be finite scalar metadata");
            put(v, copy, entry->key, entry->val);
        }
    }
    RecordOutput count = {.fd = -1, .limit = METADATA_BYTES / 4};
    if (!metadata_binary(&count, objval(copy)))
        record_error(v, "replay backend options", errno);
    return copy;
}

static Val snapshot_manifest(VM *v, Val manifest) {
    Val schema = field(manifest, "schema"), version = field(manifest, "arda_version");
    if (schema.t != V_INT || schema.i != 1 || !named(version, ARDA_VERSION))
        vmerror_kind(v, "manifest_format", "replay needs an input manifest for this Arda release");
    Table *table = inputs_table(v, field(manifest, "inputs"));
    Obj *copy = newobj(v, O_MAP), *files = newobj(v, O_MAP);
    put(v, copy, "schema", schema);
    put(v, copy, "arda_version", version);
    put(v, copy, "inputs", objval(files));
    for (int i = 0; i < table->cap; i++) {
        const Entry *entry = table->a + i;
        if (!entry->key)
            continue;
        Val hash = field(entry->val, "sha256"), limit = field(entry->val, "max_bytes");
        if (!sha256_hex(hash) || limit.t != V_INT || limit.i < 0 ||
            (uint64_t)limit.i > UINT64_MAX / 8)
            vmerror_kind(v, "manifest_format", "invalid manifest input '%s'", entry->key);
        Obj *file = newobj(v, O_MAP);
        put(v, file, "sha256", hash);
        put(v, file, "max_bytes", limit);
        put(v, files, entry->key, objval(file));
    }
    return objval(copy);
}

static Val build_configuration(VM *v) {
    Obj *build = newobj(v, O_MAP);
    put(v, build, "abi", integer(ARDA_ABI_VERSION));
#ifdef __VERSION__
    put(v, build, "compiler", objval(string(v, __VERSION__)));
#else
    put(v, build, "compiler", nil());
#endif
    put(v, build, "architecture", objval(string(v, cpu_architecture())));
#if defined(ARDA_BLAS)
    put(v, build, "cblas", boolean(true));
#else
    put(v, build, "cblas", boolean(false));
#endif
#if defined(ARDA_LAPACK)
    put(v, build, "lapack", boolean(true));
#else
    put(v, build, "lapack", boolean(false));
#endif
#if defined(_OPENMP)
    put(v, build, "openmp", boolean(true));
#else
    put(v, build, "openmp", boolean(false));
#endif
#if defined(ARDA_MPI)
    put(v, build, "mpi", boolean(true));
#else
    put(v, build, "mpi", boolean(false));
#endif
#if defined(ARDA_LLVM)
    put(v, build, "llvm", boolean(true));
#else
    put(v, build, "llvm", boolean(false));
#endif
#if defined(ARDA_OPENCL)
    put(v, build, "opencl", boolean(true));
#else
    put(v, build, "opencl", boolean(false));
#endif
    return objval(build);
}

static Val replay_record(VM *v, Val manifest, Val verification, Val config) {
    if (!verification_is_native(verification))
        vmerror_kind(v, "verification", "replay requires a live numerical verification receipt");
    Val mode = field(config, "execution");
    bool eager = named(mode, "eager_matmul");
    if (config.t != V_NIL && !isobj(config, O_MAP))
        vmerror_kind(v, "replay_format", "expected a replay settings map");
    if (mode.t != V_NIL && !eager)
        vmerror_kind(v, "replay_format", "unknown replay execution observation");
    if (isobj(config, O_MAP)) {
        const Table *table = &config.o->as.map.tab;
        for (int i = 0; i < table->cap; i++) {
            const char *key = table->a[i].key;
            if (key && strcmp(key, "execution") && strcmp(key, "backend_options"))
                vmerror_kind(v, "replay_format", "unknown replay setting '%s'", key);
        }
    }
    if (eager && !v->last_matmul_backend)
        vmerror_kind(v, "replay_format", "no packed matmul has been observed in this VM");

    Val inputs = snapshot_manifest(v, manifest);
    Obj *options = snapshot_options(v, field(config, "backend_options"));
    Obj *run = newobj(v, O_MAP), *record = newobj(v, O_MAP);
    put(v, run, "native_threads_configured", integer(v->native_threads));
    put(v, run, "matmul_kernel_configured", objval(string(v, cpu_matmul_name(v))));
    put(v, run, "vector_math_configured", boolean(v->vector_math));
    put(v, run, "interruptible", boolean(v->interrupted != NULL));
    put(v, run, "observation",
        objval(string(v, eager ? "last_packed_matmul" : "explicit_verification")));
    put(v, run, "backend",
        eager ? objval(string(v, v->last_matmul_backend)) : field(verification, "backend"));
    put(v, run, "provider_library", nil());
    int requested = eager ? v->last_matmul_requested_threads : 1;
    int observed = eager ? v->last_matmul_threads : 1;
    put(v, run, "workers_requested", requested ? integer(requested) : nil());
    put(v, run, "workers_observed", observed ? integer(observed) : nil());
    put(v, run, "precision", field(verification, "precision"));
    put(v, run, "ranks", eager ? integer(1) : field(verification, "ranks"));

    put(v, record, "kind", objval(string(v, "arda.replay")));
    put(v, record, "schema", field(verification, "schema"));
    put(v, record, "arda_version", objval(string(v, ARDA_VERSION)));
    put(v, record, "executable_sha256", executable_digest(v));
    put(v, record, "build", build_configuration(v));
    put(v, record, "runtime", objval(run));
    put(v, record, "backend_options_declared", objval(options));
    put(v, record, "input_manifest", inputs);
    put(v, record, "verification", verification);
    return objval(record);
}

static bool same_scalar(Val left, Val right) {
    if (left.t != right.t)
        return false;
    switch (left.t) {
    case V_NIL:
        return true;
    case V_BOOL:
    case V_NUM:
        return left.n == right.n;
    case V_INT:
        return left.i == right.i;
    case V_OBJ:
        return isobj(right, O_STRING) && named(left, right.o->as.str.s);
    default:
        return false;
    }
}

static bool same_scalar_map(Val left, Val right, const char *ignored) {
    if (!isobj(left, O_MAP) || !isobj(right, O_MAP) ||
        left.o->as.map.tab.n != right.o->as.map.tab.n)
        return false;
    Table *a = &left.o->as.map.tab, *b = &right.o->as.map.tab;
    for (int i = 0; i < a->cap; i++) {
        const Entry *entry = a->a + i;
        if (entry->key) {
            Entry *other = tablefind(b, entry->key);
            if (!other ||
                ((!ignored || strcmp(entry->key, ignored)) && !same_scalar(entry->val, other->val)))
                return false;
        }
    }
    return true;
}

static Val compare_known(Val left, Val right) {
    return left.t == V_NIL || right.t == V_NIL ? nil() : boolean(same_scalar(left, right));
}

static bool passed(Val receipt) {
    Val residual = field(receipt, "residual"), tolerance = field(receipt, "tolerance");
    Val bound = field(receipt, "residual_upper_bound"), verified = field(receipt, "verified");
    return verified.t == V_BOOL && verified.n && residual.t == V_NUM && tolerance.t == V_NUM &&
           bound.t == V_NUM && isfinite(residual.n) && isfinite(tolerance.n) && isfinite(bound.n) &&
           residual.n >= 0 && residual.n <= bound.n && bound.n <= tolerance.n;
}

static bool read_f64(const char *text, double *value) {
    uint64_t bits = 0;
    for (int i = 0; i < 16; i++) {
        char c = text[i];
        if (c >= '0' && c <= '9')
            bits = (bits << 4) | (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f')
            bits = (bits << 4) | (unsigned)(c - 'a' + 10);
        else
            return false;
    }
    memcpy(value, &bits, sizeof bits);
    return isfinite(*value);
}

static bool equivalent_results(Val expected, Val actual, double tolerance) {
    Val a = field(expected, "result_f64"), b = field(actual, "result_f64");
    if (!isobj(a, O_STRING) || !isobj(b, O_STRING))
        return false;
    const char *left = a.o->as.str.s, *right = b.o->as.str.s;
    size_t len = strlen(right);
    if (!len || len % 16 || strlen(left) != len)
        return false;
    for (size_t i = 0; i < len; i += 16) {
        double x, y;
        if (!read_f64(left + i, &x) || !read_f64(right + i, &y))
            return false;
        long double scale = fmax(1, fmax(fabs(x), fabs(y)));
        if (fabsl((long double)x - y) / scale > tolerance)
            return false;
    }
    return true;
}

static Val check_replay(VM *v, Val reference, Val paths, Val verification, Val config) {
    Val schema = field(reference, "schema"), version = field(reference, "arda_version");
    if (!named(field(reference, "kind"), "arda.replay") || schema.t != V_INT || (schema.i != 1 && schema.i != 2) ||
        !isobj(version, O_STRING))
        vmerror_kind(v, "replay_format", "unsupported experiment replay record");
    if (!named(version, ARDA_VERSION))
        vmerror_kind(v, "version_mismatch", "replay requires Arda %s", version.o->as.str.s);
    Val expected = field(reference, "verification"), prior_run = field(reference, "runtime");
    if (!same_scalar(schema, field(expected, "schema")))
        vmerror_kind(v, "replay_format", "inconsistent verification schema");
    Val prior_hash = field(reference, "executable_sha256");
    if (!named(field(expected, "kind"), "arda.verification") || !isobj(prior_run, O_MAP) ||
        !isobj(field(reference, "build"), O_MAP) ||
        !isobj(field(reference, "backend_options_declared"), O_MAP) ||
        (prior_hash.t != V_NIL && !sha256_hex(prior_hash)))
        vmerror_kind(v, "replay_format", "invalid experiment replay record");

    Val manifest = field(reference, "input_manifest");
    Val actual = replay_record(v, manifest, verification, config);
    Val inputs = experiment_reproduce(v, manifest, paths);
    Val run = field(actual, "runtime");
    bool same_criterion = true;
    const char *const criteria[] = {"schema",    "criterion", "units",
                                    "tolerance", "source",    "precision"};
    for (size_t i = 0; i < sizeof criteria / sizeof *criteria; i++)
        same_criterion &=
            same_scalar(field(expected, criteria[i]), field(verification, criteria[i]));
    Val digest_match = compare_known(prior_hash, field(actual, "executable_sha256"));
    Val team_match =
        compare_known(field(prior_run, "workers_observed"), field(run, "workers_observed"));
    bool same_build = same_scalar_map(field(reference, "build"), field(actual, "build"), NULL);
    bool same_config = same_scalar_map(prior_run, run, "workers_observed") &&
                       same_scalar_map(field(reference, "backend_options_declared"),
                                       field(actual, "backend_options_declared"), NULL);
    bool verified = same_criterion && passed(expected) && passed(verification);
    if (schema.i == 2) {
        Val problem = field(expected, "problem_sha256");
        verified = verified && sha256_hex(problem) &&
                   same_scalar(problem, field(verification, "problem_sha256")) &&
                   equivalent_results(expected, verification, field(expected, "tolerance").n);
    }
    Obj *report = newobj(v, O_MAP);
    put(v, report, "inputs_checked", field(inputs, "inputs_checked"));
    put(v, report, "same_executable", digest_match);
    put(v, report, "same_build_configuration", boolean(same_build));
    put(v, report, "same_run_configuration", boolean(same_config));
    put(v, report, "same_observed_workers", team_match);
    put(v, report, "same_criterion", boolean(same_criterion));
    put(v, report, "numerically_verified", boolean(verified));
    put(v, report, "record", actual);
    return objval(report);
}

enum { SAVE, LOAD, FINGERPRINT, REPLAY_RECORD, CHECK_REPLAY };
static const char *const names[] = {"save", "load", "fingerprint", "replay_record", "check_replay"};

Obj *experiment_module(VM *v) {
    return named_native_module(v, "experiment", names, sizeof names / sizeof *names,
                               EXPERIMENT_BASE);
}

Val experiment_call(VM *v, int id, int argc, Val *args) {
    vm_require_file_access(v);
    switch (id - EXPERIMENT_BASE) {
    case SAVE:
        if (argc == 2 || argc == 3)
            return save(v, args[0], args[1], argc == 3 ? args[2] : nil());
        break;
    case LOAD:
        if (argc == 1 || argc == 2)
            return load(v, args[0], argc == 2 ? args[1] : nil());
        break;
    case FINGERPRINT:
        if (argc == 2)
            return fingerprint(v, args[0], args[1]);
        break;
    case REPLAY_RECORD:
        if (argc == 2 || argc == 3)
            return replay_record(v, args[0], args[1], argc == 3 ? args[2] : nil());
        break;
    case CHECK_REPLAY:
        if (argc == 3 || argc == 4)
            return check_replay(v, args[0], args[1], args[2], argc == 4 ? args[3] : nil());
        break;
    }
    vmerror_kind(v, "arity", "invalid experiment API arity");
}
