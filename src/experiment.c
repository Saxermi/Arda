#include "experiment.h"
#include "metadata.h"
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

static Val fingerprint(VM *v, Val path, Val budget) {
    if (budget.t != V_INT || budget.i < 0 || (uint64_t)budget.i > UINT64_MAX / 8)
        vmerror_kind(v, "disk_budget", "fingerprint needs a nonnegative explicit byte limit");
    uint64_t size;
    int fd = input_file(v, path, (uint64_t)budget.i, &size);
    Sha256 hash = sha256_begin();
    unsigned char block[8192], digest[SHA256_BYTES];
    bool ok = true;
    for (uint64_t remaining = size; remaining;) {
        size_t length = remaining < sizeof block ? (size_t)remaining : sizeof block;
        if (!read_bytes(fd, block, length)) {
            ok = false;
            break;
        }
        sha256_add(&hash, block, length);
        remaining -= length;
    }
    ok = ok && at_end(fd);
    close(fd);
    if (!ok)
        vmerror_kind(v, "io", "experiment input changed size or became unreadable");
    sha256_finish(&hash, digest);
    char hex[2 * SHA256_BYTES + 1];
    for (int i = 0; i < SHA256_BYTES; i++)
        snprintf(hex + 2 * i, 3, "%02x", (unsigned)digest[i]);
    return objval(string(v, hex));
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

enum { SAVE, LOAD, FINGERPRINT };
static const char *const names[] = {"save", "load", "fingerprint"};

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
    }
    vmerror_kind(v, "arity", "invalid experiment API arity");
}
