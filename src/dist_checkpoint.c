#include "dist_checkpoint.h"

#ifdef ARDA_MPI
#include "record_io.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    GENERATION = 16,
    TOKEN_LENGTH = 6,
    RANK_COUNT_OFFSET = 8 + GENERATION,
    NDIM_OFFSET = RANK_COUNT_OFFSET + 8,
    SHAPE_OFFSET = NDIM_OFFSET + 8,
    MANIFEST_BODY = SHAPE_OFFSET + 8 * 8,
    MANIFEST_SIZE = MANIFEST_BODY + SHA256_BYTES,
    SHARD_HEADER = MANIFEST_BODY + 8,
    SHARD_OVERHEAD = SHARD_HEADER + SHA256_BYTES
};
static const char generation_suffix[] = ".shards.XXXXXX";
static const unsigned char magic[8] = "ARDADST1";

enum { IO_OK, IO_FORMAT, IO_DISK, IO_MEMORY, IO_ERROR, IO_DURABILITY };

static int io_status(VM *v, MpiView comm, int local) {
    int global;
    mpi_checked(v, MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, comm.comm),
                "MPI checkpoint status");
    return global;
}

static void checked(VM *v, int status) {
    switch (status) {
    case IO_FORMAT:
        vmerror_kind(v, "checkpoint_format", "checkpoint layout or SHA-256 checksum is invalid");
    case IO_DISK:
        vmerror_kind(v, "disk_budget", "a checkpoint shard exceeds the per-rank byte limit");
    case IO_MEMORY:
        vmerror_kind(v, "memory_budget", "a checkpoint shard exceeds the local tensor budget");
    case IO_ERROR:
        vmerror_kind(v, "io", "distributed checkpoint I/O failed on at least one rank");
    case IO_DURABILITY:
        vmerror_kind(v, "io", "checkpoint was published but parent directory sync failed");
    }
}

static const char *agree_path(VM *v, MpiView comm, int method, Val path, Val limit, bool valid) {
    const char *name = isobj(path, O_STRING) ? path.o->as.str.s : "";
    size_t length = strlen(name);
    valid = valid && length && length < PATH_MAX - sizeof generation_suffix &&
            path.o->as.str.len == length && name[length - 1] != '/' &&
            (limit.t == V_NIL || (limit.t == V_INT && limit.i >= 0));
    Sha256 hash = sha256_begin();
    unsigned char digest[SHA256_BYTES];
    int64_t signature[4];
    sha256_add(&hash, name, length);
    sha256_finish(&hash, digest);
    for (int i = 0; i < 4; i++) {
        uint64_t word = record_u64(digest + 8 * i);
        memcpy(signature + i, &word, sizeof word);
    }
    mpi_agree(v, comm, method, signature[0], signature[1], signature[2], signature[3],
              valid ? MPI_ARDA_VALID : MPI_ARDA_ARGUMENT);
    return name;
}

static bool read_full(int fd, void *data, size_t size) {
    unsigned char *p = data;
    while (size) {
        ssize_t count = read(fd, p, size);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            return false;
        p += count;
        size -= (size_t)count;
    }
    return true;
}

static bool regular_size(int fd, uint64_t bytes) {
    struct stat st;
    return fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
           (uint64_t)st.st_size == bytes;
}

static void digest_of(const unsigned char *data, size_t size, unsigned char *digest) {
    Sha256 hash = sha256_begin();
    sha256_add(&hash, data, size);
    sha256_finish(&hash, digest);
}

static void generation_path(char *out, const char *path, const unsigned char *generation) {
    snprintf(out, PATH_MAX, "%s.shards.%.*s", path, TOKEN_LENGTH, (const char *)generation);
}

static void shard_name(char name[32], int rank) {
    snprintf(name, 32, "rank-%d.bin", rank);
}

static bool publish_manifest(int fd, const void *manifest) {
    return tensor_file_write(fd, manifest, MANIFEST_SIZE);
}

static bool sync_parent(char *directory, const char *path) {
    strcpy(directory, path);
    char *last = strrchr(directory, '/');
    if (!last)
        strcpy(directory, ".");
    else if (last == directory)
        directory[1] = '\0';
    else
        *last = '\0';
    int fd = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
        return false;
    bool ok = fsync(fd) == 0;
    return close(fd) == 0 && ok;
}

static bool write_shard(int fd, const unsigned char *header, const double *x, size_t count) {
    RecordOutput out = {.fd = fd, .hash = sha256_begin(), .checksummed = true, .limit = SIZE_MAX};
    if (!record_emit(&out, header, SHARD_HEADER))
        return false;
    unsigned char block[4096], digest[SHA256_BYTES];
    for (size_t start = 0; start < count;) {
        size_t n = count - start;
        if (n > sizeof block / 8)
            n = sizeof block / 8;
        for (size_t i = 0; i < n; i++) {
            uint64_t bits;
            memcpy(&bits, x + start + i, 8);
            record_put_u64(block + i * 8, bits);
        }
        if (!record_emit(&out, block, n * 8))
            return false;
        start += n;
    }
    sha256_finish(&out.hash, digest);
    out.checksummed = false;
    return record_emit(&out, digest, sizeof digest) && record_flush(&out) && fsync(fd) == 0;
}

static bool read_shard(int fd, const unsigned char *header, double *x, size_t count) {
    unsigned char block[4096], digest[SHA256_BYTES], expected[SHA256_BYTES];
    if (!regular_size(fd, SHARD_OVERHEAD + count * 8) || !read_full(fd, block, SHARD_HEADER) ||
        memcmp(block, header, SHARD_HEADER))
        return false;
    Sha256 hash = sha256_begin();
    sha256_add(&hash, block, SHARD_HEADER);
    for (size_t start = 0; start < count;) {
        size_t n = count - start;
        if (n > sizeof block / 8)
            n = sizeof block / 8;
        if (!read_full(fd, block, n * 8))
            return false;
        sha256_add(&hash, block, n * 8);
        for (size_t i = 0; i < n; i++) {
            uint64_t bits = record_u64(block + i * 8);
            memcpy(x + start + i, &bits, 8);
        }
        start += n;
    }
    sha256_finish(&hash, digest);
    return read_full(fd, expected, sizeof expected) && !memcmp(digest, expected, sizeof digest);
}

static void make_header(unsigned char *header, const unsigned char *manifest, int rank) {
    memcpy(header, manifest, MANIFEST_BODY);
    record_put_u64(header + MANIFEST_BODY, (uint64_t)rank);
}

uint64_t dist_checkpoint(VM *v, MpiView comm, int method, Val path, Val budget, Partition rows,
                         const TypedTensor *tensor) {
    _Static_assert(sizeof(double) == 8, "distributed checkpoint requires binary64 storage");
    const char *name =
        agree_path(v, comm, method, path, budget, tensor && typed_materializable(tensor));
    mpi_agree(v, comm, method, rows.total, tensor->rank, 0, 0, MPI_ARDA_VALID);
    for (int i = 1; i < tensor->rank; i++)
        mpi_agree(v, comm, method, i, tensor->shape[i], 0, 0, MPI_ARDA_VALID);
    uint64_t bytes = SHARD_OVERHEAD + (uint64_t)tensor->n * 8;
    checked(v,
            io_status(v, comm, budget.t == V_INT && bytes > (uint64_t)budget.i ? IO_DISK : IO_OK));

    unsigned char manifest[MANIFEST_SIZE] = {0};
    unsigned char *generation = manifest + sizeof magic;
    char directory[PATH_MAX], local[32];
    int status = IO_OK;
    if (comm.rank == 0) {
        snprintf(directory, sizeof directory, "%s%s", name, generation_suffix);
        if (!mkdtemp(directory))
            status = IO_ERROR;
        else
            memcpy(generation, directory + strlen(directory) - TOKEN_LENGTH, TOKEN_LENGTH);
    }
    checked(v, io_status(v, comm, status));
    mpi_checked(v, MPI_Bcast(generation, GENERATION, MPI_BYTE, 0, comm.comm),
                "MPI checkpoint generation");

    memcpy(manifest, magic, sizeof magic);
    record_put_u64(manifest + RANK_COUNT_OFFSET, (uint64_t)comm.size);
    record_put_u64(manifest + NDIM_OFFSET, (uint64_t)tensor->rank);
    record_put_u64(manifest + SHAPE_OFFSET, (uint64_t)rows.total);
    for (int i = 1; i < tensor->rank; i++)
        record_put_u64(manifest + SHAPE_OFFSET + 8 * i, (uint64_t)tensor->shape[i]);
    digest_of(manifest, MANIFEST_BODY, manifest + MANIFEST_BODY);

    generation_path(directory, name, generation);
    shard_name(local, comm.rank);
    int dir = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    int fd = dir < 0 ? -1 : openat(dir, local, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    bool created = fd >= 0;
    if (created) {
        unsigned char header[SHARD_HEADER];
        make_header(header, manifest, comm.rank);
        const double *data = (const double *)typed_element(tensor, (ptrdiff_t)tensor->offset);
        if (!write_shard(fd, header, data, tensor->n))
            status = IO_ERROR;
        if (close(fd))
            status = IO_ERROR;
    } else
        status = IO_ERROR;
    status = io_status(v, comm, status);
    if (comm.rank == 0 && !status) {
        if (fsync(dir) || tensor_publish_file(name, publish_manifest, manifest))
            status = IO_ERROR;
        else if (!sync_parent(directory, name))
            status = IO_DURABILITY;
    }
    status = io_status(v, comm, status);
    if (status == IO_ERROR && created)
        unlinkat(dir, local, 0);
    if (dir >= 0)
        close(dir);
    if (status == IO_ERROR) {
        // Close and unlink all shards before the leader removes the directory.
        mpi_checked(v, MPI_Barrier(comm.comm), "MPI checkpoint cleanup");
        if (comm.rank == 0)
            rmdir(directory);
    }
    checked(v, status);
    return bytes;
}

static int read_manifest(const char *name, unsigned char *manifest) {
    int fd = open(name, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0)
        return IO_ERROR;
    bool ok = regular_size(fd, MANIFEST_SIZE) && read_full(fd, manifest, MANIFEST_SIZE);
    close(fd);
    unsigned char digest[SHA256_BYTES];
    if (!ok || memcmp(manifest, magic, sizeof magic))
        return IO_FORMAT;
    digest_of(manifest, MANIFEST_BODY, digest);
    if (memcmp(manifest + MANIFEST_BODY, digest, sizeof digest))
        return IO_FORMAT;
    for (int i = 0; i < GENERATION; i++) {
        unsigned char c = manifest[sizeof magic + i];
        bool literal = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (i < TOKEN_LENGTH ? !literal : c != 0)
            return IO_FORMAT;
    }
    return IO_OK;
}

Obj *dist_restart(VM *v, MpiView comm, int method, Val path, Val budget, Partition *rows) {
    const char *name = agree_path(v, comm, method, path, budget, true);
    unsigned char manifest[MANIFEST_SIZE];
    checked(v, io_status(v, comm, comm.rank == 0 ? read_manifest(name, manifest) : IO_OK));
    mpi_checked(v, MPI_Bcast(manifest, MANIFEST_SIZE, MPI_BYTE, 0, comm.comm),
                "MPI checkpoint manifest");

    uint64_t rank = record_u64(manifest + NDIM_OFFSET);
    uint64_t total = record_u64(manifest + SHAPE_OFFSET);
    if (!rank || rank > 8 || total > INT64_MAX ||
        record_u64(manifest + RANK_COUNT_OFFSET) != (unsigned)comm.size)
        checked(v, IO_FORMAT);
    *rows = dist_partition((int64_t)total, comm.rank, comm.size);
    int shape[8] = {0};
    TypedTensor layout;
    int status = IO_OK;
    for (int i = 0; i < (int)rank; i++) {
        uint64_t axis = i ? record_u64(manifest + SHAPE_OFFSET + 8 * i) : (uint64_t)rows->length;
        if (axis > INT_MAX) {
            status = IO_FORMAT;
            break;
        }
        shape[i] = (int)axis;
    }
    if (!status && (!typed_layout_checked(DT_F64, (int)rank, shape, &layout) ||
                    !typed_materializable(&layout)))
        status = IO_FORMAT;
    size_t count = status ? 0 : layout.n;
    if (!status && budget.t == V_INT && SHARD_OVERHEAD + count * 8 > (uint64_t)budget.i)
        status = IO_DISK;
    if (!status && count * 8 > tensor_memory_available(v))
        status = IO_MEMORY;
    checked(v, io_status(v, comm, status));
    Obj *tensor = typed_new(v, DT_F64, (int)rank, shape);
    double *data = (double *)typed_element(&tensor->as.tensor, 0);
    char directory[PATH_MAX], local[32];
    generation_path(directory, name, manifest + sizeof magic);
    shard_name(local, comm.rank);
    int dir = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    int fd = dir < 0 ? -1 : openat(dir, local, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    if (fd >= 0) {
        unsigned char header[SHARD_HEADER];
        make_header(header, manifest, comm.rank);
        if (!read_shard(fd, header, data, count))
            status = IO_FORMAT;
        close(fd);
    } else
        status = IO_ERROR;
    if (dir >= 0)
        close(dir);
    status = io_status(v, comm, status);
    if (status)
        tensor_buffer_discard(v, tensor->as.tensor.buffer);
    checked(v, status);
    return tensor;
}
#endif
