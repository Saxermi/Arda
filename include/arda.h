#ifndef ARDA_HOST_H
#define ARDA_HOST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ARDA_ABI_VERSION 1u
#define ARDA_VERSION "0.27.4"
#define ARDA_DESCRIPTOR_VERSION 1u
#define ARDA_MAX_RANK 8

typedef struct ArdaVM ArdaVM;
typedef struct ArdaValue ArdaValue;
typedef struct ArdaPin ArdaPin;

enum {
    ARDA_OK,
    ARDA_ARGUMENT,
    ARDA_ABI,
    ARDA_NOMEM,
    ARDA_BUSY,
    ARDA_NOT_FOUND,
    ARDA_TYPE,
    ARDA_RUNTIME,
    ARDA_COMPILE,
    ARDA_UNAVAILABLE,
    ARDA_LIMIT
};
enum { ARDA_VM_FILE_IO = 1u, ARDA_VM_GC_STRESS = 2u };
enum { ARDA_NIL, ARDA_BOOL, ARDA_INT, ARDA_REAL, ARDA_STRING, ARDA_TENSOR, ARDA_CSR, ARDA_OTHER };
enum {
    ARDA_DTYPE_BOOL = 1,
    ARDA_DTYPE_U8,
    ARDA_DTYPE_I32,
    ARDA_DTYPE_I64,
    ARDA_DTYPE_F16,
    ARDA_DTYPE_BF16,
    ARDA_DTYPE_F32,
    ARDA_DTYPE_F64,
    ARDA_DTYPE_C64,
    ARDA_DTYPE_C128
};

typedef struct {
    int status, line;
    char code[128], message[1024];
} ArdaError;

/* Contiguous native-endian view. The returned data are read-only to the host. */
typedef struct {
    const void *data;
    size_t bytes;
    uint32_t dtype, rank;
    int32_t shape[ARDA_MAX_RANK];
} ArdaTensor;

/* Canonical immutable CSR. All pointers and array lengths are caller promises. */
typedef struct {
    size_t nnz;
    uint32_t rows, cols;
    const size_t *offsets;
    const uint32_t *columns;
    const double *values;
} ArdaCSR;

typedef void (*ArdaRelease)(void *context);
typedef void (*ArdaForeign)(void);
enum { ARDA_FFI_VOID, ARDA_FFI_I64, ARDA_FFI_F64 };

typedef struct ArdaDescriptor {
    uint32_t version;
    const char *provider, *provider_version, *algorithm, *assumptions, *complexity, *reference;
} ArdaDescriptor;

uint32_t arda_abi_version(void);
const char *arda_version(void);
int arda_vm_new(uint32_t abi, uint32_t flags, ArdaVM **out);
int arda_vm_free(ArdaVM *vm);
const ArdaError *arda_last_error(const ArdaVM *vm);
int arda_collect(ArdaVM *vm);
/* Zero selects the default for each limit. */
int arda_vm_limits(ArdaVM *vm, uint64_t instructions, size_t managed_bytes);

/* Static frontend services. Sources and paths are NUL-terminated UTF-8.
 * Tokens are borrowed only for the duration of the callback. Lines and
 * columns are one-based UTF-8 byte coordinates. Start/end are byte offsets. */
typedef struct {
    int line, column;
    char message[1024];
} ArdaFrontendDiagnostic;

typedef void (*ArdaTokenVisitor)(void *context, const char *kind, const char *text, int line,
                                 int column, size_t start, size_t end);

/* The visitor receives a borrowed, NUL-terminated JSON document. */
typedef void (*ArdaSourceDocVisitor)(void *context, const char *json);
int arda_source_doc(const char *source, const char *path, ArdaSourceDocVisitor visit, void *context,
                    ArdaFrontendDiagnostic *diagnostic);

int arda_source_check(const char *source, const char *path, ArdaFrontendDiagnostic *diagnostic);
int arda_source_tokens(const char *source, const char *path, ArdaTokenVisitor visit, void *context,
                       ArdaFrontendDiagnostic *diagnostic);

/* Values are rooted until their last release. A VM must outlive its handles. */
int arda_retain(ArdaValue *value);
void arda_release(ArdaValue *value);
int arda_eval(ArdaVM *vm, const char *source, const char *path);
int arda_get(ArdaVM *vm, const char *name, ArdaValue **out);
int arda_set(ArdaVM *vm, const char *name, const ArdaValue *value);
int arda_call(ArdaVM *vm, const ArdaValue *function, size_t argc, const ArdaValue *const *args,
              ArdaValue **out);
int arda_value_type(const ArdaValue *value);
int arda_make_nil(ArdaVM *vm, ArdaValue **out);
int arda_make_bool(ArdaVM *vm, int value, ArdaValue **out);
int arda_make_int(ArdaVM *vm, int64_t value, ArdaValue **out);
int arda_make_real(ArdaVM *vm, double value, ArdaValue **out);
int arda_make_string(ArdaVM *vm, const char *value, ArdaValue **out);
int arda_read_bool(const ArdaValue *value, int *out);
int arda_read_int(const ArdaValue *value, int64_t *out);
int arda_read_real(const ArdaValue *value, double *out);
int arda_read_string(const ArdaValue *value, const char **out);

/* A successful borrow acquires one release callback. Keep the memory stable
 * and immutable until called. Callbacks may not enter the owning VM. */
int arda_tensor_copy(ArdaVM *vm, const ArdaTensor *tensor, ArdaValue **out);
int arda_tensor_borrow(ArdaVM *vm, const ArdaTensor *tensor, ArdaRelease release, void *context,
                       ArdaValue **out);
int arda_tensor_pin(ArdaValue *value, ArdaTensor *out, ArdaPin **pin);
int arda_tensor_clone(const ArdaValue *value, ArdaValue **out);
int arda_csr_copy(ArdaVM *vm, const ArdaCSR *csr, ArdaValue **out);
int arda_csr_pin(ArdaValue *value, ArdaCSR *out, ArdaPin **pin);
void arda_unpin(ArdaPin *pin);

/* Only the host can register a pre-resolved, fixed-signature C function. */
int arda_bind_foreign(ArdaVM *vm, const char *name, ArdaForeign target, uint32_t result,
                      size_t argc, const uint32_t *parameters);

/* Copies bounded UTF-8 text. Optional fields are NULL. */
int arda_describe_foreign(ArdaVM *vm, const ArdaValue *function, const ArdaDescriptor *descriptor);

#ifdef __cplusplus
}
#endif
#endif
