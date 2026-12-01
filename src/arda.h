#ifndef ARDA_H
#define ARDA_H
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <setjmp.h>
#include <limits.h>
#include <inttypes.h>
#include <errno.h>
#include <stddef.h>
#include <signal.h>
#include "sparse.h"
_Noreturn void die(const char *fmt, ...);
void *mem(size_t n);
void *resize(void *p, size_t n);
double numeric_strtod(const char *text, char **end);
bool numeric_nearest_strtod(const char *text, char **end, double *value);
int numeric_snprintf(char *dest, size_t size, const char *format, ...);
int numeric_vsnprintf(char *dest, size_t size, const char *format, va_list args);
int numeric_vfprintf(FILE *dest, const char *format, va_list args);
int numeric_fprintf(FILE *dest, const char *format, ...);
char *copystr(const char *s);
char *slice(const char *s, size_t n);
char *readfile(const char *path);
typedef enum {
    T_EOF,
    T_ID,
    T_NUM,
    T_STR,
    T_LP,
    T_RP,
    T_LB,
    T_RB,
    T_LS,
    T_RS,
    T_COMMA,
    T_NL,
    T_INDENT,
    T_DEDENT,
    T_COLON,
    T_DOT,
    T_PLUS,
    T_MINUS,
    T_STAR,
    T_SLASH,
    T_PERCENT,
    T_BANG,
    T_EQ,
    T_EQEQ,
    T_NE,
    T_LT,
    T_LE,
    T_GT,
    T_GE,
    T_AND,
    T_OR,
    T_ESTA,
    T_CARO,
    T_NAN,
    T_QUI,
    T_AI,
    T_TENNA,
    T_PEDO,
    T_TRUE,
    T_FALSE,
    T_NIL,
    T_BREAK,
    T_CONTINUE,
    T_FOR,
    T_IN,
    T_CLASS,
    T_IMPORT,
    T_AS,
    T_TRY,
    T_CATCH,
    T_THROW,
    T_PASS,
    T_ELIF,
    T_LAMBDA,
    T_ARROW,
    T_FSTART,
    T_FFIELD,
    T_FEND,
    T_WITH,
    T_YIELD,
    T_NOT
} TokenType;
typedef struct {
    TokenType t;
    char *lex;
    double num;
    int line, column;
    size_t start, end;
    int64_t integer;
    int isint;
} Token;
typedef struct {
    Token *a;
    int n, cap;
} Tokens;
Tokens tokenize(const char *src, const char *path);
const char *tokname(TokenType t);
void freetokens(Tokens *t);
typedef enum {
    N_NUM,
    N_STR,
    N_BOOL,
    N_NIL,
    N_VAR,
    N_LIST,
    N_MAP,
    N_INDEX,
    N_ATTR,
    N_ASSIGN,
    N_BINARY,
    N_UNARY,
    N_CALL,
    N_BLOCK,
    N_DECLARE,
    N_FUNCTION,
    N_IF,
    N_WHILE,
    N_RETURN,
    N_PRINT,
    N_EXPR,
    N_BREAK,
    N_CONTINUE,
    N_FOR,
    N_CLASS,
    N_IMPORT,
    N_TRY,
    N_THROW,
    N_PASS,
    N_SLICE,
    N_LAMBDA,
    N_LISTCOMP,
    N_TUPLE,
    N_SET,
    N_NAMED_ARG,
    N_FORMAT,
    N_WITH,
    N_YIELD
} NodeType;
typedef struct Node Node;
struct Node {
    NodeType t;
    int line, op;
    double num;
    int64_t integer;
    int isint;
    char *str;
    Node *a, *b, *c;
    Node **items;
    int count, cap;
    char **names, **annotations;
    char *return_annotation;
    Node **defaults;
    int n_names;
};
Node *parse(Tokens *ts, const char *path);
void free_ast(Node *n);
// Bytecode uses fixed-width instructions and per-function constant pools.
typedef enum {
    OP_CONST,
    OP_NIL,
    OP_TRUE,
    OP_FALSE,
    OP_GET,
    OP_DEFINE,
    OP_SET,
    OP_POP,
    OP_DUP,
    OP_SCOPE,
    OP_UNSCOPE,
    OP_LIST,
    OP_MAP,
    OP_INDEX,
    OP_SET_INDEX,
    OP_ATTR,
    OP_SET_ATTR,
    OP_NEG,
    OP_NOT,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_MOD,
    OP_EQ,
    OP_NE,
    OP_LT,
    OP_LE,
    OP_GT,
    OP_GE,
    OP_JUMP,
    OP_JFALSE,
    OP_JTRUE,
    OP_CLOSURE,
    OP_CALL,
    OP_RETURN,
    OP_PRINT,
    OP_ITER,
    OP_NEXT,
    OP_CLASS,
    OP_METHOD,
    OP_IMPORT,
    OP_TRY,
    OP_END_TRY,
    OP_THROW,
    OP_GET_LOCAL,
    OP_SET_LOCAL,
    OP_JPRESENT,
    OP_SLICE,
    OP_COMP_APPEND,
    OP_SET_DROP,
    OP_SET_LOCAL_DROP,
    OP_ADD_INT_CONST,
    OP_SUB_INT_CONST,
    OP_MUL_INT_CONST,
    OP_JFALSE_LT_CONST,
    OP_CLEAR_LOCALS,
    OP_TUPLE,
    OP_SET_LITERAL,
    OP_IN,
    OP_ATTR_CALL,
    OP_CALL_ATTR,
    OP_CALL_NAMED,
    OP_FORMAT,
    OP_YIELD,
    OP_JFALSE_LT
} Op;
typedef struct {
    Op op;
    int arg, line, aux;
} Instr;
typedef struct Proto Proto;
typedef struct MathIR MathIR;
typedef enum { K_NUM, K_STR, K_PROTO, K_INT } KType;
typedef struct {
    KType type;
    double n;
    char *s;
    Proto *p;
    int64_t i;
    uint64_t hash, stamp;
    int hint;
} Constant;
typedef struct {
    int name, first, end, slot; // Slot -1 means a captured binding in a named environment.
} DebugLocal;
/* Child prototypes share the lifetime of their compilation root. */
struct Proto {
    Proto *root;
    unsigned char marked;
    char *name, *path;
    char **params, **annotations;
    char *return_annotation;
    MathIR *mathir;
    struct FunctionAnalysis *analysis;
    int arity, required, slots, heap_params, definition_line;
    int *param_slots; // Nonnegative stack slot, or -1 minus the heap slot.
    bool heap_scope, generator;
    DebugLocal *debug_locals;
    int debug_count;
    Instr *code;
    int count, cap;
    Constant *k;
    int nk, kcap;
};
Proto *compile(Node *root, const char *path);
void freeproto(Proto *p);
void mathir_set_enabled(int enabled);
bool mathir_is_enabled(void);
MathIR *mathir_extract(const Node *function);
int mathir_has_loop(const Proto *p);
bool mathir_calls_builtin(const Proto *p, const char *name);
int mathir_tex(const Proto *p, int level, char *out, size_t size);
int mathir_mathml(const Proto *p, char *out, size_t size);
const char *mathir_assumptions(const Proto *p);
const char *mathir_algorithm(const Proto *p);
#define MATHIR_TEX_LIMIT 8192
typedef struct {
    int line, column;
} FrontLocation;
enum { FRONT_COMPILE, FRONT_TOKENS, FRONT_TOKEN_JSON, FRONT_DEBUG };
int prepare_source(const char *src, const char *path, int mode, Proto **out, char *error,
                   size_t error_size);
int prepare_source_at(const char *src, const char *path, int mode, Proto **out, char *error,
                      size_t error_size, FrontLocation *location);
void json_string(FILE *out, const char *text);
void disassemble(Proto *p, int depth);
// Runtime objects and VM.
typedef struct Obj Obj;
typedef enum { V_NIL, V_NUM, V_BOOL, V_OBJ, V_INT, V_MISSING } VType;
typedef struct {
    VType t;
    union {
        double n;
        Obj *o;
        int64_t i;
    };
} Val;
typedef enum {
    O_STRING,
    O_LIST,
    O_MAP,
    O_ENV,
    O_FUNC,
    O_NATIVE,
    O_CLASS,
    O_INSTANCE,
    O_BOUND,
    O_MODULE,
    O_ITER,
    O_ARRAY,
    O_AD,
    O_SPARSE,
    O_SPARSE_BUILDER,
    O_FACTOR,
    O_RNG,
    O_MOMENTS,
    O_COMPLEX,
    O_LINOP,
    O_BUFFER,
    O_TYPED_TENSOR,
    O_TENSOR_BLOCKS,
    O_LOWRANK,
    O_QUANTITY,
    O_RANGE,
    O_OFFLOAD_PLAN,
    O_QUANTIZED,
    O_COMPUTE_PLAN,
    O_FEM_MESH,
    O_TENSOR_OUTPUT,
    O_TUPLE,
    O_SET,
    O_GENERATOR,
    O_LAZY_NODE,
    O_LAZY_PLAN,
    O_LAZY_RUN,
    O_STRUCTURED_PLAN,
    O_HOST_FOREIGN,
    O_MPI_COMM,
    O_MPI_REQUEST,
    O_IR_PROGRAM,
    O_SYMBOLIC,
    O_DIST_SHARD,
    O_DIST_MATRIX,
    O_DEVICE_BUFFER,
    O_DEVICE_CSR,
    O_DEVICE_EVENT,
    O_LLM
} OType;

typedef struct {
    unsigned char *data;
    void *allocation;
    size_t bytes, allocation_bytes, alignment;
    void (*release)(void *, size_t);
    void (*release_external)(void *);
    void *external_context;
    uint64_t version;
    struct ADOffloadPlan *offload;
    int spill_fd;
    bool readonly, mapped;
} Buffer;

typedef struct {
    size_t limit, heap, mapped, reserved, cached, peak;
    unsigned char *pool;
    bool limited;
} TensorMemory;

typedef enum {
    DT_BOOL,
    DT_U8,
    DT_I32,
    DT_I64,
    DT_F16,
    DT_BF16,
    DT_F32,
    DT_F64,
    DT_C64,
    DT_C128,
    DT_COUNT
} DType;

typedef struct {
    Obj *buffer;
    size_t n, offset;
    ptrdiff_t stride[8];
    int shape[8], rank;
    DType dtype;
    bool readonly;
} TypedTensor;

typedef enum { LOWRANK_CP, LOWRANK_TUCKER, LOWRANK_TT } LowRankKind;
typedef struct {
    Obj *factor[8], *coefficients;
    int shape[8], rank;
    LowRankKind kind;
} LowRankTensor;

typedef struct {
    Obj *buffer;
    int rows, columns;
    size_t blocks_per_row;
    bool q4;
} QuantizedMatrix;

typedef struct {
    double scale, offset;
    int8_t dimension[7];
    bool absolute;
} Unit;

typedef struct {
    Val value;
    Obj *symbol;
    Unit unit;
} Quantity;

static inline int sparse_owns_payload(OType type) {
    return type == O_SPARSE || type == O_SPARSE_BUILDER;
}
typedef struct {
    char *key;
    Val val;
    uint64_t hash;
} Entry;
typedef struct {
    Entry *a;
    int n, cap;
    uint64_t stamp;
} Table;
typedef struct {
    uint64_t state, increment;
} RandomState;
struct Obj {
    OType type;
    unsigned char mark;
    Obj *next;
    size_t bytes;
    union {
        struct {
            char *s;
            size_t len;
            uint64_t hash;
            Obj *intern_next;
        } str;
        struct {
            Val *a;
            int n, cap;
            int *buckets, bucket_cap; /* Only used by sets. */
        } list;
        struct {
            Table tab;
            bool verification_receipt;
        } map;
        struct {
            Table tab;
            Obj *parent;
            Proto *params;
            Val *slots;
        } env;
        struct {
            Proto *p;
            Obj *env;
        } func;
        struct {
            int id;
        } native;
        struct {
            char *name;
            Table methods;
            Obj *parent;
        } cls;
        struct {
            Obj *cls;
            Table fields;
        } inst;
        struct {
            Obj *fn;
            Val self;
        } bound;
        struct {
            char *path;
            Obj *env;
            int state;
        } mod;
        struct {
            Val source;
            size_t index;
            uint64_t range_index;
        } iter;
        struct {
            int64_t start, step;
            uint64_t count;
        } range;
        struct {
            int fd, block;
            size_t elements;
            DType dtype;
            int rank, shape[8];
        } tensor_blocks;
        struct {
            double *data;
            int rank, rows, cols;
            size_t n;
            int shape[8];
            size_t stride[8];
            Obj *buffer;
            size_t offset;
            bool readonly;
        } array;
        Buffer buffer;
        TypedTensor tensor;
        LowRankTensor lowrank;
        QuantizedMatrix quantized;
        Quantity quantity;
        struct Generator *generator;
        struct TensorAD *ad;
        struct ADOffloadPlan *offload_plan;
        struct {
            Obj *packed;
            int kind;
        } factor;
        RandomState rng;
        struct {
            double re, im;
        } cplx;
        struct {
            Obj *first, *second;
            int kind, rows, cols, lower, upper;
            int grid_rank, extent[8];
            unsigned char boundary[3];
            double weights[8];
        } linop;
        struct {
            Obj *nodes, *elements, *hierarchy;
            int dimension, count, tree_count;
        } fem;
        Sparse sparse;
        SparseBuilder sparse_builder;
    } as;
};
typedef struct {
    Proto *p;
    int ip, base;
    Obj *env, *module, *locals, *generator;
    int handler_base;
    Val constructed;
    bool no_grad;
} Frame;
typedef struct {
    int frame, ip, sp, slots;
    Obj *env;
    bool no_grad;
} Handler;
typedef struct Generator {
    Frame frame;
    Val *stack;
    Handler *handlers;
    int nstack, stack_cap, nhandlers, handler_cap;
    int stop_ip;
    Val fallback;
    enum { GENERATOR_READY, GENERATOR_RUNNING, GENERATOR_DONE } state;
} Generator;
enum { ARDA_MAX_STACK = 1000000, ARDA_MAX_FRAMES = 512 };

typedef struct {
    size_t sweeps, max_objects, peak_bytes;
    uint64_t total_ns, max_ns;
} GCProfile;

typedef struct {
    uint64_t calls;
    double seconds;
} MPIProfile;

typedef struct VM {
    Obj *objects, *global, *builtins;
    Obj **intern;
    size_t intern_cap, intern_count;
    Table modules;
    uint64_t next_table_stamp;
    Val *stack;
    int sp, scap, stack_limit, frame_limit;
    uint64_t instruction_limit, instructions_left;
    bool instructions_active, no_file_io;
    size_t vm_byte_limit;
    const volatile sig_atomic_t *interrupted;
    GCProfile *gc_profile;
    MPIProfile *mpi_profile;
    struct Debugger *debugger;
    const char *package_root;
    Frame frames[ARDA_MAX_FRAMES];
    int nf;
    Handler *handlers;
    int nh, hcap;
    Obj **gray;
    size_t ng, gcap, live, bytes, next_gc, cycles;
    int marking, stress;
    unsigned cpu_features;
    int matmul_kernel, native_threads, last_matmul_threads, last_matmul_requested_threads;
    const char *last_matmul_backend;
    bool vector_math;
    size_t sparse_bytes, sparse_limit;
    TensorMemory tensor_memory;
    struct ComputeState *compute_state;
    struct ComputeAffinity *compute_affinity;
    int compute_thread_cap;
    Obj *sensitivity_entry;
    struct ADReadCache *ad_read_cache;
    unsigned char *ad_read_memory;
    uint64_t ad_replay_operations;
    Obj *sparse_checkpoint, *native_buffer_checkpoint;
    FILE *sparse_file;
    int sparse_active;
    Proto **programs;
    int np, pcap;
    struct HostRoot *host_roots;
    struct ArdaMPI *mpi;
    struct ArdaDevices *devices;
    struct IrCache *ir_cache;
    bool mpi_allowed;
    Val host_result;
    bool embedded;
    char host_error_code[128];
    jmp_buf trap;
    char error[1024];
    const char *error_code;
    Val thrown;
    int line;
    const char *path;
    int failed;
} VM;
static inline Val nil(void) {
    return (Val){.t = V_NIL};
}

static inline Val number(double n) {
    return (Val){.t = V_NUM, .n = n};
}

static inline Val integer(int64_t n) {
    return (Val){.t = V_INT, .i = n};
}

static inline Val boolean(int n) {
    return (Val){.t = V_BOOL, .n = !!n};
}

static inline Val objval(Obj *o) {
    return (Val){.t = V_OBJ, .o = o};
}

static inline int isobj(Val v, OType t) {
    return v.t == V_OBJ && v.o->type == t;
}

int truth(VM *v, Val value);
int64_t range_element(const Obj *range, uint64_t index);

Obj *newobj(VM *v, OType t);
bool gc_reserve_gray(VM *v, size_t entries);
void gc_adopt_object(VM *v, Obj *o, OType type, size_t extra);
Obj *newobj_extra(VM *v, OType t, size_t extra);
void account(VM *v, Obj *o, size_t old, size_t now);
void markval(VM *v, Val x);
void markobj(VM *v, Obj *o);
void barrier(VM *v, Obj *owner, Val x);
void gcstep(VM *v, int force);
void gcfull(VM *v);
void destroy_objects(VM *v);
uint64_t hashstr(const char *s);
Entry *tablefind(Table *t, const char *key);
Entry *tablefind_cached(Table *t, Constant *key);
void tableset(VM *v, Obj *owner, Table *t, const char *key, Val x);
void tablefree(Table *t);
Obj *environment(VM *v, Obj *parent);
Obj *string(VM *v, const char *s);
Obj *list(VM *v);
void append(VM *v, Obj *o, Val x);
#define BUILTIN_ITER 29
#define BUILTIN_NEXT 30
#define BUILTIN_SET 31
#define BUILTIN_SIGNATURE 32
#define BUILTIN_CLOSE_ITERATOR 33
Obj *iterator(VM *v, Val source);
bool iterator_next(VM *v, Obj *it, Val *value);
void iterator_close(VM *v, Val cursor);
void set_insert(VM *v, Obj *set, Val item);
_Noreturn void vmerror(VM *v, const char *fmt, ...);
_Noreturn void vmerror_kind(VM *v, const char *code, const char *fmt, ...);
static inline void vm_require_file_access(VM *v) {
    if (v->no_file_io)
        vmerror_kind(v, "host_io", "file access is disabled by the host");
}
void vm_init(VM *v, int stress);
void vm_destroy(VM *v);
int vm_run(VM *v, Proto *p);
void remember_proto(VM *v, Proto *p);
void install_builtins(VM *v);
Val native_call(VM *v, int id, int argc, Val *a);
const char *native_builtin_name(int id);
char *value_string(Val v);
void printval(Val v);
double asnum(VM *v, Val x);
/* Numeric values only. Return 2 for unordered comparisons. */
int compare_numeric(Val a, Val b);
const char *asstr(VM *v, Val x);
int indexnum(VM *v, Val x, int n);
int utf8width(const char *s);
int utf8len(const char *s);
int utf8valid(const char *s);
const char *utf8at(const char *s, int i);
Obj *native_module(VM *v, const char *name);
#define SCI_BASE 100
Obj *scientific_module(VM *v);
Val scientific_call(VM *v, int id, int argc, Val *a);
const char *scientific_name(int id);
Val array_binary(VM *v, Op op, Val a, Val b);
Val array_index(VM *v, Val a, Val b);
void array_set_index(VM *v, Val a, Val b, Val x);
void array_print(Obj *o);
Obj *array_new(VM *v, int rank, int rows, int cols);
Obj *dense_matmul(VM *v, Obj *a, Obj *b);
void dense_matmul_into(VM *v, int m, int k, int n, const double *x, const double *y, double *z);
#define ARDA_MAX_ELEMENTS 16000000u
Obj *buffer_new(VM *v, size_t bytes);
void buffer_init_owned(VM *v, Obj *buffer, void *data, size_t bytes);
void buffer_init_borrowed(VM *v, Obj *buffer, const void *data, size_t bytes,
                          void (*release)(void *), void *context);
void tensor_bump_version(VM *v, Obj *buffer);
size_t tensor_memory_available(VM *v);
size_t tensor_pool_trim(VM *v);
void tensor_heap_prepare(VM *v, size_t admitted_bytes);
unsigned char *tensor_workspace_acquire(VM *v, size_t bytes);
void tensor_workspace_release(VM *v, unsigned char *memory);
size_t tensor_memory_unlimited(void);
void tensor_buffer_release(VM *v, Buffer *buffer);
void tensor_buffer_discard(VM *v, Obj *buffer);
Val tensor_block_next(VM *v, Obj *blocks, size_t *cursor);
void tensor_blocks_close(Obj *blocks);
void tensor_output_abort(Obj *output);
void tensor_require_writable(VM *v, Obj *x);
Obj *tensor_new(VM *v, int rank, const int *shape);
Obj *tensor_copy(VM *v, Obj *x);
size_t tensor_offset(Obj *x, size_t i);
int tensor_contiguous(Obj *x);
Val tensor_binary(VM *v, Op op, Val a, Val b);
Val tensor_index(VM *v, Obj *x, int i);
void tensor_print(Obj *x);
Val tensor_tolist(VM *v, Obj *x);
Obj *tensor_from_list(VM *v, Val a);
Val tensor_call(VM *v, int id, int argc, Val *a);
Val calculus_call(VM *v, int id, int argc, Val *a);
Val ad_call(VM *v, int id, int argc, Val *a);
Val ad_binary(VM *v, Op op, Val a, Val b);
Obj *ad_module(VM *v);
Obj *calculus_module(VM *v);
bool native_module_exists(const char *name);
const char *embedded_module_source(const char *name);
void install_tensor(VM *v, Obj *module);
#define TENSOR_BASE 200
#define CALC_BASE 300
#define AD_BASE 400
#define HIGH_BASE 500
#define SPARSE_BASE 600
#define LINALG_BASE 700
#define RANDOM_BASE 800
#define STATS_BASE 900
#define COMPLEX_BASE 1000
#define LINOP_BASE 1100
#define MATHDOC_BASE 1200
#define SPECIAL_BASE 1300
#define TYPED_TENSOR_BASE 1400
#define COMPUTE_BASE 1500
#define LOWRANK_BASE 1600
#define UNITS_BASE 1700
#define OPTIMIZER_BASE 1800
#define UNCERTAINTY_BASE 1900
#define QUANT_BASE 2000
#define SOLVER_BASE 2100
#define FEM_BASE 2300
#define CHECKPOINT_BASE 2400
#define PLOT_BASE 2500
Val plot_call(VM *v, int id, int argc, Val *args);
Obj *plot_module(VM *v);
Obj *fem_module(VM *v);
Val fem_call(VM *v, int id, int argc, Val *args);
const char *fem_name(int id);
#define PDE_BASE 2200
Obj *pde_module(VM *v);
Val pde_call(VM *v, int id, int argc, Val *args);
const char *pde_name(int id);
Obj *solver_module(VM *v);
Val solver_call(VM *v, int id, int argc, Val *args);
void discard_unpublished_buffers(VM *v, Obj *checkpoint);
void native_buffer_unwind(VM *v);
#define UNCERTAINTY_APPLY_ID UNCERTAINTY_BASE
#define MATHDOC_SENSITIVITY_ID (MATHDOC_BASE + 6)
Obj *optimizer_module(VM *v);
Val optimizer_call(VM *v, int id, int argc, Val *args);
Obj *units_module(VM *v);
Val units_call(VM *v, int id, int argc, Val *args);
Val units_binary(VM *v, Op op, Val a, Val b);
Obj *lowrank_module(VM *v);
Val lowrank_call(VM *v, int id, int argc, Val *args);
Obj *compute_module(VM *v);
Val compute_call(VM *v, int id, int argc, Val *args);
Obj *typed_tensor_module(VM *v);
Val typed_tensor_call(VM *v, int id, int argc, Val *a);
Val typed_tensor_binary(VM *v, Op op, Val a, Val b);
int64_t checked_arith(VM *v, Op op, int64_t x, int64_t y);
Val linalg_call(VM *v, int id, int argc, Val *a);
#ifdef ARDA_LAPACK
Val linalg_projected_eigen(VM *v, Obj *matrix);
void linalg_reduced_svd(VM *v, Obj *input, Obj **u, Obj **s, Obj **vt);
#endif
const char *linalg_name(int id);
Obj *linalg_module(VM *v);
Obj *named_native_module(VM *v, const char *name, const char *const *names, size_t count, int base);
Obj *random_module(VM *v);
Val random_call(VM *v, int id, int argc, Val *a);
void random_seed(RandomState *rng, int64_t seed, uint64_t stream);
long double random_normal_unit(RandomState *rng);
Obj *stats_module(VM *v);
Val stats_call(VM *v, int id, int argc, Val *a);
Obj *complex_module(VM *v);
Val complex_call(VM *v, int id, int argc, Val *a);
Val complex_value(VM *v, double re, double im);
Val complex_binary(VM *v, Op op, Val a, Val b);
Obj *linop_module(VM *v);
Val linop_call(VM *v, int id, int argc, Val *a);
Obj *mathdoc_module(VM *v);
Val mathdoc_call(VM *v, int id, int argc, Val *a);
Obj *quant_module(VM *v);
Val quant_call(VM *v, int id, int argc, Val *args);
Obj *uncertainty_module(VM *v);
Val uncertainty_call(VM *v, int id, int argc, Val *args);
Val special_call(VM *v, int id, int argc, Val *a);
Obj *special_module(VM *v);
int vm_uses_builtin(VM *v, Obj *env, const char *name);
bool vm_resolves_function(Obj *function);
Val mathdoc_attribute(VM *v, Val target, const char *name);
int mathir_derivative_tex(VM *v, Obj *function, const char *parameter, char *out, size_t size);
Obj *dense_lu_solve(VM *v, Obj *a, Obj *b);
Obj *dense_lu_try_solve(VM *v, Obj *a, Obj *b);
double dense_condition_inf(VM *v, Obj *a);
Val sparse_call(VM *v, int id, int argc, Val *a);
const char *sparse_name(int id);
Obj *sparse_module(VM *v);
void sparse_abort(VM *v);
void sparse_release_payload(Obj *o);
Val high_call(VM *v, int id, int argc, Val *a);
Obj *high_module(VM *v);
#endif
