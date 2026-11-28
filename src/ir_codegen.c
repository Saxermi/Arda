#include "ir_codegen.h"
#include "record_io.h"

enum { CACHE_DEFAULT = 1024 * 1024, CACHE_MAX = 64 * 1024 * 1024 };

#ifdef ARDA_LLVM
#include <llvm-c/Analysis.h>
#include <llvm-c/Core.h>
#include <llvm-c/LLJIT.h>
#include <llvm-c/Object.h>
#include <llvm-c/OrcEE.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/Transforms/PassBuilder.h>
#include <pthread.h>
#include <unistd.h>

enum { CACHE_SLOTS = 16 };
typedef struct {
    IrKernel kernel;
    LLVMOrcResourceTrackerRef tracker;
    IrKernelEntry entry;
    size_t charge;
    uint64_t stamp;
} Slot;

struct IrCache {
    LLVMOrcLLJITRef jit;
    size_t bytes, limit;
    uint64_t clock, hits, misses, compilations, evictions;
    bool rejected;
    IrKernel rejected_kernel;
    Slot slots[CACHE_SLOTS];
};

static pthread_once_t initialize_once = PTHREAD_ONCE_INIT;
static bool native_ready;

static void initialize(void) {
    native_ready = !LLVMInitializeNativeTarget() && !LLVMInitializeNativeAsmPrinter();
}

bool ir_codegen_available(void) {
    return !pthread_once(&initialize_once, initialize) && native_ready;
}

static void ignore_error(void *context, LLVMErrorRef error) {
    (void)context;
    LLVMConsumeError(error);
}

static LLVMOrcObjectLayerRef object_layer(void *context, LLVMOrcExecutionSessionRef session,
                                          const char *triple) {
    (void)context;
    (void)triple;
    return LLVMOrcCreateRTDyldObjectLinkingLayerWithSectionMemoryManager(session);
}

/* The normalized kernel contains only live values in topological order. */
static void build_function(LLVMContextRef context, LLVMModuleRef module, const IrKernel *kernel,
                           const char *symbol) {
    LLVMTypeRef real = LLVMDoubleTypeInContext(context);
    LLVMTypeRef size = LLVMIntTypeInContext(context, sizeof(size_t) * CHAR_BIT);
    LLVMTypeRef ptr = LLVMPointerTypeInContext(context, 0);
    LLVMTypeRef params[] = {size, ptr, ptr};
    LLVMTypeRef type = LLVMFunctionType(LLVMVoidTypeInContext(context), params, 3, 0);
    LLVMValueRef fn = LLVMAddFunction(module, symbol, type);
    LLVMValueRef n = LLVMGetParam(fn, 0), inputs = LLVMGetParam(fn, 1), dst = LLVMGetParam(fn, 2);
    unsigned noalias = LLVMGetEnumAttributeKindForName("noalias", 7);
    LLVMAddAttributeAtIndex(fn, 3, LLVMCreateEnumAttribute(context, noalias, 0));
    LLVMBasicBlockRef start = LLVMAppendBasicBlockInContext(context, fn, "entry");
    LLVMBasicBlockRef loop = LLVMAppendBasicBlockInContext(context, fn, "loop");
    LLVMBasicBlockRef end = LLVMAppendBasicBlockInContext(context, fn, "exit");
    LLVMBuilderRef b = LLVMCreateBuilderInContext(context);
    LLVMPositionBuilderAtEnd(b, start);
    LLVMValueRef input[IR_MAX_ARGS] = {0};
    for (int i = 0; i < kernel->count; i++) {
        IrKernelOp op = kernel->ops[i];
        if (op.op == IR_ARG && !input[op.a]) {
            LLVMValueRef key = LLVMConstInt(size, (unsigned)op.a, 0);
            LLVMValueRef address = LLVMBuildInBoundsGEP2(b, ptr, inputs, &key, 1, "");
            input[op.a] = LLVMBuildLoad2(b, ptr, address, "");
        }
    }
    LLVMValueRef zero = LLVMConstInt(size, 0, 0);
    LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, n, zero, ""), end, loop);
    LLVMPositionBuilderAtEnd(b, loop);
    LLVMValueRef index = LLVMBuildPhi(b, size, "i"), values[IR_MAX_VALUES] = {0};
    for (int i = 0; i < kernel->count; i++) {
        IrKernelOp op = kernel->ops[i];
        switch (op.op) {
        case IR_ARG: {
            LLVMValueRef address = LLVMBuildInBoundsGEP2(b, real, input[op.a], &index, 1, "");
            values[i] = LLVMBuildLoad2(b, real, address, "");
            break;
        }
        case IR_LITERAL:
            values[i] = LLVMConstReal(real, op.literal);
            break;
        case IR_NEG:
            values[i] = op.tensor_negation
                            ? LLVMBuildFMul(b, values[op.a], LLVMConstReal(real, -1.0), "")
                            : LLVMBuildFNeg(b, values[op.a], "");
            break;
        case IR_ADD:
            values[i] = LLVMBuildFAdd(b, values[op.a], values[op.b], "");
            break;
        case IR_SUB:
            values[i] = LLVMBuildFSub(b, values[op.a], values[op.b], "");
            break;
        case IR_MUL:
            values[i] = LLVMBuildFMul(b, values[op.a], values[op.b], "");
            break;
        case IR_DIV:
            values[i] = LLVMBuildFDiv(b, values[op.a], values[op.b], "");
            break;
        default:
            abort(); /* Rejected by the verifier before projection. */
        }
    }
    LLVMValueRef address = LLVMBuildInBoundsGEP2(b, real, dst, &index, 1, "");
    LLVMBuildStore(b, values[kernel->count - 1], address);
    LLVMValueRef next = LLVMBuildAdd(b, index, LLVMConstInt(size, 1, 0), "");
    LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, next, n, ""), end, loop);
    LLVMValueRef indices[] = {zero, next};
    LLVMBasicBlockRef predecessors[] = {start, loop};
    LLVMAddIncoming(index, indices, predecessors, 2);
    LLVMPositionBuilderAtEnd(b, end);
    LLVMBuildRetVoid(b);
    LLVMDisposeBuilder(b);
}

static LLVMMemoryBufferRef emit_object(const IrKernel *kernel, const char *symbol, bool host) {
    if (!ir_codegen_available())
        return NULL;
    char *triple = LLVMGetDefaultTargetTriple();
    char *cpu = host ? LLVMGetHostCPUName() : NULL;
    char *features = host ? LLVMGetHostCPUFeatures() : NULL;
    char *error = NULL;
    LLVMTargetRef target;
    LLVMTargetMachineRef machine = NULL;
    LLVMMemoryBufferRef object = NULL;
    if (!LLVMGetTargetFromTriple(triple, &target, &error))
        machine =
            LLVMCreateTargetMachine(target, triple, cpu ? cpu : "generic", features ? features : "",
                                    LLVMCodeGenLevelDefault, LLVMRelocPIC, LLVMCodeModelSmall);
    if (machine) {
        LLVMContextRef context = LLVMContextCreate();
        LLVMModuleRef module = LLVMModuleCreateWithNameInContext("arda_numeric_ir", context);
        LLVMTargetDataRef layout = LLVMCreateTargetDataLayout(machine);
        char *description = LLVMCopyStringRepOfTargetData(layout);
        LLVMSetTarget(module, triple);
        LLVMSetDataLayout(module, description);
        LLVMDisposeMessage(description);
        LLVMDisposeTargetData(layout);
        build_function(context, module, kernel, symbol);
        if (!LLVMVerifyModule(module, LLVMReturnStatusAction, NULL)) {
            LLVMPassBuilderOptionsRef options = LLVMCreatePassBuilderOptions();
            LLVMErrorRef failed = LLVMRunPasses(module, "default<O2>", machine, options);
            LLVMDisposePassBuilderOptions(options);
            if (failed)
                LLVMConsumeError(failed);
            else if (LLVMTargetMachineEmitToMemoryBuffer(machine, module, LLVMObjectFile, &error,
                                                         &object))
                object = NULL;
        }
        LLVMDisposeModule(module);
        LLVMContextDispose(context);
        LLVMDisposeTargetMachine(machine);
    }
    LLVMDisposeMessage(error);
    LLVMDisposeMessage(features);
    LLVMDisposeMessage(cpu);
    LLVMDisposeMessage(triple);
    return object;
}

/* Account the emitted object and page-rounded sections, with extra pages for
 * alignment and the loader. LLVM's compiler state is outside this cache. */
static size_t object_charge(LLVMMemoryBufferRef object) {
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || (size_t)page > CACHE_MAX / 8)
        return SIZE_MAX;
    size_t charge = LLVMGetBufferSize(object) + 8 * (size_t)page;
    char *error = NULL;
    LLVMBinaryRef binary = LLVMCreateBinary(object, NULL, &error);
    if (!binary) {
        LLVMDisposeMessage(error);
        return SIZE_MAX;
    }
    LLVMSectionIteratorRef section = LLVMObjectFileCopySectionIterator(binary);
    while (section && !LLVMObjectFileIsSectionIteratorAtEnd(binary, section)) {
        uint64_t bytes = LLVMGetSectionSize(section);
        if (bytes > CACHE_MAX || charge > CACHE_MAX) {
            charge = SIZE_MAX;
            break;
        }
        charge += (size_t)bytes + 2 * (size_t)page;
        LLVMMoveToNextSection(section);
    }
    if (section)
        LLVMDisposeSectionIterator(section);
    LLVMDisposeBinary(binary);
    return charge;
}

static bool equal_kernel(const IrKernel *a, const IrKernel *b) {
    if (a->count != b->count || a->arity != b->arity)
        return false;
    for (int i = 0; i < a->count; i++) {
        const IrKernelOp *x = a->ops + i, *y = b->ops + i;
        if (x->op != y->op || x->a != y->a || x->b != y->b ||
            x->tensor_negation != y->tensor_negation ||
            memcmp(&x->literal, &y->literal, sizeof x->literal))
            return false;
    }
    return true;
}

static struct IrCache *cache(VM *v) {
    if (!v->ir_cache) {
        v->ir_cache = mem(sizeof *v->ir_cache);
        *v->ir_cache = (struct IrCache){.limit = CACHE_DEFAULT};
    }
    return v->ir_cache;
}

static void clear_engine(struct IrCache *c) {
    for (int i = 0; i < CACHE_SLOTS; i++) {
        Slot *slot = c->slots + i;
        if (!slot->tracker)
            continue;
        LLVMOrcReleaseResourceTracker(slot->tracker);
        slot->tracker = NULL;
        slot->entry = NULL;
        c->evictions++;
    }
    if (c->jit)
        LLVMConsumeError(LLVMOrcDisposeLLJIT(c->jit));
    c->jit = NULL;
    c->bytes = 0;
}

static void drop(struct IrCache *c, Slot *slot) {
    LLVMErrorRef error = LLVMOrcResourceTrackerRemove(slot->tracker);
    if (error) {
        LLVMConsumeError(error);
        clear_engine(c);
        return;
    }
    LLVMOrcReleaseResourceTracker(slot->tracker);
    c->bytes -= slot->charge;
    slot->tracker = NULL;
    slot->entry = NULL;
    c->evictions++;
}

static Slot *oldest(struct IrCache *c) {
    Slot *slot = NULL;
    for (int i = 0; i < CACHE_SLOTS; i++)
        if (c->slots[i].entry && (!slot || c->slots[i].stamp < slot->stamp))
            slot = c->slots + i;
    return slot;
}

static bool create_engine(struct IrCache *c) {
    if (c->jit)
        return true;
    LLVMOrcLLJITBuilderRef builder = LLVMOrcCreateLLJITBuilder();
    LLVMOrcLLJITBuilderSetObjectLinkingLayerCreator(builder, object_layer, NULL);
    LLVMErrorRef error = LLVMOrcCreateLLJIT(&c->jit, builder);
    if (error) {
        LLVMConsumeError(error);
        c->jit = NULL;
        return false;
    }
    LLVMOrcExecutionSessionSetErrorReporter(LLVMOrcLLJITGetExecutionSession(c->jit), ignore_error,
                                            NULL);
    return true;
}

static IrKernelEntry reject(struct IrCache *c, const IrKernel *kernel) {
    c->rejected = true;
    c->rejected_kernel = *kernel;
    return NULL;
}

IrKernelEntry ir_codegen_get(VM *v, const IrKernel *kernel) {
    if (!ir_codegen_available())
        return NULL;
    struct IrCache *c = cache(v);
    if (!c->limit || (c->rejected && equal_kernel(kernel, &c->rejected_kernel)))
        return NULL;
    Slot *empty = NULL;
    for (int i = 0; i < CACHE_SLOTS; i++) {
        Slot *slot = c->slots + i;
        if (!slot->entry) {
            if (!empty)
                empty = slot;
        } else if (equal_kernel(kernel, &slot->kernel)) {
            slot->stamp = ++c->clock;
            c->hits++;
            return slot->entry;
        }
    }
    c->misses++;
    Slot *slot = empty ? empty : oldest(c);
    char symbol[48];
    snprintf(symbol, sizeof symbol, "arda_ir_jit_%td", slot - c->slots);
    LLVMMemoryBufferRef object = emit_object(kernel, symbol, true);
    if (!object)
        return reject(c, kernel);
    size_t charge = object_charge(object);
    if (charge > c->limit) {
        LLVMDisposeMemoryBuffer(object);
        return reject(c, kernel);
    }
    if (slot->entry)
        drop(c, slot);
    while (charge > c->limit - c->bytes)
        drop(c, oldest(c));
    if (!create_engine(c)) {
        LLVMDisposeMemoryBuffer(object);
        return reject(c, kernel);
    }
    LLVMOrcJITDylibRef dylib = LLVMOrcLLJITGetMainJITDylib(c->jit);
    slot->tracker = LLVMOrcJITDylibCreateResourceTracker(dylib);
    LLVMErrorRef error = LLVMOrcLLJITAddObjectFileWithRT(c->jit, slot->tracker, object);
    LLVMOrcExecutorAddress address = 0;
    if (!error)
        error = LLVMOrcLLJITLookup(c->jit, &address, symbol);
    if (error || !address) {
        if (error)
            LLVMConsumeError(error);
        if (slot->tracker) {
            LLVMErrorRef removal = LLVMOrcResourceTrackerRemove(slot->tracker);
            if (removal) {
                LLVMConsumeError(removal);
                clear_engine(c);
            } else {
                LLVMOrcReleaseResourceTracker(slot->tracker);
                slot->tracker = NULL;
            }
        }
        return reject(c, kernel);
    }
    uintptr_t pointer = (uintptr_t)address;
    _Static_assert(sizeof pointer == sizeof slot->entry, "native function pointer width");
    memcpy(&slot->entry, &pointer, sizeof pointer);
    slot->kernel = *kernel;
    slot->charge = charge;
    slot->stamp = ++c->clock;
    c->bytes += charge;
    c->compilations++;
    return slot->entry;
}

static bool export_object(int fd, const void *context) {
    LLVMMemoryBufferRef object = (LLVMMemoryBufferRef)context;
    return tensor_file_write(fd, LLVMGetBufferStart(object), LLVMGetBufferSize(object));
}

Val ir_codegen_export(VM *v, const IrKernel *kernel, Val path) {
    vm_require_file_access(v);
    const char *filename = asstr(v, path);
    LLVMMemoryBufferRef object = emit_object(kernel, "arda_ir_kernel_v1", false);
    if (!object)
        vmerror_kind(v, "ir_backend", "LLVM could not compile the AOT kernel");
    size_t bytes = LLVMGetBufferSize(object);
    int error = tensor_publish_file(filename, export_object, object);
    LLVMDisposeMemoryBuffer(object);
    if (error)
        record_error(v, "publish AOT object", error);
    return integer((int64_t)bytes);
}

void ir_codegen_destroy(VM *v) {
    struct IrCache *c = v->ir_cache;
    if (!c)
        return;
    clear_engine(c);
    free(c);
    v->ir_cache = NULL;
}

#else

bool ir_codegen_available(void) {
    return false;
}
IrKernelEntry ir_codegen_get(VM *v, const IrKernel *kernel) {
    (void)v;
    (void)kernel;
    return NULL;
}
Val ir_codegen_export(VM *v, const IrKernel *kernel, Val path) {
    (void)kernel;
    (void)path;
    vmerror_kind(v, "ir_backend", "AOT requires an LLVM=1 build");
}
void ir_codegen_destroy(VM *v) {
    (void)v;
}

#endif

static void metric(VM *v, Obj *map, const char *key, uint64_t value) {
    tableset(v, map, &map->as.map.tab, key,
             integer(value > INT64_MAX ? INT64_MAX : (int64_t)value));
}

Val ir_codegen_cache(VM *v, Val limit) {
    if (limit.t != V_NIL && (limit.t != V_INT || limit.i < 0 || limit.i > CACHE_MAX))
        vmerror_kind(v, "domain", "IR code cache limit must be 0..67108864 bytes");
    Obj *map = newobj(v, O_MAP);
    tableset(v, map, &map->as.map.tab, "available", boolean(ir_codegen_available()));
#ifdef ARDA_LLVM
    struct IrCache *c = cache(v);
    if (limit.t != V_NIL) {
        if (c->limit != (size_t)limit.i)
            c->rejected = false;
        c->limit = (size_t)limit.i;
        if (!c->limit)
            clear_engine(c);
        else
            while (c->bytes > c->limit)
                drop(c, oldest(c));
    }
    metric(v, map, "limit_bytes", c->limit);
    metric(v, map, "charged_bytes", c->bytes);
    metric(v, map, "hits", c->hits);
    metric(v, map, "misses", c->misses);
    metric(v, map, "compilations", c->compilations);
    metric(v, map, "evictions", c->evictions);
#else
    if (limit.t != V_NIL)
        vmerror_kind(v, "ir_backend", "JIT requires an LLVM=1 build");
    metric(v, map, "limit_bytes", 0);
    metric(v, map, "charged_bytes", 0);
    metric(v, map, "hits", 0);
    metric(v, map, "misses", 0);
    metric(v, map, "compilations", 0);
    metric(v, map, "evictions", 0);
#endif
    return objval(map);
}
