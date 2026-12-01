#include "numeric_ir.h"
#include "compute_plan.h"
#include "ir_codegen.h"
#include "lazy_graph.h"

#include <fenv.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

typedef struct {
    IrInstruction ins;
    int layout; /* Argument that supplies a tensor shape, or -1 for a scalar. */
    int representative;
    bool live;
} Value;

typedef struct {
    Obj *object;
    uint64_t version;
} Guard;

typedef struct {
    Obj *function;
    Val lower;
    const char *qualifier;
    size_t limit;
    int arity, rank, shape[8], lhs, rhs, aliases;
    int input_operations, live_operations, folded, common, dead;
    int threads;
    bool contraction, optimized, jit, codegen, bytecode;
    size_t elements;
    Guard args[];
} Program;

typedef struct {
    Val plan, block;
    size_t limit;
    int threads;
    bool optimize, jit, bytecode;
} Config;

static void field(VM *v, Obj *map, const char *name, Val value) {
    tableset(v, map, &map->as.map.tab, name, value);
}

static Config options(VM *v, Val value) {
    Config result = {
        .limit = SIZE_MAX, .optimize = true, .threads = 1, .plan = nil(), .block = nil()};
    if (value.t == V_NIL)
        return result;
    if (!isobj(value, O_MAP))
        vmerror_kind(v, "type", "IR options must be a map");
    const Table *table = &value.o->as.map.tab;
    for (int i = 0; i < table->cap; i++) {
        const Entry *e = table->a + i;
        if (!e->key)
            continue;
        if (!strcmp(e->key, "plan")) {
            result.plan = e->val;
        } else if (!strcmp(e->key, "block")) {
            result.block = e->val;
        } else if (!strcmp(e->key, "optimize")) {
            if (e->val.t != V_BOOL)
                vmerror_kind(v, "type", "IR optimize must be Boolean");
            result.optimize = e->val.n != 0;
        } else if (!strcmp(e->key, "engine")) {
            const char *engine = asstr(v, e->val);
            if (strcmp(engine, "ir") && strcmp(engine, "jit"))
                vmerror_kind(v, "domain", "IR engine must be ir or jit");
            result.jit = !strcmp(engine, "jit");
        } else if (!strcmp(e->key, "fallback")) {
            const char *fallback = asstr(v, e->val);
            if (strcmp(fallback, "ir") && strcmp(fallback, "bytecode"))
                vmerror_kind(v, "domain", "IR fallback must be ir or bytecode");
            result.bytecode = !strcmp(fallback, "bytecode");
        } else if (!strcmp(e->key, "threads")) {
            if (e->val.t != V_INT || e->val.i < 1 || e->val.i > 256)
                vmerror_kind(v, "domain", "IR threads must be an integer from 1 to 256");
            result.threads = (int)e->val.i;
        } else if (!strcmp(e->key, "workspace_bytes")) {
            if (e->val.t != V_INT || e->val.i < 0 || (uint64_t)e->val.i > SIZE_MAX)
                vmerror_kind(v, "domain", "IR workspace_bytes must be a nonnegative byte count");
            result.limit = (size_t)e->val.i;
        } else {
            vmerror_kind(v, "domain", "unknown IR option");
        }
    }
    if (result.bytecode && (!result.jit || result.limit != SIZE_MAX || result.threads != 1 ||
                            result.plan.t != V_NIL || result.block.t != V_NIL))
        vmerror_kind(v, "domain", "bytecode fallback requires jit with default scheduling");
    if ((result.jit || result.threads != 1) && result.plan.t != V_NIL)
        vmerror_kind(v, "domain", "explicit graph plan options require serial IR");
    return result;
}

static bool arithmetic(IrOp op) {
    return op >= IR_ADD && op <= IR_NEG;
}

static Op opcode(IrOp op) {
    static const Op operations[] = {OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_NEG};
    return operations[op - IR_ADD];
}

static bool shape_equal(const TypedTensor *a, const TypedTensor *b) {
    return a->rank == b->rank && !memcmp(a->shape, b->shape, (size_t)a->rank * sizeof(int));
}

static void require_nearest(VM *v) {
    if (fegetround() != FE_TONEAREST)
        vmerror_kind(v, "ir_rounding", "IR requires the default round-to-nearest environment");
}

static double scalar(Val x) {
    return x.t == V_INT ? (double)x.i : x.n;
}

static bool literal_same(Val a, Val b) {
    return a.t == b.t && (a.t == V_INT ? a.i == b.i : !memcmp(&a.n, &b.n, sizeof(double)));
}

static int original_operand(VM *v, const Value *nodes, int i, int operand) {
    if (operand < 0 || operand >= i)
        vmerror_kind(v, "ir_graph", "IR operand does not dominate its use");
    int representative = nodes[operand].representative;
    if (nodes[representative].ins.op == IR_QUALIFIER)
        vmerror_kind(v, "ir_graph", "module qualifier cannot be used as a numeric value");
    return representative;
}

static int64_t negate_integer(VM *v, int64_t value) {
    if (value == INT64_MIN)
        vmerror(v, "integer overflow");
    return -value;
}

static bool real_fold(IrOp op, Val a, Val b, Val *result) {
    fenv_t previous;
    if (feholdexcept(&previous))
        return false;
    double x = scalar(a), y = op == IR_NEG ? 0 : scalar(b);
    volatile double value = op == IR_ADD   ? x + y
                            : op == IR_SUB ? x - y
                            : op == IR_MUL ? x * y
                            : op == IR_DIV ? x / y
                                           : -x;
    fesetenv(&previous);
    if (!isfinite(value))
        return false;
    *result = number(value);
    return true;
}

static void infer(VM *v, const IrSource *source, const TypedTensor *args, Config config,
                  Value *nodes, Program *p) {
    int first[IR_MAX_ARGS];
    for (int i = 0; i < IR_MAX_ARGS; i++)
        first[i] = -1;
    for (int i = 0; i < source->count; i++) {
        Value *n = nodes + i;
        n->ins = source->values[i];
        n->layout = -1;
        n->representative = i;
        IrInstruction *ins = &n->ins;
        if (ins->op == IR_ARG) {
            if (ins->a < 0 || ins->a >= source->arity)
                vmerror_kind(v, "ir_graph", "IR parameter index is out of bounds");
            n->layout = ins->a;
            if (first[ins->a] < 0)
                first[ins->a] = i;
            n->representative = first[ins->a];
        } else if (ins->op == IR_ALIAS) {
            n->representative = original_operand(v, nodes, i, ins->a);
        } else if (arithmetic(ins->op) || ins->op == IR_MATMUL) {
            p->input_operations++;
            ins->a = original_operand(v, nodes, i, ins->a);
            ins->b = ins->op == IR_NEG ? -1 : original_operand(v, nodes, i, ins->b);
            const Value *a = nodes + ins->a, *b = ins->b < 0 ? NULL : nodes + ins->b;
            if (ins->op == IR_MATMUL) {
                if (a->ins.op != IR_ARG || b->ins.op != IR_ARG || args[a->layout].rank != 2 ||
                    args[b->layout].rank != 2)
                    vmerror_kind(v, "ir_unsupported", "IR matmul requires two rank-two parameters");
                if (args[a->layout].shape[1] != args[b->layout].shape[0])
                    vmerror_kind(v, "shape", "IR contraction inner dimensions differ");
                n->layout = a->layout;
                continue;
            }
            int right = b ? b->layout : -1;
            if (a->layout >= 0 && right >= 0 && !shape_equal(args + a->layout, args + right))
                vmerror_kind(v, "shape", "IR pointwise tensor shapes differ");
            n->layout = a->layout >= 0 ? a->layout : right;
            if (n->layout < 0 && a->ins.op == IR_LITERAL && (!b || b->ins.op == IR_LITERAL)) {
                Val x = a->ins.literal, y = b ? b->ins.literal : nil(), result;
                bool integers = x.t == V_INT && (!b || y.t == V_INT) && ins->op != IR_DIV;
                if (integers) {
                    int64_t exact =
                        b ? checked_arith(v, opcode(ins->op), x.i, y.i) : negate_integer(v, x.i);
                    result = integer(exact);
                }
                if (integers || (config.optimize && real_fold(ins->op, x, y, &result))) {
                    *ins = (IrInstruction){.op = IR_LITERAL, .literal = result};
                    p->folded++;
                }
            }
            /* An integer operation with nonliteral operands cannot occur:
             * parameters are tensors and checked integer literals fold above. */
        }
        if (!config.optimize || (ins->op != IR_LITERAL && !arithmetic(ins->op)))
            continue;
        for (int j = 0; j < i; j++) {
            const Value *old = nodes + j;
            if (old->representative != j || old->ins.op != ins->op)
                continue;
            bool same = ins->op == IR_LITERAL ? literal_same(old->ins.literal, ins->literal)
                                              : ins->a == old->ins.a && ins->b == old->ins.b;
            if (same) {
                n->representative = j;
                p->common += arithmetic(ins->op);
                break;
            }
        }
    }
}

static void mark_live(Value *nodes, int count, int root, Program *p) {
    nodes[root].live = true;
    for (int i = count - 1; i >= 0; i--) {
        Value *n = nodes + i;
        if (n->representative != i || (!arithmetic(n->ins.op) && n->ins.op != IR_MATMUL))
            continue;
        if (n->live) {
            p->live_operations++;
            nodes[n->ins.a].live = true;
            if (n->ins.b >= 0)
                nodes[n->ins.b].live = true;
        } else {
            p->dead++;
        }
    }
}

#ifdef ARDA_LLVM
static void project_kernel(IrKernel *kernel, const Value *nodes, int root, int arity) {
    int index[IR_MAX_VALUES];
    *kernel = (IrKernel){.arity = arity};
    for (int i = 0; i <= root; i++) {
        if (!nodes[i].live)
            continue;
        const IrInstruction *ins = &nodes[i].ins;
        index[i] = kernel->count++;
        IrKernelOp *op = kernel->ops + index[i];
        op->op = ins->op;
        if (ins->op == IR_ARG) {
            op->a = ins->a;
        } else if (ins->op == IR_LITERAL) {
            op->literal = scalar(ins->literal);
        } else {
            op->a = index[ins->a];
            op->b = ins->b < 0 ? -1 : index[ins->b];
            op->tensor_negation = ins->op == IR_NEG && nodes[i].layout >= 0;
        }
    }
}
#endif

static const IrKernel *kernel_for(const Program *p) {
    return p->codegen ? (const IrKernel *)(p->args + p->arity) : NULL;
}

static Val compile_region(VM *v, Val fn, Val inputs, Val settings) {
    Config config = options(v, settings);
    if (!isobj(fn, O_FUNC) || !isobj(inputs, O_LIST))
        vmerror_kind(v, "type", "IR expects a function and a list of Float64 tensors");
    require_nearest(v);
    IrSource source = {0};
    if (!mathir_numeric(fn.o, &source))
        vmerror_kind(v, "ir_unsupported", "function is outside the pure numeric IR subset");
    if (source.arity != inputs.o->as.list.n)
        vmerror_kind(v, "arity", "IR expected %d tensor arguments", source.arity);
    if (source.qualifier &&
        !vm_native_member(fn.o->as.func.env, source.qualifier, "matmul", typed_matmul_id()))
        vmerror_kind(v, "ir_unsupported", "IR contraction does not resolve to tensor.matmul");
    Val *input = inputs.o->as.list.a;
    TypedTensor layouts[IR_MAX_ARGS];
    int aliases = 0;
    for (int i = 0; i < source.arity; i++) {
        if (!isobj(input[i], O_TYPED_TENSOR) || input[i].o->as.tensor.dtype != DT_F64)
            vmerror_kind(v, "dtype", "IR tensor arguments must have dtype Float64");
        layouts[i] = input[i].o->as.tensor;
        for (int j = 0; j < i; j++)
            aliases += layouts[i].buffer == layouts[j].buffer;
    }
    Program record = {.function = fn.o,
                      .qualifier = source.qualifier,
                      .arity = source.arity,
                      .limit = config.limit,
                      .optimized = config.optimize,
                      .aliases = aliases,
                      .threads = config.threads,
                      .jit = config.jit,
                      .bytecode = config.bytecode};
    Value nodes[IR_MAX_VALUES] = {0};
    infer(v, &source, layouts, config, nodes, &record);
    int root = nodes[source.root].representative;
    const Value *result = nodes + root;
    if (result->layout < 0 || result->ins.op == IR_ARG)
        vmerror_kind(v, "ir_unsupported", "IR requires a newly computed tensor result");
    mark_live(nodes, source.count, root, &record);
    record.contraction = result->ins.op == IR_MATMUL;
    if (record.contraction) {
        if (config.plan.t != V_NIL || config.threads != 1)
            vmerror_kind(v, "domain",
                         "IR contractions use block and the native compute thread policy");
        record.lhs = nodes[result->ins.a].layout;
        record.rhs = nodes[result->ins.b].layout;
        record.rank = 2;
        record.shape[0] = layouts[record.lhs].shape[0];
        record.shape[1] = layouts[record.rhs].shape[1];
        record.lower = compute_plan_ir(v, input[record.lhs], input[record.rhs], config.block,
                                       config.limit, config.optimize);
    } else {
        if (config.block.t != V_NIL)
            vmerror_kind(v, "domain", "IR block is reserved for contractions");
        /* All tensor values reaching a pointwise result share its shape. */
        const TypedTensor *shape = layouts + result->layout;
        record.rank = shape->rank;
        record.elements = shape->n;
#ifdef ARDA_LLVM
        record.codegen = true;
#endif
        memcpy(record.shape, shape->shape, (size_t)shape->rank * sizeof(int));
        Val lower[IR_MAX_VALUES];
        for (int i = 0; i < source.count; i++) {
            if (!nodes[i].live)
                continue;
            const IrInstruction *ins = &nodes[i].ins;
            if (ins->op == IR_ARG) {
                lower[i] = graph_input(v, input[ins->a]);
                record.codegen &= typed_contiguous(layouts + ins->a);
            } else if (ins->op == IR_LITERAL)
                lower[i] = graph_literal(v, input[result->layout], scalar(ins->literal));
            else
                lower[i] =
                    graph_arithmetic(v, opcode(ins->op), lower[ins->a],
                                     ins->b >= 0 ? lower[ins->b] : nil(), nodes[i].layout >= 0);
        }
        record.lower = graph_plan_ir(v, lower[root], config.plan, config.limit, config.optimize);
    }
    Obj *object = newobj_extra(v, O_IR_PROGRAM,
                               sizeof(Program) + (size_t)source.arity * sizeof(Guard) +
                                   (record.codegen ? sizeof(IrKernel) : 0));
    Program *program = (Program *)(object + 1);
    *program = record;
    barrier(v, object, fn);
    barrier(v, object, record.lower);
    for (int i = 0; i < source.arity; i++) {
        program->args[i] = (Guard){input[i].o, layouts[i].buffer->as.buffer.version};
        barrier(v, object, input[i]);
    }
#ifdef ARDA_LLVM
    if (record.codegen)
        project_kernel((IrKernel *)(program->args + record.arity), nodes, root, record.arity);
#endif
    return objval(object);
}

static const Program *require_program(VM *v, Val arg) {
    if (!isobj(arg, O_IR_PROGRAM))
        vmerror_kind(v, "type", "expected a compiled numeric IR program");
    return (const Program *)(arg.o + 1);
}

static void guard(VM *v, const Program *p) {
    require_nearest(v);
    if (p->qualifier &&
        !vm_native_member(p->function->as.func.env, p->qualifier, "matmul", typed_matmul_id()))
        vmerror_kind(v, "ir_binding", "IR contraction binding has changed");
    for (int i = 0; i < p->arity; i++) {
        const Guard *a = p->args + i;
        const Buffer *buffer = &a->object->as.tensor.buffer->as.buffer;
        if (buffer->version != a->version)
            vmerror_kind(v, "mutation", "IR argument changed after compilation");
        if (buffer->mapped)
            vm_require_file_access(v);
    }
}

static IrKernelEntry native_entry(VM *v, const Program *p) {
    enum { JIT_MIN_ELEMENTS = 4096, JIT_MIN_OPERATIONS = 2 };
    const IrKernel *kernel = kernel_for(p);
    if (!p->jit || !p->optimized || !kernel || p->threads != 1 || p->elements < JIT_MIN_ELEMENTS ||
        p->live_operations < JIT_MIN_OPERATIONS || v->instructions_active ||
        v->vm_byte_limit != SIZE_MAX)
        return NULL;
    return ir_codegen_get(v, kernel);
}

int ir_bytecode_fallback(VM *v, Val value, Val *values) {
    if (!isobj(value, O_IR_PROGRAM))
        return -1;
    const Program *p = require_program(v, value);
    if (!p->bytecode)
        return -1;
    guard(v, p);
    if (native_entry(v, p))
        return -1;
    values[0] = objval(p->function);
    for (int i = 0; i < p->arity; i++)
        values[i + 1] = objval(p->args[i].object);
    return p->arity;
}

static Val run_native(VM *v, const Program *p, IrKernelEntry entry) {
    const double *inputs[IR_MAX_ARGS] = {0};
    const IrKernel *kernel = kernel_for(p);
    for (int i = 0; i < kernel->count; i++) {
        IrKernelOp ins = kernel->ops[i];
        if (ins.op == IR_ARG) {
            const TypedTensor *t = &p->args[ins.a].object->as.tensor;
            inputs[ins.a] = (const double *)typed_element(t, (ptrdiff_t)t->offset);
        }
    }
    Obj *out = typed_new(v, DT_F64, p->rank, p->shape);
    double *data = (double *)typed_element(&out->as.tensor, 0);
    if (!v->interrupted) {
        entry(p->elements, inputs, data);
    } else {
        for (size_t start = 0; start < p->elements; start += 65536) {
            if (*v->interrupted)
                break;
            const double *part[IR_MAX_ARGS] = {0};
            for (int i = 0; i < p->arity; i++)
                if (inputs[i])
                    part[i] = inputs[i] + start;
            size_t remaining = p->elements - start;
            entry(remaining < 65536 ? remaining : 65536, part, data + start);
        }
        if (*v->interrupted) {
            tensor_buffer_discard(v, out->as.tensor.buffer);
            vmerror_kind(v, "interrupt", "native IR execution did not complete");
        }
    }
    return objval(out);
}

static Val execute(VM *v, const Program *p, const char **engine, int *team, size_t *workspace) {
    guard(v, p);
    *team = 1;
    *workspace = 0;
    *engine = "ir";
    IrKernelEntry entry = native_entry(v, p);
    if (entry) {
        *engine = "jit";
        return run_native(v, p, entry);
    }
    if (p->contraction) {
        Val output = compute_execute(v, p->lower, objval(p->args[p->lhs].object),
                                     objval(p->args[p->rhs].object));
        compute_execution_details(v, team, workspace);
        return output;
    }
    return graph_execute_ir(v, p->lower, p->threads, p->limit, team, workspace);
}

static const char *thread_policy(const VM *v, const Program *p) {
    if (p->contraction)
        return "compute_plan";
    if (v->interrupted)
        return "serial_interruptible";
    return "pointwise";
}

static Val run(VM *v, const Program *p, Val trace) {
    const char *engine = "ir";
    int team = 1;
    size_t workspace = 0;
    Val value, details = nil();
    if (trace.t == V_NIL) {
        value = execute(v, p, &engine, &team, &workspace);
    } else {
        if (trace.t != V_INT || trace.i < 0 || trace.i > 256)
            vmerror_kind(v, "domain", "IR trace limit must be 0..256");
        if (p->contraction)
            vmerror_kind(v, "ir_unsupported", "IR block traces require a pointwise region");
        guard(v, p);
        details = graph_run_info(v, graph_execute(v, p->lower, (int)trace.i));
        value = tablefind(&details.o->as.map.tab, "value")->val;
        workspace = (size_t)tablefind(&details.o->as.map.tab, "workspace_peak_bytes")->val.i;
    }
    Obj *report = newobj(v, O_MAP);
    const char *mode = trace.t != V_NIL ? "traced" : p->optimized ? "optimized" : "baseline";
    field(v, report, "mode", objval(string(v, mode)));
    field(v, report, "engine", objval(string(v, engine)));
    field(v, report, "threads", team ? integer(team) : nil());
    field(v, report, "requested_threads", p->contraction ? nil() : integer(p->threads));
    field(v, report, "thread_policy",
          objval(string(v, trace.t != V_NIL ? "serial_trace" : thread_policy(v, p))));
    field(v, report, "workspace_bytes", integer((int64_t)workspace));
    field(v, report, "value", value);
    field(v, report, "trace", details);
    return objval(report);
}

static Val inspect(VM *v, const Program *p) {
    Obj *map = newobj(v, O_MAP), *shape = list(v);
    for (int i = 0; i < p->rank; i++)
        append(v, shape, integer(p->shape[i]));
    field(v, map, "dtype", objval(string(v, "float64")));
    field(v, map, "shape", objval(shape));
    field(v, map, "optimized", boolean(p->optimized));
    field(v, map, "requested_engine", objval(string(v, p->jit ? "jit" : "ir")));
    field(v, map, "requested_threads", integer(p->threads));
    field(v, map, "thread_policy", objval(string(v, thread_policy(v, p))));
    field(v, map, "packed_codegen", boolean(p->codegen));
    field(v, map, "source_operations", integer(p->input_operations));
    field(v, map, "live_operations", integer(p->live_operations));
    field(v, map, "folded_operations", integer(p->folded));
    field(v, map, "common_subexpressions", integer(p->common));
    field(v, map, "dead_operations", integer(p->dead));
    field(v, map, "shared_buffer_pairs", integer(p->aliases));
    field(v, map, "workspace_limit_bytes",
          p->limit == SIZE_MAX ? nil() : integer((int64_t)p->limit));
    field(v, map, "plan",
          p->contraction ? compute_explain(v, p->lower) : graph_explain(v, p->lower));
    return objval(map);
}

void ir_trace(VM *v, Obj *object) {
    const Program *p = (const Program *)(object + 1);
    markobj(v, p->function);
    markval(v, p->lower);
    for (int i = 0; i < p->arity; i++)
        markobj(v, p->args[i].object);
}

Obj *ir_module(VM *v) {
    const char *const names[] = {"compile", "execute", "inspect", "run", "aot", "cache"};
    return named_native_module(v, "ir", names, sizeof names / sizeof *names, IR_BASE);
}

Val ir_call(VM *v, int id, int argc, Val *args) {
    if (id == IR_BASE && (argc == 2 || argc == 3))
        return compile_region(v, args[0], args[1], argc == 3 ? args[2] : nil());
    if (id == IR_EXECUTE_ID && argc == 1) {
        const char *engine;
        int team;
        size_t workspace;
        return execute(v, require_program(v, args[0]), &engine, &team, &workspace);
    }
    if (id == IR_BASE + 2 && argc == 1)
        return inspect(v, require_program(v, args[0]));
    if (id == IR_BASE + 3 && (argc == 1 || argc == 2))
        return run(v, require_program(v, args[0]), argc == 2 ? args[1] : nil());
    if (id == IR_BASE + 4 && argc == 2) {
        const Program *p = require_program(v, args[0]);
        const IrKernel *kernel = kernel_for(p);
        if (!ir_codegen_available())
            vmerror_kind(v, "ir_backend", "AOT requires an LLVM=1 build");
        if (!kernel)
            vmerror_kind(v, "ir_unsupported", "AOT requires a packed pointwise IR plan");
        return ir_codegen_export(v, kernel, args[1]);
    }
    if (id == IR_BASE + 5 && argc <= 1)
        return ir_codegen_cache(v, argc ? args[0] : nil());
    vmerror_kind(v, "arity", "invalid numeric IR argument count");
}
