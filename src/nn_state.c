#include "nn.h"
#include "optimizer.h"
#include "simulation_checkpoint.h"
#include "tensor_file.h"

typedef struct {
    double lr, beta1, beta2, epsilon, decay;
} Options;

typedef struct {
    int kind;
    int64_t step;
    Options config;
    Obj *first, *second;
} State;

enum { ADAM_KIND = 1, ADAMW_KIND };

static void field(VM *v, Obj *o, const char *name, Val value) {
    tableset(v, o, &o->as.map.tab, name, value);
}

static Val get(VM *v, Val map, const char *key) {
    Entry *entry = isobj(map, O_MAP) ? tablefind(&map.o->as.map.tab, key) : NULL;
    if (!entry)
        vmerror_kind(v, "nn_state", "missing optimizer state field '%s'", key);
    return entry->val;
}

static Obj *vector(VM *v, Val value) {
    if (!isobj(value, O_LIST) || !value.o->as.list.n)
        vmerror_kind(v, "nn_state", "nn requires a nonempty list of tensors");
    return value.o;
}

static TypedTensor parameter(VM *v, Val value) {
    if (isobj(value, O_AD))
        vmerror_kind(v, "nn_state", "model state requires ordinary tensors");
    TypedTensor t = nn_tensor(v, value);
    if (!t.n || !typed_materializable(&t))
        vmerror_kind(v, "shape", "nn optimizer requires a nonempty, materializable parameter");
    return t;
}

static TypedTensor matching(VM *v, Val value, const TypedTensor *shape) {
    TypedTensor t = parameter(v, value);
    if (t.rank != shape->rank || memcmp(t.shape, shape->shape, t.rank * sizeof(int)))
        vmerror_kind(v, "shape", "parameter, gradient and optimizer moment shapes must match");
    return t;
}

static bool valid_options(Options c, int kind) {
    return isfinite(c.lr) && c.lr > 0 && isfinite(c.beta1) && c.beta1 >= 0 && c.beta1 < 1 &&
           isfinite(c.beta2) && c.beta2 >= 0 && c.beta2 < 1 && isfinite(c.epsilon) &&
           c.epsilon > 0 && isfinite(c.decay) && c.decay >= 0 && isfinite(c.lr * c.decay) &&
           (kind == ADAMW_KIND || c.decay == 0);
}

static Options parse_options(VM *v, Val value, Options c, int kind) {
    if (value.t == V_NIL)
        return c;
    if (!isobj(value, O_MAP))
        vmerror_kind(v, "type", "Adam options must be a map");
    const Table *t = &value.o->as.map.tab;
    for (int i = 0; i < t->cap; i++) {
        const Entry *entry = &t->a[i];
        if (!entry->key)
            continue;
        double x = asnum(v, entry->val);
        if (!strcmp(entry->key, "lr"))
            c.lr = x;
        else if (!strcmp(entry->key, "beta1"))
            c.beta1 = x;
        else if (!strcmp(entry->key, "beta2"))
            c.beta2 = x;
        else if (!strcmp(entry->key, "epsilon"))
            c.epsilon = x;
        else if (!strcmp(entry->key, "weight_decay"))
            c.decay = x;
        else
            vmerror_kind(v, "domain", "unknown Adam option '%s'", entry->key);
    }
    if (!valid_options(c, kind))
        vmerror_kind(v, "domain", "invalid Adam hyperparameters");
    return c;
}

static State state_read(VM *v, Val value, int count) {
    if (value.t == V_NIL)
        return (State){0};
    Val kind = get(v, value, "kind"), step = get(v, value, "step");
    if (kind.t != V_INT || (kind.i != ADAM_KIND && kind.i != ADAMW_KIND) || step.t != V_INT ||
        step.i < 1)
        vmerror_kind(v, "nn_state", "invalid Adam optimizer kind or step");
    Obj *first = vector(v, get(v, value, "first_moment"));
    Obj *second = vector(v, get(v, value, "second_moment"));
    if (first->as.list.n != count || second->as.list.n != count)
        vmerror_kind(v, "nn_state", "optimizer state does not match the parameter count");
    Options c = parse_options(v, get(v, value, "options"), (Options){0}, (int)kind.i);
    if (!valid_options(c, (int)kind.i))
        vmerror_kind(v, "nn_state", "invalid optimizer state configuration");
    return (State){(int)kind.i, step.i, c, first, second};
}

static Val state_value(VM *v, State s) {
    if (!s.kind)
        return nil();
    Obj *state = newobj(v, O_MAP), *options = newobj(v, O_MAP);
    field(v, options, "lr", number(s.config.lr));
    field(v, options, "beta1", number(s.config.beta1));
    field(v, options, "beta2", number(s.config.beta2));
    field(v, options, "epsilon", number(s.config.epsilon));
    field(v, options, "weight_decay", number(s.config.decay));
    field(v, state, "kind", integer(s.kind));
    field(v, state, "step", integer(s.step));
    field(v, state, "options", objval(options));
    field(v, state, "first_moment", objval(s.first));
    field(v, state, "second_moment", objval(s.second));
    return objval(state);
}

static Val report(VM *v, Obj *parameters, State s) {
    Obj *out = newobj(v, O_MAP);
    field(v, out, "parameters", objval(parameters));
    field(v, out, "state", state_value(v, s));
    return objval(out);
}

typedef struct {
    TypedTensor tensor;
    bool packed;
} Input;

static Input input(TypedTensor t) {
    return (Input){t, typed_contiguous(&t)};
}

static double item(Input x, size_t i) {
    ptrdiff_t pos = x.packed ? (ptrdiff_t)(x.tensor.offset + i) : typed_offset(&x.tensor, i);
    double result;
    memcpy(&result, typed_element(&x.tensor, pos), sizeof result);
    return result;
}

static double *data(Obj *o) {
    return (double *)typed_element(&o->as.tensor, 0);
}

static Val update(VM *v, Obj *p, Obj *g, State old, Options c, int kind) {
    int count = p->as.list.n;
    if (g->as.list.n != count)
        vmerror_kind(v, "shape", "parameter and gradient counts differ");
    size_t elements = 0;
    for (int i = 0; i < count; i++) {
        TypedTensor x = parameter(v, p->as.list.a[i]);
        (void)matching(v, g->as.list.a[i], &x);
        if (old.kind) {
            (void)matching(v, old.first->as.list.a[i], &x);
            (void)matching(v, old.second->as.list.a[i], &x);
        }
        if (x.n > SIZE_MAX - elements)
            vmerror_kind(v, "memory_budget", "optimizer allocation exceeds the tensor budget");
        elements += x.n;
    }
    size_t multiplier = kind ? 3 : 1;
    if (elements > tensor_memory_available(v) / (multiplier * sizeof(double)))
        vmerror_kind(v, "memory_budget", "optimizer allocation exceeds the tensor budget");

    Obj *parameters = list(v);
    State next = {.kind = kind};
    AdamRule rule = {0};
    if (kind) {
        next.step = old.step + 1;
        next.config = c;
        next.first = list(v);
        next.second = list(v);
        rule = optimizer_adam_rule(c.lr, c.beta1, c.beta2, c.epsilon, c.decay, next.step);
    }
    for (int i = 0; i < count; i++) {
        Input x = input(parameter(v, p->as.list.a[i]));
        Input grad = input(parameter(v, g->as.list.a[i]));
        int rank = x.tensor.rank, *shape = x.tensor.shape;
        Obj *out = typed_new(v, DT_F64, rank, shape);
        append(v, parameters, objval(out));
        double *dst = data(out);
        if (!kind) {
            for (size_t j = 0; j < x.tensor.n; j++)
                if (!optimizer_sgd_element(item(x, j), item(grad, j), c.lr, dst + j))
                    vmerror_kind(v, "nonfinite", "nonfinite nn SGD input or update");
            continue;
        }
        Input m = {0}, s = {0};
        if (old.kind) {
            m = input(parameter(v, old.first->as.list.a[i]));
            s = input(parameter(v, old.second->as.list.a[i]));
        }
        Obj *first = typed_new(v, DT_F64, rank, shape), *second = typed_new(v, DT_F64, rank, shape);
        append(v, next.first, objval(first));
        append(v, next.second, objval(second));
        double *nm = data(first), *ns = data(second);
        for (size_t j = 0; j < x.tensor.n; j++)
            if (!optimizer_adam_element(rule, item(x, j), item(grad, j), old.kind ? item(m, j) : 0,
                                        old.kind ? item(s, j) : 0, dst + j, nm + j, ns + j))
                vmerror_kind(v, "nonfinite", "nonfinite input, invalid moment or Adam update");
    }
    return kind ? report(v, parameters, next) : objval(parameters);
}

Val nn_sgd(VM *v, Val parameters, Val gradients, Val rate) {
    double lr = asnum(v, rate);
    if (!isfinite(lr) || lr <= 0)
        vmerror_kind(v, "domain", "SGD learning rate must be positive and finite");
    return update(v, vector(v, parameters), vector(v, gradients), (State){0}, (Options){.lr = lr},
                  0);
}

Val nn_adam(VM *v, Val parameters, Val gradients, Val state, Val options, bool decoupled) {
    Obj *p = vector(v, parameters), *g = vector(v, gradients);
    int kind = decoupled ? ADAMW_KIND : ADAM_KIND;
    State old = state_read(v, state, p->as.list.n);
    if (old.kind && old.kind != kind)
        vmerror_kind(v, "nn_state", "optimizer state belongs to a different Adam variant");
    if (old.step == INT64_MAX)
        vmerror_kind(v, "overflow", "Adam step exceeds Int64");
    Options defaults = {
        .lr = .001, .beta1 = .9, .beta2 = .999, .epsilon = 1e-8, .decay = decoupled ? .01 : 0};
    Options conf = parse_options(v, options, old.kind ? old.config : defaults, kind);
    if (old.kind && (conf.beta1 != old.config.beta1 || conf.beta2 != old.config.beta2))
        vmerror_kind(v, "domain", "Adam beta values must stay fixed for a given state");
    return update(v, p, g, old, conf, kind);
}

enum { VERSION, KIND, COUNT, STEP, LR, BETA1, BETA2, EPSILON, DECAY };

static void pack(double **out, TypedTensor t, bool variance) {
    Input x = input(t);
    for (size_t i = 0; i < t.n; i++) {
        double a = item(x, i);
        *(*out)++ = variance && a < 0 ? NAN : a;
    }
}

Val nn_save(VM *v, Val path, Val parameters, Val state, Val limit) {
    vm_require_file_access(v);
    Obj *p = vector(v, parameters);
    int count = p->as.list.n;
    State s = state_read(v, state, count);
    int copies = s.kind ? 3 : 1;
    size_t size = 0;
    for (int i = 0; i < count; i++) {
        TypedTensor t = parameter(v, p->as.list.a[i]);
        if (s.kind) {
            (void)matching(v, s.first->as.list.a[i], &t);
            (void)matching(v, s.second->as.list.a[i], &t);
        }
        size_t words = 1 + (size_t)t.rank + copies * t.n;
        if (words > ARDA_MAX_ELEMENTS - size)
            vmerror_kind(v, "memory_budget",
                         "packed nn checkpoint exceeds the tensor element limit");
        size += words;
    }
    if (!checkpoint_payload_fits_budget(size * sizeof(double), limit))
        vmerror_kind(v, "disk_budget",
                     "nn checkpoint exceeds the disk budget or budget is invalid");
    int length = (int)size;
    Obj *packed = tensor_new(v, 1, &length);
    double *out = packed->as.array.data;
    for (int i = 0; i < count; i++) {
        TypedTensor t = parameter(v, p->as.list.a[i]);
        *out++ = t.rank;
        for (int d = 0; d < t.rank; d++)
            *out++ = t.shape[d];
        pack(&out, t, false);
        if (s.kind) {
            pack(&out, parameter(v, s.first->as.list.a[i]), false);
            pack(&out, parameter(v, s.second->as.list.a[i]), true);
        }
    }
    uint64_t words[CHECKPOINT_WORDS] = {[VERSION] = 1,
                                        [KIND] = (uint64_t)s.kind,
                                        [COUNT] = (uint64_t)count,
                                        [STEP] = (uint64_t)s.step,
                                        [LR] = checkpoint_real(v, number(s.config.lr)),
                                        [BETA1] = checkpoint_real(v, number(s.config.beta1)),
                                        [BETA2] = checkpoint_real(v, number(s.config.beta2)),
                                        [EPSILON] = checkpoint_real(v, number(s.config.epsilon)),
                                        [DECAY] = checkpoint_real(v, number(s.config.decay))};
    Val result = checkpoint_save_state(v, path, CHECKPOINT_NN, objval(packed), words, limit);
    tensor_buffer_discard(v, packed->as.array.buffer);
    return result;
}

static bool next_tensor(const double **cursor, const double *end, TypedTensor *t, int copies) {
    const double *p = *cursor;
    if (p == end || *p < 1 || *p > 8 || *p != (int)*p || end - p <= (int)*p)
        return false;
    int rank = (int)*p++, shape[8];
    for (int i = 0; i < rank; i++, p++) {
        if (*p < 1 || *p > ARDA_MAX_ELEMENTS || *p != (int)*p)
            return false;
        shape[i] = (int)*p;
    }
    if (!typed_layout_checked(DT_F64, rank, shape, t) || !typed_materializable(t) ||
        t->n > (size_t)(end - p) / (size_t)copies)
        return false;
    *cursor = p;
    return true;
}

Val nn_load(VM *v, Val path, Val limit) {
    uint64_t words[CHECKPOINT_WORDS];
    Val packed = checkpoint_load_bounded(v, path, CHECKPOINT_NN, words, limit);
    if (!isobj(packed, O_ARRAY))
        vmerror_kind(v, "checkpoint_format", "nn checkpoint requires a tensor payload");
    TypedTensor payload = typed_tensor(v, packed);
    const double *start = packed.o->as.array.data, *end = start + payload.n, *p = start;
    uint64_t kind = words[KIND], step = words[STEP], count = words[COUNT];
    Options conf = {checkpoint_double(words[LR]), checkpoint_double(words[BETA1]),
                    checkpoint_double(words[BETA2]), checkpoint_double(words[EPSILON]),
                    checkpoint_double(words[DECAY])};
    bool valid = words[VERSION] == 1 && payload.rank == 1 && count > 0 && count <= payload.n / 3 &&
                 kind <= ADAMW_KIND && step <= INT64_MAX &&
                 (kind ? step > 0 && valid_options(conf, (int)kind) : step == 0);
    int copies = kind ? 3 : 1;
    size_t elements = 0;
    for (uint64_t i = 0; valid && i < count; i++) {
        TypedTensor shape;
        valid = next_tensor(&p, end, &shape, copies);
        if (!valid)
            break;
        if (kind)
            for (size_t j = 0; j < shape.n; j++)
                if (p[2 * shape.n + j] < 0) {
                    valid = false;
                    break;
                }
        elements += copies * shape.n;
        p += copies * shape.n;
    }
    bool invalid_format = !valid || p != end;
    if (invalid_format || elements > tensor_memory_available(v) / sizeof(double)) {
        tensor_buffer_discard(v, payload.buffer);
        if (invalid_format)
            vmerror_kind(v, "checkpoint_format", "invalid nn checkpoint state");
        vmerror_kind(v, "memory_budget", "restored nn state exceeds the tensor budget");
    }
    State state = {.kind = (int)kind, .step = (int64_t)step, .config = conf};
    Obj *p_list = list(v);
    if (kind) {
        state.first = list(v);
        state.second = list(v);
    }
    Obj *lists[] = {p_list, state.first, state.second};
    p = start;
    for (uint64_t i = 0; i < count; i++) {
        TypedTensor shape;
        (void)next_tensor(&p, end, &shape, copies);
        for (int j = 0; j < copies; j++) {
            Obj *out = typed_new(v, DT_F64, shape.rank, shape.shape);
            memcpy(data(out), p, shape.n * sizeof(double));
            p += shape.n;
            append(v, lists[j], objval(out));
        }
    }
    tensor_buffer_discard(v, payload.buffer);
    return report(v, p_list, state);
}
