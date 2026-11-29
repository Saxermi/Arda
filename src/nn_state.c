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

static size_t validate_update(VM *v, Obj *p, Obj *g, State old, int copies, size_t *words,
                              size_t *largest) {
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
        if (words) {
            size_t need = 1 + (size_t)x.rank + copies * x.n;
            if (need > ARDA_MAX_ELEMENTS - *words)
                vmerror_kind(v, "memory_budget", "streamed nn checkpoint exceeds the format limit");
            *words += need;
            if (x.n > *largest)
                *largest = x.n;
        }
    }
    return elements;
}

static Val update(VM *v, Obj *p, Obj *g, State old, Options c, int kind) {
    int count = p->as.list.n;
    size_t multiplier = kind ? 3 : 1;
    size_t elements = validate_update(v, p, g, old, (int)multiplier, NULL, NULL);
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

static Options sgd_options(VM *v, Val rate) {
    double lr = asnum(v, rate);
    if (!isfinite(lr) || lr <= 0)
        vmerror_kind(v, "domain", "SGD learning rate must be positive and finite");
    return (Options){.lr = lr};
}

Val nn_sgd(VM *v, Val parameters, Val gradients, Val rate) {
    Options conf = sgd_options(v, rate);
    return update(v, vector(v, parameters), vector(v, gradients), (State){0}, conf, 0);
}

static Options adam_options(VM *v, State old, Val options, int kind) {
    if (old.kind && old.kind != kind)
        vmerror_kind(v, "nn_state", "optimizer state belongs to a different Adam variant");
    if (old.step == INT64_MAX)
        vmerror_kind(v, "overflow", "Adam step exceeds Int64");
    Options defaults = {.lr = .001,
                        .beta1 = .9,
                        .beta2 = .999,
                        .epsilon = 1e-8,
                        .decay = kind == ADAMW_KIND ? .01 : 0};
    Options conf = parse_options(v, options, old.kind ? old.config : defaults, kind);
    if (old.kind && (conf.beta1 != old.config.beta1 || conf.beta2 != old.config.beta2))
        vmerror_kind(v, "domain", "Adam beta values must stay fixed for a given state");
    return conf;
}

Val nn_adam(VM *v, Val parameters, Val gradients, Val state, Val options, bool decoupled) {
    Obj *p = vector(v, parameters), *g = vector(v, gradients);
    int kind = decoupled ? ADAMW_KIND : ADAM_KIND;
    State old = state_read(v, state, p->as.list.n);
    return update(v, p, g, old, adam_options(v, old, options, kind), kind);
}

enum { VERSION, KIND, COUNT, STEP, LR, BETA1, BETA2, EPSILON, DECAY };

static void checkpoint_words(VM *v, uint64_t words[CHECKPOINT_WORDS], int count, State s) {
    words[VERSION] = 1;
    words[KIND] = (uint64_t)s.kind;
    words[COUNT] = (uint64_t)count;
    words[STEP] = (uint64_t)s.step;
    words[LR] = checkpoint_real(v, number(s.config.lr));
    words[BETA1] = checkpoint_real(v, number(s.config.beta1));
    words[BETA2] = checkpoint_real(v, number(s.config.beta2));
    words[EPSILON] = checkpoint_real(v, number(s.config.epsilon));
    words[DECAY] = checkpoint_real(v, number(s.config.decay));
}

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
    uint64_t words[CHECKPOINT_WORDS] = {0};
    checkpoint_words(v, words, count, s);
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

static Val load_state(VM *v, Val path, Val limit, bool mapped) {
    uint64_t words[CHECKPOINT_WORDS];
    Val packed = mapped ? checkpoint_map_nn(v, path, words, limit)
                        : checkpoint_load_bounded(v, path, CHECKPOINT_NN, words, limit);
    if (!isobj(packed, O_ARRAY) && !isobj(packed, O_TYPED_TENSOR))
        vmerror_kind(v, "checkpoint_format", "nn checkpoint requires a tensor payload");
    TypedTensor payload = typed_tensor(v, packed);
    const double *start = (const double *)typed_element(&payload, 0), *end = start + payload.n;
    const double *p = start;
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
    if (invalid_format || (!mapped && elements > tensor_memory_available(v) / sizeof(double))) {
        if (mapped)
            tensor_buffer_release(v, &payload.buffer->as.buffer);
        else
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
            Obj *out;
            if (mapped) {
                shape.offset = (size_t)(p - start);
                shape.buffer = payload.buffer;
                shape.readonly = true;
                out = typed_wrap(v, shape);
            } else {
                out = typed_new(v, DT_F64, shape.rank, shape.shape);
                memcpy(data(out), p, shape.n * sizeof(double));
            }
            p += shape.n;
            append(v, lists[j], objval(out));
        }
    }
    if (!mapped)
        tensor_buffer_discard(v, payload.buffer);
    return report(v, p_list, state);
}

Val nn_load(VM *v, Val path, Val limit) {
    return load_state(v, path, limit, false);
}

Val nn_map_state(VM *v, Val path, Val limit) {
    return load_state(v, path, limit, true);
}

typedef struct {
    VM *vm;
    const Obj *parameters, *gradients;
    State old;
    AdamRule adam;
    double lr;
    size_t tile;
    double *workspace;
    bool adaptive;
} StreamUpdate;

static bool stream_tensor(int fd, size_t *offset, const StreamUpdate *job, int i) {
    Input p = input(typed_tensor(job->vm, job->parameters->as.list.a[i]));
    Input g = input(typed_tensor(job->vm, job->gradients->as.list.a[i]));
    Input m = {0}, v = {0};
    if (job->old.kind) {
        m = input(typed_tensor(job->vm, job->old.first->as.list.a[i]));
        v = input(typed_tensor(job->vm, job->old.second->as.list.a[i]));
    }
    double shape[9] = {p.tensor.rank};
    for (int d = 0; d < p.tensor.rank; d++)
        shape[d + 1] = p.tensor.shape[d];
    size_t header = (size_t)(p.tensor.rank + 1) * sizeof(double);
    if (!tensor_file_write_at(fd, shape, header, *offset))
        return false;

    size_t base = *offset + header, n = p.tensor.n, width = n * sizeof(double);
    double *weights = job->workspace;
    double *first = job->adaptive ? weights + job->tile : NULL;
    double *second = job->adaptive ? first + job->tile : NULL;
    for (size_t start = 0; start < n;) {
        size_t count = n - start < job->tile ? n - start : job->tile;
        for (size_t j = 0; j < count; j++) {
            size_t at = start + j;
            double x = item(p, at), grad = item(g, at);
            bool valid = job->adaptive ? optimizer_adam_element(job->adam, x, grad,
                                                                job->old.kind ? item(m, at) : 0,
                                                                job->old.kind ? item(v, at) : 0,
                                                                weights + j, first + j, second + j)
                                       : optimizer_sgd_element(x, grad, job->lr, weights + j);
            if (!valid) {
                errno = EDOM;
                return false;
            }
        }
        size_t at = base + start * sizeof(double), bytes = count * sizeof(double);
        if (!tensor_file_write_at(fd, weights, bytes, at) ||
            (job->adaptive && (!tensor_file_write_at(fd, first, bytes, at + width) ||
                               !tensor_file_write_at(fd, second, bytes, at + 2 * width))))
            return false;
        start += count;
    }
    *offset = base + (job->adaptive ? 3 : 1) * width;
    return true;
}

static bool write_stream_update(int fd, size_t offset, const void *context) {
    const StreamUpdate *job = context;
    for (int i = 0; i < job->parameters->as.list.n; i++)
        if (!stream_tensor(fd, &offset, job, i))
            return false;
    return true;
}

static Val stream_update(VM *v, Val path, Obj *p, Obj *g, State old, Options c, int kind, Val block,
                         Val disk_limit) {
    vm_require_file_access(v);
    tensor_file_require_little_endian(v);
    const char *filename = asstr(v, path);
    if (block.t != V_INT || block.i < 1)
        vmerror_kind(v, "domain", "optimizer tile_elements must be a positive integer");
    int copies = kind ? 3 : 1;
    size_t words = 0, largest = 0;
    size_t elements = validate_update(v, p, g, old, copies, &words, &largest);
    if (!checkpoint_payload_fits_budget(words * sizeof(double), disk_limit))
        vmerror_kind(v, "disk_budget", "streamed nn checkpoint exceeds its disk budget");
    size_t tile = (uint64_t)block.i < largest ? (size_t)block.i : largest;
    size_t bytes = tile * copies * sizeof(double);
    State next = {0};
    AdamRule rule = {0};
    if (kind) {
        next = (State){.kind = kind, .step = old.step + 1, .config = c};
        rule = optimizer_adam_rule(c.lr, c.beta1, c.beta2, c.epsilon, c.decay, next.step);
    }
    uint64_t metadata[CHECKPOINT_WORDS] = {0};
    checkpoint_words(v, metadata, p->as.list.n, next);
    Obj *scratch = buffer_new(v, bytes);
    StreamUpdate job = {.vm = v,
                        .parameters = p,
                        .gradients = g,
                        .old = old,
                        .adam = rule,
                        .lr = c.lr,
                        .tile = tile,
                        .workspace = (double *)scratch->as.buffer.data,
                        .adaptive = kind != 0};
    int cause = checkpoint_publish_nn(filename, words, metadata, write_stream_update, &job);
    tensor_buffer_discard(v, scratch);
    if (cause == EDOM)
        vmerror_kind(v, "nonfinite", "nonfinite input, invalid moment or optimizer update");
    if (cause)
        vmerror_kind(v, "io", "cannot publish streamed nn checkpoint: %s", strerror(cause));

    Obj *result = newobj(v, O_MAP);
    field(v, result, "step", kind ? integer(next.step) : nil());
    field(v, result, "elements", integer((int64_t)elements));
    field(v, result, "workspace_bytes", integer((int64_t)bytes));
    return objval(result);
}

Val nn_sgd_stream(VM *v, Val *args) {
    Obj *p = vector(v, args[1]), *g = vector(v, args[2]);
    return stream_update(v, args[0], p, g, (State){0}, sgd_options(v, args[3]), 0, args[4],
                         args[5]);
}

Val nn_adam_stream(VM *v, Val *args, bool decoupled) {
    Obj *p = vector(v, args[1]), *g = vector(v, args[2]);
    int kind = decoupled ? ADAMW_KIND : ADAM_KIND;
    State old = state_read(v, args[3], p->as.list.n);
    Options options = adam_options(v, old, args[4], kind);
    return stream_update(v, args[0], p, g, old, options, kind, args[5], args[6]);
}
