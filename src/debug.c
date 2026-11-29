#include "debug.h"

bool debugger_add(Debugger *debugger, const char *path, int line) {
    for (int i = 0; i < debugger->count; i++)
        if (debugger->points[i].line == line && !strcmp(debugger->points[i].path, path))
            return true;
    if (line < 1 || debugger->count == DEBUG_BREAKPOINTS)
        return false;
    int i = debugger->count++;
    debugger->points[i].path = copystr(path);
    debugger->points[i].line = line;
    return true;
}

void debugger_clear(Debugger *debugger) {
    for (int i = 0; i < debugger->count; i++)
        free(debugger->points[i].path);
    debugger->count = 0;
}

static void show(const char *name, Val value) {
    if (value.t == V_MISSING)
        return;
    char *text = value_string(value);
    fprintf(stderr, "%s = %.200s%s\n", name, text, strlen(text) > 200 ? "..." : "");
    free(text);
}

static bool environment_value(Obj *env, const char *name, Val *out) {
    const Proto *p = env->as.env.params;
    if (p && p->param_slots)
        for (int i = 0; i < p->arity; i++)
            if (p->param_slots[i] < 0 && !strcmp(name, p->params[i])) {
                *out = env->as.env.slots[-1 - p->param_slots[i]];
                return true;
            }
    Entry *entry = tablefind(&env->as.env.tab, name);
    if (!entry)
        return false;
    *out = entry->val;
    return true;
}

/* Slots are shared by sibling scopes. The relocated instruction range
 * identifies the binding whose value is live at the paused instruction. */
static bool live(const DebugLocal *local, const Frame *frame) {
    int ip = frame->ip - 1;
    return ip >= local->first && ip < local->end;
}

static bool visible_value(VM *vm, const Frame *frame, const char *name, Val *value) {
    for (int i = frame->p->debug_count - 1; i >= 0; i--) {
        const DebugLocal *local = &frame->p->debug_locals[i];
        if (!live(local, frame) || strcmp(frame->p->k[local->name].s, name))
            continue;
        if (local->slot >= 0) {
            *value = vm->stack[frame->base + local->slot];
            return value->t != V_MISSING;
        }
        break;
    }
    for (Obj *env = frame->env; env && env != vm->builtins; env = env->as.env.parent)
        if (environment_value(env, name, value))
            return value->t != V_MISSING;
    return false;
}

static bool show_once(VM *vm, Frame *frame, const char *name, const char **seen, int *count) {
    if (*name == '@')
        return true;
    for (int i = 0; i < *count; i++)
        if (!strcmp(name, seen[i]))
            return true;
    Val value;
    if (!visible_value(vm, frame, name, &value))
        return true;
    show(name, value);
    seen[(*count)++] = name;
    return *count < 128;
}

static void inspect(VM *vm, Frame *frame, const char *name) {
    if (*name) {
        Val value;
        if (visible_value(vm, frame, name, &value))
            show(name, value);
        else
            fprintf(stderr, "unknown binding '%s'\n", name);
        return;
    }
    const char *seen[128];
    int count = 0;
    for (int i = frame->p->debug_count - 1; i >= 0; i--) {
        const DebugLocal *local = &frame->p->debug_locals[i];
        if (live(local, frame) && !show_once(vm, frame, frame->p->k[local->name].s, seen, &count))
            goto limit;
    }
    for (Obj *env = frame->env; env && env != vm->builtins; env = env->as.env.parent) {
        const Proto *p = env->as.env.params;
        if (p && p->param_slots)
            for (int i = 0; i < p->arity; i++)
                if (p->param_slots[i] < 0 && !show_once(vm, frame, p->params[i], seen, &count))
                    goto limit;
        const Table *tab = &env->as.env.tab;
        for (int i = 0; i < tab->cap; i++)
            if (tab->a[i].key && !show_once(vm, frame, tab->a[i].key, seen, &count))
                goto limit;
    }
    return;
limit:
    fputs("...\n", stderr);
}

static void stack(VM *vm) {
    for (int i = vm->nf - 1; i >= 0; i--) {
        const Frame *f = &vm->frames[i];
        int ip = f->ip > 0 ? f->ip - 1 : 0;
        fprintf(stderr, "  at %s (%s:%d)\n", f->p->name, f->p->path, f->p->code[ip].line);
    }
}

static void add_command(Debugger *d, char *arg, const char *path) {
    char *separator = strrchr(arg, ':');
    char *line = arg, *canonical = NULL;
    if (separator) {
        *separator = 0;
        line = separator + 1;
        canonical = realpath(arg, NULL);
        if (!canonical) {
            fprintf(stderr, "cannot locate '%s'\n", arg);
            return;
        }
        path = canonical;
    }
    char *end;
    errno = 0;
    long n = strtol(line, &end, 10);
    if (errno || end == line || *end || n < 1 || n > INT_MAX || !debugger_add(d, path, (int)n))
        fputs("expected break [FILE:]LINE and an available breakpoint slot\n", stderr);
    else
        fprintf(stderr, "breakpoint %s:%ld\n", path, n);
    free(canonical);
}

bool debugger_visit(VM *vm, Frame *frame) {
    Debugger *d = vm->debugger;
    if (d->last_proto == frame->p && d->last_line == vm->line && d->last_depth == vm->nf)
        return true;
    d->last_proto = frame->p;
    d->last_depth = vm->nf;
    d->last_line = vm->line;
    bool pause = d->mode == DEBUG_STEP || (d->mode == DEBUG_NEXT && vm->nf <= d->depth) ||
                 (d->mode == DEBUG_OUT && vm->nf < d->depth);
    for (int i = 0; !pause && i < d->count; i++)
        pause = d->points[i].line == vm->line && !strcmp(d->points[i].path, vm->path);
    if (!pause)
        return true;

    fflush(stdout);
    fprintf(stderr, "stopped at %s:%d in %s\n", vm->path, vm->line, frame->p->name);
    char *line = NULL;
    size_t cap = 0;
    bool resume = true;
    d->depth = vm->nf;
    for (;;) {
        fputs("debug> ", stderr);
        fflush(stderr);
        if (getline(&line, &cap, stdin) < 0) {
            d->mode = DEBUG_CONTINUE;
            debugger_clear(d);
            break;
        }
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "continue") || !strcmp(line, "c")) {
            d->mode = DEBUG_CONTINUE;
            break;
        }
        if (!strcmp(line, "step") || !strcmp(line, "s")) {
            d->mode = DEBUG_STEP;
            break;
        }
        if (!strcmp(line, "next") || !strcmp(line, "n")) {
            d->mode = DEBUG_NEXT;
            break;
        }
        if (!strcmp(line, "out")) {
            d->mode = DEBUG_OUT;
            break;
        }
        if (!strcmp(line, "quit") || !strcmp(line, "q")) {
            resume = false;
            break;
        }
        if (!strcmp(line, "stack"))
            stack(vm);
        else if (!strcmp(line, "locals"))
            inspect(vm, frame, "");
        else if (!strncmp(line, "print ", 6))
            inspect(vm, frame, line + 6);
        else if (!strncmp(line, "break ", 6))
            add_command(d, line + 6, vm->path);
        else if (!strcmp(line, "clear"))
            debugger_clear(d);
        else
            fputs("continue, step, next, out, break [FILE:]LINE, clear, stack, locals, print NAME, "
                  "quit\n",
                  stderr);
    }
    free(line);
    return resume;
}
