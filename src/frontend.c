#include "source_doc.h"
#include "frontend.h"
#include <stddef.h>
#include "../include/arda.h"

/* The interpreter is single-threaded; a thread-local scope also prevents
 * unrelated threads from sharing the temporary allocation chain. */
typedef union Allocation Allocation;
union Allocation {
    max_align_t alignment;
    struct {
        Allocation *prev, *next;
        int tracked;
    } link;
};
typedef struct {
    Allocation *head;
    jmp_buf trap;
    char *error;
    size_t error_size;
    const char *source;
    FrontLocation *location;
    bool debug;
} FrontScope;
static _Thread_local FrontScope *active;

static void attach(Allocation *a) {
    a->link.tracked = active != NULL;
    a->link.prev = NULL;
    a->link.next = active ? active->head : NULL;
    if (active) {
        if (active->head)
            active->head->link.prev = a;
        active->head = a;
    }
}
static void detach(Allocation *a) {
    if (!a->link.tracked)
        return;
    if (a->link.prev)
        a->link.prev->link.next = a->link.next;
    else
        active->head = a->link.next;
    if (a->link.next)
        a->link.next->link.prev = a->link.prev;
    a->link.tracked = 0;
}
static size_t allocation_size(size_t n) {
    if (n > SIZE_MAX - sizeof(Allocation))
        die("frontend allocation overflow");
    return sizeof(Allocation) + (n ? n : 1);
}
void *front_mem(size_t n) {
    Allocation *a = mem(allocation_size(n));
    attach(a);
    return a + 1;
}
void *front_resize(void *p, size_t n) {
    if (!p)
        return front_mem(n);
    Allocation *a = (Allocation *)p - 1;
    detach(a);
    a = resize(a, allocation_size(n));
    attach(a);
    return a + 1;
}
void front_free(void *p) {
    if (!p)
        return;
    Allocation *a = (Allocation *)p - 1;
    detach(a);
    free(a);
}
char *front_slice(const char *s, size_t n) {
    char *p = front_mem(n + 1);
    memcpy(p, s, n);
    return p;
}
char *front_copystr(const char *s) {
    return front_slice(s, strlen(s));
}

static void report(const char *prefix, const char *fmt, va_list args) {
    if (!active) {
        fputs(prefix, stderr);
        vfprintf(stderr, fmt, args);
        fputc('\n', stderr);
        return;
    }
    size_t offset = 0;
    if (active->error_size) {
        snprintf(active->error, active->error_size, "%s", prefix);
        offset = strlen(active->error);
        vsnprintf(active->error + offset, active->error_size - offset, fmt, args);
    }
}
static _Noreturn void abort_frontend(void) {
    if (active)
        longjmp(active->trap, 1);
    exit(1);
}
static int statement_column(const char *source, int line) {
    for (int current = 1; *source && current < line; source++) {
        if (*source == '\r' || *source == '\n') {
            if (*source == '\r' && source[1] == '\n')
                source++;
            current++;
        }
    }
    size_t leading = strspn(source, " \t");
    return leading < INT_MAX ? (int)leading + 1 : INT_MAX;
}

_Noreturn void front_loc_error(const char *path, int line, int column, const char *fmt, ...) {
    if (column < 1)
        column = active ? statement_column(active->source, line) : 1;
    if (active && active->location)
        *active->location = (FrontLocation){line, column};
    char prefix[1024];
    snprintf(prefix, sizeof prefix, "%s:%d:%d: ", path, line, column);
    va_list args;
    va_start(args, fmt);
    report(prefix, fmt, args);
    va_end(args);
    abort_frontend();
}

bool front_debug_enabled(void) {
    return active && active->debug;
}

/* Return 0 on success, 1 on a recoverable frontend error. On error, every
 * partial token, AST node and bytecode allocation is released. The scope
 * lives on the heap so its state remains valid across longjmp. */
static int prepare(const char *src, const char *path, int mode, Proto **out, char *error,
                   size_t error_size, FrontLocation *location, Tokens *result) {
    FrontScope *scope = mem(sizeof *scope);
    scope->error = error;
    scope->error_size = error_size;
    scope->source = src;
    scope->location = location;
    scope->debug = mode == FRONT_DEBUG;
    if (location)
        *location = (FrontLocation){1, 1};
    *out = NULL;
    active = scope;
    if (setjmp(scope->trap)) {
        while (scope->head)
            front_free(scope->head + 1);
        active = NULL;
        free(scope);
        return 1;
    }
    Tokens t = tokenize(src, path);
    if (result) {
        *result = t;
    } else if (mode == FRONT_TOKEN_JSON) {
        putchar('[');
        bool first = true;
        for (int i = 0; i < t.n; i++) {
            Token *x = &t.a[i];
            if (!x->column)
                continue;
            if (!first)
                putchar(',');
            first = false;
            fputs("{\"kind\":", stdout);
            json_string(stdout, tokname(x->t));
            fputs(",\"text\":", stdout);
            if (x->t == T_FSTART)
                json_string(stdout, "");
            else
                json_string(stdout, x->lex);
            printf(",\"line\":%d,\"column\":%d,\"start\":%zu,\"end\":%zu}", x->line, x->column,
                   x->start, x->end);
        }
        puts("]");
    } else if (mode == FRONT_TOKENS) {
        for (int i = 0; i < t.n; i++)
            printf("%4d %-10s %s\n", t.a[i].line, tokname(t.a[i].t), t.a[i].lex);
    } else {
        Node *ast = parse(&t, path);
        *out = compile(ast, path);
        free_ast(ast);
    }
    if (!result)
        freetokens(&t);
    /* Transfer owned bytecode or tokens out of the frontend allocation scope. */
    while (scope->head)
        detach(scope->head);
    active = NULL;
    free(scope);
    return 0;
}

int prepare_source_at(const char *src, const char *path, int mode, Proto **out, char *error,
                      size_t error_size, FrontLocation *location) {
    return prepare(src, path, mode, out, error, error_size, location, NULL);
}

int prepare_source(const char *src, const char *path, int mode, Proto **out, char *error,
                   size_t error_size) {
    return prepare_source_at(src, path, mode, out, error, error_size, NULL);
}

static int source_api(const char *source, const char *path, Tokens *tokens,
                      ArdaFrontendDiagnostic *diagnostic) {
    if (!source || !diagnostic)
        return ARDA_ARGUMENT;
    *diagnostic = (ArdaFrontendDiagnostic){0};
    FrontLocation location;
    Proto *proto;
    if (prepare(source, path ? path : "<source>", FRONT_COMPILE, &proto, diagnostic->message,
                sizeof diagnostic->message, &location, tokens)) {
        diagnostic->line = location.line;
        diagnostic->column = location.column;
        return ARDA_COMPILE;
    }
    if (proto)
        freeproto(proto);
    return ARDA_OK;
}

int arda_source_check(const char *source, const char *path, ArdaFrontendDiagnostic *diagnostic) {
    return source_api(source, path, NULL, diagnostic);
}

int arda_source_tokens(const char *source, const char *path, ArdaTokenVisitor visit, void *context,
                       ArdaFrontendDiagnostic *diagnostic) {
    if (!visit)
        return ARDA_ARGUMENT;
    Tokens tokens;
    int status = source_api(source, path, &tokens, diagnostic);
    if (status)
        return status;
    for (int i = 0; i < tokens.n; i++) {
        const Token *token = &tokens.a[i];
        if (token->column)
            visit(context, tokname(token->t), token->t == T_FSTART ? "" : token->lex, token->line,
                  token->column, token->start, token->end);
    }
    freetokens(&tokens);
    return ARDA_OK;
}

int arda_source_doc(const char *source, const char *path, ArdaSourceDocVisitor visit, void *context,
                    ArdaFrontendDiagnostic *diagnostic) {
    if (!source || !visit || !diagnostic)
        return ARDA_ARGUMENT;
    *diagnostic = (ArdaFrontendDiagnostic){0};
    FrontLocation location;
    Proto *proto;
    if (prepare_source_at(source, path ? path : "<source>", FRONT_COMPILE, &proto,
                          diagnostic->message, sizeof diagnostic->message, &location)) {
        diagnostic->line = location.line;
        diagnostic->column = location.column;
        return ARDA_COMPILE;
    }
    char *json = NULL;
    size_t length = 0;
    FILE *output = open_memstream(&json, &length);
    bool ok = false;
    if (output) {
        source_documentation(output, proto, source, true);
        ok = !ferror(output);
        ok = fclose(output) == 0 && ok;
    }
    freeproto(proto);
    if (ok)
        visit(context, json);
    free(json);
    return ok ? ARDA_OK : ARDA_RUNTIME;
}
