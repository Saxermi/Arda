#include "frontend.h"
static void add(Tokens *v, Token t) {
    if (v->n == v->cap) {
        v->cap = v->cap ? 2 * v->cap : 128;
        v->a = front_resize(v->a, sizeof(Token) * (size_t)v->cap);
    }
    v->a[v->n++] = t;
}

static void simple(Tokens *v, TokenType t, const char *s, int line) {
    add(v, (Token){.t = t, .lex = front_copystr(s), .line = line});
}

static int byte_column(const char *start, const char *at) {
    size_t column = (size_t)(at - start);
    return column < INT_MAX ? (int)column + 1 : INT_MAX;
}

static void position(Token *token, const char *src, const char *start, const char *end, int column,
                     int nesting) {
    if (!nesting) {
        token->column = column;
        token->start = (size_t)(start - src);
        token->end = (size_t)(end - src);
    }
}

static bool decimal_digit(char c) {
    return c >= '0' && c <= '9';
}

static bool hexadecimal_digit(char c) {
    return decimal_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static const char *exponent_end(const char *p) {
    const char *digits = p + 1;
    if (*digits == '+' || *digits == '-')
        digits++;
    if (!decimal_digit(*digits))
        return p;
    do {
        digits++;
    } while (decimal_digit(*digits));
    return digits;
}

static const char *number_end(const char *p, bool *floating) {
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X') &&
        (hexadecimal_digit(p[2]) || (p[2] == '.' && hexadecimal_digit(p[3])))) {
        p += 2;
        while (hexadecimal_digit(*p))
            p++;
        if (*p == '.') {
            p++;
            while (hexadecimal_digit(*p))
                p++;
        }
        *floating = true;
        return *p == 'p' || *p == 'P' ? exponent_end(p) : p;
    }
    while (decimal_digit(*p))
        p++;
    if (*p == '.') {
        *floating = true;
        p++;
        while (decimal_digit(*p))
            p++;
    }
    if (*p == 'e' || *p == 'E') {
        const char *end = exponent_end(p);
        *floating |= end != p;
        p = end;
    }
    return p;
}

static TokenType keyword(const char *s) {
    struct {
        const char *s;
        TokenType t;
    } k[] = {
        {"esta", T_ESTA},     {"let", T_ESTA},      {"caro", T_CARO},   {"fn", T_CARO},
        {"def", T_CARO},      {"nan", T_NAN},       {"return", T_NAN},  {"qui", T_QUI},
        {"if", T_QUI},        {"ai", T_AI},         {"else", T_AI},     {"elif", T_ELIF},
        {"tenna", T_TENNA},   {"while", T_TENNA},   {"pedo", T_PEDO},   {"print", T_PEDO},
        {"nae", T_TRUE},      {"true", T_TRUE},     {"law", T_FALSE},   {"false", T_FALSE},
        {"mun", T_NIL},       {"nil", T_NIL},       {"break", T_BREAK}, {"continue", T_CONTINUE},
        {"and", T_AND},       {"or", T_OR},         {"not", T_NOT},     {"an", T_FOR},
        {"for", T_FOR},       {"in", T_IN},         {"nost", T_CLASS},  {"class", T_CLASS},
        {"tol", T_IMPORT},    {"import", T_IMPORT}, {"as", T_AS},       {"try", T_TRY},
        {"catch", T_CATCH},   {"throw", T_THROW},   {"raise", T_THROW}, {"pass", T_PASS},
        {"lambda", T_LAMBDA}, {"with", T_WITH},     {"yield", T_YIELD}};
    for (size_t i = 0; i < sizeof k / sizeof *k; i++)
        if (!strcmp(s, k[i].s))
            return k[i].t;
    return T_ID;
}

const char *tokname(TokenType t) {
    static const char *n[] = {"EOF",      "ID",    "NUM",  "STR",   "(",       ")",      "{",
                              "}",        "[",     "]",    ",",     "NEWLINE", "INDENT", "DEDENT",
                              ":",        ".",     "+",    "-",     "*",       "/",      "%",
                              "!",        "=",     "==",   "!=",    "<",       "<=",     ">",
                              ">=",       "and",   "or",   "esta",  "caro",    "nan",    "qui",
                              "ai",       "tenna", "pedo", "true",  "false",   "nil",    "break",
                              "continue", "for",   "in",   "class", "import",  "as",     "try",
                              "catch",    "throw", "pass", "elif",  "lambda",  "->",     "FSTRING",
                              "FIELD",    "FEND",  "with", "yield", "not"};
    return n[t];
}

static Tokens tokenize_at(const char *src, const char *path, int line, int nesting);

static char escape_character(char c) {
    return c == 'n' ? '\n' : c == 'r' ? '\r' : c == 't' ? '\t' : c;
}

static bool same_line(char c) {
    return c && c != '\n' && c != '\r';
}

static const char *skip_quoted(const char *p) {
    char quote = *p++;
    while (same_line(*p) && *p != quote) {
        if (*p == '\\' && same_line(p[1]))
            p++;
        p++;
    }
    return *p == quote ? p + 1 : p;
}

static const char *field_end(const char *p, const char *path, int line) {
    size_t braces = 0;
    while (same_line(*p)) {
        if (*p == '\'' || *p == '"') {
            p = skip_quoted(p);
            continue;
        }
        if (*p == '{')
            braces++;
        if (*p == '}') {
            if (!braces)
                return p;
            braces--;
        }
        p++;
    }
    front_loc_error(path, line, 0, "unclosed interpolation field");
}

static const char *formatted(Tokens *out, const char *p, const char *path, int line, int nesting) {
    if (nesting >= 32)
        front_loc_error(path, line, 0, "formatted string nesting too deep");
    char quote = *p++;
    size_t line_bytes = strcspn(p, "\r\n");
    char *literal = front_mem(line_bytes + 1);
    size_t n = 0;
    simple(out, T_FSTART, "f", line);
    while (same_line(*p) && *p != quote) {
        char c = *p++;
        if (c == '\\' && same_line(*p)) {
            literal[n++] = escape_character(*p++);
        } else if ((c == '{' || c == '}') && c == *p) {
            literal[n++] = c;
            p++;
        } else if (c == '{') {
            if (n)
                add(out, (Token){.t = T_STR, .lex = front_slice(literal, n), .line = line});
            n = 0;
            const char *end = field_end(p, path, line);
            size_t len = (size_t)(end - p);
            char *source = front_mem(len + 3);
            source[0] = '(';
            memcpy(source + 1, p, len);
            source[len + 1] = ')';
            Tokens field = tokenize_at(source, path, line, nesting + 1);
            front_free(source);
            if (field.n <= 4)
                front_loc_error(path, line, 0, "empty interpolation field");
            simple(out, T_FFIELD, "{", line);
            for (int i = 0; i < field.n - 2; i++)
                add(out, field.a[i]);
            front_free(field.a[field.n - 2].lex);
            front_free(field.a[field.n - 1].lex);
            front_free(field.a);
            p = end + 1;
        } else if (c == '}') {
            front_loc_error(path, line, 0, "unmatched brace in formatted string");
        } else {
            literal[n++] = c;
        }
    }
    if (*p != quote)
        front_loc_error(path, line, 0, "unterminated formatted string");
    if (n)
        add(out, (Token){.t = T_STR, .lex = front_slice(literal, n), .line = line});
    front_free(literal);
    simple(out, T_FEND, "", line);
    return p + 1;
}

Tokens tokenize(const char *src, const char *path) {
    return tokenize_at(src, path, 1, 0);
}

static Tokens tokenize_at(const char *src, const char *path, int line, int nesting) {
    if (!utf8valid(src))
        front_loc_error(path, line, 1, "invalid UTF-8");
    Tokens out = {0};
    int bol = 1, depth = 0, ind[256] = {0}, ni = 0;
    struct {
        char token;
        int line, column;
    } delimiters[512];
    const char *p = src, *line_start = src, *start = src;
#define ERR(...)                                                                                   \
    front_loc_error(path, line, nesting ? 0 : byte_column(line_start, start), __VA_ARGS__)
#define STRUCTURAL(kind)                                                                           \
    do {                                                                                           \
        simple(&out, kind, "", line);                                                              \
        position(&out.a[out.n - 1], src, p, p, byte_column(line_start, p), nesting);               \
    } while (0)
    while (*p) {
        start = p;
        if (bol) {
            int spaces = 0;
            while (*p == ' ' || *p == '\t') {
                if (*p == '\t' && !depth)
                    ERR("use spaces, not tabs, for indentation");
                spaces++;
                p++;
            }
            bol = 0;
            start = p;
            if (!*p)
                break;
            if (*p == '\r' || *p == '\n' || *p == '#' || (p[0] == '/' && p[1] == '/')) {
            } else if (!depth) {
                if (spaces > ind[ni]) {
                    if (ni == 255)
                        ERR("indentation too deep");
                    ind[++ni] = spaces;
                    STRUCTURAL(T_INDENT);
                } else {
                    while (spaces < ind[ni]) {
                        ni--;
                        STRUCTURAL(T_DEDENT);
                    }
                    if (spaces != ind[ni])
                        ERR("inconsistent indentation");
                }
            }
        }
        if (*p == '\n' || *p == '\r') {
            if (!depth && out.n && out.a[out.n - 1].t != T_NL && out.a[out.n - 1].t != T_DEDENT)
                STRUCTURAL(T_NL);
            if (*p == '\r' && p[1] == '\n')
                p++;
            p++;
            line++;
            line_start = p;
            bol = 1;
            continue;
        }
        if (isspace((unsigned char)*p)) {
            p++;
            continue;
        }
        if (*p == '#' || (p[0] == '/' && p[1] == '/')) {
            while (*p && *p != '\n' && *p != '\r')
                p++;
            continue;
        }
        const char *st = p;
        Token t = {.line = line};
        if (*p == 'f' && (p[1] == '\'' || p[1] == '"')) {
            int first = out.n;
            p = formatted(&out, p + 1, path, line, nesting);
            position(&out.a[first], src, st, p, byte_column(line_start, st), nesting);
            continue;
        }
        if (isalpha((unsigned char)*p) || *p == '_' || (unsigned char)*p >= 128) {
            p++;
            while (isalnum((unsigned char)*p) || *p == '_' || (unsigned char)*p >= 128)
                p++;
            t.lex = front_slice(st, (size_t)(p - st));
            t.t = keyword(t.lex);
        } else if (decimal_digit(*p)) {
            bool floating = false;
            p = number_end(p, &floating);
            t.lex = front_slice(st, (size_t)(p - st));
            t.t = T_NUM;
            if (floating) {
                char *end;
                if (!numeric_nearest_strtod(t.lex, &end, &t.num))
                    ERR("cannot establish nearest rounding for numeric literal");
                if (end == t.lex || *end)
                    ERR("invalid numeric literal");
            } else {
                errno = 0;
                intmax_t integer = strtoimax(t.lex, NULL, 10);
                if (!errno) {
                    t.isint = 1;
                    t.integer = (int64_t)integer;
                } else if (errno == ERANGE && !strcmp(t.lex, "9223372036854775808")) {
                    t.isint = 2;
                    t.integer = INT64_MIN;
                } else
                    ERR("integer literal out of range");
            }
        } else if (*p == '"' || *p == '\'') {
            char quote = *p++;
            char *buf = front_mem(strlen(p) + 1);
            size_t n = 0;
            while (*p && *p != quote) {
                if (*p == '\n' || *p == '\r')
                    ERR("unterminated string");
                if (*p == '\\') {
                    p++;
                    if (!*p)
                        ERR("unterminated escape");
                    buf[n++] = escape_character(*p);
                    p++;
                } else
                    buf[n++] = *p++;
            }
            if (!*p)
                ERR("unterminated string");
            p++;
            buf[n] = 0;
            t.lex = buf;
            t.t = T_STR;
        } else {
            char c = *p++;
            switch (c) {
            case '(':
            case '[':
            case '{':
                if (depth == 512)
                    ERR("nesting too deep");
                delimiters[depth].token = c;
                delimiters[depth].line = line;
                delimiters[depth++].column = nesting ? 0 : byte_column(line_start, st);
                t.t = c == '(' ? T_LP : c == '[' ? T_LS : T_LB;
                break;
            case ')':
            case ']':
            case '}':
                if (!depth || delimiters[depth - 1].token != (c == ')'   ? '('
                                                              : c == ']' ? '['
                                                                         : '{'))
                    ERR("mismatched delimiter");
                depth--;
                t.t = c == ')' ? T_RP : c == ']' ? T_RS : T_RB;
                break;
            case ',':
                t.t = T_COMMA;
                break;
            case ':':
                t.t = T_COLON;
                break;
            case '.':
                t.t = T_DOT;
                break;
            case '+':
                t.t = T_PLUS;
                break;
            case '-':
                t.t = T_MINUS;
                if (*p == '>') {
                    p++;
                    t.t = T_ARROW;
                }
                break;
            case '*':
                t.t = T_STAR;
                break;
            case '/':
                t.t = T_SLASH;
                break;
            case '%':
                t.t = T_PERCENT;
                break;
            case '!':
                t.t = T_BANG;
                if (*p == '=') {
                    p++;
                    t.t = T_NE;
                }
                break;
            case '=':
                t.t = T_EQ;
                if (*p == '=') {
                    p++;
                    t.t = T_EQEQ;
                }
                break;
            case '<':
                t.t = T_LT;
                if (*p == '=') {
                    p++;
                    t.t = T_LE;
                }
                break;
            case '>':
                t.t = T_GT;
                if (*p == '=') {
                    p++;
                    t.t = T_GE;
                }
                break;
            case ';':
                ERR("semicolons are not used; start a new line");
            default:
                ERR("unexpected character '%c'", c);
            }
            t.lex = front_slice(st, (size_t)(p - st));
        }
        position(&t, src, st, p, byte_column(line_start, st), nesting);
        add(&out, t);
    }
    start = p;
    if (depth)
        front_loc_error(path, delimiters[depth - 1].line, delimiters[depth - 1].column,
                        "unclosed delimiter");
    if (out.n && out.a[out.n - 1].t != T_NL)
        STRUCTURAL(T_NL);
    while (ni--)
        STRUCTURAL(T_DEDENT);
    STRUCTURAL(T_EOF);
    return out;
#undef ERR
#undef STRUCTURAL
}

void freetokens(Tokens *t) {
    for (int i = 0; i < t->n; i++)
        front_free(t->a[i].lex);
    front_free(t->a);
}
