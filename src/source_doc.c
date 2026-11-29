#include "source_doc.h"
#include "analysis.h"

static void optional(FILE *output, const char *text) {
    if (text)
        json_string(output, text);
    else
        fputs("null", output);
}

static const char **line_starts(const char *source) {
    size_t lines = 2;
    for (const char *p = source; *p; p++)
        if (*p == '\n' || (*p == '\r' && p[1] != '\n'))
            lines++;
    const char **starts = mem(lines * sizeof *starts);
    size_t next = 1;
    starts[next++] = source;
    for (const char *p = source; *p; p++)
        if (*p == '\n' || (*p == '\r' && p[1] != '\n'))
            starts[next++] = p + 1;
    return starts;
}

static bool declared_units(const char **lines, int line, char units[513]) {
    if (line < 2)
        return false;
    const char *comment = lines[line - 1], *definition = lines[line];
    size_t indent = strspn(definition, " \t");
    if (strspn(comment, " \t") != indent || memcmp(comment, definition, indent))
        return false;
    comment += indent;
    if (strncmp(comment, "# units:", sizeof "# units:" - 1))
        return false;
    comment += sizeof "# units:" - 1;
    comment += strspn(comment, " \t");
    size_t length = strcspn(comment, "\r\n");
    while (length && (comment[length - 1] == ' ' || comment[length - 1] == '\t'))
        length--;
    if (!length || length > 512)
        return false;
    memcpy(units, comment, length);
    units[length] = 0;
    return utf8valid(units);
}

static void function_json(FILE *output, const Proto *p, int depth, const char *units) {
    char tex[MATHIR_TEX_LIMIT], mathml[MATHIR_TEX_LIMIT];
    fputs("{\"name\":", output);
    json_string(output, p->name);
    fprintf(output, ",\"line\":%d,\"depth\":%d,\"parameters\":[", p->definition_line, depth);
    for (int i = 0; i < p->arity; i++) {
        fputs(i ? ",{\"name\":" : "{\"name\":", output);
        json_string(output, p->params[i]);
        fputs(",\"annotation\":", output);
        optional(output, p->annotations ? p->annotations[i] : NULL);
        fputc('}', output);
    }
    fputs("],\"return_annotation\":", output);
    optional(output, p->return_annotation);
    fputs(",\"formula_tex\":", output);
    optional(output, mathir_tex(p, 0, tex, sizeof tex) ? tex : NULL);
    fputs(",\"formula_mathml\":", output);
    optional(output, mathir_mathml(p, mathml, sizeof mathml) ? mathml : NULL);
    fputs(",\"assumptions\":", output);
    optional(output, mathir_assumptions(p));
    fputs(",\"units\":", output);
    optional(output, units);
    fputs(",\"cost\":", output);
    SourceAnalysis analysis;
    bool supported = function_source_analysis(p, &analysis);
    if (supported && analysis.bounded)
        fprintf(output,
                "{\"min_scalar_operations\":%" PRIu64 ",\"max_scalar_operations\":%" PRIu64 "}",
                analysis.minimum, analysis.maximum);
    else
        fputs("null", output);
    fputs(",\"plan\":", output);
    if (supported)
        fprintf(output,
                "{\"kind\":\"static_function\",\"loops\":%d,\"loop_depth\":%d,"
                "\"branches\":%d,\"recursive\":%s,\"assumptions\":"
                "\"Numeric scalar operands. Recognized ranges require the native range "
                "binding. Recursive and parameter-dependent counts require a specification.\"}",
                analysis.loops, analysis.loop_depth, analysis.branches,
                analysis.recursive ? "true" : "false");
    else
        fputs("null", output);
    fputc('}', output);
}

static void function_markdown(FILE *output, const Proto *p, const char *units) {
    fprintf(output, "### `%s(", p->name);
    for (int i = 0; i < p->arity; i++)
        fprintf(output, "%s%s", i ? ", " : "", p->params[i]);
    fputs(")`\n", output);
    char formula[MATHIR_TEX_LIMIT];
    if (mathir_tex(p, 0, formula, sizeof formula))
        fprintf(output, "\n$$%s$$\n", formula);
    const char *assumptions = mathir_assumptions(p);
    fprintf(output, "\n- **Assumptions** — %s\n", assumptions ? assumptions : "Unavailable.");
    if (units)
        fprintf(output, "- **Units (declared)**\n\n      %s\n\n", units);
    else
        fputs("- **Units** — Supply units explicitly in a documentation comment or report.\n",
              output);
    SourceAnalysis analysis;
    if (!function_source_analysis(p, &analysis)) {
        fputs("- **Cost** — Unavailable.\n- **Plan** — Unavailable.\n\n", output);
        return;
    }
    if (analysis.bounded)
        fprintf(output, "- **Cost** — %" PRIu64 " to %" PRIu64 " scalar operations.\n",
                analysis.minimum, analysis.maximum);
    else
        fputs("- **Cost** — Requires parameter or recursion bounds at query time.\n", output);
    fprintf(output,
            "- **Plan** — %d loops, nesting depth %d, %d branches, %s recursion. "
            "Numeric scalar operands and native ranges assumed.\n\n",
            analysis.loops, analysis.loop_depth, analysis.branches,
            analysis.recursive ? "direct" : "no");
}

static void functions(FILE *output, const Proto *root, bool json, int depth, bool *separator,
                      const char **lines) {
    for (int i = 0; i < root->nk; i++) {
        const Constant *constant = &root->k[i];
        if (constant->type != K_PROTO)
            continue;
        const Proto *p = constant->p;
        char declared[513];
        const char *units = declared_units(lines, p->definition_line, declared) ? declared : NULL;
        if (json) {
            if (*separator)
                fputc(',', output);
            *separator = true;
            function_json(output, p, depth, units);
        } else {
            function_markdown(output, p, units);
        }
        functions(output, p, json, depth + 1, separator, lines);
    }
}

void source_documentation(FILE *output, const Proto *proto, const char *source, bool json) {
    fputs(json ? "[" : "# Arda source documentation\n\n", output);
    bool separator = false;
    const char **lines = line_starts(source);
    functions(output, proto, json, 0, &separator, lines);
    free(lines);
    if (json)
        fputs("]\n", output);
}
