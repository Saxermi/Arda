#include "arda.h"

#include <assert.h>
#include <fenv.h>
#include <locale.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static const char halfway[] = "1.00000000000000011102230246251565404236316680908203125";

static double get_real(ArdaVM *vm, const char *name) {
    ArdaValue *value = NULL;
    double result = 0;
    assert(arda_get(vm, name, &value) == ARDA_OK);
    assert(arda_read_real(value, &result) == ARDA_OK);
    arda_release(value);
    return result;
}

static void check_host_locale(locale_t host_locale) {
    assert(uselocale((locale_t)0) == host_locale);
    assert(!strcmp(localeconv()->decimal_point, ","));
}

static void check_machine_text(ArdaVM *vm, locale_t host_locale) {
    ArdaValue *sample = NULL;
    assert(arda_make_real(vm, -0x1.0000000000001p0, &sample) == ARDA_OK);
    assert(arda_set(vm, "sample", sample) == ARDA_OK);
    arda_release(sample);
    char input[160];
    assert(snprintf(input, sizeof input, "let rounded = t.parse_float64(\"%s\")\n"
                                        "let text = t.format_float64(sample)", halfway) > 0);
    fenv_t saved;
    assert(fegetenv(&saved) == 0);
    const int modes[] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (size_t i = 0; i < sizeof modes / sizeof modes[0]; i++) {
        assert(fesetround(modes[i]) == 0);
        assert(feclearexcept(FE_ALL_EXCEPT) == 0);
        assert(feraiseexcept(FE_DIVBYZERO | FE_INVALID) == 0);
        int raised = fetestexcept(FE_ALL_EXCEPT);
        assert(arda_eval(vm, input, "host.arda") == ARDA_OK);
        assert(fegetround() == modes[i] && fetestexcept(FE_ALL_EXCEPT) == raised);
        assert(get_real(vm, "rounded") == 1.0);
        ArdaValue *text = NULL;
        assert(arda_get(vm, "text", &text) == ARDA_OK);
        const char *encoded;
        assert(arda_read_string(text, &encoded) == ARDA_OK);
        assert(!strcmp(encoded, "-1.0000000000000002"));
        arda_release(text);
        assert(arda_eval(vm, "t.parse_float64(\"1e5000\")", "host.arda") == ARDA_RUNTIME);
        assert(!strcmp(arda_last_error(vm)->code, "range"));
        assert(fegetround() == modes[i] && fetestexcept(FE_ALL_EXCEPT) == raised);
        check_host_locale(host_locale);
    }
    assert(fesetenv(&saved) == 0);
    puts("Machine text ties-to-even and success/error fenv restoration under 3 directed modes");
}

static void observe_literal_rounding(ArdaVM *vm) {
    fenv_t saved;
    assert(fegetenv(&saved) == 0);
    char source[128];
    assert(snprintf(source, sizeof source, "let rounded_literal = %s", halfway) > 0);
    assert(fesetround(FE_DOWNWARD) == 0);
    assert(arda_eval(vm, source, "host.arda") == ARDA_OK);
    double down = get_real(vm, "rounded_literal");
    assert(fesetround(FE_UPWARD) == 0);
    assert(arda_eval(vm, source, "host.arda") == ARDA_OK);
    double up = get_real(vm, "rounded_literal");
    assert(fesetenv(&saved) == 0);
    printf("Directed host rounding of identical source literal: downward %a, upward %a\n", down,
           up);
}

int main(int argc, char **argv) {
    bool baseline = argc == 2 && !strcmp(argv[1], "--baseline");
    locale_t german = newlocale(LC_NUMERIC_MASK, "de_DE.utf8", (locale_t)0);
    assert(german);
    locale_t previous = uselocale(german);
    assert(previous);
    check_host_locale(german);
    ArdaVM *vm = NULL;
    assert(arda_vm_new(ARDA_ABI_VERSION, ARDA_VM_GC_STRESS, &vm) == ARDA_OK);
    if (baseline) {
        assert(uselocale(previous));
    } else {
        ArdaFrontendDiagnostic diagnostic = {0};
        const char source[] = "import text as t\nlet x = [1.25,3.5][0]";
        assert(arda_source_check(source, "host.arda", &diagnostic) == ARDA_OK);
        assert(arda_eval(vm, source, "host.arda") == ARDA_OK);
        assert(get_real(vm, "x") == 1.25);
        check_host_locale(german);
        puts("C ABI frontend and eval preserve thread-local German locale and decimal input");
        check_machine_text(vm, german);
        assert(uselocale(previous));
    }
    observe_literal_rounding(vm);
    assert(arda_vm_free(vm) == ARDA_OK);
    freelocale(german);
}
