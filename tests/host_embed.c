#include "arda.h"

#include <assert.h>
#include <fenv.h>
#include <stdbool.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

static int64_t read_int(ArdaValue *value) {
    int64_t result;
    assert(arda_read_int(value, &result) == ARDA_OK);
    return result;
}

static void *counter(void *arg) {
    ArdaVM *vm = arg;
    for (int i = 0; i < 12; i++)
        assert(arda_eval(vm, "x = x+1", "thread.arda") == ARDA_OK);
    return NULL;
}

static void embedded_program(void) {
    ArdaVM *a, *b;
    assert(arda_abi_version() == ARDA_ABI_VERSION);
    assert(!strcmp(arda_version(), ARDA_VERSION));
    assert(arda_vm_new(42, 0, &a) == ARDA_ABI && !a);
    assert(arda_vm_new(ARDA_ABI_VERSION, ARDA_VM_GC_STRESS, &a) == ARDA_OK);
    assert(arda_vm_new(ARDA_ABI_VERSION, 0, &b) == ARDA_OK);
#ifdef ARDA_MPI
    assert(arda_eval(b, "import mpi\nmpi.init()", NULL) == ARDA_RUNTIME);
    assert(!strcmp(arda_last_error(b)->code, "mpi_state"));
#endif
    assert(!arda_eval(a, "let x = 1\ndef add(y):\n    collect()\n    return x+y", "a.arda"));
    assert(!arda_eval(b, "let x = 20", "b.arda"));
    pthread_t t[2];
    assert(!pthread_create(t, NULL, counter, a));
    assert(!pthread_create(t + 1, NULL, counter, b));
    assert(!pthread_join(t[0], NULL) && !pthread_join(t[1], NULL));
    ArdaValue *a_fn, *b_x, *number, *result;
    assert(!arda_get(a, "add", &a_fn));
    assert(!arda_get(b, "x", &b_x));
    assert(read_int(b_x) == 32);
    assert(arda_set(a, "x", b_x) == ARDA_ARGUMENT);
    assert(!arda_make_int(a, 2, &number));
    const ArdaValue *bad[] = {b_x}, *good[] = {number};
    assert(arda_call(a, a_fn, 1, bad, &result) == ARDA_ARGUMENT && !result);
    assert(!arda_call(a, a_fn, 1, good, &result) && read_int(result) == 15);
    arda_release(result);
    assert(arda_call(a, a_fn, 0, NULL, &result) == ARDA_RUNTIME);
    assert(arda_eval(a, "let = ", "bad.arda") == ARDA_COMPILE);
    assert(!strcmp(arda_last_error(a)->code, "compile_error"));
    assert(arda_eval(a, "throw {\"code\":\"custom\",\"message\":\"detail\"}", NULL) ==
           ARDA_RUNTIME);
    assert(!strcmp(arda_last_error(a)->message, "detail"));
    assert(!strcmp(arda_last_error(a)->code, "custom"));
    assert(arda_eval(a, "read_text(\"unused\")", NULL) == ARDA_RUNTIME);
    assert(!strcmp(arda_last_error(a)->code, "host_io"));
    assert(!arda_vm_limits(a, 10, 0));
    assert(arda_eval(a, "while true:\n    pass", NULL) == ARDA_RUNTIME);
    assert(!strcmp(arda_last_error(a)->code, "instruction_limit"));
    assert(!arda_vm_limits(a, 0, 1));
    assert(arda_call(a, a_fn, 1, good, &result) == ARDA_RUNTIME);
    assert(!strcmp(arda_last_error(a)->code, "memory_limit"));
    assert(!arda_vm_limits(a, 0, 0));
    assert(!arda_call(a, a_fn, 1, good, &result) && read_int(result) == 15);
    assert(!arda_retain(result));
    arda_release(result);
    assert(read_int(result) == 15);
    arda_release(result);
    arda_release(a_fn);
    arda_release(number);
    assert(arda_vm_free(b) == ARDA_BUSY);
    arda_release(b_x);
    assert(!arda_vm_free(a) && !arda_vm_free(b));
}

static void float64_text_environment(void) {
    ArdaVM *vm;
    assert(arda_vm_new(ARDA_ABI_VERSION, 0, &vm) == ARDA_OK);
    assert(arda_eval(vm, "import text as t", NULL) == ARDA_OK);
    ArdaValue *input;
    assert(arda_make_real(vm, 0x1.0000000000001p0, &input) == ARDA_OK);
    assert(arda_set(vm, "input", input) == ARDA_OK);
    arda_release(input);

    fenv_t saved;
    assert(!fegetenv(&saved));
    const int modes[] = {FE_UPWARD, FE_DOWNWARD};
    for (size_t i = 0; i < sizeof modes / sizeof *modes; i++) {
        assert(!fesetround(modes[i]));
        assert(!feclearexcept(FE_ALL_EXCEPT));
        assert(!feraiseexcept(FE_DIVBYZERO));
        int flags = fetestexcept(FE_ALL_EXCEPT);
        assert(arda_eval(vm,
                         "let encoded=t.format_float64(input)\n"
                         "let halfway=t.parse_float64("
                         "\"1.00000000000000011102230246251565404236316680908203125\")",
                         NULL) == ARDA_OK);
        assert(fegetround() == modes[i] && fetestexcept(FE_ALL_EXCEPT) == flags);
        assert(arda_get(vm, "encoded", &input) == ARDA_OK);
        const char *decimal;
        assert(arda_read_string(input, &decimal) == ARDA_OK);
        assert(!strcmp(decimal, "1.0000000000000002"));
        arda_release(input);
        assert(arda_get(vm, "halfway", &input) == ARDA_OK);
        double rounded;
        assert(arda_read_real(input, &rounded) == ARDA_OK && rounded == 1.0);
        arda_release(input);
        assert(arda_eval(vm, "t.parse_float64(\"1e9999\")", NULL) == ARDA_RUNTIME);
        assert(!strcmp(arda_last_error(vm)->code, "range"));
        assert(fegetround() == modes[i] && fetestexcept(FE_ALL_EXCEPT) == flags);
    }
    assert(!fesetenv(&saved));
    assert(arda_vm_free(vm) == ARDA_OK);
}

typedef struct {
    int released;
    ArdaVM *vm;
} Owner;

static void done(void *arg) {
    Owner *owner = arg;
    owner->released++;
    assert(arda_collect(owner->vm) == ARDA_BUSY);
}

static void buffers(void) {
    ArdaVM *vm;
    assert(!arda_vm_new(ARDA_ABI_VERSION, ARDA_VM_GC_STRESS, &vm));
    const double input[] = {1, 2, 3, 4};
    ArdaTensor src = {input, sizeof input, ARDA_DTYPE_F64, 2, {2, 2}}, view;
    Owner owner = {0, vm};
    ArdaValue *value;
    ArdaPin *pin;
    assert(!arda_tensor_borrow(vm, &src, done, &owner, &value));
    assert(!arda_set(vm, "a", value));
    assert(!arda_tensor_pin(value, &view, &pin) && view.data == input);
    arda_release(value);
    assert(arda_eval(vm, "import tensor as t\nt.put(a,[0,0],99)", NULL) == ARDA_RUNTIME);
    assert(!strcmp(arda_last_error(vm)->code, "readonly"));
    assert(!arda_eval(vm, "let v = t.view(a,[4],[-1],3)\na = nil", NULL));
    assert(!arda_get(vm, "v", &value));
    ArdaPin *none;
    assert(arda_tensor_pin(value, &view, &none) == ARDA_UNAVAILABLE && !none);
    ArdaValue *clone;
    assert(!arda_tensor_clone(value, &clone));
    arda_release(value);
    assert(!arda_tensor_pin(clone, &view, &none));
    const double *reversed = view.data;
    assert(reversed[0] == 4 && reversed[3] == 1);
    arda_unpin(none);
    arda_release(clone);
    assert(!arda_eval(vm, "v = nil", NULL));
    assert(!arda_collect(vm) && !owner.released);
    assert(arda_vm_free(vm) == ARDA_BUSY);
    arda_unpin(pin);
    assert(!arda_collect(vm));
    assert(!arda_collect(vm) && owner.released == 1);
    src.bytes--;
    assert(arda_tensor_borrow(vm, &src, done, &owner, &value) == ARDA_ARGUMENT);
    assert(!value && owner.released == 1);

    const size_t offsets[] = {0, 2, 2, 3};
    uint32_t cols[] = {0, 2, 1};
    double values[] = {-2, 4, 5};
    const ArdaCSR csr = {3, 3, 3, offsets, cols, values};
    ArdaCSR result;
    assert(!arda_csr_copy(vm, &csr, &value));
    assert(!arda_csr_pin(value, &result, &pin) && result.values != values);
    arda_release(value);
    values[1] = 9;
    assert(!arda_collect(vm) && result.values[1] == 4 && result.offsets[2] == 2);
    arda_unpin(pin);
    values[1] = 0;
    assert(arda_csr_copy(vm, &csr, &value) == ARDA_ARGUMENT && !value);
    values[1] = 4;
    cols[1] = 0;
    assert(arda_csr_copy(vm, &csr, &value) == ARDA_ARGUMENT && !value);
    assert(!arda_vm_free(vm));
}

static int64_t offset(int64_t n) {
    return n - 17;
}

#ifdef ARDA_FFI
static double square(double x) {
    return x * x;
}
#endif

static void foreign_functions(void) {
    ArdaVM *vm;
    assert(!arda_vm_new(ARDA_ABI_VERSION, ARDA_VM_GC_STRESS, &vm));
    uint32_t i64 = ARDA_FFI_I64;
    int status = arda_bind_foreign(vm, "offset", (ArdaForeign)offset, ARDA_FFI_I64, 1, &i64);
#ifdef ARDA_FFI
    uint32_t f64 = ARDA_FFI_F64, invalid = ARDA_FFI_VOID;
    assert(status == ARDA_OK);
    assert(!arda_bind_foreign(vm, "square", (ArdaForeign)square, ARDA_FFI_F64, 1, &f64));
    assert(arda_bind_foreign(vm, "bad", (ArdaForeign)square, ARDA_FFI_F64, 1, &invalid) ==
           ARDA_ARGUMENT);
    ArdaValue *binding;
    assert(!arda_get(vm, "offset", &binding));
    char provider[] = "host example";
    ArdaDescriptor descriptor = {
        .version = ARDA_DESCRIPTOR_VERSION, .provider = provider, .algorithm = "subtract 17"};
    assert(!arda_describe_foreign(vm, binding, &descriptor));
    descriptor.version++;
    assert(arda_describe_foreign(vm, binding, &descriptor) == ARDA_ABI);
    provider[0] = 'X';
    arda_release(binding);
    assert(!arda_eval(vm,
                      "collect()\nlet d = offset.getDescriptor()\n"
                      "d[\"provider\"] = \"changed\"\n"
                      "let p = offset.getDescriptor()[\"provider\"]\n"
                      "let algo = offset.getAlgorithm()\n"
                      "let empty = offset.getDescriptor()[\"kernel_internals\"]",
                      NULL));
    ArdaValue *value;
    const char *text;
    assert(!arda_get(vm, "p", &value) && !arda_read_string(value, &text));
    assert(!strcmp(text, "host example"));
    arda_release(value);
    assert(!arda_get(vm, "algo", &value) && !arda_read_string(value, &text));
    assert(!strcmp(text, "subtract 17"));
    arda_release(value);
    assert(!arda_get(vm, "empty", &value) && arda_value_type(value) == ARDA_NIL);
    arda_release(value);
    assert(!arda_eval(vm, "let x = offset(-9007199254740993)\nlet y = square(1.5)", NULL));
    assert(!arda_get(vm, "x", &value) && read_int(value) == -9007199254741010);
    arda_release(value);
    double y;
    assert(!arda_get(vm, "y", &value) && !arda_read_real(value, &y) && y == 2.25);
    arda_release(value);
    assert(arda_eval(vm, "square(2)", NULL) == ARDA_RUNTIME);
    assert(!strcmp(arda_last_error(vm)->code, "type"));
    assert(arda_eval(vm, "offset()", NULL) == ARDA_RUNTIME);
    assert(!strcmp(arda_last_error(vm)->code, "arity"));
#else
    assert(status == ARDA_UNAVAILABLE);
#endif
    assert(!arda_vm_free(vm));
}

static void see_token(void *context, const char *kind, const char *text, int line, int column,
                      size_t start, size_t end) {
    bool *found = context;
    if (!strcmp(kind, "ID") && !strcmp(text, "λ") && line == 1) {
        assert(line == 1 && column == 5 && start == 4 && end == 6);
        *found = true;
    }
}

static void frontend_services(void) {
    const char *source = "let λ = 1\nprint(λ)\n";
    ArdaFrontendDiagnostic diagnostic;
    bool found = false;
    assert(arda_source_check(source, "sample.arda", &diagnostic) == ARDA_OK);
    assert(arda_source_tokens(source, "sample.arda", see_token, &found, &diagnostic) == ARDA_OK);
    assert(found);
    assert(arda_source_check("let x = )", "bad.arda", &diagnostic) == ARDA_COMPILE);
    assert(diagnostic.line == 1 && diagnostic.column == 9);
    assert(arda_source_check(source, NULL, &diagnostic) == ARDA_OK);
}

static void source_literal_environment(void) {
    ArdaVM *vm;
    assert(arda_vm_new(ARDA_ABI_VERSION, 0, &vm) == ARDA_OK);
    const char source[] = "let half = 1.00000000000000011102230246251565404236316680908203125\n"
                          "let above = 1.00000000000000011102230246251565404236316680908203126\n"
                          "let under = 2.4703282292062327e-324\n"
                          "let subnormal = 4.9406564584124654e-324\n";
    const char *names[] = {"half", "above", "under", "subnormal"};
    const double expected[] = {1.0, 0x1.0000000000001p0, 0, 0x1p-1074};
    fenv_t saved;
    assert(fegetenv(&saved) == 0);
    const int modes[] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (size_t i = 0; i < sizeof modes / sizeof *modes; i++) {
        assert(fesetround(modes[i]) == 0);
        assert(feclearexcept(FE_ALL_EXCEPT) == 0);
        assert(feraiseexcept(FE_DIVBYZERO | FE_INVALID) == 0);
        int flags = fetestexcept(FE_ALL_EXCEPT);
        ArdaFrontendDiagnostic diagnostic;
        assert(arda_source_check(source, "literals.arda", &diagnostic) == ARDA_OK);
        assert(arda_eval(vm, source, "literals.arda") == ARDA_OK);
        for (size_t j = 0; j < sizeof names / sizeof *names; j++) {
            ArdaValue *value;
            double actual;
            assert(arda_get(vm, names[j], &value) == ARDA_OK);
            assert(arda_read_real(value, &actual) == ARDA_OK && actual == expected[j]);
            arda_release(value);
        }
        assert(arda_source_check("let x=0.1 + )", "bad.arda", &diagnostic) == ARDA_COMPILE);
        assert(fegetround() == modes[i] && fetestexcept(FE_ALL_EXCEPT) == flags);
    }
    assert(fesetenv(&saved) == 0);
    assert(arda_vm_free(vm) == ARDA_OK);
}

int main(void) {
    frontend_services();
    embedded_program();
    float64_text_environment();
    source_literal_environment();
    buffers();
    foreign_functions();
    puts("host API, GC roots, buffer leases and foreign bindings passed");
}
