#include "arda.h"

#include <fenv.h>
#include <locale.h>
#include <pthread.h>

static pthread_once_t numeric_once = PTHREAD_ONCE_INIT;
static locale_t numeric_locale;

static void init_numeric_locale(void) {
    numeric_locale = newlocale(LC_ALL_MASK, "C", (locale_t)0);
}

static locale_t enter_numeric_locale(void) {
    int saved = errno;
    pthread_once(&numeric_once, init_numeric_locale);
    if (!numeric_locale) {
        errno = ENOMEM;
        return (locale_t)0;
    }
    locale_t previous = uselocale(numeric_locale);
    if (previous)
        errno = saved;
    return previous;
}

static void leave_numeric_locale(locale_t previous) {
    int saved = errno;
    uselocale(previous);
    errno = saved;
}

double numeric_strtod(const char *text, char **end) {
    locale_t previous = enter_numeric_locale();
    if (!previous) {
        if (end)
            *end = (char *)text;
        return 0;
    }
    double value = strtod(text, end);
    leave_numeric_locale(previous);
    return value;
}

bool numeric_nearest_strtod(const char *text, char **end, double *value) {
    fenv_t previous;
    if (feholdexcept(&previous))
        return false;
    bool nearest = fesetround(FE_TONEAREST) == 0;
    if (nearest)
        *value = numeric_strtod(text, end);
    int saved = errno;
    bool restored = fesetenv(&previous) == 0;
    errno = saved;
    return nearest && restored;
}

int numeric_vsnprintf(char *dest, size_t size, const char *format, va_list args) {
    locale_t previous = enter_numeric_locale();
    if (!previous) {
        if (size)
            *dest = 0;
        return -1;
    }
    int count = vsnprintf(dest, size, format, args);
    leave_numeric_locale(previous);
    return count;
}

int numeric_snprintf(char *dest, size_t size, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int count = numeric_vsnprintf(dest, size, format, args);
    va_end(args);
    return count;
}

int numeric_vfprintf(FILE *dest, const char *format, va_list args) {
    locale_t previous = enter_numeric_locale();
    if (!previous)
        return -1;
    int count = vfprintf(dest, format, args);
    leave_numeric_locale(previous);
    return count;
}

int numeric_fprintf(FILE *dest, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int count = numeric_vfprintf(dest, format, args);
    va_end(args);
    return count;
}
