#include "arda.h"
#include "cli_profile.h"
#include "source_doc.h"
#include "mpi_runtime.h"
#include "debug.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../include/arda.h"

static volatile sig_atomic_t interrupted;

enum { RUN, TOKENS, BYTECODE, CHECK, DOC, TOKEN_JSON };

static int source(VM *v, const char *text, const char *path, int mode, bool json) {
    Proto *p = NULL;
    char error[1024];
    FrontLocation location;
    int frontend = mode == TOKENS       ? FRONT_TOKENS
                   : mode == TOKEN_JSON ? FRONT_TOKEN_JSON
                   : v && v->debugger   ? FRONT_DEBUG
                                        : FRONT_COMPILE;
    if (prepare_source_at(text, path, frontend, &p, error, sizeof error, &location)) {
        if (json) {
            fputs("[{\"path\":", stdout);
            json_string(stdout, path);
            printf(",\"line\":%d,\"column\":%d,\"message\":", location.line, location.column);
            json_string(stdout, error);
            puts("}]");
        } else {
            fprintf(stderr, "%s\n", error);
        }
        if (v) {
            snprintf(v->host_error_code, sizeof v->host_error_code, "compile");
            snprintf(v->error, sizeof v->error, "%s", error);
        }
        return 1;
    }
    if (mode == TOKENS || mode == TOKEN_JSON)
        return 0;
    if (mode != RUN) {
        if (mode == BYTECODE)
            disassemble(p, 0);
        if (mode == DOC)
            source_documentation(stdout, p, text, json);
        if (json && mode == CHECK)
            puts("[]");
        freeproto(p);
        return 0;
    }
    remember_proto(v, p);
    int status = vm_run(v, p);
    if (v->interrupted)
        interrupted = 0;
    return status;
}

static char *stdin_source(void) {
    enum { max_bytes = 16 * 1024 * 1024 };
    char buffer[8192], *source = NULL;
    size_t length = 0, capacity = 0, count;
    while ((count = fread(buffer, 1, sizeof buffer, stdin)) != 0) {
        if (count > max_bytes - length || memchr(buffer, 0, count)) {
            free(source);
            return NULL;
        }
        if (length + count + 1 > capacity) {
            capacity = capacity * 2 + sizeof buffer + 1;
            source = resize(source, capacity);
        }
        memcpy(source + length, buffer, count);
        length += count;
    }
    if (ferror(stdin)) {
        free(source);
        return NULL;
    }
    if (!source)
        return copystr("");
    source[length] = 0;
    return source;
}

static char *executable(const char *arg) {
#ifdef __linux__
    char *self = realpath("/proc/self/exe", NULL);
    if (self)
        return self;
#endif
    if (strchr(arg, '/'))
        return realpath(arg, NULL);
    char *paths = copystr(getenv("PATH") ? getenv("PATH") : ""), *next = paths;
    char *result = NULL;
    while (next && !result) {
        char *part = next;
        next = strchr(next, ':');
        if (next)
            *next++ = 0;
        size_t size = strlen(part) + strlen(arg) + 3;
        char *path = mem(size);
        snprintf(path, size, "%s/%s", *part ? part : ".", arg);
        if (!access(path, X_OK))
            result = realpath(path, NULL);
        free(path);
    }
    free(paths);
    return result;
}

static char *tool_script(const char *root, const char *suffix) {
    size_t size = strlen(root) + strlen(suffix) + 1;
    char *path = mem(size);
    snprintf(path, size, "%s%s", root, suffix);
    if (!access(path, R_OK))
        return path;
    free(path);
    return NULL;
}

static int tools(int argc, char **argv) {
    char *binary = executable(argv[0]);
    if (!binary)
        die("cannot locate Arda executable");
    char *parent = copystr(binary), *script = NULL;
    for (int depth = 0; depth < 4; depth++) {
        char *slash = strrchr(parent, '/');
        if (!slash)
            break;
        *slash = 0;
        if (!depth && slash - parent >= 4 && !strcmp(slash - 4, "/bin")) {
            script = tool_script(parent, "/../libexec/arda/tools/arda_cli.py");
            if (script)
                break;
        }
        script = tool_script(parent, "/tools/arda_cli.py");
        if (script)
            break;
    }
    free(parent);
    if (!script) {
        free(binary);
        die("cannot locate the Arda developer tools; install the complete Arda prefix");
    }
    char **args = mem((size_t)(argc + 5) * sizeof *args);
    args[0] = "python3";
    args[1] = "-I";
    args[2] = "-B";
    args[3] = script;
    args[4] = binary;
    for (int i = 1; i < argc; i++)
        args[i + 4] = argv[i];
    execvp(args[0], args);
    perror("launch Arda tools with python3");
    free(args);
    free(script);
    free(binary);
    return 1;
}

static void interrupt_handler(int signal_number) {
    (void)signal_number;
    interrupted = 1;
}

static bool option_number(const char *arg, uint64_t max, uint64_t *value) {
    const char *text = strchr(arg, '=') + 1;
    char *end;
    errno = 0;
    uintmax_t parsed = strtoumax(text, &end, 10);
    if (*text < '0' || *text > '9' || *end || errno || !parsed || parsed > max) {
        fprintf(stderr, "invalid positive limit: %s\n", arg);
        return false;
    }
    *value = (uint64_t)parsed;
    return true;
}

static void help(void) {
    puts("Arda " ARDA_VERSION " | C11 bytecode VM\nusage: arda [--tokens|--bytecode] [--gc-stress] "
         "[--gc-stats] [--mathdoc=none|compact] file.arda\n       arda "
         "[--gc-stress] [--gc-stats] [--mathdoc=none|compact]  # REPL; blank "
         "line executes a block; :quit exits\n       arda --version\n"
         "commands: run repl check fmt test doc build profile bench explain slurm lock cache lsp "
         "debug kernel\n"
         "runtime options: --gc-profile --max-instructions=N --max-stack=N "
         "--max-frames=N --max-vm-bytes=N --interruptible --no-file-io\n"
         "--interruptible uses serial pointwise IR blocks for cancellation polling.");
}

/* Use the native runner when a file has no project manifest. Project
 * entry selection and locked dependency resolution stay in the project tool. */
static bool standalone_run(int argc, char **argv) {
    const char *file = NULL;
    bool literal = false;
    for (int i = 2; i < argc; i++) {
        const char *arg = argv[i];
        if (!literal && !strcmp(arg, "--")) {
            literal = true;
            continue;
        }
        if (!literal && arg[0] == '-') {
            if (arg[1] != '-' || !strncmp(arg, "--package-root=", 15) ||
                !strcmp(arg, "--workdir") || !strncmp(arg, "--workdir=", 10))
                return false;
            continue;
        }
        if (file)
            return false;
        file = arg;
    }
    if (!file)
        return false;
    char *path = realpath(file, NULL);
    if (!path)
        return false;
    struct stat info;
    bool standalone = !stat(path, &info) && S_ISREG(info.st_mode);
    size_t size = strlen(path) + sizeof "/arda.toml";
    char *manifest = mem(size);
    for (char *slash = strrchr(path, '/'); standalone && slash; slash = strrchr(path, '/')) {
        *slash = 0;
        snprintf(manifest, size, "%s/arda.toml", path);
        if (!stat(manifest, &info))
            standalone = !S_ISREG(info.st_mode);
        else if (errno != ENOENT && errno != ENOTDIR)
            standalone = false;
    }
    free(manifest);
    free(path);
    return standalone;
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--internal-standard-module")) {
        const char *source = embedded_module_source(argv[2]);
        if (source) {
            puts("embedded");
            fputs(source, stdout);
        } else
            puts(native_module_exists(argv[2]) ? "native" : "absent");
        return 0;
    }
    const char *commands[] = {"run", "fmt",    "test",  "build", "profile", "lock", "cache",
                              "lsp", "kernel", "debug", "bench", "explain", "slurm"};
    bool direct = argc > 1 && !strcmp(argv[1], "run") && standalone_run(argc, argv);
    if (argc > 1 && !direct)
        for (size_t i = 0; i < sizeof commands / sizeof *commands; i++)
            if (!strcmp(argv[1], commands[i]))
                return tools(argc, argv);
    int mode = RUN, stress = 0, stats = 0, start = direct ? 2 : 1;
    bool repl = false, json = false, literal = false, debug = false, wall = false;
    Debugger debugger = {0};
    CliProfile cli_profile = {.fd = -1};
    int breaks[DEBUG_BREAKPOINTS], nbreaks = 0;
    const char *source_name = NULL, *package_root = NULL;
    if (argc > 1 && !strcmp(argv[1], "repl")) {
        repl = true;
        start++;
    } else if (argc > 1 && !strcmp(argv[1], "check")) {
        mode = CHECK;
        start++;
    } else if (argc > 1 && !strcmp(argv[1], "doc")) {
        mode = DOC;
        start++;
    }
    bool profile_gc = false, interruptible = false, no_file_io = false;
    uint64_t instructions = 0, stack = ARDA_MAX_STACK, frames = ARDA_MAX_FRAMES;
    uint64_t bytes = SIZE_MAX;
    const char *path = NULL;
    for (int i = start; i < argc; i++) {
        if (literal || !strcmp(argv[i], "-")) {
            if (path)
                die("expected a single source file");
            path = argv[i];
            continue;
        }
        if (!strcmp(argv[i], "--")) {
            literal = true;
            continue;
        }
        if (!strcmp(argv[i], "--help")) {
            help();
            return 0;
        }
        if (!strcmp(argv[i], "--version")) {
            puts("Arda " ARDA_VERSION);
            return 0;
        }
        if (!strcmp(argv[i], "--tokens"))
            mode = TOKENS;
        else if (!strcmp(argv[i], "--bytecode"))
            mode = BYTECODE;
        else if (!strcmp(argv[i], "--tokens-json"))
            mode = TOKEN_JSON;
        else if (!strcmp(argv[i], "--json") && (mode == CHECK || mode == DOC))
            json = true;
        else if (!strncmp(argv[i], "--source-name=", 14))
            source_name = argv[i] + 14;
        else if (!strncmp(argv[i], "--package-root=", 15))
            package_root = argv[i] + 15;
        else if (!strncmp(argv[i], "--profile-fd=", 13)) {
            uint64_t descriptor;
            if (!option_number(argv[i], INT_MAX, &descriptor) || descriptor < 3 ||
                fcntl((int)descriptor, F_SETFD, FD_CLOEXEC) < 0)
                return 1;
            cli_profile.fd = (int)descriptor;
        } else if (!strcmp(argv[i], "--wall-profile"))
            wall = true;
        else if (!strcmp(argv[i], "--debug"))
            debug = true;
        else if (!strncmp(argv[i], "--break=", 8)) {
            uint64_t line;
            if (nbreaks == DEBUG_BREAKPOINTS || !option_number(argv[i], INT_MAX, &line))
                return 1;
            breaks[nbreaks++] = (int)line;
        } else if (!strcmp(argv[i], "--gc-stress"))
            stress = 1;
        else if (!strcmp(argv[i], "--gc-stats"))
            stats = 1;
        else if (!strcmp(argv[i], "--gc-profile"))
            profile_gc = true;
        else if (!strcmp(argv[i], "--no-file-io"))
            no_file_io = true;
        else if (!strcmp(argv[i], "--interruptible"))
            interruptible = true;
        else if (!strncmp(argv[i], "--max-instructions=", 19)) {
            if (!option_number(argv[i], UINT64_MAX, &instructions))
                return 1;
        } else if (!strncmp(argv[i], "--max-stack=", 12)) {
            if (!option_number(argv[i], ARDA_MAX_STACK, &stack))
                return 1;
        } else if (!strncmp(argv[i], "--max-frames=", 13)) {
            if (!option_number(argv[i], ARDA_MAX_FRAMES, &frames))
                return 1;
        } else if (!strncmp(argv[i], "--max-vm-bytes=", 15)) {
            if (!option_number(argv[i], SIZE_MAX, &bytes))
                return 1;
        } else if (!strcmp(argv[i], "--mathdoc=none"))
            mathir_set_enabled(0);
        else if (!strcmp(argv[i], "--mathdoc=compact"))
            mathir_set_enabled(1);
        else if (!path && argv[i][0] != '-')
            path = argv[i];
        else {
            help();
            return 1;
        }
    }
    if ((repl && path) || (mode != RUN && !path) ||
        ((debug || nbreaks) && (!path || !strcmp(path, "-")))) {
        help();
        return 1;
    }
    if (cli_profile.fd >= 0 && path && mode == RUN)
        cli_profile_start(&cli_profile);
    bool stdin_program = path && !strcmp(path, "-");
    char *canonical = path && !stdin_program ? realpath(path, NULL) : NULL;
    const char *location = canonical ? canonical : path;
    if (stdin_program)
        location = source_name ? source_name : "<stdin>";
    char *text = path ? (stdin_program ? stdin_source() : readfile(path)) : NULL;
    if (path && !text) {
        fprintf(stderr, "cannot read '%s'\n", path);
        free(canonical);
        return 1;
    }
    if (mode != RUN) {
        int status = source(NULL, text, location, mode, json);
        free(canonical);
        free(text);
        return status;
    }
    for (int i = 0; i < nbreaks; i++)
        if (!debugger_add(&debugger, location, breaks[i]))
            die("cannot add breakpoint");
    if (nbreaks)
        debugger.mode = DEBUG_CONTINUE;
    VM *v = mem(sizeof *v);
    vm_init(v, stress);
    v->mpi_allowed = path != NULL;
    v->package_root = package_root;
    v->debugger = debug || nbreaks ? &debugger : NULL;
    v->instruction_limit = instructions;
    v->no_file_io = no_file_io;
    v->stack_limit = (int)stack;
    v->frame_limit = (int)frames;
    v->vm_byte_limit = (size_t)bytes;
    GCProfile profile = {.peak_bytes = v->bytes};
    if (profile_gc || cli_profile.fd >= 0)
        v->gc_profile = &profile;
    MPIProfile mpi_profile = {0};
    if (cli_profile.fd >= 0)
        v->mpi_profile = &mpi_profile;
    if (interruptible) {
        struct sigaction action = {.sa_handler = interrupt_handler};
        sigemptyset(&action.sa_mask);
        if (sigaction(SIGINT, &action, NULL)) {
            perror("install interrupt handler");
            vm_destroy(v);
            free(v);
            free(text);
            free(canonical);
            debugger_clear(&debugger);
            return 1;
        }
        v->interrupted = &interrupted;
    }
    int status = 0;
    struct timespec before = {0};
    if (wall)
        clock_gettime(CLOCK_MONOTONIC, &before);
    if (path) {
        status = source(v, text, location, RUN, false);
    } else {
        puts("Arda " ARDA_VERSION " | blank line runs a block | :quit exits");
        char *line = NULL, *buf = NULL;
        size_t cap = 0, n = 0;
        int block = 0;
        while (1) {
            fputs(n ? "... " : "arda> ", stdout);
            fflush(stdout);
            ssize_t got = getline(&line, &cap, stdin);
            if (got < 0 && v->interrupted && interrupted && errno == EINTR) {
                clearerr(stdin);
                interrupted = 0;
                n = 0;
                block = 0;
                putchar('\n');
                continue;
            }
            if (got < 0) {
                if (n)
                    source(v, buf, "<repl>", RUN, false);
                break;
            }
            if (!n && (!strcmp(line, ":quit\n") || !strcmp(line, ":q\n")))
                break;
            if (n && (!strcmp(line, "\n") || !strcmp(line, "\r\n"))) {
                source(v, buf, "<repl>", RUN, false);
                n = 0;
                block = 0;
                continue;
            }
            if (!n && line[0] == '\n')
                continue;
            buf = resize(buf, n + (size_t)got + 1);
            memcpy(buf + n, line, (size_t)got + 1);
            n += (size_t)got;
            size_t k = (size_t)got;
            while (k && isspace((unsigned char)line[k - 1]))
                k--;
            if (k && line[k - 1] == ':')
                block = 1;
            if (!block) {
                source(v, buf, "<repl>", RUN, false);
                n = 0;
            }
        }
        free(buf);
        free(line);
    }
    if (stats) {
        gcfull(v);
        fprintf(stderr, "gc: objects=%zu bytes=%zu program_roots=%d cycles=%zu\n", v->live,
                v->bytes, v->np, v->cycles);
    }
    if (profile_gc)
        fprintf(stderr,
                "gc-profile: sweeps=%zu total_sweep_ns=%" PRIu64 " max_sweep_ns=%" PRIu64
                " max_objects=%zu peak_managed_bytes=%zu\n",
                profile.sweeps, profile.total_ns, profile.max_ns, profile.max_objects,
                profile.peak_bytes);
    if (wall) {
        struct timespec after = {0};
        clock_gettime(CLOCK_MONOTONIC, &after);
        double seconds = (double)(after.tv_sec - before.tv_sec) +
                         (double)(after.tv_nsec - before.tv_nsec) * 1e-9;
        fprintf(stderr, "profile: wall_seconds=%.9f\n", seconds);
    }
    int rank = 0, ranks = 0;
    double finalize_seconds = 0;
    struct timespec mpi_start = {0};
    if (cli_profile.fd >= 0 && mpi_profile_world(v, &rank, &ranks))
        clock_gettime(CLOCK_MONOTONIC, &mpi_start);
    status = mpi_shutdown(v, status);
    if (ranks > 0) {
        struct timespec end = {0};
        clock_gettime(CLOCK_MONOTONIC, &end);
        finalize_seconds = (double)(end.tv_sec - mpi_start.tv_sec) +
                           (double)(end.tv_nsec - mpi_start.tv_nsec) * 1e-9;
    }
    if (cli_profile.fd >= 0 &&
        !cli_profile_finish(&cli_profile, v, &profile, status, rank, ranks, finalize_seconds)) {
        perror("write Arda profile");
        status = 1;
    }
    vm_destroy(v);
    free(v);
    free(text);
    free(canonical);
    debugger_clear(&debugger);
    return status;
}
