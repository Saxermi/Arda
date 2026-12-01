/* Minimal Linux wait4 adapter for repository benchmark calls to time -f %M. */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 6 || strcmp(argv[1], "-f") || strcmp(argv[2], "%M") ||
        strcmp(argv[3], "-o")) {
        fputs("usage: time -f %M -o FILE COMMAND ...\n", stderr);
        return 2;
    }
    pid_t child = fork();
    if (child < 0) {
        perror("fork");
        return 2;
    }
    if (!child) {
        execvp(argv[5], argv + 5);
        perror("execvp");
        _exit(127);
    }
    struct rusage usage;
    int status;
    pid_t completed;
    do {
        completed = wait4(child, &status, 0, &usage);
    } while (completed < 0 && errno == EINTR);
    if (completed < 0) {
        perror("wait4");
        return 2;
    }
    FILE *result = fopen(argv[4], "w");
    if (!result) {
        perror("fopen");
        return 2;
    }
    int written = fprintf(result, "%ld\n", usage.ru_maxrss);
    if (fclose(result) || written < 0) {
        perror("write RSS");
        return 2;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
