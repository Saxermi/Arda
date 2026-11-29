#ifndef ARDA_DEBUG_H
#define ARDA_DEBUG_H
#include "arda.h"

enum { DEBUG_BREAKPOINTS = 64 };
typedef struct Debugger {
    struct {
        char *path;
        int line;
    } points[DEBUG_BREAKPOINTS];
    int count, depth, last_line, last_depth;
    const Proto *last_proto;
    enum { DEBUG_STEP, DEBUG_CONTINUE, DEBUG_NEXT, DEBUG_OUT } mode;
} Debugger;

bool debugger_add(Debugger *debugger, const char *path, int line);
void debugger_clear(Debugger *debugger);
bool debugger_visit(VM *vm, Frame *frame);
#endif
