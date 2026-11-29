#ifndef ARDA_DIST_H
#define ARDA_DIST_H

#include "arda.h"

#define DIST_BASE 3400

const char *dist_name(int id);
Obj *dist_module(VM *v);
Val dist_call(VM *v, int id, int argc, Val *args);
void dist_trace(VM *v, Obj *object);

#endif
