#ifndef ARDA_DEVICE_H
#define ARDA_DEVICE_H

#include "arda.h"

#define DEVICE_BASE 3300

const char *device_name(int id);
Obj *device_module(VM *v);
Val device_call(VM *v, int id, int argc, Val *args);
void device_mark_roots(VM *v);
void device_trace(VM *v, Obj *object);
void device_release(VM *v, Obj *object);
void device_drain(VM *v);
void device_destroy(VM *v);

#endif
