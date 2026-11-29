#ifndef ARDA_EXPERIMENT_H
#define ARDA_EXPERIMENT_H

#include "arda.h"

#define EXPERIMENT_BASE 2600
Val experiment_call(VM *v, int id, int argc, Val *args);
Val experiment_manifest(VM *v, Val inputs);
Val experiment_reproduce(VM *v, Val manifest, Val paths);
Obj *experiment_module(VM *v);

#endif
