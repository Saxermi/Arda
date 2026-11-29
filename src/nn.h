#ifndef ARDA_NN_H
#define ARDA_NN_H

#include "autodiff.h"

#define NN_BASE 3500

Obj *nn_module(VM *v);
Val nn_call(VM *v, int id, int argc, Val *args);
TypedTensor nn_tensor(VM *v, Val value);
bool nn_patch_source(const TypedTensor *x, const int *axes, size_t index, size_t *source);
bool nn_patch_window(const TypedTensor *x, const int *axes, size_t row, int ky, int kx,
                     size_t *source);
Val nn_sgd(VM *v, Val parameters, Val gradients, Val rate);
Val nn_adam(VM *v, Val parameters, Val gradients, Val state, Val options, bool decoupled);
Val nn_save(VM *v, Val path, Val parameters, Val state, Val limit);
Val nn_load(VM *v, Val path, Val limit);
Val nn_map_state(VM *v, Val path, Val limit);
Val nn_sgd_stream(VM *v, Val *args);
Val nn_adam_stream(VM *v, Val *args, bool decoupled);

#endif
