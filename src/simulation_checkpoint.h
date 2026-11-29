#ifndef ARDA_SIMULATION_CHECKPOINT_H
#define ARDA_SIMULATION_CHECKPOINT_H

#include "arda.h"

enum { CHECKPOINT_WORDS = 16 };
typedef enum { CHECKPOINT_RK45 = 1, CHECKPOINT_HEAT, CHECKPOINT_NN } CheckpointKind;

uint64_t checkpoint_real(VM *v, Val value);
double checkpoint_double(uint64_t word);
Val checkpoint_save_state(VM *v, Val path, CheckpointKind kind, Val state,
                          const uint64_t words[CHECKPOINT_WORDS], Val budget);
Val checkpoint_load_state(VM *v, Val path, CheckpointKind kind, uint64_t words[CHECKPOINT_WORDS]);
Val checkpoint_load_bounded(VM *v, Val path, CheckpointKind kind, uint64_t words[CHECKPOINT_WORDS],
                            Val budget);
bool checkpoint_payload_fits_budget(size_t bytes, Val budget);
int checkpoint_publish_nn(const char *path, size_t length, const uint64_t words[CHECKPOINT_WORDS],
                          bool (*writer)(int, size_t, const void *), const void *context);
Val checkpoint_map_nn(VM *v, Val path, uint64_t words[CHECKPOINT_WORDS], Val budget);
Obj *checkpoint_module(VM *v);
Val checkpoint_call(VM *v, int id, int argc, Val *args);

#endif
