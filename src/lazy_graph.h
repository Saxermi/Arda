#ifndef ARDA_LAZY_GRAPH_H
#define ARDA_LAZY_GRAPH_H

#include "arda.h"

#define LAZY_BASE 2700

Obj *lazy_module(VM *v);
Val lazy_call(VM *v, int id, int argc, Val *args);
Val graph_plan(VM *v, Val root, Val options);
Val graph_plan_ir(VM *v, Val root, Val options, size_t workspace_limit, bool optimize);
Val graph_input(VM *v, Val value);
Val graph_literal(VM *v, Val shape_input, double value);
Val graph_arithmetic(VM *v, Op op, Val lhs, Val rhs, bool tensor_value);
Val graph_steps(VM *v, Val plan);
Val graph_explain(VM *v, Val plan);
Val graph_execute(VM *v, Val plan, int trace_limit);
Val graph_execute_ir(VM *v, Val plan, int requested, size_t cap, int *team, size_t *workspace);
Val graph_make_run(VM *v, Obj *report, const char *algorithm);
Val graph_run_info(VM *v, Val run);
const char *graph_run_algorithm(Val run);
void graph_trace_object(VM *v, Obj *object);
void graph_release_object(Obj *object);

#endif
