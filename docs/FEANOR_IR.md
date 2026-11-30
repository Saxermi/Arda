# Fëanor numerical IR and scheduling

Arda 0.24.0 adds an explicit path for compiling a verified region of numerical code. Arda 0.24.1 optimizes and schedules that region for the existing portable C kernels.

## 0.24.0 Typed numerical regions

```arda
import ir
import tensor

def step(a,b,c):
    return c+a*b

let a = tensor.array([1.0,2.0,3.0],"float64")
let b = tensor.array([2.0,3.0,4.0],"float64")
let c = tensor.array([0.5,0.5,0.5],"float64")
let plan = ir.compile(step,[a,b,c],{"workspace_bytes":0})
print(ir.inspect(plan)["plan"]["kernel"])      # fused
print(tensor.tolist(ir.execute(plan)))        # [2.5, 6.5, 12.5]
```

- `ir.compile(function, inputs[, options])` projects the function's compiler-owned MathIR into a bounded typed DAG. It checks operand order, argument types, shapes, purity and the result before lowering. `ir.execute(plan)` evaluates the plan and returns a new Float64 tensor. `ir.inspect(plan)` reports shape, dtype, operation counts, buffer sharing and the underlying kernel plan.
- The initial subset is straight-line `+`, `-`, `*`, `/` and unary minus over same-shape Float64 tensors with scalar literals. It supports local bindings, lambda expressions and terminal native `tensor.matmul` between two rank-two parameters or their local aliases. Plans can read strided and mapped inputs. Loops, custom calls, indexing, assignment, captured numerical values, tensor-to-tensor broadcasting and scalar or identity results are outside this subset. Arda reports unsupported regions at compile time. The CLI needs MathIR enabled, which is the default.
- A plan retains the function and the concrete operands. Input pairs sharing buffers appear in `shared_buffer_pairs`. Input writes through any alias and rebinding of the resolved native contraction invalidate the plan. Build a new plan to use new operands. Keep mapped backing files stable while a plan uses them.
- Type and shape errors in unused operations are checked before elimination. Integer literal intermediates preserve the checked Int64 operations of the interpreter. Clearing unused pure computations may remove their allocation and floating-point exception flags.

### Native TeX to MathML

`getMathML()` uses the native descriptor's curated MathML when present. The checked-in fallback expands the 18 distinct literal level-zero TeX formulas in the native registry to presentation MathML. The table takes 5,771 bytes as a C header. In a portable GCC build, the allocated text and data reported by `size` for `mathdoc.o` grew by 5,164 bytes. The runtime still reads its built-in metadata, including structural rendering of user MathIR. The generator reads project-controlled formulas and omits unsupported conversions with a diagnostic.

Install `latex2mathml==3.81.1` in a development environment to update or verify the table. The normal C build and the generated input consistency check work without the Python package. [Upstream release](https://pypi.org/project/latex2mathml/3.81.1/)

```sh
python3 -m pip install latex2mathml==3.81.1
make generate-mathml
make check-mathml
make check-generated
```

## 0.24.1 Optimization and workspace

- The planner folds finite scalar Float64 expressions and reuses identical ordered subexpressions. It prunes unused pure nodes and reuses temporary slots according to last use. The operation counters describe source arithmetic, folds, duplicates, dead operations after folding and common-subexpression elimination, and the live arithmetic DAG.
- The loop fusion kernels evaluate either `a*b+c` or `c+a*b` in one pass. They keep multiplication and addition separate. General pointwise expressions use the existing tiled or whole-array DAG schedule. A contraction tiles the three matrix dimensions and can pack the right-hand tile when its columns are strided. With insufficient space for packing, it reads the original strides.
- `workspace_bytes` caps the selected kernel's transient numerical scratch. The output buffer, input storage, planner metadata, cached workspace and process RSS have separate accounting. The existing global tensor memory budget still applies. Use `plan` for ACE pointwise options such as `block_elements`, or `block` for the contraction tile.
- `optimize: false` keeps Float64 scalar expressions and repeated arithmetic in the DAG, disables fusion and leaves contraction inputs directly strided. Verification, checked Int64 literal evaluation and dead code removal still apply. It provides a baseline with the same explicit plan interface.
- The strict path requires round-to-nearest, preserves operand order and the contraction's order of accumulation, and uses no FMA or reassociation. The numerical equivalence contract covers finite values, signed zeros and the classification of infinities and NaNs. Host floating-point exception flags, traps and NaN payload details are outside this contract.

### Provenance and scope

IR projection and verification are in `src/mathir.c` and `src/numeric_ir.c`. Pointwise scheduling reuses `src/lazy_graph.c`. Matrix tiles use `src/compute_plan.c` and `src/compute_ops.c`. For a pointwise DAG with \(n\) elements and \(k\) live operations, execution does \(O(nk)\) work and needs up to one block per live temporary slot. Ordered multiplication of an \(m\times k\) and \(k\times n\) matrix does \(O(mnk)\) work with at most one packed right-hand tile, plus the result. The small bounded compile-time DAG uses a linear scan of earlier nodes for common-subexpression elimination.

A verified, kernel-independent region follows the separation described by Lattner et al. and the structured scheduling principles documented in MLIR Linalg. Arda implements its own C projection and reuses its existing kernels. Whole-graph layout selection can optimize conversions across multiple operators. The 2026 preprint by Eisenhofer et al. formalizes that problem and reports sensitivity to the cost model on accelerator workloads. This milestone makes a local decision from input strides and the caller's memory bound for one contraction. JIT and AOT build on this contract in 0.24.2. [MLIR paper](https://doi.org/10.1109/cgo51591.2021.9370308) · [MLIR Linalg](https://mlir.llvm.org/docs/Dialects/Linalg/) · [Layout selection preprint](https://arxiv.org/abs/2608.21555)

### Cloud validation

The independent reference uses NumPy 2.3.5 with a fixed seed. Both ordered pointwise fusion recipes and the optimized and baseline DAGs match all 1,457 Float64 elements bit for bit per case, including signed zeros and an FMA-sensitive cancellation. A `31 × 47` by `47 × 17` product with negative input strides is bitwise identical at 0, 64 and 8,192 bytes of allowed scratch. Its maximum absolute difference from NumPy is `7.11e-15` over 527 outputs. The C embedding check also verified the rounding-mode guard at compile and execute time and restoration of exception flags after constant folding.

The test matrix uses portable GCC, Clang 19, GCC with libffi, libffi with AddressSanitizer and UndefinedBehaviorSanitizer, OpenMP, OpenBLAS with LAPACK, AArch64 under QEMU, and Open MPI 5.0.7 with and without AddressSanitizer and UndefinedBehaviorSanitizer. Each build runs the 364-test runtime suite, both C host linkage tests and the numerical reference suite. The reference suite runs 103 tests in the LAPACK build and 91 in the other builds with 12 LAPACK-dependent skips. The Python interop suite runs five tests each with portable GCC, Clang, OpenMP, OpenBLAS/LAPACK and libffi. Open MPI also passes nine single-host MPI tests with 1, 2 and 4 ranks in both builds. Leak detection is disabled for the multi-rank sanitizer run. The individual runtime and reference suites use leak detection. Multi-node measurements and physical-owner hardware acceptance remain scheduled in the roadmap. [Reference tests](../tests/reference_numeric_ir.py) · [Runtime tests](../tests/test_numeric_ir.py) · [Hardware matrix](../ROADMAP.md#physische-laptop-tests-vor-10)

### Performance

Cloud Linux x86-64, Xeon Platinum 8573C, one pinned logical CPU and a two-CPU
cgroup quota. The portable Arda builds use GCC 14.2 with `-O2`. Every case
uses 1,048,576 Float64 elements in contiguous inputs and checks its output sum.
For each case, the table reports the median of three process medians. Each
process has two warmups and 31 timed executions. Input allocation, output
verification, explicit GC and plan construction are outside the execution
timer. Result allocation is inside. Peak RSS is the maximum over the three
processes, including their runtimes and data.

| Workload | Path | Execution | Plan | Kernel workspace | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| `c+a*b` | Arda 0.23.4, direct | 65.443 ms | — | — | 43,124 KiB |
| `c+a*b` | Arda 0.23.4, ACE tiled | 1.639 ms | 0.82 µs | 64 KiB | 34,888 KiB |
| `c+a*b` | Arda 0.24.1, IR fused | 1.436 ms | 0.84 µs | 0 bytes | 34,920 KiB |
| `c+a*b` | NumPy 2.3.5 | 1.552 ms | — | — | 55,132 KiB |
| `(a*b+a*b)+(1.5*4.0)` | Arda 0.24.1, baseline IR | 3.656 ms | 1.36 µs | 256 KiB | 34,932 KiB |
| `(a*b+a*b)+(1.5*4.0)` | Arda 0.24.1, optimized IR | 2.237 ms | 1.21 µs | 128 KiB | 34,876 KiB |

Right-hand fusion cuts the tiled ACE execution time by 12% in this test and
removes its scratch tile. The repeated-product case cuts execution time by 39%
and halves kernel workspace. The process RSS measurements for the ACE and IR
cases are close. The timing results apply to the two pointwise workloads in the table.
The contraction results above measure numerical accuracy. [Benchmark harness](../benchmarks/feanor_ir.py)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 benchmarks/feanor_ir.py ace --arda /path/to/arda-0.23.4 --samples 31
python3 benchmarks/feanor_ir.py ir --samples 31
python3 benchmarks/feanor_ir.py unoptimized --samples 31
python3 benchmarks/feanor_ir.py reuse --samples 31
python3 benchmarks/feanor_ir.py numpy --samples 31
```

## 0.24.2 Experimental LLVM JIT and AOT

Build with LLVM 19 development headers and the shared LLVM library. The
portable build runs the same verified graph with its native C kernels.

```sh
make LLVM=1 LLVM_CONFIG=llvm-config-19
```

```arda
import ir
import tensor

def step(a,b,c):
    return c+a*b

let a = tensor.zeros([65539],"float64")+2.0
let b = tensor.zeros([65539],"float64")+3.0
let c = tensor.zeros([65539],"float64")+4.0
let plan = ir.compile(step,[a,b,c],{"engine":"jit","workspace_bytes":0})
let report = ir.run(plan)
print(report["engine"],tensor.at(report["value"],[65538]))
print(ir.cache()["charged_bytes"])
```

- JIT accepts optimized, packed Float64 pointwise graphs with at least 4,096 elements and two live arithmetic operations. These are eligibility heuristics. The actual cost and benefit depend on workload and reuse. Compilation happens on the first eligible execution. Verified layout, shared-buffer version, binding, and floating-point checks apply before execution. Setting `engine: "jit"` opts in.
- On ineligible workloads, unavailable LLVM, active VM instruction or managed-byte limits, and backend or cache failures, `ir.execute` uses the verified C schedule. Set `fallback: "bytecode"` to use the original function as the fallback when requesting JIT with default scheduling and no explicit workspace cap. Input version and native binding guard errors still apply. `ir.run` reports the actual graph or JIT backend and keeps its portable fallback in the report.
- `ir.cache([limit_bytes])` reports a VM-local least-recently-used cache with at most 16 entries and a default 1 MiB charge budget. Charges conservatively include the generated object, section sizes and page allowances. The LLVM library, compiler work memory and VM metadata have separate accounting. Setting the limit to zero releases the engine and its executable mappings. Evicting a kernel leaves its Arda IR plan valid. ORC owns executable memory and uses the SectionMemoryManager write-to-execute transition.
- `ir.aot(plan,path)` atomically emits a native relocatable object for a packed Float64 pointwise plan in an LLVM build. It generates a generic kernel for the current target architecture. A C caller links the object and calls `arda_ir_kernel_v1` with a pointer table ordered like the numerical function's arguments, aligned contiguous arrays of at least `n` doubles, and a distinct output buffer. Input arrays may alias one another. The caller supplies round-to-nearest and the input and output storage. File access follows the VM's host policy.

```c
#include <stddef.h>

void arda_ir_kernel_v1(size_t n, const double *const *inputs, double *output);
```

JIT and AOT lower only verified arithmetic from the same normalized graph.
LLVM target optimizations operate with ordinary Float64 addition,
multiplication and division without reassociation or FMA flags. ORC
materializes the JIT object in memory and its resource tracker releases the
code. The source-level IR and C paths remain usable in portable builds.
The recent Ř study measured startup costs from runtime type feedback. Arda
uses concrete tensor arguments supplied by the caller, with a static
eligibility guard and explicit cold and warm measurements. [LLVM ORC design](https://llvm.org/docs/ORCv2.html) · [LLVM 19 source](https://github.com/llvm/llvm-project/tree/llvmorg-19.1.7/llvm) · [Krynski et al., ECOOP 2026](https://doi.org/10.4230/LIPIcs.ECOOP.2026.16)

## 0.24.3 Symbolic algebra and parallel schedules

`sym.simplify(f[, options])` and `sym.diff(f,parameter[, options])` return
symbolic expressions for pure scalar arithmetic, `sin`, `cos` and
`sqrt`. Use `sym.inspect(expr)` for TeX, parameters, assumptions and
rewrite counts, and `sym.evaluate(expr,arguments)` for a finite Float64
real evaluation. Symbolic expressions keep their own MathIR nodes.
Numerical scheduling retains its strict Float64 contract.

```arda
import sym

def ratio(x):
    return (x/x+0)*1

let simplified = sym.simplify(ratio,{"assume":{"x":"positive"}})
print(sym.inspect(simplified)["tex"],sym.evaluate(simplified,[3.0]))
print(sym.evaluate(sym.diff(ratio,"x"),[3.0]))
```

The simplifier uses local identities and needs a `nonzero` or `positive`
assumption to replace a parameter divided by itself. Evaluation enforces
these assumptions and validates the original reachable expression, so
cancelling a quotient or producing a zero derivative preserves its domain
checks. Real division needs a nonzero denominator. Square roots require
nonnegative values for evaluation and strictly positive values for the
derivative path. Symbolic evaluation checks the original native bindings.
The option `budget` limits simplification rewrites or differentiation
steps to 0–256. Both paths have a 128-node graph bound and bounded rendering.

An `OPENMP=1` build can use `ir.compile(f,inputs,{"threads":2})` for
independent heap-backed pointwise blocks. The existing graph plan chooses
block size. The runtime caps the team by the number of blocks, the CPU and
VM team limits, and all workers' combined workspace. Each worker owns
its scratch and disjoint output ranges. The team joins before
`ir.execute` or `ir.run` returns. Use `mpi.barrier(comm)` explicitly for
rank synchronization. Communication stays in the MPI program. Contractions
use the existing native compute thread policy.

`ir.run(plan)` returns actual engine, thread count, reserved scratch and
an `optimized` or `baseline` label. `ir.run(plan,max_events)` takes the
portable serial pointwise schedule and labels the run `traced`. Trace
events identify block starts and lengths. The JIT runs serially.
[OpenMP worksharing loop](https://www.openmp.org/spec-html/5.2/openmpse66.html)

## 0.24 Cloud acceptance

The 0.24.3 suite covers nine local builds. The LLVM, LLVM plus OpenMP, and
LLVM plus OpenMP with AddressSanitizer and UndefinedBehaviorSanitizer
configurations pass all 368 runtime tests. The other configurations
run 367 and skip the LLVM-specific AOT test. These are portable GCC,
Clang, libffi, OpenBLAS with LAPACK, AArch64 under QEMU, and Open MPI with
OpenMP. Each build also passes the static and shared C host test. The Python
adapter passes five tests each with portable GCC, LLVM, LLVM plus OpenMP,
Clang, libffi and OpenBLAS. The reference suite passes all 104 tests with
LAPACK. The other configurations pass 92 and skip 12 LAPACK cases.

The seeded NumPy check compares bytecode, serial IR, OpenMP and LLVM JIT
bit for bit on 65,539 Float64 elements, with signed zeros and an
FMA-sensitive cancellation case. The AOT test links an emitted object with C
and verifies both edge cases, a zero-length call and host file permission
checks. Symbolic tests cover nonzero assumptions, square-root boundaries,
retention after collection, rebound builtins and exhausted rewrite budgets.
A cloud embedding probe observed an anonymous read-execute mapping after
JIT materialization and confirmed its removal when the cache was cleared.
Two independent host VMs also compiled and released code concurrently.
Sanitizers cover the C runtime and its LLVM integration. The generated
machine code is also exercised by the numerical and guard tests.
[Backend tests](../tests/test_feanor_backends.py) · [NumPy references](../tests/reference_numeric_ir.py)

The ten MPI tests pass with 1, 2 and 4 ranks on one cloud host. The
new test calls an explicit MPI barrier after an IR region and validates
the reduced result. The physical-owner checks are scheduled for the
pre-1.0 hardware acceptance. [MPI tests](../tests/mpi_local.py) · [Hardware matrix](../ROADMAP.md#physische-laptop-tests-vor-10)

Pointwise IR runs serially under `arda --interruptible` so the VM can
poll for cancellation between bounded blocks. This policy applies from the
start of the run. For example, a two-worker request still appears as
`requested_threads=2` in `ir.inspect`, together with
`thread_policy="serial_interruptible"`. `ir.run` reports the same reason
and the observed one-worker team. A trace reports `serial_trace` and one
worker. Ordinary pointwise runs report `pointwise` and may use the
requested OpenMP team subject to kernel and workspace limits. Contractions
report `compute_plan` and use the underlying plan's policy. An external
CBLAS team's unobservable size is reported as `mun`.

### Cold and warm native execution

Same CPU, sizes and timing protocol as the 0.24.1 measurements above.
These runs use the combined GCC 14.2, LLVM 19.1.7 and OpenMP build. The
single-threaded cases are pinned to one logical CPU. The two OpenMP
threads use two distinct cores under the same two-CPU quota. The first
reported execution includes native compilation and materialization for
JIT or first team startup for OpenMP. Plan construction is measured
separately. A dash denotes a measurement omitted by the benchmark.

| Workload | Path | Plan | First execution | Warm execution | Kernel workspace | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `c+a*b` | IR fused | 0.95 µs | — | 1.371 ms | 0 bytes | 60,304 KiB |
| `c+a*b` | JIT | 1.13 µs | 17.078 ms | 1.424 ms | 0 bytes | 73,488 KiB |
| `(a*b+a*b)+(1.5*4.0)` | IR tiled | 1.29 µs | — | 2.205 ms | 128 KiB | 60,208 KiB |
| `(a*b+a*b)+(1.5*4.0)` | JIT | 1.43 µs | 16.130 ms | 1.168 ms | 0 bytes | 73,864 KiB |
| `(a*b+a*b)+(1.5*4.0)` | IR tiled, two threads | 1.42 µs | 3.867 ms | 2.003 ms | 256 KiB | 60,168 KiB |

A separate timing probe around the LLVM C API measured median LLVM
optimization plus object emission at 9.60 ms for `c+a*b` and 9.95 ms
for the repeated-product expression. The ORC lookup and materialization
accounted for another 0.20 ms and 0.14 ms respectively. The complete first
execution includes other setup and result allocation.

The serial fused kernel has the lowest measured time for `c+a*b`.
JIT cuts warm execution time by 47% for the repeated-product case.
Its measured startup cost amortizes after roughly 15 executions in
this workload. Two OpenMP threads cut warm execution time by 9% for
that case while reserving twice the scratch. These measurements support
keeping native compilation and parallel scheduling opt-in. [Benchmark harness](../benchmarks/feanor_ir.py)

```sh
export OMP_THREAD_LIMIT=2 OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE
python3 benchmarks/feanor_ir.py ir --samples 31
python3 benchmarks/feanor_ir.py jit --samples 31
python3 benchmarks/feanor_ir.py reuse --samples 31
python3 benchmarks/feanor_ir.py jit_reuse --samples 31
python3 benchmarks/feanor_ir.py parallel_reuse --samples 31
```
