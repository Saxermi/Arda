# Arda 0.28 validation

*Development codename: Mandos*

This report tracks the implementation of 0.28.0 and 0.28.1. Validation
runs locally using separate build configurations. The hardware matrix
covers physical laptop work during final pre-1.0 acceptance.
[Roadmap](../ROADMAP.md#arda-028--scientific-and-performance-validation)

## 0.28.0 — Platform and runtime audit

Use distinct build directories when changing compiler or options. With
the corresponding compiler and libraries installed, the native checks
run as follows. Set OpenBLAS to one thread for numerical reference runs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
make -j2 BUILD=build/mandos-gcc CC=gcc all test test-reference
make -j2 BUILD=build/mandos-clang CC=clang all test test-reference
make -j2 BUILD=build/mandos-blas BLAS=1 LAPACK=1 all test test-reference
make -j2 BUILD=build/mandos-openmp OPENMP=1 VECMATH=1 all test test-reference
make -j2 BUILD=build/mandos-sanitize sanitize
make format-check check-generated check-mathml
```

Cross-compile the portable binary with an AArch64 compiler and pass a
wrapper that runs it via QEMU as `ARDA_BIN`. The host Python process
supplies the independent references. The emulated run can check
arithmetic and file interchange. Use native targets for performance
measurements and for process-launch features that require a native
Python environment.

The cloud runs used Debian 13 on an Intel Xeon Platinum 8573C, with a
two-CPU quota and 8 GiB RAM. The OpenMP and vector-math build reported
SSE2 and AVX2, and the emulated AArch64 binary reported NEON.

| Build | Regressions | Numerical references |
| --- | ---: | ---: |
| x86-64 GCC 14.2 portable | 407 passed, 2 optional skips | 114 passed, 12 LAPACK skips |
| x86-64 Clang 19.1.7 portable | 407 passed, 2 optional skips | 114 passed, 12 LAPACK skips |
| x86-64 GCC with OpenBLAS/LAPACK | 407 passed, 2 optional skips | 126 passed |
| x86-64 GCC with OpenMP and vector math | 407 passed, 2 optional skips | 114 passed, 12 LAPACK skips |
| x86-64 GCC ASan/UBSan/LSan | 406 passed, 3 optional skips | 114 passed, 12 LAPACK skips |
| AArch64 GCC cross-build, QEMU 10.0.13 | 67 selected tests passed | 114 passed, 12 LAPACK skips |

The AArch64 regression subset covered the interpreter, typed tensors,
tensor files, sparse operations and compute controls. Host ABI and Python
interop, formatting, generated sources and native MathML also passed on
the x86-64 cloud host.

### Seeded input checks and GC stress

```sh
make fuzz
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
    make SANITIZE=1 FUZZ_SEED=20261129 FUZZ_CASES=160 fuzz
```

`FUZZ_CASES` counts cases per family. Each case derives its inputs from
the seed, family and index. The runner prints those fields on failure.
It generates bounded source and data fixtures in a temporary directory
and imposes a subprocess deadline. The runtime cases also enable GC
stress and bound instructions and VM memory.

| Family | Checks |
| --- | --- |
| Lexer | Unicode identifiers, exact numeric tokens, comments, interpolation and rejection of incomplete strings |
| Parser | Indented functions, nested expressions, LF/CRLF and a diagnostic when a closing delimiter is missing |
| Sparse | Matrix Market parsing, duplicate coordinates and integer-reference matrix-vector products, with rejection of invalid indices |
| Files | Exact Int64 round trips and rejection of truncated or extended tensor files |
| Tensor shapes | Rank and dimensions, empty arrays, reshaping, invalid ranks and memory-budget rejection |

These generators check targeted contracts against a reproducible input
sequence. Coverage-guided instrumentation would explore additional
frontend and file-handling paths. The same seed passed 240 cases on the
portable build, 800 under ASan/UBSan/LSan and 80 on emulated AArch64.
[Seeded runner](../tests/fuzz_mandos.py)

### Thread checks

Run [the threaded workload](../tests/race_mandos.arda) in a temporary
directory. It compares the pthread prefetch pipeline with serial
streaming, checks workspace release, and checks a two-thread packed
matrix product against an analytical sum when OpenMP is available.

GCC ThreadSanitizer checked the pthread prefetch workload. With GNU
OpenMP, it flagged fork/join boundaries in the Arda workload and in a
synchronized standalone control. Clang 19 ThreadSanitizer with LLVM
OpenMP and Archer passed the synchronized control and the full Arda
workload. It detected a race in a deliberately unsynchronized standalone
control. The Arda run used GC stress, eight prefetch iterations and four
two-thread matrix products.
[LLVM Archer documentation](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/openmp/tools/archer/README.md)

```sh
repo=$PWD
make -j2 BUILD=build/mandos-archer CC=clang OPENMP=1 \
    CFLAGS='-std=c11 -O1 -g -Wall -Wextra -Wpedantic -fsanitize=thread -fno-omit-frame-pointer -fno-pie' \
    LDFLAGS='-fsanitize=thread -no-pie' arda
scratch=$(mktemp -d)
(
    cd "$scratch"
    OMP_NUM_THREADS=2 TSAN_OPTIONS=halt_on_error=1:ignore_noninstrumented_modules=1 \
        "$repo/build/mandos-archer/arda" --gc-stress "$repo/tests/race_mandos.arda"
)
```

The race check requires LLVM's OpenMP and Archer packages. If the
runtime needs an explicit tool path, set `OMP_TOOL_LIBRARIES` to the
installed `libarcher.so` before running it. Native AArch64 validation,
broader fuzz coverage and additional threaded workloads remain follow-up
work for the platform audit.

## 0.28.1 — Numerical references

```sh
make test-reference
ARDA_BIN="$PWD/arda" python3 -m unittest discover -s tests -p 'reference_mandos.py' -v
```

The new cases exercise normal Arda entry points under GC stress. Arda
writes Float64 tensors to files for the Python reference to read at
full precision. Each case checks the expected payload length and
finiteness. Fixed NumPy seeds specify the random inputs, and the
acceptance tolerances follow the numerical contract of each problem.

| Case | Acceptance check | Portable build observation |
| --- | --- | --- |
| Dense LU | Infinity-norm backward error from 64-digit decimal arithmetic on the binary inputs. Bound the solution difference by the estimated condition number and machine epsilon. | Seeded system backward error `1.00e-16`. Hilbert system with condition number `3.39e10` gave backward error `3.09e-18` and relative solution difference `1.39e-8`. |
| Singular LU | Reject a rank-deficient system and continue solving in the same VM. | The subsequent diagonal solve produced `[3, 5]`. |
| Sparse CG | Check the iteration cap, converged state, recomputed residual and the known solution. | Residual dropped from `0.309` after one iteration to `4.33e-13` after 21. |
| Time integration and heat | Compare RK4 exponential decay and a Dirichlet heat mode with their analytical solutions. | Observed RK4 orders `4.08` and `4.04`. Heat orders `2.03` and `2.00`. |
| Tensor AD | Compare the gradient of a coupled nonlinear objective with a closed-form NumPy gradient and central differences. | Largest finite-difference discrepancy `1.80e-10`. |
| Mixed precision | Use a Float32 factor and check the Float64 residual against the pure Float32 solve. | Normwise backward error fell from `4.17e-9` to `2.36e-18`. |
| Q4 and Q8 | Check the rounding bound by block, the decoded product and the propagated quantization error. | Weight RMSE was `0.08997` for Q4 and `0.004835` for Q8 on the seeded matrix. |

[Full-precision reference suite](../tests/reference_mandos.py)

## 0.28.2 — Performance benchmark matrix

The cloud comparison ran on the Xeon Platinum 8573C described above,
using GCC 14.2 `-O2`, one pinned logical CPU and one library thread.
The main references were NumPy 2.3.5 and SciPy 1.17.0. The launcher
records build flags, the Arda binary digest, the CPU quota, memory
limit, NumPy BLAS configuration and the exact fixture seed.

```sh
python3 benchmarks/mandos_performance.py --arda ./arda --size 512 --seconds 4
python3 benchmarks/cpu_baseline.py --arda arda=./arda --sizes 128 512 1024 --rounds 5 --interleave
python3 benchmarks/poisson_aule.py --arda ./arda --sizes 16 32 --methods cg multigrid scipy
python3 benchmarks/beyond_ram_release.py --arda ./arda --mib 160 --warm-runs 4
```

The sustained GEMM uses identical memory-mapped inputs, new output
arrays and an exactly representable Float64 fixture. Each backend warms
up once before the timed loop. Binary outputs are compared elementwise.
Startup, loading and final export are included in process time and
excluded from the loop timer. When Linux exposes readable RAPL counters,
the runner reports package energy over the process interval. That energy
includes concurrent package activity. The counter difference admits
one wrap per interval. Use a shorter interval on platforms where the
counter can wrap more than once.

| Workload | Arda | Independent reference |
| --- | ---: | ---: |
| 512×512 Float64 GEMM, four-second loop | OpenBLAS build 75.35 GFLOP/s, 15,788 KiB peak RSS | NumPy 78.68 GFLOP/s, 36,236 KiB peak RSS |
| 512×512 GEMM, five interleaved samples | Portable 9.58 ms, OpenBLAS 3.54 ms | NumPy 3.68 ms |
| 1024×1024 GEMM, five interleaved samples | Portable 81.66 ms, OpenBLAS 25.85 ms | NumPy 24.37 ms |
| 32³ Dirichlet Poisson, matched CG tolerance `1e-8` | 22.93 ms, 106 iterations | SciPy 29.27 ms, 106 iterations |
| Stories15M Q4_0 CPU inference, five prompt tokens | Resident 35.92 ms TTFT, 30.37 decode tokens/s | llama.cpp b6000 4.79 ms TTFT, 778.78 decode tokens/s |

Every dense result agreed exactly. The 32³ CG solves reached a
recomputed relative residual below `9.75e-9`, and the separate Arda
multigrid comparison took 19.39 ms. The inference comparison used the
same GGUF, one thread, context 64, Float32 KV and four continuation
tokens. Token IDs agreed for the entire continuation, with a maximum
logit difference of `0.272014` against the `0.35` tolerance.
[GGUF fixture digest and reference build](AINULINDALE_INFERENCE.md#reproduction-and-sources)

The fully allocated 160 MiB file ran under a 128 MiB address-space
limit and a 4 MiB Arda tensor budget. Streaming statistics verified
20,971,520 values with mean `2.5` and population variance `1.25`.
With eviction requested, the first pass took 0.33 s and reported
327,696 filesystem inputs. The warm median was 0.22 s with zero inputs
and 2,784 KiB peak RSS. The reduction verified sum `52,428,800`, with
0.21 s on the eviction-requested pass and a 0.20 s warm median. These
are cloud filesystem observations.

### Julia and PETSc acceptance references

Julia 1.10.10 with its bundled ILP64 OpenBLAS ran the same seeded
512×512 binary fixture. With one pinned CPU and one BLAS thread it
completed 218 products in 4.006 s. Its binary result matched NumPy
byte for byte. PETSc 3.19.6 solved the manufactured 32³ Dirichlet
system using single-rank Float64 CSR, CG, a zero initial guess and an
unpreconditioned relative tolerance of `1e-8`. Each of three pinned
runs took 106 iterations, with a solver-only median of 30.38 ms.
The independent stencil verified relative residual `9.74485e-9`
and relative solution error `6.15110e-10`. The optional references
ran in an Ubuntu 24.04 container. Julia uses a separate BLAS build,
and PETSc materializes CSR. The results establish numerical agreement
on the matched inputs under those configurations.

From an empty benchmark directory, use the repository fixture
generators with the same seed and grid. The two helpers take an
installed Julia or real binary64 petsc4py for their respective calls.

```sh
export PYTHONPATH="$repo/benchmarks" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 - <<'PYTHON'
from pathlib import Path
import numpy as np
from cpu_baseline import save_tensor
from poisson_aule import manufactured

rng = np.random.default_rng(28102)
a, b = (rng.integers(-16, 17, size=(512, 512)).astype(np.float64) / 16
        for _ in range(2))
for name, values in (("a", a), ("b", b), ("expected", a @ b)):
    save_tensor(Path(name + ".atn"), values)
_, rhs = manufactured(32, np)
save_tensor(Path("rhs.atn"), rhs.ravel())
PYTHON
julia --startup-file=no --threads=1 "$repo/benchmarks/mandos_julia_gemm.jl" 512 4
cmp expected.atn julia.atn
python3 "$repo/benchmarks/mandos_petsc_poisson.py" 32 1e-8
python3 - <<'PYTHON'
import numpy as np
from poisson_aule import manufactured, stencil

u, b = (value.ravel() for value in manufactured(32, np))
x = np.fromfile("petsc-solution.f64", dtype="<f8")
assert np.linalg.norm(stencil(x, 32) - b) / np.linalg.norm(b) <= 1e-8
assert np.linalg.norm(x - u) / np.linalg.norm(u) <= 1e-6
PYTHON
```

RAPL was unavailable in the cloud run. SSD cold/warm measurements,
long steady-state load, energy and thermal tests on physical laptops
remain in the [pre-1.0 matrix](../ROADMAP.md#physische-laptop-tests-vor-10).

## 0.28.3 — Pilot projects

These are local rehearsals with a reference and a repeatable procedure.
External pilot results require an independent participant and their own
input data and observations.

| Pilot | Reproduction and verification | Cloud outcome and trade-off |
| --- | --- | --- |
| Sparse FEM | Run `python3 benchmarks/ulmo_release.py --arda ./arda --scipy --runs 3`. Check identical mesh and boundary conditions plus pressure error and residual. | 4,096 nodes and 7,938 triangles, CG 93 iterations in both engines. Arda assembly 2.49 ms and solve 4.11 ms. SciPy assembly 5.35 ms and solve 4.23 ms. NumPy mesh generation took 0.31 ms compared with 12.51 ms in Arda. |
| 3D Poisson | Run the `poisson_aule.py` comparison above. Verify against an independently implemented SciPy stencil and the manufactured solution. | 32³, CG relative solution error `6.15e-10` in both engines. Matrix-free Arda process peak RSS was 2,908 KiB versus 56,048 KiB for the matrix-free SciPy worker, including runtime costs. |
| Large measurement files | Run `beyond_ram_release.py` with `--mib 20480` and an explicitly selected data volume. Verify file allocation and reduction against the known fixture or independent data summary. | The cloud run used the 160 MiB proxy above. The 20 GiB dataset and user-approved measurement data remain open. |
| Tensor train | Run `arda --gc-stress examples/mandos_tensor_train.arda` with LAPACK enabled. Check the residual against the independent tail `1/sqrt(26)`. | Ranks `[1,2,2,1]`, relative error `0.1961161351`. The Float64 core payload is 768 bytes versus 13,824 bytes dense, excluding overhead. Materializing the reference and computing the SVD still need temporary memory. |
| Differentiable simulation | Run `arda examples/ulmo_sensitivity.arda`. Check the 64² periodic mode gradient against its analytical value. | Strides 1 and 16 agreed with absolute error `2.26e-14`. Stride 16 kept 16 checkpoints in place of 256, with 240 replayed steps in this workload. |
| CPU ML | Run `arda examples/nn_regression.arda`. Verify test-set predictions for `y=3x-2`. | Held-out RMSE `1.01e-8`, 6,640 budgeted tensor bytes. This case is a small synthetic training fixture. |

For each independent pilot, record the input provenance and dimensions,
hardware/software, exact command, hand-written setup, numerical check,
time and peak memory. Compare the same task with the participant's
usual tool. Capture both the parts that became easier and the parts
that required additional code, resources or workarounds.

## 0.28.4 — Independent AMDE validation

The four new tests compare a LaTeX golden and a MathML expression
tree with exact rational arithmetic. They cover an undefined quotient,
a dynamic binding that survives collection, unchanged seeded RNG
state, and absence of the source function's file and counter side
effects. The trace case rejects a mutated input, preserves the earlier
bounded trace and releases workspace. The normal execution entry
returns the numerical value directly and uses the pre-existing
untraced path in `execute_graph`.

The focused run passed 60 tests, including the independent uncertainty
references and the reproduction and report checks. The broader regression
suite covers unit and interval contracts. Manifest checks exercise
version and approved-input verification, hash mismatch and numeric
verification before publication.

```sh
python3 benchmarks/amde_bench.py --current ./arda --baseline ./baseline-arda \
  --baseline-mathdoc none --solver --kernel-times --work-scale 4 \
  --noise-control --rounds 13 --cpu "$cpu"
```

The benchmark separates Arda's timed loops from startup and RSS. It
interleaves metadata-on and metadata-off runs with a second
metadata-off run as an A/A control. The sparse workload times CG plus
independent solver verification. The disabled baseline is the previous
0.27 branch binary from the same runtime source and optimization level.
The 13-sample long-block run compared two million VM calls,
32 dense products of size 256², and 48 sparse solves of 12,000 rows
with verification. The table uses median timed-loop deltas.

| Workload | Disabled vs 0.27 disabled | Disabled A/A | Compact vs disabled |
| --- | ---: | ---: | ---: |
| VM calls | +1.16% | −0.17% | +0.94% |
| Dense GEMM | +0.10% | −0.02% | −1.60% |
| Sparse CG and verification | +0.89% | −0.37% | −1.36% |

Disabled startup measured separately had a median of 3.96 ms and
median peak RSS of 1,456 KiB. Startup had substantially wider spread
than the timed loops. All three disabled median deltas are within the
roadmap limits for this run. Individual samples overlap, and a shorter
process-inclusive solver run showed +3.41%. Dedicated-hardware repeats
are still required for an error bound at the one-percent threshold.
[Independent AMDE tests](../tests/test_mandos_amde.py)

## 0.28.5 — MPI validation

Open MPI 5.0.7 ran on one cloud host. Strong scaling held the 32×32 grid
fixed. Weak scaling held 1,024 unknowns per rank and increased the grid
height. The runner constructs the RHS from a separate stencil
expression, checks its exact agreement with distributed SpMV,
reapplies the operator to the computed solution, and checks the global
relative residual against `1e-11` with a 0.1% rounding allowance.
The solver uses block width 32 in all measurements.

```sh
export MPIEXEC_FLAGS=--oversubscribe
for scaling in strong weak; do
  for ranks in 1 2 4 8; do
    python3 benchmarks/ancalagon.py cluster --arda ./arda --grid 32 \
      --scaling "$scaling" --ranks "$ranks" --runs 5 \
      --verify-pcg --rank-profiles --json
  done
done
```

| Mode | Ranks | Unknowns | PCG median | Iterations | Max global relative residual | Planned halo bytes per SpMV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strong | 1 | 1,024 | 5.39 ms | 91 | 9.67e-12 | 0 |
| Strong | 2 | 1,024 | 2.96 ms | 91 | 9.67e-12 | 512 |
| Strong | 4 | 1,024 | 3.85 ms | 91 | 9.67e-12 | 1,536 |
| Strong | 8 | 1,024 | 8.41 ms | 91 | 9.67e-12 | 3,584 |
| Weak | 1 | 1,024 | 5.07 ms | 91 | 9.67e-12 | 0 |
| Weak | 2 | 2,048 | 7.09 ms | 122 | 9.85e-12 | 512 |
| Weak | 4 | 4,096 | 48.18 ms | 160 | 9.49e-12 | 1,536 |
| Weak | 8 | 8,192 | 88.94 ms | 179 | 9.63e-12 | 3,584 |

Two ranks gave 1.82× strong speedup on the two-CPU quota. At eight
ranks, oversubscription and halo exchange carry a cost, and weak
scaling also increases the iteration count. Strong-scaling peak
budgeted tensor bytes per rank fell from 399,892 to 51,492. Weak
scaling stayed within 399,892–402,052 bytes. Measured per-rank RSS
maxima across configurations were approximately 11.6–12.4 MiB.
Reports also contain individual timings, halo wait, rank workspace,
and checkpoint and restart timing. All 23 local MPI regressions passed.

For a cluster run, launch on an allocated set of verified physical
hosts, use a shared working directory, and pass `--min-nodes 2`.
The local test with that flag stopped at topology preflight and
reported one observed shared-memory group. Verify physical host
identities in the scheduler as well as MPI group counts. Measure the
one-rank baseline separately. Multi-node scaling, placement and restart
checks await an allocation with at least two physical nodes.
[Existing Slurm and MPI workflow](ANCALAGON_HPC.md#0258-cluster-acceptance)

Within a two-node Slurm allocation, with a compatible PMIx plugin and
a shared source directory, use the following command for a four-rank
strong-scaling sample. Run the weak counterpart with
`--scaling weak` and preserve the JSON from each configuration.

```sh
python3 benchmarks/ancalagon.py cluster --arda ./arda --grid 32 --runs 5 \
  --ranks 4 --scaling strong --min-nodes 2 --work-dir "$ARDA_SHARED_WORK" \
  --mpiexec 'srun --mpi=pmix --nodes=2 --distribution=cyclic' --mpi-flags '' \
  --verify-pcg --rank-profiles --json
```
