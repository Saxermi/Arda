# Cycle 003 implementation results

Implementation branch `fix/arda-1.0-cycle-003` starts from the published
review commit `5a40bd7afebd0b7d3ea48c30c7e0a805cdeacfee`.
All behavior reproductions and performance comparisons use production
commit `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`, the PR #17 merge.
The tested executable sources are pinned at
`3937cabc94252ceb06e94455eac965716f83ee39`.
[Original handoff](IMPLEMENTATION_HANDOFF.md) · [Published fixtures and prior logs](../../evidence/cycle-003/README.md)

| Finding | Implementation | Local result and remaining limit |
| --- | --- | --- |
| ARCH-0001 | `edd1785` | The 24 method and format cases refuse the unattainable `1e-18` tolerance and agree with verification at exact residual `2^-54`. The exact, attainable and zero-RHS controls pass. A separate mixed-refinement witness now reports exact residual `2^-104` within the formatted precision and refuses `1e-35`. Two-rank PCG agrees with `dist.verify` at both `1e-18` and `1e-12` within the 15-second deadline. Structured least-squares stationarity is still outside the certificate. |
| ARCH-0002 | `ee08513`, `3937cab` | Fixed and explicit-value CSR VJPs return `[2]` for exact cancellation cases, including a signed-stride seed. The coefficient gradient retains canonical order. The analytic control gives `Jv=[7,28]`, `Jᵀu=[7,7]` and both inner products equal 63. Each dense-input contraction needs two `long double` accumulators per input column. The budget test rejects one byte below the measured peak with no added live bytes and succeeds at the measured peak. This compensation covers one CSR contraction. |
| ARCH-0004 | `4b9bca3` | Failed sparse products leave zero extra tensor bytes at the catch handler and the immediate retry returns `[6]`. NumC, typed Float64 and tracked Float64 pass under normal and stress GC. Focused coverage also exercises explicit values, SpMM, input ownership and retained published output. The synchronous failure path adds no numeric workspace. |

All three changes await independent re-review. The public header and
the 36 dynamic export entries, including the version node, match the
production baseline. Replay association, planner scope, API/ABI freeze
and physical laptop qualification remain with the owner and board.

## Compare with production

Run the saved fixtures from an empty scratch directory. Set `evidence`
to the absolute path of `docs/reviews/evidence/cycle-003` and `arda` and
`mpi_binary` to the build artifacts of the revision under test.

```sh
for fixture in convergence binary_oracle grad sparse_failure ownership; do
    "$arda" "$evidence/$fixture.arda"
    "$arda" --gc-stress "$evidence/$fixture.arda"
done
timeout 15 mpirun --oversubscribe --bind-to none -n 2 "$mpi_binary" \
    --gc-stress "$evidence/distributed_convergence.arda"
```

The original production logs were reproduced, including false solver
convergence, VJP `[0]`, catch-time retention of eight bytes and a failed
normal-GC retry. The compensated real result for the scalar solver is
checked by reading `scalar.atn` and using exact binary fractions as in
the [published oracle](../../evidence/cycle-003/README.md#targeted-checks).
The additional refinement fixture uses `A=[[1+2^-52]]`, `b=[1]`
and tolerance `1e-35`. The production solver reports zero for its
binary64 solution `1-2^-52`. The exact defect is `2^-104`.

The corrected MPI witness reports `law` for solver and verifier at
`1e-18` and `nae` at `1e-12`, with relative residual
`5.55111512312578e-17` at both tolerances. The sparse reproduction's
successful retry is still reflected in the later stress-GC observation,
as in the baseline typed control. The failed product's contribution
at the catch handler is zero.

## Matched-accuracy performance

The [benchmark runner](../../evidence/cycle-003/benchmark_krylov.py) uses
a seeded diagonally dominant 160×160 system and a 4,096-row tridiagonal
system at tolerance `1e-10`. Each of 11 alternating baseline/candidate
pairs times 12 serial solves or eight two-rank solves after one warmup.
Serial runs use logical CPU 0 and the MPI ranks use CPUs 0 and 1.
The host was Debian 13.7 x86-64 with GCC 14.2.0, `-O2`, an Intel Xeon
Platinum 8573C, a two-CPU cgroup quota and an 8 GiB memory limit.
Open MPI was 5.0.7. NumPy recomputed every residual and solution error
outside the timed region.

| Test | Baseline median | Candidate median | Iterations | Independent relative residual | Workspace | Peak budgeted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NumC CG | 2.765 ms | 2.778 ms | 9 | `1.589e-11` | 3,840 B | 225,280 B |
| NumC GMRES | 2.328 ms | 2.080 ms | 9 | `1.586e-11` | 51,688 B | 273,128 B |
| Typed CG | 14.489 ms | 13.466 ms | 9 | `1.589e-11` | 3,840 B | 15,360 B |
| CSR CG | 7.586 ms | 7.774 ms | 16 | `2.483e-11` | 98,304 B | 327,680 B |
| Single-host MPI CG | 8.365 ms | 8.318 ms | 16 | `2.483e-11` | 65,552 B per rank | 311,340 B per rank |

Both builds match the listed residual, iterations, workspace and peak
for each pair. Maximum absolute solution errors also match and are at
most `7.21e-10`. MPI workspace follows the admitted four local vectors
and one send and receive value per rank. Peak counts are measured
Arda tensor-budget telemetry. Process RSS was outside this comparison.
[Raw paired timings, metrics and binary hashes](../../evidence/cycle-003/krylov-implementation-benchmark.json)

For resolved local explicit checks, the solver caches a row-scale scan
and uses one native product with bounded roundoff. A wider interval
can require a second, compensated pass. A successful early check is
reused for the report. Local solver tensor workspace stayed constant.
MPI certification uses the existing halo exchange and two reductions
for the residual and its bound. An unsuccessful fresh correction can
also reduce the per-rank progress flag. These results apply to the
recorded workload and host.

## Local validation

Tests ran locally on the same cloud host. Counts include the documented
skips. The CBLAS/LAPACK configuration used the Debian BLAS and LAPACK
3.12.1 libraries. The MPI variant used the matching Open MPI development
headers and libraries.

| Configuration | Result |
| --- | --- |
| Portable | 442 core cases with 2 skips and 129 reference cases with 21 skips. All 8 Python embedding cases, static and shared C host and allocation-fault tests, clean prefix relocation and generated-source checks passed. |
| ASan and UBSan | 442 core cases with 3 skips and 129 reference cases with 21 skips. Static and shared ordinary C host tests and the static allocation-fault harness passed. Leak detection and fatal sanitizer reporting were enabled. The previously unqualified sanitized shared fault harness was outside this rerun. |
| CBLAS and LAPACK | 442 core cases with 3 skips and 129 reference cases with 9 skips. The LAPACK-backed spectral reference cases ran. |
| Open MPI 5.0.7 | All 28 tests passed on one host with 1, 2 or 4 ranks. The strict two-rank and prior distributed receipt witnesses passed within their deadlines. |
| Format and compatibility | `make format-check` and `git diff --check` passed. The public C header and the versioned dynamic export set matched production. |

Core skips concerned unavailable optional OpenCL and LLVM support and, in
the relevant variants, loading the shared frontend in the test
interpreter. Reference skips covered optional JAX, model file packages
and LAPACK-only features in portable and sanitizer builds.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
make -j2 test test-reference test-host test-host-allocation test-python test-install check-generated
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
    make -j2 SANITIZE=1 test test-reference test-host \
    build/blas0-lapack0-sanitize1/test-host-allocation-static
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
    build/blas0-lapack0-sanitize1/test-host-allocation-static
make -j2 BLAS=1 LAPACK=1 test test-reference
make -j2 MPI=1 MPIEXEC_FLAGS='--oversubscribe --bind-to none' test-mpi
make format-check
```

The cloud builds supplied extracted development headers via `CPPFLAGS`
and the corresponding link directory via `LDLIBS`. The portable,
sanitizer and CBLAS/LAPACK executables reran the saved Cycle 003 local
witnesses and the earlier numerical and spectral oracles. The earlier
checks retained 72/72 least-squares permutations, all six inconclusive
controls, the scalar startup recovery and rejection of the false
spectral receipts while preserving the valid report.
[Numerical oracle](../../evidence/reference-calculations/numerical_cycle_002.py) · [Spectral oracle](../../evidence/validation-scripts/qa_cycle002_spectral.py)
