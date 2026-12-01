# Cycle 003 independent evidence

These records cover candidate `8ea98abaf06c1b7cbad92488668bb328ddce45b6` and production `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. The original baseline archive and build details are in the [Cycle 003 evidence index](../README.md). [Review verdicts](../../../cycles/003/INDEPENDENT_REREVIEW.md)

## Focused checks

Use absolute paths for `evidence`, `arda` and `mpi_binary`. Run fixtures that write files in an empty working directory. Run with baseline executables before substituting the candidate. Use both normal and stress GC for the local fixtures. On the candidate, repeat the local checks on portable, ASan/UBSan and CBLAS/LAPACK builds.

```sh
mode=candidate                     # Use baseline for the production build
"$arda" --gc-stress "$evidence/scalar_matrix.arda" > scalar.log
python3 "$evidence/verify_scalar.py" "$mode" scalar.log scalar-matrix.atn
"$arda" --gc-stress "$evidence/csr_vjp.arda" > vjp.log
"$arda" --gc-stress "$evidence/sparse_ownership.arda" > ownership.log
python3 "$evidence/verify_sparse.py" vjp.log ownership.log  # Candidate acceptance
"$arda" "$evidence/arch-0006-retained-budget.arda"
"$arda" "$evidence/arch-0006-fresh-cap.arda"
"$arda" "$evidence/arch-0006-collection-control.arda"
timeout 15 mpirun --oversubscribe --bind-to none -n 2 "$mpi_binary" \
    --gc-stress "$evidence/../distributed_convergence.arda"
```

The scalar oracle reads binary64 values directly and compares exact fractions. Its recorded [production](baseline-scalar-matrix.log) and [candidate](portable-scalar-normal.log) rows cover six methods in four representations. `mpi_exact.arda` adds binary output to the two-rank fixture. Independently calculate `1-4*x0+x1` and `1+x0-4*x1` from the two stored values. Both exact defects equal `2^-54` at each tolerance for the candidate. [Production PCG](baseline-pcg.log) · [Candidate PCG](candidate-pcg.log) · [Distributed receipt results](candidate-mpi-receipt.log)

The CSR oracle uses integer sums for the cancellation result and dense products for the adjoint identity. The ownership oracle checks catch-time accounting, same-cap retry and the original values. [Baseline VJP](baseline-csr_vjp-normal.log) · [Candidate VJP](portable-csr_vjp-normal.log) · [Baseline ownership](baseline-sparse_ownership-normal.log) · [Candidate ownership](portable-sparse_ownership-normal.log) · [Retained backward failure and collection controls](retained-budget-controls.log)

Rerun the earlier [least-squares oracle](../../reference-calculations/numerical_cycle_002.py) and [spectral oracle](../../validation-scripts/qa_cycle002_spectral.py) with the candidate executable. Run [the linear cancellation fixture](../../cycle-002/qa_linear_cancellation.arda) under stress GC in an empty directory. The three local CPU configurations passed all three checks. The earlier [distributed receipt witness](../../reproductions/coherence-cycle002-distributed.arda) also passed on the candidate's local MPI build.

## Suites and ABI

Run from the source checkout with one BLAS and OpenMP thread. The reproducible build uses the revision timestamp as `SOURCE_DATE_EPOCH`. Match the locally installed BLAS/LAPACK and MPI development headers and link libraries to their runtime versions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SOURCE_DATE_EPOCH=$(git show -s --format=%ct HEAD)
make REPRODUCIBLE=1 test test-reference test-host test-host-allocation test-python test-install check-generated
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1
make -j2 SANITIZE=1 test test-reference test-host build/blas0-lapack0-sanitize1/test-host-allocation-static
build/blas0-lapack0-sanitize1/test-host-allocation-static
make BLAS=1 LAPACK=1 test test-reference
make MPI=1 REPRODUCIBLE=1 MPIEXEC_FLAGS='--oversubscribe --bind-to none' test-mpi
git diff --exit-code 4b0abe5 8ea98ab -- include/arda.h include/libarda.map
nm -D --defined-only build/blas0-lapack0-sanitize0-repro/libarda.so | awk '{print $3}'
```

Compare versioned symbols with the [production export list](../candidate.exports). [Suite counts and skips](suite-summary.log) · [Candidate export list](candidate.exports)

## Benchmark

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$evidence/../benchmark_krylov.py" \
    "$baseline" "$candidate" --mpi "$base_mpi" "$candidate_mpi" --pairs 11 --cpu 0
```

The runner alternates the executable order and uses NumPy outside the timing interval to verify residuals and solution errors. CPU 0 was used for serial runs and CPUs 0 and 1 for two ranks. [Build digests](benchmark-binaries.sha256) · [Run 1](krylov-independent.json) · [Run 2](krylov-repeat.json) · [Run 3](krylov-third.json)
