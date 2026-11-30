# Arda 0.28 cloud acceptance

*Development codename: Mandos*

The cloud acceptance passed for Mandos on 2026-11-30. The runtime in
the validation build identifies itself as Arda 0.27.4. The table
records the scope of the acceptance and the separate evidence needed
for physical hardware, field pilots and distributed deployments.

| Gate area | Cloud evidence | Remaining evidence |
| --- | --- | --- |
| 0.28.0 platform and runtime | GCC and Clang on x86-64, OpenBLAS, OpenMP/vector math, sanitizers and seeded input checks. AArch64 core and reference coverage under QEMU. | Native ARM64, wider fuzz coverage and additional threaded workloads when those environments are available. |
| 0.28.1 numerical correctness | Full-precision binary comparisons, analytic convergence, conditioning, residuals, AD, mixed precision and quantization. The OpenBLAS/LAPACK reference suite passed all 126 tests. | Repeat on the final 1.0 release candidate. |
| 0.28.2 performance | Verified GEMM, CG, streamed I/O and a fixed GGUF. Independent references used NumPy, SciPy, Julia, PETSc and llama.cpp. Address-space and tensor budgets were exercised. | Physical performance and energy measurements in the pre-1.0 matrix. |
| 0.28.3 pilots | All six local rehearsals have fixtures, commands and numerical checks. The file case used a 160 MiB proxy under a 128 MiB address-space limit. | Independent pilot participants and their feedback, plus a full 20 GiB measurement-file run. |
| 0.28.4 AMDE | Independent structural and exact-arithmetic checks, side-effect sentinels, bounded trace abort, uncertainty and manifest verification. Disabled AMDE median differences were below the proposed limits for the measured loops. | Repeat the sub-percent dense and solver measurements on a dedicated machine. Retain variation and startup/RSS in the record. |
| 0.28.5 distributed execution | 23 local MPI regressions, 1/2/4/8-rank strong and weak runs, checked residuals and restart, and rejected a one-host run at the two-group preflight. | Verified two-node allocation for multi-node scaling, placement and cluster restart. |

[Run configurations and results](MANDOS_VALIDATION.md) · [Physical laptop matrix](../ROADMAP.md#physische-laptop-tests-vor-10)

## Clean-source validation

The portable, OpenBLAS, sanitizer and MPI builds started in an empty
Debian 13 directory from Git tree
`eea4d4648f323bbde170aa414c4690dd89760d53`. The raw Git archive SHA-256
was `3e1557dba239e959e8805edd112cee7048132ad9f6d26c9ebf02535861bba47b`.
The runtime, Makefile and test files match implementation commit
`11feccf`. The optional Julia and PETSc helpers were run separately
in an isolated Ubuntu 24.04 container.

| GCC 14.2 x86-64 configuration | Regression tests | Numerical references |
| --- | ---: | ---: |
| Portable | 411 passed, 2 optional skips | 114 passed, 12 LAPACK skips |
| OpenBLAS 0.3.29 and LAPACK | 411 passed, 2 optional skips | 126 passed |
| ASan/UBSan/LSan | 410 passed, 3 optional skips | 114 passed, 12 LAPACK skips |
| Open MPI 5.0.7 | 23 local MPI tests passed | Two-rank smoke run verified separately |

The portable run passed 240 seeded input cases, host ABI and Python
interop, a live Jupyter protocol test, formatting, embedded sources
and generated MathML. The sanitizer run passed 800 seeded input
cases. The portable and OpenBLAS regressions skipped optional OpenCL
and LLVM coverage. The sanitizer run also skipped the shared frontend
check. NumPy 2.3.5, SciPy 1.17.0 and JAX 0.12.1 supplied the numerical
references.

The fresh MPI build verified the two-rank manufactured Poisson case
at relative residual `5.66e-12`. Its two-group guard rejected the
one-host allocation before timing. The fixed GGUF also reproduced all
four reference token IDs in the three storage modes. The dense GEMM,
adjoint, CPU regression and tensor-train pilot smoke runs reproduced
their numerical checks. [Detailed timing and pilot measurements](MANDOS_VALIDATION.md)

The host filesystem has less total capacity than the requested
20 GiB fixture. Independent field pilots need real participant
workflows, and multi-node evidence needs an allocation of at least two
physical hosts. These entries stay open alongside the hardware
matrix. The single-host measurements and narrowly scoped pilot runs
are ready for review.

## Final run order

1. Archive the candidate from Git and record its commit, compiler,
   libraries and dependency versions. Extract it into an empty directory
   and build separate portable, optimized and sanitizer configurations.
2. Run the regression, reference and seeded input suites plus
   formatting, generated sources and MathML. Retain exact numerical
   results, failed checks and optional skips. Resolve critical defects
   in the stable runtime before sign-off.
3. Run the selected workflow pilots with independently checked
   outputs. Record compiler flags, workload sizes, backend selection,
   RAM and I/O conditions, and repeat timing samples. Keep the GEMM,
   AMDE and MPI sample data alongside any claimed regression exception.
4. Record cloud and external results separately. Performance estimates
   on emulated ARM64, cloud filesystem cache behavior, external pilot
   feedback and real-cluster performance each need their own evidence.
   Optional acceleration and deployment paths carry the scope of their
   recorded qualification. Keep physical laptop tests in the final
   pre-1.0 hardware run.
5. Treat this report as the acceptance entry point. Sign off after
   checking the applicable release evidence and formally recording any
   remaining exception.

```sh
git archive --format=tar HEAD > arda-mandos-source.tar
mkdir arda-mandos-clean
tar -xf arda-mandos-source.tar -C arda-mandos-clean
cd arda-mandos-clean
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
make -j2 all
make test test-reference fuzz
make test-host test-python check-generated format-check check-mathml
make BLAS=1 LAPACK=1 test test-reference
make sanitize
make MPI=1 test-mpi
```

The optional dependency requirements and the local matrix are detailed in
the validation guide. The MPI command above is a local test. The cluster
measurement command uses an existing allocation with explicit placement.
