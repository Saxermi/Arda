# Arda 0.28 acceptance preparation

*Development codename: Mandos*

The release candidate covers validation tooling and evidence. This work
keeps the tested 0.27.4 runtime source in place and adds platform,
numerical, benchmark, documentation and MPI checks. Keep the tested
runtime, build flags and source revision together in the release record.

| Gate area | Cloud evidence | Remaining evidence |
| --- | --- | --- |
| 0.28.0 platform and runtime | GCC and Clang on x86-64, OpenBLAS, OpenMP/vector math, sanitizers and seeded input checks. AArch64 core and reference coverage under QEMU. | Native ARM64, wider fuzz coverage and additional threaded workloads when those environments are available. |
| 0.28.1 numerical correctness | Full-precision binary comparisons, analytic convergence, conditioning, residuals, AD, mixed precision and quantization. The OpenBLAS/LAPACK reference suite passed all 126 tests. | Repeat the selected release configuration from the final source archive. |
| 0.28.2 performance | Verified GEMM, CG, streamed I/O and a fixed GGUF compared with NumPy, SciPy and llama.cpp. Address-space and tensor budgets were exercised. | Physical performance and energy measurements in the pre-1.0 matrix. Julia and PETSc reference comparisons remain pending. |
| 0.28.3 pilots | All six local rehearsals have fixtures, commands and numerical checks. The file case used a 160 MiB proxy under a 128 MiB address-space limit. | Independent pilot participants and their feedback, plus a full 20 GiB measurement-file run. |
| 0.28.4 AMDE | Independent structural and exact-arithmetic checks, side-effect sentinels, bounded trace abort, uncertainty and manifest verification. Disabled AMDE median differences were below the proposed limits for the measured loops. | Repeat the sub-percent dense and solver measurements on a dedicated machine. Retain variation and startup/RSS in the record. |
| 0.28.5 distributed execution | 23 local MPI regressions, 1/2/4/8-rank strong and weak runs, checked residuals and restart, and rejected a one-host run at the two-group preflight. | Verified two-node allocation for multi-node scaling, placement and cluster restart. |

[Run configurations and results](MANDOS_VALIDATION.md) · [Physical laptop matrix](../ROADMAP.md#physische-laptop-tests-vor-10)

## Clean-source rehearsal

The current candidate was archived from the tracked and new source
files in the Mandos worktree and built in an empty Debian 13 directory.
The portable build passed 411 regressions with two optional skips,
114 references with 12 LAPACK skips, 240 seeded input cases, the
Jupyter protocol test, formatting and generated-file checks. The
OpenBLAS reference count in the table comes from the separately
built backend. The four new AMDE cases also passed under OpenBLAS
and ASan/UBSan/LSan.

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
