# Arda 1.0 validation results

The tests ran against Arda 0.27.4 at public revision `e732dfd9e9c3546d17b7fbd68559650960a35fa5`, the merge of PR #19. Unless otherwise indicated, measurements use a portable reproducible build on one Linux host. The timings describe the workloads and configurations shown.

## Correctness and installation

| Configuration | Passed | Skipped | Scope |
| --- | ---: | ---: | --- |
| Portable | 445 | 2 | CLI and language suite |
| ASan/UBSan with leak detection enabled | 444 | 3 | CLI and language suite |
| OpenMP | 444 | 3 | CLI and language suite |
| OpenBLAS/LAPACK | 444 | 3 | CLI and language suite |
| Open MPI, single host, with SciPy | 28 | 0 | Distributed Poisson, residual verification, checkpoint restart, and distributed training |

The base suite skips covered optional OpenCL and LLVM cases. The three-skip configurations also skipped a Python test that requires a loadable shared frontend. The initial MPI run skipped the SciPy case because its Python interpreter lacked NumPy and SciPy. The rerun with those dependencies passed all 28 tests.

Static and shared C host suites passed under the portable and sanitizer builds. Generated-source and relocated installation checks passed for the CLI, static and shared C programs, and the Python adapter.

The retained CSR backward fixture passed under normal and stress GC. At 63 extra bytes it raised `memory_budget` with zero additional live bytes at the catch handler. The immediate retry and a fresh call at 64 bytes both returned gradient `[9]`.

## Bound replay between two machines

The reference and consumer were built from byte-identical source archives and run from relocated portable installations. The executable identities and reported build configurations differed. Schema-2 replay verified both approved input files and returned solution `[1, 2, 3]` with independently recomputed relative residual `0`. It accepted a solution within the numerical tolerance and rejected a substituted problem with a genuine passing receipt, an incorrect solution, a changed tolerance, and changed input bytes.

## Krylov timing at matched accuracy

The comparison used public baseline revision `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b` and 11 alternating sample pairs per case. Each sample passed the independent residual and forward-error checks. Serial cases used one logical CPU. MPI-CG used two ranks on one host.

![Krylov median runtime changes from −6.9% to +4.8%, below the +10% review threshold](release-validation-figures/krylov-performance.png)

| Case | Baseline median | Candidate median | Candidate change |
| --- | ---: | ---: | ---: |
| Dense CG | 2.52 ms | 2.46 ms | −2.3% |
| Dense GMRES | 2.30 ms | 2.18 ms | −5.4% |
| Typed CG | 20.20 ms | 18.80 ms | −6.9% |
| CSR CG | 7.16 ms | 7.30 ms | +1.9% |
| MPI-CG | 9.00 ms | 9.43 ms | +4.8% |

## Matrix multiplication and scientific workflows

The one-core Float64 benchmark used 512 × 512 inputs and matched NumPy exactly in each run. NumPy measurements are from the corresponding Arda run. RSS is peak process resident memory.

![60-second throughput for portable Arda, OpenBLAS Arda and each NumPy reference](release-validation-figures/matmul-throughput.png)

| Configuration | Duration per engine | Arda throughput | NumPy throughput | Arda / NumPy peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Portable | 4 s | 27.9 GFLOP/s | 44.4 GFLOP/s | 12.8 / 59.9 MiB |
| OpenBLAS | 4 s | 51.5 GFLOP/s | 46.6 GFLOP/s | 16.8 / 59.9 MiB |
| Portable | 60 s | 27.7 GFLOP/s | 41.1 GFLOP/s | 13.0 / 59.9 MiB |
| OpenBLAS | 60 s | 48.4 GFLOP/s | 41.0 GFLOP/s | 16.8 / 60.0 MiB |

The Ulmo benchmark completed five measured repeats with SciPy comparison enabled. The heat workflow had relative error `1.48e-8`. Arda FEM converged in 93 iterations with relative nodal error `1.15e-12` and relative residual `1.90e-11`. The SciPy FEM reference also took 93 iterations and had relative residual `2.78e-11`. Restart across processes reproduced the heat solution exactly and had RK45 error `7.52e-12`.

## File workloads under a 128 MiB process address-space limit

![Peak RSS ranged from 3.75 to 15.4 MiB across four file workloads](release-validation-figures/file-workspace.png)

| Fixture | Operation and result | Timing | Peak RSS |
| --- | --- | --- | ---: |
| 384 MiB | Streaming statistics matched the analytic reference. Fused reduction relative error was `1.01e-13`. | — | 15.4 MiB |
| 2 GiB | ACE fused reduction processed 4,096 blocks. Relative error was `8.78e-13` against a `2e-11` limit. | 3.68 s | 3.88 MiB |
| 20 GiB | Streaming statistics verified count 2,684,354,560, mean 2.5, and variance 1.25. | 146.67 s after eviction request. Median 138.67 s across four warm passes. | 3.75 MiB |
| 20 GiB | `reduce_file` verified the exact sum 6,710,886,400 in both passes. | 71.17 s after eviction request. 71.46 s for one warm pass. | 3.81 MiB |

The 20 GiB runs used fully allocated files with swap disabled. Eviction was requested from the operating system. The 384 MiB and 2 GiB fused runs each reported 512 KiB of Arda workspace. The 20 GiB reduction exercises the same operation as the planned 80 GB case at a smaller file size.

## Runtime endurance

Each run used a single process for 10 minutes and repeated heat and RK45 solving, checkpointing, restoration, and garbage collection. Checkpoints were written to a RAM filesystem. Every cycle reproduced the heat solution and verified the restored time. Both runs had maximum RK45 error `7.52e-12` and a constant post-GC tensor heap of 1,050,624 bytes.

| Build | Verified cycles | Median RSS after warm-up / in final minute |
| --- | ---: | ---: |
| Portable | 10,735 | 9.00 / 9.00 MiB |
| ASan/UBSan with leak detection enabled | 2,961 | 316.87 / 315.08 MiB |

## Deferred qualification and final release checks

The 80 GB reduction, 100 GB ACE workload, real-data streaming comparison, and budgeted tiled file GEMM remain outstanding. The independent scientific pilots and outstanding independent corrective and release reviews are deferred under DEC-013. Qualification of the final release archive and advertised artifacts remains a pre-publication check.
