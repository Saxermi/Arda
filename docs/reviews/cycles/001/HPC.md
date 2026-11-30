# High-performance computing and resource optimization

Review cycle 001, 2026-11-30, revision `330e94ce1c850e5c01b0154a21b89b9c42383574`. This independent assessment covered CPU execution and adaptive planning, bounded CSR and graph file computation, reporting at the CBLAS boundary, and rank-local distributed execution. Recommendations and tests below are for the separate implementation agent.

## Assessment

Arda's strict pointwise fusion and blocked execution reduced transient memory while preserving the checked arithmetic. The portable CPU build completed the manufactured Poisson and dense GEMM comparisons against independent results. The tested 160 MiB graph scan processed a physically allocated file beyond the process address-space cap with 512 KiB of charged workspace and relative error `5.49e-14`. On one host, one and two Open MPI ranks solved a 24×24 manufactured system with recomputed residuals near `9.59e-12`.

The principal local defect is false observed CBLAS thread provenance. The findings below also identify a quantified file CSR locality cost, a high-overhead bulk input boundary for generic distributed CSR, and an unreported reason for IR serial fallback. Qualification of basic MPI and a multi-node SPD solver remains open under the current 1.0 roadmap. That is a release blocker under the published scope even if the single-host results are reproducible. [1.0 scope](../../../../ROADMAP.md#arda-10--stable-scientific-computing-language) · [Prior cloud results](../../../MANDOS_VALIDATION.md)

## Environment and comparison methods

- Linux Debian 13, x86-64, AMD EPYC 9V74. Linux exposed CPUs 0–2, a two-CPU cgroup quota, 8 GiB cgroup memory, 32 MiB last-level cache, one NUMA node and no active swap. Temporary files used the workspace overlay. This was a shared development environment with other validation in progress.
- GCC 14.2, default `-std=c11 -O2 -g -Wall -Wextra -Wpedantic -pthread -fPIC`. Separate builds added OpenMP or MPI. The CBLAS probe used the project's optional BLAS/LAPACK build with the OpenBLAS 0.3.29 pthread provider selected through the dynamic loader. The MPI smoke test used Open MPI 5.0.7. The comparison libraries were NumPy 2.3.5 with OpenBLAS 0.3.30 and SciPy 1.17.0.
- Dense timing used a pinned CPU and one library thread. At each size, the harness compared every output to NumPy and sampled an independent exact fixed-point integer reference. Solver timing used one pinned CPU, the same manufactured solution and `1e-8` residual limit, and independently reapplied the stencil to the emitted Float64 solution. Absolute and residual tolerance are workload-specific. RSS includes startup and library state. Timings were short and the ranges include cloud contention. Use them to characterize these runs only.
- Linux `wait4` gave direct-child peak RSS in KiB. The adapter supplies the exact `time -f %M -o` interface used by the repository benchmarks because the GNU executable was unavailable. Filesystem block accounting and the traced `pread64` payload are separate from both runtime budget and process RSS. [RSS adapter](../../evidence/validation-scripts/hpc-rss-timer.c)

| Local check | Observation | Independent check |
| --- | --- | --- |
| Dense GEMM 128², portable and NumPy | Median 0.145 ms and 0.103 ms | Full agreement, sampled exact integer products |
| Dense GEMM 512², portable and NumPy | Median 13.55 ms and 5.99 ms | Full agreement, sampled exact integer products |
| 32³ Poisson, matrix-free Arda CG, multigrid, and SciPy CG | Median 33.25, 30.62, and 84.32 ms, with 106, 16, and 106 iterations | Relative residuals `9.74e-9`, `3.79e-9`, `9.74e-9`. Maximum relative solution error across methods `3.59e-9`. CG timing ranges overlapped |
| 1,048,576-element `a*b+c`, eager and graph fused | 8 MiB versus zero intermediate workspace, 43,100 versus 34,800 KiB median process RSS | Exact checksum |
| 1,048,576-element `(a+b)*(a-b)`, whole-array and tiled | 16 MiB versus 128 KiB intermediate workspace, 43,100 versus 26,712 KiB median process RSS | Exact checksum |
| Fused reduction of a 160 MiB Float64 file | 320 blocks, 512 KiB peak charged workspace, 2,776 KiB process RSS, 128 MiB address-space cap | Allocated block count 327,688 in 512-byte units. Relative error `5.49e-14` against Python `math.fsum`. Acceptance tolerance `2e-11` |
| 24×24 manufactured distributed PCG at 1 and 2 ranks | One shared-memory group in both runs. 64 iterations. Two-rank planned halo was 384 bytes per SpMV, maximum rank tensor peak 112,836 B versus 224,660 B on one rank | Reapplied global residual `9.59e-12` for both, exact manufactured RHS and checkpoint/restart checked by the harness |

The ACE benchmark used a 2 MiB Arda tensor limit for the file. File fixture creation and verification were outside the kernel time. A newly synced file was used with uncontrolled cache residency. The observed scan is evidence for bounded workspace and accuracy. Independent cold-storage throughput, physical laptop energy and distributed scaling remain unmeasured. The two-rank isolated SpMV wait samples were much larger than the per-iteration PCG timing in the same environment, so a speedup inference from these short local samples would be unreliable. [Dense records](../../evidence/results/hpc-dense.txt) · [Solver records](../../evidence/results/hpc-poisson.jsonl) · [ACE records](../../evidence/results/hpc-ace-v2.json) · [MPI records](../../evidence/results/hpc-mpi.jsonl)

## Findings

### HPC-0001 — Eager CBLAS reports one thread when an OpenBLAS worker runs

**Medium. Experimentally reproduced and established through source analysis.** The reported worker count is part of stable provenance if the owner publishes the existing eager observability field in 1.0. Recommend fixing the false claim before promising that field. Scientific arithmetic and planned reporting passed the test.

In a packed 1024×1024 Float64 workload, `OPENBLAS_NUM_THREADS=2` produced 36 main-task and 56 worker CPU ticks while `compute.cpu()["last_packed_matmul_threads"]` remained 1. With one provider thread there was no worker task. Both runs printed `cblas 1 mun nae`, where the planned CBLAS report's team is correctly unknown and the Float64 check is true. The dynamic-loader output confirms the pthread provider. The system reference BLAS would silently replace it if that isolated library directory were omitted. [Arda program](../../evidence/reproductions/hpc-cblas-thread-report.arda) · [Linux task measurement](../../evidence/validation-scripts/hpc-blas-thread-cpu.py) · [Observed results](../../evidence/results/hpc-cblas-thread-report.txt)

`cpu_matmul_run` returns zero for opaque CBLAS work, `dense_matmul_into` rewrites that sentinel to one, and `compute.cpu` publishes it. The public parallelism note describes the field as the actual team. Plans already use `mun` for provider-unknown team sizes. [Dispatch](../../../../src/dense_gemm.c#L279) · [Field](../../../../src/compute.c#L73) · [Planned report](../../../../research/implemented/cpu-compute.md#0185-ace-v1-plans) · [Thread policy](../../../../research/implemented/transforms-and-kernels.md#0182-controlled-cpu-parallelism)

Recommend one contract for observed native thread count, with `mun` for opaque external providers and an independent optional requested-provider setting. A provider-specific configured thread value can help diagnose performance, but is not a sample of the threads that ran a particular matrix. The recommended change makes this field nullable for eager BLAS callers and needs owner approval before API freeze. Preserve a concrete one for measured serial or empty native calls. Acceptance is an eager/planned regression on portable, serial provider and pinned two-thread OpenBLAS runs, retaining exact Float64 arithmetic and avoiding unsupported actual counts.

### HPC-0002 — File CSR submits one-row streams and thrashes a one-block input cache

**Medium. Experimentally reproduced.** This is a documented locality limitation of the bounded file path. Recommend accepting the current behavior for explicitly scoped correctness-first file SpMV, with a performance follow-up. If generic efficient beyond-RAM CSR is advertised as stable, qualify it on nontrivial locality first.

The independent fixture holds 8,192 one-entry rows and a 262,144-element Float64 vector. A row permutation alternates between two distant vector regions. The grouped fixture uses the same rows. Both produce exact binary Float64 products for their row order under a 128 MiB process address-space limit and a 192 KiB tensor cap, with 98,304 charged workspace bytes and no active reservation after return. The grouped order requests two 32 KiB vector payload reads. The alternating order requests 8,192 such reads, moving 256 MiB through the file-read interface for the same 64 KiB of distinct vector entries. Warm, untraced end-to-end medians were 16.36 and 24.19 ms. Both runs submitted at least 24,576 row pointers, index and value reads combined and 8,192 small output writes. The 4,096× figure concerns logical vector payload requested through the syscall interface. Page cache serves much of this in the small test. [Independent workload and trace parser](../../evidence/validation-scripts/hpc-file-spmv.py) · [Observed results](../../evidence/results/hpc-file-spmv.txt) · [CSR loop](../../../../src/file_compute.c#L145) · [Published bounds and locality limit](../../../../research/implemented/beyond-ram.md)

First separate CSR stream, output, and vector-cache block sizes. Batch contiguous row offsets, index/value runs and output writes, and allow a bounded multi-block vector cache. Read-only mapping or explicit row/column locality transforms are alternatives for suitable inputs. Mapping requires address space and makes process residency depend on the OS. Reordering requires a forward/inverse permutation, may change summation order, and has an up-front cost. Track actual Arda-side input bytes and syscall count independently from storage-device counters. For a fixed budget and published accumulation contract, the edited implementation should preserve exact fixture outputs, roll back on invalid inputs and have zero active reservation afterward. Under a cap able to hold both hot blocks and CSR/output buffers, the alternating fixture should perform vector reads within a small constant of two blocks and materially reduce per-row file calls. Compare a larger wide-scatter fixture under cold and warm cache, and preserve documented fallback behavior. [I/O complexity model](https://doi.org/10.1145/48529.48535)

### HPC-0003 — Generic distributed CSR requires boxed lists

**Medium. Experimentally reproduced and established through source analysis.** Qualify the Poisson constructor and distributed SPD solve separately from generic bulk interoperability. If stable distributed CSR includes ingestion from real typed scientific data, address the missing input path or publish the list constraint and validate it at meaningful shard sizes.

On two ranks, equivalent packed Int64 row/column arrays and a Float64 values array produced `mpi_argument` on both ranks. Lists accepted the same entries and returned the expected local products `[2]` and `[4]`. `csr_input` requires three `O_LIST`s, then construction copies to internal compact storage with a second Int64 region for ghost planning. For an x86-64 `Val` of 16 bytes, the list values and columns alone require at least 32 B per nonzero before list spare capacity and before the 12 B per nonzero of retained CSR and 16 B per nonzero of setup scratch. Row offsets, rank metadata, VM allocations and MPI provider storage increase setup cost. Existing rank/node SpMV budgets address execution workspace and output, including the halo. They do not bound already live list inputs or the full process peak. [Reproduction](../../evidence/reproductions/hpc-mpi-csr-typed-input.arda) · [Observed results](../../evidence/results/hpc-mpi-csr-typed-input.txt) · [Input validation and matrix allocation](../../../../src/dist.c#L323) · [VM value representation](../../../../src/arda.h#L292) · [Planned SpMV budget](../../../../src/dist.c#L844)

Prefer an additive packed Int64/Float64 constructor or a checked extension of `dist.csr` to accept typed arrays while preserving list callers. A local CSR adapter can be convenient, but local indices and global Int64 columns require an explicit ownership contract. A direct mapped-array ingestion path can follow if process RSS is a target. Keep coordinated rank preflight and canonical ordering checks. Acceptance includes same finite SpMV result against SciPy on rectangular input, nonlocal column references and empty ranks, predictable budget failure on one constrained rank without hanging peers, and large-shard bytes compared to the list path. Record transient input/staging bytes separately from persistent storage. [PETSc distributed AIJ contract](https://petsc.org/release/manualpages/Mat/MatCreateAIJ/)

### HPC-0004 — Arming CLI cancellation silently serializes pointwise IR execution

**Low. Experimentally reproduced.** The run reports the actual one worker and computes the right result. Treat this as a performance and discoverability issue. Cancellation coverage requires care if the policy changes.

Under an OpenMP build with two allowed CPUs, a two-worker pointwise graph reported two workers and 262,144 bytes of scratch. The same command with `--interruptible` reported one worker and 131,072 bytes; no SIGINT was sent. Trace mode remained one worker in both runs as documented. This behavior follows the graph executor's check for the presence of the cancellation flag pointer. The IR report contains requested and actual team information across inspect and run, but lacks the reason and the IR parallel contract omits the restriction. [Reproduction](../../evidence/reproductions/hpc-ir-cancellation-policy.arda) · [Observed results](../../evidence/results/hpc-ir-cancellation-policy.txt) · [Graph worker gate](../../../../src/lazy_graph.c#L789) · [CLI flag setup](../../../../src/main.c#L372) · [IR contract](../../../FEANOR_IR.md#0243-symbolic-algebra-and-parallel-schedules)

Document the supported serial cancellation schedule and expose a reason for any user-requested parallel plan that runs serially. A later parallel-cancellation project would have to coordinate safe cancellation without polling the VM from workers or publishing an incomplete result, and measure overhead. Acceptance checks the reason, the reported team, exact output, and unchanged finite-signal stop behavior. [OpenMP worksharing](https://www.openmp.org/spec-html/5.2/openmpse66.html)

## Follow-up and external qualification

| Evidence needed | Procedure and acceptance |
| --- | --- |
| CPU laptop profiles A/B and workstation C | On the final source archive, follow the existing hardware matrix. Build portable, optional BLAS/LAPACK and supported OpenMP/ASan variants. Run regression and numerical references, repeat equal-accuracy GEMM, GEMV and SpMV at 1/2/4/8 supported threads, and capture affinity, provider identity, raw samples, actual observed teams, peak RSS, cold/warm data, thermals and energy where available. Repeat the prescribed Ulmo heat, FEM and process restart cases on a physical 8 GiB machine. Evaluate the S1/S2/P1 RSS and residual targets on their full workloads. |
| Real large files | `python3 benchmarks/beyond_ram_release.py --arda ./arda --mib 20480` on the intended SSD and use the roadmap's 80 GB reduction fixture and process target. For the 100 GB ACE gate use `python3 benchmarks/ace_v2.py --arda ./arda --file-mib 95368` with at least 100 GB available, verified physical file allocation, 128 MiB process limit, no swap, separate cache states, and observed relative error at most `2e-11`. The 160 MiB sample in this cycle establishes a much smaller bounded-memory case. |
| Physical cluster MPI | First record the one-rank baseline. On a verified allocation of two physical nodes, use the existing Slurm/PMIx command with `--min-nodes 2 --verify-pcg --rank-profiles --json`, a shared fixture directory, verified placement, multiple samples and 2/4/8 ranks as supported. Preserve equal problem and tolerance, global residual, recovery/checkpoint evidence, maximum per-rank RSS, payload, wait and strong/weak scaling. A validated multi-node SPD solver is required under the current stable scope. Scope deferral requires an owner decision. |
| Optional accelerator and inference qualification | Follow the prescribed OpenCL Float32 and supported Float64 checks and independent references on physical GPU/iGPU. Retain transfers, energy, thermals and end-to-end equivalence. Test the named 1.1B and chosen 7B GGUFs with hashes, identical tokenizer/context/weight and KV representations, cold/warm storage, peak RAM, TTFT and decode throughput. Leave current experimental areas under their documented scope. |
| Rank metadata and peer-local transport | Source inspection shows four communicator-sized Int32 arrays per CSR rank, or `16P` bytes per rank before provider allocations, and a communicator-wide `MPI_Ialltoallv` even for a short neighbor list. Keep the current reusable halo as a baseline. Compare a graph-based neighborhood exchange or fixed peer list after real node placement, same sparse matrix, same numerical tolerances and separate setup/amortization. This is a scalability investigation. |

[Roadmap hardware profiles and frozen-scope requirements](../../../../ROADMAP.md#physische-laptop-tests-vor-10) · [Large-file gate](../../../../ROADMAP.md#15-ausstehende-abnahmetests-vor-10) · [Physical MPI procedure](../../../MANDOS_VALIDATION.md#0285--mpi-validation) · [Checkpoint and accelerator workflows](../../../ANCALAGON_HPC.md#0258-cluster-acceptance) · [Inference procedure](../../../AINULINDALE_INFERENCE.md#out-of-core-measurement) · [MPI nonblocking neighborhood collectives](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node240.htm)

## Selected reproduction commands

Commands start at the repository root. Use the desired CPU IDs for the host, an isolated scratch directory for binaries, and the named provider's actual dynamic-library directory when the system default differs.

```sh
make -j2 build/blas0-lapack0-sanitize0/arda
make -j2 BUILD=build/review-hpc-openmp OPENMP=1 build/review-hpc-openmp/arda
make -j2 BUILD=build/review-mpi MPI=1 build/review-mpi/arda
make -j2 BUILD=build/review-openblas BLAS=1 LAPACK=1 build/review-openblas/arda

cpu=0
comparison_cpu=1
core_pair=0,1
evidence=docs/reviews/evidence
tools_dir=$(mktemp -d)
cc -std=c11 -O2 "$evidence/validation-scripts/hpc-rss-timer.c" -o "$tools_dir/time"

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 benchmarks/cpu_baseline.py \
  --arda portable=build/blas0-lapack0-sanitize0/arda --cpu "$comparison_cpu" \
  --sizes 128 512 --rounds 5 --interleave
PATH="$tools_dir:$PATH" python3 benchmarks/poisson_aule.py \
  --arda build/blas0-lapack0-sanitize0/arda --cpu "$comparison_cpu" \
  --sizes 16 32 --methods cg multigrid scipy --rounds 3
taskset -c "$cpu" python3 benchmarks/ace_v2.py \
  --arda build/blas0-lapack0-sanitize0/arda --time "$tools_dir/time" \
  --elements 1048576 --rounds 5 --warmups 2 --file-mib 160
taskset -c "$cpu" python3 "$evidence/validation-scripts/hpc-file-spmv.py" \
  build/blas0-lapack0-sanitize0/arda
ldd build/review-openblas/arda
taskset -c "$core_pair" python3 "$evidence/validation-scripts/hpc-blas-thread-cpu.py" \
  build/review-openblas/arda "$evidence/reproductions/hpc-cblas-thread-report.arda"
OMP_THREAD_LIMIT=2 OMP_DYNAMIC=FALSE taskset -c "$core_pair" \
  build/review-hpc-openmp/arda "$evidence/reproductions/hpc-ir-cancellation-policy.arda"
OMP_THREAD_LIMIT=2 OMP_DYNAMIC=FALSE taskset -c "$core_pair" \
  build/review-hpc-openmp/arda --interruptible "$evidence/reproductions/hpc-ir-cancellation-policy.arda"
mpirun --oversubscribe --bind-to none -n 2 build/review-mpi/arda \
  "$evidence/reproductions/hpc-mpi-csr-typed-input.arda"
for ranks in 1 2; do
  python3 benchmarks/ancalagon.py cluster --arda build/review-mpi/arda \
    --grid 24 --scaling strong --ranks "$ranks" --runs 3 \
    --verify-pcg --rank-profiles --mpi-flags='--oversubscribe --bind-to none' --json
done
```
