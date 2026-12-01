# High-performance computing and resource optimization

Review cycle 002, 2026-11-30. Independently verified implementation candidate
`2dedb67c3a01290f8b368f8b0b62d8f35063a555` against the published review
revision `8b93b21cf9b365d4d8bccff67fc79af10035fd4a`. Scope covers the
four HPC findings from Cycle 001 and two related findings from expanded
controls. Another review covers the LSQR performance comparison.
[Cycle 001](../001/HPC.md) · [Implementation handoff](../../IMPLEMENTATION_STATUS.md)

| Finding | Independent disposition | Evidence |
| --- | --- | --- |
| HPC-0001 | Resolved for opaque CBLAS worker provenance | The OpenBLAS worker ran while eager and planned threads remained `mun`. Native serial and two-worker observations were numeric and exact. |
| HPC-0002 | Resolved for the documented bounded file CSR scope | Original grouped and alternating fixtures completed at identical I/O counts and exact results within the previous scratch bound. Greater-than-two-region scatter remains locality-dependent. |
| HPC-0003 | Resolved for the packed CSR ingress contract | Typed, legacy and rank-mixed input passed exact independent tests with checked ownership and collective rejection. HPC-0005 covers a separate inherited halo defect. |
| HPC-0004 | Resolved for interruptible pointwise policy | Plan and run identify serial cancellation. Normal two-worker, workspace-capped and trace paths remain exact. A real SIGINT stops the bounded graph. |
| HPC-0005 | New open High, release-blocking for the approved single-host generic CSR scope | A send-only halo owner causes the receiving rank to hang on default Open MPI 5.0.7. Baseline and candidate both fail. |
| HPC-0007 | New open Low, documentation correctness | The documented eager empty GEMM team differs from the reported latest nonempty operation. |

## Environment and method

Debian 13 on AMD EPYC 9V74 x86-64, GCC 14.2, three visible CPUs, two
CPUs of cgroup quota and 8 GiB cgroup memory. The candidate used separate
default portable, `OPENMP=1` native, optional OpenBLAS/LAPACK and
`MPI=1` builds. The default C flags were
`-std=c11 -O2 -g -Wall -Wextra -Wpedantic -pthread -fPIC`.
The native worker checks pinned CPUs 0–1, set `OMP_THREAD_LIMIT=2` and
`OMP_DYNAMIC=FALSE`, and observed GNU OpenMP. The BLAS probe selected
OpenBLAS 0.3.29 pthread explicitly in the dynamic loader and confirmed
it with `ldd`. The MPI examples used one host with Open MPI 5.0.7,
two or four ranks, and explicit process timeouts. The baseline binary
for comparison was built from the runtime corresponding to the published
review revision. No physical laptop, cold-device storage or cluster was
measured in this scope. DEC-009 defers multi-node qualification for 1.0
and limits claims to actual single-host configurations.
[Approved scope](../../DECISION_REGISTER.md#owner-approvals-for-the-remaining-contracts)

## HPC-0001 — Known native and opaque external team reporting

The original packed 1024² Float64 CBLAS case used an exact analytical
result. Requesting one provider thread yielded no additional task.
With two requested through `OPENBLAS_NUM_THREADS`, Linux observed a
second task accumulate 34 CPU ticks. Both runs reported
`cblas mun mun nae` in the original probe. The first `mun` is the
observed eager team, the second is the planned actual team and `nae`
is the numerical check. The provider owns its thread settings.

A separate 256² fixture checked all elements by exact sum of squared
errors. The portable kernel reported request and observation 1 and 1.
Native OpenMP reported 2 and 2. Changing Arda's own affinity to one CPU
kept the VM-configured value at two and reduced the effective kernel
request and observation to one. Eager and planned CBLAS both reported
unknown for their team information. This verifies the approved
runtime provenance correction without claiming the external provider's
internal team measurement.
[Original probe](../../evidence/reproductions/hpc-cblas-thread-report.arda) ·
[Provider and task observations](../../evidence/results/hpc-cycle002-cblas-observed.txt) ·
[Native and planned controls](../../evidence/results/hpc-cycle002-team-provenance.txt) ·
[Reporting source](../../../../src/compute.c#L73) ·
[Dispatch](../../../../src/dense_gemm.c#L319)

## HPC-0002 — Coalesced file CSR under the original byte cap

The existing 8,192-row fixtures ran with a 128 MiB process address-space
cap, a 192 KiB Arda tensor cap and 98,304 bytes of observed peak tensor
scratch. They were pinned to logical CPU 0. Grouped and alternating row
ordering produced exact Float64 values in both revisions. The two
candidate runs both made 35 positioned reads and 9 output writes
including the header. Both requested 64 KiB of vector payload in two
blocks. The earlier alternating case made 32,777 positioned reads and
8,193 writes, requesting 256 MiB of vector payload. Counts derive
from `strace` on the file descriptors. They measure requests at
the operating-system interface. Warm timing from this shared
development environment does not establish storage-device throughput.
[Cycle 002 records](../../evidence/results/hpc-cycle002-file-spmv.txt) ·
[Baseline rerun](../../evidence/results/hpc-cycle002-file-spmv-baseline.txt) ·
[Exact fixture and trace runner](../../evidence/validation-scripts/hpc-file-spmv.py)

An independent 12,288-row three-region permutation tested the remaining
cache limit. Each region is 32 KiB. Its alternating schedule made
12,288 vector reads for 384 MiB of requested bytes and exact binary
Float64 output. The run passed at exactly 98,304 tensor bytes,
rejected at 98,303 bytes with `memory_budget`, and returned with
zero active scratch after success or rejection. An invalid column in
the last row raised `domain` and left the previous destination and
no staging file. The result is consistent with the two-vector-block
documented limit. Broader scatter and physical cold-storage measurements
remain open performance work within the bounded correctness scope.
[Independent budget and rollback controls](../../evidence/validation-scripts/hpc-cycle002-file-spmv-controls.py) ·
[Observed results](../../evidence/results/hpc-cycle002-file-spmv-controls.txt) ·
[CSR contract](../../../../research/implemented/beyond-ram.md#0212--file-computation)

## HPC-0003 — Packed rank-local input, ownership and collective checks

The original two-rank diagonal fixture accepted both typed inputs and
returned expected rank-local products `[2]` and `[4]`. A new
four-rank rectangular case used a 3×2 matrix and vector `[3,-2]`,
including a wholly empty rank, one rank with matrix rows but no local
vector elements, and packed views at nonzero offsets. Typed, legacy
and mixed-by-rank inputs all gave `[8]`, `[-5]`, `[-11]`, and
`[]`. Changing the owners of the three public input arrays after
construction left the calculation unchanged. A duplicate column
on rank 2 gave `mpi_argument` on all four ranks. Holding only
the live tensor bytes on rank 2 gave `memory_budget` on all ranks,
with no tensor heap increase. All ranks then completed the same
pre-existing matrix product. The probes used normal and GC-stress
execution. The source ingests validated native typed bytes and
constructs separate owned native CSR storage without converting
the typed path to lists. Global index behavior beyond the feasible
physical allocation limit was outside this verification.
[Rectangular and failure-control program](../../evidence/reproductions/hpc-cycle002-mpi-csr.arda) ·
[Observed results](../../evidence/results/hpc-cycle002-mpi-csr.txt) ·
[Packed ingress](../../../../src/dist.c#L328) ·
[Published contract](../../../ANCALAGON_HPC.md#0254-distributed-dense-shards-and-csr)

## HPC-0004 — Pointwise policy and native interruption

On the 65,539-element exact case, ordinary OpenMP inspected and
reported `pointwise`, accepted the two-worker request and used
262,144 bytes. The same request capped at 131,072 bytes reported
one observed worker while preserving exact output. Under
`--interruptible`, inspect and run both reported
`serial_interruptible`, retained the request of two and observed
one worker with 131,072 bytes. Trace identified `serial_trace` and
also used one worker. A portable negative control remained serial
with the ordinary pointwise policy. Every completed run released all
scratch and returned the exact expected array.

An independent 4,194,317-element case with armed native cancellation
received SIGINT after its ready marker. The graph executor emitted
its own `lazy execution did not complete` diagnostic, exited 1
and never wrote the post-execution marker or a result. This checks
the actual bounded graph path, in addition to the reporting fields.
[Exact policy fixture](../../evidence/reproductions/hpc-cycle002-ir-policy.arda) ·
[Policy results](../../evidence/results/hpc-cycle002-ir-policy.txt) ·
[SIGINT harness](../../evidence/validation-scripts/hpc-cycle002-ir-interrupt.py) ·
[SIGINT result](../../evidence/results/hpc-cycle002-ir-interrupt.txt) ·
[Thread policy contract](../../../FEANOR_IR.md#0243-symbolic-algebra-and-parallel-schedules)

## HPC-0005 — A send-only rank stalls a valid distributed CSR product

**High · Open · release-blocking for the approved stable single-host
generic distributed CSR scope.** This is an inherited transport
composition defect, independently reproduced on both revisions.
Single-host qualification still requires correctness for legitimate
one-way numerical halos under the published MPI configuration.

Two ranks hold the upper-triangular matrix `[[2,-1],[0,4]]` and
vector `[3,-2]`. The product is `[8,-8]`. Rank 0 has one ghost and
no sends. Rank 1 has one outgoing value and no ghosts. Under default
Open MPI 5.0.7, both revisions print the expected halo counts. Rank 1
prints `[-8]` while rank 0 remains blocked. The launcher exits 124
under a four-second deadline in both runs. The example uses ordinary
boxed CSR ingress and strictly sorted indices, so the packed ingress
addition is independent of the failure.
[Minimal two-rank Arda program](../../evidence/reproductions/hpc-cycle002-mpi-send-only-halo.arda) ·
[Baseline and candidate observations](../../evidence/results/hpc-cycle002-mpi-send-only-halo.txt)

Arda sets the send pointer to `halo + a->ghosts` and the receive
pointer to `halo`. The pointers coincide when `ghosts == 0`,
including on a rank with a nonempty outbound count array. The
tested Open MPI libnbc code interprets equal, non-`MPI_BOTTOM`
pointers as in-place. Its in-place schedule follows receive counts,
so the sender's zero counts omit the matching transfer. The
standalone MPI C control uses the same two rank counts in both modes.
Distinct valid addresses return exact products, exit 0. Giving only
the send-only rank the same address for its zero-receive and active-send
regions returns only the sender's product and hits the same deadline.
This causally distinguishes the transport behavior from memory budget,
GC, tensor representation or numerical arithmetic.
[Halo exchange and wait](../../../../src/dist.c#L470) ·
[MPI C positive and negative control](../../evidence/reproductions/hpc-cycle002-mpi-transport-control.c) ·
[Transport control results](../../evidence/results/hpc-cycle002-mpi-transport-control.txt) ·
[Open MPI v5.0.7 alias detection](https://github.com/open-mpi/ompi/blob/v5.0.7/ompi/mca/coll/libnbc/nbc_internal.h#L580-L594) ·
[Open MPI v5.0.7 schedule selection](https://github.com/open-mpi/ompi/blob/v5.0.7/ompi/mca/coll/libnbc/nbc_ialltoallv.c#L113-L130)

Use distinct valid send and receive addresses for the collective even
when one region's counts are zero. Two separate local dummy objects
can cover zero regions without added tensor workspace or extra
collectives. A deliberately separate transport scratch allocation is
another option with resource and lifetime cost. For acceptance, the
fixture must finish with both exact outputs under the deadline on
default Open MPI, and one-way, bidirectional, isolated and empty rank
cases must pass with both packed and legacy ingress. Exercise the
shared path through `dist.run_spmv` and generic distributed
verification, as well as the existing SPD and budget regressions.
Keep the observed output and qualify another supported MPI provider
if available. Scope alternatives include explicitly narrowing the
stable optional MPI operations, subject to owner approval.
[Distributed residual caller](../../../../src/dist.c#L724) ·
[Planned SpMV caller](../../../../src/dist.c#L989)

## HPC-0007 — Empty eager GEMM documentation and latest observation

**Low · Open · documentation correction.** The public historical kernel
guide says that an empty packed call reports one worker. On the candidate,
eager Float64 `[2,0] × [0,2]` produces exact zeros. A fresh VM retains
unknown telemetry after the operation. After an observed two-worker
OpenMP multiplication, the same empty call retains the prior count two.
The implementation returns before updating eager telemetry, so the field
represents the latest executed nonempty packed product. The planned
empty path owns a different no-kernel run record. Update the eager
contract and add a regression covering the initial and prior-observation
cases. Alternatively make eager empty calls explicitly report a
zero-work event with consistent backend and requested/observed
meaning. This issue does not invalidate HPC-0001's positive proof for
actual CBLAS work.
[Published sentence](../../../../research/implemented/transforms-and-kernels.md#0182-controlled-cpu-parallelism) ·
[Portable and OpenMP evidence](../../evidence/results/hpc-cycle002-team-provenance.txt) ·
[Eager early return](../../../../src/dense_gemm.c#L319)

## Reproduction

The bounded probes are standalone review files. Key commands below
start at the candidate repository root. Adjust CPU IDs and installed
provider directories for the target system. MPI transport uses
development headers and the same linked runtime as the candidate.

```sh
evidence=docs/reviews/evidence
portable=build/blas0-lapack0-sanitize0/arda
mpi=build/review-mpi/arda
blas=build/review-openblas/arda
native=/workspace/work/arda-hpc-cycle002-openmp/arda

taskset -c 0 python3 "$evidence/validation-scripts/hpc-file-spmv.py" "$portable"
taskset -c 0 python3 "$evidence/validation-scripts/hpc-cycle002-file-spmv-controls.py" "$portable"

ldd "$blas"
taskset -c 0,1 python3 "$evidence/validation-scripts/hpc-blas-thread-cpu.py" \
  "$blas" "$evidence/reproductions/hpc-cblas-thread-report.arda"
OMP_THREAD_LIMIT=2 OMP_DYNAMIC=FALSE taskset -c 0,1 "$native" \
  --gc-stress "$evidence/reproductions/hpc-cycle002-ir-policy.arda"
OMP_THREAD_LIMIT=2 OMP_DYNAMIC=FALSE taskset -c 0,1 "$native" \
  --gc-stress --interruptible "$evidence/reproductions/hpc-cycle002-ir-policy.arda"
OMP_THREAD_LIMIT=2 OMP_DYNAMIC=FALSE taskset -c 0,1 python3 \
  "$evidence/validation-scripts/hpc-cycle002-ir-interrupt.py" "$native"

timeout -k 2s 15s mpirun --oversubscribe --bind-to none -n 4 \
  "$mpi" --gc-stress "$evidence/reproductions/hpc-cycle002-mpi-csr.arda"
timeout -k 2s 4s mpirun --oversubscribe --bind-to none -n 2 stdbuf -oL \
  "$mpi" "$evidence/reproductions/hpc-cycle002-mpi-send-only-halo.arda"
```

Focused repository regressions ran 17 portable cases and 10 native
OpenMP cases, with one LLVM omission in each configuration, five
OpenBLAS cases, and the four-rank MPI packed-ingress test. All 31
executed cases passed. [Focused regression transcript](../../evidence/results/hpc-cycle002-targeted-regressions.txt)
