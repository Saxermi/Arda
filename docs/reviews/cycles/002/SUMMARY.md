# Cycle 002 · Independent review of the Cycle 001 fixes

- **Candidate** `2dedb67c3a01290f8b368f8b0b62d8f35063a555` on `fix/arda-1.0-cycle-001`.
- **Published review baseline** `8b93b21cf9b365d4d8bccff67fc79af10035fd4a`.
- **Merge recommendation** Hold the branch for four correctness fixes and independent recheck.
- **Arda 1.0 release recommendation** **NO-GO.** The candidate has open numerical verification, tensor budget and qualified single-host MPI failures. Other release evidence is still pending.

Of the 22 original findings, 15 are independently verified within their approved scopes and seven are partially verified. The original inverse FFT overflow correction passed. Its verdict is partial because stable handling of out-of-envelope results was part of the original acceptance criterion. This accounts for the change from the interim 16/6 tally. Eight additional findings are recorded, including four merge blockers. [All 22 verdicts, commits and evidence](VERDICTS.md) · [Current registry](../../FINDINGS_REGISTRY.md) · [Return to implementation](RETURN_TO_IMPLEMENTATION.md)

## Merge blockers on the candidate

| Finding | Minimal observed case | Severity and origin |
| --- | --- | --- |
| **QA-0002 · False verified receipts** | With `A=[2^100,2,-2^100,0]`, `x=[1,1,1,1]`, and `b=[0]`, the exact absolute residual is `2`. NumC, typed and CSR paths report `0` at `atol=1e-10`. The native receipt passes MathDoc publication and causes a false successful replay. Separate eigen, SVD and two-rank MPI witnesses reproduce the numerical mechanism. | High. The arithmetic weakness is inherited. The candidate extends its impact to new native receipt and replay interfaces. [Local and spectral](VERIFICATION.md) · [MPI](COHERENCE.md) · [Replay](DEVELOPER_EXPERIENCE.md) |
| **NUM-0005 · LSQR/LSMR startup regression** | For `A=[[1e-200]]` and `b=[1e-200]`, the exact solution is `1`. The baseline solves it in one iteration. The candidate returns `0` at iteration zero in NumC, typed and CSR. Initial `Aᵀb` is narrowed before normalization. | High. Introduced by the candidate. [Scalar fixture and controls](NUMERICAL.md#num-0005--raw-normal-rhs-narrows-before-krylov-normalization) |
| **SAFE-0005 · Tensor-cap overcommit** | Under a 524,288-byte cap with an idle 524,288-byte workspace, allocating the same payload size temporarily brings live payload plus workspace to 1,048,576 bytes. The peak counter still reads 524,288. Both the NumC and C copy paths reproduce it. | High. Introduced by the candidate. [Allocation trace and controls](RUNTIME_SAFETY.md) |
| **HPC-0005 · Single-host MPI halo hang** | Distribute `A=[[2,-1],[0,4]]` and `x=[3,-2]` over two ranks. Exact output is `[8,-8]`. The rank that only sends completes, while the receiver times out on Open MPI 5.0.7. A transport control with distinct buffers passes. | High. Reproduced on baseline and candidate. Blocks the single-host configuration under qualification. [Two-rank reproduction and transport control](HPC.md#hpc-0005--a-send-only-rank-stalls-a-valid-distributed-csr-product) |

### Additional findings

| Finding | Reproduction and status | Merge and release effect |
| --- | --- | --- |
| **HPC-0006 · Dense LSQR overhead** | Eight equal-accuracy 160×64 dense solves took a median 47.6 ms on the candidate versus 10.8 ms on the baseline. Both used 40 iterations and reached maximum solution error below `9e-11` in the matched case. A separate specialist benchmark found 3.39× end-to-end overhead. | Medium. Release performance qualification remains open. The roadmap allows a documented and measured exception. [Independent benchmark](../../evidence/cycle-002/benchmark_lsqr.py) · [Raw timings](../../evidence/cycle-002/lsqr-benchmark.json) · [Second benchmark](NUMERICAL.md) |
| **DX-0005 · Reproducible build gap** | Build the pinned source with the same default flags in two source paths. ELF hashes differ and `DW_AT_comp_dir` differs. | Medium. Verify a canonical release build recipe before signing off on reproducible artifacts. [Build identity evidence](../../evidence/results/developer-build-id-002.txt) |
| **LANG-0004 · Embedded source depends on directed rounding** | Parse the midpoint `1+2^-53` in two C host runs with `FE_DOWNWARD` and `FE_UPWARD`. The two binaries round to different Float64 neighbors in both revisions. The explicit machine-text API preserves the caller’s state and uses nearest-even. | Medium. Define or document the source-literal contract before freeze. Default-nearest qualification can proceed. [Language verification](LANGUAGE.md) |
| **HPC-0007 · Empty eager GEMM team observation** | An empty product first leaves the observed team unknown. After a two-worker product, an empty product retains `2`. The guide says it reports `1`. | Low. Reconcile the documentation and telemetry before freezing the surface. [Worker observations](HPC.md#hpc-0007--empty-eager-gemm-documentation-and-latest-observation) |

## Evidence and limits

| Local configuration | Independent result |
| --- | --- |
| Portable | 432 of 434 core cases passed with two skips. 115 of 127 reference cases passed with 12 skips. [Core](../../evidence/cycle-002/test.log) · [References](../../evidence/cycle-002/test-reference.log) |
| OpenBLAS/LAPACK build | 431 of 434 core cases passed with three skips. All 127 reference cases passed. [Core](../../evidence/cycle-002/openblas-core.log) · [References](../../evidence/cycle-002/openblas-numerical.log) |
| ASan/UBSan | 431 of 434 core cases passed with three skips. 115 of 127 reference cases passed with 12 skips. [Core](../../evidence/cycle-002/sanitizer-core.log) · [References](../../evidence/cycle-002/sanitizer-numerical.log) |
| Open MPI 5.0.7 | All 25 configured suite cases passed on one host. The separate send-only halo and false-receipt checks failed. [Suite](../../evidence/cycle-002/mpi.log) · [Targeted HPC](HPC.md) · [Targeted receipts](COHERENCE.md) |
| API and package | Eight Python interop tests and C host and allocation-fault tests passed. Relocated CLI, static/shared C, Python and notebook probes passed on the tested platform. The install quickstart and the locked-package editor identity test still need work. [API logs](../../evidence/cycle-002/) · [Installed workflows](DEVELOPER_EXPERIENCE.md) |

The original LSQR/LSMR witness now passes all 72 combinations of method, storage representation, order and scale, with the independently recomputed residuals in agreement. The inconclusive case refuses to report convergence. Eigen scaling and report preservation, range-safe dispersion, cache-aware typed operator inputs and the scoped C ABI changes passed their targeted checks. These results cover the tested configurations and fixtures. [Environment](../../evidence/cycle-002/environment.txt) · [Numerical reference](NUMERICAL.md) · [Runtime](RUNTIME_SAFETY.md) · [Compiler and locale](LANGUAGE.md)

## Release gates still open

- Verify corrective commits for all four blockers, including false native receipts in replay and single-host MPI. Retain exact numerical references, memory admission and observed peak controls, and hard deadlines for asymmetric halo tests. [Return to implementation](RETURN_TO_IMPLEMENTATION.md)
- Qualify LSQR performance or record a justified exception. Finalize the 0.29 API inventory and public ABI/tooling contracts. Complete declared-platform clean-build, install and artifact reproducibility evidence, independent cross-machine replay and the scoped usability pilots. [Release gate](../../RELEASE_GATE.md)
- After independent clearance and merge, agree on a pinned physical laptop acceptance campaign sized to available RAM and SSD. Record the evidence and limits for any scaled workloads. Physical multi-node MPI is owner-deferred and nonblocking under DEC-009. [External validation](../../EXTERNAL_VALIDATION.md) · [Owner dispositions](../../DECISION_REGISTER.md#owner-dispositions-after-cycle-001)

The reviewed candidate pin is unchanged. The cycle records and implementation handoff are review-worktree files.
