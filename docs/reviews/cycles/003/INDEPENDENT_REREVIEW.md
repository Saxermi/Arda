# Cycle 003 · Independent re-review

**Merge recommendation — HOLD** at `8ea98abaf06c1b7cbad92488668bb328ddce45b6`. The original solver, VJP and sparse-ownership witnesses pass. The CSR change introduces a retained-backward budget recovery regression, ARCH-0006, that needs correction before merge. **Arda 1.0 recommendation — NO-GO.** The owner makes the merge and release decisions.

The fix branch pointed to the reviewed candidate. Its ancestry contains the published review `5a40bd7afebd0b7d3ea48c30c7e0a805cdeacfee` and the production baseline `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`, the PR #17 merge. The board reproduced all three original defects on production before testing the candidate. All checks ran locally. Replay association, planner scope, final API/ABI approval and physical qualification remain open in their existing tracks. [Baseline review](SUMMARY.md) · [Implementation evidence](IMPLEMENTATION_RESULTS.md) · [Independent fixtures and logs](../../evidence/cycle-003/independent-8ea98ab/README.md)

## Finding verdicts

| Finding | Verdict | Independent result |
| --- | --- | --- |
| ARCH-0001 | **Pass.** | Production reported false success in 18 of 24 strict local cases. The candidate refused `1e-18` in all 24. The oracle decoded stored binary64 and found exact residual `2^-54`. All 72 exact, achievable-tolerance and zero-RHS controls passed under normal and stress GC. Mixed refinement refused `1e-35` at exact residual `2^-104`. The two-rank PCG probe completed inside 15 seconds and agreed with `dist.verify` at both tolerances. The rank-output oracle independently computed relative residual `2^-54` for both solves. All 72 prior least-squares permutations, six inconclusive cases, scalar startup checks and applicable receipt controls retained their expected decisions. Structured least-squares stationarity remains outside the certificate. |
| ARCH-0002 | **Direct CSR VJP verified. Closure held for ARCH-0006.** | Production lost the exact gradient of two. The candidate returns `[2]` for fixed and explicit coefficients and signed-stride seeds. The signed-stride coefficient derivative is `[1,2,-1]` in canonical order. An exact independent dense calculation gave `Jv=[7,28]`, `Jᵀu=[7,7]` and both inner products 63. The direct VJP needed 64 extra bytes on this build. At 63 bytes it rejected with zero extra live bytes, then immediately succeeded at 64. Normal and stress GC passed across portable, sanitized and CBLAS/LAPACK builds. |
| ARCH-0004 | **Pass.** | Production retains eight unpublished bytes on failed NumC, tracked Float64, explicit-values and SpMM calls. Ordinary typed Float64 is the passing control. The candidate releases those bytes before catch in all five paths. Same-cap retries return `[6]`, and the original inputs and previously published result remain valid. Normal and stress GC passed, including ASan/UBSan. |

## ARCH-0006 · Retained CSR backward leaves staged gradients charged

Run the [minimal reproduction](../../evidence/cycle-003/independent-8ea98ab/arch-0006-retained-budget.arda) without `--gc-stress`. It uses a three-entry CSR column `[2,3,4]`, a tracked input `[1]` and seed `[1,1,1]`. The analytic retained gradient is nine.

| Operation | Production | Candidate | Required after correction |
| --- | --- | --- | --- |
| Retained backward with 63 extra bytes | `[9]` | `memory_budget`, 32 bytes still charged | `memory_budget` with zero extra live bytes on this build |
| Immediate retry with 64 extra bytes | `[9]` | `memory_budget`, 64 bytes still charged | `[9]` without explicit collection |

A fresh candidate call succeeds at 64 bytes. An explicit collection lets the original retry succeed. Under stress GC the first catch still sees 32 extra live bytes, and collection during later operations can let the retry succeed. The normal-GC regression reproduced under portable, ASan/UBSan and CBLAS/LAPACK. [Collection controls](../../evidence/cycle-003/independent-8ea98ab/retained-budget-controls.log)

Retained backward stages 32 bytes of gradients. The added compensated sweep then needs 32 bytes of scratch. Its buffer checkpoint starts after the gradients are staged, so a scratch admission failure leaves those gradients charged until collection. Give the operation a cleanup or admission rule that covers the staged state when allocation fails. Preserve previous gradients, saved inputs, tape usability, error codes and compensated arithmetic. Exercise the retained and direct paths at the measured budget boundary, with normal and stress GC and focused sanitizers. Include an existing gradient and `consume:true` control so a failed call leaves both the previous gradient and the tape available. [Retained staging](https://github.com/Saxermi/Arda/blob/8ea98abaf06c1b7cbad92488668bb328ddce45b6/src/autodiff.c#L1201) · [Compensation allocation](https://github.com/Saxermi/Arda/blob/8ea98abaf06c1b7cbad92488668bb328ddce45b6/src/autodiff.c#L827)

## Local suites and ABI

Debian 13.7 x86-64, GCC 14.2, Intel Xeon Platinum 8573C, two-CPU quota and 8 GiB cap. CBLAS/LAPACK used Debian Netlib 3.12.1. The MPI configuration used Open MPI 5.0.7 on one host.

| Configuration | Passed | Skips and limits |
| --- | --- | --- |
| Portable | 440 core, 108 reference and all 8 Python embedding tests. Static/shared hosts, static/shared allocation faults, relocated installation and generated sources passed. | 2 core and 21 reference skips. |
| ASan/UBSan | 439 core and 108 reference cases. Focused fixtures, both ordinary host linkages and the static fault harness passed with leak detection and fatal diagnostics. | 3 core and 21 reference skips. The previously unqualified shared allocation-fault harness was outside this run. |
| CBLAS/LAPACK | 439 core and 120 reference cases, including LAPACK spectral references. | 3 core and 9 reference skips. |
| MPI | All 28 suite cases with 1, 2 or 4 ranks. The strict PCG and prior distributed receipt witnesses passed their deadlines. | Single host. |

Core skips were OpenCL, LLVM and unavailable shared frontend loading when applicable. Reference skips were optional JAX, GGUF and SafeTensors, plus LAPACK-only features on builds without LAPACK. The C header and linker map are byte-identical to production. All 36 dynamic export entries including the `ARDA_1` version node match. `git diff --check` passed. This is compatibility evidence for the checked binaries. Final ABI approval remains open. [Suite summary](../../evidence/cycle-003/independent-8ea98ab/suite-summary.log) · [Versioned exports](../../evidence/cycle-003/independent-8ea98ab/candidate.exports)

## Matched-accuracy performance and the physical campaign

Three independent runs used the saved `benchmark_krylov.py` at 11 alternating pairs per run and one thread. The serial tests used CPU 0 and the MPI ranks used CPUs 0 and 1. Medians cover 12 serial solves or eight MPI solves. Accuracy, iteration and memory metrics matched between builds across all runs.

| Workload | Three median pairs in ms, production → candidate | Iterations | Relative residual | Max solution error | Workspace / peak budgeted bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| NumC CG | 2.646→2.828 · 2.849→2.770 · 2.718→2.809 | 9 | `1.589e-11` | `2.980e-11` | 3,840 / 225,280 |
| NumC GMRES | 2.226→2.011 · 2.258→2.179 · 2.442→1.978 | 9 | `1.586e-11` | `3.035e-11` | 51,688 / 273,128 |
| Typed CG | 16.198→15.020 · 16.522→15.841 · 16.485→16.336 | 9 | `1.589e-11` | `2.980e-11` | 3,840 / 15,360 |
| CSR CG | 8.428→8.540 · 8.304→10.025 · 9.046→8.879 | 16 | `2.483e-11` | `7.204e-10` | 98,304 / 327,680 |
| Two-rank CG | 6.229→6.851 · 6.491→6.947 · 6.598→6.813 | 16 | `2.483e-11` | `7.204e-10` | 65,552 / 311,340 per rank |

CSR CG timing was +1.3%, +20.7% and −1.8%. Two-rank CG was 3.3%–10.0% slower. Peak values are Arda tensor-budget counters, and MPI workspace is derived from admitted buffers. Process RSS was outside the benchmark. Carry the timing investigation into the controlled laptop campaign under EXT-01, after independent correctness clearance. Rerun the corrected retained-backward case there as a release smoke check. [Paired samples](../../evidence/cycle-003/independent-8ea98ab/README.md#benchmark) · [Physical timing follow-up](../../EXTERNAL_VALIDATION.md#cycle-003-matched-accuracy-timing-on-the-laptop)
