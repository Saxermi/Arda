# Findings registry

Generated from [findings.json](findings.json). Record changes in the structured source.

| Finding | Severity | Release effect | Status |
| --- | --- | --- | --- |
| [LANG-0001](#lang-0001) · Host numeric locale silently changes Arda source semantics | High | Yes for language and public C/Python API | Open |
| [LANG-0002](#lang-0002) · Negation and comparison precedence is surprising and under-specified | Medium | Owner decision before language freeze | Awaiting owner decision |
| [LANG-0003](#lang-0003) · Default Float64 text drops round-trip precision and scalar type | Medium | Owner decision before text API freeze | Awaiting owner decision |
| [NUM-0001](#num-0001) · Dense variance and standard deviation lose accuracy and representable results | High | Yes for stable descriptive statistics | Open |
| [NUM-0002](#num-0002) · LSQR and LSMR falsely certify a wrong least-squares solution | Critical | Yes for stable solver and verification contracts | Open |
| [NUM-0003](#num-0003) · Spectral residual normalization degenerates near zero spectrum | Medium | Owner decision before spectral verification freeze | Awaiting owner decision |
| [NUM-0004](#num-0004) · Inverse FFT overflows before restoring the output scale | Medium | Yes if unrestricted stable IFFT remains in scope | Awaiting owner decision |
| [QA-0001](#qa-0001) · Eigenpair verification falsely passes after harmless vector rescaling | High | Yes for stable scientific verification and reporting | Open |
| [SAFE-0001](#safe-0001) · Managed heap cap rejects a live working set that fits | High | Yes for stable managed memory budgets | Open |
| [SAFE-0002](#safe-0002) · Transient module startup limit leaves the same VM permanently unable to import it | High | Owner decision before persistent embedding stabilization | Awaiting owner decision |
| [SAFE-0003](#safe-0003) · Recoverable allocation failure terminates a native embedding process | High | Yes for public in-process C ABI | Open |
| [SAFE-0004](#safe-0004) · Failed LU retains private workspace until collection | Medium | No independently, fix with budget and ownership work | Open |
| [HPC-0001](#hpc-0001) · Eager CBLAS provenance reports one worker when the provider uses more | Medium | Before freezing the eager provenance field | Awaiting owner decision |
| [HPC-0002](#hpc-0002) · File CSR row ordering amplifies bounded vector I/O | Medium | No under a documented bounded correctness-first scope | Open |
| [HPC-0003](#hpc-0003) · Generic distributed CSR requires boxing packed typed inputs | Medium | Conditional on stable generic bulk CSR ingestion | Awaiting owner decision |
| [HPC-0004](#hpc-0004) · Interruptible pointwise IR silently reduces the requested thread count | Low | No | Open |
| [DX-0001](#dx-0001) · Executable-only install omits advertised CLI tools and stable ABI distribution | High | Yes for 1.0 packaged tools and public ABI | Open |
| [DX-0002](#dx-0002) · Editor resolves bare standard imports differently from runtime | Medium | Conditional on stable scientific editor provenance | Open |
| [DX-0003](#dx-0003) · Scientific file paths inherit the caller directory during project runs | Medium | No after explicit contract, owner decision if defaults change | Awaiting owner decision |
| [DX-0004](#dx-0004) · Input verification receipts do not establish run identity or cross-machine replay | High | Yes for stable reproducibility claims | Awaiting owner decision |
| [COH-0001](#coh-0001) · Equivalent Float64 representations do not compose under tight budgets | High | Yes for intended typed Float64 and operator composition | Awaiting owner decision |
| [COH-0002](#coh-0002) · Native and distributed verification results lack a common MathDoc receipt | Medium | Yes for claimed stable verified distributed reporting | Awaiting owner decision |

## LANG-0001

### Host numeric locale silently changes Arda source semantics

Language correctness defect · High severity · High confidence · Medium implementation complexity.

**Origin** Programming Language and Compiler Engineering. Contributors include Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Lexer, embedding, numeric text.

**Expected** The same source produces identical tokens, values and types regardless of the embedding host numeric locale.

**Observed** Embedded len([1,5]) changes from 2 to 1 in de_DE.utf8, 1.5 rejects as a numeric literal, and scalar text changes separators.

**Impact** Host configuration can quietly alter scientific inputs and argument counts.

**Evidence** Experimentally reproduced and traced to source. [LANGUAGE](cycles/001/LANGUAGE.md)

**Source locations** src/lexer.c:239–256 numeric literal scanner, src/host.c:152–164 host frontend, src/native.c numeric conversions.

**Recommended work** Use locale-independent conversion after lexical boundary detection, and isolate machine-text and presentation contracts.

**Alternatives** Bounded decimal grammar with a dedicated parser · Locale-specific conversion object where portable.

**Trade-offs** An explicit grammar improves predictability and diagnostics. Platform locale APIs need a portable fallback.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Exercise CLI, C API, Python, editor/frontend, serialization and concurrent independent VMs under C and comma-decimal locales.

**Acceptance** Identical token streams, types, binary Float64 values and machine output with source decimal point/comma rules, leaving process locale intact.

**Release effect** Yes for language and public C/Python API. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** LANG-0003.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## LANG-0002

### Negation and comparison precedence is surprising and under-specified

Language consistency defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Programming Language and Compiler Engineering.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Lexer, parser, formatter, language specification.

**Expected** A published precedence and comparison-chain contract produces unambiguous predicates.

**Observed** Word not binds as tightly as !, so not 3 in [1,2] yields false. Chained ordered comparisons parse and fail at runtime on a Boolean/number comparison.

**Impact** Readable filters and assertions can silently select the wrong values.

**Evidence** Experimentally reproduced and traced to source. [LANGUAGE](cycles/001/LANGUAGE.md)

**Source locations** src/lexer.c:38–40 keyword aliases, src/parser.c:226–267 comparison and unary rules.

**Recommended work** Give word not Boolean precedence below comparisons and keep symbolic ! tight. Reject unsupported chains at parse time.

**Alternatives** Keep one tight negation operator and publish mandatory parentheses for predicate negation · Implement mathematical chained comparisons with one evaluation per operand.

**Trade-offs** Splitting precedence affects unparenthesized expressions. Chaining increases language expressiveness and compiler work.

**Architecture** Keep the existing runtime boundary. **Compatibility** Potential breaking precedence change for unparenthesized word negation. **Migration** Parenthesize affected expressions when preserving the current evaluation order.

**Proposed validation** Test AST, formatting, membership and equality, short circuit, alias spellings and side-effect counts.

**Acceptance** Grammar and public tooling share documented truth tables for negation and chains, with a targeted diagnostic for unsupported forms.

**Release effect** Owner decision before language freeze. **Owner approval** Required. **Status** Awaiting owner decision.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## LANG-0003

### Default Float64 text drops round-trip precision and scalar type

API design concern · Medium severity · High confidence · Medium implementation complexity.

**Origin** Programming Language and Compiler Engineering.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Scalar formatting, conversion, VM.

**Expected** Scientific interchange has an explicit locale-independent text path that round-trips declared Float64 values.

**Observed** The successor of 1 prints as 1 and cannot round-trip via str/num. Value 3.0 may round-trip as Int64.

**Impact** Copied printed results and text APIs can misrepresent numerical results and types.

**Evidence** Experimentally reproduced and traced to source. [LANGUAGE](cycles/001/LANGUAGE.md)

**Source locations** src/vm.c Float64 printing, src/native.c numeric conversion.

**Recommended work** Keep compact display and provide a lossless, typed machine format with a defined exceptional-value contract.

**Alternatives** Make canonical shortest round-trip Float64 text the default · Keep human display and specify binary output as the sole lossless interchange.

**Trade-offs** Separate presentation and interchange limit existing output changes. A default change reduces accidental loss and increases migration.

**Architecture** Keep the existing runtime boundary. **Compatibility** Potential CLI golden/output change if default text changes. **Migration** Publish a crosswalk for display, parse and interchange APIs.

**Proposed validation** Round-trip signed zero, neighboring values, subnormal/large finite values, nonfinite values under policy and Int64 limits.

**Acceptance** Declared machine path round-trips finite Float64 bits, preserves scalar type where promised, and is locale independent.

**Release effect** Owner decision before text API freeze. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** LANG-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## NUM-0001

### Dense variance and standard deviation lose accuracy and representable results

Numerical accuracy or stability defect · High severity · High confidence · Medium implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** numc.var, numc.std, stats.

**Expected** Representable spread remains finite and nonzero under large and small scaling. Offset cases agree with the documented population convention.

**Observed** numc.std returns infinity and zero for ±1e200 and ±1e-200. A Float64 offset case gives variance 0.8889973958333334 instead of 8/9. Stats controls agree with reference.

**Impact** Dispersion and downstream normalizations can be silently wrong for finite inputs.

**Evidence** Experimentally reproduced and traced to source. [NUMERICAL](cycles/001/NUMERICAL.md)

**Source locations** src/scientific.c dense statistic implementations, src/stats.c, src/moments.h.

**Recommended work** Share a range-safe centered/scaled moment kernel and compute standard deviation before any range-limited variance output conversion.

**Alternatives** Scale-and-shift two-pass method · Parallel weighted moment merges with defined accumulator semantics.

**Trade-offs** A shared implementation reduces drift. Robust handling needs tested behavior where long double has Float64 range.

**Architecture** Reuse a documented moments kernel across dense, streaming and statistical entry points. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Compare analytic and exact rational magnitudes, reductions across chunking, offset cases, sample/population variants and supported platforms.

**Acceptance** Fixture standard deviations agree to 5e-15 relative tolerance and offset variance to 5e-15 relative tolerance. Publish NaN/Inf and genuine output-range semantics.

**Release effect** Yes for stable descriptive statistics. **Owner approval** Routine corrective work within contract. **Status** Open.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## NUM-0002

### LSQR and LSMR falsely certify a wrong least-squares solution

Mathematical correctness defect · Critical severity · High confidence · High implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing. Contributors include Software Quality, Robustness Testing and Verification, Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Dense and CSR transpose, LSQR, LSMR, solver reports.

**Expected** For a full-rank condition-1 column of ones, the minimizer is 1/3 and the documented normal residual describes the returned vector.

**Observed** For b=[2^53,1,-2^53], dense and CSR report convergence at x≈0.47140452079103173 with normal residual zero. The exact normalized normal residual is ≈0.4142135623730952. Row reordering changes the transpose result.

**Impact** An important scientific workflow can claim a wrong returned solution is independently certified.

**Evidence** Experimentally reproduced and traced to source. [NUMERICAL](cycles/001/NUMERICAL.md)

**Source locations** src/linop.c dense and sparse transpose callbacks, src/krylov.c least-squares iterations, src/solver.c final recomputation.

**Recommended work** Use reliable accumulation and cancellation-aware true-residual recomputation. Return explicit uncertain/nonconverged status if the residual cannot be certified.

**Alternatives** Compensated or pairwise reductions where error is bounded · Selective higher-precision/binned accumulator for certification · Disclose the numerical envelope and refuse certification outside it.

**Trade-offs** Dense fast paths and sparse transpose workspace require separate benchmarks. Wider precision by itself may be platform dependent.

**Architecture** Define accurate operator reductions and a host-independent residual verification contract. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Exact arithmetic oracle with row permutations and dense, typed, CSR paths. Verify both residual families and condition-1 reference solution.

**Acceptance** No representation or ordering falsely converges. A converged result matches 1/3 within 1e-12 and meets independently recomputed stopping criteria. An unresolved case reports nonconvergence.

**Release effect** Yes for stable solver and verification contracts. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** COH-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## NUM-0003

### Spectral residual normalization degenerates near zero spectrum

Scientific methodology concern · Medium severity · High confidence · Medium implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Eigen/SVD verification, error metrics.

**Expected** A low-backward-error eigenpair or singular triplet has an interpretable diagnostic near zero spectrum.

**Observed** The documented local-relative metric rejects a rounded null vector for [[1,3],[3,9]] with residual 1 despite operator-norm-scaled residual about 1.76e-17.

**Impact** One diagnostic can be mathematically consistent and misleading for zero-spectrum science.

**Evidence** Mathematically demonstrated and experimentally reproduced; design recommendation. [NUMERICAL](cycles/001/NUMERICAL.md)

**Source locations** src/solver_verify.c spectral formulas, research/implemented/aule-solvers.md verification contract.

**Recommended work** Expose a normwise backward-error metric alongside the current metric and define behavior when operator norm cannot be certified.

**Alternatives** Keep current criterion with explicit nullspace warning · Replace the default stopping metric with a versioned normwise contract.

**Trade-offs** Reliable norm information may be unavailable or expensive for matrix-free operators. Additive structured metrics protect interpretation.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additional metric is compatible. Changing the default verification verdict requires migration notes. **Migration** No mandatory user migration expected.

**Proposed validation** Use known nullspace, near-zero eigenvalues, singular triplets and the genuine wrong-pair case from QA-0001.

**Acceptance** Reports distinguish local-relative and normwise denominators and state which threshold governs verification. Unavailable norm stays explicitly unavailable.

**Release effect** Owner decision before spectral verification freeze. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** QA-0001, COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## NUM-0004

### Inverse FFT overflows before restoring the output scale

Numerical accuracy or stability defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** calc.ifft, tensor.ifft, FFT kernel.

**Expected** For [1e308,1e308], inverse FFT yields finite [1e308,0] under the documented normalization.

**Observed** Unnormalized butterfly overflows and final scaling leaves infinity. Small and subnormal controls work.

**Impact** Finite spectral data may yield nonfinite time-domain output without a range warning.

**Evidence** Experimentally reproduced and traced to source. [NUMERICAL](cycles/001/NUMERICAL.md)

**Source locations** src/calculus.c radix-2 FFT inverse scaling, src/typed_tensor.c FFT dispatch.

**Recommended work** Use staged or adaptive power-of-two scaling with exponent-range verification and retain subnormal accuracy where representable.

**Alternatives** Bound the documented input envelope and diagnose excursions · Use a wider or externally validated transform path where available.

**Trade-offs** Scaling per stage protects high magnitudes and can erase very small values. Exact normalization and exceptional values need dedicated tests.

**Architecture** Keep the existing runtime boundary. **Compatibility** A documented range restriction would narrow an existing API claim. **Migration** No mandatory user migration expected.

**Proposed validation** Check binary Float64 outputs against exact size-two and independent larger finite transforms, mixed exponents and subnormals.

**Acceptance** Representable large/subnormal fixtures satisfy the stated error/range contract for calc and typed paths. Out-of-envelope results receive a documented diagnostic.

**Release effect** Yes if unrestricted stable IFFT remains in scope. **Owner approval** Required. **Status** Awaiting owner decision.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## QA-0001

### Eigenpair verification falsely passes after harmless vector rescaling

Mathematical correctness defect · High severity · High confidence · Medium implementation complexity.

**Origin** Software Quality, Robustness Testing and Verification. Contributors include Numerical Mathematics and Scientific Computing, Chief Language Coherence, Completeness and Integration Architect, Chair.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** solver.verify_eigen, operator apply, MathDoc.

**Expected** For A=[1e-200], λ=2e-200 and any nonzero scalar vector, normalized residual is exactly 1/3 and must fail tolerance 1e-10.

**Observed** x=[1] gives 1/3 and fails. x=[1e-200] gives zero and passes on dense, diagonal and CSR. MathDoc accepts the result after adding the explicit tolerance field.

**Impact** Verified scientific reports can carry a false eigenpair certificate.

**Evidence** Experimentally reproduced and traced to source. [VERIFICATION](cycles/001/VERIFICATION.md)

**Source locations** src/solver_verify.c:201–240 solver_eigen_residual and eigen_check, src/mathdoc_report.c:174–186 verify_residual.

**Recommended work** Use scale-safe normalization before apply, preserve original reported vector scale, and avoid narrowing residual products before stable norm evaluation.

**Alternatives** Safely rescale the vector with exact powers of two · Return explicit indeterminate status on unreliable residual evaluation.

**Trade-offs** Normalizer must handle real and complex vectors and platform precision. Result-based export should preserve provenance of the supplied criterion.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Rerun the exact rational oracle and real/complex cases across supported representations, exponent extremes and reports.

**Acceptance** Wrong pair fails at every tested nonzero scale with residual 1/3 within 1e-12. Correct pair passes. Verified export rejects the bad pair and preserves an existing output file.

**Release effect** Yes for stable scientific verification and reporting. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## SAFE-0001

### Managed heap cap rejects a live working set that fits

Resource-efficiency defect · High severity · High confidence · Medium implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability. Contributors include High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** VM budget, incremental GC.

**Expected** An allocation with a fitting live graph succeeds within the documented managed-budget contract or has a documented bound and recovery policy.

**Observed** The second of two sequential vector allocations terminates at 1,150,000 managed bytes although its live stage uses about 870,000. Explicit collection makes the same capped workload succeed.

**Impact** Budgeted scientific jobs can terminate despite fitting at safe points.

**Evidence** Experimentally reproduced and traced to source. [RUNTIME_SAFETY](cycles/001/RUNTIME_SAFETY.md)

**Source locations** src/vm.c:1311 check_managed_bytes, src/gc.c gcfull and incremental marking.

**Recommended work** At the final failure check, reclaim based on current reachability or report a precisely documented accounting distinction and a safe retry route.

**Alternatives** Complete the in-flight cycle and start a fresh collection at terminal pressure · Provide a documented reserve/hysteresis with current and retained bytes.

**Trade-offs** A fresh pass at terminal pressure may add latency. Hysteresis can reduce churn but changes the effective budget contract.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Run the two-stage fixture and genuinely over-limit controls with normal/stress GC and sanitizer builds.

**Acceptance** Fitting stages complete without user collection and real over-limit cases stop predictably. Preserve accurate counters and managed-versus-RSS documentation.

**Release effect** Yes for stable managed memory budgets. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** SAFE-0004.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## SAFE-0002

### Transient module startup limit leaves the same VM permanently unable to import it

Reliability defect · High severity · High confidence · Medium implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** VM, module cache, C/Python sessions.

**Expected** Resource-aborted initialization has a documented, safe recovery procedure, including effects of partial execution.

**Observed** The same VM can evaluate unrelated code after raising an instruction cap yet the import remains previously failed. Fresh VM imports successfully and yields 4950.

**Impact** Long-running clients require a VM restart to recover from a transient budget event and may lose unrelated state.

**Evidence** Experimentally reproduced and traced to source. [RUNTIME_SAFETY](cycles/001/RUNTIME_SAFETY.md)

**Source locations** src/vm.c module initialization and failed cache state, src/host.c persistent evaluation.

**Recommended work** Classify permanent vs resource-aborted module initialization and design an explicit retry or invalidation operation.

**Alternatives** Require an explicit new VM and document the lifecycle · Automatically retry only for side-effect-free initialization with enforceable guarantees.

**Trade-offs** Explicit retry preserves control over repeated side effects. Automatic retry risks duplicate I/O or partially published state.

**Architecture** Keep the existing runtime boundary. **Compatibility** New retry behavior needs startup and module-cache migration notes. **Migration** No mandatory user migration expected.

**Proposed validation** Inject a benign instruction-limit stop in initialization, raise cap, verify explicit action and repeatable cleanup with side-effect sentinel.

**Acceptance** A supported recovery restores the module and maintains documented cache, side-effect and unrelated VM state guarantees.

**Release effect** Owner decision before persistent embedding stabilization. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** SAFE-0001, DX-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## SAFE-0003

### Recoverable allocation failure terminates a native embedding process

Runtime reliability defect · High severity · High confidence · High implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability. Contributors include Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** C ABI, dense and sparse host ownership, allocation failure handling.

**Expected** The documented C copy API returns an appropriate status under a recoverable allocation failure and leaves ownership consistent.

**Observed** Controlled dense-copy allocation failure exits the embedding process with status 1 instead of returning ARDA_NOMEM. A related CSR boundary concern was identified in source review.

**Impact** One numerical allocation failure can terminate a long-lived host and discard unrelated work.

**Evidence** Experimentally reproduced for dense C copy. Related CSR concern established through source analysis. [RUNTIME_SAFETY](cycles/001/RUNTIME_SAFETY.md)

**Source locations** include/arda.h public status API, src/host.c dense and CSR entry points, src/util.c allocation handling, src/sparse.c sparse buffers.

**Recommended work** Route fallible public allocation operations through a scoped status and cleanup boundary. Audit allocation and ownership paths together.

**Alternatives** Use a fallible host allocator with staged publication · Publish a narrower ABI with explicitly supported, verified fallible entry points.

**Trade-offs** A uniform failure model is more maintainable but spans multiple native operations. A narrower API requires owner approval and affects current adapters.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Controlled allocator failure tests at each representative ownership stage, with preexisting output, counters and a same-VM subsequent success.

**Acceptance** Supported calls return specified status and leave no partially published handles, leaked accounted bytes or process termination.

**Release effect** Yes for public in-process C ABI. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** DX-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## SAFE-0004

### Failed LU retains private workspace until collection

Memory management defect · Medium severity · High confidence · Low–Medium implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Dense LU, tensor budget, GC cleanup.

**Expected** Exception recovery releases unpublished factorization work promptly under the documented tensor budget.

**Observed** A singular LU retains 32 bytes, causes an immediate fallback allocation to fail, and releases the bytes after an explicit collection. Stress GC masks the problem.

**Impact** Correct algorithms can fail to recover or switch methods under tight budgets.

**Evidence** Experimentally reproduced and traced to source. [RUNTIME_SAFETY](cycles/001/RUNTIME_SAFETY.md)

**Source locations** src/linalg.c LU packed copy and singular failure, src/buffer.c budget-accounted release.

**Recommended work** Release private temporary workspace directly on validation/factorization failure.

**Alternatives** Scope-bound cleanup within shared native workspace ownership · Document explicitly retained objects and provide a deliberate pressure collection.

**Trade-offs** Local cleanup is small. Shared cleanup adds consistency and requires careful enter/leave ownership testing.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Run singular LU and fallback under normal and stress GC with matched tracked bytes before and after error.

**Acceptance** Fallback fits immediately after catching the failure and no private workspace remains charged.

**Release effect** No independently, fix with budget and ownership work. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** SAFE-0001, COH-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## HPC-0001

### Eager CBLAS provenance reports one worker when the provider uses more

Scientific methodology concern · Medium severity · High confidence · Low–Medium implementation complexity.

**Origin** High-Performance Computing and Resource Optimization. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** CBLAS, compute.cpu, compute plans.

**Expected** Provenance distinguishes requested and observed threads and carries unknown where observation is unavailable.

**Observed** Eager last_packed_matmul_threads is 1 with OpenBLAS requested at 2 and observed worker CPU time. The planned path correctly reports unknown.

**Impact** Scientific comparisons can be described as single-threaded despite provider-owned parallel work.

**Evidence** Experimentally reproduced and traced to source. [HPC](cycles/001/HPC.md)

**Source locations** src/compute.c eager compute.cpu report, src/compute_plan.c planned report, src/dense_gemm.c CBLAS dispatch.

**Recommended work** Use one field schema for provider target, observed team and unavailable status across eager, planned and profiling APIs.

**Alternatives** Return only configured thread count, explicitly labeled · Use provider APIs or instrumentation for supported observations.

**Trade-offs** Unknown is portable and exact. Observation requires provider support and a precise meaning for worker count.

**Architecture** Keep the existing runtime boundary. **Compatibility** Consumers relying on integer-only output need a migration entry. **Migration** No mandatory user migration expected.

**Proposed validation** Use portable, OpenMP and deliberately parallel OpenBLAS providers. Record linkage, settings, process threads and outputs.

**Acceptance** Field reports the actual value when observable and unknown otherwise, with configured counts kept distinct.

**Release effect** Before freezing the eager provenance field. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** DX-0004.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## HPC-0002

### File CSR row ordering amplifies bounded vector I/O

Performance defect · Medium severity · High confidence · Medium–High implementation complexity.

**Origin** High-Performance Computing and Resource Optimization. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** File CSR, file SpMV, cache locality.

**Expected** A bounded file operator has documented I/O cost as well as a correct result and memory cap.

**Observed** Equivalent grouped and alternating 8192-row cases produce exact answers, yet vector read payload increases from 64 KiB to 256 MiB while meeting memory caps.

**Impact** Dataset layout can make practical Beyond-RAM work very expensive without an explanatory plan.

**Evidence** Experimentally reproduced and traced to source. [HPC](cycles/001/HPC.md)

**Source locations** src/file_compute.c file CSR compute, src/tensor_storage.c buffered file access.

**Recommended work** Expose estimated and observed I/O. Evaluate coalesced index/value reads and a budgeted block cache.

**Alternatives** User-controlled reordering under a documented numerical contract · Keep current plan with a quantified access-pattern limitation.

**Trade-offs** Cache space competes with the output and scratch. Preprocessing can add files or reorder evaluation.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Run grouped/alternating and representative workloads with independent exact result and categories for requested bytes, actual device I/O, RSS, and workspace.

**Acceptance** Maintain output and memory contract. Explain the measured amplification or bound it where an improved plan is advertised.

**Release effect** No under a documented bounded correctness-first scope. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** COH-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## HPC-0003

### Generic distributed CSR requires boxing packed typed inputs

Missing subsystem integration · Medium severity · High confidence · Medium implementation complexity.

**Origin** High-Performance Computing and Resource Optimization. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** MPI, dist.csr, typed tensor interoperability.

**Expected** The stable distributed CSR ingress path efficiently accepts documented rank-local storage without implicit densification or unchecked indices.

**Observed** Two ranks reject typed arrays for the generic constructor. Equivalent lists produce the expected results.

**Impact** Generic scientific CSR partitions can require per-element VM objects and extra memory.

**Evidence** Experimentally reproduced and traced to source. [HPC](cycles/001/HPC.md)

**Source locations** src/dist.c distributed CSR constructor and validation.

**Recommended work** Accept validated typed rank-local buffers with documented copy/ownership and collective preflight.

**Alternatives** Keep lists as an explicitly small ingress path and provide a separate typed constructor · Qualify specialized Poisson plus a specified generic file ingress only.

**Trade-offs** Bulk buffers reduce boxing. Collective staging and globally sized indices require a deliberate contract.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Test two and more ranks, canonical duplicates and index widths, invalid rank-local lengths and budget behavior.

**Acceptance** List and packed inputs agree, or the published scope explicitly limits basic distributed ingress without weakening generic scientific acceptance silently.

**Release effect** Conditional on stable generic bulk CSR ingestion. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** COH-0001, COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## HPC-0004

### Interruptible pointwise IR silently reduces the requested thread count

Usability defect · Low severity · High confidence · Low implementation complexity.

**Origin** High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Numeric IR, OpenMP, CLI cancellation.

**Expected** A plan explains why its observed worker count differs from the request.

**Observed** A two-worker requested run uses one worker when armed for cancellation, with identical results and the actual team reported correctly.

**Impact** The observed slowdown is difficult to interpret from the technical plan.

**Evidence** Experimentally reproduced and traced to source. [HPC](cycles/001/HPC.md)

**Source locations** src/numeric_ir.c interruptible execution restrictions, src/main.c --interruptible.

**Recommended work** Document and label serial execution used for bounded cancellation polling.

**Alternatives** Later support cooperative cancellation in parallel kernels.

**Trade-offs** Serial operation simplifies cancellation and reduces throughput. Parallel cancellation needs precise cleanup and polling guarantees.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Compare plans, exact results and explicit controls under both CLI modes.

**Acceptance** Explain the restriction in user-facing plans and preserve the existing supported interruption policy.

**Release effect** No. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** HPC-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## DX-0001

### Executable-only install omits advertised CLI tools and stable ABI distribution

Usability defect · High severity · High confidence · Medium–High implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** CLI, packaging, public C and Python APIs.

**Expected** A clean supported release archive installs the promised runtime, tools and public C interface outside a source tree.

**Observed** The documented single binary copy runs scripts and check but test/profile/build fail looking for tools/arda_cli.py. Existing static C and Python adapters pass within the checkout.

**Impact** Scientists cannot reproduce developer documentation from the advertised installed layout.

**Evidence** Experimentally reproduced and traced to source. [DEVELOPER_EXPERIENCE](cycles/001/DEVELOPER_EXPERIENCE.md)

**Source locations** README.md Quick start, src/main.c tooling lookup, Makefile build outputs, include/arda.h public API.

**Recommended work** Ship a relocatable version-matched distribution with CLI tools and public headers/libraries. Define a narrower standalone runtime artifact if useful.

**Alternatives** Separate versioned core and tool distributions with explicit coverage · Compile selected essential tools into the native binary.

**Trade-offs** A complete prefix adds install maintenance. Separate artifacts preserve lightweight runtime delivery but need explicit boundaries and versions.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Clean archive, nonprivileged prefix, move prefix, foreign working directory, documented CLI workflows, C/Python linking and compatibility smoke checks.

**Acceptance** All commands and adapters advertised for the chosen release artifact work from an independent installed prefix and platform matrix.

**Release effect** Yes for 1.0 packaged tools and public ABI. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** SAFE-0003, LANG-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## DX-0002

### Editor resolves bare standard imports differently from runtime

Documentation and tooling correctness defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** LSP, import resolution, MathDoc hover.

**Expected** Definition and hover identify the same module and mathematical source as runtime import resolution.

**Observed** A local tensor.arda with mean=99 is shown in LSP hover for bare import tensor, while the runtime binds standard mean and returns 2.

**Impact** A scientist can inspect the wrong formula while running a correct calculation.

**Evidence** Experimentally reproduced and traced to source. [DEVELOPER_EXPERIENCE](cycles/001/DEVELOPER_EXPERIENCE.md)

**Source locations** tools/arda_lsp.py editor resolution and hover, src/vm.c runtime standard module resolution.

**Recommended work** Share import resolution metadata with the frontend and surface unresolved bindings explicitly.

**Alternatives** Display only syntactic information for ambiguous imports until shared resolution is available.

**Trade-offs** Shared resolution avoids tool drift. Static lookup cannot execute dynamic imports or require evaluation side effects.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Test builtin, local, quoted, locked package, aliased and ambiguous names with live LSP and runtime.

**Acceptance** Go-to-definition and static hover agree with runtime for resolvable names around collisions, with honest unknown for dynamic cases.

**Release effect** Conditional on stable scientific editor provenance. **Owner approval** Routine corrective work within contract. **Status** Open.

**Related findings** DX-0001, COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## DX-0003

### Scientific file paths inherit the caller directory during project runs

Usability defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Project CLI, filesystem path resolution, reproduction.

**Expected** Public project instructions specify a repeatable base for relative data inputs and generated artifacts.

**Observed** The documented workflow succeeds from the project directory and cannot locate the bundled fixture when its source is invoked explicitly from outside.

**Impact** Reproduction by absolute script path can fail or refer to a different relative input.

**Evidence** Experimentally reproduced and traced to source. [DEVELOPER_EXPERIENCE](cycles/001/DEVELOPER_EXPERIENCE.md)

**Source locations** tools/arda_cli.py CLI and project dispatch, tools/arda_project.py project context, src/main.c standalone run.

**Recommended work** Keep explicit caller-directory behavior for ordinary script execution, document project context and expose an explicit project root or workdir where needed.

**Alternatives** Switch project commands to manifest-relative by default · Provide a public path resolution helper for workflows.

**Trade-offs** Changing process workdir can redirect outputs and break callers, particularly embedding. Explicit options require tutorial clarity.

**Architecture** Keep the existing runtime boundary. **Compatibility** Changing implicit path rules is breaking for some scripts. **Migration** Pass an explicit working directory or migrate workflows to a declared path helper.

**Proposed validation** Run the same restored bundle from outside and inside the tree with documented options, then compare inputs, hashes and outputs.

**Acceptance** Path roots are documented and verified with relocation, shell invocations and both direct and project modes.

**Release effect** No after explicit contract, owner decision if defaults change. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** DX-0004.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## DX-0004

### Input verification receipts do not establish run identity or cross-machine replay

Incomplete existing functionality · High severity · High confidence · Medium–High implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability. Contributors include Chief Language Coherence, Completeness and Integration Architect, High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Input manifests, compute provenance, replay.

**Expected** A published reproducibility record has sufficient run identity and numeric conditions to independently replay a declared workflow.

**Observed** Distinct portable and MPI builds produce the same input receipt. This satisfies its input-only behavior and does not identify build or backend provenance.

**Impact** A green receipt can be misread as evidence of numerical replay without a separate run record.

**Evidence** Experimentally reproduced and traced to source. [DEVELOPER_EXPERIENCE](cycles/001/DEVELOPER_EXPERIENCE.md)

**Source locations** src/compute.c manifest export, tools/arda_cli.py reproduction command, src/experiment.c persistence.

**Recommended work** Retain input receipts and add a versioned run record for release/build identity, algorithm, backend, relevant parallel settings, inputs, verification and tolerances.

**Alternatives** Define a separate run artifact that references the existing input receipt · Extend the manifest with an explicitly optional, versioned run section.

**Trade-offs** Distinct artifacts keep semantics clear. A combined format simplifies transfer but needs controlled versioning and compatibility.

**Architecture** Keep the existing runtime boundary. **Compatibility** Retain old input-only receipts and version any added run data. **Migration** No mandatory user migration expected.

**Proposed validation** Replay on two qualified machines, compare equivalent and deliberately different configurations, and validate both the receipt and scientific output.

**Acceptance** Input-only validation remains supported. Stable workflows produce traceable run identity and independently qualify replay within documented tolerance.

**Release effect** Yes for stable reproducibility claims. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** DX-0001, DX-0003, HPC-0001, COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## COH-0001

### Equivalent Float64 representations do not compose under tight budgets

Missing subsystem integration · High severity · High confidence · High implementation complexity.

**Origin** Chief Language Coherence, Completeness and Integration Architect. Contributors include Numerical Mathematics and Scientific Computing, High-Performance Computing and Resource Optimization, Runtime Safety, Memory Management and Reliability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Typed tensors, NumC, sparse, linop, linalg, ACE.

**Expected** Read-only operations accept the documented supported Float64 view capabilities and report genuinely unsupported combinations accurately.

**Observed** Heap typed and mapped equivalents work in selected plans and solver paths, while direct APIs reject them or require a packing conversion that exhausts a budget where planned apply succeeds.

**Impact** Scientifically equivalent data becomes non-composable when stored as file-backed or typed arrays, and the user incurs hidden costs from conversion patterns.

**Evidence** Experimentally reproduced and traced to source. [COHERENCE](cycles/001/COHERENCE.md)

**Source locations** src/sparse_algebra.c direct sparse matvec, src/linop.c public apply and solver paths, src/linalg.c legacy input handling, src/compute_plan.c apply planning.

**Recommended work** Adopt a shared Float64 input capability contract over existing layout primitives. Explicitly budget any real operation-specific packing and preserve sparse storage.

**Alternatives** Provide explicit bounded adapters for unsupported layouts · Expose a preferred uniform operator frontend with migration for legacy entry points.

**Trade-offs** Shared semantics reduce duplicate dispatch. Universal layout support would overpromise where fragmentation or random I/O is intrinsically expensive.

**Architecture** Share capability validation without imposing identical storage or output types. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Compare legacy, heap typed, strided, mapped and tracked cases. Test expected output, type, unsupported codes, operators and exact budget bounds.

**Acceptance** Core promised operations agree on exact small fixtures and avoid undocumented allocations. Unsupported layouts have explicit, accurate diagnostics.

**Release effect** Yes for intended typed Float64 and operator composition. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** SAFE-0004, HPC-0002, HPC-0003.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.

## COH-0002

### Native and distributed verification results lack a common MathDoc receipt

Missing subsystem integration · Medium severity · High confidence · Medium–High implementation complexity.

**Origin** Chief Language Coherence, Completeness and Integration Architect. Contributors include Software Quality, Robustness Testing and Verification, Numerical Mathematics and Scientific Computing, High-Performance Computing and Resource Optimization, Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** dist.pcg, solver verification, MathDoc, run provenance.

**Expected** Verification output has clearly defined units, normalization and threshold and can be exported with its actual scope and provenance.

**Observed** Direct native verifier output lacks a tolerance field. Distributed PCG output fails MathDoc export for nonzero and zero RHS. A manually recomputed global norm and absolute threshold permit export.

**Impact** Users must translate stopping criteria themselves and can mislabel a recurrence estimate as independent verification.

**Evidence** Experimentally reproduced and traced to source. [COHERENCE](cycles/001/COHERENCE.md)

**Source locations** src/dist.c distributed residual report, src/solver_verify.c native result fields, src/mathdoc_report.c:174–186 verified export.

**Recommended work** Define an additive measurement receipt with residual kind, value, threshold, scale, checking method and backend provenance. Validate before passing it to MathDoc.

**Alternatives** Provide an explicit distributed-only exporter or verified adapter · Keep current map and publish a precise manual adapter with versioned contract.

**Trade-offs** An additive receipt simplifies reporting with migration costs for tooling. Independent global verification may require an extra matvec and reduction.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Export for zero/nonzero RHS, valid/invalid residuals, local/eigen/distributed backends and mismatch cases, with independent global residual check.

**Acceptance** Receipt truthfully preserves units and tested condition, distinguishes solver termination from verification, rejects insufficient evidence under the verified gate, and preserves legacy receipt semantics.

**Release effect** Yes for claimed stable verified distributed reporting. **Owner approval** Required. **Status** Awaiting owner decision.

**Related findings** QA-0001, NUM-0002, NUM-0003, DX-0004.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
