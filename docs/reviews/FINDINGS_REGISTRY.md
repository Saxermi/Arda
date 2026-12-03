# Findings registry

Generated from [findings.json](findings.json). Record changes in the structured source.

| Finding | Severity | Release effect | Status |
| --- | --- | --- | --- |
| [LANG-0001](#lang-0001) · Host numeric locale silently changes Arda source semantics | High | Yes for language and public C/Python API | Resolved and independently verified |
| [LANG-0002](#lang-0002) · Negation and comparison precedence is surprising and under-specified | Medium | Owner decision before language freeze | Resolved and independently verified |
| [LANG-0003](#lang-0003) · Default Float64 text drops round-trip precision and scalar type | Medium | Owner decision before text API freeze | Resolved and independently verified |
| [NUM-0001](#num-0001) · Dense variance and standard deviation lose accuracy and representable results | High | Yes for stable descriptive statistics | Resolved and independently verified |
| [NUM-0002](#num-0002) · LSQR and LSMR falsely certify a wrong least-squares solution | Critical | Yes for stable solver and verification contracts | Resolved and independently verified |
| [NUM-0003](#num-0003) · Spectral residual normalization degenerates near zero spectrum | Medium | Owner decision before spectral verification freeze | Resolved and independently verified |
| [NUM-0004](#num-0004) · Inverse FFT overflows before restoring the output scale | Medium | Yes if unrestricted stable IFFT remains in scope | Resolved and independently verified |
| [QA-0001](#qa-0001) · Eigenpair verification falsely passes after harmless vector rescaling | High | Yes for stable scientific verification and reporting | Resolved and independently verified |
| [SAFE-0001](#safe-0001) · Managed heap cap rejects a live working set that fits | High | Yes for stable managed memory budgets | Resolved and independently verified |
| [SAFE-0002](#safe-0002) · Transient module startup limit leaves the same VM permanently unable to import it | High | Owner decision before persistent embedding stabilization | Resolved and independently verified |
| [SAFE-0003](#safe-0003) · Recoverable allocation failure terminates a native embedding process | High | Yes for public in-process C ABI | Resolved and independently verified |
| [SAFE-0004](#safe-0004) · Failed LU retains private workspace until collection | Medium | No independently, fix with budget and ownership work | Resolved and independently verified |
| [HPC-0001](#hpc-0001) · Eager CBLAS provenance reports one worker when the provider uses more | Medium | Before freezing the eager provenance field | Resolved and independently verified |
| [HPC-0002](#hpc-0002) · File CSR row ordering amplifies bounded vector I/O | Medium | No under a documented bounded correctness-first scope | Resolved and independently verified |
| [HPC-0003](#hpc-0003) · Generic distributed CSR requires boxing packed typed inputs | Medium | Conditional on stable generic bulk CSR ingestion | Resolved and independently verified |
| [HPC-0004](#hpc-0004) · Interruptible pointwise IR silently reduces the requested thread count | Low | No | Resolved and independently verified |
| [DX-0001](#dx-0001) · Executable-only install omits advertised CLI tools and stable ABI distribution | High | Yes for 1.0 packaged tools and public ABI | Resolved and independently verified |
| [DX-0002](#dx-0002) · Editor resolves bare standard imports differently from runtime | Medium | Conditional on stable scientific editor provenance | Resolved and independently verified |
| [DX-0003](#dx-0003) · Scientific file paths inherit the caller directory during project runs | Medium | No after explicit contract, owner decision if defaults change | Resolved and independently verified |
| [DX-0004](#dx-0004) · Input verification receipts do not establish run identity or cross-machine replay | High | Yes for stable reproducibility claims | Partially resolved |
| [COH-0001](#coh-0001) · Equivalent Float64 representations do not compose under tight budgets | High | Yes for intended typed Float64 and operator composition | Resolved and independently verified |
| [COH-0002](#coh-0002) · Native and distributed verification results lack a common MathDoc receipt | Medium | Yes for claimed stable verified distributed reporting | Resolved and independently verified |
| [NUM-0005](#num-0005) · Least-squares initialization loses the scaled normal right-hand side | High | Yes for merge and stable explicit least squares | Resolved and independently verified |
| [QA-0002](#qa-0002) · Cancellation produces false native scientific verification receipts | High | Yes for merge and verified reporting/replay | Resolved and independently verified |
| [SAFE-0005](#safe-0005) · Tensor allocation overcommits a budget before clearing idle workspace | High | Yes for merge and stable tensor budget accounting | Resolved and independently verified |
| [HPC-0005](#hpc-0005) · Asymmetric MPI halo exchange can hang on a single host | High | Yes for merge and qualified optional single-host MPI | Resolved and independently verified |
| [HPC-0006](#hpc-0006) · Verified dense LSQR remains above the roadmap performance target | Medium | Open for performance qualification; roadmap allows a documented justified exception | Resolved and independently verified |
| [HPC-0007](#hpc-0007) · Empty GEMM leaves previous worker observation despite a stale documentation promise | Low | No | Resolved and independently verified |
| [LANG-0004](#lang-0004) · Host-directed rounding changes inexact source literal values | Medium | No for default-nearest qualification; document or decide before freeze | Resolved and independently verified |
| [DX-0005](#dx-0005) · Default clean build embeds the checkout path in release binary identity | Medium | Yes for the reproducible-build release gate; no independent merge blocker | Resolved and independently verified |
| [ARCH-0001](#arch-0001) · Solver convergence can contradict bounded verification | High | Yes for the documented 1.0 workflow | Resolved and independently verified |
| [ARCH-0002](#arch-0002) · Fixed-CSR VJP loses an exactly representable gradient | High | Yes for the documented 1.0 workflow | Merged; independent retained-backward verification pending |
| [ARCH-0003](#arch-0003) · Replay can accept a receipt for a different problem | High | Owner decision before the replay claim freezes | Implemented on review branch; independent verification pending |
| [ARCH-0004](#arch-0004) · Failed sparse output can consume the fallback tensor budget | High | Yes for the documented 1.0 workflow | Resolved and independently verified |
| [ARCH-0005](#arch-0005) · Operator capability and verifier dispatch can drift across paths | Medium | Owner decision on planner scope before freeze | Implemented on review branch; independent verification pending |
| [ARCH-0006](#arch-0006) · Retained CSR backward leaves staged gradients charged on budget rejection | High | Yes for merge and the 1.0 retained backward workflow | Merged; independent retained-backward verification pending |
| [FREEZE-0001](#freeze-0001) · Approve the exact public ABI and ingress contracts | Medium | Owner sign-off before the public API and ABI freeze | Implemented on review branch; independent verification pending |
| [FREEZE-0002](#freeze-0002) · Pin backend policy and worker observation semantics | Medium | Contract coverage for named providers. Broader consolidation is post-1.0 | Implemented on review branch; independent verification pending |

## LANG-0001

### Host numeric locale silently changes Arda source semantics

Language correctness defect · High severity · High confidence · Medium implementation complexity.

**Origin** Programming Language and Compiler Engineering. Contributors include Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Lexer, embedding, numeric text.

**Expected** The same source produces identical tokens, values and types regardless of the embedding host numeric locale.

**Observed** Embedded len([1,5]) changes from 2 to 1 in de_DE.utf8, 1.5 rejects as a numeric literal, and scalar text changes separators.

**Impact** Host configuration can quietly alter scientific inputs and argument counts.

**Evidence** Experimentally reproduced and traced to source. [LANGUAGE](cycles/001/LANGUAGE.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/lexer.c:239–256 numeric literal scanner, src/host.c:152–164 host frontend, src/native.c numeric conversions.

**Recommended work** Use locale-independent conversion after lexical boundary detection, and isolate machine-text and presentation contracts.

**Alternatives** Bounded decimal grammar with a dedicated parser · Locale-specific conversion object where portable.

**Trade-offs** An explicit grammar improves predictability and diagnostics. Platform locale APIs need a portable fallback.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Exercise CLI, C API, Python, editor/frontend, serialization and concurrent independent VMs under C and comma-decimal locales.

**Acceptance** Identical token streams, types, binary Float64 values and machine output with source decimal point/comma rules, leaving process locale intact.

**Release effect** Yes for language and public C/Python API. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** LANG-0003.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Original list, literal and presentation behavior is locale-invariant. C, German and French controls cover tokens, concurrent VMs, Matrix Market, CSV and JSON. Directed host rounding of source literals is inherited and separately recorded as LANG-0004.
- Implementation. 2ec17cb
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Original list, literal and presentation behavior is locale-invariant. C, German and French controls cover tokens, concurrent VMs, Matrix Market, CSV and JSON. Directed host rounding of source literals is inherited and separately recorded as LANG-0004.

## LANG-0002

### Negation and comparison precedence is surprising and under-specified

Language consistency defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Programming Language and Compiler Engineering.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Lexer, parser, formatter, language specification.

**Expected** A published precedence and comparison-chain contract produces unambiguous predicates.

**Observed** Word not binds as tightly as !, so not 3 in [1,2] yields false. Chained ordered comparisons parse and fail at runtime on a Boolean/number comparison.

**Impact** Readable filters and assertions can silently select the wrong values.

**Evidence** Experimentally reproduced and traced to source. [LANGUAGE](cycles/001/LANGUAGE.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/lexer.c:38–40 keyword aliases, src/parser.c:226–267 comparison and unary rules.

**Recommended work** Give word not Boolean precedence below comparisons and keep symbolic ! tight. Reject unsupported chains at parse time.

**Alternatives** Keep one tight negation operator and publish mandatory parentheses for predicate negation · Implement mathematical chained comparisons with one evaluation per operand.

**Trade-offs** Splitting precedence affects unparenthesized expressions. Chaining increases language expressiveness and compiler work.

**Architecture** Keep the existing runtime boundary. **Compatibility** Potential breaking precedence change for unparenthesized word negation. **Migration** Parenthesize affected expressions when preserving the current evaluation order.

**Proposed validation** Test AST, formatting, membership and equality, short circuit, alias spellings and side-effect counts.

**Acceptance** Grammar and public tooling share documented truth tables for negation and chains, with a targeted diagnostic for unsupported forms.

**Release effect** Owner decision before language freeze. **Owner approval** Required. **Status** Resolved and independently verified.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Word `not` binds below comparisons, symbolic `!` remains tight, and chains receive static diagnostics. Aliases, short-circuiting and formatter/frontend checks pass.
- Implementation. 09c6767
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Word `not` binds below comparisons, symbolic `!` remains tight, and chains receive static diagnostics. Aliases, short-circuiting and formatter/frontend checks pass.

## LANG-0003

### Default Float64 text drops round-trip precision and scalar type

API design concern · Medium severity · High confidence · Medium implementation complexity.

**Origin** Programming Language and Compiler Engineering.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Scalar formatting, conversion, VM.

**Expected** Scientific interchange has an explicit locale-independent text path that round-trips declared Float64 values.

**Observed** The successor of 1 prints as 1 and cannot round-trip via str/num. Value 3.0 may round-trip as Int64.

**Impact** Copied printed results and text APIs can misrepresent numerical results and types.

**Evidence** Experimentally reproduced and traced to source. [LANGUAGE](cycles/001/LANGUAGE.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/vm.c Float64 printing, src/native.c numeric conversion.

**Recommended work** Keep compact display and provide a lossless, typed machine format with a defined exceptional-value contract.

**Alternatives** Make canonical shortest round-trip Float64 text the default · Keep human display and specify binary output as the sole lossless interchange.

**Trade-offs** Separate presentation and interchange limit existing output changes. A default change reduces accidental loss and increases migration.

**Architecture** Keep the existing runtime boundary. **Compatibility** Potential CLI golden/output change if default text changes. **Migration** Publish a crosswalk for display, parse and interchange APIs.

**Proposed validation** Round-trip signed zero, neighboring values, subnormal/large finite values, nonfinite values under policy and Int64 limits.

**Acceptance** Declared machine path round-trips finite Float64 bits, preserves scalar type where promised, and is locale independent.

**Release effect** Owner decision before text API freeze. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** LANG-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. 2,067 independent finite bit patterns per tested locale, negative zero, subnormal, canonical nonfinite and error controls pass. Static/shared C checks preserve caller rounding and flags for the machine-text API.
- Implementation. 757bade
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. 2,067 independent finite bit patterns per tested locale, negative zero, subnormal, canonical nonfinite and error controls pass. Static/shared C checks preserve caller rounding and flags for the machine-text API.

## NUM-0001

### Dense variance and standard deviation lose accuracy and representable results

Numerical accuracy or stability defect · High severity · High confidence · Medium implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** numc.var, numc.std, stats.

**Expected** Representable spread remains finite and nonzero under large and small scaling. Offset cases agree with the documented population convention.

**Observed** numc.std returns infinity and zero for ±1e200 and ±1e-200. A Float64 offset case gives variance 0.8889973958333334 instead of 8/9. Stats controls agree with reference.

**Impact** Dispersion and downstream normalizations can be silently wrong for finite inputs.

**Evidence** Experimentally reproduced and traced to source. [NUMERICAL](cycles/001/NUMERICAL.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/scientific.c dense statistic implementations, src/stats.c, src/moments.h.

**Recommended work** Share a range-safe centered/scaled moment kernel and compute standard deviation before any range-limited variance output conversion.

**Alternatives** Scale-and-shift two-pass method · Parallel weighted moment merges with defined accumulator semantics.

**Trade-offs** A shared implementation reduces drift. Robust handling needs tested behavior where long double has Float64 range.

**Architecture** Reuse a documented moments kernel across dense, streaming and statistical entry points. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Compare analytic and exact rational magnitudes, reductions across chunking, offset cases, sample/population variants and supported platforms.

**Acceptance** Fixture standard deviations agree to 5e-15 relative tolerance and offset variance to 5e-15 relative tolerance. Publish NaN/Inf and genuine output-range semantics.

**Release effect** Yes for stable descriptive statistics. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Original `±1e±200` standard deviations and variance `8/9` pass, with strided, online/nonfinite and binary64 `long double` accumulator controls. Coverage is the tested Float64 families and targets.
- Implementation. 57bcf55
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Original `±1e±200` standard deviations and variance `8/9` pass, with strided, online/nonfinite and binary64 `long double` accumulator controls. Coverage is the tested Float64 families and targets.

## NUM-0002

### LSQR and LSMR falsely certify a wrong least-squares solution

Mathematical correctness defect · Critical severity · High confidence · High implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing. Contributors include Software Quality, Robustness Testing and Verification, Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Dense and CSR transpose, LSQR, LSMR, solver reports.

**Expected** For a full-rank condition-1 column of ones, the minimizer is 1/3 and the documented normal residual describes the returned vector.

**Observed** For b=[2^53,1,-2^53], dense and CSR report convergence at x≈0.47140452079103173 with normal residual zero. The exact normalized normal residual is ≈0.4142135623730952. Row reordering changes the transpose result.

**Impact** An important scientific workflow can claim a wrong returned solution is independently certified.

**Evidence** Experimentally reproduced and traced to source. [NUMERICAL](cycles/001/NUMERICAL.md) · [VERDICTS](cycles/002/VERDICTS.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/linop.c dense and sparse transpose callbacks, src/krylov.c least-squares iterations, src/solver.c final recomputation.

**Recommended work** Use reliable accumulation and cancellation-aware true-residual recomputation. Return explicit uncertain/nonconverged status if the residual cannot be certified.

**Alternatives** Compensated or pairwise reductions where error is bounded · Selective higher-precision/binned accumulator for certification · Disclose the numerical envelope and refuse certification outside it.

**Trade-offs** Dense fast paths and sparse transpose workspace require separate benchmarks. Wider precision by itself may be platform dependent.

**Architecture** Define accurate operator reductions and a host-independent residual verification contract. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Exact arithmetic oracle with row permutations and dense, typed, CSR paths. Verify both residual families and condition-1 reference solution.

**Acceptance** No representation or ordering falsely converges. A converged result matches 1/3 within 1e-12 and meets independently recomputed stopping criteria. An unresolved case reports nonconvergence.

**Release effect** Yes for stable solver and verification contracts. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** COH-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Partially verified. All 72 method, representation, order and scale cases at `2^33` and `2^53` returned `1/3` within tolerance. Fraction/Decimal independently matched both reported residuals. The harder inconclusive control reports nonconvergence. New scale regression NUM-0005 and overhead HPC-0006 remain.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. 72/72 permutations at `2^33` and `2^53` across both algorithms and three representations. Exact rational/Decimal `1/3` and both residuals agree at recorded precision. All six three-scale controls remain nonconverged with `stagnation`. Packed fast-path, traced and padded cancellation regressions also pass.
- Implementation. 0771d6f · 61d0533 · 31d15d5 · 69c3dce · 2d6cca3 · 30b99e0 · 61f1da2 · d48c246 · a158238
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Partially verified. All 72 method, representation, order and scale cases at `2^33` and `2^53` returned `1/3` within tolerance. Fraction/Decimal independently matched both reported residuals. The harder inconclusive control reports nonconvergence. New scale regression NUM-0005 and overhead HPC-0006 remain. · Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. 72/72 permutations at `2^33` and `2^53` across both algorithms and three representations. Exact rational/Decimal `1/3` and both residuals agree at recorded precision. All six three-scale controls remain nonconverged with `stagnation`. Packed fast-path, traced and padded cancellation regressions also pass.

## NUM-0003

### Spectral residual normalization degenerates near zero spectrum

Scientific methodology concern · Medium severity · High confidence · Medium implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Eigen/SVD verification, error metrics.

**Expected** A low-backward-error eigenpair or singular triplet has an interpretable diagnostic near zero spectrum.

**Observed** The documented local-relative metric rejects a rounded null vector for [[1,3],[3,9]] with residual 1 despite operator-norm-scaled residual about 1.76e-17.

**Impact** One diagnostic can be mathematically consistent and misleading for zero-spectrum science.

**Evidence** Mathematically demonstrated and experimentally reproduced; design recommendation. [NUMERICAL](cycles/001/NUMERICAL.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/solver_verify.c spectral formulas, research/implemented/aule-solvers.md verification contract.

**Recommended work** Expose a normwise backward-error metric alongside the current metric and define behavior when operator norm cannot be certified.

**Alternatives** Keep current criterion with explicit nullspace warning · Replace the default stopping metric with a versioned normwise contract.

**Trade-offs** Reliable norm information may be unavailable or expensive for matrix-free operators. Additive structured metrics protect interpretation.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additional metric is compatible. Changing the default verification verdict requires migration notes. **Migration** No mandatory user migration expected.

**Proposed validation** Use known nullspace, near-zero eigenvalues, singular triplets and the genuine wrong-pair case from QA-0001.

**Acceptance** Reports distinguish local-relative and normwise denominators and state which threshold governs verification. Unavailable norm stays explicitly unavailable.

**Release effect** Owner decision before spectral verification freeze. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** QA-0001, COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Original nullspace reports the documented product-relative residual `1` and normwise measurements near the exact `1.76e-17`, across NumC, typed and CSR. Normwise SVD and unsupported scale controls pass. QA-0002 is a separate failure in the default product criterion and verified report path.
- Implementation. c0b53ab · 9e7af98
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Original nullspace reports the documented product-relative residual `1` and normwise measurements near the exact `1.76e-17`, across NumC, typed and CSR. Normwise SVD and unsupported scale controls pass. QA-0002 is a separate failure in the default product criterion and verified report path.

## NUM-0004

### Inverse FFT overflows before restoring the output scale

Numerical accuracy or stability defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** calc.ifft, tensor.ifft, FFT kernel.

**Expected** For [1e308,1e308], inverse FFT yields finite [1e308,0] under the documented normalization.

**Observed** Unnormalized butterfly overflows and final scaling leaves infinity. Small and subnormal controls work.

**Impact** Finite spectral data may yield nonfinite time-domain output without a range warning.

**Evidence** Experimentally reproduced and traced to source. [NUMERICAL](cycles/001/NUMERICAL.md) · [VERDICTS](cycles/002/VERDICTS.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/calculus.c radix-2 FFT inverse scaling, src/typed_tensor.c FFT dispatch.

**Recommended work** Use staged or adaptive power-of-two scaling with exponent-range verification and retain subnormal accuracy where representable.

**Alternatives** Bound the documented input envelope and diagnose excursions · Use a wider or externally validated transform path where available.

**Trade-offs** Scaling per stage protects high magnitudes and can erase very small values. Exact normalization and exceptional values need dedicated tests.

**Architecture** Keep the existing runtime boundary. **Compatibility** A documented range restriction would narrow an existing API claim. **Migration** No mandatory user migration expected.

**Proposed validation** Check binary Float64 outputs against exact size-two and independent larger finite transforms, mixed exponents and subnormals.

**Acceptance** Representable large/subnormal fixtures satisfy the stated error/range contract for calc and typed paths. Out-of-envelope results receive a documented diagnostic.

**Release effect** Yes if unrestricted stable IFFT remains in scope. **Owner approval** Required. **Status** Resolved and independently verified.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Partially verified. Original finite extreme IFFT and subnormal controls pass for both APIs, along with tested complex and mixed-scale cases. An ill-conditioned row ordering still loses a subnormal DC term, also present on the baseline. True output overflow returns infinity without the documented diagnostic the original acceptance criterion calls for. The supported range and cancellation limits remain open before freeze.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified under DEC-010. Both inverse FFT APIs pass original finite and subnormal cases, including both mixed-scale orderings. The oracle confirms infinity for an unrepresentable exact bin; positive and negative overflow controls pass in the suite. The general cancellation limit remains documented.
- Implementation. 4b71194 · 63a3b86 · 36f9aa2 · 62ce33c
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Partially verified. Original finite extreme IFFT and subnormal controls pass for both APIs, along with tested complex and mixed-scale cases. An ill-conditioned row ordering still loses a subnormal DC term, also present on the baseline. True output overflow returns infinity without the documented diagnostic the original acceptance criterion calls for. The supported range and cancellation limits remain open before freeze. · Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified under DEC-010. Both inverse FFT APIs pass original finite and subnormal cases, including both mixed-scale orderings. The oracle confirms infinity for an unrepresentable exact bin; positive and negative overflow controls pass in the suite. The general cancellation limit remains documented.

## QA-0001

### Eigenpair verification falsely passes after harmless vector rescaling

Mathematical correctness defect · High severity · High confidence · Medium implementation complexity.

**Origin** Software Quality, Robustness Testing and Verification. Contributors include Numerical Mathematics and Scientific Computing, Chief Language Coherence, Completeness and Integration Architect, Chair.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** solver.verify_eigen, operator apply, MathDoc.

**Expected** For A=[1e-200], λ=2e-200 and any nonzero scalar vector, normalized residual is exactly 1/3 and must fail tolerance 1e-10.

**Observed** x=[1] gives 1/3 and fails. x=[1e-200] gives zero and passes on dense, diagonal and CSR. MathDoc accepts the result after adding the explicit tolerance field.

**Impact** Verified scientific reports can carry a false eigenpair certificate.

**Evidence** Experimentally reproduced and traced to source. [VERIFICATION](cycles/001/VERIFICATION.md) · [VERDICTS](cycles/002/VERDICTS.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/solver_verify.c:201–240 solver_eigen_residual and eigen_check, src/mathdoc_report.c:174–186 verify_residual.

**Recommended work** Use scale-safe normalization before apply, preserve original reported vector scale, and avoid narrowing residual products before stable norm evaluation.

**Alternatives** Safely rescale the vector with exact powers of two · Return explicit indeterminate status on unreliable residual evaluation.

**Trade-offs** Normalizer must handle real and complex vectors and platform precision. Result-based export should preserve provenance of the supplied criterion.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Rerun the exact rational oracle and real/complex cases across supported representations, exponent extremes and reports.

**Acceptance** Wrong pair fails at every tested nonzero scale with residual 1/3 within 1e-12. Correct pair passes. Verified export rejects the bad pair and preserves an existing output file.

**Release effect** Yes for stable scientific verification and reporting. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Partially verified. The original bad pair reports `1/3` at both vector scales and all three formats. Rejection preserves an existing report. Added real/complex, SVD, true null and inconclusive controls pass on three builds. Cancellation-based false receipts remain under QA-0002.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. The previous scale witness rejects all three wrong pairs at exact reference `1/3` and preserves a valid report byte-for-byte. True null, real/complex, subnormal, extreme-range and inconclusive controls pass on portable, BLAS/LAPACK and sanitizer builds.
- Implementation. edc2762 · ab4b069 · 9e7af98 · b1a9c8a · 2f076de
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Partially verified. The original bad pair reports `1/3` at both vector scales and all three formats. Rejection preserves an existing report. Added real/complex, SVD, true null and inconclusive controls pass on three builds. Cancellation-based false receipts remain under QA-0002. · Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. The previous scale witness rejects all three wrong pairs at exact reference `1/3` and preserves a valid report byte-for-byte. True null, real/complex, subnormal, extreme-range and inconclusive controls pass on portable, BLAS/LAPACK and sanitizer builds.

## SAFE-0001

### Managed heap cap rejects a live working set that fits

Resource-efficiency defect · High severity · High confidence · Medium implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability. Contributors include High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** VM budget, incremental GC.

**Expected** An allocation with a fitting live graph succeeds within the documented managed-budget contract or has a documented bound and recovery policy.

**Observed** The second of two sequential vector allocations terminates at 1,150,000 managed bytes although its live stage uses about 870,000. Explicit collection makes the same capped workload succeed.

**Impact** Budgeted scientific jobs can terminate despite fitting at safe points.

**Evidence** Experimentally reproduced and traced to source. [RUNTIME_SAFETY](cycles/001/RUNTIME_SAFETY.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/vm.c:1311 check_managed_bytes, src/gc.c gcfull and incremental marking.

**Recommended work** At the final failure check, reclaim based on current reachability or report a precisely documented accounting distinction and a safe retry route.

**Alternatives** Complete the in-flight cycle and start a fresh collection at terminal pressure · Provide a documented reserve/hysteresis with current and retained bytes.

**Trade-offs** A fresh pass at terminal pressure may add latency. Hysteresis can reduce churn but changes the effective budget contract.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Run the two-stage fixture and genuinely over-limit controls with normal/stress GC and sanitizer builds.

**Acceptance** Fitting stages complete without user collection and real over-limit cases stop predictably. Preserve accurate counters and managed-versus-RSS documentation.

**Release effect** Yes for stable managed memory budgets. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** SAFE-0004.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. The original live graph succeeds at its 1,150,000-byte cap; the retained-pair control rejects, with normal/stress GC on portable and sanitizer. Larger staged graph control passed. Sustained physical qualification remains external.
- Implementation. ba315f1
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. The original live graph succeeds at its 1,150,000-byte cap; the retained-pair control rejects, with normal/stress GC on portable and sanitizer. Larger staged graph control passed. Sustained physical qualification remains external.

## SAFE-0002

### Transient module startup limit leaves the same VM permanently unable to import it

Reliability defect · High severity · High confidence · Medium implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** VM, module cache, C/Python sessions.

**Expected** Resource-aborted initialization has a documented, safe recovery procedure, including effects of partial execution.

**Observed** The same VM can evaluate unrelated code after raising an instruction cap yet the import remains previously failed. Fresh VM imports successfully and yields 4950.

**Impact** Long-running clients require a VM restart to recover from a transient budget event and may lose unrelated state.

**Evidence** Experimentally reproduced and traced to source. [RUNTIME_SAFETY](cycles/001/RUNTIME_SAFETY.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/vm.c module initialization and failed cache state, src/host.c persistent evaluation.

**Recommended work** Classify permanent vs resource-aborted module initialization and design an explicit retry or invalidation operation.

**Alternatives** Require an explicit new VM and document the lifecycle · Automatically retry only for side-effect-free initialization with enforceable guarantees.

**Trade-offs** Explicit retry preserves control over repeated side effects. Automatic retry risks duplicate I/O or partially published state.

**Architecture** Keep the existing runtime boundary. **Compatibility** New retry behavior needs startup and module-cache migration notes. **Migration** No mandatory user migration expected.

**Proposed validation** Inject a benign instruction-limit stop in initialization, raise cap, verify explicit action and repeatable cleanup with side-effect sentinel.

**Acceptance** A supported recovery restores the module and maintains documented cache, side-effect and unrelated VM state guarantees.

**Release effect** Owner decision before persistent embedding stabilization. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** SAFE-0001, DX-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Verified the approved fresh-VM policy. A resource-aborted import stays poisoned in its original VM; unrelated evaluation survives and a fresh VM loads it. Dependency and partial-binding controls pass. Automatic retry remains outside the agreed scope.
- Implementation. 41132a9
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Verified the approved fresh-VM policy. A resource-aborted import stays poisoned in its original VM; unrelated evaluation survives and a fresh VM loads it. Dependency and partial-binding controls pass. Automatic retry remains outside the agreed scope.

## SAFE-0003

### Recoverable allocation failure terminates a native embedding process

Runtime reliability defect · High severity · High confidence · High implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability. Contributors include Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** C ABI, dense and sparse host ownership, allocation failure handling.

**Expected** The documented C copy API returns an appropriate status under a recoverable allocation failure and leaves ownership consistent.

**Observed** Controlled dense-copy allocation failure exits the embedding process with status 1 instead of returning ARDA_NOMEM. A related CSR boundary concern was identified in source review.

**Impact** One numerical allocation failure can terminate a long-lived host and discard unrelated work.

**Evidence** Experimentally reproduced for dense C copy. Related CSR concern established through source analysis. [RUNTIME_SAFETY](cycles/001/RUNTIME_SAFETY.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** include/arda.h public status API, src/host.c dense and CSR entry points, src/util.c allocation handling, src/sparse.c sparse buffers.

**Recommended work** Route fallible public allocation operations through a scoped status and cleanup boundary. Audit allocation and ownership paths together.

**Alternatives** Use a fallible host allocator with staged publication · Publish a narrower ABI with explicitly supported, verified fallible entry points.

**Trade-offs** A uniform failure model is more maintainable but spans multiple native operations. A narrower API requires owner approval and affects current adapters.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Controlled allocator failure tests at each representative ownership stage, with preexisting output, counters and a same-VM subsequent success.

**Acceptance** Supported calls return specified status and leave no partially published handles, leaked accounted bytes or process termination.

**Release effect** Yes for public in-process C ABI. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** DX-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Controlled static and shared allocation faults return `ARDA_NOMEM` and preserve owned object and callback state across the approved dense copy, clone, borrow and CSR operations. General VM creation/evaluation allocation recovery is deferred by DEC-005. SAFE-0005 separately blocks the tensor cap.
- Implementation. ce803ad
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Controlled static and shared allocation faults return `ARDA_NOMEM` and preserve owned object and callback state across the approved dense copy, clone, borrow and CSR operations. General VM creation/evaluation allocation recovery is deferred by DEC-005. SAFE-0005 separately blocks the tensor cap.

## SAFE-0004

### Failed LU retains private workspace until collection

Memory management defect · Medium severity · High confidence · Low–Medium implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Dense LU, tensor budget, GC cleanup.

**Expected** Exception recovery releases unpublished factorization work promptly under the documented tensor budget.

**Observed** A singular LU retains 32 bytes, causes an immediate fallback allocation to fail, and releases the bytes after an explicit collection. Stress GC masks the problem.

**Impact** Correct algorithms can fail to recover or switch methods under tight budgets.

**Evidence** Experimentally reproduced and traced to source. [RUNTIME_SAFETY](cycles/001/RUNTIME_SAFETY.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/linalg.c LU packed copy and singular failure, src/buffer.c budget-accounted release.

**Recommended work** Release private temporary workspace directly on validation/factorization failure.

**Alternatives** Scope-bound cleanup within shared native workspace ownership · Document explicitly retained objects and provide a deliberate pressure collection.

**Trade-offs** Local cleanup is small. Shared cleanup adds consistency and requires careful enter/leave ownership testing.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Run singular LU and fallback under normal and stress GC with matched tracked bytes before and after error.

**Acceptance** Fallback fits immediately after catching the failure and no private workspace remains charged.

**Release effect** No independently, fix with budget and ownership work. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** SAFE-0001, COH-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Singular LU releases all private bytes before explicit GC; same-budget fallback passes with normal/stress GC and sanitizers. Focused late failure and packing-limit cases pass.
- Implementation. 6a1135a
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Singular LU releases all private bytes before explicit GC; same-budget fallback passes with normal/stress GC and sanitizers. Focused late failure and packing-limit cases pass.

## HPC-0001

### Eager CBLAS provenance reports one worker when the provider uses more

Scientific methodology concern · Medium severity · High confidence · Low–Medium implementation complexity.

**Origin** High-Performance Computing and Resource Optimization. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** CBLAS, compute.cpu, compute plans.

**Expected** Provenance distinguishes requested and observed threads and carries unknown where observation is unavailable.

**Observed** Eager last_packed_matmul_threads is 1 with OpenBLAS requested at 2 and observed worker CPU time. The planned path correctly reports unknown.

**Impact** Scientific comparisons can be described as single-threaded despite provider-owned parallel work.

**Evidence** Experimentally reproduced and traced to source. [HPC](cycles/001/HPC.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/compute.c eager compute.cpu report, src/compute_plan.c planned report, src/dense_gemm.c CBLAS dispatch.

**Recommended work** Use one field schema for provider target, observed team and unavailable status across eager, planned and profiling APIs.

**Alternatives** Return only configured thread count, explicitly labeled · Use provider APIs or instrumentation for supported observations.

**Trade-offs** Unknown is portable and exact. Observation requires provider support and a precise meaning for worker count.

**Architecture** Keep the existing runtime boundary. **Compatibility** Consumers relying on integer-only output need a migration entry. **Migration** No mandatory user migration expected.

**Proposed validation** Use portable, OpenMP and deliberately parallel OpenBLAS providers. Record linkage, settings, process threads and outputs.

**Acceptance** Field reports the actual value when observable and unknown otherwise, with configured counts kept distinct.

**Release effect** Before freezing the eager provenance field. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** DX-0004.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Eager and planned CBLAS both report `mun` with one or two configured OpenBLAS threads, including a run with a real worker. Native OpenMP observed teams match controls. Documentation for empty products remains inconsistent, HPC-0007.
- Implementation. 3a41377
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Eager and planned CBLAS both report `mun` with one or two configured OpenBLAS threads, including a run with a real worker. Native OpenMP observed teams match controls. Documentation for empty products remains inconsistent, HPC-0007.

## HPC-0002

### File CSR row ordering amplifies bounded vector I/O

Performance defect · Medium severity · High confidence · Medium–High implementation complexity.

**Origin** High-Performance Computing and Resource Optimization. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** File CSR, file SpMV, cache locality.

**Expected** A bounded file operator has documented I/O cost as well as a correct result and memory cap.

**Observed** Equivalent grouped and alternating 8192-row cases produce exact answers, yet vector read payload increases from 64 KiB to 256 MiB while meeting memory caps.

**Impact** Dataset layout can make practical Beyond-RAM work very expensive without an explanatory plan.

**Evidence** Experimentally reproduced and traced to source. [HPC](cycles/001/HPC.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/file_compute.c file CSR compute, src/tensor_storage.c buffered file access.

**Recommended work** Expose estimated and observed I/O. Evaluate coalesced index/value reads and a budgeted block cache.

**Alternatives** User-controlled reordering under a documented numerical contract · Keep current plan with a quantified access-pattern limitation.

**Trade-offs** Cache space competes with the output and scratch. Preprocessing can add files or reorder evaluation.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Run grouped/alternating and representative workloads with independent exact result and categories for requested bytes, actual device I/O, RSS, and workspace.

**Acceptance** Maintain output and memory contract. Explain the measured amplification or bound it where an improved plan is advertised.

**Release effect** No under a documented bounded correctness-first scope. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** COH-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Independent grouped and alternating file CSR outputs match exactly under the 128 MiB process cap. Alternating logical vector reads fall from 256 MiB to 64 KiB with 98,304 bytes of work. Exact-budget, malformed late-row and broader locality controls preserve the documented scope. Physical SSD tiers remain open.
- Implementation. c260acf
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Independent grouped and alternating file CSR outputs match exactly under the 128 MiB process cap. Alternating logical vector reads fall from 256 MiB to 64 KiB with 98,304 bytes of work. Exact-budget, malformed late-row and broader locality controls preserve the documented scope. Physical SSD tiers remain open.

## HPC-0003

### Generic distributed CSR requires boxing packed typed inputs

Missing subsystem integration · Medium severity · High confidence · Medium implementation complexity.

**Origin** High-Performance Computing and Resource Optimization. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** MPI, dist.csr, typed tensor interoperability.

**Expected** The stable distributed CSR ingress path efficiently accepts documented rank-local storage without implicit densification or unchecked indices.

**Observed** Two ranks reject typed arrays for the generic constructor. Equivalent lists produce the expected results.

**Impact** Generic scientific CSR partitions can require per-element VM objects and extra memory.

**Evidence** Experimentally reproduced and traced to source. [HPC](cycles/001/HPC.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/dist.c distributed CSR constructor and validation.

**Recommended work** Accept validated typed rank-local buffers with documented copy/ownership and collective preflight.

**Alternatives** Keep lists as an explicitly small ingress path and provide a separate typed constructor · Qualify specialized Poisson plus a specified generic file ingress only.

**Trade-offs** Bulk buffers reduce boxing. Collective staging and globally sized indices require a deliberate contract.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Test two and more ranks, canonical duplicates and index widths, invalid rank-local lengths and budget behavior.

**Acceptance** List and packed inputs agree, or the published scope explicitly limits basic distributed ingress without weakening generic scientific acceptance silently.

**Release effect** Conditional on stable generic bulk CSR ingestion. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** COH-0001, COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Original two-rank packed CSR and independent four-rank mixed boxed/typed, empty shards, copied ownership and collective-error controls pass. General SpMV qualification remains blocked by the separate asymmetric halo case HPC-0005.
- Implementation. 9a1b3b6
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Original two-rank packed CSR and independent four-rank mixed boxed/typed, empty shards, copied ownership and collective-error controls pass. General SpMV qualification remains blocked by the separate asymmetric halo case HPC-0005.

## HPC-0004

### Interruptible pointwise IR silently reduces the requested thread count

Usability defect · Low severity · High confidence · Low implementation complexity.

**Origin** High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Numeric IR, OpenMP, CLI cancellation.

**Expected** A plan explains why its observed worker count differs from the request.

**Observed** A two-worker requested run uses one worker when armed for cancellation, with identical results and the actual team reported correctly.

**Impact** The observed slowdown is difficult to interpret from the technical plan.

**Evidence** Experimentally reproduced and traced to source. [HPC](cycles/001/HPC.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/numeric_ir.c interruptible execution restrictions, src/main.c --interruptible.

**Recommended work** Document and label serial execution used for bounded cancellation polling.

**Alternatives** Later support cooperative cancellation in parallel kernels.

**Trade-offs** Serial operation simplifies cancellation and reduces throughput. Parallel cancellation needs precise cleanup and polling guarantees.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Compare plans, exact results and explicit controls under both CLI modes.

**Acceptance** Explain the restriction in user-facing plans and preserve the existing supported interruption policy.

**Release effect** No. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** HPC-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Portable/native OpenMP controls produce identical results. Native plan reports two workers normally, one under interruptible policy, and identifies the serial trace policy. Production cancellation stress beyond the bounded controls remains unqualified.
- Implementation. 69e3dc2 · 3a41377
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Portable/native OpenMP controls produce identical results. Native plan reports two workers normally, one under interruptible policy, and identifies the serial trace policy. Production cancellation stress beyond the bounded controls remains unqualified.

## DX-0001

### Executable-only install omits advertised CLI tools and stable ABI distribution

Usability defect · High severity · High confidence · Medium–High implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** CLI, packaging, public C and Python APIs.

**Expected** A clean supported release archive installs the promised runtime, tools and public C interface outside a source tree.

**Observed** The documented single binary copy runs scripts and check but test/profile/build fail looking for tools/arda_cli.py. Existing static C and Python adapters pass within the checkout.

**Impact** Scientists cannot reproduce developer documentation from the advertised installed layout.

**Evidence** Experimentally reproduced and traced to source. [DEVELOPER_EXPERIENCE](cycles/001/DEVELOPER_EXPERIENCE.md) · [VERDICTS](cycles/002/VERDICTS.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** README.md Quick start, src/main.c tooling lookup, Makefile build outputs, include/arda.h public API.

**Recommended work** Ship a relocatable version-matched distribution with CLI tools and public headers/libraries. Define a narrower standalone runtime artifact if useful.

**Alternatives** Separate versioned core and tool distributions with explicit coverage · Compile selected essential tools into the native binary.

**Trade-offs** A complete prefix adds install maintenance. Separate artifacts preserve lightweight runtime delivery but need explicit boundaries and versions.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Clean archive, nonprivileged prefix, move prefix, foreign working directory, documented CLI workflows, C/Python linking and compatibility smoke checks.

**Acceptance** All commands and adapters advertised for the chosen release artifact work from an independent installed prefix and platform matrix.

**Release effect** Yes for 1.0 packaged tools and public ABI. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** SAFE-0003, LANG-0001.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Partially verified. Independent clean-archive install and relocation pass CLI, static/shared C and Python consumers. The README quickstart still points to a binary copy that cannot run the developer tools. Stable ABI/platform qualification and canonical build reproducibility remain open.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified for the tested x86-64 prefixes. Exact-archive clean build, unprivileged staged installation and relocation into a path with spaces pass CLI, C static, C shared, Python and installed project workflows on Ubuntu 24.04.5 and Debian 13. Debian installed notebook passes. Ubuntu's notebook case was skipped because optional Jupyter packages were absent. Release artifact and final ABI qualification remain open.
- Implementation. 554ecd7 · d081aae
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Partially verified. Independent clean-archive install and relocation pass CLI, static/shared C and Python consumers. The README quickstart still points to a binary copy that cannot run the developer tools. Stable ABI/platform qualification and canonical build reproducibility remain open. · Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified for the tested x86-64 prefixes. Exact-archive clean build, unprivileged staged installation and relocation into a path with spaces pass CLI, C static, C shared, Python and installed project workflows on Ubuntu 24.04.5 and Debian 13. Debian installed notebook passes. Ubuntu's notebook case was skipped because optional Jupyter packages were absent. Release artifact and final ABI qualification remain open.

## DX-0002

### Editor resolves bare standard imports differently from runtime

Documentation and tooling correctness defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability. Contributors include Chief Language Coherence, Completeness and Integration Architect.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** LSP, import resolution, MathDoc hover.

**Expected** Definition and hover identify the same module and mathematical source as runtime import resolution.

**Observed** A local tensor.arda with mean=99 is shown in LSP hover for bare import tensor, while the runtime binds standard mean and returns 2.

**Impact** A scientist can inspect the wrong formula while running a correct calculation.

**Evidence** Experimentally reproduced and traced to source. [DEVELOPER_EXPERIENCE](cycles/001/DEVELOPER_EXPERIENCE.md) · [VERDICTS](cycles/002/VERDICTS.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** tools/arda_lsp.py editor resolution and hover, src/vm.c runtime standard module resolution.

**Recommended work** Share import resolution metadata with the frontend and surface unresolved bindings explicitly.

**Alternatives** Display only syntactic information for ambiguous imports until shared resolution is available.

**Trade-offs** Shared resolution avoids tool drift. Static lookup cannot execute dynamic imports or require evaluation side effects.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Test builtin, local, quoted, locked package, aliased and ambiguous names with live LSP and runtime.

**Acceptance** Go-to-definition and static hover agree with runtime for resolvable names around collisions, with honest unknown for dynamic cases.

**Release effect** Conditional on stable scientific editor provenance. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** DX-0001, COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Partially verified. Original native-standard module collision now resolves correctly in installed live LSP. An unsaved locked-package definition can still supply an editor hover inconsistent with the verified runtime package.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Focused live LSP test covers pristine lock, unsaved modification, disk drift and relocking. From both installed prefixes, runtime computes `10` and hover withholds unsaved constant `77`.
- Implementation. a554627 · 351597f
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Partially verified. Original native-standard module collision now resolves correctly in installed live LSP. An unsaved locked-package definition can still supply an editor hover inconsistent with the verified runtime package. · Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Focused live LSP test covers pristine lock, unsaved modification, disk drift and relocking. From both installed prefixes, runtime computes `10` and hover withholds unsaved constant `77`.

## DX-0003

### Scientific file paths inherit the caller directory during project runs

Usability defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Project CLI, filesystem path resolution, reproduction.

**Expected** Public project instructions specify a repeatable base for relative data inputs and generated artifacts.

**Observed** The documented workflow succeeds from the project directory and cannot locate the bundled fixture when its source is invoked explicitly from outside.

**Impact** Reproduction by absolute script path can fail or refer to a different relative input.

**Evidence** Experimentally reproduced and traced to source. [DEVELOPER_EXPERIENCE](cycles/001/DEVELOPER_EXPERIENCE.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** tools/arda_cli.py CLI and project dispatch, tools/arda_project.py project context, src/main.c standalone run.

**Recommended work** Keep explicit caller-directory behavior for ordinary script execution, document project context and expose an explicit project root or workdir where needed.

**Alternatives** Switch project commands to manifest-relative by default · Provide a public path resolution helper for workflows.

**Trade-offs** Changing process workdir can redirect outputs and break callers, particularly embedding. Explicit options require tutorial clarity.

**Architecture** Keep the existing runtime boundary. **Compatibility** Changing implicit path rules is breaking for some scripts. **Migration** Pass an explicit working directory or migrate workflows to a declared path helper.

**Proposed validation** Run the same restored bundle from outside and inside the tree with documented options, then compare inputs, hashes and outputs.

**Acceptance** Path roots are documented and verified with relocation, shell invocations and both direct and project modes.

**Release effect** No after explicit contract, owner decision if defaults change. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** DX-0004.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. A relocated sparse project ran from outside its tree with explicit `--workdir`, preserving caller semantics without the option and placing outputs in the selected directory.
- Implementation. 5faeabf
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. A relocated sparse project ran from outside its tree with explicit `--workdir`, preserving caller semantics without the option and placing outputs in the selected directory.

## DX-0004

### Input verification receipts do not establish run identity or cross-machine replay

Incomplete existing functionality · High severity · High confidence · Medium–High implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability. Contributors include Chief Language Coherence, Completeness and Integration Architect, High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Input manifests, compute provenance, replay.

**Expected** A published reproducibility record has sufficient run identity and numeric conditions to independently replay a declared workflow.

**Observed** Distinct portable and MPI builds produce the same input receipt. This satisfies its input-only behavior and does not identify build or backend provenance.

**Impact** A green receipt can be misread as evidence of numerical replay without a separate run record.

**Evidence** Experimentally reproduced and traced to source. [DEVELOPER_EXPERIENCE](cycles/001/DEVELOPER_EXPERIENCE.md) · [VERDICTS](cycles/002/VERDICTS.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/compute.c manifest export, tools/arda_cli.py reproduction command, src/experiment.c persistence.

**Recommended work** Retain input receipts and add a versioned run record for release/build identity, algorithm, backend, relevant parallel settings, inputs, verification and tolerances.

**Alternatives** Define a separate run artifact that references the existing input receipt · Extend the manifest with an explicitly optional, versioned run section.

**Trade-offs** Distinct artifacts keep semantics clear. A combined format simplifies transfer but needs controlled versioning and compatibility.

**Architecture** Keep the existing runtime boundary. **Compatibility** Retain old input-only receipts and version any added run data. **Migration** No mandatory user migration expected.

**Proposed validation** Replay on two qualified machines, compare equivalent and deliberately different configurations, and validate both the receipt and scientific output.

**Acceptance** Input-only validation remains supported. Stable workflows produce traceable run identity and independently qualify replay within documented tolerance.

**Release effect** Yes for stable reproducibility claims. **Owner approval** Required. **Status** Partially resolved.

**Related findings** DX-0001, DX-0003, HPC-0001, COH-0002.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Partially verified. Independent relocated replay identifies executable/build differences, validates both inputs and checks the solution residual. Ordinary negative controls pass. A QA-0002 cancellation case still returns `numerically_verified=true` for an exact residual of two. Independent cross-machine replay remains open.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Local portion verified. Cross-machine pending. Debian → Ubuntu and Ubuntu → Debian passed using fresh relocated builds on the same physical host. Each confirmed two input hashes, solution `[1,2,3]`, independent residual zero and distinct executable identities. Each refused wrong solution, changed tolerance, changed input and the residual-2 cancellation witness. Valid cancellation control passed. Independent replay across machines stays open for the post-merge physical laptop campaign.
- Implementation. c6db97a · b1a9c8a · 61789a2
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Partially verified. Independent relocated replay identifies executable/build differences, validates both inputs and checks the solution residual. Ordinary negative controls pass. A QA-0002 cancellation case still returns `numerically_verified=true` for an exact residual of two. Independent cross-machine replay remains open. · Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Local portion verified. Cross-machine pending. Debian → Ubuntu and Ubuntu → Debian passed using fresh relocated builds on the same physical host. Each confirmed two input hashes, solution `[1,2,3]`, independent residual zero and distinct executable identities. Each refused wrong solution, changed tolerance, changed input and the residual-2 cancellation witness. Valid cancellation control passed. Independent replay across machines stays open for the post-merge physical laptop campaign.

## COH-0001

### Equivalent Float64 representations do not compose under tight budgets

Missing subsystem integration · High severity · High confidence · High implementation complexity.

**Origin** Chief Language Coherence, Completeness and Integration Architect. Contributors include Numerical Mathematics and Scientific Computing, High-Performance Computing and Resource Optimization, Runtime Safety, Memory Management and Reliability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** Typed tensors, NumC, sparse, linop, linalg, ACE.

**Expected** Read-only operations accept the documented supported Float64 view capabilities and report genuinely unsupported combinations accurately.

**Observed** Heap typed and mapped equivalents work in selected plans and solver paths, while direct APIs reject them or require a packing conversion that exhausts a budget where planned apply succeeds.

**Impact** Scientifically equivalent data becomes non-composable when stored as file-backed or typed arrays, and the user incurs hidden costs from conversion patterns.

**Evidence** Experimentally reproduced and traced to source. [COHERENCE](cycles/001/COHERENCE.md) · [VERDICTS](cycles/002/VERDICTS.md)

**Source locations** src/sparse_algebra.c direct sparse matvec, src/linop.c public apply and solver paths, src/linalg.c legacy input handling, src/compute_plan.c apply planning.

**Recommended work** Adopt a shared Float64 input capability contract over existing layout primitives. Explicitly budget any real operation-specific packing and preserve sparse storage.

**Alternatives** Provide explicit bounded adapters for unsupported layouts · Expose a preferred uniform operator frontend with migration for legacy entry points.

**Trade-offs** Shared semantics reduce duplicate dispatch. Universal layout support would overpromise where fragmentation or random I/O is intrinsically expensive.

**Architecture** Share capability validation without imposing identical storage or output types. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Compare legacy, heap typed, strided, mapped and tracked cases. Test expected output, type, unsupported codes, operators and exact budget bounds.

**Acceptance** Core promised operations agree on exact small fixtures and avoid undocumented allocations. Unsupported layouts have explicit, accurate diagnostics.

**Release effect** Yes for intended typed Float64 and operator composition. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** SAFE-0004, HPC-0002, HPC-0003.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Verified. Direct typed/mapped operations work down to the output-only cap on the promised paths, with NumC output compatibility, signed strides, preserved sparse VJP and explicit tracked-operand diagnostics. Typed LU remains outside DEC-004. SAFE-0005 is a separate accounting regression.
- Implementation. 9a1b3b6
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Verified. Direct typed/mapped operations work down to the output-only cap on the promised paths, with NumC output compatibility, signed strides, preserved sparse VJP and explicit tracked-operand diagnostics. Typed LU remains outside DEC-004. SAFE-0005 is a separate accounting regression.

## COH-0002

### Native and distributed verification results lack a common MathDoc receipt

Missing subsystem integration · Medium severity · High confidence · Medium–High implementation complexity.

**Origin** Chief Language Coherence, Completeness and Integration Architect. Contributors include Software Quality, Robustness Testing and Verification, Numerical Mathematics and Scientific Computing, High-Performance Computing and Resource Optimization, Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 001, `330e94ce1c850e5c01b0154a21b89b9c42383574`.
**Components** dist.pcg, solver verification, MathDoc, run provenance.

**Expected** Verification output has clearly defined units, normalization and threshold and can be exported with its actual scope and provenance.

**Observed** Direct native verifier output lacks a tolerance field. Distributed PCG output fails MathDoc export for nonzero and zero RHS. A manually recomputed global norm and absolute threshold permit export.

**Impact** Users must translate stopping criteria themselves and can mislabel a recurrence estimate as independent verification.

**Evidence** Experimentally reproduced and traced to source. [COHERENCE](cycles/001/COHERENCE.md) · [VERDICTS](cycles/002/VERDICTS.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/dist.c distributed residual report, src/solver_verify.c native result fields, src/mathdoc_report.c:174–186 verified export.

**Recommended work** Define an additive measurement receipt with residual kind, value, threshold, scale, checking method and backend provenance. Validate before passing it to MathDoc.

**Alternatives** Provide an explicit distributed-only exporter or verified adapter · Keep current map and publish a precise manual adapter with versioned contract.

**Trade-offs** An additive receipt simplifies reporting with migration costs for tooling. Independent global verification may require an extra matvec and reduction.

**Architecture** Keep the existing runtime boundary. **Compatibility** Additive or corrective within pre-1.0 contracts. **Migration** No mandatory user migration expected.

**Proposed validation** Export for zero/nonzero RHS, valid/invalid residuals, local/eigen/distributed backends and mismatch cases, with independent global residual check.

**Acceptance** Receipt truthfully preserves units and tested condition, distinguishes solver termination from verification, rejects insufficient evidence under the verified gate, and preserves legacy receipt semantics.

**Release effect** Yes for claimed stable verified distributed reporting. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** QA-0001, NUM-0002, NUM-0003, DX-0004.

- Cycle 001, 2026-11-30, `330e94ce1c850e5c01b0154a21b89b9c42383574`. First recorded by the board.
- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. Partially verified. Direct native local and two-rank MPI receipts export with metric and provenance, reject a wrong simple result and require explicit zero-RHS `atol`. QA-0002 separately reproduced a false native MPI receipt and successful MathDoc publication for an exact residual of one.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Valid local and distributed receipts publish with explicit provenance and bounds. Zero RHS requires explicit absolute tolerance for a native receipt. Wrong solutions and cancellation fail; the documented caller-supplied compatibility route remains distinguishable.
- Implementation. c0b53ab · 6651b96 · b1a9c8a
- Independent verification. Cycle 002 at 2dedb67c3a01290f8b368f8b0b62d8f35063a555. Partially verified. Direct native local and two-rank MPI receipts export with metric and provenance, reject a wrong simple result and require explicit zero-RHS `atol`. QA-0002 separately reproduced a false native MPI receipt and successful MathDoc publication for an exact residual of one. · Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Valid local and distributed receipts publish with explicit provenance and bounds. Zero RHS requires explicit absolute tolerance for a native receipt. Wrong solutions and cancellation fail; the documented caller-supplied compatibility route remains distinguishable.

## NUM-0005

### Least-squares initialization loses the scaled normal right-hand side

Numerical accuracy or stability defect · High severity · High confidence · Medium implementation complexity.

**Origin** Numerical Mathematics and Scientific Computing.
**First recorded** 2026-11-30, cycle 002, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`.
**Components** LSQR, LSMR, explicit linear operators.

**Expected** A well-conditioned scalar system with A and b both 1e-200 accepts the exact solution 1.

**Observed** All NumC, typed and CSR candidates return 0 at iteration zero with both reported residuals 1. The baseline returns 1 in one iteration.

**Impact** A previously working and fully representable scientific solve regresses under uniform scaling.

**Evidence** Experimentally reproduced with traced scope. [NUMERICAL](cycles/002/NUMERICAL.md) · [SUMMARY](cycles/002/SUMMARY.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/least_squares.c evaluate, src/krylov.c krylov_run.

**Recommended work** Normalize the accurate transposed RHS before narrowing the direction to Float64. Preserve the separately bounded residual normalization.

**Alternatives** Use an exact power-of-two exponent representation for normal RHS direction and magnitude..

**Trade-offs** Scaling needs care to preserve small cancellation terms and support the native long-double range on all declared targets.

**Architecture** Preserve the approved public contract and budget rules. **Compatibility** Preserve approved API shape and documented behavior, with any contract changes explicitly approved. **Migration** No mandatory migration expected for a corrective change.

**Proposed validation** Compare baseline/candidate small, ordinary and upper finite powers; run scalar/rectangular, two algorithms and three representations.

**Acceptance** Small well-conditioned fixture converges to 1 with correct residuals; original six-order acceptance remains green; inconclusive fixtures remain nonconverged.

**Release effect** Yes for merge and stable explicit least squares. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** NUM-0002.

- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. First recorded by the independent board.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. At `1e-200`, `1` and `1e200`, both LSQR and LSMR recover exactly `1` in one iteration across NumC, typed Float64 and CSR. Independently checked primal and normal residuals are zero. The raw public Float64 transpose has its own range limit and can underflow or overflow at these scales.
- Implementation. 30b99e0
- Independent verification. Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. At `1e-200`, `1` and `1e200`, both LSQR and LSMR recover exactly `1` in one iteration across NumC, typed Float64 and CSR. Independently checked primal and normal residuals are zero. The raw public Float64 transpose has its own range limit and can underflow or overflow at these scales.

## QA-0002

### Cancellation produces false native scientific verification receipts

Mathematical correctness defect · High severity · High confidence · High implementation complexity.

**Origin** Software Quality, Robustness Testing and Verification. Contributors include Chair, Chief Language Coherence, Completeness and Integration Architect, Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 002, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`.
**Components** solver verification, dist.verify, MathDoc, experiment.check_replay.

**Expected** An explicitly wrong linear, eigen or singular result fails its documented tolerance or returns inconclusive when arithmetic cannot adjudicate.

**Observed** Exact residuals 2, 1/5 and 1 can be rounded to zero in linear, eigen and SVD fixtures. Native receipts pass export, replay and a distributed cancellation witness.

**Impact** An incorrect scientific result can be presented as independently recomputed and verified.

**Evidence** Experimentally reproduced with traced scope. [VERIFICATION](cycles/002/VERIFICATION.md) · [SUMMARY](cycles/002/SUMMARY.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/solver_verify.c operator products and residuals, src/linop.c typed forward apply, src/dist.c distributed residual, src/experiment.c replay comparison.

**Recommended work** Use checked verification apply with an adequately bounded forward-product error and keep failure/inconclusive decisions distinct.

**Alternatives** Recompute disputed rows with compensated, wider or exactly accumulated products under a declared resource contract..

**Trade-offs** Different operator representations have different error and workspace costs. A positive criterion needs credible evidence when forward cancellation is severe.

**Architecture** Preserve the approved public contract and budget rules. **Compatibility** Preserve approved API shape and documented behavior, with any contract changes explicitly approved. **Migration** No mandatory migration expected for a corrective change.

**Proposed validation** Use exact integer/rational oracles for local real/complex, true null and invalid spectral cases, aligned row/column permutations and two-rank distributed checks.

**Acceptance** All false witness receipts fail or return inconclusive. Previously published valid reports survive rejection. Replay refuses the invalid solution and representative exact valid controls pass.

**Release effect** Yes for merge and verified reporting/replay. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** QA-0001.

- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. First recorded by the independent board.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Linear witness returns exact residual `2` with false verdicts and MathDoc rejection for NumC, typed and CSR. Focused test adds a reversed typed view, checks replay refusal and leaves the valid report intact. Spectral witness returns `1/5` for eigen and `1` for SVD across all three formats. Separate structured uncertifiable cases return false/inconclusive. Local MPI returns exact absolute residual `1` at `atol=0.5`, refuses export and publishes valid controls.
- Implementation. b1a9c8a · 2f076de
- Independent verification. Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Linear witness returns exact residual `2` with false verdicts and MathDoc rejection for NumC, typed and CSR. Focused test adds a reversed typed view, checks replay refusal and leaves the valid report intact. Spectral witness returns `1/5` for eigen and `1` for SVD across all three formats. Separate structured uncertifiable cases return false/inconclusive. Local MPI returns exact absolute residual `1` at `atol=0.5`, refuses export and publishes valid controls.

## SAFE-0005

### Tensor allocation overcommits a budget before clearing idle workspace

Resource reliability defect · High severity · High confidence · Medium implementation complexity.

**Origin** Runtime Safety, Memory Management and Reliability.
**First recorded** 2026-11-30, cycle 002, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`.
**Components** tensor budgets, workspace cache, C copy and native tensors.

**Expected** Owned payload plus idle workspace remains within the documented cap throughout allocation.

**Observed** At a 524,288-byte cap, allocator events show 1,048,576 live payload/workspace bytes on candidate and 524,288 on baseline. Candidate counter still reports 524,288.

**Impact** Constrained scientific workloads can exceed the cap with no reliable telemetry.

**Evidence** Experimentally reproduced with traced scope. [RUNTIME_SAFETY](cycles/002/RUNTIME_SAFETY.md) · [SUMMARY](cycles/002/SUMMARY.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/buffer.c:93 owned budget accounting, src/host.c:332 host allocation.

**Recommended work** Trim cache or reserve capacity before allocating payload and preserve recoverable allocation ownership.

**Alternatives** Introduce an explicit reservation and rollback protocol with observable transient budget charges..

**Trade-offs** Early trimming may discard reusable cache if an allocation later fails. The public failure/state contract must describe any change.

**Architecture** Preserve the approved public contract and budget rules. **Compatibility** Preserve approved API shape and documented behavior, with any contract changes explicitly approved. **Migration** No mandatory migration expected for a corrective change.

**Proposed validation** Repeat allocator event recording through C tensor copy and ordinary NumC allocation, including actual peak, normal/stress GC and injected allocation faults.

**Acceptance** Actual live payload/cache stays within the cap throughout both original paths. Counters and documented ownership agree after success and failure.

**Release effect** Yes for merge and stable tensor budget accounting. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** SAFE-0003.

- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. First recorded by the independent board.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Actual payload plus idle workspace and the published peak both equal `524288` bytes for NumC and C tensor copy at the same cap, under normal and stress GC. With a partial-fit cap of `786432`, the cache is evicted and peak remains `524288`. With a cap of `1048576`, payload and cache coexist at exactly `1048576` by both measures. Portable static/shared and sanitized static allocation-fault tests pass under the scoped ABI. The sanitized shared fault harness has the same ASan startup abort on base and candidate and supplies no coverage.
- Implementation. eb43f31
- Independent verification. Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Actual payload plus idle workspace and the published peak both equal `524288` bytes for NumC and C tensor copy at the same cap, under normal and stress GC. With a partial-fit cap of `786432`, the cache is evicted and peak remains `524288`. With a cap of `1048576`, payload and cache coexist at exactly `1048576` by both measures. Portable static/shared and sanitized static allocation-fault tests pass under the scoped ABI. The sanitized shared fault harness has the same ASan startup abort on base and candidate and supplies no coverage.

## HPC-0005

### Asymmetric MPI halo exchange can hang on a single host

Reliability defect · High severity · High confidence · Medium implementation complexity.

**Origin** High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 002, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`.
**Components** dist.spmv, halo transport, Open MPI.

**Expected** Both ranks complete a valid triangular distributed 2×2 matrix-vector product and obtain local components 8 and -8.

**Observed** Baseline and candidate hang on the rank expecting one value; a send-only rank returns -8. Distinct-buffer controls with the same collective counts complete.

**Impact** A valid scientific job can hang even on a qualifying single-host deployment.

**Evidence** Experimentally reproduced with traced scope. [HPC](cycles/002/HPC.md) · [SUMMARY](cycles/002/SUMMARY.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/dist.c:470–500 halo buffers, Open MPI 5.0.7 libnbc pointer alias in-place check.

**Recommended work** Preserve distinct valid send/receive buffer locations for asymmetric and zero-count participants, and enter the collective consistently.

**Alternatives** Use a transport abstraction or bounded point-to-point plan with equivalent completion guarantees..

**Trade-offs** Changes must preserve halo bounds, empty participants, progress and cancellation semantics.

**Architecture** Preserve the approved public contract and budget rules. **Compatibility** Preserve approved API shape and documented behavior, with any contract changes explicitly approved. **Migration** No mandatory migration expected for a corrective change.

**Proposed validation** Exercise one-way, isolated and bidirectional exchanges with exact oracle, hard deadline and existing two- and four-rank regressions.

**Acceptance** Both ranks return exact expected results within the deadline with boxed, packed and mixed ingress. Document provider scope; physical multi-node remains owner-deferred.

**Release effect** Yes for merge and qualified optional single-host MPI. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** HPC-0003.

- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. First recorded by the independent board.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Open MPI 5.0.7, two ranks, oversubscription allowed, `--gc-stress`, 15-second deadline. Rank 0 returns `[8]`, rank 1 `[-8]` in 0.364 s elapsed. The 27-case suite passes with empty shards, two/four-rank direct and planned products, and packed, boxed and mixed ingress. Physical multi-node coverage is deferred.
- Implementation. b6c4014
- Independent verification. Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Open MPI 5.0.7, two ranks, oversubscription allowed, `--gc-stress`, 15-second deadline. Rank 0 returns `[8]`, rank 1 `[-8]` in 0.364 s elapsed. The 27-case suite passes with empty shards, two/four-rank direct and planned products, and packed, boxed and mixed ingress. Physical multi-node coverage is deferred.

## HPC-0006

### Verified dense LSQR remains above the roadmap performance target

Performance defect · Medium severity · High confidence · High implementation complexity.

**Origin** High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 002, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`.
**Components** LSQR, compensated transpose, least-squares verification.

**Expected** An unexplained median regression above 10% is investigated at equivalent accuracy and work.

**Observed** Eight 160×64 dense solves take 47.6 ms median on candidate and 10.8 ms on exact baseline, 4.43×, with 40 iterations and verified accuracy on both.

**Impact** Ordinary scientific solves now cost substantially more on the measured host even at equal solution quality.

**Evidence** Experimentally reproduced with traced scope. [SUMMARY](cycles/002/SUMMARY.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/linop.c transpose paths, src/least_squares.c residual evaluation.

**Recommended work** Keep credible certification and optimize or document an evidence-backed exception approved at release qualification.

**Alternatives** Use a fast checked path with selective fallback for ill-conditioned or cancellation-sensitive iterations..

**Trade-offs** Some extra cost is warranted for correctness. Equivalence and workspace must be measured before changing iteration or tolerance policy.

**Architecture** Preserve the approved public contract and budget rules. **Compatibility** Preserve approved API shape and documented behavior, with any contract changes explicitly approved. **Migration** No mandatory migration expected for a corrective change.

**Proposed validation** Repeat alternating pinned runs at exact baseline/candidate, include ordinary/cancellation and multiple shapes, record accuracy and resource overhead.

**Acceptance** Meet the documented target on qualified hardware or record the justified, measured exception without weakening correctness.

**Release effect** Open for performance qualification; roadmap allows a documented justified exception. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** NUM-0002.

- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. First recorded by the independent board.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified for the board workload. At the same `1e-11` stopping tolerance, the candidate's median is 10.91 ms to the historical baseline's 11.73 ms. Against review base `b3864fe`, a separate pair measures 7.77 ms versus 46.12 ms. Iterations, actual residuals and workspace are reported below. Sustained physical performance is pending.
- Implementation. 61f1da2 · d48c246 · a158238
- Independent verification. Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified for the board workload. At the same `1e-11` stopping tolerance, the candidate's median is 10.91 ms to the historical baseline's 11.73 ms. Against review base `b3864fe`, a separate pair measures 7.77 ms versus 46.12 ms. Iterations, actual residuals and workspace are reported below. Sustained physical performance is pending.

## HPC-0007

### Empty GEMM leaves previous worker observation despite a stale documentation promise

Documentation defect · Low severity · High confidence · Low implementation complexity.

**Origin** High-Performance Computing and Resource Optimization.
**First recorded** 2026-11-30, cycle 002, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`.
**Components** compute.cpu, empty eager GEMM.

**Expected** The worker observation documents when an empty product updates its value.

**Observed** The current field retains unknown or the previous two-worker product. The existing prose says an empty eager product records one.

**Impact** Pre-freeze callers can misread a stale worker observation as pertaining to the latest empty call.

**Evidence** Experimentally reproduced with traced scope. [HPC](cycles/002/HPC.md) · [SUMMARY](cycles/002/SUMMARY.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** research/implemented/transforms-and-kernels.md:76, src/dense_gemm.c worker observation.

**Recommended work** Document last executed nonempty packed product semantics or explicitly represent the empty event.

**Alternatives** Update the field on an empty product with a distinct no-work value..

**Trade-offs** A documentation clarification preserves callers; an explicit value is clearer but changes what a caller observes.

**Architecture** Preserve the approved public contract and budget rules. **Compatibility** Preserve approved API shape and documented behavior, with any contract changes explicitly approved. **Migration** No mandatory migration expected for a corrective change.

**Proposed validation** Run empty-first and nonempty-then-empty cases in native and CBLAS configurations.

**Acceptance** Documentation and observed worker-field state agree in both sequences.

**Release effect** No. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** HPC-0001.

- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. First recorded by the independent board.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Empty-first and empty-after packed GEMM tests pass on native OpenMP and OpenBLAS builds. The guide now describes the latest nonempty product observation.
- Implementation. d081aae
- Independent verification. Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified. Empty-first and empty-after packed GEMM tests pass on native OpenMP and OpenBLAS builds. The guide now describes the latest nonempty product observation.

## LANG-0004

### Host-directed rounding changes inexact source literal values

Language consistency defect · Medium severity · High confidence · Medium implementation complexity.

**Origin** Programming Language and Compiler Engineering.
**First recorded** 2026-11-30, cycle 002, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`.
**Components** source lexer, host FENV, embedding.

**Expected** Embedding documentation specifies how inexact source literals round under a caller-directed mode.

**Observed** The exact midpoint 1+2^-53 decodes to 1 with FE_DOWNWARD and the next value with FE_UPWARD in both revisions. Machine text independently ties to even and preserves ambient mode.

**Impact** Identical source can translate to different Float64 bits when host-directed arithmetic is otherwise intentional.

**Evidence** Experimentally reproduced with traced scope. [LANGUAGE](cycles/002/LANGUAGE.md) · [SUMMARY](cycles/002/SUMMARY.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** src/lexer.c decimal conversion, src/numeric_locale.c numeric_strtod.

**Recommended work** Define nearest-even for source literals while preserving caller fenv, or explicitly specify ambient rounding.

**Alternatives** Qualify only the default-nearest source semantics for 1.0 and document the ambient limit..

**Trade-offs** A fixed conversion simplifies reproducibility. Directed-mode users may expect arithmetic and parsing to follow the same policy.

**Architecture** Preserve the approved public contract and budget rules. **Compatibility** Preserve approved API shape and documented behavior, with any contract changes explicitly approved. **Migration** No mandatory migration expected for a corrective change.

**Proposed validation** Repeat the exact midpoint and neighboring decimals in static and shared C embedding with bit/flag checks.

**Acceptance** Approved semantics are documented and independently reproduced across supported embedding configurations.

**Release effect** No for default-nearest qualification; document or decide before freeze. **Owner approval** Required. **Status** Resolved and independently verified.

**Related findings** LANG-0001.

- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. First recorded by the independent board.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified under DEC-011. Portable and sanitized static/shared C host probes pass nearest-even halfway and adjacent decimals, the subnormal boundary, three directed rounding modes, exception flags and restoration after a frontend error.
- Implementation. 0f56bb7 · 62ce33c
- Independent verification. Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified under DEC-011. Portable and sanitized static/shared C host probes pass nearest-even halfway and adjacent decimals, the subnormal boundary, three directed rounding modes, exception flags and restoration after a frontend error.

## DX-0005

### Default clean build embeds the checkout path in release binary identity

Build reproducibility gap · Medium severity · High confidence · Medium implementation complexity.

**Origin** Scientific Developer Experience, Documentation and Interoperability.
**First recorded** 2026-11-30, cycle 002, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`.
**Components** C11 build, packaging, replay artifact identity.

**Expected** The canonical release build recipe has independent reproducible artifact evidence from isolated source paths.

**Observed** Same source and default flags produce distinct ELF hashes; the embedded debug compile directory differs between archive and checkout builds.

**Impact** Default binaries lack stable artifact identity across source directory moves.

**Evidence** Experimentally reproduced with traced scope. [DEVELOPER_EXPERIENCE](cycles/002/DEVELOPER_EXPERIENCE.md) · [SUMMARY](cycles/002/SUMMARY.md) · [INDEPENDENT_REREVIEW](cycles/002/INDEPENDENT_REREVIEW.md)

**Source locations** Makefile default debug flags, ELF DW_AT_comp_dir.

**Recommended work** Specify and validate a canonical release recipe with mapped build prefixes or separate debug delivery.

**Alternatives** Use assembly or strip controls only when their exact provenance and compatibility are specified..

**Trade-offs** Debug path trade-offs should preserve usable release diagnostics and a repeatable artifact definition.

**Architecture** Preserve the approved public contract and budget rules. **Compatibility** Preserve approved API shape and documented behavior, with any contract changes explicitly approved. **Migration** No mandatory migration expected for a corrective change.

**Proposed validation** Build the same pinned source twice from separate directories using the canonical recipe; compare executable, header, libraries and package digests.

**Acceptance** Reproducible artifacts for declared platforms match under agreed build inputs, or any intentionally variable fields are explicitly defined and justified.

**Release effect** Yes for the reproducible-build release gate; no independent merge blocker. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** DX-0001.

- Cycle 002, 2026-11-30, `2dedb67c3a01290f8b368f8b0b62d8f35063a555`. First recorded by the independent board.
- Cycle 002, 2026-12-01, `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified for the tested toolchains. On Debian GCC 14.2 and Ubuntu GCC 13.3/binutils 2.42, two clean `REPRODUCIBLE=1` builds per environment produce byte-identical CLI, static archive, and shared library, including a source path with spaces. Toolchains have distinct binary hashes.
- Implementation. d081aae
- Independent verification. Follow-up at `bb42a118d8e89ea8667ecbfa870ea2fed19fa10b`. Verified for the tested toolchains. On Debian GCC 14.2 and Ubuntu GCC 13.3/binutils 2.42, two clean `REPRODUCIBLE=1` builds per environment produce byte-identical CLI, static archive, and shared library, including a source path with spaces. Toolchains have distinct binary hashes.

## ARCH-0001

### Solver convergence can contradict bounded verification

Numerical correctness defect · High severity · High confidence · Medium implementation complexity.

**Origin** Independent post-merge architecture review.
**First recorded** 2026-12-01, cycle 003, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`.
**Components** Krylov, structured least squares, single-host PCG, verification.

**Expected** Reported convergence is justified at the documented stopping tolerance.

**Observed** Local and two-rank witnesses report zero and convergence at 1e-18. The exact residual is 2^-54 and the bounded verifier refuses success.

**Impact** A scientific caller can accept an inaccurate iterate as converged.

**Evidence** Experimentally reproduced and traced to source. [SUMMARY](cycles/003/SUMMARY.md) · [README](evidence/cycle-003/README.md) · [convergence](evidence/cycle-003/convergence.arda) · [INDEPENDENT_REREVIEW](cycles/003/INDEPENDENT_REREVIEW.md) · [README](evidence/cycle-003/independent-8ea98ab/README.md)

**Source locations** src/solver.c:197, src/least_squares.c:200, src/solver_verify.c:307, src/dist.c:873.

**Recommended work** Share a bounded primal residual at candidate stops and in final reporting. Keep recurrence estimates for iteration.

**Alternatives** Check only at publication and document premature stops · Retain separate solvers with a shared tested numerical criterion.

**Trade-offs** Bounded evaluation can add an operator pass, workspace or MPI reductions. Charge and measure these costs.

**Architecture** Preserve the existing execution and ownership boundaries while establishing the named contract. **Compatibility** Preserve existing API shapes and scoped formats, subject to the documented corrective or owner-approved behavior. **Migration** Callers relying on a false success will receive nonconvergence and should inspect the stop reason.

**Proposed validation** Use exact and achievable-tolerance controls across the affected methods, layouts and single-host PCG.

**Acceptance** Strict false successes are refused and attainable controls pass. Relevant prior regressions and matched-accuracy checks pass.

**Release effect** Yes for the documented 1.0 workflow. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** QA-0002, NUM-0005.

- Cycle 003, 2026-12-01, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. Recorded in the independent post-merge review.
- Cycle 003, 2026-12-01, `8ea98abaf06c1b7cbad92488668bb328ddce45b6`. Verified all 24 strict cases, 72 controls, exact refinement, the single-host two-rank deadline and earlier numerical and verification regressions.
- Implementation. edd1785
- Independent verification. Cycle 003 re-review at 8ea98abaf06c1b7cbad92488668bb328ddce45b6. Verified all 24 strict cases, 72 controls, exact refinement, the single-host two-rank deadline and earlier numerical and verification regressions.

## ARCH-0002

### Fixed-CSR VJP loses an exactly representable gradient

Numerical correctness defect · High severity · High confidence · Medium implementation complexity.

**Origin** Independent post-merge architecture review.
**First recorded** 2026-12-01, cycle 003, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`.
**Components** CSR, autodiff, transpose.

**Expected** The supported sparse VJP preserves the compensated transpose result on the exact cancellation witness.

**Observed** The VJP returns zero for the all-ones seed and sparse column [2^100,2,-2^100]. Exact arithmetic and direct transpose return two.

**Impact** A supported sparse scientific derivative can discard a nonzero sensitivity.

**Evidence** Experimentally reproduced and traced to source. [SUMMARY](cycles/003/SUMMARY.md) · [README](evidence/cycle-003/README.md) · [grad](evidence/cycle-003/grad.arda) · [INDEPENDENT_REREVIEW](cycles/003/INDEPENDENT_REREVIEW.md) · [README](evidence/cycle-003/independent-8ea98ab/README.md)

**Source locations** src/autodiff.c:804, src/linop.c:306.

**Recommended work** Reuse compensated sparse transpose accumulation in the supported fixed and explicit coefficient VJPs.

**Alternatives** Correct only the fixed-coefficient case · Develop a generic differentiable operator interface after stabilization.

**Trade-offs** Compensation can add per-column workspace. Preserve sparse storage and make admission predictable.

**Architecture** Preserve the existing execution and ownership boundaries while establishing the named contract. **Compatibility** Preserve existing API shapes and scoped formats, subject to the documented corrective or owner-approved behavior. **Migration** No mandatory user migration expected.

**Proposed validation** Run exact cancellation, analytic and adjoint checks, signed-stride seeds and budget-edge tests.

**Acceptance** The exact witness returns two and the supported VJP and budget controls pass.

**Release effect** Yes for the documented 1.0 workflow. **Owner approval** Routine corrective work within contract. **Status** Merged; independent retained-backward verification pending.

**Related findings** COH-0001.

- Cycle 003, 2026-12-01, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. Recorded in the independent post-merge review.
- Cycle 003, 2026-12-01, `8ea98abaf06c1b7cbad92488668bb328ddce45b6`. Direct fixed and explicit CSR VJP verified, with signed strides and immediate 63/64-byte recovery. Retained backward introduced ARCH-0006, which must pass before closure.
- Cycle 003, 2026-12-02, `61e88079edff6e796d3c3778e2fe257e544ca224`. PR #18 merged the retained-backward correction from a290ba1. Independent verification of this correction remains open.
- Implementation. ee08513 · 3937cab · cycles/003/ARCH-0006_RESULTS.md
- Independent verification. Cycle 003 re-review at 8ea98abaf06c1b7cbad92488668bb328ddce45b6. Direct fixed and explicit CSR VJP verified, with signed strides and immediate 63/64-byte recovery. Retained backward introduced ARCH-0006, which must pass before closure.

## ARCH-0003

### Replay can accept a receipt for a different problem

Scientific provenance scope · High severity · High confidence · Medium implementation complexity.

**Origin** Independent post-merge architecture review.
**First recorded** 2026-12-01, cycle 003, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`.
**Components** replay, MathDoc, verification receipts.

**Expected** The release states whether numerical replay associates a receipt with the checked problem and result.

**Observed** The existing comparator accepts a valid receipt for 1x=2 when replaying a reference for 3x=3. It rejects the wrong vector measured against 3x=3.

**Impact** Callers can read measurement verification as a stronger same-problem claim.

**Evidence** Experimentally reproduced and traced to source. [SUMMARY](cycles/003/SUMMARY.md) · [README](evidence/cycle-003/README.md) · [certificate](evidence/cycle-003/certificate.arda)

**Source locations** src/verification.c:12, src/experiment.c:456, src/mathdoc_report.c:248.

**Recommended work** Decide the 1.0 claim. For a bound claim, add an opt-in versioned association with problem inputs and the result verified on each run.

**Alternatives** Publish the current caller-associated measurement scope and use an independent solution oracle · Add a versioned bound mode with legacy readers.

**Trade-offs** Explicit association can require hashing operands and results. Legacy callers keep their documented measurement semantics.

**Architecture** Preserve the existing execution and ownership boundaries while establishing the named contract. **Compatibility** Preserve existing API shapes and scoped formats, subject to the documented corrective or owner-approved behavior. **Migration** No mandatory user migration expected.

**Proposed validation** Exercise receipt substitution, correct cross-build replay and distinct MathDoc provenance.

**Acceptance** The owner approves the release claim. A bound mode rejects substitution while genuine equivalent results pass.

**Release effect** Owner decision before the replay claim freezes. **Owner approval** Required. **Status** Implemented on review branch; independent verification pending.

**Related findings** DX-0004, COH-0002.

- Cycle 003, 2026-12-01, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. Recorded in the independent post-merge review.
- Cycle 003, 2026-12-02, `local review branch from 61e8807`. Choice 1B. Local explicit-matrix schema-2 receipt and portable/OpenMP/CBLAS replay controls passed.
- Implementation. RELEASE_GATE.md (current review branch)

## ARCH-0004

### Failed sparse output can consume the fallback tensor budget

Runtime ownership defect · High severity · High confidence · Medium implementation complexity.

**Origin** Independent post-merge architecture review.
**First recorded** 2026-12-01, cycle 003, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`.
**Components** CSR matvec, autodiff, VM unwind, tensor budget.

**Expected** A synchronous failed multiply releases unpublished output before the exception handler.

**Observed** NumC and tracked Float64 retain an eight-byte charge on a nonfinite product. The immediate retry fails under normal GC at the same cap.

**Impact** A sparse workflow under a deliberate cap can lose the space needed for a valid fallback.

**Evidence** Experimentally reproduced and traced to source. [SUMMARY](cycles/003/SUMMARY.md) · [README](evidence/cycle-003/README.md) · [sparse_failure](evidence/cycle-003/sparse_failure.arda) · [INDEPENDENT_REREVIEW](cycles/003/INDEPENDENT_REREVIEW.md) · [README](evidence/cycle-003/independent-8ea98ab/README.md)

**Source locations** src/sparse_algebra.c:28, src/autodiff.c:1393, src/vm.c:19.

**Recommended work** Apply the synchronous unpublished-buffer cleanup rule to affected sparse paths.

**Alternatives** Discard private outputs explicitly at their failure sites · Consider a more general ownership mechanism after stabilization.

**Trade-offs** Cleanup must preserve input and published-output ownership and avoid success-path allocation.

**Architecture** Preserve the existing execution and ownership boundaries while establishing the named contract. **Compatibility** Preserve existing API shapes and scoped formats, subject to the documented corrective or owner-approved behavior. **Migration** No mandatory user migration expected.

**Proposed validation** Run NumC, typed Float64 and tracked controls under normal and stress GC and focused sanitizers.

**Acceptance** The handler sees the entry charge and the valid retry returns [6] immediately at the same cap without explicit collection.

**Release effect** Yes for the documented 1.0 workflow. **Owner approval** Routine corrective work within contract. **Status** Resolved and independently verified.

**Related findings** SAFE-0005.

- Cycle 003, 2026-12-01, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. Recorded in the independent post-merge review.
- Cycle 003, 2026-12-01, `8ea98abaf06c1b7cbad92488668bb328ddce45b6`. Five failure paths returned to the entry charge at catch under normal and stress GC, including sanitizers. The same-cap retry and input and published-output controls passed.
- Implementation. 4b9bca3
- Independent verification. Cycle 003 re-review at 8ea98abaf06c1b7cbad92488668bb328ddce45b6. Five failure paths returned to the entry charge at catch under normal and stress GC, including sanitizers. The same-cap retry and input and published-output controls passed.

## ARCH-0005

### Operator capability and verifier dispatch can drift across paths

Architecture and integration scope · Medium severity · High confidence · Medium implementation complexity.

**Origin** Independent post-merge architecture review.
**First recorded** 2026-12-01, cycle 003, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`.
**Components** linop, structured planner, solver verification.

**Expected** The release lists which operator and layout combinations can execute, plan and verify. Unsupported verification is refused explicitly.

**Observed** The planner rejects layouts and operators accepted by direct apply. A newly added structured kind can fall into Toeplitz row evaluation in verification.

**Impact** A zero-copy workflow can lose plan inspection and an operator extension can silently inherit the wrong verification rule.

**Evidence** Experimentally reproduced and traced to source. [SUMMARY](cycles/003/SUMMARY.md) · [README](evidence/cycle-003/README.md) · [composition](evidence/cycle-003/composition.arda)

**Source locations** src/linear_operator.h:18, src/compute_structured.c:33, src/solver_verify.c:233.

**Recommended work** Make unhandled verification refuse explicitly and publish a capability table. Reuse the signed-stride reader if the owner includes planned strided CSR.

**Alternatives** Freeze the current narrower planner scope · Incrementally centralize capabilities after stabilization.

**Trade-offs** A planner extension must retain version checks, output types and budget admission.

**Architecture** Preserve the existing execution and ownership boundaries while establishing the named contract. **Compatibility** Preserve existing API shapes and scoped formats, subject to the documented corrective or owner-approved behavior. **Migration** No mandatory user migration expected.

**Proposed validation** Check positive and negative layout cases, mutation, exact budgets and unsupported verification.

**Acceptance** The approved capabilities and refusal behavior match observed execution and documentation.

**Release effect** Owner decision on planner scope before freeze. **Owner approval** Required. **Status** Implemented on review branch; independent verification pending.

**Related findings** COH-0001.

- Cycle 003, 2026-12-01, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. Recorded in the independent post-merge review.
- Cycle 003, 2026-12-02, `local review branch from 61e8807`. Choice 2A. The packed planner boundary is documented, the composition fixture matched, and unsupported structured verifier dispatch fails closed.
- Implementation. RELEASE_GATE.md (current review branch)

## ARCH-0006

### Retained CSR backward leaves staged gradients charged on budget rejection

Runtime ownership regression · High severity · High confidence · Medium implementation complexity.

**Origin** Independent Cycle 003 re-review.
**First recorded** 2026-12-01, cycle 003, `8ea98abaf06c1b7cbad92488668bb328ddce45b6`.
**Components** retained backward, CSR VJP workspace, tensor budget, VM unwind.

**Expected** The failed call leaves the tensor budget at its entry charge, preserves any prior gradient and retains tape usability.

**Observed** With 63 bytes available, the candidate rejects and retains 32 bytes. An immediate retry at 64 bytes fails, although a fresh 64-byte call returns the exact retained gradient [9]. Explicit collection lets the retry succeed.

**Impact** A caught error in a budgeted differentiation workflow can deprive a valid retry of required workspace until GC.

**Evidence** Reproduced on portable, ASan/UBSan and CBLAS/LAPACK and traced to source. [INDEPENDENT_REREVIEW](cycles/003/INDEPENDENT_REREVIEW.md) · [arch-0006-retained-budget](evidence/cycle-003/independent-8ea98ab/arch-0006-retained-budget.arda) · [retained-budget-controls](evidence/cycle-003/independent-8ea98ab/retained-budget-controls.log)

**Source locations** src/autodiff.c:827 compensation allocation, src/autodiff.c:1201 retained backward staging.

**Recommended work** Ensure admission or failure cleanup covers all staged gradient storage during the compensated retained sweep.

**Alternatives** Preflight the live gradient and scratch requirement before staging · Unwind all unpublished sweep buffers at the owning call boundary.

**Trade-offs** Admission must account for retained sweep liveness and cache reuse. Unwind must preserve inputs, old gradients and any valid published storage.

**Architecture** Keep the compensated sparse contraction and place the failure guarantee at the synchronous retained backward boundary. **Compatibility** Preserve public APIs, result layouts, prior gradient ownership and the error code for insufficient memory. **Migration** No user migration expected.

**Proposed validation** Run the one-byte-short and exact-cap cases under normal and stress GC and focused sanitizers. Add an existing gradient and rejected consume:true control. Retain direct VJP and sparse-product recovery coverage.

**Acceptance** The catch handler sees zero added live bytes, and the retry at the measured threshold returns [9] immediately without explicit collection. Prior gradients and the tape survive rejection.

**Release effect** Yes for merge and the 1.0 retained backward workflow. **Owner approval** Routine corrective work within contract. **Status** Merged; independent retained-backward verification pending.

**Related findings** ARCH-0002.

- Cycle 003, 2026-12-01, `8ea98abaf06c1b7cbad92488668bb328ddce45b6`. New blocker reproduced during independent re-review. The production baseline succeeds at both caps.
- Cycle 003, 2026-12-02, `61e88079edff6e796d3c3778e2fe257e544ca224`. PR #18 merged the retained-backward correction from a290ba1. Independent verification of this correction remains open.
- Implementation. cycles/003/ARCH-0006_RESULTS.md

## FREEZE-0001

### Approve the exact public ABI and ingress contracts

API and ABI freeze · Medium severity · High confidence · Medium implementation complexity.

**Origin** Independent post-merge architecture review.
**First recorded** 2026-12-01, cycle 003, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`.
**Components** C ABI, Python adapter, CSR ingress, release packaging.

**Expected** The approved release manifest fixes exact entry points, layouts, numeric IDs and ownership/error contracts.

**Observed** The clean relocated build passes, and the dynamic manifest has the same 36 entries. The inventory still awaits final approval and contains stale evidence wording.

**Impact** An ingress or dtype change can diverge across representations or alter the effective ABI.

**Evidence** Clean archive and relocated consumer checks, dynamic export comparison, and source review. [SUMMARY](cycles/003/SUMMARY.md) · [README](evidence/cycle-003/README.md) · [candidate](evidence/cycle-003/candidate.exports)

**Source locations** include/arda.h, include/libarda.map, src/host.c:479.

**Recommended work** Approve the exact stable manifest including optional FFI scope. Verify exports, layouts, status values and relocated old-header consumers.

**Alternatives** Keep the reviewed wildcard map with a manifest check · Use a reviewed explicit linker allowlist.

**Trade-offs** An explicit list requires updating intentionally for new exports. An independent contract test catches accidental drift.

**Architecture** Preserve the existing execution and ownership boundaries while establishing the named contract. **Compatibility** Preserve existing API shapes and scoped formats, subject to the documented corrective or owner-approved behavior. **Migration** No mandatory user migration expected.

**Proposed validation** Verify old-header consumers, native and C/Python ingress controls and the published layout and export manifest.

**Acceptance** The owner approves the inventory and exact release artifacts pass the contract checks.

**Release effect** Owner sign-off before the public API and ABI freeze. **Owner approval** Required. **Status** Implemented on review branch; independent verification pending.

**Related findings** DX-0001, SAFE-0003.

- Cycle 003, 2026-12-01, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. Recorded in the independent post-merge review.
- Cycle 003, 2026-12-02, `local review branch from 61e8807`. Choice 3B. Explicit allowlist matched all 36 reviewed ELF entries and relocated and historical-header consumers passed.
- Implementation. RELEASE_GATE.md (current review branch)

## FREEZE-0002

### Pin backend policy and worker observation semantics

Backend maintainability · Medium severity · High confidence · Medium implementation complexity.

**Origin** Independent post-merge architecture review.
**First recorded** 2026-12-01, cycle 003, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`.
**Components** GEMM, planning, runtime telemetry, replay.

**Expected** Named backend configurations publish consistent arithmetic and actual-or-unknown observation contracts.

**Observed** Packed GEMM shares the execution kernel. Eager selection, planned fallback and observation reporting are maintained in separate paths.

**Impact** A provider change can silently alter an arithmetic choice or the meaning of a reported worker count.

**Evidence** Established from source and earlier independently verified provider controls. [SUMMARY](cycles/003/SUMMARY.md)

**Source locations** src/dense_gemm.c:319, src/compute_plan.c:325, src/experiment.c:358.

**Recommended work** Freeze the documented contracts for named configurations and reuse common observation fields when adding providers.

**Alternatives** Keep the scoped paths with parity tests · Consolidate observation and dispatch incrementally after 1.0.

**Trade-offs** Provider telemetry can be opaque. Explicit unknowns preserve provenance without extra instrumentation.

**Architecture** Preserve the existing execution and ownership boundaries while establishing the named contract. **Compatibility** Preserve existing API shapes and scoped formats, subject to the documented corrective or owner-approved behavior. **Migration** No mandatory user migration expected.

**Proposed validation** Check empty, small, packed and strided cases with matched results and observed, unknown or explicitly unavailable fields.

**Acceptance** Qualification documents only tested configurations, with matching arithmetic, budget and fallback controls.

**Release effect** Contract coverage for named providers. Broader consolidation is post-1.0. **Owner approval** Routine corrective work within contract. **Status** Implemented on review branch; independent verification pending.

**Related findings** HPC-0001, HPC-0007.

- Cycle 003, 2026-12-01, `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. Recorded in the independent post-merge review.
- Cycle 003, 2026-12-02, `local review branch from 61e8807`. Choice 4A. Existing paths retained. Named native, OpenMP and reference CBLAS/LAPACK backend parity checks passed on one host.
- Implementation. RELEASE_GATE.md (current review branch)
