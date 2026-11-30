# Cycle 001 · Scientific and technical review

- **Date** 2026-11-30
- **Reviewed Git revision** `330e94ce1c850e5c01b0154a21b89b9c42383574`
- **Git tree** `bec93402a488de31bc7a7cd54513dfbc71ac2c61`
- **Executable version** Arda 0.27.4, development build with Mandos audit changes
- **Advisory release recommendation** **NO-GO** for the currently stated 1.0 scope

The board recorded 22 findings. No earlier board cycle or persistent registry existed at the pinned revision. All findings were first recorded in Cycle 001. Prior Mandos acceptance provided historical baseline evidence. This review used separately executed local checks and independent focused probes. [Project baseline](../../../MANDOS_ACCEPTANCE.md) · [Registry](../../FINDINGS_REGISTRY.md)

## Release-blocking evidence

| Finding | Result | Gate implication |
| --- | --- | --- |
| NUM-0002 · Critical | LSQR and LSMR converge on `x≈0.47140452079103173` for a full-rank condition-1 problem with exact minimizer `1/3`. Dense and CSR return zero normal residual where exact arithmetic gives `≈0.4142`. | Correct the operator reductions and independently check residual recomputation before certifying convergence. |
| QA-0001 · High | A false eigenpair goes from residual `1/3` to zero after scaling its nonzero eigenvector. Dense, diagonal and CSR agree on the wrong verdict. A report accepts the supplied verdict and tolerance. | Require scale-safe verification and truthful publication across documented operators. |
| NUM-0001 · High | `numc.std` returns infinity and zero for finite extremes with representable answers. A large-offset variance misses its exact rational oracle. | Establish consistent and range-safe dense and streaming dispersion. |
| LANG-0001 · High | The same embedded source changes tokenization under a comma-decimal host locale. `len([1,5])` changes from two elements to one. | Release deterministic, locale-independent grammar semantics and machine text. |
| SAFE-0001 and SAFE-0003 · High | An incremental-GC memory cap rejects a workload whose current live stages fit. Controlled dense copy allocation failure exits the C host instead of returning its documented error status. | Close runtime-boundedness and native ownership/failure gates. |
| COH-0001 · High | A valid typed Float64 vector composes in planned or solver paths while equivalent direct operators reject it. Packing the input exceeds a documented budget where planned apply needs only output bytes. | Provide coherent bounded operator input support for the stable surface. |
| DX-0001 and DX-0004 · High | A staged documented executable-only installation cannot run advertised tools. Different builds yield the same input receipt, leaving cross-machine run provenance unproven. | Qualify an independent relocatable tools and ABI distribution plus versioned scientific replay. |
| COH-0002 and EXT-04 | Local distributed PCG succeeds on zero and nonzero RHS, but its result cannot express the required condition directly in MathDoc. Physical two-node deployment is unverified. | Define credible local/distributed verification records and satisfy the current multi-node gate. |

Additional pre-freeze decisions concern arithmetic text, Boolean precedence, near-zero spectral error criteria, IFFT range, transient module cache recovery, project paths and actual/unknown backend thread provenance. File CSR row order amplifies vector I/O while retaining exact output and memory caps. Generic distributed CSR requires boxed inputs. The matrix identifies the capability boundaries where these findings become release conditions. [Decisions](../../DECISION_REGISTER.md) · [Gate](../../RELEASE_GATE.md) · [Scope matrix](../../COMPLETENESS_MATRIX.md)

## What the reviewed revision already demonstrates

- Portable and optimized regressions each passed 411 of 413 discovered cases with two optional skips. The sanitizer run passed 410 with three skips. Portable and sanitized reference suites each passed 114 of 126 with 12 LAPACK-only skips. The optimized reference suite passed all 126. Local MPI passed all 23 tests. The host API, Python exchange, generated files, formatting and a live notebook protocol also passed. [Validation matrix](../../VALIDATION_MATRIX.md)
- Independent exact and analytic controls covered dense LU, sparse PCG, RK45 and differentiation. The small documented sparse project matched SciPy to `1e-13`, produced a deterministic bundle and exercised C and Python interfaces. [Numerical](NUMERICAL.md) · [Developer experience](DEVELOPER_EXPERIENCE.md)
- A fused 160 MiB ACE scan passed an enforced 128 MiB address-space limit with 512 KiB workspace and relative error `5.49e-14`. A manufactured local 1/2-rank MPI PCG run reached `9.59e-12` relative residual. Results are scoped to the cloud environment and case definitions. [HPC](HPC.md)

## Board priorities and owner decisions

1. Correct false numerical certification, dispersion and range errors before using optimized plans or verified reports as release evidence.
2. Repair native failure and memory-budget recovery and ensure lexical invariance across CLI, embedding and supported locales.
3. Decide the stable scientific input, verification and reproducibility contracts together. Preserve actual algorithm and storage distinctions. Retain old input receipt semantics and qualify clear replacement/additive paths.
4. Decide Boolean precedence, Float64 machine text, persistent module retry, project path behavior and the IFFT exponent envelope before compatibility freeze.
5. Produce a deployed release candidate, independently verify all corrective cases and execute the outstanding physical, large-file, cluster and usability acceptance. Keep the existing multi-node commitment unless the owner authorizes a change. [Handover](../../IMPLEMENTATION_HANDOVER.md) · [External validation](../../EXTERNAL_VALIDATION.md)

## Specialist reports and review record

| Specialist | Report |
| --- | --- |
| Programming language and compiler engineering | [Language](LANGUAGE.md) |
| Numerical mathematics and scientific computing | [Numerical](NUMERICAL.md) |
| Runtime safety, memory and reliability | [Runtime safety](RUNTIME_SAFETY.md) |
| High-performance computing and resources | [HPC](HPC.md) |
| Software quality and independent verification | [Verification](VERIFICATION.md) |
| Scientific developer experience and interoperability | [Developer experience](DEVELOPER_EXPERIENCE.md) |
| Completeness, integration and board synthesis | [Coherence](COHERENCE.md) |

The chair used the existing 1.0 scope as the review baseline. The proposed stable API inventory awaits owner review. The board documented algorithm and API alternatives and found no material disagreement on NO-GO. This was a representative source and workflow review. Platform, performance, instrumentation and application gaps are recorded in the validation and external matrices. The only repository additions are under `docs/reviews/`. No implementation or release action was taken. [Review records](../../README.md) · [Evidence](../../evidence/README.md)
