# Cycle 001 implementation handoff

The implementation branch starts at the published review commit `8b93b21`.
`main` was still at the board's baseline `330e94c` at the final fetch. The
initial validation matrix covers `69c3dce`. The approved Float64 text follow-up is at `757bade`. The Cycle 001 registry and evidence
retain the original results and dispositions. All implemented changes in
this handoff **await independent verification**. No release gate is closed
by implementation-side testing. [Published Cycle 001 review](README.md) · [Current gate](RELEASE_GATE.md)

## Findings

| Finding | Implementation commits | Implementation validation and disposition |
| --- | --- | --- |
| NUM-0002 | `0771d6f`, `61d0533`, `31d15d5`, `69c3dce` | **Awaiting independent verification.** The original oracle passed. Both LSQR and LSMR returned the minimizer within `1e-12` for all six row orders in each of NumC, typed Float64 and canonical CSR, at both `2^33` and `2^53` cancellation scales. The regression checks the exact transpose, both residual families, and successful certification. Structured operator stationarity remains unqualified. The current path can report an inconclusive bound as nonconvergence. |
| QA-0001 | `edc2762`, `ab4b069` | **Awaiting independent verification.** The original rational fixture rejected every bad pair with residual `1/3`. Added positive and negative real and complex controls, exponent extremes, typed and structured inputs, an ambiguous underflowing zero mode, and rejection without replacing an existing verified MathDoc report. |
| NUM-0003 | — | **Approved for implementation (DEC-003).** The existing local-relative metric still gives 1 for the rounded null vector in the board's fixture. Its normwise reference is about `1.76e-17`. |
| COH-0002 | `edc2762`, `ab4b069` affect the unsafe export | **Approved for implementation (DEC-003/007).** The false eigen certificate no longer publishes through the legacy exporter. The original two-rank fixture still requires manual adaptation for zero and nonzero RHS. The common receipt and verification provenance remain open. |
| NUM-0001 | `57bcf55` | **Awaiting independent verification.** The board's extreme standard deviations and exact `8/9` variance passed. Added strided reductions, sample correction, online and file chunk sizes, genuine overflow and nonfinite controls. A standalone GCC test using binary64 precision and range for the accumulator passed at `DBL_MAX`, at the smallest subnormal and on the offset fixture. |
| NUM-0004 | `4b71194`, `63a3b86` | **Awaiting independent verification.** Both IFFT APIs return the expected maximum-scale complex and minimum subnormal results. The mixed-scale cancellation test keeps the representable DC subnormal. The original binary reference, round trips and SciPy transform references passed in the local matrix. |
| LANG-0001 | `2ec17cb` | **Awaiting independent verification.** The original embedded locale fixture produced identical values and text in C and German UTF-8 locales. Eight independent VMs across four host threads per locale checked named arguments, decimal and hexadecimal inputs, signed zero, Int64 minimum, and Matrix Market round-trip while preserving the host locale. |
| SAFE-0001 | `ba315f1` | **Awaiting independent verification.** The unchanged staged fixture passed at 1,150,000 managed bytes with normal and stress GC. The retained-pair control fails the cap. A local `--gc-profile` run on the board fixture recorded a maximum sweep of about 95 μs across roughly 1,100 objects. This timing is limited to that host and graph. |
| SAFE-0003 | `ce803ad` | **Data interchange changes await independent verification.** The original static dense fixture returned `ARDA_NOMEM` and a successful follow-up eval. Static and shared fault tests cover every direct allocation position in dense copy, clone, borrow and CSR copy under normal and stress GC. They check null handles, budget counters, callback ownership and subsequent evaluations. The owner scoped the 1.0 recovery guarantee to these operations and deferred general VM creation and evaluation recovery. |
| SAFE-0004 | `6a1135a` | **Awaiting independent verification.** The original probe retained zero private tensor bytes after the singular LU error and immediately completed its fallback, with normal and stress GC. Added late numerical failure, second-allocation budget failure and legacy `numc.solve` cases. |
| LANG-0002 | `09c6767` | **Awaiting independent verification.** Owner-approved word negation precedence, tight symbolic negation and chain diagnostics. Verified short-circuit side-effect count, grouping, membership, equality, compiler check and formatter regressions. |
| SAFE-0002 | `41132a9` | **Approved policy awaits independent verification.** The original C reproduction succeeded only after creating a new VM for the module. Python regressions exercise instruction and managed-memory aborts, blocked partial bindings, one completed dependency side effect and unrelated same-VM evaluation. |
| DX-0003 | `5faeabf` | **Awaiting independent verification.** The relocated project bundle reproduced the Matrix Market workflow from outside its tree with explicit `--workdir`. The direct invocation retained caller-directory semantics. |
| DX-0001 | `554ecd7` | **Awaiting independent verification.** An unprivileged prefix staged from a clean source archive was moved to a path with spaces. CLI smoke tests and independent static C, shared C and Python consumers passed on Debian x86-64. Platform qualification and ABI freeze remain part of 0.29. |
| DX-0002 | `a554627` | **Awaiting independent verification.** The live LSP regression agrees with runtime for native/embedded standard imports, an explicitly local path and builtin-name collisions. Native functions without source return no source hover. Embedded navigation requires matching source bytes. Existing lexical and bound project lookups remain covered. |
| HPC-0002 | `c260acf` | **Awaiting independent verification.** The original grouped and alternating cases both returned exact output with 98,304 workspace bytes under the 128 MiB process cap. Alternating vector payload requested fell from 256 MiB to 64 KiB, positioned reads from 32,777 to 35, and output writes including the header from 8,193 to 9. The two-block cache can still reread broader scatter. |
| HPC-0004 | `69e3dc2` | **Documentation and regression await independent verification.** CLI help explains the serial interruptible policy. The OpenMP fixture reports two workers normally and one when interruptible, with equal output. The approved plan reason field remains to be implemented. |
| LANG-0003 | `757bade` | **Awaiting independent verification.** `text.format_float64` and `text.parse_float64` preserve finite values bit for bit, including negative zero and subnormals. The Python oracle covered 2,053 finite bit patterns. C host checks verified rounding-mode and exception-flag restoration. The CLI checked canonical nonfinite spellings and syntax, type and range errors. |
| HPC-0001 | — | **Approved for implementation (DEC-007).** A controlled OpenBLAS pthread run reproduced eager `1` with 30 worker CPU ticks at two configured threads and no worker task at one configured thread. Planned CBLAS reports `mun`. The approved unknown-team value is `mun`. |
| HPC-0003 | — | **Approved for implementation (DEC-004).** The fresh two-rank reproduction accepts the list entries and rejects packed typed input with `mpi_argument` on both ranks. Packed typed ingress remains open. |
| DX-0004 | — | **Approved for implementation (DEC-007).** The existing input receipt checks inputs and version constraints. Executable and backend identity, tracked tolerances and independent cross-machine replay remain open. |
| COH-0001 | — | **Approved for implementation (DEC-004).** The draft records the current operation and layout combinations, copies and budgets. The typed eligibility expansion remains open. |

The [API inventory draft](STABLE_API_0.29.md) records supported representations,
ownership and copies, resource budgets, errors, file formats and proposed
compatibility. Owner responses are recorded in the [decision register](DECISION_REGISTER.md#owner-approvals-for-the-remaining-contracts).

## Validation and limits

The implementation checks ran locally on Debian 13 x86-64, GCC 14.2.0 and
glibc 2.41. Python reference tests used NumPy 2.3.5 and SciPy 1.17.0.
The comparison baseline was the published review branch. No hosted jobs ran.

| Configuration at `69c3dce` | Results |
| --- | --- |
| Portable | 426 regression cases with 2 skipped, 127 reference cases with 21 skipped. Seven Python embedding cases and both ordinary and fault-injected static/shared host tests passed. Both original numerical and eigen-export runners passed their scoped acceptance cases. |
| ASan/UBSan with leak detection | 426 regression cases with 3 skipped and 127 reference cases with 21 skipped. Both host linkages and the static allocation-fault matrix passed. |
| Debian reference CBLAS and LAPACK | 426 regression cases with 3 skipped and 127 reference cases with 9 skipped. The separate OpenBLAS pthread reproduction above used the configured provider from the task's isolated package directory. |
| OpenMP | 20 focused CPU kernel, compute-plan and IR cases with 1 LLVM-only skip. The original interruptibility fixture used two workers normally and one with cancellation polling, on the same two allowed CPUs. |
| Open MPI 5.0.7, one host | 23 MPI tests passed at 1, 2 or 4 ranks. The 24 × 24 manufactured SPD run repeated three times each at 1 and 2 ranks. Relative residual maxima were `9.588412e-12` and `9.588417e-12` at `rtol=1e-11`. The relative solution error was about `4.93947e-11`. |
| Clean portable source archive | Relocated installation and independent CLI, static C, shared C and Python smoke tests passed. The generated-file and clang-format checks passed on the implementation tree. |

Optional skips were configuration-specific. They cover LAPACK-only
paths in builds without LAPACK, LLVM, OpenCL, optional JAX and model-file
libraries, and loading the in-process frontend in an uninstrumented
Python interpreter when that library was unavailable or sanitized.

The DEC-002 follow-up ran 427 portable regression cases with 2 optional
skips. Eight Python interop tests, static and shared C host tests, and the
generated-file and formatting checks passed. Focused ASan/UBSan with leak
detection covered the language regressions and static and shared C host tests.
[Machine text contract](../PALANTIR_RUNTIME.md#float64-machine-text)

The file CSR follow-up also examined an 8,192-row sequence rotating
through 64 vector regions. Requested vector payload was 256 MiB for
both implementations, while positioned reads fell from 32,779 to 8,227.
Kernel-accounted storage reads were zero when warm. After per-file
cache-drop advice, both versions reported 0.55 MiB of storage reads on
the two-region fixture and 2.20 MiB on the 64-region fixture. Peak RSS
was 2.24–2.36 MiB across those runs. These are local file and OS counters,
with no physical SSD conclusion.

On the local timing host, five timed trials followed a warmup and alternated
the portable review and fixed binaries pinned to one CPU. Eighteen ordinary
131,072-point inverse transforms took about 86 ms in either executable.
Four wide inverse transforms in the fixed build took about 194 ms. The
ordinary LSQR timing used eight solves of a manufactured 160 × 64 dense
problem with `tol=1e-11` and solution error below `1e-8` on both binaries.
End-to-end medians were 13.5 ms on the review binary and 39.4 ms after the
correction. The more accurate certification has a measured cost on this
workload. Independent performance qualification remains open.

Physical multi-node qualification is deferred and nonblocking for 1.0
under DEC-009. Independent review precedes any merge. Hardware workload
sizing and container planning follow independent resolution and merge.
[Owner disposition](DECISION_REGISTER.md#owner-dispositions-after-cycle-001)
