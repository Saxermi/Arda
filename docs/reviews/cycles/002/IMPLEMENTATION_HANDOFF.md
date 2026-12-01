# Cycle 002 implementation handoff

The fix branch incorporates the published review commit `b3864fe`
and the Cycle 001 implementation at `2dedb67`. The latest executable
changes are pinned at `a158238`. All four blocker fixes are ready for
independent re-review. The board's historical verdicts and release gates
remain authoritative until it reviews the new candidate.
The independent re-review of `bb42a11` is now complete. [Verdicts and merge recommendation](INDEPENDENT_REREVIEW.md)
[Published review](SUMMARY.md) · [Original verdicts](VERDICTS.md) · [Release gate](../../RELEASE_GATE.md)

| Finding | Implementation | Local evidence and remaining gap |
| --- | --- | --- |
| QA-0002 | `b1a9c8a`, `2f076de` | The exact local linear witness reports 2 through NumC, typed Float64 and CSR, including a reversed typed view. The eigenvalue witness reports 1/5 and the SVD witness reports 1 across the three representations. The MPI witness reports 1 against `atol=0.5`. All failed verification and MathDoc publication. The local replay control preserved the certified reference, rejected the wrong candidate, and passed the valid candidate. Qualified or inconclusive outcomes remain dependent on arithmetic, workspace and rounding mode. |
| NUM-0005 | `30b99e0` | Both solvers returned exact scalar solution 1 in one iteration with zero primal and normal residuals at `1e-200`, 1 and `1e200` for NumC, typed Float64 and CSR. Scaled rectangular controls passed. The raw public transpose can still exceed Float64 range. Startup normalizes the expanded result before narrowing. |
| SAFE-0005 | `eb43f31` | The saved allocator observer measured 524,288 bytes at the allocation on both NumC and C copy, matching the high-water counter. The cache was evicted before allocating the new payload. Static and shared controlled allocation failure and callback checks passed on the scoped ABI operations. |
| HPC-0005 | `b6c4014` | The saved two-rank asymmetric fixture returned `[8,-8]` within a 15-second deadline. Local regressions pass direct and planned SpMV and verified receipts with two and four ranks, empty ranks and packed, boxed and mixed ingress. The entire 27-case single-host MPI suite passed. Physical multi-node qualification remains deferred and nonblocking under DEC-009. |
| NUM-0002 | `30b99e0`, `61f1da2`, `d48c246`, `a158238` | All 72 original `1/3` cases reproduced the exact transpose and matched both independent residual checks. All six three-scale controls remained nonconverged. Two larger packed fixtures compare the optimized results with the full checks and exercise cancellation. The numerical and performance evidence awaits independent verification. |
| QA-0001 | `b1a9c8a`, `2f076de` | The prior three-format eigen witness rejected wrong results and preserved the valid report byte-for-byte. The Cycle 002 spectral script kept true null, complex, subnormal and structured-inconclusive controls. |
| COH-0002 | `b1a9c8a` | Valid local and two-rank nonzero and explicit zero-RHS receipts export with a residual upper bound. The cancellation receipt fails. Legacy caller-supplied provenance remains distinguishable. The implementation awaits independent verification. |
| NUM-0004 | `36f9aa2`, `62ce33c` | Both binary64 inverse FFT APIs retain the least subnormal DC bin in both saved mixed-scale orders. Existing finite extreme controls and SciPy comparisons passed. The signed IEEE infinity policy under DEC-010 passed both signs and both APIs. Other bins remain subject to cancellation. |
| DX-0001 | `d081aae` | The quickstart documents the relocatable prefix and Python 3.11 minimum. The clean archive at `4f92d70` passed installation and relocation on Ubuntu 24.04.5 LTS x86-64 in a container, including CLI, static and shared C, Python, Jupyter and live editor controls. The result awaits independent verification. The owner deferred native ARM64 qualification under DEC-012. [Ubuntu evidence](../../evidence/results/dx-followup-002.md) |
| DX-0002 | `351597f` | Checkout LSP regression covers a pristine lock, unsaved package edits, saved drift and relocking. Imported definition and hover use verified package bytes. Normal local and embedded lookup controls passed. The board's full installed editor probe withheld the unsaved formula. |
| DX-0004 | `b1a9c8a`, `61789a2` (transfer runner) | Fresh bounded reference and live receipts are required for numerical replay. Legacy identity and input checks remain available. At `4f92d70`, transferred replay passed in both directions between clean Debian and Ubuntu builds on one cloud host. The independent oracle returned `[1,2,3]` and residual zero, and the wrong solution, tolerance, input and cancellation controls were rejected. Cross-machine evidence remains pending for the post-merge physical laptop acceptance. [Replay evidence](../../evidence/results/dx-followup-002.md#dx-0004-results) |
| HPC-0006 | `61f1da2`, `d48c246`, `a158238` | The 160×64 packed NumC board workload measured 7.50 ms versus 8.13 ms at the original baseline and 7.31 ms versus 20.88 ms at the previous Cycle 002 candidate. The latter retained the same iteration count, accepted criterion, independent errors and workspace. The 10% target is met locally and awaits independent verification. |
| DX-0005 | `d081aae` | The portable reproducible build recipe produced matching CLI, static archive and shared-library bytes from two clean source paths on Debian x86-64 and, at `4f92d70`, on Ubuntu 24.04.5 x86-64 with GCC 13.3.0 and GNU binutils 2.42. Each additional toolchain and platform needs its own evidence. [Artifact hashes](../../evidence/results/dx-followup-002.md#dx-0001-and-dx-0005-results) |
| HPC-0007 | `d081aae` | The guide now matches observed nonempty packed GEMM telemetry. Empty products preserve the previous observation. Native and CBLAS controls cover empty-first and empty-after sequences. |
| LANG-0004 | `0f56bb7`, `62ce33c` | DEC-011 selects nearest-even decoding for source Float64 literals with host state restoration. Static and shared C host tests cover halfway and adjacent literals, the subnormal boundary, existing flags, a frontend error and three directed rounding modes. The machine text controls continue to pass. |
| Stable API and public ABI | Inventory update in this handoff | The draft records the tested surface and approved numeric policies and the remaining qualification work. The public C header and the versioned dynamic export set match the published review production tree. Final inventory sign-off, wider platform qualification and external replay remain open. |

## NUM-0002 and HPC-0006 follow-up at `a158238`

The portable build used GCC 14.2.0 with `-O2`, BLAS and LAPACK disabled,
on Debian 13 x86-64 with glibc 2.41 and an Intel Xeon Platinum 8573C.
The cloud container had a two-CPU quota. The board runner pinned each
solver to logical CPU 0 and used one thread. Each of 12 alternating pairs
timed eight solves after one warmup, using the seeded 160×64 instance
(`κ₂ ≈ 4.29`, `tol=1e-11`). NumPy 2.3.5 recomputed both residuals and
the maximum absolute solution error for every sample.
[Runner](../../evidence/cycle-002/benchmark_lsqr.py) · [Raw samples and runtime configuration](../../evidence/cycle-002/lsqr-followup-benchmark.json)

| Build | Median for eight solves | Iterations | Solver workspace | Max absolute solution error | Primal residual | Normal residual |
| --- | --- | --- | --- | --- | --- | --- |
| Published Cycle 001 baseline `8b93b21` | 8.13 ms | 40 | 5,888 B | `8.20e-11` | `1.07e-11` | `7.81e-12` |
| Follow-up `a158238` | 7.50 ms | 39 | 8,960 B | `1.11e-10` | `1.49e-11` | `9.35e-12` |
| Prior Cycle 002 `3a69294` | 20.88 ms | 39 | 8,960 B | `1.11e-10` | `1.49e-11` | `9.35e-12` |
| Follow-up `a158238`, paired with `3a69294` | 7.31 ms | 39 | 8,960 B | `1.11e-10` | `1.49e-11` | `9.35e-12` |

All samples stopped on the normal residual. Linux `wait4` reported a
3,296 KiB peak process RSS for each build across the samples. This coarse
process measure includes runtime overhead. The performance result applies
to this packed NumC case and host. The optimizations use narrower error
intervals as available and keep the full compensated calculation active
for tracing, other layouts and ambiguous checks.

The exact-arithmetic Cycle 002 oracle passed 72/72 permutation cases with
zero false certificates and zero difference on both reported residuals.
All six inconclusive controls stayed nonconverged, the scalar-startup
oracle passed and the original Cycle 001 checks passed. The focused
regressions also compare packed optimized and traced stops and exercise
a padded cancellation witness. Independent re-review is pending.

| Local configuration at `a158238` | Result |
| --- | --- |
| Portable | 438 core cases with 2 skips, 129 numerical reference cases with 21 skips, and 8 Python embedding cases. Static and shared C host and allocation-fault tests passed. The saved spectral oracle, format check, generated source and MathML checks passed. |
| ASan and UBSan | 438 core cases with 3 skips and 129 numerical reference cases with 21 skips. Static and shared C host tests also passed with leak detection and sanitizer failures fatal. |
| CBLAS and LAPACK | 438 core cases with 3 skips and 129 numerical reference cases with 9 skips. |
| OpenMP build | 48 solver, CPU kernel and compute planner cases with one LAPACK-only skip. The environment capped OpenMP at two threads. |
| Open MPI 5.0.7 | 27 cases passed across one host with 1, 2 or 4 ranks. The saved two-rank asymmetric halo returned `[8,-8]` within the 15-second deadline. |

## Historical benchmark at `62ce33c`

The board's [LSQR benchmark](../../evidence/cycle-002/benchmark_lsqr.py)
checked twelve alternating samples on CPU 0 of an Intel Xeon Platinum
8573C. Each sample ran eight solves of the same seeded 160×64 problem at
`tol=1e-11` with a known solution. The optimized build used 39 iterations,
an 8,960-byte workspace, maximum solution error `1.11e-10` and maximum
independent normal residual `9.36e-12`. The prior corrective build used
40 iterations, the same workspace and a `7.26e-12` normal residual.
Their paired medians were 21.4 ms and 45.6 ms. In a separate alternating
comparison the board baseline used 40 iterations and 5,888 workspace
bytes. The optimized and review baselines measured 22.6 ms and 8.1 ms
respectively. This historical baseline comparison exceeded the 10%
investigation threshold.

## Local validation of `62ce33c`

All checks ran on Debian 13 x86-64 with GCC 14.2.0. Numerical
references used NumPy 2.3.5 and SciPy 1.17.0. Counts include the listed
configuration-specific skips. No hosted runner was used.

| Configuration | Evidence |
| --- | --- |
| Portable | 438 regression cases with 2 skips and 127 reference cases with 21 skips. Eight Python embedding tests, static and shared C host tests, and controlled allocation-fault tests passed. The original allocation observer and literal-rounding probes passed. |
| ASan/UBSan with leak detection | 438 regression cases with 3 skips and 127 reference cases with 21 skips. Both ordinary C host linkages and the static fault-injection harness passed. |
| CBLAS/LAPACK | 438 regression cases with 3 skips and 127 reference cases with 9 skips. The saved spectral witnesses produced the same decisions in portable, sanitizer and CBLAS/LAPACK configurations. OpenBLAS separately retained unknown team size for its eager and planned products. |
| OpenMP | 22 focused CPU, planner and IR cases with one LLVM-only skip. The empty-first and empty-after packed product observations matched the documentation. |
| Open MPI 5.0.7 | 27 tests passed across one host with 1, 2 or 4 ranks. Saved halo and distributed verification witnesses completed within their deadlines. |
| Reproducible archive | Two clean builds produced byte-identical CLI, static archive and shared-library artifacts, including a source path with spaces. The relocated prefix passed the CLI, C, Python, board editor and replay probes and the actual Jupyter protocol test. |
| Source maintenance | Formatting, generated source and MathML table checks passed. The ABI header, linker map and versioned dynamic export names agree with the Cycle 001 candidate. |

With `REPRODUCIBLE=1`, the portable CLI hashed to
`ab6a481bb7e7f5cecea856b6b166477e01903155a7ddd0a2f72fcc1951e01b4c`
in both source paths. The relocated run record reported the same hash.

## Reproduction commands

Run within the checkout using the named build artifacts. Use an empty
working directory for the saved fixtures that publish files.

- `python3 docs/reviews/evidence/reference-calculations/numerical_cycle_002.py build/blas0-lapack0-sanitize0/arda` checks both residuals, scaled solver startup, FFT and statistics.
- `python3 docs/reviews/evidence/validation-scripts/qa_cycle002_spectral.py build/blas0-lapack0-sanitize0/arda` checks exact spectral references, controls and preservation of the prior report.
- `make MPI=1 test-mpi MPIEXEC_FLAGS=--oversubscribe` repeats the local functional suite when the configured Open MPI development headers and libraries are available. Run the saved `hpc-cycle002-mpi-send-only-halo.arda` with two ranks and a 15-second deadline.
- Compile `runtime-cycle002-tensor-cache-order.c` against the portable static library with `-Wl,--wrap=malloc,--wrap=calloc,--wrap=free` to check the observed and reported tensor allocation peak.
- Compare fresh archives using `REPRODUCIBLE=1` in two paths and relocate a complete install. [Portable build recipe](../../../IMLADRIS_TOOLS.md#reproducible-portable-build-on-linux)

After independent clearance, the owner can merge both cycles in one PR.
The pinned physical laptop campaign follows merge and owner-supplied
hardware and SSD limits. It includes independent DX-0004 replay from
a fresh cloud record of the same pinned candidate.
[Physical replay procedure](../../EXTERNAL_VALIDATION.md#cross-machine-replay-in-the-physical-acceptance-campaign)
